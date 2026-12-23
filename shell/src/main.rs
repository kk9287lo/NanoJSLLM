//! NanoJSLLM-Shell: Ultra-lightweight Zero-Chrome Native Rust Dedicated Browser Engine + Hot-Updatable NanoJSLLM Runtime.
//!
//! Default mode launches a 100% native Win32 dark-mode multi-tab browser-like engine window (ZERO Chrome, ZERO Edge,
//! ZERO WebView2, ZERO Electron, ZERO external Cargo crates) powering TWO selectable inference engines:
//!   1. Hot-Updatable `NanoJSLLM` Headless Engine (all 28 quant formats, MoE, `.photon`, Strata 3-Tier NVMe Cache, zero-rebuild updates)
//!   2. Pure-Rust `AVX2+FMA` Direct GGUF Engine (zero JS, zero Node, zero browser)
//!
//! Optional `--headless` / `--web` modes keep the COOP/COEP HTTP/1.1 + NVMe server available when WebGPU browser access is desired.

#![cfg_attr(all(windows, not(test)), windows_subsystem = "windows")]

pub use nanojsllm::{
    cuda_gpu, gguf_preflight, gpu_backend, gpu_probe, grammar, mcp, metal_gpu, native_draft,
    native_hybrid, native_llm, native_lora, native_spec, native_train, native_vision, nvme,
    openai_api, sha256, simd, simd_q8, ssd_cache, supervisor, uefi_builder, vulkan_gpu,
};

mod http;
mod i18n;
mod nano_bridge;
mod native_gui;
mod native_local;
mod updater;

use crate::http::AppState;
use crate::nano_bridge::{EngineEvent, EngineKind, UnifiedEngine};
use crate::native_gui::GuiConfig;
use crate::native_llm::NativeModel;
use crate::nvme::NvmeHub;
use crate::ssd_cache::SsdCacheStore;
use crate::updater::RuntimeUpdater;
use std::env;
use std::fs;
use std::io::{self, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

struct CliOpts {
    runtime_dir: Option<PathBuf>,
    models_dir: Option<PathBuf>,
    initial_model: Option<PathBuf>,
    cache_dir: Option<PathBuf>,
    cache_mb: usize,
    port: u16,
    page: String,
    headless: bool,
    web: bool,
    tui: bool,
    smoke_test: bool,
    screenshot_path: Option<PathBuf>,
    lang: Option<String>,
    force_dark: Option<bool>,
    gpu_info: bool,
    use_gpu: bool,
    gpu_reserve_mb: usize,
    bench_cuda: bool,
    json_object: bool,
    json_schema: Option<String>,
    reasoning_effort: Option<String>,
    reasoning_budget: Option<usize>,
    pool_slots: usize,
    native_run: Option<(PathBuf, String)>,
    loras: Vec<(PathBuf, f32)>,
    daemon_run: Option<(PathBuf, String)>,
    max_tokens: usize,
    routing: String,
    kv_quant: String,
    temperature: f32,
    preflight: Option<PathBuf>,
    bench_quant: bool,
    bench_poc: Option<(PathBuf, String)>,
    save_logs: Option<PathBuf>,
    serve_model: Option<PathBuf>,
    bind_addr: String,
    api_key: Option<String>,
    cors_origin: String,
    embed_stdio: bool,
    update_target: Option<String>,
    rebuild: bool,
    rollback: Option<String>,
    bench: bool,
    backends: bool,
    mcp_server: Option<PathBuf>,
    train_lora: Option<PathBuf>,
    train_data: Option<PathBuf>,
    train_out: Option<PathBuf>,
    train_rank: usize,
    train_epochs: usize,
    train_lr: f32,
    train_dora: bool,
    draft_path: Option<PathBuf>,
    mmproj_path: Option<PathBuf>,
    image_path: Option<PathBuf>,
    build_uefi: bool,
    uefi_models: Vec<PathBuf>,
    skip_compile: bool,
    dump_logits: Option<(PathBuf, String)>,
    help: bool,
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    let Some(v) = args.get(*i + 1) else {
        return Err(format!("Missing value for {}", flag));
    };
    if v.starts_with('-') && v.len() > 1 {
        return Err(format!("Expected value for {}, got flag '{}'", flag, v));
    }
    *i += 1;
    Ok(v.as_str())
}

/// Like `next_arg`, but accepts arbitrary values including those starting with `-` (e.g., API keys, JSON schemas).
fn next_arg_raw<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, String> {
    let Some(v) = args.get(*i + 1) else {
        return Err(format!("Missing value for {}", flag));
    };
    *i += 1;
    Ok(v.as_str())
}

fn parse_args() -> Result<CliOpts, String> {
    let mut o = CliOpts {
        runtime_dir: None,
        models_dir: None,
        initial_model: None,
        cache_dir: None,
        cache_mb: 2048,
        port: 0,
        page: "chat".to_string(),
        headless: false,
        web: false,
        tui: false,
        smoke_test: false,
        screenshot_path: None,
        lang: None,
        force_dark: None,
        gpu_info: false,
        use_gpu: false,
        gpu_reserve_mb: 512,
        bench_cuda: false,
        json_object: false,
        json_schema: None,
        reasoning_effort: None,
        reasoning_budget: None,
        pool_slots: 4,
        native_run: None,
        loras: Vec::new(),
        daemon_run: None,
        max_tokens: 64,
        routing: "exact".to_string(),
        kv_quant: "f32".to_string(),
        temperature: 0.0,
        preflight: None,
        bench_quant: false,
        bench_poc: None,
        save_logs: None,
        serve_model: None,
        bind_addr: "127.0.0.1".to_string(),
        api_key: None,
        cors_origin: "*".to_string(),
        embed_stdio: false,
        update_target: None,
        rebuild: false,
        rollback: None,
        bench: false,
        backends: false,
        mcp_server: None,
        train_lora: None,
        train_data: None,
        train_out: None,
        train_rank: 8,
        train_epochs: 20,
        train_lr: 5e-3,
        train_dora: true,
        draft_path: None,
        mmproj_path: None,
        image_path: None,
        build_uefi: false,
        uefi_models: Vec::new(),
        skip_compile: false,
        dump_logits: None,
        help: false,
    };
    let args: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => o.help = true,
            "--headless" => o.headless = true,
            "--web" => o.web = true,
            "--tui" => o.tui = true,
            "--smoke-test" => o.smoke_test = true,
            "--dump-logits" => {
                let m = PathBuf::from(next_arg(&args, &mut i, "--dump-logits <GGUF> <TOKS>")?);
                let toks = next_arg(&args, &mut i, "--dump-logits <GGUF> <TOKS>")?.to_string();
                o.dump_logits = Some((m, toks));
            }
            "--dark" => o.force_dark = Some(true),
            "--light" => o.force_dark = Some(false),
            "--lang" => o.lang = Some(next_arg(&args, &mut i, "--lang")?.to_string()),
            "--screenshot" => {
                o.screenshot_path = Some(PathBuf::from(next_arg(&args, &mut i, "--screenshot")?));
            }
            "--gpu" => {
                o.gpu_info = true;
                o.use_gpu = true;
            }
            "--cuda" => o.use_gpu = true,
            "--gpu-reserve" => {
                let raw = next_arg(&args, &mut i, "--gpu-reserve")?;
                o.gpu_reserve_mb = raw
                    .parse()
                    .map_err(|_| format!("Invalid --gpu-reserve value '{}'", raw))?;
            }
            "--bench-cuda" => o.bench_cuda = true,
            "--json-object" => o.json_object = true,
            "--json-schema" => {
                o.json_schema = Some(next_arg_raw(&args, &mut i, "--json-schema")?.to_string());
            }
            "--reasoning" | "--reasoning-effort" => {
                let raw = next_arg(&args, &mut i, "--reasoning <off|none|low|medium|high|xhigh>")?;
                let norm = match raw.trim().to_ascii_lowercase().as_str() {
                    "off" | "none" | "0" | "false" | "disabled" => "none",
                    "low" => "low",
                    "medium" | "med" => "medium",
                    "high" => "high",
                    "xhigh" | "extra_high" | "max" => "xhigh",
                    _ => {
                        return Err(format!(
                            "Invalid --reasoning value '{}' (expected off|none|low|medium|high|xhigh)",
                            raw
                        ));
                    }
                };
                o.reasoning_effort = Some(norm.to_string());
            }
            "--reasoning-budget" => {
                let raw = next_arg(&args, &mut i, "--reasoning-budget <TOKENS>")?;
                let b: usize = raw
                    .parse()
                    .map_err(|_| format!("Invalid --reasoning-budget value '{}'", raw))?;
                o.reasoning_budget = Some(b);
            }
            "--pool-slots" => {
                let raw = next_arg(&args, &mut i, "--pool-slots")?;
                o.pool_slots = raw
                    .parse()
                    .map_err(|_| format!("Invalid --pool-slots value '{}'", raw))?;
            }
            "--rebuild" => o.rebuild = true,
            "--bench" => o.bench = true,
            "--bench-quant" => o.bench_quant = true,
            "--preflight" => {
                o.preflight = Some(PathBuf::from(next_arg(&args, &mut i, "--preflight")?));
            }
            "--kv-quant" => {
                o.kv_quant = next_arg(&args, &mut i, "--kv-quant")?.to_string();
            }
            "--temp" => {
                let raw = next_arg(&args, &mut i, "--temp")?;
                let v: f32 = raw
                    .parse()
                    .map_err(|_| format!("Invalid --temp value '{}'", raw))?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!("--temp must be a finite number >= 0 (got '{}')", raw));
                }
                o.temperature = v;
            }
            "--save-logs" => {
                o.save_logs = Some(PathBuf::from(next_arg(&args, &mut i, "--save-logs")?));
            }
            "--serve" => {
                o.serve_model = Some(PathBuf::from(next_arg(&args, &mut i, "--serve")?));
            }
            "--bind" => o.bind_addr = next_arg(&args, &mut i, "--bind")?.to_string(),
            "--api-key" => o.api_key = Some(next_arg_raw(&args, &mut i, "--api-key")?.to_string()),
            "--cors" => o.cors_origin = next_arg(&args, &mut i, "--cors")?.to_string(),
            "--embed-stdio" => o.embed_stdio = true,
            "--runtime-dir" => {
                o.runtime_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--runtime-dir")?));
            }
            "--models-dir" => {
                o.models_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--models-dir")?));
            }
            "--model" => {
                o.initial_model = Some(PathBuf::from(next_arg(&args, &mut i, "--model")?));
            }
            "--cache-dir" => {
                o.cache_dir = Some(PathBuf::from(next_arg(&args, &mut i, "--cache-dir")?));
            }
            "--cache-mb" => {
                let raw = next_arg(&args, &mut i, "--cache-mb")?;
                o.cache_mb = raw
                    .parse()
                    .map_err(|_| format!("Invalid --cache-mb value '{}'", raw))?;
            }
            "--port" => {
                let raw = next_arg(&args, &mut i, "--port")?;
                o.port = raw
                    .parse()
                    .map_err(|_| format!("Invalid --port value '{}'", raw))?;
            }
            "--page" => o.page = next_arg(&args, &mut i, "--page")?.to_string(),
            "--max" => {
                let raw = next_arg(&args, &mut i, "--max")?;
                o.max_tokens = raw
                    .parse()
                    .map_err(|_| format!("Invalid --max value '{}'", raw))?;
            }
            "--routing" => o.routing = next_arg(&args, &mut i, "--routing")?.to_string(),
            "--lora" => {
                let raw = next_arg(&args, &mut i, "--lora <PATH[:SCALE]>")?;
                // Support Windows drive letters (C:\...) while rejecting non-finite scales like `:NaN` or `:inf`.
                let (path_s, sc) = if let Some(pos) = raw.rfind(':') {
                    if pos > 0 && !(pos == 1 && raw.as_bytes()[0].is_ascii_alphabetic()) {
                        let tail = &raw[pos + 1..];
                        if let Ok(v) = tail.parse::<f32>() {
                            if !v.is_finite() {
                                return Err(format!("--lora scale must be finite (got '{}')", tail));
                            }
                            (&raw[..pos], v)
                        } else {
                            (raw, 1.0f32)
                        }
                    } else {
                        (raw, 1.0f32)
                    }
                } else {
                    (raw, 1.0f32)
                };
                o.loras.push((PathBuf::from(path_s), sc));
            }
            "--native-run" => {
                let m = next_arg(&args, &mut i, "--native-run <GGUF>")?.to_string();
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing <PROMPT> for --native-run <GGUF> <PROMPT>".to_string())?
                    .clone();
                i += 1;
                o.native_run = Some((PathBuf::from(m), p));
            }
            "--bench-poc" => {
                let m = next_arg(&args, &mut i, "--bench-poc <GGUF>")?.to_string();
                let p = if let Some(next_p) = args.get(i + 1).filter(|s| !s.starts_with('-')) {
                    i += 1;
                    next_p.clone()
                } else {
                    "日本の首都はどこですか？".to_string()
                };
                o.bench_poc = Some((PathBuf::from(m), p));
            }
            "--daemon-run" => {
                let m = next_arg(&args, &mut i, "--daemon-run <FILE>")?.to_string();
                let p = args
                    .get(i + 1)
                    .ok_or_else(|| "Missing <PROMPT> for --daemon-run <FILE> <PROMPT>".to_string())?
                    .clone();
                i += 1;
                o.daemon_run = Some((PathBuf::from(m), p));
            }
            "--update" => {
                o.update_target = Some(next_arg(&args, &mut i, "--update")?.to_string());
            }
            "--rollback" => {
                if let Some(v) = args.get(i + 1).filter(|s| !s.starts_with('-')) {
                    o.rollback = Some(v.clone());
                    i += 1;
                } else {
                    o.rollback = Some(String::new());
                }
            }
            "--backends" => o.backends = true,
            "--mcp-server" => {
                o.mcp_server = Some(PathBuf::from(next_arg(&args, &mut i, "--mcp-server <GGUF>")?));
            }
            "--train-lora" => {
                o.train_lora = Some(PathBuf::from(next_arg(&args, &mut i, "--train-lora <GGUF>")?));
            }
            "--data" => {
                o.train_data = Some(PathBuf::from(next_arg(&args, &mut i, "--data <FILE>")?));
            }
            "--out" => {
                o.train_out = Some(PathBuf::from(next_arg(&args, &mut i, "--out <PATH>")?));
            }
            "--lora-rank" => {
                let raw = next_arg(&args, &mut i, "--lora-rank")?;
                let v: usize = raw.parse().map_err(|_| format!("Invalid --lora-rank '{}'", raw))?;
                if !(1..=64).contains(&v) {
                    return Err("--lora-rank must be between 1 and 64".to_string());
                }
                o.train_rank = v;
            }
            "--epochs" => {
                let raw = next_arg(&args, &mut i, "--epochs")?;
                let v: usize = raw.parse().map_err(|_| format!("Invalid --epochs '{}'", raw))?;
                if v == 0 {
                    return Err("--epochs must be >= 1".to_string());
                }
                o.train_epochs = v;
            }
            "--lr" => {
                let raw = next_arg(&args, &mut i, "--lr")?;
                let v: f32 = raw.parse().map_err(|_| format!("Invalid --lr '{}'", raw))?;
                if !v.is_finite() || v <= 0.0 {
                    return Err("--lr must be a finite positive number".to_string());
                }
                o.train_lr = v;
            }
            "--no-dora" => o.train_dora = false,
            "--draft" => {
                o.draft_path = Some(PathBuf::from(next_arg(&args, &mut i, "--draft <GGUF>")?));
            }
            "--mmproj" => {
                o.mmproj_path = Some(PathBuf::from(next_arg(&args, &mut i, "--mmproj <GGUF>")?));
            }
            "--image" => {
                o.image_path = Some(PathBuf::from(next_arg(&args, &mut i, "--image <IMG>")?));
            }
            "--build-uefi" => {
                o.build_uefi = true;
                while let Some(nxt) = args.get(i + 1) {
                    if nxt.starts_with('-') {
                        break;
                    }
                    i += 1;
                    o.uefi_models.push(PathBuf::from(nxt));
                }
            }
            "--skip-compile" => o.skip_compile = true,
            other if !other.starts_with('-') && o.build_uefi => {
                o.uefi_models.push(PathBuf::from(other));
            }
            other if !other.starts_with('-') && o.initial_model.is_none() => {
                o.initial_model = Some(PathBuf::from(other));
            }
            other => {
                return Err(format!("Unknown or unexpected argument: {}", other));
            }
        }
        i += 1;
    }
    Ok(o)
}

fn detect_runtime_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(d) = explicit {
        return d;
    }
    if let Ok(home_dir) = env::var("NANOJSLLM_HOME") {
        let p = PathBuf::from(home_dir);
        if p.join("nanojsllm.js").is_file() {
            return p;
        }
    }
    if let Ok(cwd) = env::current_dir() {
        if cwd.join("nanojsllm.js").is_file() {
            return cwd;
        }
        if let Some(p) = cwd.parent() {
            if p.join("nanojsllm.js").is_file() {
                return p.to_path_buf();
            }
        }
    }
    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..5 {
            if let Some(dir) = cur {
                if dir.join("nanojsllm.js").is_file() {
                    return dir.to_path_buf();
                }
                cur = dir.parent();
            }
        }
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = env::var("XDG_DATA_HOME") {
            let p = PathBuf::from(xdg).join("nanojsllm");
            if p.join("nanojsllm.js").is_file() {
                return p;
            }
        }
        if let Ok(home) = env::var("HOME") {
            let p = PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("nanojsllm");
            if p.join("nanojsllm.js").is_file() {
                return p;
            }
        }
        for sys_dir in ["/usr/local/share/nanojsllm", "/usr/share/nanojsllm"] {
            let p = PathBuf::from(sys_dir);
            if p.join("nanojsllm.js").is_file() {
                return p;
            }
        }
    }
    env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

fn gen_session_token() -> String {
    let ns = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = std::process::id();
    let seed = format!("nano-shell-{}-{}-{:p}", ns, pid, &pid as *const u32);
    sha256::hex_digest(seed.as_bytes())[..32].to_string()
}

fn print_help() {
    println!(
        "NanoJSLLM-Shell v{} (Zero-Chrome Native Rust Dedicated Browser Engine + Embeddable SDK)\n\
         \n\
         Usage:\n\
           nanojsllm-shell [OPTIONS] [MODEL_PATH]\n\
         \n\
         Default (no --web / --headless):\n\
           Opens the 100% native zero-Chrome Rust browser-like dedicated engine window\n\
           (ZERO Edge, ZERO Chrome, ZERO WebView2, ZERO external crates; 7 tabs, 30 languages).\n\
         \n\
         Dedicated Engine & GUI Options:\n\
           --tui                          Force full-parity interactive terminal engine (Linux/macOS/Windows)\n\
           --model <FILE>                 Auto-load model in the native engine window\n\
           --page <NAME>                  Initial tab: chat | code | editor | multi | models | engine | update\n\
           --lang <CODE>                  UI language code (30 languages, e.g. ja, en, zh, ko, de, fr)\n\
           --dark / --light               Force dark or light theme\n\
           --screenshot <BMP_PATH>        Capture native GUI screenshot (with --smoke-test)\n\
           --smoke-test                   Open native Win32 GUI, verify all 7 tabs & 0 Chrome procs, then exit\n\
           --native-run <GGUF> <PROMPT>   Run pure-Rust AVX2+F16C direct GGUF inference (0 JS, 0 Node, 0 Chrome)\n\
           --lora <PATH[:SCALE]>          Attach runtime GGUF/PEFT Safetensors LoRA adapter (repeatable)\n\
           --daemon-run <FILE> <PROMPT>   Run zero-Chrome NanoJSLLM headless daemon (MoE / .photon / all 28 quants)\n\
           --max <N>                      Max tokens for --native-run / --daemon-run (default: 64)\n\
           --temp <FLOAT>                 Sampling temperature >= 0.0 (default: 0.0 greedy)\n\
           --kv-quant <FMT>               KV cache format: f32 | q8 | k8v4 (default: f32)\n\
           --routing <MODE>               Routing mode: exact | det | cold-safe | prior (default: exact)\n\
           --preflight <FILE>             Run instant (<3ms) GGUF/PHOTON structural preflight & 3-tier plan\n\
           --gpu                          Probe OS GPU/VRAM (standalone) OR enable zero-crate CUDA GPU offload (with --native-run/--serve)\n\
           --gpu-reserve <MB>             VRAM safety reserve in MB for CUDA GPU offload (default: 512)\n\
           --bench                        Run native Rust AVX2+FMA multi-threaded GEMV benchmark\n\
           --bench-quant                  Run 16-dtype AVX2 integer Q8xQ8 + M=8 batched prefill benchmark\n\
           --backends                     List available CUDA Tensor Core, Metal, Vulkan SPIR-V & CPU SIMD backends\n\
           --draft <GGUF>                 Attach standalone small draft or Gemma-4 MTP speculative drafter\n\
           --mmproj <GGUF> --image <IMG>  Encode PNG/BMP/PPM image via Pure-Rust Vision mmproj encoder\n\
           --train-lora <GGUF> --data <F> Pure-Rust QLoRA/DoRA trainer (AdamW + RSLoRA + LoRA+, PEFT/GGUF export)\n\
           --out <PATH>                   Output adapter path (.safetensors or .gguf) for --train-lora\n\
           --lora-rank <N>                LoRA rank 1..64 for --train-lora (default: 8)\n\
           --epochs <N>                   Training epochs >= 1 for --train-lora (default: 20)\n\
           --lr <FLOAT>                   Learning rate > 0 for --train-lora (default: 0.005)\n\
           --no-dora                      Disable DoRA magnitude decomposition (standard LoRA only)\n\
           --mcp-server <GGUF>            Start zero-crate MCP 2025-03-26 JSON-RPC 2.0 server over stdio\n\
           --bench-cuda                   Run zero-crate NVIDIA CUDA PTX GPU benchmark (F32/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K)\n\
           --json-object                  Enforce RFC 8259 JSON object grammar on --native-run\n\
           --json-schema <JSON>           Enforce strict JSON Schema grammar on --native-run\n\
           --reasoning <LEVEL>            Reasoning effort control (off|none|low|medium|high|xhigh) on --native-run\n\
           --reasoning-budget <N>         Cap reasoning token budget (UTF-8-safe forced close) on --native-run\n\
           --pool-slots <N>               Prefix-aware LRU KV pool slot count for --serve (default: 4)\n\
           --save-logs <FILE>             Write redacted supervisor diagnostic ring buffer to file on exit\n\
         \n\
         Embeddable Server & Stdio Protocol:\n\
           --serve <GGUF>                 Start pure-Rust OpenAI-compatible HTTP/SSE server (/v1/chat/completions)\n\
           --bind <ADDR>                  Bind address for --serve (default: 127.0.0.1)\n\
           --port <PORT>                  TCP port for --serve / --headless / --web (default: 0 = auto)\n\
           --api-key <KEY>                Optional Bearer / X-API-Key authentication for --serve\n\
           --cors <ORIGIN>                Access-Control-Allow-Origin header for --serve (default: *)\n\
           --embed-stdio                  Start zero-Node pure-Rust NDJSON stdio inference protocol\n\
         \n\
         Zero-Rebuild NanoJSLLM Hot-Updater & Pure-Rust UEFI Builder:\n\
           --build-uefi [MODEL...]        Compile BOOTX64.EFI & build verified GPT+FAT32 ESP image (0 Node.js)\n\
           --skip-compile                 Skip BOOTX64.EFI recompile when running --build-uefi\n\
           --update <DIR|FILE|URL>        Atomically update NanoJSLLM runtime with SHA-256 & backup\n\
           --rebuild                      Rebuild nanojsllm.js from src/ natively in Rust (0 Node.js)\n\
           --rollback [SNAP_ID]           Restore previous NanoJSLLM runtime snapshot immediately\n\
         \n\
         Optional COOP/COEP WebGPU Server Modes:\n\
           --headless                     Run Rust NVMe + COOP/COEP HTTP/1.1 acceleration server only\n\
           --web                          Launch optional WebGPU browser UI against local COOP/COEP server\n\
           --runtime-dir <DIR>            Path containing nanojsllm.js (auto-detected)\n\
           --models-dir <DIR>             Extra folder to scan for .gguf / .photon / .safetensors\n\
           --cache-mb <MB>                Native 64-bit Rust RAM block cache cap (default: 2048)\n\
           --cache-dir <DIR>              Directory for Strata NVMe cache & update snapshots",
        env!("CARGO_PKG_VERSION")
    );
}

#[allow(dead_code)]
enum WebLaunch {
    WaitChild(Child),
    Detached,
}

#[cfg(windows)]
fn launch_optional_web_window(url: &str, profile_dir: &Path) -> Option<WebLaunch> {
    let _ = fs::create_dir_all(profile_dir);
    let candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ];
    let app_arg = format!("--app={}", url);
    let prof_arg = format!("--user-data-dir={}", profile_dir.to_string_lossy());
    for bin in candidates {
        if !Path::new(bin).is_file() {
            continue;
        }
        if let Ok(child) = Command::new(bin)
            .args([
                app_arg.as_str(),
                prof_arg.as_str(),
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-sync",
                "--disable-background-networking",
                "--enable-unsafe-webgpu",
                "--window-size=1400,920",
            ])
            .spawn()
        {
            return Some(WebLaunch::WaitChild(child));
        }
    }
    None
}

#[cfg(not(windows))]
fn has_unix_desktop_session() -> bool {
    #[cfg(target_os = "macos")]
    {
        env::var_os("SSH_CONNECTION").is_none() || env::var_os("DISPLAY").is_some()
    }
    #[cfg(not(target_os = "macos"))]
    {
        env::var_os("DISPLAY").map(|v| !v.is_empty()).unwrap_or(false)
            || env::var_os("WAYLAND_DISPLAY").map(|v| !v.is_empty()).unwrap_or(false)
    }
}

#[cfg(not(windows))]
fn launch_optional_web_window(url: &str, profile_dir: &Path) -> Option<WebLaunch> {
    let _ = fs::create_dir_all(profile_dir);
    let app_arg = format!("--app={}", url);
    let prof_arg = format!("--user-data-dir={}", profile_dir.to_string_lossy());
    let candidates = [
        "chromium",
        "chromium-browser",
        "google-chrome",
        "google-chrome-stable",
        "brave-browser",
        "microsoft-edge",
        "microsoft-edge-stable",
        "vivaldi",
        "vivaldi-stable",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        "/Applications/Vivaldi.app/Contents/MacOS/Vivaldi",
    ];
    for bin in candidates {
        if let Ok(child) = Command::new(bin)
            .args([
                app_arg.as_str(),
                prof_arg.as_str(),
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-extensions",
                "--disable-sync",
                "--enable-unsafe-webgpu",
                "--window-size=1400,920",
            ])
            .spawn()
        {
            return Some(WebLaunch::WaitChild(child));
        }
    }
    #[cfg(target_os = "macos")]
    if Command::new("open").arg(url).spawn().is_ok() {
        return Some(WebLaunch::Detached);
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    if has_unix_desktop_session() && Command::new("xdg-open").arg(url).spawn().is_ok() {
        return Some(WebLaunch::Detached);
    }
    None
}

fn run_poc_bench_cli(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    kv_quant_str: &str,
    use_gpu: bool,
    gpu_reserve_mb: usize,
) -> i32 {
    let t0 = std::time::Instant::now();
    let model = match native_llm::NativeModel::load_gguf(model_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[PoC Bench Error] {}", e);
            return 1;
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    if use_gpu {
        match model.enable_cuda(gpu_reserve_mb) {
            Ok(msg) => println!("[PoC Bench CUDA] {}", msg),
            Err(e) => eprintln!("[PoC Bench CUDA Unavailable] {}", e),
        }
    }
    let caps = simd::detect_cpu();
    let kvq = native_spec::KvQuant::parse(kv_quant_str);
    let ids = model.format_prompt(prompt);
    println!(
        "=== NanoJSLLM Proof-of-Concept Research Suite ({} | {}T | kv={} | max={} tok) ===",
        caps.isa, caps.threads, kvq.as_str(), max_tokens
    );
    println!(
        "Model: {} ({}, L={} D={} V={} MoE={}) loaded in {:.1} ms | prompt={} tok",
        model.name, model.arch, model.layers, model.dim, model.vocab, model.is_moe, load_ms, ids.len()
    );

    // Pre-build Full-Dim TurboQuant 1-Bit Hadamard XNOR-POPCNT LM-Head Index ONCE and time it
    let t_sk = std::time::Instant::now();
    let has_sk = model.get_sketch_head_index().is_some();
    let sk_build_ms = t_sk.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Full-Dim TurboQuant 1-Bit Hadamard XNOR-POPCNT LM-Head: {} (built in {:.1} ms)",
        if has_sk { "READY" } else { "SKIP" },
        sk_build_ms
    );

    let sample = native_spec::SampleParams::default();
    // Fair warm-up pass so OS mmap pages are equally warm across all A/B/C/D cases
    {
        let mut warm = native_llm::NativeSession::new(&model, kvq);
        let _ = model.generate_with_session(&mut warm, &ids, max_tokens.min(16), &sample, |_| true);
    }

    let cases: [(&str, native_llm::PocConfig); 5] = [
        (
            "Baseline (Exact + Win32 Prefetch)         ",
            native_llm::PocConfig {
                win_prefetch: true,
                exact_cs_head: false,
                sketch_head_k: 0,
                moe_spec_shortlist: false,
                moe_mass_tau: 0.0,
                moe_max_k: 0,
            },
        ),
        (
            "PoC-A: 1-Bit Hadamard POPCNT Head (Top-1K)",
            native_llm::PocConfig {
                win_prefetch: true,
                exact_cs_head: false,
                sketch_head_k: 1024,
                moe_spec_shortlist: false,
                moe_mass_tau: 0.0,
                moe_max_k: 0,
            },
        ),
        (
            "PoC-B: 1-Bit POPCNT MoE-Spec (100% Exact) ",
            native_llm::PocConfig {
                win_prefetch: true,
                exact_cs_head: false,
                sketch_head_k: 0,
                moe_spec_shortlist: true,
                moe_mass_tau: 0.0,
                moe_max_k: 0,
            },
        ),
        (
            "PoC-C: Top-6 MoE + 1-Bit POPCNT LM-Head   ",
            native_llm::PocConfig {
                win_prefetch: true,
                exact_cs_head: false,
                sketch_head_k: 1024,
                moe_spec_shortlist: false,
                moe_mass_tau: 0.0,
                moe_max_k: 6,
            },
        ),
        (
            "PoC-D: Top-4 MoE + 1-Bit POPCNT (Extreme!)",
            native_llm::PocConfig {
                win_prefetch: true,
                exact_cs_head: false,
                sketch_head_k: 1024,
                moe_spec_shortlist: false,
                moe_mass_tau: 0.0,
                moe_max_k: 4,
            },
        ),
    ];

    let mut baseline_text = String::new();
    for (idx, (label, poc)) in cases.iter().enumerate() {
        let mut sess = native_llm::NativeSession::new(&model, kvq);
        sess.poc = *poc;
        let (txt, _, st) = model.generate_with_session(&mut sess, &ids, max_tokens, &sample, |_| true);
        if idx == 0 {
            baseline_text = txt.clone();
        }
        let exact_match = if txt == baseline_text { "EXACT-MATCH" } else { "APPROX-DIFF" };
        let preview: String = txt.replace('\n', " ").chars().take(28).collect();
        println!(
            "  {} | pf={:5.1}ms | dec={:6.1}ms | {:6.2} tok/s | head_skip={:4.1}% | exp={:4.2} | spec={:2}/{:2} | {} | \"{}\"",
            label,
            st.prefill_ms,
            st.decode_ms,
            st.tok_per_sec,
            st.cs_head_skip_pct,
            st.avg_active_experts,
            st.spec_accepted,
            st.spec_proposed,
            exact_match,
            preview
        );
    }
    0
}

fn run_native_cli(
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    kv_quant: &str,
    temperature: f32,
    use_gpu: bool,
    gpu_reserve_mb: usize,
    json_object: bool,
    json_schema: Option<&str>,
    reasoning_effort: Option<&str>,
    reasoning_budget: Option<usize>,
    loras: &[(PathBuf, f32)],
) -> i32 {
    let t0 = std::time::Instant::now();
    let m = match NativeModel::load_gguf(model_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("[Rust Native Load Error] {}", e);
            return 1;
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let gpu_msg = if use_gpu {
        let tg = std::time::Instant::now();
        match m.enable_cuda(gpu_reserve_mb) {
            Ok(msg) => format!(" | CUDA: {} ({:.0} ms)", msg, tg.elapsed().as_secs_f64() * 1000.0),
            Err(e) => format!(" | CUDA unavailable ({})", e),
        }
    } else {
        String::new()
    };
    println!(
        "[Rust Native Engine | 0 Chrome | 0 Node | {} {}T] Loaded {} ({}, L={} D={} V={} ctx={}) in {:.1} ms{}",
        simd::detect_cpu().isa,
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        m.name,
        m.arch,
        m.layers,
        m.dim,
        m.vocab,
        m.ctx,
        load_ms,
        gpu_msg
    );
    let mut grammar_opt = if let Some(s) = json_schema {
        match grammar::JsonGrammarState::from_schema_str(s) {
            Ok(g) => Some(g),
            Err(e) => {
                eprintln!("[JSON Schema Error] {}", e);
                return 2;
            }
        }
    } else if json_object {
        Some(grammar::JsonGrammarState::json_object())
    } else {
        None
    };
    let disabled = reasoning_budget == Some(0)
        || matches!(
            reasoning_effort,
            Some(r)
                if matches!(
                    r.trim().to_ascii_lowercase().as_str(),
                    "off" | "none" | "0" | "false" | "disabled"
                )
        );
    let eff_reasoning_effort: Option<&str> = if disabled {
        Some("none")
    } else if reasoning_effort.is_some() {
        reasoning_effort
    } else if reasoning_budget.map_or(false, |b| b > 0) && m.is_atem_model() {
        Some("low")
    } else {
        None
    };
    let ids = m.format_prompt_with_reasoning(prompt, eff_reasoning_effort, false);
    let mut sess = native_llm::NativeSession::new(&m, native_spec::KvQuant::parse(kv_quant));
    if let Some(b) = reasoning_budget {
        if b > 0 && !disabled {
            sess.set_reasoning_budget(&m, Some(b));
        }
    }
    for (lp, sc) in loras {
        match native_lora::LoraAdapter::load_from_file(lp) {
            Ok(ad) => {
                println!(
                    "[Rust LoRA Attached] {} (r={} alpha={:.1} rslora={} modules={} scale={:.2})",
                    ad.name, ad.rank, ad.alpha, ad.rslora, ad.modules.len(), sc
                );
                sess.attach_lora(Arc::new(ad), *sc);
            }
            Err(e) => {
                eprintln!("[Rust LoRA Error] {}: {}", lp.display(), e);
                return 3;
            }
        }
    }
    let mut sp = native_spec::SampleParams::default();
    sp.temperature = temperature;
    let constraint: Option<&mut dyn native_llm::TokenConstraint> = grammar_opt
        .as_mut()
        .map(|g| g as &mut dyn native_llm::TokenConstraint);
    let (_txt, _logits, st) = m.generate_with_session_constrained(
        &mut sess,
        &ids,
        max_tokens,
        &sp,
        constraint,
        |piece| {
            print!("{}", piece);
            let _ = io::stdout().flush();
            true
        },
    );
    println!(
        "\n[Rust Native Done] prompt={} tok ({:.1} ms) | gen={} tok ({:.1} ms) | {:.2} tok/s | kv={} | spec={}/{} | rss={:.1} MB",
        st.prompt_tokens,
        st.prefill_ms,
        st.gen_tokens,
        st.decode_ms,
        st.tok_per_sec,
        st.kv_quant,
        st.spec_accepted,
        st.spec_proposed,
        supervisor::process_rss_mb()
    );
    0
}

fn run_daemon_cli(
    runtime_dir: PathBuf,
    cache_dir: PathBuf,
    model_path: &Path,
    prompt: &str,
    max_tokens: usize,
    routing: &str,
    kv_quant: &str,
    temperature: f32,
) -> i32 {
    let (eng, rx) = UnifiedEngine::new(runtime_dir, cache_dir, || {});
    if let Err(e) = eng.ensure_daemon() {
        eprintln!("[Daemon Error] {}", e);
        return 1;
    }
    let lp = nano_bridge::LoadParams {
        routing: routing.to_string(),
        kv_quant: kv_quant.to_string(),
        ..Default::default()
    };
    eng.load_model_with_opts(EngineKind::NanoJsLlm, model_path, &lp);
    let mut exit_code = 0;
    while let Ok(ev) = rx.recv() {
        match ev {
            EngineEvent::Ready { version, detail, .. } => {
                println!("[Zero-Chrome NanoJSLLM Daemon v{}] {}", version, detail);
            }
            EngineEvent::Progress { pct, message } => {
                if pct == 100 || pct % 25 == 0 {
                    eprintln!("[{}%] {}", pct, message);
                }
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
                ..
            } => {
                println!(
                    "[Loaded] {} ({}, L={} D={} V={} ctx={}) in {:.0} ms | {}",
                    name, kind, layers, dim, vocab, ctx, ms, detail
                );
                eng.send_chat(vec![("user".to_string(), prompt.to_string())], max_tokens, temperature);
            }
            EngineEvent::Delta(t) => {
                print!("{}", t);
                let _ = io::stdout().flush();
            }
            EngineEvent::Done {
                tokens,
                ttft_ms,
                total_ms,
                tok_per_sec,
                ..
            } => {
                println!(
                    "\n[Zero-Chrome NanoJSLLM Done] gen={} tok | TTFT {:.0} ms | {:.2} tok/s | total {:.0} ms",
                    tokens, ttft_ms, tok_per_sec, total_ms
                );
                break;
            }
            EngineEvent::Error(e) => {
                eprintln!("[Error] {}", e);
                exit_code = 1;
                break;
            }
            _ => {}
        }
    }
    eng.stop_daemon();
    exit_code
}

fn flush_save_logs(path: Option<&Path>) -> bool {
    let Some(log_out) = path else {
        return true;
    };
    let hdr = format!("NanoJSLLM Diagnostic Report ({})", supervisor::utc_timestamp_iso());
    match supervisor::global_diag().save_report(log_out, &hdr) {
        Ok(()) => {
            println!("[LOGS SAVED] {}", log_out.display());
            true
        }
        Err(e) => {
            eprintln!("[LOG SAVE ERROR] {}", e);
            false
        }
    }
}

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    // Only attach to an existing parent console when CLI arguments are provided and stdio isn't already piped.
    // Launching the GUI by double-clicking the executable NEVER allocates or flashes a console window.
    if env::args_os().len() <= 1 {
        return;
    }
    const ATTACH_PARENT_PROCESS: u32 = 0xFFFF_FFFF;
    const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
    extern "system" {
        fn GetStdHandle(n_std_handle: u32) -> isize;
        fn AttachConsole(dw_process_id: u32) -> i32;
    }
    unsafe {
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        if h == 0 || h == -1 {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

fn main() {
    #[cfg(windows)]
    attach_parent_console_if_cli();
    let _ = supervisor::init_kill_on_close_job();
    let opts = match parse_args() {
        Ok(o) => o,
        Err(e) => {
            eprintln!("[CLI Error] {}\nRun with --help for usage.", e);
            std::process::exit(2);
        }
    };
    let log_out_path = opts.save_logs.clone();
    if opts.help {
        print_help();
        return;
    }
    if opts.backends {
        for b in gpu_backend::list_available_backends() {
            println!(
                "{:<6} | {} | VRAM={} MB | {}",
                b.kind.as_str(),
                b.device_name,
                b.vram_mb,
                b.features
            );
        }
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }
    if opts.mmproj_path.is_some() != opts.image_path.is_some() {
        eprintln!("[CLI Error] --mmproj and --image must be provided together");
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(2);
    }
    if opts.draft_path.is_some() && opts.native_run.is_none() {
        eprintln!("[CLI Error] --draft requires --native-run <GGUF> <PROMPT>");
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(2);
    }
    if opts.train_data.is_some() && opts.train_lora.is_none() {
        eprintln!("[CLI Error] --data requires --train-lora <GGUF>");
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(2);
    }
    if opts.train_out.is_some() && opts.train_lora.is_none() && !opts.build_uefi {
        eprintln!("[CLI Error] --out requires --train-lora <GGUF> or --build-uefi");
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(2);
    }
    if let Some(ref mcp_model_p) = opts.mcp_server {
        let model = match NativeModel::load_gguf(mcp_model_p) {
            Ok(m) => Arc::new(m),
            Err(e) => {
                eprintln!("[MCP Server Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        };
        if opts.use_gpu {
            let reserve = if opts.gpu_reserve_mb > 0 { opts.gpu_reserve_mb } else { 512 };
            let _ = model.enable_cuda(reserve);
        }
        if let Err(e) = mcp::run_mcp_stdio(model, native_spec::KvQuant::parse(&opts.kv_quant)) {
            eprintln!("[MCP Server Error] {}", e);
            let _ = flush_save_logs(log_out_path.as_deref());
            std::process::exit(1);
        }
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }
    if let Some(ref train_model_p) = opts.train_lora {
        let Some(ref data_p) = opts.train_data else {
            eprintln!("[Train Error] --train-lora requires --data <JSONL/TXT>");
            let _ = flush_save_logs(log_out_path.as_deref());
            std::process::exit(2);
        };
        let out_p = opts
            .train_out
            .clone()
            .unwrap_or_else(|| PathBuf::from("adapter_model.safetensors"));
        let model = match NativeModel::load_gguf(train_model_p) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[Train Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        };
        if opts.use_gpu {
            let reserve = if opts.gpu_reserve_mb > 0 { opts.gpu_reserve_mb } else { 512 };
            let _ = model.enable_cuda(reserve);
        }
        let raw = match fs::read_to_string(data_p) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[Train Error] read data failed: {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        };
        let samples = native_train::parse_training_data(&raw);
        let rank_clamped = opts.train_rank.clamp(1, 64);
        let cfg = native_train::TrainConfig {
            rank: rank_clamped,
            alpha: (rank_clamped * 2) as f32,
            dora: opts.train_dora,
            lr: opts.train_lr,
            epochs: opts.train_epochs.max(1),
            ..native_train::TrainConfig::default()
        };
        match native_train::train_qlora_dora(&model, &samples, &cfg) {
            Ok(tr) => {
                let save_res = if out_p
                    .extension()
                    .and_then(|s| s.to_str())
                    .map(|e| e.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
                {
                    tr.save_gguf(&out_p)
                } else {
                    tr.save_safetensors(&out_p)
                };
                if let Err(e) = save_res {
                    eprintln!("[Train Save Error] {}", e);
                    let _ = flush_save_logs(log_out_path.as_deref());
                    std::process::exit(1);
                }
                println!(
                    "[QLoRA/DoRA Complete] samples={} tokens={} epochs={} rank={} dora={} loss {:.4} -> {:.4} ({:.1} ms) saved={}",
                    tr.report.samples,
                    tr.report.target_tokens,
                    tr.report.epochs,
                    tr.report.rank,
                    tr.report.dora,
                    tr.report.initial_loss,
                    tr.report.final_loss,
                    tr.report.elapsed_ms,
                    out_p.display()
                );
                let _ = flush_save_logs(log_out_path.as_deref());
                return;
            }
            Err(e) => {
                eprintln!("[Train Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        }
    }
    if let (Some(ref mm_p), Some(ref img_p)) = (&opts.mmproj_path, &opts.image_path) {
        match (
            native_vision::VisionModel::load_gguf(mm_p),
            native_vision::RgbImage::load_file(img_p),
        ) {
            (Ok(vm), Ok(img)) => {
                let t0 = std::time::Instant::now();
                let (ntok, odim, emb) = vm.encode_image(&img, None);
                println!(
                    "[Vision mmproj] projector={} img={}x{} -> {} visual tokens x {} dim ({} floats, {:.1} ms)",
                    vm.projector_type,
                    img.width,
                    img.height,
                    ntok,
                    odim,
                    emb.len(),
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                if opts.native_run.is_none() {
                    let _ = flush_save_logs(log_out_path.as_deref());
                    return;
                }
                eprintln!("[Vision Note] Continuing --native-run with text prompt (visual embedding injection is pending LLM multimodal bridge)");
            }
            (Err(e), _) | (_, Err(e)) => {
                eprintln!("[Vision Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        }
    }
    if let Some((ref mpath, ref tok_csv)) = opts.dump_logits {
        let mut toks: Vec<usize> = Vec::new();
        for part in tok_csv.split(',').filter(|s| !s.trim().is_empty()) {
            match part.trim().parse::<usize>() {
                Ok(t) => toks.push(t),
                Err(_) => {
                    eprintln!("[DumpLogits Error] Invalid token ID '{}'", part.trim());
                    std::process::exit(1);
                }
            }
        }
        if toks.is_empty() {
            eprintln!("[DumpLogits Error] Empty token list");
            std::process::exit(1);
        }
        match native_llm::NativeModel::load_gguf(mpath) {
            Ok(m) => {
                if m.vocab == 0 || toks.iter().any(|&t| t >= m.vocab) {
                    eprintln!("[DumpLogits Error] Token ID out of bounds for vocab={}", m.vocab);
                    std::process::exit(1);
                }
                let (_hidden, logits) = m.forward_hidden_and_logits(&toks);
                if logits.len() < m.vocab {
                    eprintln!("[DumpLogits Error] Empty logits returned");
                    std::process::exit(1);
                }
                let last = &logits[logits.len() - m.vocab..];
                let vals: Vec<String> = last
                    .iter()
                    .map(|&v| if v.is_finite() { format!("{:.7}", v) } else { "null".to_string() })
                    .collect();
                println!("{{\"runtime\":\"rust\",\"logits\":[{}]}}", vals.join(","));
                return;
            }
            Err(e) => {
                eprintln!("[DumpLogits Error] {}", e);
                std::process::exit(1);
            }
        }
    }
    if opts.build_uefi {
        let rt_dir = detect_runtime_dir(opts.runtime_dir.clone());
        let mut models = opts.uefi_models.clone();
        if let Some(ref m) = opts.initial_model {
            if !models.contains(m) {
                models.push(m.clone());
            }
        }
        let t0 = std::time::Instant::now();
        if !opts.skip_compile {
            println!("[UEFI Pure-Rust Zero-Node] Compiling #![no_std] NanoJSLLM-UEFI (BOOTX64.EFI)...");
        }
        match uefi_builder::build_all(&rt_dir, &models, opts.train_out.as_deref(), opts.skip_compile) {
            Ok(out) => {
                println!(
                    "[UEFI] PE32+ Verified: {} ({:.1} KB, machine=0x{:x}, subsystem={} EFI_APP, imports={}, relocs={} B, sha256={}...)",
                    out.efi_path.display(),
                    (out.pe.size as f64) / 1024.0,
                    out.pe.machine,
                    out.pe.subsystem,
                    out.pe.import_sz,
                    out.pe.reloc_sz,
                    &out.pe.sha256[..16]
                );
                println!(
                    "[UEFI] Bootable GPT+FAT32 ESP Verified: {} ({:.2} MB, SPC={}, BOOTX64.EFI + config.ini + {} model(s), Primary+Backup GPT + FAT1/2 + LFN + SHA256 OK, {:.2}s, 0 Node.js)",
                    out.esp.img_path.display(),
                    (out.esp.img_size as f64) / 1048576.0,
                    out.esp.spc,
                    out.esp.models.len(),
                    t0.elapsed().as_secs_f64()
                );
                let _ = flush_save_logs(log_out_path.as_deref());
                return;
            }
            Err(e) => {
                eprintln!("[UEFI Build Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        }
    }
    if opts.embed_stdio {
        let code = openai_api::run_embed_stdio_with_opts(opts.use_gpu, opts.gpu_reserve_mb, &opts.loras);
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(code);
    }
    if let Some(ref serve_p) = opts.serve_model {
        let srv_ssd_dir = opts
            .cache_dir
            .clone()
            .unwrap_or_else(|| detect_runtime_dir(opts.runtime_dir.clone()).join(".nano-shell"))
            .join("server-kv");
        let cfg = openai_api::ServeConfig {
            model_path: serve_p.clone(),
            bind_addr: opts.bind_addr.clone(),
            port: opts.port,
            kv_quant: native_spec::KvQuant::parse(&opts.kv_quant),
            api_key: opts.api_key.clone(),
            cors_origin: opts.cors_origin.clone(),
            use_gpu: opts.use_gpu,
            gpu_reserve_mb: opts.gpu_reserve_mb,
            pool_slots: opts.pool_slots,
            ssd_cache_dir: Some(srv_ssd_dir),
            loras: opts.loras.clone(),
        };
        match openai_api::spawn_openai_server(cfg) {
            Ok(srv) => {
                let gpu_tag = srv
                    .state
                    .model
                    .cuda_status()
                    .map(|(n, p, _)| format!(" gpu={}({}MB)", n, p))
                    .unwrap_or_default();
                let actual_slots = srv
                    .state
                    .pool
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .slot_count();
                println!(
                    "[NANOJSLLM OPENAI SERVER READY] http://{}:{}/v1/chat/completions (model={} kv={} slots={}{})",
                    opts.bind_addr,
                    srv.port,
                    srv.state.model.name,
                    srv.state.kv_quant.as_str(),
                    actual_slots,
                    gpu_tag
                );
                let _ = io::stdout().flush();
                let _ = srv.handle.join();
                let _ = flush_save_logs(log_out_path.as_deref());
                return;
            }
            Err(e) => {
                eprintln!("[OpenAI Server Error] {}", e);
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(1);
            }
        }
    }
    if let Some(ref pf_path) = opts.preflight {
        let rep = gguf_preflight::inspect_model(pf_path);
        println!("{}", rep.format_human());
        let _ = flush_save_logs(log_out_path.as_deref());
        if !rep.ok {
            std::process::exit(1);
        }
        return;
    }
    if opts.bench_cuda {
        println!("{}", cuda_gpu::run_cuda_bench_report(4096, 4096, 16));
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }
    if opts.bench_quant {
        println!("{}", simd_q8::run_quant_bench_report(2560, 2560, 8));
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }
    if let Some((ref model_p, ref prompt)) = opts.bench_poc {
        let code = run_poc_bench_cli(
            model_p,
            prompt,
            opts.max_tokens.clamp(8, 256),
            &opts.kv_quant,
            opts.use_gpu,
            opts.gpu_reserve_mb,
        );
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(code);
    }
    if let Some((ref model_p, ref prompt)) = opts.native_run {
        if let Some(ref draft_p) = opts.draft_path {
            if !opts.loras.is_empty() || opts.json_object || opts.json_schema.is_some() {
                eprintln!("[Draft Warning] --draft cannot be combined with --lora / --json-object / --json-schema; using standard decode");
            } else {
                let kvq = native_spec::KvQuant::parse(&opts.kv_quant);
                match native_draft::NativeDrafter::load_auto(draft_p, kvq, 4) {
                    Ok(native_draft::NativeDrafter::DFlash { drafter, mut session }) => {
                        let t0 = std::time::Instant::now();
                        let target = match NativeModel::load_gguf(model_p) {
                            Ok(m) => Arc::new(m),
                            Err(e) => {
                                eprintln!("[Native Draft Error] {}", e);
                                let _ = flush_save_logs(log_out_path.as_deref());
                                std::process::exit(1);
                            }
                        };
                        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        let mut gpu_msg = String::new();
                        if opts.use_gpu {
                            let reserve = if opts.gpu_reserve_mb > 0 { opts.gpu_reserve_mb } else { 512 };
                            if let Ok(msg) = target.enable_cuda(reserve) {
                                let df_gpu = drafter.enable_cuda();
                                gpu_msg = format!(" | CUDA: {} + DFlash(gpu={})", msg, df_gpu);
                            }
                        }
                        println!(
                            "[Rust Native + DFlash Block-Diffusion] Target={} (L={} D={}) + Drafter={} (L={} B={} taps={:?}) in {:.1} ms{}",
                            target.name,
                            target.layers,
                            target.dim,
                            drafter.name,
                            drafter.layers_cnt,
                            drafter.block_size,
                            drafter.target_layers,
                            load_ms,
                            gpu_msg
                        );
                        let mut t_sess = native_llm::NativeSession::new(&target, kvq);
                        let r_dis = opts.reasoning_budget == Some(0)
                            || opts.reasoning_effort.as_deref() == Some("none");
                        let eff_r = if r_dis {
                            Some("none")
                        } else if opts.reasoning_effort.is_some() {
                            opts.reasoning_effort.as_deref()
                        } else if opts.reasoning_budget.map_or(false, |b| b > 0) && target.is_atem_model() {
                            Some("low")
                        } else {
                            None
                        };
                        if let Some(b) = opts.reasoning_budget {
                            if b > 0 && !r_dis {
                                t_sess.set_reasoning_budget(&target, Some(b));
                            }
                        }
                        let prompt_ids = target.format_prompt_with_reasoning(prompt, eff_r, false);
                        let mut sp = native_spec::SampleParams::default();
                        sp.temperature = opts.temperature;
                        let (_txt, st) = native_draft::generate_with_dflash_draft(
                            &target,
                            &mut t_sess,
                            &drafter,
                            &mut session,
                            &prompt_ids,
                            opts.max_tokens,
                            &sp,
                            |p| {
                                print!("{}", p);
                                let _ = io::stdout().flush();
                                true
                            },
                        );
                        let acc_pct = if st.spec_proposed > 0 {
                            (st.spec_accepted as f64) * 100.0 / (st.spec_proposed as f64)
                        } else {
                            0.0
                        };
                        println!(
                            "\n[DFlash Speculative Done] prompt={} tok ({:.1} ms) | gen={} tok ({:.1} ms) | {:.2} tok/s | spec={}/{} ({:.1}% accept) | rss={:.1} MB",
                            st.prompt_tokens,
                            st.prefill_ms,
                            st.gen_tokens,
                            st.decode_ms,
                            st.tok_per_sec,
                            st.spec_accepted,
                            st.spec_proposed,
                            acc_pct,
                            supervisor::process_rss_mb()
                        );
                        let _ = flush_save_logs(log_out_path.as_deref());
                        return;
                    }
                    Ok(native_draft::NativeDrafter::Standalone { model: draft_m, mut session, draft_k }) => {
                        let target = match NativeModel::load_gguf(model_p) {
                            Ok(m) => Arc::new(m),
                            Err(e) => {
                                eprintln!("[Native Draft Error] {}", e);
                                let _ = flush_save_logs(log_out_path.as_deref());
                                std::process::exit(1);
                            }
                        };
                        if opts.use_gpu {
                            let reserve = if opts.gpu_reserve_mb > 0 { opts.gpu_reserve_mb } else { 512 };
                            let _ = target.enable_cuda(reserve);
                            let _ = draft_m.enable_cuda(reserve);
                        }
                        let mut t_sess = native_llm::NativeSession::new(&target, kvq);
                        let r_dis = opts.reasoning_budget == Some(0)
                            || opts.reasoning_effort.as_deref() == Some("none");
                        let eff_r = if r_dis {
                            Some("none")
                        } else if opts.reasoning_effort.is_some() {
                            opts.reasoning_effort.as_deref()
                        } else if opts.reasoning_budget.map_or(false, |b| b > 0) && target.is_atem_model() {
                            Some("low")
                        } else {
                            None
                        };
                        if let Some(b) = opts.reasoning_budget {
                            if b > 0 && !r_dis {
                                t_sess.set_reasoning_budget(&target, Some(b));
                            }
                        }
                        let prompt_ids = target.format_prompt_with_reasoning(prompt, eff_r, false);
                        let mut sp = native_spec::SampleParams::default();
                        sp.temperature = opts.temperature;
                        let (_txt, st) = native_draft::generate_with_standalone_draft(
                            &target,
                            &mut t_sess,
                            &draft_m,
                            &mut session,
                            &prompt_ids,
                            opts.max_tokens,
                            draft_k,
                            &sp,
                            |p| {
                                print!("{}", p);
                                let _ = io::stdout().flush();
                                true
                            },
                        );
                        println!(
                            "\n[Speculative Draft] gen={} spec={}/{} ({:.1} tok/s)",
                            st.gen_tokens, st.spec_accepted, st.spec_proposed, st.tok_per_sec
                        );
                        let _ = flush_save_logs(log_out_path.as_deref());
                        return;
                    }
                    Ok(native_draft::NativeDrafter::Mtp(mtp)) => {
                        let target = match NativeModel::load_gguf(model_p) {
                            Ok(m) => Arc::new(m),
                            Err(e) => {
                                eprintln!("[Native Draft Error] {}", e);
                                let _ = flush_save_logs(log_out_path.as_deref());
                                std::process::exit(1);
                            }
                        };
                        if opts.use_gpu {
                            let reserve = if opts.gpu_reserve_mb > 0 { opts.gpu_reserve_mb } else { 512 };
                            let _ = target.enable_cuda(reserve);
                        }
                        println!(
                            "[MTP Drafter Loaded] arch={} layers={} hidden={} target_dim={}",
                            mtp.arch, mtp.layers, mtp.hidden_dim, mtp.target_dim
                        );
                        let mut t_sess = native_llm::NativeSession::new(&target, kvq);
                        let r_dis = opts.reasoning_budget == Some(0)
                            || opts.reasoning_effort.as_deref() == Some("none");
                        let eff_r = if r_dis {
                            Some("none")
                        } else if opts.reasoning_effort.is_some() {
                            opts.reasoning_effort.as_deref()
                        } else if opts.reasoning_budget.map_or(false, |b| b > 0) && target.is_atem_model() {
                            Some("low")
                        } else {
                            None
                        };
                        if let Some(b) = opts.reasoning_budget {
                            if b > 0 && !r_dis {
                                t_sess.set_reasoning_budget(&target, Some(b));
                            }
                        }
                        let prompt_ids = target.format_prompt_with_reasoning(prompt, eff_r, false);
                        let mut sp = native_spec::SampleParams::default();
                        sp.temperature = opts.temperature;
                        let (_txt, st) = native_draft::generate_with_mtp_draft(
                            &target,
                            &mut t_sess,
                            &mtp,
                            &prompt_ids,
                            opts.max_tokens,
                            4,
                            &sp,
                            |p| {
                                print!("{}", p);
                                let _ = io::stdout().flush();
                                true
                            },
                        );
                        println!(
                            "\n[MTP Draft] gen={} spec={}/{} ({:.1} tok/s)",
                            st.gen_tokens, st.spec_accepted, st.spec_proposed, st.tok_per_sec
                        );
                        let _ = flush_save_logs(log_out_path.as_deref());
                        return;
                    }
                    Err(e) => {
                        eprintln!("[Draft Warning] {} (falling back to standard decode)", e);
                    }
                }
            }
        }
        let code = run_native_cli(
            model_p,
            prompt,
            opts.max_tokens,
            &opts.kv_quant,
            opts.temperature,
            opts.use_gpu,
            opts.gpu_reserve_mb,
            opts.json_object,
            opts.json_schema.as_deref(),
            opts.reasoning_effort.as_deref(),
            opts.reasoning_budget,
            &opts.loras,
        );
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(code);
    }
    let has_other_action = opts.update_target.is_some()
        || opts.rebuild
        || opts.rollback.is_some()
        || opts.headless
        || opts.web
        || opts.tui
        || opts.smoke_test
        || opts.initial_model.is_some()
        || opts.screenshot_path.is_some()
        || opts.daemon_run.is_some()
        || opts.bench;
    if opts.gpu_info && !has_other_action {
        let g = gpu_probe::probe_gpu();
        let c = simd::detect_cpu();
        println!(
            "CPU: {} ({}T) | GPU: {} | VRAM: {} MB total / {} MB free ({}% util) | CUDA={} Vulkan={} D3D12={}",
            c.isa, c.threads, g.name, g.vram_total_mb, g.vram_free_mb, g.util_pct, g.has_cuda, g.has_vulkan, g.has_dx12
        );
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }
    if opts.bench {
        let r = simd::run_micro_bench(2560, 2560, 12);
        println!(
            "NanoJSLLM-Shell Rust SIMD Bench: isa={} threads={} {}x{} x{} -> {:.2} ms ({:.2} GFLOP/s, {:.2} GB/s)",
            r.isa, r.threads, r.rows, r.cols, r.iters, r.ms, r.gflops, r.gbps
        );
        let _ = flush_save_logs(log_out_path.as_deref());
        return;
    }

    let runtime_dir = detect_runtime_dir(opts.runtime_dir);
    let shell_data = opts
        .cache_dir
        .unwrap_or_else(|| runtime_dir.join(".nano-shell"));

    if let Some((ref model_p, ref prompt)) = opts.daemon_run {
        let code = run_daemon_cli(
            runtime_dir,
            shell_data.join("ssd-cache"),
            model_p,
            prompt,
            opts.max_tokens,
            &opts.routing,
            &opts.kv_quant,
            opts.temperature,
        );
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(code);
    }

    if log_out_path.is_some() && !has_other_action {
        if !flush_save_logs(log_out_path.as_deref()) {
            std::process::exit(1);
        }
        return;
    }

    let updater = match RuntimeUpdater::new(runtime_dir.clone(), shell_data.join("backups")) {
        Ok(u) => u,
        Err(e) => {
            eprintln!("Failed initializing updater: {}", e);
            std::process::exit(1);
        }
    };

    if let Some(target) = opts.update_target {
        let res = if target.starts_with("https://") || target.starts_with("http://") {
            updater.apply_from_url(&target)
        } else {
            let p = Path::new(&target);
            if p.is_file() {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("nanojsllm.js");
                match fs::read(p) {
                    Ok(bytes) => updater.apply_single_file(name, &bytes, None),
                    Err(e) => {
                        eprintln!("Failed reading {}: {}", target, e);
                        std::process::exit(1);
                    }
                }
            } else {
                updater.apply_from_dir(p)
            }
        };
        println!(
            "[UPDATE {}] {} (version={} build={} backup={})",
            if res.ok { "OK" } else { "ERR" },
            res.message,
            res.version,
            res.build_id,
            res.backup_id
        );
        if !res.ok {
            std::process::exit(1);
        }
        return;
    }

    if opts.rebuild {
        let res = updater.rebuild_from_src();
        println!(
            "[REBUILD {}] {} (build={} backup={})",
            if res.ok { "OK" } else { "ERR" },
            res.message,
            res.build_id,
            res.backup_id
        );
        if !res.ok {
            std::process::exit(1);
        }
        return;
    }

    if let Some(snap) = opts.rollback {
        let res = updater.rollback(if snap.is_empty() { None } else { Some(snap.as_str()) });
        println!(
            "[ROLLBACK {}] {} (version={} build={})",
            if res.ok { "OK" } else { "ERR" },
            res.message,
            res.version,
            res.build_id
        );
        if !res.ok {
            std::process::exit(1);
        }
        return;
    }

    let nvme_hub = NvmeHub::new(opts.cache_mb);
    #[cfg(not(windows))]
    let auto_unix_desktop = !opts.headless
        && !opts.web
        && !opts.tui
        && !opts.smoke_test
        && has_unix_desktop_session();
    #[cfg(windows)]
    let auto_unix_desktop = false;

    // Pre-scan model dirs for server modes and non-Windows TUI (--models-dir support everywhere)
    if opts.headless || opts.web || auto_unix_desktop || cfg!(not(windows)) {
        let default_models = runtime_dir.join("model");
        if default_models.is_dir() {
            nvme_hub.scan_dir(&default_models);
        }
        if let Some(ref extra_dir) = opts.models_dir {
            nvme_hub.scan_dir(extra_dir);
        }
    }

    // DEFAULT MODE:
    // - Windows: 100% Zero-Chrome Native Win32 Dedicated Engine Window
    // - Linux/macOS/Unix: Full-Parity Interactive Engine when --tui / --smoke-test / headless SSH;
    //   or Desktop App Window backed by Rust NVMe + COOP/COEP server when desktop session is active
    //   (automatically falling back to Full-Parity Interactive Engine if no browser is installed).
    if !opts.headless && !opts.web && !auto_unix_desktop {
        let initial_tab = match opts.page.to_lowercase().as_str() {
            "code" | "agent" | "workspace" => 1,
            "editor" | "edit" => 2,
            "multi" | "council" | "mesh" => 3,
            "models" | "nvme" => 4,
            "engine" | "bench" => 5,
            "update" => 6,
            _ => 0,
        };
        let code = native_gui::run(GuiConfig {
            runtime_dir,
            cache_dir: shell_data.join("ssd-cache"),
            initial_model: opts.initial_model,
            initial_tab,
            initial_lang: opts.lang,
            force_dark: opts.force_dark,
            smoke_test: opts.smoke_test,
            screenshot_path: opts.screenshot_path,
            nvme: Arc::new(nvme_hub),
            updater: Arc::new(updater),
        });
        let _ = flush_save_logs(log_out_path.as_deref());
        std::process::exit(code);
    }

    // OPTIONAL COOP/COEP WebGPU Server Mode (--headless, --web, or Linux/macOS desktop launch)
    let ssd = match SsdCacheStore::new(shell_data.join("strata-cache")) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Failed initializing SSD cache: {}", e);
            std::process::exit(1);
        }
    };
    let initial_model_id = opts
        .initial_model
        .as_ref()
        .and_then(|p| nvme_hub.register_path(p).ok())
        .map(|m| m.id);

    let bind_addr = format!("127.0.0.1:{}", opts.port);
    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed binding {}: {}", bind_addr, e);
            std::process::exit(1);
        }
    };
    let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(opts.port);
    let token = gen_session_token();
    let cpu = simd::detect_cpu();
    let rt_st = updater.status();

    let state = Arc::new(AppState {
        token,
        port: actual_port,
        initial_model_id,
        initial_page: if opts.page == "chat" {
            "studio".to_string()
        } else {
            opts.page
        },
        nvme: nvme_hub,
        ssd,
        updater,
        shutdown: AtomicBool::new(false),
    });

    let server_handle = http::spawn_server(listener, Arc::clone(&state));
    let url = format!("http://127.0.0.1:{}/__shell/", actual_port);
    println!(
        "NanoJSLLM-Shell HTTP host ready at {} | Rust {} ({}T) | COOP+COEP SharedArrayBuffer ON | NVMe RAM Cache {} MB | Runtime v{} ({})",
        url, cpu.isa, cpu.threads, opts.cache_mb, rt_st.version, rt_st.build_id
    );

    if opts.headless {
        let _ = server_handle.join();
        return;
    }

    let profile_dir = shell_data.join("browser-profile");
    match launch_optional_web_window(&url, &profile_dir) {
        Some(WebLaunch::WaitChild(mut child)) => {
            let _ = child.wait();
            state.shutdown.store(true, Ordering::Relaxed);
            let _ = server_handle.join();
        }
        Some(WebLaunch::Detached) => {
            println!("Launched desktop window at {} (Press Ctrl+C to stop).", url);
            let _ = server_handle.join();
        }
        None => {
            if auto_unix_desktop {
                // No desktop browser found on Unix: cleanly shut down HTTP server and launch Full-Parity TUI!
                state.shutdown.store(true, Ordering::Relaxed);
                let _ = server_handle.join();
                let fallback_nvme = NvmeHub::new(opts.cache_mb);
                let default_models = runtime_dir.join("model");
                if default_models.is_dir() {
                    fallback_nvme.scan_dir(&default_models);
                }
                if let Some(ref extra_dir) = opts.models_dir {
                    fallback_nvme.scan_dir(extra_dir);
                }
                let fallback_upd = match RuntimeUpdater::new(runtime_dir.clone(), shell_data.join("backups")) {
                    Ok(u) => u,
                    Err(e) => {
                        eprintln!("Failed re-initializing updater: {}", e);
                        std::process::exit(1);
                    }
                };
                let code = native_gui::run(GuiConfig {
                    runtime_dir,
                    cache_dir: shell_data.join("ssd-cache"),
                    initial_model: opts.initial_model,
                    initial_tab: 0,
                    initial_lang: opts.lang,
                    force_dark: opts.force_dark,
                    smoke_test: opts.smoke_test,
                    screenshot_path: opts.screenshot_path,
                    nvme: Arc::new(fallback_nvme),
                    updater: Arc::new(fallback_upd),
                });
                let _ = flush_save_logs(log_out_path.as_deref());
                std::process::exit(code);
            }
            println!("Open {} in a WebGPU browser (Press Ctrl+C to stop).", url);
            let _ = server_handle.join();
        }
    }
}
