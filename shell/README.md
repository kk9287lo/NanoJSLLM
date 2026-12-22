# NanoJSLLM-Shell (100% Zero-Node, Zero-Chrome Pure-Rust AI Engine & Browser Window)

NanoJSLLM-Shell (`shell/`) is a standalone, zero-external-crate Pure-Rust engine, C/C++ shared library (`nanojsllm.dll` / `libnanojsllm.so` / `libnanojsllm.dylib`), 7-tab 30-language Win32 native desktop browser window (plus Unix interactive TUI), OpenAI + MCP 2025-03-26 server, QLoRA/DoRA trainer, and `#![no_std]` UEFI OS image builder — running with 0 Chrome/WebView2/Electron processes and 0 Node.js processes by default.

## Architecture (Zero-Chrome & Zero-Node by Default)

Default launch (`nanojsllm-shell.exe` on Windows or `./nanojsllm-shell` on Linux/macOS) boots directly into the Pure-Rust native engine (`EngineKind::RustNative`, `chrome_procs=0, node_procs=0`) with:

- 7-Tab 30-Language Native UI: Warm Stone Light / Obsidian Dark themes, dynamic text-measured layout across 30 languages (`Auto` + 30 languages matching `i18n.js`), 4-card live telemetry ribbon, `nano://` omnibar (`nano://chat`, `nano://code`, `nano://editor`, `nano://multi`, `nano://models`, `nano://engine`, `nano://update`, `nano://uefi`), smart bulk multi-file/folder drag-and-drop (main GGUF + `mmproj` Vision + `MTP`/`DFlash` draft + split shards + LoRA + RAG docs), and OS IME.
- Zero-Crate Multi-GPU & SIMD Engine (`17` native GGUF dtypes `F32`..`PTQ1_0` + `.photon` v1):
  - NVIDIA CUDA PTX 7.0 (`dp4a` quantized GEMV/MoE, sm_80+ Hardware Tensor Core `mma.sync.aligned.m16n8k16`, dynamic CUDA Driver Graph Capture, Zero-Sync GPU-resident decode & Hybrid MoE offload).
  - Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA, programmatic SPIR-V assembly with zero Vulkan SDK).
  - Apple Metal MSL (macOS Objective-C runtime FFI).
  - CPU runtime-dispatched AVX-512 VNNI / AVX2+FMA+F16C / ARM NEON DotProd + zero-copy POSIX `mmap` / Windows `MapViewOfFile`.
- Next-Gen & Architecture-Agnostic Models: Google Gemma-4 (heterogeneous per-layer `head_dim`/`kv_heads`, SWA + Global `K=V`, `PLE`), Mamba-2 SSM, Gated DeltaNet + PrismML `PTQ1_0` FWHT, ShortConv, DeepSeek MLA, Inkling-2/Loop (`.photon` `SiTU` MoE), plus structural auto-discovery for unseen architectures (`alien_chimera_v9`).
- 100% Zero-Node Local Services (`native_local.rs`): Offline Hybrid BM25+TF-IDF RAG (English + CJK bigram), path-safe Workspace + PKZIP32 export + bounded NanoScript sandbox + isolated-KV autonomous coding agent, streaming GGUF/PHOTON Editor + full F32/F16/BF16 NaN/Inf diagnostics + lock-free QLoRA/DoRA training, SSD-backed Multi-Model Council & Claude-Style Agent Team, Vision `mmproj` (`PNG`/`BMP`/`PPM`), Speculative/MTP decoding, and Runtime Multi-LoRA/DoRA hot-stacking.
- Optional Hot-Updatable Pure-JS Mode: Users may still switch Engine to `NanoJSLLM` for legacy JS-only destructive tensor rewrites or start `--web` / `--headless` for the local `COOP+COEP` + parallel Rust NVMe server.

## Quick Start

```bash
# Build zero-crate release binaries (nanojsllm-shell + nanojsllm.dll / libnanojsllm.so)
cargo build --release --manifest-path shell/Cargo.toml

# Run all 65 Pure-Rust unit & doc tests (0 warnings on Windows & Linux)
cargo test --manifest-path shell/Cargo.toml

# Launch the 100% Zero-Chrome Zero-Node Native Browser Window (Win32 GUI / Unix TUI)
./nanojsllm-shell

# Verify GUI window opens with 0 Chrome and 0 Node.js processes
./nanojsllm-shell --smoke-test

# Direct Pure-Rust AVX2/CUDA inference (0 Chrome, 0 Node)
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい" --max 48

# Multimodal Vision, Speculative Decoding & Runtime Multi-LoRA
./nanojsllm-shell --native-run model.gguf "Describe this image" --mmproj mmproj.gguf --image photo.png
./nanojsllm-shell --native-run target.gguf "Hello" --draft draft.gguf --lora adapter.safetensors:1.0

# Pure-Rust QLoRA / DoRA Training (exports PEFT .safetensors or GGUF v3 LoRA)
./nanojsllm-shell --train-lora model/js-nano.q4_0.gguf --data train.jsonl --out adapter.safetensors --dora

# OpenAI-Compatible Continuous Batching Server (/v1/chat/completions, /v1/batch/stats, /v1/loras, POST /mcp)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435

# MCP 2025-03-26 JSON-RPC 2.0 Server over stdio
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf

# Build & verify #![no_std] Bare-Metal UEFI BOOTX64.EFI + GPT/FAT32 ESP disk image (0 Node)
./nanojsllm-shell --build-uefi

# Probe available GPU backends (CUDA / Metal / Vulkan / CPU) or run SIMD benchmark
./nanojsllm-shell --backends
./nanojsllm-shell --bench
```

## Pure-Rust Zero-Node Updater & `src/` Bundler

Inside the app (`nano://update`) or via CLI, update `nanojsllm.js` and web assets atomically with SHA-256 verification and snapshot rollback without Node.js:

```bash
# Pure-Rust src/*.js -> nanojsllm.js concatenator & NJFP1 watermark stripper (0 Node)
./nanojsllm-shell --rebuild

# Update from a local folder/file or HTTPS release base URL
./nanojsllm-shell --update C:/Downloads/NanoJSLLM-new
./nanojsllm-shell --update https://raw.githubusercontent.com/kk9287lo/NanoJSLLM/main

# Roll back to the previous snapshot
./nanojsllm-shell --rollback
```

## C / C++ / Python / C# Embedding (`include/nanojsllm.h`)

`cargo build --release` builds both the executable and the shared/static library (`nanojsllm.dll` / `libnanojsllm.so` / `libnanojsllm.dylib` / `libnanojsllm.a`) exposing the full C ABI in `shell/include/nanojsllm.h` (model loading, sessions, streaming callbacks, Runtime Multi-LoRA/DoRA attach/scale/detach/list, and JSON-Schema constrained decoding).
