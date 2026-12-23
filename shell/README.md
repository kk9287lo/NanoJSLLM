# NanoJSLLM-Shell (100% Zero-Node, Zero-Chrome Pure-Rust AI Engine & Browser Window)

NanoJSLLM-Shell (`shell/`) is a standalone, zero-external-crate Pure-Rust engine, C/C++ shared library (`nanojsllm.dll` / `libnanojsllm.so` / `libnanojsllm.dylib`), 7-tab 30-language Win32 native desktop browser window (plus Unix interactive TUI), OpenAI + MCP 2025-03-26 server, QLoRA/DoRA trainer, and `#![no_std]` UEFI OS image builder — running with 0 Chrome/WebView2/Electron processes and 0 Node.js processes by default.

## Architecture (Zero-Chrome & Zero-Node by Default)

Default launch (`nanojsllm-shell.exe` on Windows or `./nanojsllm-shell` on Linux/macOS) boots directly into the Pure-Rust native engine (`EngineKind::RustNative`, `chrome_procs=0, node_procs=0`) with:

- 7-Tab 30-Language Native UI: Warm Stone Light / Obsidian Dark themes, dynamic text-measured layout across 30 languages (`Auto` + 30 languages matching `i18n.js`), 4-card live telemetry ribbon, `nano://` omnibar (`nano://chat`, `nano://code`, `nano://editor`, `nano://multi`, `nano://models`, `nano://engine`, `nano://update`, `nano://uefi`), smart bulk multi-file/folder drag-and-drop (main GGUF + `mmproj` Vision + `MTP`/`DFlash` draft + split shards + LoRA + RAG docs), and OS IME.
- Zero-Crate Multi-GPU, BasinKV & SIMD Engine (`39` GGUF quantization formats including `Q1_0` dtype 41 1-bit block-64, `Q2_0` dtype 42 2-bit block-64, `F8_E4M3` dtype 43 with branchless F16 unpack, `FQ4_G256` dtype 44 asymmetric 4-bit block-256, and general `NVFP4` dtype 40 companion `.scale`/`.input_scale` scalar/per-row/per-expert/2D + `.photon` v1):
  - NVIDIA CUDA PTX 7.0 (`dp4a` quantized GEMV/MoE, all 7 IQ-grid PTX 7.0 kernels `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` with 33,920-byte `g_iq_tables`, Partial-Layer `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU offload `0..split_l` + `Head` GPU, Windows WDDM `ullAvailPageFile` commit-aware VRAM/KV governance, sm_80+ FP16 Tensor Core `mma.sync.aligned.m16n8k16`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, dedicated async `copy_stream` DMA prefetching, split Permanent + Dynamic 8-Class `CRF-LRU` MoE VRAM bank with idle-decayed CRF eviction & rollback-safe promotion, Cross-Layer `Q4O3` / Online Co-activation MoE Routing Oracle, CUDA `NVFP4` lazy-growing KV slabs `write_kv_nvfp4` / `flash_gqa_decode_nvfp4`, dynamic CUDA Driver Graph Capture, Zero-Sync GPU-resident decode & Hybrid MoE offload).
  - Zero-OOM Lazy 512-Token Slab-Grown CPU `KvCache` (`0` CPU bytes on GPU-resident layers) & BasinKV 4.5-bit `NVFP4` Tiered KV Cache: hot/cold tiered KV cache with 64-token `SPHERE_INT4` cold summaries, top-K needle retrieval, zero-alloc staging, exact online softmax merging, NVMe spill persistence, and monotonic RoPE tracking.
  - Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA, programmatic SPIR-V assembly with zero Vulkan SDK).
  - Apple Metal MSL (macOS Objective-C runtime FFI).
  - CPU runtime-dispatched AVX-512 VNNI / AVX2+FMA+F16C (including 2-row `IQ3_XXS` & `IQ4_XS` microkernels) / ARM NEON DotProd + zero-copy POSIX `mmap` / Windows `MapViewOfFile`.
- Next-Gen, Frontier & Architecture-Agnostic Models: native `qwen4exp` (Hyper-Connections, QSA `kpool=4` Lightning Indexer, GDN `sigmoid` gate, PLE N-Gram Hash, `prism.hadamard` v2), Muse-Glimmer ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE pre-tokenizer + UTF-8-safe `ReasoningBudgetGuard` + deadlock-free `CompositeConstraint`, verified at `11.22 tok/s` `49/52L + Head GPU` on 13.44 GB `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S`), `INK2LAT2` / `CISA` Joint KV Latent Attention (`I2O2Predictor` + `Ink2RoutingConveyor` 256-route bitmask grouping), Google Gemma-4 (heterogeneous per-layer `head_dim`/`kv_heads`, SWA + Global `K=V`, `PLE`), Mamba-2 SSM, Gated DeltaNet + PrismML `PTQ1_0` FWHT, ShortConv, DeepSeek MLA, Inkling-2/Loop (`.photon` `SiTU` MoE), plus structural auto-discovery for unseen architectures (`alien_chimera_v9`).
- Speculative Decoding Suite & Zero-Stall Telemetry: per-slot isolated `NgramModPool`, 4-way `NgramMapK4V`, `CodePhaseGate` (channel/fence/tool-boundary aware), full `DFlash-2` (2-stage causal conv + bilinear selector lattice + 2304-slot sliding KV ring), `DSparkMarkovHead` (Markov RNN bias + confidence early halt), `Da2WidthController` / `DaRenewalController`, domain-separated exact `speculative_verify_probabilistic`, `SoloSpecPlan` (`3D+2` mask + Top-2 fallback), `ChainedSpecDrafter`, plus 2s background NVML/host RAM/inference telemetry (`/v1/telemetry`, `/betelgeuse/telemetry`, authenticated `POST /v1/telemetry/profile` Bearer CSRF guard, per-user `0700`/`0600` symlink-safe `EndpointRegistryGuard`, System32-first `nvml.dll`, quote-aware top-level JSON scanner).
- 100% Zero-Node Local Services (`native_local.rs`): Offline Hybrid BM25+TF-IDF RAG (English + CJK bigram), path-safe Workspace + PKZIP32 export + bounded NanoScript sandbox + isolated-KV autonomous coding agent, streaming GGUF/PHOTON Editor + full F32/F16/BF16 NaN/Inf diagnostics + lock-free QLoRA/DoRA training, SSD-backed Multi-Model Council & Claude-Style Agent Team, Vision `mmproj` (`PNG`/`BMP`/`PPM`), Speculative/MTP decoding, and Runtime Multi-LoRA/DoRA hot-stacking.
- Optional Hot-Updatable Pure-JS Mode: Users may still switch Engine to `NanoJSLLM` for legacy JS-only destructive tensor rewrites or start `--web` / `--headless` for the local `COOP+COEP` + parallel Rust NVMe server.

## Quick Start

```bash
# Build zero-crate release binaries (nanojsllm-shell + nanojsllm.dll / libnanojsllm.so)
cargo build --release --manifest-path shell/Cargo.toml

# Run all 113 Pure-Rust tests (101 lib + 11 bin + 1 doc, 0 warnings under RUSTFLAGS="-D warnings" on Windows & Linux rustc)
cargo test --manifest-path shell/Cargo.toml

# Launch the 100% Zero-Chrome Zero-Node Native Browser Window (Win32 GUI / Unix TUI)
./nanojsllm-shell

# Verify GUI window opens with 0 Chrome and 0 Node.js processes
./nanojsllm-shell --smoke-test

# Direct Pure-Rust AVX2/CUDA inference (0 Chrome, 0 Node; optional --cuda, --reasoning off|low|medium|high|xhigh, --reasoning-budget N)
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい" --max 48 --reasoning off

# Multimodal Vision, Speculative Decoding & Runtime Multi-LoRA
./nanojsllm-shell --native-run model.gguf "Describe this image" --mmproj mmproj.gguf --image photo.png
./nanojsllm-shell --native-run target.gguf "Hello" --draft draft.gguf --lora adapter.safetensors:1.0

# Pure-Rust QLoRA / DoRA Training (exports PEFT .safetensors or GGUF v3 LoRA)
./nanojsllm-shell --train-lora model/js-nano.q4_0.gguf --data train.jsonl --out adapter.safetensors --dora

# OpenAI-Compatible Continuous Batching Server (/v1/chat/completions, /v1/batch/stats, /v1/telemetry, /betelgeuse/telemetry, POST /v1/telemetry/profile, /v1/loras, POST /mcp)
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
