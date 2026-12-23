<p align="center"><img src="assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Languages: English | [日本語](docs/README.ja.md) | [简体中文](docs/README.zh-CN.md) | [繁體中文](docs/README.zh-TW.md) | [한국어](docs/README.ko.md) | [Español](docs/README.es.md) | [Français](docs/README.fr.md) | [Deutsch](docs/README.de.md) | [Italiano](docs/README.it.md) | [Português](docs/README.pt.md) | [Русский](docs/README.ru.md) | [العربية](docs/README.ar.md) | [हिन्दी](docs/README.hi.md) | [Bahasa Indonesia](docs/README.id.md) | [Tiếng Việt](docs/README.vi.md) | [ไทย](docs/README.th.md) | [Türkçe](docs/README.tr.md) | [Nederlands](docs/README.nl.md) | [Polski](docs/README.pl.md) | [Українська](docs/README.uk.md) | [Svenska](docs/README.sv.md) | [Dansk](docs/README.da.md) | [Suomi](docs/README.fi.md) | [Norsk](docs/README.nb.md) | [Čeština](docs/README.cs.md) | [Ελληνικά](docs/README.el.md) | [עברית](docs/README.he.md) | [فارسی](docs/README.fa.md) | [Română](docs/README.ro.md) | [Magyar](docs/README.hu.md)

Zero-dependency pure JavaScript LLM runtime, model editor, and local/external mesh — paired with a 100% Zero-Node Pure-Rust multi-GPU engine (`nanojsllm-shell`) and a zero-OS `#![no_std]` bare-metal UEFI AI computer (`BOOTX64.EFI`).

Runs in browsers, WebWorkers, Node.js (CJS/ESM), Bun, Deno, and Cloudflare Workers without external runtime packages ([`sbom.cdx.json`](sbom.cdx.json)), or completely standalone with 0 Chrome, 0 Node.js, and 0 external Cargo crates on Windows, Linux, macOS, Docker, and bare-metal x86_64 UEFI firmware. Pure-JS uses optional WebGPU acceleration (85 lazy-compiled WGSL pipelines), 42 inline WASM SIMD128 kernels, and a lock-free multi-core `WorkerPool`, falling back cleanly to tiled CPU kernels automatically.

## Capabilities

| Area | Details |
| --- | --- |
| Architectures | Architecture-agnostic structural auto-discovery for unseen/future Transformers & Hybrids (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, linear/FFN/router/head biases), plus verified support for DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE pre-tokenizer + UTF-8-safe `ReasoningBudgetGuard` + deadlock-free `CompositeConstraint`, verified up to `11.22 tok/s` `49/52L + Head GPU` Split-Resident on 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & GPU-resident `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, GDN `sigmoid` gate, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor` 256-route bitmask grouping), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (both Pure-JS and Pure-Rust) |
| Quantization (39 GGUF formats) | `F32`, `F16`, `BF16`, `F8_E4M3` (dtype 43, branchless F16 unpack), `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (dtype 40 with general companion `.scale`/`.input_scale` scalar/per-row/per-expert/2D), `Q1_0` (dtype 41, 1-bit block-64), `Q2_0` (dtype 42, 2-bit block-64), `FQ4_G256` (dtype 44, asymmetric 4-bit block-256) (15 encodable dtypes + 9 mixed-precision `QUANT_RECIPES`; full parity across Rust AVX2/VNNI/CUDA PTX including all 7 IQ-grid PTX kernels & 2-row AVX2 `IQ3_XXS`/`IQ4_XS`, 21 `#![no_std]` dtypes in UEFI, and Pure-JS + `WorkerPool` `iq1s`/`iq1m`/`q2g64`) |
| Formats & Storage | `.gguf` (including multi-shard `-NNNNN-of-NNNNN` streaming & OPFS), `.safetensors`, `.photon` v1 hierarchical containers, `llama2.c .bin`, Pure-JS & Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, zero-crate PNG/BMP/PPM decoder), WAV/Log-Mel audio |
| Acceleration & KV | Pure-JS: 85 lazy-compiled WebGPU WGSL pipelines (`shader-f16` + `subgroups` + `minStorageBufferOffsetAlignment` auto-sharded weights), 42 inline WASM SIMD128 kernels, lock-free `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, all 7 IQ-grid PTX 7.0 kernels `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S` with 33,920-byte `g_iq_tables`, Partial-Layer `Split-Resident` Zero-Sync GPU+2-Row AVX2 CPU offload `0..split_l` + `Head` GPU, WDDM `ullAvailPageFile` commit-aware VRAM/KV governance, FP16 Tensor Core MMA `m16n8k16`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`, Marlin `cp.async`+`lop3.b32` `Q4_0->FP16` MMA, dedicated async `copy_stream` DMA prefetching, split Permanent + Dynamic 8-Class `CRF-LRU` MoE VRAM bank with idle-decayed CRF eviction & rollback-safe promotion, Cross-Layer `Q4O3` / Online Co-activation MoE Routing Oracle, causal `flash_gqa_prefill_f16`, CUDA `NVFP4` lazy-growing KV slabs `write_kv_nvfp4` / `flash_gqa_decode_nvfp4`, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Subgroup Compute (`F32`/`Q4_0`/`Q8_0`/`Q4_K` resident buffers on AMD/Intel/NVIDIA), Apple Metal MSL (Unified Memory zero-copy `newBufferWithBytesNoCopy` + dynamic-SIMD quantized `Q4_0`/`Q8_0`/`Q4_K`/`Q6_K`/`simdgroup_float8x8`), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM Lazy 512-Token Slab-Grown CPU `KvCache` (`0` CPU bytes on GPU-resident layers) + `BasinKV` 4.5-bit `NVFP4` hot/cold tiered KV cache (64-token `SPHERE_INT4` cold summaries, top-K needle retrieval, zero-alloc staging, exact online softmax merging, NVMe spill persistence, monotonic RoPE tracking), `f16`/`q8`/`k8v4` KV-cache & `NJKV2` SSD KV snapshots |
| High-Level APIs, Training & MCP | OpenAI-compatible `createEngine` & `--serve` (Continuous Batching `GET /v1/batch/stats`, 2s Zero-Stall NVML/host RAM/inference telemetry on `GET /v1/telemetry` & `GET /betelgeuse/telemetry` + authenticated `POST /v1/telemetry/profile`, native `tools`/`tool_calls`, ATEM `--reasoning off`/`reasoning_effort`/`enable_thinking`, full Speculative Decoding suite: per-slot isolated `NgramModPool`, 4-way `NgramMapK4V`, `CodePhaseGate`, `DFlash-2`, `DSparkMarkovHead`, `Da2WidthController`/`DaRenewalController`, domain-separated exact `speculative_verify_probabilistic`, `SoloSpecPlan` `3D+2` + Top-2 fallback, `ChainedSpecDrafter`, plus Gemma-4 `nextn` MTP), MCP 2025-03-26 Server & Client (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA trainer (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF export), Transformers.js `pipeline()`, scratch training (`Value`, `createMicroGPT`) |
| Model Editor | Single-pass & >2 GB streaming `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) export, memory & IndexedDB backup (CRC32/SHA-256), Undo/Redo, 15-dtype + 9-recipe re-quantization & imatrix, layer editing & `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA merge, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, portable LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) & non-mutating Runtime Multi-LoRA/DoRA hot-stacking |
| Multi-Model & Live Media | Offline Hybrid RAG (BM25 + Dense + RRF + folder loader), O(1) LRU Semantic Cache, Speculative Decoding, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), voice input/WAV recording/TTS/webcam (`createLiveMedia`) |
| Security | Rejects `.pt` / `.pkl` before parsing, AES-256-GCM model encryption, 5-layer prompt/RAG/tool injection barrier (`createInjectionBarrier`), forced OS-thread/WebWorker isolated `runJsSandboxAsync` (zero outer-realm closures, frozen `JSON`/prototypes, hard `worker.terminate()`), PII firewall (`createPrivacyFirewall`), hardened `--serve` / `http.rs` (mandatory `--api-key` for non-loopback bind, constant-time bearer auth, authenticated `POST /v1/telemetry/profile` Bearer CSRF guard, per-user `0700`/`0600` symlink-safe `EndpointRegistryGuard`, System32-first `nvml.dll` loading, quote-aware top-level JSON scanner, cumulative Slowloris deadline, RFC 9112 framing checks) / MCP 2025-03-26 SSE / Pure-Rust workspace (symlink, ADS & reserved-device blocking, loopback SSRF/CRLF guard, HTTPS-only atomic updates), 91-bug multi-pass adversarial red-team audit pass (CUDA device-pointer alignment/NULL guards, CPUID-masked batch SIMD, stale-KV truncation on `copy_prefix_from`, standalone JS-heap `f16Tbl` across `mem.grow`), and PE32+/GPT/FAT32/SHA-256 UEFI verification ([`SECURITY.md`](SECURITY.md)) |

## Quick Start

### Try locally after cloning (zero `npm install` required)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Run the Node.js demo with the bundled js-nano model
npm run demo

# Or start a local static server for the Web UI (open http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternative: python -m http.server 8000
# Or open NanoJSLLM-all.html directly in a browser without a server
```

### `pipeline()` (Transformers.js-compatible)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-compatible chat with injection barrier

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const engine = NanoJSLLM.createEngine();
await engine.load(fs.readFileSync('model/js-nano.q4_0.gguf'));
const safeEngine = NanoJSLLM.createInjectionBarrier({ blockOnHighRisk: true }).wrapEngine(engine);

const res = await safeEngine.chat.completions.create({
  messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }],
  max_tokens: 64,
  temperature: 0
});
console.log(res.choices[0].message.content);
```

### CLI (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm inspect-lora adapter_model.safetensors
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい" --lora adapter.safetensors:1.0
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm requant model/js-nano.q8_0.gguf out.q4km.gguf Q4_K_M
npx nanojsllm merge base.gguf tuned.gguf merged.gguf --mode slerp --alpha 0.5
npx nanojsllm apply-lora base.gguf adapter.safetensors baked.gguf --scale 1.0
npx nanojsllm extract-lora tuned.gguf base.gguf extracted.safetensors --rank 8
npx nanojsllm serve model/js-nano.q4_0.gguf --port 11435 --lora adapter.safetensors --token my-secret --rpm 120
npx nanojsllm mcp-server model/js-nano.q4_0.gguf
npx nanojsllm uefi-image model/js-nano.q4_0.gguf --out dist/uefi/nanojsllm-uefi.img
npx nanojsllm pack model/js-nano.q4_0.gguf offline-ai.html --title "Offline AI"
```

## Web UI & Embed Kit

All pages include complete 30-language localization (449 keys x 30 languages in `i18n.js`, zero fallback), zero-unload page keep-alive (`NanoKeepAlive`), responsive phone/tablet/desktop layout (`NanoLayout`), optional session persistence (`NanoSession`), and multi-shard/DFlash/Vision/LoRA drag-and-drop loading.

- [`index.html`](index.html): Full workspace with Chat & Autonomous Code Agent modes, live telemetry ribbon (tok/s, TPM, ETA, GPU utilization, context gauge), multi-shard/DFlash/Vision mmproj loader, folder RAG, voice/camera media, tensor inspector, and embed code generator.
- [`chat.html`](chat.html): Streamlined chat-only UI without Code/Agent panels (also bundled as offline single-file `NanoJSLLM-chat.html`).
- [`editor.html`](editor.html): Single-pass model editor with backups, stats, re-quantization, layer removal, merging, and LoRA/DoRA fine-tuning.
- [`multi.html`](multi.html): Multi-model virtual paging, external AI connectors, Broadcast / Pipeline / Debate, and Model Council.
- [`embed.html`](embed.html) / [`embed-kit.js`](embed-kit.js): Compact embeddable widget and one-line loader script.
- [`examples/browser-demo.html`](examples/browser-demo.html): Minimal standalone browser example.

## Single-File or Modular Import

Import the single-file bundle (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) or individual subpaths (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Run the entire 7-tab desktop browser engine, inference CLI, OpenAI server, MCP 2025-03-26 server, QLoRA/DoRA trainer, local RAG/Workspace/Editor/Council mesh, and `#![no_std]` bare-metal UEFI OS image builder (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `34.04 MB` verified GPT+FAT32 ESP image, `21` native GGUF dtypes `#![no_std]`, `M=8` cache-tiled Batched GEMM prefill, multi-step ReAct `/agent` with `Ring0ToolGrammar`, multi-shard GGUF beyond FAT32 4 GiB, lazy-loaded RLE 16x16 CJK `font.bin`, universal multi-vendor bare-metal PCIe GPU engine + VRAM swap cache + Intel Gen9-Xe batch encoder, unified Keyboard `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Mouse/Touch `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, and `EFI_USB_IO_PROTOCOL` live enumeration + post-boot USB hot-plug rescan) with 0 Node.js, 0 Chrome, and 0 external Cargo crates (verified on Windows, Linux x86_64 Docker with `node` absent, and live dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI firmware boot — see [`shell/README.md`](shell/README.md) and [`uefi/README.md`](uefi/README.md) for full USB/QEMU/Docker boot and Ring-0 command guides):

```bash
./nanojsllm-shell                                         # 7-tab 30-language Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verify 7 tabs, 30 languages, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust compile BOOTX64.EFI + verified GPT/FAT32 ESP image (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js bundler (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tests & Benchmarks

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust tests (101 lib + 11 bin + 1 doc, 0 warnings under RUSTFLAGS="-D warnings" on Windows & Linux rustc, 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI tests (21 dtypes, SIMD/GPU/Input/USB/PS2/BatchedGEMM/Grammar/CJK/ATEM/drivers, 0 warnings)
npm test                                     # 129 JS test suites + 126 static exports / 85 lazy WGSL pipelines & bundle sync check + MCP tests
npm run test:diff                            # 3-layer Cross-Runtime Golden Logits parity (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6) + WorkerSandbox termination (155 ms)
npm run verify:bindings                      # Static CJS/ESM/subpath/d.ts/WGSL & nanojsllm.js sync check
npm run eval                                 # Bilingual JP/EN quality evaluation
npm run bench                                # Inference speed & quantization accuracy
npm run demo                                 # Optional Node.js demo
npm run verify:watermark                     # Ed25519 provenance verification (29 files, 53 layers)
```

Reference CPU throughput on bundled models (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms load, 8 MB total RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Provenance

All 29 source/HTML files (53 layers) and 3 bundled models (9 layers) carry passive ASCII Ed25519 watermarks (`PROVENANCE.json`):

- Version: `2.0.0` (`2026-12-23`, see [`RELEASE_NOTES.md`](RELEASE_NOTES.md), [`CHANGELOG.md`](CHANGELOG.md), and [`VERIFIED_MODELS.md`](VERIFIED_MODELS.md))
- Author: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Ed25519 Public Key: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Support

If NanoJSLLM is useful to you, consider supporting ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## License

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
