<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Bahasa: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | Bahasa Indonesia | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Runtime LLM JavaScript murni tanpa dependensi, editor model, dan mesh lokal/eksternal — dipadukan dengan mesin multi-GPU Pure-Rust 100% Zero-Node (`nanojsllm-shell`) serta komputer AI UEFI bare-metal tanpa OS `#![no_std]` (`BOOTX64.EFI`).

Berjalan di browser, WebWorker, Node.js (CJS/ESM), Bun, Deno, dan Cloudflare Workers tanpa paket runtime eksternal ([`sbom.cdx.json`](../sbom.cdx.json)), atau sepenuhnya mandiri dengan 0 Chrome, 0 Node.js, dan 0 crate Cargo eksternal di Windows, Linux, macOS, Docker, serta firmware UEFI x86_64 bare-metal. Pure-JS menggunakan akselerasi WebGPU opsional (85 pipeline WGSL lazy-compiled), 42 kernel WASM SIMD128 inline, dan `WorkerPool` multi-core bebas kunci (lock-free), dengan fallback otomatis yang mulus ke kernel CPU tiled.

## Kemampuan

| Bidang | Detail |
| --- | --- |
| Arsitektur | Penemuan otomatis struktural agnostik-arsitektur untuk Transformer & Hybrid yang belum pernah dilihat/masa depan (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, bias linear/FFN/router/head), ditambah dukungan terverifikasi untuk DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, pre-tokenizer BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"`, `ReasoningBudgetGuard` aman UTF-8 + `CompositeConstraint` bebas deadlock, terverifikasi hingga `11.22 tok/s` `49/52L + Head GPU` Split-Resident pada 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & `DFlash` / `DFlash-2` residen GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), `qwen4exp` native (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (baik Pure-JS maupun Pure-Rust) |
| Kuantisasi (39 format GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (termasuk pendamping `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64`, total 39 format kuantisasi GGUF (15 dtype dapat dienkode + 9 `QUANT_RECIPES` presisi campuran; 21 dtype `#![no_std]` di UEFI) |
| Format & Penyimpanan | `.gguf` (termasuk streaming multi-shard `-NNNNN-of-NNNNN` & OPFS), `.safetensors`, kontainer hierarkis `.photon` v1, `llama2.c .bin`, Vision GGUF `mmproj` Pure-JS & Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, dekoder PNG/BMP/PPM zero-crate), audio WAV/Log-Mel |
| Akselerasi & KV | Pure-JS: 85 pipeline WebGPU WGSL lazy-compiled, 42 kernel WASM SIMD128 inline, `WorkerPool` bebas kunci; Multi-GPU Zero-Crate Pure-Rust: NVIDIA CUDA PTX 7.0 (`dp4a`, seluruh 7 kernel IQ-grid native PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, offload CPU 2-Row AVX2 + GPU Zero-Sync `Split-Resident` Partial-Layer `0..split_l` + `Head` GPU termasuk 2-row AVX2 `IQ3_XXS`/`IQ4_XS`, tata kelola VRAM sadar-commit Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), `copy_stream` asinkron, bank VRAM MoE terpisah Permanent/Dynamic 8-Class `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` CPU Zero-OOM Lazy bertumbuh per-slab 512-Token (`0` byte CPU pada layer residen GPU) + cache KV berjenjang BasinKV 4.5-bit `NVFP4` + pengindeksan blok dingin `SPHERE_INT4` + slab lazy CUDA `NVFP4`, KV-cache `f16`/`q8`/`k8v4` & snapshot KV SSD `NJKV2` |
| API Tingkat Tinggi, Pelatihan & MCP | `createEngine` & `--serve` kompatibel OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` native, telemetri NVML 2 detik tanpa henti `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` terautentikasi), paket dekoding spekulatif (`NgramModPool` per-slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` conv 2 tahap + selektor bilinear + ring 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter`, serta verifikasi probabilistik eksak), Server & Klien MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), pelatih QLoRA/DoRA Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + ekspor PEFT/GGUF), `pipeline()` Transformers.js, pelatihan dari nol (`Value`, `createMicroGPT`) |
| Editor Model | Ekspor `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) single-pass & streaming >2 GB, cadangan memori & IndexedDB (CRC32/SHA-256), Undo/Redo, re-kuantisasi 15-dtype + 9-resep & imatrix, penyuntingan layer & `frankenmerge`, penggabungan Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portabel (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) & hot-stacking Runtime Multi-LoRA/DoRA non-mutatif |
| Multi-Model & Media Langsung | Hybrid RAG Offline (BM25 + Dense + RRF + pemuat folder), Semantic Cache LRU O(1), Speculative Decoding, Pemuat Multi-Model, Adaptive Replica Pool, Model Council (`createModelCouncil`), input suara/rekaman WAV/TTS/webcam (`createLiveMedia`) |
| Keamanan | Menolak `.pt` / `.pkl` sebelum parsing, enkripsi model AES-256-GCM, penghalang injeksi prompt/RAG/tool 5 lapis (`createInjectionBarrier`), `runJsSandboxAsync` terisolasi realm, firewall PII (`createPrivacyFirewall`), `EndpointRegistryGuard` per-pengguna aman symlink, audit red-team adversarial multi-tahap 91-bug (termasuk pelindung perataan/NULL pointer perangkat CUDA, SIMD batch bermasker CPUID, pemotongan KV kedaluwarsa pada `KvCache::copy_prefix_from`, serta `f16Tbl` heap JS mandiri lintas `mem.grow`), ruang kerja `nanojsllm serve` / MCP / Pure-Rust yang diperkeras (pemblokiran symlink, ADS & perangkat cadangan, sandbox terbatas, perlindungan SSRF/CRLF loopback, pembaruan atomik khusus HTTPS), serta verifikasi UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Mulai Cepat

### Coba secara lokal setelah kloning (tanpa perlu `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Jalankan demo Node.js dengan model js-nano bawaan
npm run demo

# Atau jalankan server statis lokal untuk Web UI (buka http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternatif: python -m http.server 8000
# Atau buka NanoJSLLM-all.html langsung di browser tanpa server
```

### `pipeline()` (kompatibel Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat kompatibel OpenAI dengan penghalang injeksi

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

Semua halaman menyertakan pelokalan lengkap 30 bahasa (449 kunci x 30 bahasa di `i18n.js`, nol fallback), keep-alive halaman tanpa unload (`NanoKeepAlive`), tata letak responsif ponsel/tablet/desktop (`NanoLayout`), persistensi sesi opsional (`NanoSession`), serta pemuatan drag-and-drop multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Ruang kerja lengkap dengan mode Chat & Autonomous Code Agent, pita telemetri langsung (tok/s, TPM, ETA, utilisasi GPU, pengukur konteks), pemuat multi-shard/DFlash/Vision mmproj, RAG folder, media suara/kamera, inspektor tensor, dan generator kode embed.
- [`chat.html`](../chat.html): Antarmuka khusus chat yang ringkas tanpa panel Code/Agent (juga dibundel sebagai satu file offline `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Editor model single-pass dengan cadangan, statistik, re-kuantisasi, penghapusan layer, penggabungan, dan fine-tuning LoRA/DoRA.
- [`multi.html`](../multi.html): Virtual paging multi-model, konektor AI eksternal, Broadcast / Pipeline / Debate, dan Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Widget ringkas siap tanam dan skrip pemuat satu baris.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Contoh browser mandiri minimalis.

## Impor File Tunggal atau Modular

Impor bundel file tunggal (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) atau subpath individual (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Native Pure-Rust Zero-Node & UEFI Bare-Metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Jalankan seluruh mesin browser desktop 7 tab, CLI inferensi, server OpenAI, server MCP 2025-03-26, pelatih QLoRA/DoRA, mesh RAG/Workspace/Editor/Council lokal, serta pembuat citra OS UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 dtype `#![no_std]`, mesin GPU PCIe bare-metal multi-vendor universal, Keyboard terpadu `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Mouse/Touch `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, serta enumerasi langsung `EFI_USB_IO_PROTOCOL` + pemindaian ulang hot-plug USB pasca-boot) dengan 0 Node.js, 0 Chrome, dan 0 crate Cargo eksternal (terverifikasi di Windows, Docker Linux x86_64 tanpa `node`, dan boot langsung firmware UEFI QEMU/OVMF dengan dual-GPU + xHCI USB/PS2 — lihat [`shell/README.md`](../shell/README.md) dan [`uefi/README.id.md`](uefi/README.id.md) untuk panduan lengkap boot USB/QEMU/Docker serta perintah Ring-0):

```bash
./nanojsllm-shell                                         # GUI Win32 / TUI Unix 7-tab 30-bahasa (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifikasi 7 tab, 30 bahasa, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Kompilasi Pure-Rust BOOTX64.EFI + citra ESP GPT/FAT32 terverifikasi (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Pengujian & Tolok Ukur

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 tes Pure-Rust (101 lib + 11 bin + 1 doc, 0 peringatan dengan RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 tes UEFI bare-metal #![no_std] (21 dtype #![no_std], 0 peringatan)
npm test                                     # 129 rangkaian tes JS + 126 ekspor statis + 85 pipeline WGSL lazy + tes MCP
npm run test:diff                            # Diferensial Lintas-Runtime Golden Logits 3 Lapis (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Pemeriksaan binding statis CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Evaluasi kualitas dwibahasa JP/EN
npm run bench                                # Kecepatan inferensi & akurasi kuantisasi
npm run demo                                 # Demo Node.js opsional
npm run verify:watermark                     # Verifikasi watermark Ed25519 pada 29 file (53 lapis)
```

Referensi throughput CPU pada model bawaan (`goldenMaxErr = 0`):

| Model | Prefill / Decode CPU JS (`npm run bench`) | Native Pure-Rust (`--native-run`, 0 Node) | UEFI Bare-Metal (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | Muat 293.3 ms, total RAM 8 MB (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Provenans

Seluruh 29 file sumber/HTML (53 lapis) dan 3 model bawaan (9 lapis) memuat watermark ASCII Ed25519 pasif (`PROVENANCE.json`):

- Versi: `v2.0.0` (`2026-12-23`, lihat [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md), dan [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Penulis: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Kunci Publik Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Dukungan

Jika NanoJSLLM bermanfaat bagi Anda, pertimbangkan untuk mendukung pengembangan berkelanjutan di Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisensi

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
