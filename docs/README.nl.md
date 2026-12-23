<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Talen: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | Nederlands | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Afhankelijkheidsvrije LLM-runtime in puur JavaScript, modeleditor en lokale/externe mesh — gecombineerd met een 100% Zero-Node Pure-Rust multi-GPU-engine (`nanojsllm-shell`) en een besturingssysteemloze `#![no_std]` bare-metal UEFI AI-computer (`BOOTX64.EFI`).

Draait in browsers, WebWorkers, Node.js (CJS/ESM), Bun, Deno en Cloudflare Workers zonder externe runtimepakketten ([`sbom.cdx.json`](../sbom.cdx.json)), of volledig zelfstandig met 0 Chrome, 0 Node.js en 0 externe Cargo-crates op Windows, Linux, macOS, Docker en bare-metal x86_64 UEFI-firmware. Pure-JS maakt gebruik van optionele WebGPU-versnelling (85 lazy-gecompileerde WGSL-pipelines), 42 inline WASM SIMD128-kernels en een lock-free multi-core `WorkerPool`, met een naadloze automatische fallback naar getegelde CPU-kernels.

## Mogelijkheden

| Gebied | Details |
| --- | --- |
| Architecturen | Architectuuragnostische structurele zelfontdekking voor onbekende/toekomstige Transformers en hybride modellen (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, linear/FFN/router/head-biases), plus geverifieerde ondersteuning voor DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE pre-tokenizer, UTF-8-veilige `ReasoningBudgetGuard` + deadlock-vrije `CompositeConstraint`, geverifieerd tot `11.22 tok/s` `49/52L + Head GPU` Split-Resident op 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & GPU-residente `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), native `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (zowel Pure-JS als Pure-Rust) |
| Kwantisatie (39 GGUF-formaten) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (met bijbehorende `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64`, in totaal 39 GGUF-kwantisatieformaten (15 codeerbare dtypes + 9 mixed-precision `QUANT_RECIPES`; 21 `#![no_std]` dtypes in UEFI) |
| Formaten & Opslag | `.gguf` (inclusief multi-shard `-NNNNN-of-NNNNN` streaming & OPFS), `.safetensors`, hiërarchische `.photon` v1-containers, `llama2.c .bin`, Pure-JS & Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, zero-crate PNG/BMP/PPM-decoder), WAV/Log-Mel-audio |
| Versnelling & KV | Pure-JS: 85 lazy-gecompileerde WebGPU WGSL-pipelines, 42 inline WASM SIMD128-kernels, lock-free `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, alle 7 native IQ-grid PTX 7.0-kernels `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, Partial-Layer `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU-offload `0..split_l` + `Head` GPU incl. 2-row AVX2 `IQ3_XXS`/`IQ4_XS`, Windows WDDM `ullAvailPageFile` commit-bewust VRAM-beheer, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), asynchrone `copy_stream`, gesplitste Permanent/Dynamic 8-Class `CRF-LRU` MoE VRAM-bank, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM Lazy 512-Token Slab-Grown CPU `KvCache` (`0` CPU-bytes op GPU-residente lagen) + BasinKV 4.5-bit `NVFP4` gelaagde KV-cache + `SPHERE_INT4` koude-blokindexering + CUDA `NVFP4` lazy slabs, `f16`/`q8`/`k8v4` KV-cache & `NJKV2` SSD KV-snapshots |
| High-level API's, Training & MCP | OpenAI-compatibele `createEngine` & `--serve` (Continuous Batching `GET /v1/batch/stats`, native `tools`/`tool_calls`, blokkeringsvrije 2s NVML-telemetrie `/v1/telemetry`, `/betelgeuse/telemetry`, geauthenticeerde `POST /v1/telemetry/profile`), speculatieve decoderingssuite (`NgramModPool` per slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2-traps conv + bilineaire selector + 2304-ring, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` en exacte probabilistische verificatie), MCP 2025-03-26 Server & Client (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA-trainer (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF-export), Transformers.js `pipeline()`, training vanaf nul (`Value`, `createMicroGPT`) |
| Modeleditor | Single-pass & >2 GB streaming `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) export, geheugen- & IndexedDB-back-up (CRC32/SHA-256), Ongedaan maken/Opnieuw, 15-dtype + 9-recepten herkwantisatie & imatrix, laagbewerking & `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA-samenvoeging, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, draagbare LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) & niet-muterende Runtime Multi-LoRA/DoRA hot-stacking |
| Multi-model & Live media | Offline Hybrid RAG (BM25 + Dense + RRF + maplader), O(1) LRU Semantische cache, Speculatieve decodering, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), spraakinvoer/WAV-opname/TTS/webcam (`createLiveMedia`) |
| Beveiliging | Weigert `.pt` / `.pkl` vóór het parsen, AES-256-GCM-modelversleuteling, 5-laags prompt/RAG/tool-injectiebarrière (`createInjectionBarrier`), realm-geïsoleerde `runJsSandboxAsync`, PII-firewall (`createPrivacyFirewall`), symlink-veilige `EndpointRegistryGuard` per gebruiker, 91-bug multi-pass adversarial red-team auditronde (inclusief CUDA device-pointer uitlijnings-/NULL-controles, CPUID-gemaskeerde batch-SIMD, verouderde-KV-afkapping in `KvCache::copy_prefix_from` en zelfstandige JS-heap `f16Tbl` over `mem.grow`), geharde `nanojsllm serve` / MCP / Pure-Rust-werkruimte (blokkering van symlinks, ADS & gereserveerde apparaten, begrensde sandbox, loopback SSRF/CRLF-bescherming, alleen-HTTPS atomaire updates) en PE32+/GPT/FAT32/SHA-256 UEFI-verificatie ([`SECURITY.md`](../SECURITY.md)) |

## Snelstart

### Lokaal proberen na het klonen (geen `npm install` nodig)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Voer de Node.js-demo uit met het meegeleverde js-nano-model
npm run demo

# Of start een lokale statische server voor de Web UI (open http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternatief: python -m http.server 8000
# Of open NanoJSLLM-all.html direct in een browser zonder server
```

### `pipeline()` (Transformers.js-compatibel)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-compatibele chat met injectiebarrière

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

Alle pagina's bevatten volledige lokalisatie in 30 talen (449 sleutels x 30 talen in `i18n.js`, nul fallback), keep-alive zonder ontladen van pagina's (`NanoKeepAlive`), responsieve indeling voor telefoon/tablet/desktop (`NanoLayout`), optionele sessiepersistentie (`NanoSession`) en drag-and-drop laden voor multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Volledige werkruimte met Chat- en Autonomous Code Agent-modi, live telemetriebalk (tok/s, TPM, ETA, GPU-gebruik, contextmeter), multi-shard/DFlash/Vision mmproj-lader, map-RAG, spraak-/cameramedia, tensorinspector en embed-codegenerator.
- [`chat.html`](../chat.html): Gestroomlijnde chat-only UI zonder Code/Agent-panelen (ook gebundeld als offline enkelvoudig bestand `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Single-pass modeleditor met back-ups, statistieken, herkwantisatie, laagverwijdering, samenvoegen en LoRA/DoRA fine-tuning.
- [`multi.html`](../multi.html): Multi-model virtuele paging, externe AI-connectors, Broadcast / Pipeline / Debate en Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Compacte insluitbare widget en eenregelig laadscript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimaal zelfstandig browservoorbeeld.

## Enkelvoudig bestand of modulaire import

Importeer de bundel in één bestand (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) of afzonderlijke subpaden (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Draai de volledige desktopbrowser-engine met 7 tabbladen, inferentie-CLI, OpenAI-server, MCP 2025-03-26-server, QLoRA/DoRA-trainer, lokale RAG/Workspace/Editor/Council-mesh en de `#![no_std]` bare-metal UEFI OS-imagebouwer (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 `#![no_std]` dtypes, universele multi-vendor bare-metal PCIe GPU-engine, verenigd Toetsenbord `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Muis/Touch `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse en `EFI_USB_IO_PROTOCOL` live-enumeratie + USB hot-plug herscan na het opstarten) met 0 Node.js, 0 Chrome en 0 externe Cargo-crates (geverifieerd op Windows, Linux x86_64 Docker zonder `node` en live opstarten op dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI-firmware — zie [`shell/README.md`](../shell/README.md) en [`uefi/README.nl.md`](uefi/README.nl.md) voor volledige USB/QEMU/Docker-opstart- en Ring-0-commandogidsen):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI met 7 tabbladen en 30 talen (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifieer 7 tabbladen, 30 talen, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust compilatie van BOOTX64.EFI + geverifieerde GPT/FAT32 ESP-image (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js bundler (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tests & Benchmarks

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust-tests (101 lib + 11 bin + 1 doc, 0 waarschuwingen met RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI-tests (21 #![no_std] dtypes, 0 waarschuwingen)
npm test                                     # 129 JS-testsuites + 126 statische exports + 85 lazy WGSL-pipelines + MCP-tests
npm run test:diff                            # 3-laags Golden Logits cross-runtime differentieel (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statische CJS/ESM/subpath/d.ts/WGSL-bindingscontrole
npm run eval                                 # Tweetalige JP/EN-kwaliteitsevaluatie
npm run bench                                # Inferentiesnelheid en kwantisatienauwkeurigheid
npm run demo                                 # Optionele Node.js-demo
npm run verify:watermark                     # Ed25519 watermerkverificatie voor 29 bestanden (53 lagen)
```

Referentie CPU-doorvoer op meegeleverde modellen (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms laadtijd, 8 MB totaal RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Herkomst

Alle 29 bron-/HTML-bestanden (53 lagen) en 3 meegeleverde modellen (9 lagen) bevatten passieve ASCII Ed25519-watermerken (`PROVENANCE.json`):

- Versie: `v2.0.0` (`2026-12-23`, zie [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) en [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Auteur: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 Publieke Sleutel: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Steun

Als NanoJSLLM nuttig voor je is, overweeg dan de verdere ontwikkeling te steunen op Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licentie

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
