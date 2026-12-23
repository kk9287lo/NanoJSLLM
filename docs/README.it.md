<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Lingue: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | Italiano | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Runtime LLM in JavaScript puro senza dipendenze, editor di modelli e mesh locale/esterno — affiancati da un motore multi-GPU 100% Zero-Node in Rust puro (`nanojsllm-shell`) e da un computer IA bare-metal UEFI `#![no_std]` senza sistema operativo (`BOOTX64.EFI`).

Funziona su browser, WebWorker, Node.js (CJS/ESM), Bun, Deno e Cloudflare Workers senza pacchetti runtime esterni ([`sbom.cdx.json`](../sbom.cdx.json)), oppure in modo completamente autonomo con 0 Chrome, 0 Node.js e 0 crate Cargo esterne su Windows, Linux, macOS, Docker e firmware UEFI x86_64 bare-metal. Pure-JS utilizza accelerazione WebGPU opzionale (85 pipeline WGSL compilate su richiesta), 42 kernel WASM SIMD128 inline e un `WorkerPool` multi-core lock-free, con fallback automatico e pulito su kernel CPU a blocchi (tiled).

## Funzionalità

| Area | Dettagli |
| --- | --- |
| Architetture | Rilevamento strutturale automatico indipendente dall'architettura per Transformer e modelli ibridi non ancora visti o futuri (LayerNorm/RMSNorm, Attn+FFN paralleli, Dual MoE+Dense FFN, NoPE per livello, MLA 2D/3D divisa, K=V condivisi, QK/V-Norm, LayerScale vettoriale, bias lineari/FFN/router/head), oltre al supporto verificato per DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + pre-tokenizzatore BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"` + `ReasoningBudgetGuard` sicuro per UTF-8 + `CompositeConstraint` privo di deadlock, verificato fino a `11.22 tok/s` in modalità Split-Resident `49/52L + Head GPU` su 13.44 GB `GSQ-RCO-IQ3_S`), `qwen4exp` nativo (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) e `DFlash`/`DFlash-2` residente su GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (sia in Pure-JS sia in Pure-Rust) |
| Quantizzazione (39 formati GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (con `.scale`/`.input_scale` associati), `FQ4_G256`, `Q2_0_g64`, per un totale di 39 formati di quantizzazione GGUF (15 dtype codificabili + 9 `QUANT_RECIPES` a precisione mista; 21 dtype `#![no_std]` in UEFI) |
| Formati e archiviazione | `.gguf` (incluso streaming multi-shard `-NNNNN-of-NNNNN` e OPFS), `.safetensors`, contenitori gerarchici `.photon` v1, `llama2.c .bin`, Vision GGUF `mmproj` in Pure-JS e Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, decoder PNG/BMP/PPM senza crate), audio WAV/Log-Mel |
| Accelerazione e KV | Pure-JS: 85 pipeline WebGPU WGSL compilate su richiesta, 42 kernel WASM SIMD128 inline, `WorkerPool` lock-free; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, tutti i 7 kernel nativi IQ-grid PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, offload parziale dei layer `Split-Resident` Zero-Sync su GPU + CPU AVX2 a 2 righe `0..split_l` + `Head` GPU incl. AVX2 a 2 righe `IQ3_XXS`/`IQ4_XS`, governance della VRAM consapevole del commit Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), `copy_stream` asincrono, banco VRAM MoE suddiviso Permanent/Dynamic a 8 classi `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` su CPU Zero-OOM lazy con crescita a slab da 512 token (`0` byte CPU sui layer residenti in GPU) + cache KV gerarchica BasinKV `NVFP4` a 4.5 bit + indicizzazione blocchi freddi `SPHERE_INT4` + slab lazy CUDA `NVFP4`, cache KV `f16`/`q8`/`k8v4` e snapshot KV SSD `NJKV2` |
| API di alto livello, addestramento e MCP | `createEngine` e `--serve` compatibili con OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` nativi, telemetria NVML 2s senza stalli `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` autenticato), suite di decodifica speculativa (`NgramModPool` per slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` conv a 2 stadi + selettore bilineare + anello 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` e verifica probabilistica esatta), server e client MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), trainer QLoRA/DoRA in Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + esportazione PEFT/GGUF), `pipeline()` compatibile con Transformers.js, addestramento da zero (`Value`, `createMicroGPT`) |
| Editor di modelli | Esportazione a singolo passaggio e streaming >2 GB in `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded), backup in memoria e IndexedDB (CRC32/SHA-256), Undo/Redo, ri-quantizzazione a 15 dtype + 9 ricette e imatrix, modifica dei layer e `frankenmerge`, merge Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portabile (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) e hot-stacking Runtime Multi-LoRA/DoRA non distruttivo |
| Multi-Modello e media dal vivo | Hybrid RAG offline (BM25 + Dense + RRF + caricatore di cartelle), Semantic Cache LRU O(1), decodifica speculativa, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), input vocale/registrazione WAV/TTS/webcam (`createLiveMedia`) |
| Sicurezza | Rifiuta `.pt` / `.pkl` prima del parsing, crittografia dei modelli AES-256-GCM, barriera a 5 livelli contro prompt/RAG/tool injection (`createInjectionBarrier`), `runJsSandboxAsync` isolata in realm, firewall PII (`createPrivacyFirewall`), `EndpointRegistryGuard` per utente resistente ai symlink, audit red-team avversariale multi-passata da 91 bug (incluse guardie di allineamento/NULL sui puntatori device CUDA, SIMD batch mascherato via CPUID, troncamento del KV obsoleto in `KvCache::copy_prefix_from` e tabella `f16Tbl` autonoma sullo heap JS attraverso `mem.grow`), workspace `nanojsllm serve` / MCP / Pure-Rust rafforzato (blocco di symlink, ADS e nomi di dispositivi riservati, sandbox delimitata, protezione loopback SSRF/CRLF, aggiornamenti atomici solo HTTPS) e verifica UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Avvio rapido

### Prova in locale dopo la clonazione (nessun `npm install` richiesto)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Esegui la demo Node.js con il modello js-nano incluso
npm run demo

# Oppure avvia un server statico locale per la Web UI (apri http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativa: python -m http.server 8000
# Oppure apri NanoJSLLM-all.html direttamente nel browser senza server
```

### `pipeline()` (compatibile con Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat compatibile con OpenAI e barriera anti-injection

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

Tutte le pagine includono localizzazione completa in 30 lingue (449 chiavi x 30 lingue in `i18n.js`, zero fallback), keep-alive della pagina senza scaricamento (`NanoKeepAlive`), layout responsivo per smartphone/tablet/desktop (`NanoLayout`), persistenza opzionale della sessione (`NanoSession`) e caricamento drag-and-drop multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Workspace completo con modalità Chat e Code Agent autonomo, barra di telemetria in tempo reale (tok/s, TPM, ETA, utilizzo GPU, indicatore di contesto), caricatore multi-shard/DFlash/Vision mmproj, RAG su cartelle, media voce/fotocamera, ispettore tensori e generatore di codice di incorporamento.
- [`chat.html`](../chat.html): Interfaccia essenziale solo chat senza pannelli Code/Agent (disponibile anche nel bundle offline a file singolo `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Editor di modelli a singolo passaggio con backup, statistiche, ri-quantizzazione, rimozione dei layer, merge e fine-tuning LoRA/DoRA.
- [`multi.html`](../multi.html): Virtual paging multi-modello, connettori IA esterni, Broadcast / Pipeline / Debate e Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Widget compatto incorporabile e script loader su una sola riga.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Esempio minimale autonomo per browser.

## Importazione a file singolo o modulare

Importa il bundle a file singolo (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) oppure singoli sottopercorsi (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Pure-Rust nativo Zero-Node & UEFI Bare-Metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Esegui l'intero motore browser desktop a 7 schede, la CLI di inferenza, il server OpenAI, il server MCP 2025-03-26, il trainer QLoRA/DoRA, il mesh locale RAG/Workspace/Editor/Council e il generatore di immagini OS UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 dtype `#![no_std]`, motore GPU PCIe bare-metal universale multi-vendor, tastiera unificata `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mouse/touch `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse ed enumerazione live `EFI_USB_IO_PROTOCOL` + riscansione USB hot-plug post-avvio) con 0 Node.js, 0 Chrome e 0 crate Cargo esterne (verificato su Windows, Docker Linux x86_64 senza `node` e avvio live del firmware UEFI QEMU/OVMF con doppia GPU + USB xHCI/PS2 — consulta [`shell/README.md`](../shell/README.md) e [`uefi/README.it.md`](uefi/README.it.md) per le guide complete all'avvio via USB/QEMU/Docker e ai comandi Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI a 7 schede e 30 lingue (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifica 7 schede, 30 lingue, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Compila BOOTX64.EFI in Pure-Rust + immagine ESP GPT/FAT32 verificata (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Test e benchmark

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 test in Pure-Rust (101 lib + 11 bin + 1 doc, 0 warning con RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 test #![no_std] bare-metal UEFI (21 dtype #![no_std], supporto ATEM, 0 warning)
npm test                                     # 129 suite di test JS + 126 export statici + 85 pipeline WGSL lazy + test MCP
npm run test:diff                            # Differenziale cross-runtime Golden Logits a 3 livelli (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Controllo statico dei binding CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Valutazione bilingue JP/EN della qualità
npm run bench                                # Velocità di inferenza e accuratezza della quantizzazione
npm run demo                                 # Demo Node.js opzionale
npm run verify:watermark                     # Verifica della provenienza Ed25519 su 29 file (53 livelli)
```

Throughput CPU di riferimento sui modelli inclusi (`goldenMaxErr = 0`):

| Modello | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust nativo (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms caricamento, 8 MB RAM totale (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Provenienza

Tutti i 29 file sorgente/HTML (53 livelli) e i 3 modelli inclusi (9 livelli) contengono filigrane passive ASCII Ed25519 (`PROVENANCE.json`):

- Versione: `v2.0.0` (`2026-12-23`, vedi [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) e [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autore: `kk9287lo` (alias `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Chiave pubblica Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Supporto

Se NanoJSLLM ti è utile, valuta di sostenere lo sviluppo continuo su Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licenza

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
