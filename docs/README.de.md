<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Sprachen: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | Deutsch | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Abhängigkeitsfreie LLM-Laufzeitumgebung, Modelleditor und lokales/externes Mesh in reinem JavaScript — kombiniert mit einer zu 100% Node-freien Multi-GPU-Engine in reinem Rust (`nanojsllm-shell`) und einem betriebssystemfreien `#![no_std]` Bare-Metal-UEFI-KI-Computer (`BOOTX64.EFI`).

Läuft in Browsern, WebWorkers, Node.js (CJS/ESM), Bun, Deno und Cloudflare Workers ohne externe Laufzeitpakete ([`sbom.cdx.json`](../sbom.cdx.json)) — oder vollständig eigenständig mit 0 Chrome, 0 Node.js und 0 externen Cargo-Crates unter Windows, Linux, macOS, Docker sowie auf Bare-Metal-x86_64-UEFI-Firmware. Pure-JS nutzt optionale WebGPU-Beschleunigung (85 verzögert kompilierte WGSL-Pipelines), 42 eingebettete WASM-SIMD128-Kernel sowie einen lock-freien Multi-Core-`WorkerPool` und fällt automatisch sauber auf gekachelte CPU-Kernel zurück.

## Fähigkeiten

| Bereich | Details |
| --- | --- |
| Architekturen | Architekturunabhängige strukturelle Auto-Erkennung für unbekannte/zukünftige Transformer- und Hybrid-Modelle (LayerNorm/RMSNorm, parallele Attn+FFN, Dual MoE+Dense FFN, schichtweise NoPE, geteilte 2D/3D-MLA, gekoppeltes K=V, QK/V-Norm, Vektor-LayerScale, Linear-/FFN-/Router-/Head-Biases), plus verifizierte Unterstützung für DeepSeek-V4.1 (282.85 GB 7-Shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE-Pre-Tokenizer + UTF-8-sicherer `ReasoningBudgetGuard` + deadlock-freie `CompositeConstraint`, verifiziert bis zu `11.22 tok/s` `49/52L + Head GPU` Split-Resident auf 13.44 GB `GSQ-RCO-IQ3_S`), natives `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & GPU-residentes `DFlash`/`DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (sowohl in Pure-JS als auch in Pure-Rust) |
| Quantisierung (39 GGUF-Formate) | 39 GGUF-Quantisierungsformate inkl. `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (mit begleitenden `.scale`/`.input_scale`) und `Q2_0_g64` (15 kodierbare Datentypen + 9 Mixed-Precision-`QUANT_RECIPES`; 21 `#![no_std]`-Datentypen in UEFI) |
| Formate & Speicher | `.gguf` (einschließlich Multi-Shard `-NNNNN-of-NNNNN`-Streaming & OPFS), `.safetensors`, hierarchische `.photon`-v1-Container, `llama2.c .bin`, Pure-JS- & Pure-Rust-GGUF-`mmproj`-Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, PNG/BMP/PPM-Decoder ohne Crates), WAV/Log-Mel-Audio |
| Beschleunigung & KV | Pure-JS: 85 verzögert kompilierte WebGPU-WGSL-Pipelines, 42 eingebettete WASM-SIMD128-Kernel, lock-freier `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, alle 7 nativen IQ-Grid-PTX-7.0-Kernel `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, Partial-Layer `Split-Resident` Zero-Sync-GPU + 2-Row-AVX2-CPU-Offload `0..split_l` + `Head` GPU inkl. 2-Row-AVX2 `IQ3_XXS`/`IQ4_XS`, Commit-bewusste Windows-WDDM-`ullAvailPageFile`-VRAM-Steuerung, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Hardware Tensor Core MMA `m16n8k16`, asynchroner `copy_stream`, geteilte Permanent/Dynamic-8-Klassen-`CRF-LRU`-MoE-VRAM-Bank, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM verzögert in 512-Token-Slabs wachsender CPU-`KvCache` (`0` CPU-Bytes auf GPU-residenten Schichten) + gestufter 4.5-Bit-`NVFP4`-KV-Cache BasinKV + `SPHERE_INT4`-Kaltblock-Indexierung + lazy CUDA-`NVFP4`-Slabs sowie `f16`/`q8`/`k8v4`-KV-Cache & `NJKV2`-SSD-KV-Snapshots |
| High-Level-APIs, Training & MCP | OpenAI-kompatibles `createEngine` & `--serve` (Continuous Batching `GET /v1/batch/stats`, native `tools`/`tool_calls`, Suite für spekulatives Dekodieren: Pro-Slot-`NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` mit 2-stufiger Konvolution + bilinearem Selektor + 2304-Ring, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, exakte probabilistische Verifikation sowie Gemma-4-`nextn`-MTP), verzögerungsfreie 2s-NVML-Telemetrie (`/v1/telemetry`, `/betelgeuse/telemetry`, authentifiziertes `POST /v1/telemetry/profile`), MCP 2025-03-26 Server & Client (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA-Trainer (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF-Export), Transformers.js-`pipeline()`, Training von Grund auf (`Value`, `createMicroGPT`) |
| Modelleditor | Single-Pass- & >2 GB Streaming-Export für `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + geshardet), Speicher- & IndexedDB-Backup (CRC32/SHA-256), Undo/Redo, 15-Dtype- + 9-Rezepte-Re-Quantisierung & imatrix, Schichtbearbeitung & `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA-Merge, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, portables LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) & nicht-mutierendes Runtime-Multi-LoRA/DoRA-Hot-Stacking |
| Multi-Modell & Live-Medien | Offline Hybrid-RAG (BM25 + Dense + RRF + Ordner-Loader), O(1)-LRU-Semantic-Cache, spekulatives Dekodieren, Multi-Model-Loader, adaptiver Replikat-Pool, Model Council (`createModelCouncil`), Spracheingabe/WAV-Aufnahme/TTS/Webcam (`createLiveMedia`) |
| Sicherheit | Lehnt `.pt` / `.pkl` vor dem Parsen ab, AES-256-GCM-Modellverschlüsselung, 5-schichtige Prompt-/RAG-/Tool-Injection-Barriere (`createInjectionBarrier`), Realm-isolierte `runJsSandboxAsync`, PII-Firewall (`createPrivacyFirewall`), symlink-sicherer benutzerbezogener `EndpointRegistryGuard`, mehrstufiger adversarialer Red-Team-Audit über 91 Fehler (einschließlich CUDA-Device-Pointer-Alignment-/NULL-Guards, CPUID-maskiertem Batch-SIMD, Abschneiden veralteter KV-Einträge in `KvCache::copy_prefix_from` sowie eigenständiger JS-Heap-`f16Tbl` über `mem.grow` hinweg), gehärteter `nanojsllm serve`- / MCP- / Pure-Rust-Arbeitsbereich (Blockierung von Symlinks, ADS & reservierten Gerätenamen, begrenzte Sandbox, Loopback-SSRF-/CRLF-Schutz, atomare Updates ausschließlich über HTTPS) sowie PE32+/GPT/FAT32/SHA-256-UEFI-Verifikation ([`SECURITY.md`](../SECURITY.md)) |

## Schnellstart

### Nach dem Klonen lokal ausprobieren (kein `npm install` erforderlich)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Node.js-Demo mit dem enthaltenen js-nano-Modell ausführen
npm run demo

# Oder einen lokalen statischen Server für die Web-UI starten (http://localhost:8000/index.html öffnen)
npx http-server . -p 8000
# Alternative: python -m http.server 8000
# Oder NanoJSLLM-all.html direkt im Browser ohne Server öffnen
```

### `pipeline()` (kompatibel mit Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-kompatibler Chat mit Injection-Barriere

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

## Web-UI & Embed Kit

Alle Seiten bieten eine vollständige Lokalisierung in 30 Sprachen (449 Schlüssel x 30 Sprachen in `i18n.js`, ohne Fallback), entladefreies Seiten-Keep-Alive (`NanoKeepAlive`), responsives Smartphone-/Tablet-/Desktop-Layout (`NanoLayout`), optionale Sitzungspersistenz (`NanoSession`) sowie Drag-and-Drop-Laden für Multi-Shard-, DFlash-, Vision- und LoRA-Dateien.

- [`index.html`](../index.html): Vollständiger Arbeitsbereich mit Chat- und autonomen Code-Agent-Modi, Live-Telemetrieleiste (tok/s, TPM, ETA, GPU-Auslastung, Kontextanzeige), Multi-Shard-/DFlash-/Vision-mmproj-Loader, Ordner-RAG, Sprach-/Kamera-Medien, Tensor-Inspektor und Embed-Code-Generator.
- [`chat.html`](../chat.html): Schlanke reine Chat-Oberfläche ohne Code-/Agent-Panels (auch als Offline-Einzeldatei `NanoJSLLM-chat.html` gebündelt).
- [`editor.html`](../editor.html): Single-Pass-Modelleditor mit Backups, Statistiken, Re-Quantisierung, Schichtentfernung, Merging und LoRA/DoRA-Feintuning.
- [`multi.html`](../multi.html): Multi-Modell-Virtual-Paging, externe KI-Konnektoren, Broadcast / Pipeline / Debate und Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompaktes einbettbares Widget und einzeiliges Loader-Skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimales eigenständiges Browser-Beispiel.

## Einzeldatei- oder modularer Import

Importieren Sie das Einzeldatei-Bundle (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) oder einzelne Unterpfade (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Führen Sie die gesamte 7-Tab-Desktop-Browser-Engine, Inferenz-CLI, den OpenAI-Server, den MCP 2025-03-26 Server, den QLoRA/DoRA-Trainer, das lokale RAG-/Workspace-/Editor-/Council-Mesh sowie den `#![no_std]` Bare-Metal-UEFI-OS-Image-Builder (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 `#![no_std]`-Datentypen, universelle herstellerübergreifende Bare-Metal-PCIe-GPU-Engine, einheitliche Tastatur `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Maus/Touch `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse und `EFI_USB_IO_PROTOCOL` Live-Enumeration + Post-Boot-USB-Hot-Plug-Rescan) mit 0 Node.js, 0 Chrome und 0 externen Cargo-Crates aus (verifiziert unter Windows, Linux x86_64 Docker ohne installiertes `node` sowie im Live-Dual-GPU- + xHCI-USB/PS2-QEMU/OVMF-UEFI-Firmware-Boot — siehe [`shell/README.md`](../shell/README.md) und [`uefi/README.de.md`](uefi/README.de.md) für vollständige USB-/QEMU-/Docker-Boot- und Ring-0-Befehlsanleitungen):

```bash
./nanojsllm-shell                                         # 7-Tab 30-Sprachen Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Prüft 7 Tabs, 30 Sprachen, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust-Kompilierung von BOOTX64.EFI + verifiziertem GPT/FAT32-ESP-Image (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js Bundler (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tests & Benchmarks

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust-Tests (101 lib + 11 bin + 1 doc, 0 Warnungen unter RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] Bare-Metal-UEFI-Tests (21 #![no_std]-Datentypen, ATEM-Support, 0 Warnungen)
npm test                                     # 129 JS-Testsuiten + 126 statische Exporte + 85 verzögert kompilierte WGSL-Pipelines + MCP-Tests
npm run test:diff                            # 3-Schicht-Golden-Logits-Differentialtest über Runtimes (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statische CJS/ESM/Subpath/d.ts/WGSL-Binding-Prüfung
npm run eval                                 # Zweisprachige JP/EN-Qualitätsevaluierung
npm run bench                                # Inferenzgeschwindigkeit & Quantisierungsgenauigkeit
npm run demo                                 # Optionale Node.js-Demo
npm run verify:watermark                     # Ed25519-Wasserzeichen-Verifikation für 29 Dateien (53 Schichten)
```

Referenz-CPU-Durchsatz auf den enthaltenen Modellen (`goldenMaxErr = 0`):

| Modell | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms Laden, 8 MB Gesamt-RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Herkunft (Provenance)

Alle 29 Quell-/HTML-Dateien (53 Schichten) und 3 enthaltenen Modelle (9 Schichten) tragen passive ASCII-Ed25519-Wasserzeichen (`PROVENANCE.json`):

- Version: `v2.0.0` (`2026-12-23`, siehe [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) und [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 Public Key: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Unterstützung

Wenn NanoJSLLM für Sie nützlich ist, können Sie die laufende Entwicklung auf Ko-fi unterstützen: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lizenz

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
