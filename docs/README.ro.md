<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Limbi: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | Română | [Magyar](README.hu.md)

Runtime LLM, editor de modele și rețea mesh locală/externă scrise în JavaScript pur fără dependențe — însoțite de un motor multi-GPU 100% Zero-Node Pure-Rust (`nanojsllm-shell`) și un calculator AI bare-metal UEFI `#![no_std]` fără sistem de operare (`BOOTX64.EFI`).

Rulează în browsere, WebWorkers, Node.js (CJS/ESM), Bun, Deno și Cloudflare Workers fără pachete externe de runtime ([`sbom.cdx.json`](../sbom.cdx.json)), sau complet autonom cu 0 Chrome, 0 Node.js și 0 crate-uri Cargo externe pe Windows, Linux, macOS, Docker și firmware x86_64 UEFI bare-metal. Pure-JS folosește accelerare WebGPU opțională (85 de pipeline-uri WGSL compilate lazy), 42 de nuclee inline WASM SIMD128 și un `WorkerPool` multi-core lock-free, revenind automat și cursiv la nuclee CPU tiled.

## Capabilități

| Domeniu | Detalii |
| --- | --- |
| Arhitecturi | Auto-descoperire structurală agnostică de arhitectură pentru modele Transformer și hibride noi/viitoare (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE per strat, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, bias-uri linear/FFN/router/head), plus suport verificat pentru DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + pre-tokenizator BPE `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` + `ReasoningBudgetGuard` sigur UTF-8 + `CompositeConstraint` fără deadlock, verificat până la `11.22 tok/s` `49/52L + Head GPU` Split-Resident pe 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & `DFlash` / `DFlash-2` rezident pe GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, poartă GDN `sigmoid`, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (atât Pure-JS, cât și Pure-Rust) |
| Cuantizare (39 de formate GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (cu tensori însoțitori `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` și alte variante (39 de formate de cuantizare GGUF, 15 tipuri codificabile + 9 rețete cu precizie mixtă `QUANT_RECIPES`; `21` dtypes `#![no_std]` în UEFI) |
| Formate & Stocare | `.gguf` (inclusiv streaming multi-shard `-NNNNN-of-NNNNN` & OPFS), `.safetensors`, containere ierarhice `.photon` v1, `llama2.c .bin`, GGUF `mmproj` Vision în Pure-JS & Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, decodor PNG/BMP/PPM fără crate-uri), audio WAV/Log-Mel |
| Accelerare & KV | Pure-JS: 85 de pipeline-uri WebGPU WGSL compilate lazy, 42 de nuclee inline WASM SIMD128, `WorkerPool` lock-free; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, toate cele 7 nuclee native IQ-grid CUDA PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, offload parțial pe straturi `Split-Resident` Zero-Sync GPU + CPU AVX2 pe 2 rânduri `0..split_l` + `Head` GPU incluzând AVX2 pe 2 rânduri `IQ3_XXS`/`IQ4_XS`, guvernanță VRAM conștientă de commit-ul Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Hardware Tensor Core MMA `m16n8k16`, `copy_stream` asincron, bancă VRAM MoE `CRF-LRU` cu 8 clase divizată Permanent/Dynamic, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` CPU Zero-OOM crescut lazy în slab-uri de 512 tokeni (`0` octeți CPU pe straturile rezidente în GPU) + cache KV pe niveluri BasinKV 4.5-bit `NVFP4` + indexare blocuri reci `SPHERE_INT4` + slab-uri lazy CUDA `NVFP4`, cache KV `f16`/`q8`/`k8v4` & snapshot-uri KV pe SSD `NJKV2` |
| API-uri de nivel înalt, Antrenare & MCP | `createEngine` & `--serve` compatibile OpenAI (Continuous Batching `GET /v1/batch/stats`, suport nativ `tools`/`tool_calls`, telemetrie NVML 2s fără blocaj `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` autentificat; suită de decodare speculativă: `NgramModPool` per slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` cu convoluție în 2 etape + selector biliniar + inel 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` și verificare probabilistică exactă), server și client MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), antrenor QLoRA/DoRA în Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + export PEFT/GGUF), `pipeline()` compatibil Transformers.js, antrenare de la zero (`Value`, `createMicroGPT`) |
| Editor de modele | Export `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) într-o singură trecere și în streaming >2 GB, backup în memorie & IndexedDB (CRC32/SHA-256), Undo/Redo, recuantizare 15 tipuri + 9 rețete & imatrix, editare straturi & `frankenmerge`, fuzionare Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portabil (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) și hot-stacking Runtime Multi-LoRA/DoRA fără modificarea modelului |
| Multi-Model & Media live | RAG hibrid offline (BM25 + Dense + RRF + încărcător de foldere), cache semantic LRU O(1), Speculative Decoding, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), intrare vocală/înregistrare WAV/TTS/webcam (`createLiveMedia`) |
| Securitate | Respinge `.pt` / `.pkl` înainte de parsare, criptare modele AES-256-GCM, barieră în 5 straturi împotriva injecțiilor prompt/RAG/tool (`createInjectionBarrier`), `runJsSandboxAsync` izolat pe realm, firewall PII (`createPrivacyFirewall`), `EndpointRegistryGuard` per utilizator sigur la symlink-uri, audit adversarial red-team în mai multe treceri cu 91 de erori remediate (inclusiv protecții de aliniere/NULL pentru pointerii de dispozitiv CUDA, SIMD pe loturi mascat prin CPUID, trunchierea KV învechit în `KvCache::copy_prefix_from` și `f16Tbl` independent pe heap-ul JS la `mem.grow`), spațiu de lucru întărit `nanojsllm serve` / MCP / Pure-Rust (blocare symlink, ADS și dispozitive rezervate, sandbox delimitat, protecție loopback SSRF/CRLF, actualizări atomice exclusiv HTTPS) și verificare UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Pornire rapidă

### Încearcă local după clonare (fără `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Rulează demo-ul Node.js cu modelul inclus js-nano
npm run demo

# Sau pornește un server static local pentru interfața Web (deschide http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativă: python -m http.server 8000
# Sau deschide NanoJSLLM-all.html direct în browser fără server
```

### `pipeline()` (compatibil Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat compatibil OpenAI cu barieră anti-injecție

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

## Interfață Web & Embed Kit

Toate paginile includ localizare completă în 30 de limbi (449 chei x 30 limbi în `i18n.js`, zero fallback), menținerea paginii active fără descărcare (`NanoKeepAlive`), layout responsiv pentru telefon/tabletă/desktop (`NanoLayout`), persistență opțională a sesiunii (`NanoSession`) și încărcare drag-and-drop pentru multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Spațiu de lucru complet cu modurile Chat & Autonomous Code Agent, bandă de telemetrie live (tok/s, TPM, ETA, utilizare GPU, indicator context), încărcător multi-shard/DFlash/Vision mmproj, RAG pe foldere, media voce/cameră, inspector de tensori și generator de cod de integrare.
- [`chat.html`](../chat.html): Interfață simplificată exclusiv pentru chat, fără panourile Code/Agent (inclusă și ca fișier unic offline `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Editor de modele într-o singură trecere cu backup-uri, statistici, recuantizare, eliminare de straturi, fuzionare și fine-tuning LoRA/DoRA.
- [`multi.html`](../multi.html): Paginare virtuală multi-model, conectori AI externi, Broadcast / Pipeline / Debate și Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Widget compact integrabil și script de încărcare într-o singură linie.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Exemplu minimal autonom de browser.

## Import într-un singur fișier sau modular

Importați pachetul într-un singur fișier (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) sau sub-căi individuale (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Nativ & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Rulați întregul motor desktop cu 7 file, CLI-ul de inferență, serverul OpenAI, serverul MCP 2025-03-26, antrenorul QLoRA/DoRA, mesh-ul local RAG/Workspace/Editor/Council și generatorul de imagini OS `#![no_std]` bare-metal UEFI (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` dtypes `#![no_std]`, motor universal bare-metal PCIe GPU multi-producător, tastatură unificată `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mouse/tactil `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse și enumerare live `EFI_USB_IO_PROTOCOL` + rescanare USB hot-plug după boot) cu 0 Node.js, 0 Chrome și 0 crate-uri Cargo externe (verificat pe Windows, Linux x86_64 Docker fără `node` și pornire live pe firmware QEMU/OVMF UEFI dual-GPU + xHCI USB/PS2 — consultați [`shell/README.md`](../shell/README.md) și [`uefi/README.ro.md`](uefi/README.ro.md) pentru ghidurile complete de boot USB/QEMU/Docker și comenzi Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI cu 7 file și 30 de limbi (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verificare 7 file, 30 de limbi, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Compilare Pure-Rust BOOTX64.EFI + imagine GPT/FAT32 ESP verificată (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Teste & Benchmark-uri

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 teste unitare & doc Pure-Rust (101 lib + 11 bin + 1 doc, 0 avertismente cu RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 teste #![no_std] bare-metal UEFI (21 dtypes #![no_std], SIMD/GPU/Input/USB/PS2/motor/driver, 0 avertismente)
npm test                                     # 129 de suite de teste JS + verificare statică a 126 de exporturi + 85 de pipeline-uri WGSL lazy + teste MCP
npm run test:diff                            # Diferențial Cross-Runtime Golden Logits pe 3 straturi (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Verificare statică de legături CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Evaluare bilingvă de calitate JP/EN
npm run bench                                # Viteză de inferență & precizie de cuantizare
npm run demo                                 # Demo opțional Node.js
npm run verify:watermark                     # Verificare de proveniență Ed25519 pe 29 de fișiere (53 de straturi)
```

Randament CPU de referință pe modelele incluse (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | încărcare 293.3 ms, 8 MB RAM total (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Proveniență

Toate cele 29 de fișiere sursă/HTML (53 de straturi) și 3 modele incluse (9 straturi) conțin filigrane pasive ASCII Ed25519 (`PROVENANCE.json`):

- Versiune: `v2.0.0` (`2026-12-23`, consultați [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) și [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (cunoscut și ca `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Cheie publică Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Susținere

Dacă NanoJSLLM vă este util, luați în considerare susținerea dezvoltării continue pe Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licență

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
