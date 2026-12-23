<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Språk: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | Svenska | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Beroendefri LLM-körtid i ren JavaScript, modellredigerare och lokalt/externt mesh — kombinerat med en 100% Zero-Node Pure-Rust multi-GPU-motor (`nanojsllm-shell`) och en OS-fri `#![no_std]` bare-metal UEFI AI-dator (`BOOTX64.EFI`).

Körs i webbläsare, WebWorkers, Node.js (CJS/ESM), Bun, Deno och Cloudflare Workers utan externa körtidspaket ([`sbom.cdx.json`](../sbom.cdx.json)), eller helt fristående med 0 Chrome, 0 Node.js och 0 externa Cargo-crates på Windows, Linux, macOS, Docker och bare-metal x86_64 UEFI-firmware. Pure-JS använder valfri WebGPU-acceleration (85 lazy-kompilerade WGSL-pipelines), 42 inline WASM SIMD128-kärnor och en låsfri flerkärnig `WorkerPool`, med smidig automatisk fallback till tile-baserade CPU-kärnor.

## Funktioner

| Område | Detaljer |
| --- | --- |
| Arkitekturer | Arkitekturoberoende strukturell autoupptäckt för nya/framtida Transformers och hybrider (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE per lager, delad 2D/3D MLA, kopplad K=V, QK/V-Norm, vektor-LayerScale, linear/FFN/router/head-bias), samt verifierat stöd för DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE-förtokeniserare, UTF-8-säker `ReasoningBudgetGuard` + låsningsfri `CompositeConstraint`, verifierad upp till `11.22 tok/s` `49/52L + Head GPU` Split-Resident på 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) och GPU-resident `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), inbyggd `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (både Pure-JS och Pure-Rust) |
| Kvantisering (39 GGUF-format) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (med tillhörande `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` m.fl. (39 GGUF-kvantiseringsformat, 15 kodbara datatyper + 9 recept för blandad precision `QUANT_RECIPES`; `21` datatyper `#![no_std]` i UEFI) |
| Format och lagring | `.gguf` (inklusive multi-shard `-NNNNN-of-NNNNN` strömning och OPFS), `.safetensors`, `.photon` v1 hierarkiska containrar, `llama2.c .bin`, Pure-JS och Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, crate-fri PNG/BMP/PPM-avkodare), WAV/Log-Mel-ljud |
| Acceleration och KV | Pure-JS: 85 lazy-kompilerade WebGPU WGSL-pipelines, 42 inline WASM SIMD128-kärnor, låsfri `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, alla 7 inbyggda IQ-grid PTX 7.0-kärnor `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, dellagers `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU-avlastning `0..split_l` + `Head` GPU inkl. 2-raders AVX2 `IQ3_XXS`/`IQ4_XS`, Windows WDDM `ullAvailPageFile` commit-medveten VRAM-styrning, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, hårdvaru-Tensor Core MMA `m16n8k16`, asynkron `copy_stream`, uppdelad Permanent/Dynamic 8-klassig `CRF-LRU` MoE VRAM-bank, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM Lazy 512-Token Slab-växande CPU `KvCache` (`0` CPU-byte på GPU-residenta lager) + BasinKV 4.5-bitars `NVFP4` skiktad KV-cache + `SPHERE_INT4` kallblockindexering + CUDA `NVFP4` lazy slabs, `f16`/`q8`/`k8v4` KV-cache och `NJKV2` SSD KV-snapshots |
| Högnivå-API:er, träning och MCP | OpenAI-kompatibla `createEngine` och `--serve` (Continuous Batching `GET /v1/batch/stats`, inbyggda `tools`/`tool_calls`, stoppfri 2s NVML-telemetri `/v1/telemetry`, `/betelgeuse/telemetry`, autentiserad `POST /v1/telemetry/profile`; svit för spekulativ avkodning: per-slot `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` med 2-stegskonvolution + bilinjär väljare + 2304-ring, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` och exakt probabilistisk verifiering), MCP 2025-03-26 server och klient (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA-tränare (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF-export), Transformers.js `pipeline()`, träning från grunden (`Value`, `createMicroGPT`) |
| Modellredigerare | Enkelpass- och >2 GB strömmande `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + shardad) export, säkerhetskopiering i minne och IndexedDB (CRC32/SHA-256), Ångra/Gör om, omkvantisering med 15 datatyper + 9 recept och imatrix, lagerredigering och `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA-sammanslagning, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, portabel LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) och icke-muterande Runtime Multi-LoRA/DoRA hot-stacking |
| Multimodell och live-media | Offline Hybrid RAG (BM25 + Dense + RRF + mappinläsare), O(1) LRU semantisk cache, spekulativ avkodning, multimodell-inläsare, adaptiv replikpool, Model Council (`createModelCouncil`), röstinmatning/WAV-inspelning/TTS/webbkamera (`createLiveMedia`) |
| Säkerhet | Avvisar `.pt` / `.pkl` före parsning, AES-256-GCM modellkryptering, 5-lagers barriär mot prompt-/RAG-/verktygsinjektion (`createInjectionBarrier`), realm-isolerad `runJsSandboxAsync`, PII-brandvägg (`createPrivacyFirewall`), symlänksäker användarspecifik `EndpointRegistryGuard`, flerstegs fientlig red-team-granskning med 91 åtgärdade buggar (inklusive CUDA-enhetspekares justerings-/NULL-skydd, CPUID-maskerad batch-SIMD, rensning av inaktuellt KV i `KvCache::copy_prefix_from` samt fristående JS-heap `f16Tbl` över `mem.grow`), härdad `nanojsllm serve` / MCP / Pure-Rust-arbetsyta (blockering av symlänkar, ADS och reserverade enheter, begränsad sandlåda, loopback SSRF/CRLF-skydd, atomära HTTPS-uppdateringar) och PE32+/GPT/FAT32/SHA-256 UEFI-verifiering ([`SECURITY.md`](../SECURITY.md)) |

## Snabbstart

### Testa lokalt efter kloning (kräver ingen `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Kör Node.js-demon med den medföljande js-nano-modellen
npm run demo

# Eller starta en lokal statisk server för Web UI (öppna http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativ: python -m http.server 8000
# Eller öppna NanoJSLLM-all.html direkt i en webbläsare utan server
```

### `pipeline()` (Transformers.js-kompatibel)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-kompatibel chatt med injektionsbarriär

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

## Web UI och Embed Kit

Alla sidor har fullständig lokalisering på 30 språk (449 nycklar x 30 språk i `i18n.js`, noll fallback), sidbevarande utan urladdning (`NanoKeepAlive`), responsiv mobil-/surfplatte-/datorlayout (`NanoLayout`), valfri sessionslagring (`NanoSession`) och dra-och-släpp-inläsning för multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Komplett arbetsyta med chatt- och autonomt kodagentläge, live-telemetriband (tok/s, TPM, ETA, GPU-utnyttjande, kontextmätare), multi-shard/DFlash/Vision mmproj-inläsare, mapp-RAG, röst-/kameramedia, tensorinspektör och inbäddningskodgenerator.
- [`chat.html`](../chat.html): Avskalat chattgränssnitt utan Code/Agent-paneler (även paketerat som offline-enfilsversionen `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Enkelpass-modellredigerare med säkerhetskopior, statistik, omkvantisering, lagerborttagning, sammanslagning och LoRA/DoRA-finjustering.
- [`multi.html`](../multi.html): Virtuell sidväxling för flera modeller, externa AI-kopplingar, Broadcast / Pipeline / Debate och Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompakt inbäddningsbar widget och enrads-laddningsskript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalt fristående webbläsarexempel.

## Enfils- eller modulär import

Importera enfilspaketet (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) eller enskilda delsökvägar (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native och Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Kör hela skrivbordswebbläsarmotorn med 7 flikar, inferens-CLI, OpenAI-server, MCP 2025-03-26-server, QLoRA/DoRA-tränare, lokalt RAG/Workspace/Editor/Council-mesh och `#![no_std]` bare-metal UEFI OS-avbildningsbyggare (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` datatyper `#![no_std]`, universell flertillverkares bare-metal PCIe GPU-motor, enhetligt tangentbord `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mus/pekskärm `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse och live-uppräkning via `EFI_USB_IO_PROTOCOL` + USB hot-plug-omskanning efter uppstart) med 0 Node.js, 0 Chrome och 0 externa Cargo-crates (verifierat på Windows, Linux x86_64 Docker utan `node` och live-uppstart i dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI-firmware — se [`shell/README.md`](../shell/README.md) och [`uefi/README.sv.md`](uefi/README.sv.md) för fullständiga guider om USB/QEMU/Docker-uppstart och Ring-0-kommandon):

```bash
./nanojsllm-shell                                         # 7-flikars 30-språkigt Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifiera 7 flikar, 30 språk, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust kompilering av BOOTX64.EFI + verifierad GPT/FAT32 ESP-avbildning (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js paketerare (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tester och prestandamätningar

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust enhets- och doktester (101 lib + 11 bin + 1 doc, 0 varningar med RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI-tester (21 datatyper #![no_std], SIMD/GPU/Input/USB/PS2/motor/drivrutin, 0 varningar)
npm test                                     # 129 JS-testsviter + statisk bindningskontroll av 126 exporter + 85 lazy WGSL-pipelines + MCP-tester
npm run test:diff                            # 3-lagers Cross-Runtime Golden Logits differentialtest (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statisk bindningskontroll för CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Tvåspråkig JP/EN kvalitetsutvärdering
npm run bench                                # Inferenshastighet och kvantiseringsnoggrannhet
npm run demo                                 # Valfri Node.js-demo
npm run verify:watermark                     # Ed25519 ursprungsverifiering för 29 filer (53 lager)
```

Referensgenomströmning på CPU för medföljande modeller (`goldenMaxErr = 0`):

| Modell | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms laddning, 8 MB totalt RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Ursprung (Provenance)

Alla 29 käll-/HTML-filer (53 lager) och 3 medföljande modeller (9 lager) bär passiva ASCII Ed25519-vattenmärken (`PROVENANCE.json`):

- Version: `v2.0.0` (`2026-12-23`, se [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) och [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Författare: `kk9287lo` (även känd som `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 publik nyckel: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Stöd

Om NanoJSLLM är användbart för dig kan du gärna stödja fortsatt utveckling på Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licens

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
