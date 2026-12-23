<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Språk: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | Norsk | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Avhengighetsfri LLM-kjøretid i ren JavaScript, modellredigerer og lokalt/eksternt mesh — kombinert med en 100% Zero-Node Pure-Rust multi-GPU-motor (`nanojsllm-shell`) og en OS-fri `#![no_std]` bare-metal UEFI AI-datamaskin (`BOOTX64.EFI`).

Kjører i nettlesere, WebWorkers, Node.js (CJS/ESM), Bun, Deno og Cloudflare Workers uten eksterne kjøretidspakker ([`sbom.cdx.json`](../sbom.cdx.json)), eller helt frittstående med 0 Chrome, 0 Node.js og 0 eksterne Cargo-crates på Windows, Linux, macOS, Docker og bare-metal x86_64 UEFI-fastvare. Pure-JS bruker valgfri WebGPU-akselerasjon (85 lazy-kompilerte WGSL-pipelines), 42 inline WASM SIMD128-kjerner og en låsefri flerkjernet `WorkerPool`, med automatisk og smidig fallback til flisbaserte CPU-kjerner.

## Funksjoner

| Område | Detaljer |
| --- | --- |
| Arkitekturer | Arkitekturuavhengig strukturell autooppdagelse for nye/fremtidige Transformers og hybrider (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE per lag, delt 2D/3D MLA, koblet K=V, QK/V-Norm, vektor-LayerScale, linear/FFN/router/head-bias), samt verifisert støtte for DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE-forhåndstokeniserer + UTF-8-sikker `ReasoningBudgetGuard` + vranglåsfri `CompositeConstraint`, verifisert opptil `11.22 tok/s` `49/52L + Head GPU` Split-Resident på 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) og GPU-resident `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, GDN `sigmoid`-port, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (både Pure-JS og Pure-Rust) |
| Kvantisering (39 GGUF-formater) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (med tilhørende `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` m.fl., totalt 39 GGUF-kvantiseringsformater (15 kodbare datatyper + 9 oppskrifter for blandet presisjon `QUANT_RECIPES`; 21 `#![no_std]` datatyper i UEFI) |
| Formater og lagring | `.gguf` (inkludert multi-shard `-NNNNN-of-NNNNN` strømming og OPFS), `.safetensors`, `.photon` v1 hierarkiske containere, `llama2.c .bin`, Pure-JS og Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, crate-fri PNG/BMP/PPM-dekoder), WAV/Log-Mel-lyd |
| Akselerasjon og KV | Pure-JS: 85 lazy-kompilerte WebGPU WGSL-pipelines, 42 inline WASM SIMD128-kjerner, låsefri `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, alle 7 native CUDA PTX 7.0 IQ-rutenettkjerner `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, delvis lags `Split-Resident` Zero-Sync GPU + 2-raders AVX2 CPU-avlastning `0..split_l` + `Head` GPU inkl. 2-raders AVX2 `IQ3_XXS`/`IQ4_XS`, Windows WDDM `ullAvailPageFile` commit-bevisst VRAM-styring, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), asynkron `copy_stream`, delt Permanent/Dynamic 8-Class `CRF-LRU` MoE VRAM-bank, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM Lazy 512-Token Slab-voksende CPU `KvCache` (`0` CPU-byte på GPU-residente lag) + BasinKV 4.5-bit `NVFP4` lagdelt KV-cache + `SPHERE_INT4` kaldblokkindeksering + CUDA `NVFP4` lazy slabs, `f16`/`q8`/`k8v4` KV-cache og `NJKV2` SSD KV-øyeblikksbilder |
| Høynivå-API-er, trening og MCP | OpenAI-kompatible `createEngine` og `--serve` (Continuous Batching `GET /v1/batch/stats`, innebygde `tools`/`tool_calls`, stoppfri 2s NVML-telemetri `/v1/telemetry`, `/betelgeuse/telemetry`, autentisert `POST /v1/telemetry/profile`), spekulativ dekodingspakke (`NgramModPool` per slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2-trinns conv + bilineær velger + 2304-ring, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` og eksakt sannsynlighetsverifisering), MCP 2025-03-26 server og klient (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA-trener (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF-eksport), Transformers.js `pipeline()`, trening fra bunnen av (`Value`, `createMicroGPT`) |
| Modellredigerer | Enkeltpass- og >2 GB strømmende `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + shardet) eksport, sikkerhetskopiering i minne og IndexedDB (CRC32/SHA-256), Angre/Gjør om, re-kvantisering med 15 datatyper + 9 oppskrifter og imatrix, lagredigering og `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA-sammenslåing, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, portabel LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) og ikke-muterende Runtime Multi-LoRA/DoRA hot-stacking |
| Multimodell og live-medier | Offline Hybrid RAG (BM25 + Dense + RRF + mappelaster), O(1) LRU semantisk cache, spekulativ dekoding, multimodell-laster, adaptiv replikapool, Model Council (`createModelCouncil`), taleinndata/WAV-opptak/TTS/webkamera (`createLiveMedia`) |
| Sikkerhet | Avviser `.pt` / `.pkl` før parsing, AES-256-GCM modellkryptering, 5-lags barriere mot prompt-/RAG-/verktøyinjeksjon (`createInjectionBarrier`), realm-isolert `runJsSandboxAsync`, PII-brannmur (`createPrivacyFirewall`), symlink-sikker `EndpointRegistryGuard` per bruker, flerpass fiendtlig red-team-revisjon med 91 rettede feil (inkludert CUDA-enhetspekerjustering/NULL-vern, CPUID-maskert batch-SIMD, trunkering av foreldet KV i `KvCache::copy_prefix_from` og frittstående JS-heap `f16Tbl` på tvers av `mem.grow`), herdet `nanojsllm serve` / MCP / Pure-Rust-arbeidsområde (blokkering av symlinker, ADS og reserverte enheter, avgrenset sandkasse, loopback SSRF/CRLF-beskyttelse, atomiske HTTPS-oppdateringer) og PE32+/GPT/FAT32/SHA-256 UEFI-verifisering ([`SECURITY.md`](../SECURITY.md)) |

## Hurtigstart

### Prøv lokalt etter kloning (ingen `npm install` kreves)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Kjør Node.js-demoen med den medfølgende js-nano-modellen
npm run demo

# Eller start en lokal statisk server for Web UI (åpne http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativ: python -m http.server 8000
# Eller åpne NanoJSLLM-all.html direkte i en nettleser uten server
```

### `pipeline()` (Transformers.js-kompatibel)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-kompatibel chat med injeksjonsbarriere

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

## Web UI og Embed Kit

Alle sider inkluderer komplett lokalisering på 30 språk (449 nøkler x 30 språk i `i18n.js`, null fallback), sidebevaring uten utlasting (`NanoKeepAlive`), responsiv mobil-/nettbrett-/skrivebordslayout (`NanoLayout`), valgfri øktlagring (`NanoSession`) og dra-og-slipp-lasting for multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Komplett arbeidsområde med chat- og autonom kodeagentmodus, sanntids telemetribånd (tok/s, TPM, ETA, GPU-utnyttelse, kontekstmåler), multi-shard/DFlash/Vision mmproj-laster, mappe-RAG, tale-/kameramedier, tensorinspektør og innbyggingskodegenerator.
- [`chat.html`](../chat.html): Strømlinjeformet ren chat-brukerflate uten Code/Agent-paneler (også pakket som offline enkeltfil `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Enkeltpass-modellredigerer med sikkerhetskopier, statistikk, re-kvantisering, lagfjerning, sammenslåing og LoRA/DoRA-finjustering.
- [`multi.html`](../multi.html): Virtuell sideveksling for flere modeller, eksterne AI-koblinger, Broadcast / Pipeline / Debate og Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompakt innbyggbar widget og én-linjes lasteskript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalt frittstående nettlesereksempel.

## Enkeltfils- eller modulær import

Importer enkeltfilspakken (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) eller individuelle understier (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native og Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Kjør hele 7-faners skrivebordsnettlesermotoren, inferens-CLI, OpenAI-server, MCP 2025-03-26-server, QLoRA/DoRA-trener, lokalt RAG/Workspace/Editor/Council-mesh og `#![no_std]` bare-metal UEFI OS-avbildningsbygger (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 `#![no_std]` datatyper, universell bare-metal PCIe GPU-motor for flere leverandører, samlet tastatur `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mus/berøring `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse og `EFI_USB_IO_PROTOCOL` sanntidsoppregning + ny skanning av USB hot-plug etter oppstart) med 0 Node.js, 0 Chrome og 0 eksterne Cargo-crates (verifisert på Windows, Linux x86_64 Docker uten `node` og live dual-GPU + xHCI USB/PS2-oppstart i QEMU/OVMF UEFI-fastvare — se [`shell/README.md`](../shell/README.md) og [`uefi/README.nb.md`](uefi/README.nb.md) for komplette guider til USB/QEMU/Docker-oppstart og Ring-0-kommandoer):

```bash
./nanojsllm-shell                                         # 7-faners 30-språklig Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifiser 7 faner, 30 språk, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust kompilering av BOOTX64.EFI + verifisert GPT/FAT32 ESP-avbildning (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js pakker (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tester og ytelsesmålinger

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust-tester (101 lib + 11 bin + 1 doc, 0 advarsler med RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI-tester (21 #![no_std] datatyper, 0 advarsler)
npm test                                     # 129 JS-testsuiter + 126 statiske eksporter + 85 lazy WGSL-pipelines + MCP-tester
npm run test:diff                            # 3-lags Golden Logits kryss-kjøretidsdifferensial (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statisk bindingskontroll for CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Tospråklig JP/EN kvalitetsevaluering
npm run bench                                # Inferenshastighet og kvantiseringsnøyaktighet
npm run demo                                 # Valgfri Node.js-demo
npm run verify:watermark                     # Ed25519 vannmerkeverifisering for 29 filer (53 lag)
```

Referansegjennomstrømning på CPU for medfølgende modeller (`goldenMaxErr = 0`):

| Modell | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms lasting, 8 MB totalt RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Opprinnelse (Provenance)

Alle 29 kilde-/HTML-filer (53 lag) og 3 medfølgende modeller (9 lag) har passive ASCII Ed25519-vannmerker (`PROVENANCE.json`):

- Versjon: `v2.0.0` (`2026-12-23`, se [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) og [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Forfatter: `kk9287lo` (også kjent som `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 offentlig nøkkel: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Støtte

Hvis NanoJSLLM er nyttig for deg, vurder gjerne å støtte den videre utviklingen på Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisens

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
