<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Jazyky: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | Čeština | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Čistě JavaScriptový LLM runtime bez závislostí, editor modelů a lokální/externí mesh — v kombinaci se 100% Zero-Node Pure-Rust multi-GPU enginem (`nanojsllm-shell`) a bare-metal UEFI AI počítačem bez OS na `#![no_std]` (`BOOTX64.EFI`).

Běží v prohlížečích, WebWorkers, Node.js (CJS/ESM), Bun, Deno a Cloudflare Workers bez externích runtime balíčků ([`sbom.cdx.json`](../sbom.cdx.json)), nebo zcela samostatně s 0 Chrome, 0 Node.js a 0 externích Cargo crates na Windows, Linuxu, macOS, Dockeru a bare-metal x86_64 UEFI firmwaru. Pure-JS využívá volitelnou akceleraci WebGPU (85 líně kompilovaných WGSL pipeline), 42 inline WASM SIMD128 jader a neblokující vícejádrový `WorkerPool` s automatickým hladkým přechodem na dlaždicová CPU jádra.

## Schopnosti

| Oblast | Podrobnosti |
| --- | --- |
| Architektury | Architektonicky nezávislá strukturální autodetekce pro dosud neznámé/budoucí Transformery a hybridy (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE po vrstvách, dělené 2D/3D MLA, svázané K=V, QK/V-Norm, vektorový LayerScale, biasy linear/FFN/router/head), plus ověřená podpora pro DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + BPE pre-tokenizer `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` + UTF-8 bezpečný `ReasoningBudgetGuard` + bezdeadlockový `CompositeConstraint`, ověřeno až `11.22 tok/s` v režimu `49/52L + Head GPU` Split-Resident na 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) a GPU-rezidentní `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, brána GDN `sigmoid`, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (v Pure-JS i Pure-Rust) |
| Kvantizace (39 GGUF formátů) | 39 kvantizačních formátů GGUF včetně `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (s doprovodnými `.scale`/`.input_scale`) a `Q2_0_g64` (15 kódovatelných datových typů + 9 receptů smíšené přesnosti `QUANT_RECIPES`; 21 `#![no_std]` datových typů v UEFI) |
| Formáty a úložiště | `.gguf` (včetně multi-shard `-NNNNN-of-NNNNN` streamování a OPFS), `.safetensors`, hierarchické kontejnery `.photon` v1, `llama2.c .bin`, Pure-JS a Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, dekodér PNG/BMP/PPM bez crates), zvuk WAV/Log-Mel |
| Akcelerace a KV | Pure-JS: 85 líně kompilovaných WebGPU WGSL pipeline, 42 inline WASM SIMD128 jader, neblokující `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, všech 7 nativních IQ-grid jader CUDA PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, částečný vrstvový `Split-Resident` Zero-Sync GPU + 2řádkový AVX2 CPU offload `0..split_l` + `Head` GPU včetně 2řádkového AVX2 `IQ3_XXS`/`IQ4_XS`, správa VRAM zohledňující commit limit Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, hardwarové Tensor Core MMA `m16n8k16`, asynchronní `copy_stream`, dělená VRAM banka MoE Permanent/Dynamic s 8 třídami `CRF-LRU`, mezivrstvový směrovací orákul Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM líně po 512tokenech rostoucí CPU `KvCache` (`0` CPU bajtů na GPU-rezidentních vrstvách) + vrstvená 4.5bitová KV-cache BasinKV `NVFP4` + indexování studených bloků `SPHERE_INT4` + líné desky CUDA `NVFP4`, dále KV-cache `f16`/`q8`/`k8v4` a SSD KV snapshoty `NJKV2` |
| Vysokoúrovňová API, trénování a MCP | OpenAI-kompatibilní `createEngine` a `--serve` (Continuous Batching `GET /v1/batch/stats`, nativní `tools`/`tool_calls`, sada pro spekulativní dekódování: `NgramModPool` na slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` s dvoustupňovou konvolucí + bilineárním selektorem + prstencem 2304, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, přesné pravděpodobnostní ověření i Gemma-4 `nextn` MTP), bezvýpadková 2s telemetrie NVML (`/v1/telemetry`, `/betelgeuse/telemetry`, autentizovaný `POST /v1/telemetry/profile`), MCP 2025-03-26 server a klient (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust trenér QLoRA/DoRA (`--train-lora`, AdamW + RSLoRA + LoRA+ + export PEFT/GGUF), Transformers.js `pipeline()`, trénování od nuly (`Value`, `createMicroGPT`) |
| Editor modelů | Jednoprůchodový i streamovaný (>2 GB) export `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + shardování), zálohování v paměti a IndexedDB (CRC32/SHA-256), Zpět/Znovu, re-kvantizace (15 typů + 9 receptů) a imatrix, úprava vrstev a `frankenmerge`, slučování Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, přenosná LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) a nemutující běhové hot-stacking Multi-LoRA/DoRA |
| Vícemodelový režim a živá média | Offline Hybrid RAG (BM25 + Dense + RRF + načítání složek), O(1) LRU sémantická cache, spekulativní dekódování, zavaděč více modelů, adaptivní pool replik, Model Council (`createModelCouncil`), hlasový vstup/nahrávání WAV/TTS/webkamera (`createLiveMedia`) |
| Bezpečnost | Odmítá `.pt` / `.pkl` ještě před parsováním, šifrování modelů AES-256-GCM, 5vrstvá bariéra proti injekcím v promptech/RAG/nástrojích (`createInjectionBarrier`), izolovaný `runJsSandboxAsync`, PII firewall (`createPrivacyFirewall`), proti symlinkům odolný per-user `EndpointRegistryGuard`, víceprůchodový adversariální red-team audit 91 chyb (včetně kontrol zarovnání/NULL u CUDA ukazatelů zařízení, CPUID-maskovaného dávkového SIMD, oříznutí zastaralé KV v `KvCache::copy_prefix_from` a samostatné JS-heap tabulky `f16Tbl` napříč `mem.grow`), zabezpečený `nanojsllm serve` / MCP / pracovní prostor Pure-Rust (blokování symlinků, ADS a rezervovaných zařízení, ohraničený sandbox, ochrana proti loopback SSRF/CRLF, atomické aktualizace výhradně přes HTTPS) a ověření PE32+/GPT/FAT32/SHA-256 pro UEFI ([`SECURITY.md`](../SECURITY.md)) |

## Rychlý start

### Vyzkoušejte lokálně po naklonování (bez nutnosti `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Spuštění Node.js dema s přibaleným modelem js-nano
npm run demo

# Nebo spusťte lokální statický server pro Web UI (otevřete http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativa: python -m http.server 8000
# Nebo otevřete NanoJSLLM-all.html přímo v prohlížeči bez serveru
```

### `pipeline()` (kompatibilní s Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-kompatibilní chat s bariérou proti injekcím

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

## Web UI a Embed Kit

Všechny stránky obsahují kompletní lokalizaci do 30 jazyků (449 klíčů x 30 jazyků v `i18n.js`, nulový fallback), udržování stránky bez odnačtení (`NanoKeepAlive`), responzivní rozložení pro telefon/tablet/desktop (`NanoLayout`), volitelné ukládání relace (`NanoSession`) a načítání přetažením (drag-and-drop) pro multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Plnohodnotný pracovní prostor s režimy chatu a autonomního kódovacího agenta, živým panelem telemetrie (tok/s, TPM, ETA, vytížení GPU, ukazatel kontextu), zavaděčem multi-shard/DFlash/Vision mmproj, RAG pro složky, hlasovými/kamerovými médii, inspektorem tenzorů a generátorem kódu pro vložení.
- [`chat.html`](../chat.html): Zjednodušené rozhraní pouze pro chat bez panelů Code/Agent (zabalené také jako samostatný offline soubor `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Jednoprůchodový editor modelů se zálohami, statistikami, re-kvantizací, odebíráním vrstev, slučováním a doladěním LoRA/DoRA.
- [`multi.html`](../multi.html): Virtuální stránkování více modelů, konektory externích AI, Broadcast / Pipeline / Debate a Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompaktní vkládatelný widget a jednořádkový zaváděcí skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimální samostatná ukázka pro prohlížeč.

## Jednosouborový nebo modulární import

Importujte jednosouborový balík (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) nebo jednotlivé podcesty (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native a Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Spusťte celý 7kartový desktopový prohlížečový engine, inferenční CLI, OpenAI server, MCP 2025-03-26 server, trenér QLoRA/DoRA, lokální RAG/Workspace/Editor/Council mesh a tvůrce `#![no_std]` bare-metal UEFI obrazů OS (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 `#![no_std]` datových typů, univerzální multi-vendor bare-metal PCIe GPU engine, sjednocená klávesnice `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, myš/dotyk `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse a živá enumerace `EFI_USB_IO_PROTOCOL` + opětovné skenování USB hot-plug po spuštění) s 0 Node.js, 0 Chrome a 0 externích Cargo crates (ověřeno na Windows, Linux x86_64 Dockeru bez `node` a při živém bootu firmwaru dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI — viz [`shell/README.md`](../shell/README.md) a [`uefi/README.cs.md`](uefi/README.cs.md) pro kompletní průvodce bootováním přes USB/QEMU/Docker a příkazy Ring-0):

```bash
./nanojsllm-shell                                         # 7kartové 30jazyčné Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Ověření 7 karet, 30 jazyků, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust kompilace BOOTX64.EFI + ověřený GPT/FAT32 ESP obraz (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust bundler src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Testy a benchmarky

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust testů (101 lib + 11 bin + 1 doc, 0 varování s RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI testů (21 #![no_std] datových typů, 0 varování)
npm test                                     # 129 JS testovacích sad + statická kontrola 126 exportů + 85 líně kompilovaných WGSL pipeline + MCP testy
npm run test:diff                            # 3vrstvý diferenciální test Golden Logits napříč runtimy (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statická kontrola vazeb CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Dvojjazyčné hodnocení kvality JP/EN
npm run bench                                # Rychlost inference a přesnost kvantizace
npm run demo                                 # Volitelné Node.js demo
npm run verify:watermark                     # Ověření vodoznaků Ed25519 u 29 souborů (53 vrstev)
```

Referenční propustnost CPU na přibalených modelech (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms načtení, 8 MB celkové RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Původ (Provenance)

Všech 29 zdrojových/HTML souborů (53 vrstev) a 3 přibalené modely (9 vrstev) obsahují pasivní ASCII vodoznaky Ed25519 (`PROVENANCE.json`):

- Verze: `v2.0.0` (`2026-12-23`, viz [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) a [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (známý také jako `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Veřejný klíč Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Podpora

Pokud je pro vás NanoJSLLM užitečný, zvažte podporu dalšího vývoje na Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licence

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
