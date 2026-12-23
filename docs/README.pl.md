<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Języki: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | Polski | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Środowisko uruchomieniowe LLM bez zależności napisane w czystym JavaScript, edytor modeli oraz lokalna/zewnętrzna siatka (mesh) — w parze z w 100% bez-Node'owym wielo-GPU silnikiem w czystym Rust (`nanojsllm-shell`) oraz bezsystemowym komputerem AI UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`).

Działa w przeglądarkach, WebWorkerach, Node.js (CJS/ESM), Bun, Deno i Cloudflare Workers bez zewnętrznych pakietów uruchomieniowych ([`sbom.cdx.json`](../sbom.cdx.json)), albo całkowicie samodzielnie przy 0 Chrome, 0 Node.js i 0 zewnętrznych crate'ów Cargo w systemach Windows, Linux, macOS, Docker oraz na bare-metalowym firmware x86_64 UEFI. Pure-JS korzysta z opcjonalnego przyspieszenia WebGPU (85 leniwie kompilowanych potoków WGSL), 42 wbudowanych jąder WASM SIMD128 i bezblokadowej wielordzeniowej puli `WorkerPool`, automatycznie i płynnie przełączając się na kafelkowe jądra CPU.

## Możliwości

| Obszar | Szczegóły |
| --- | --- |
| Architektury | Niezależne od architektury automatyczne wykrywanie struktury dla nowych i przyszłych modeli Transformer oraz hybrydowych (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, wektorowy LayerScale, biasy linear/FFN/router/head), a także zweryfikowane wsparcie dla DeepSeek-V4.1 (282.85 GB 7-shardowy MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, pre-tokenizer BPE `\p{N}{1,3}` dla `"llama4"`/`"joyai-llm"`, bezpieczny dla UTF-8 `ReasoningBudgetGuard` + wolny od zakleszczeń `CompositeConstraint`, zweryfikowany do `11.22 tok/s` w trybie `49/52L + Head GPU` Split-Resident na modelu 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) i rezydujących na GPU `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), natywnego `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (zarówno Pure-JS, jak i Pure-Rust) |
| Kwantyzacja (39 formatów GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (z towarzyszącymi `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64`, łącznie 39 formatów kwantyzacji GGUF (15 typów do kodowania + 9 receptur mieszanej precyzji `QUANT_RECIPES`; 21 typów `#![no_std]` w UEFI) |
| Formaty i pamięć masowa | `.gguf` (w tym strumieniowanie wieloczęściowe `-NNNNN-of-NNNNN` i OPFS), `.safetensors`, hierarchiczne kontenery `.photon` v1, `llama2.c .bin`, wizja GGUF `mmproj` w Pure-JS i Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, dekoder PNG/BMP/PPM zero-crate), dźwięk WAV/Log-Mel |
| Akceleracja i KV | Pure-JS: 85 leniwie kompilowanych potoków WebGPU WGSL, 42 wbudowane jądra WASM SIMD128, bezblokadowy `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, wszystkie 7 natywnych jąder siatki IQ w PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, częściowo-warstwowy offload `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU `0..split_l` + `Head` GPU w tym 2-wierszowe AVX2 `IQ3_XXS`/`IQ4_XS`, zarządzanie VRAM świadome limitu pamięci zadeklarowanej Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), asynchroniczny `copy_stream`, dzielony bank VRAM MoE Permanent/Dynamic 8-Class `CRF-LRU`, międzywarstwowy `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; odporny na brak pamięci (Zero-OOM) leniwy `KvCache` na CPU rozrastający się w slabach po 512 tokenów (`0` bajtów na CPU dla warstw rezydujących na GPU) + wielopoziomowa pamięć podręczna KV BasinKV 4.5-bit `NVFP4` + indeksowanie zimnych bloków `SPHERE_INT4` + leniwe slaby CUDA `NVFP4`, pamięć podręczna KV `f16`/`q8`/`k8v4` oraz migawki KV na SSD `NJKV2` |
| Wysokopoziomowe API, trening i MCP | Zgodne z OpenAI `createEngine` i `--serve` (Continuous Batching `GET /v1/batch/stats`, natywne `tools`/`tool_calls`, bezblokadowa telemetria NVML co 2s `/v1/telemetry`, `/betelgeuse/telemetry`, uwierzytelniany `POST /v1/telemetry/profile`), pakiet dekodowania spekulatywnego (przypisany do slotu `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2-stopniowa konwolucja + selektor dwuliniowy + pierścień 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` i dokładna weryfikacja probabilistyczna), serwer i klient MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), trener QLoRA/DoRA w Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + eksport PEFT/GGUF), `pipeline()` zgodny z Transformers.js, trening od podstaw (`Value`, `createMicroGPT`) |
| Edytor modeli | Jednoprzebiegowy i strumieniowy (>2 GB) eksport `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + dzielony na części), kopie zapasowe w pamięci i IndexedDB (CRC32/SHA-256), Cofnij/Ponów, rekwantyzacja 15 typów + 9 receptur oraz imatrix, edycja warstw i `frankenmerge`, łączenie Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, przenośne LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) oraz niemutujące nakładanie w locie Runtime Multi-LoRA/DoRA |
| Wiele modeli i media na żywo | Hybrydowy RAG offline (BM25 + Dense + RRF + ładowanie folderów), semantyczna pamięć podręczna LRU O(1), dekodowanie spekulatywne, ładowarka wielu modeli, adaptacyjna pula replik (Adaptive Replica Pool), Rada Modeli (`createModelCouncil`), wejście głosowe/nagrywanie WAV/TTS/kamera (`createLiveMedia`) |
| Bezpieczeństwo | Odrzucanie `.pt` / `.pkl` przed parsowaniem, szyfrowanie modeli AES-256-GCM, 5-warstwowa bariera przeciw wstrzykiwaniu promptów/RAG/narzędzi (`createInjectionBarrier`), izolowany pod względem realm `runJsSandboxAsync`, zapora PII (`createPrivacyFirewall`), odporny na dowiązania symboliczne `EndpointRegistryGuard` per użytkownik, wieloprzebiegowy kontradyktoryjny audyt red-team eliminujący 91 błędów (w tym strażników wyrównania i NULL wskaźników urządzeń CUDA, wsadowe SIMD maskowane przez CPUID, przycinanie nieaktualnego KV w `KvCache::copy_prefix_from` oraz niezależną tablicę `f16Tbl` na stercie JS przy `mem.grow`), wzmocnione `nanojsllm serve` / MCP / przestrzeń robocza Pure-Rust (blokowanie dowiązań symbolicznych, ADS i zarezerwowanych urządzeń, ograniczona piaskownica, ochrona przed SSRF/CRLF na loopbacku, atomowe aktualizacje wyłącznie przez HTTPS) oraz weryfikacja UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Szybki start

### Wypróbuj lokalnie po sklonowaniu (bez konieczności `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Uruchom demo Node.js z dołączonym modelem js-nano
npm run demo

# Lub uruchom lokalny serwer statyczny dla Web UI (otwórz http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternatywnie: python -m http.server 8000
# Albo otwórz NanoJSLLM-all.html bezpośrednio w przeglądarce bez serwera
```

### `pipeline()` (zgodny z Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Czat zgodny z OpenAI z barierą przeciw wstrzykiwaniu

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

## Interfejs Web i zestaw do osadzania

Wszystkie strony zawierają pełną lokalizację w 30 językach (449 kluczy x 30 języków w `i18n.js`, zero fallbacków), utrzymywanie stanu strony bez przeładowania (`NanoKeepAlive`), responsywny układ dla telefonów/tabletów/komputerów (`NanoLayout`), opcjonalne utrwalanie sesji (`NanoSession`) oraz ładowanie metodą przeciągnij i upuść dla plików wieloczęściowych/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Pełna przestrzeń robocza z trybami Czatu i Autonomicznego Agenta Kodu, paskiem telemetrii na żywo (tok/s, TPM, ETA, użycie GPU, wskaźnik kontekstu), ładowarką multi-shard/DFlash/Vision mmproj, RAG na folderach, mediami głosowymi/kamerą, inspektorem tensorów i generatorem kodu osadzania.
- [`chat.html`](../chat.html): Uproszczony interfejs wyłącznie do czatu bez paneli Kodu/Agenta (dostępny również jako jednoplikowa wersja offline `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Jednoprzebiegowy edytor modeli z kopiami zapasowymi, statystykami, rekwantyzacją, usuwaniem warstw, łączeniem oraz dostrajaniem LoRA/DoRA.
- [`multi.html`](../multi.html): Wirtualne stronicowanie wielu modeli, łączniki zewnętrznych AI, Broadcast / Pipeline / Debate oraz Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompaktowy widżet do osadzania i jednoliniowy skrypt ładujący.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalny samodzielny przykład w przeglądarce.

## Import jednoplikowy lub modułowy

Zaimportuj pakiet jednoplikowy (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) albo wybrane podścieżki (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Natywny Pure-Rust Zero-Node i bare-metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Uruchom cały 7-kartowy desktopowy silnik przeglądarkowy, CLI wnioskowania, serwer OpenAI, serwer MCP 2025-03-26, trener QLoRA/DoRA, lokalną siatkę RAG/Workspace/Editor/Council oraz generator obrazów systemu `#![no_std]` bare-metal UEFI (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 typów `#![no_std]`, uniwersalny wielodostawcowy silnik GPU PCIe bare-metal, zunifikowana klawiatura `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mysz/dotyk `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse oraz enumeracja na żywo `EFI_USB_IO_PROTOCOL` + ponowne skanowanie hot-plug USB po rozruchu) przy 0 Node.js, 0 Chrome i 0 zewnętrznych crate'ów Cargo (zweryfikowane na Windows, Linux x86_64 Docker bez `node` oraz przy rzeczywistym rozruchu na firmware UEFI QEMU/OVMF z dual-GPU + xHCI USB/PS2 — zob. [`shell/README.md`](../shell/README.md) oraz [`uefi/README.pl.md`](uefi/README.pl.md), aby uzyskać pełne instrukcje rozruchu USB/QEMU/Docker i poleceń Ring-0):

```bash
./nanojsllm-shell                                         # 7-kartowy, 30-językowy Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Weryfikacja 7 kart, 30 języków, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Kompilacja Pure-Rust BOOTX64.EFI + zweryfikowany obraz GPT/FAT32 ESP (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Testy i benchmarki

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 testów Pure-Rust (101 lib + 11 bin + 1 doc, 0 ostrzeżeń przy RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 testów dla bare-metal UEFI #![no_std] (21 typów #![no_std], 0 ostrzeżeń)
npm test                                     # 129 zestawów testów JS + 126 statycznych eksportów + 85 leniwych potoków WGSL + testy MCP
npm run test:diff                            # 3-warstwowy test różnicowy Golden Logits między środowiskami (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statyczna kontrola powiązań CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Dwujęzyczna ewaluacja jakości JP/EN
npm run bench                                # Szybkość wnioskowania i dokładność kwantyzacji
npm run demo                                 # Opcjonalne demo Node.js
npm run verify:watermark                     # Weryfikacja znaków wodnych Ed25519 dla 29 plików (53 warstwy)
```

Referencyjna przepustowość CPU dla dołączonych modeli (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Natywny Pure-Rust (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | Ładowanie 293.3 ms, łącznie 8 MB RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Pochodzenie

Wszystkie 29 plików źródłowych/HTML (53 warstwy) oraz 3 dołączone modele (9 warstw) zawierają pasywne znaki wodne ASCII Ed25519 (`PROVENANCE.json`):

- Wersja: `v2.0.0` (`2026-12-23`, zob. [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) oraz [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (znany również jako `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Klucz publiczny Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Wsparcie

Jeśli NanoJSLLM jest dla Ciebie przydatny, rozważ wsparcie dalszego rozwoju na Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licencja

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
