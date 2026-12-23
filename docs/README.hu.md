<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Nyelvek: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | Magyar

Függőségmentes, tiszta JavaScript LLM futtatókörnyezet, modellszerkesztő és helyi/külső mesh — kiegészítve egy 100%-ban Zero-Node Pure-Rust több-GPU-s motorral (`nanojsllm-shell`) és egy operációs rendszer nélküli, `#![no_std]` bare-metal UEFI MI-számítógéppel (`BOOTX64.EFI`).

Fut böngészőkben, WebWorkerekben, Node.js-ben (CJS/ESM), Bunban, Denóban és Cloudflare Workers környezetben külső futásidejű csomagok nélkül ([`sbom.cdx.json`](../sbom.cdx.json)), vagy teljesen önállóan 0 Chrome, 0 Node.js és 0 külső Cargo crate mellett Windows, Linux, macOS, Docker és bare-metal x86_64 UEFI firmware környezetben. A Pure-JS opcionális WebGPU-gyorsítást (85 lusta fordítású WGSL pipeline), 42 beágyazott WASM SIMD128 kernelt és zármentes (lock-free) többmagos `WorkerPool`-t használ, automatikusan és zökkenőmentesen visszalépve csempézett (tiled) CPU kernelekre.

## Képességek

| Terület | Részletek |
| --- | --- |
| Architektúrák | Architektúrától független strukturális automatikus felismerés új/jövőbeli Transformer és hibrid modellekhez (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, rétegenkénti NoPE, osztott 2D/3D MLA, összekapcsolt K=V, QK/V-Norm, vektoros LayerScale, linear/FFN/router/head eltolások), továbbá ellenőrzött támogatás: DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE előtokenizáló + UTF-8-biztos `ReasoningBudgetGuard` + holtpontmentes `CompositeConstraint`, akár `11.22 tok/s` `49/52L + Head GPU` Split-Resident módban a 13.44 GB-os `GSQ-RCO-IQ3_S` modellen ellenőrizve), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & GPU-rezidens `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, GDN `sigmoid` kapu, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV modellekhez (Pure-JS és Pure-Rust alatt egyaránt) |
| Kvantálás (39 GGUF formátum) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (kísérő `.scale`/`.input_scale` támogatással), `FQ4_G256`, `Q2_0_g64` stb. összesen 39 GGUF kvantálási formátum (15 kódolható adattípus + 9 vegyes pontosságú `QUANT_RECIPES` recept; 21 `#![no_std]` adattípus UEFI-ben) |
| Formátumok & Tárolás | `.gguf` (beleértve a többrészes `-NNNNN-of-NNNNN` streamelést és az OPFS-t), `.safetensors`, `.photon` v1 hierarchikus konténerek, `llama2.c .bin`, Pure-JS & Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, crate-mentes PNG/BMP/PPM dekóder), WAV/Log-Mel hang |
| Gyorsítás & KV | Pure-JS: 85 lusta fordítású WebGPU WGSL pipeline, 42 beágyazott WASM SIMD128 kernel, lock-free `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, mind a 7 natív CUDA PTX 7.0 IQ-rács kernel `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, részleges rétegű `Split-Resident` Zero-Sync GPU + 2 soros AVX2 CPU kiszervezés `0..split_l` + `Head` GPU beleértve a 2 soros AVX2 `IQ3_XXS`/`IQ4_XS` kerneleket, Windows WDDM `ullAvailPageFile` commit-tudatos VRAM-irányítás, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), aszinkron `copy_stream`, osztott Permanent/Dynamic 8-Class `CRF-LRU` MoE VRAM-bank, rétegközti `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM lusta, 512 tokenes slab-ekben növekvő CPU `KvCache` (`0` CPU bájt a GPU-rezidens rétegeken) + BasinKV 4.5-bites `NVFP4` többszintű KV-gyorsítótár + `SPHERE_INT4` hidegblokk-indexelés + CUDA `NVFP4` lusta slab-ek, `f16`/`q8`/`k8v4` KV-gyorsítótár és `NJKV2` SSD KV-pillanatképek |
| Magas szintű API-k, Tanítás & MCP | OpenAI-kompatibilis `createEngine` & `--serve` (Continuous Batching `GET /v1/batch/stats`, natív `tools`/`tool_calls`, megakadásmentes 2s NVML telemetria `/v1/telemetry`, `/betelgeuse/telemetry`, hitelesített `POST /v1/telemetry/profile`), spekulatív dekódolási csomag (slotonkénti `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2 fokozatú konvolúció + bilineáris szelektor + 2304-es gyűrű, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` és pontos valószínűségi ellenőrzés), MCP 2025-03-26 szerver és kliens (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA tanító (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF export), Transformers.js `pipeline()`, nulláról való tanítás (`Value`, `createMicroGPT`) |
| Modellszerkesztő | Egymenetes és >2 GB streamelt `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) exportálás, memória- és IndexedDB-mentés (CRC32/SHA-256), Visszavonás/Újra (Undo/Redo), 15 adattípusos + 9 receptes újrakvantálás és imatrix, rétegszerkesztés és `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA egyesítés, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, hordozható LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) és az alapmodellt nem módosító futásidejű Multi-LoRA/DoRA hot-stacking |
| Többmodell & Élő média | Offline hibrid RAG (BM25 + Dense + RRF + mappabetöltő), O(1) LRU szemantikus gyorsítótár, Speculative Decoding, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), hangbevitel/WAV-felvétel/TTS/webkamera (`createLiveMedia`) |
| Biztonság | A `.pt` / `.pkl` fájlok elutasítása értelmezés előtt, AES-256-GCM modelltitkosítás, 5 rétegű prompt/RAG/tool injekció elleni védelem (`createInjectionBarrier`), realm-szintűen elszigetelt `runJsSandboxAsync`, PII tűzfal (`createPrivacyFirewall`), symlink-biztos felhasználónkénti `EndpointRegistryGuard`, többlépcsős ellenséges red-team biztonsági audit 91 javított hibával (beleértve a CUDA eszközmutató-igazítási/NULL védelmeket, a CPUID-maszkolt kötegelt SIMD-et, az elavult KV csonkolását a `KvCache::copy_prefix_from` hívásban és az önálló JS-heap `f16Tbl` táblát `mem.grow` műveleteken át), megerősített `nanojsllm serve` / MCP / Pure-Rust munkaterület (szimbolikus linkek, ADS és fenntartott eszközök blokkolása, korlátozott sandbox, loopback SSRF/CRLF védelem, kizárólag HTTPS alapú atomi frissítések) és PE32+/GPT/FAT32/SHA-256 UEFI ellenőrzés ([`SECURITY.md`](../SECURITY.md)) |

## Gyorsindítás

### Helyi kipróbálás klónozás után (`npm install` nélkül)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# A Node.js demó futtatása a mellékelt js-nano modellel
npm run demo

# Vagy helyi statikus szerver indítása a Web UI-hoz (nyissa meg: http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternatíva: python -m http.server 8000
# Vagy nyissa meg közvetlenül a NanoJSLLM-all.html fájlt böngészőben, szerver nélkül
```

### `pipeline()` (Transformers.js-kompatibilis)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-kompatibilis csevegés injekció elleni védelemmel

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

### Parancssori felület (`bin/nanojsllm.mjs`)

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

Minden oldal teljes 30 nyelvű lokalizációval (449 kulcs x 30 nyelv az `i18n.js` fájlban, fallback nélkül), ürítés nélküli oldal-ébrentartással (`NanoKeepAlive`), reszponzív telefon/tablet/asztali elrendezéssel (`NanoLayout`), opcionális munkamenet-megőrzéssel (`NanoSession`) és drag-and-drop multi-shard/DFlash/Vision/LoRA betöltéssel rendelkezik.

- [`index.html`](../index.html): Teljes munkaterület Chat és Autonomous Code Agent módokkal, élő telemetriai sávval (tok/s, TPM, ETA, GPU-kihasználtság, kontextusjelző), multi-shard/DFlash/Vision mmproj betöltővel, mappás RAG-gal, hang-/kameramédiával, tenzorvizsgálóval és beágyazási kódgenerátorral.
- [`chat.html`](../chat.html): Letisztult, kizárólag csevegésre szolgáló felület Code/Agent panelek nélkül (egyfájlos offline `NanoJSLLM-chat.html` formában is csomagolva).
- [`editor.html`](../editor.html): Egymenetes modellszerkesztő biztonsági mentésekkel, statisztikákkal, újrakvantálással, réteg-eltávolítással, egyesítéssel és LoRA/DoRA finomhangolással.
- [`multi.html`](../multi.html): Többmodelles virtuális lapozás, külső MI-csatlakozók, Broadcast / Pipeline / Debate és Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompakt beágyazható widget és egysoros betöltő szkript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimális önálló böngészős példa.

## Egyfájlos vagy moduláris importálás

Importálja az egyfájlos csomagot (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) vagy az egyes alútvonalakat (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Natív & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Futtassa a teljes 7 lapos asztali böngészőmotort, az inferencia CLI-t, az OpenAI szervert, az MCP 2025-03-26 szervert, a QLoRA/DoRA tanítót, a helyi RAG/Workspace/Editor/Council mesht és a `#![no_std]` bare-metal UEFI operációsrendszer-lemezkép készítőt (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 `#![no_std]` adattípus, univerzális többgyártós bare-metal PCIe GPU-motor, egységes billentyűzet `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, egér/érintés `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, valamint `EFI_USB_IO_PROTOCOL` élő számbavétel + rendszerindítás utáni USB hot-plug újrakeresés) 0 Node.js, 0 Chrome és 0 külső Cargo crate mellett (Windows, `node` nélküli Linux x86_64 Docker és élő dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI firmware rendszerindítás alatt ellenőrizve — a teljes USB/QEMU/Docker rendszerindítási és Ring-0 parancs-útmutatókért lásd: [`shell/README.md`](../shell/README.md) és [`uefi/README.hu.md`](uefi/README.hu.md)):

```bash
./nanojsllm-shell                                         # 7 lapos, 30 nyelvű Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # 7 lap, 30 nyelv, chrome_procs=0, node_procs=0 ellenőrzése
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust BOOTX64.EFI fordítás + ellenőrzött GPT/FAT32 ESP lemezkép (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js csomagoló (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tesztek & Teljesítménymérések

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust teszt (101 lib + 11 bin + 1 doc, 0 figyelmeztetés RUSTFLAGS="-D warnings" mellett, 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI teszt (21 #![no_std] adattípus, 0 figyelmeztetés)
npm test                                     # 129 JS tesztcsomag + 126 statikus export + 85 lusta WGSL pipeline + MCP tesztek
npm run test:diff                            # 3 rétegű Golden Logits futtatókörnyezetek közötti differenciál (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statikus CJS/ESM/subpath/d.ts/WGSL kötésellenőrzés
npm run eval                                 # Kétnyelvű JP/EN minőségértékelés
npm run bench                                # Inferenciasebesség és kvantálási pontosság
npm run demo                                 # Opcionális Node.js demó
npm run verify:watermark                     # 29 fájl (53 réteg) Ed25519 vízjel-eredetellenőrzés
```

Referencia CPU-teljesítmény a mellékelt modelleken (`goldenMaxErr = 0`):

| Modell | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms betöltés, 8 MB összes RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Eredetigazolás

Mind a 29 forrás-/HTML-fájl (53 réteg) és a 3 mellékelt modell (9 réteg) passzív ASCII Ed25519 vízjeleket tartalmaz (`PROVENANCE.json`):

- Verzió: `v2.0.0` (`2026-12-23`, lásd [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) és [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Szerző: `kk9287lo` (más néven `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Ed25519 nyilvános kulcs: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Támogatás

Ha a NanoJSLLM hasznos Önnek, fontolja meg a folyamatos fejlesztés támogatását a Ko-fi oldalon: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licenc

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
