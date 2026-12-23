<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Мови: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | Українська | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Середовище виконання LLM на чистому JavaScript без залежностей, редактор моделей і локальна/зовнішня mesh-мережа — у поєднанні зі 100% мульти-GPU рушієм на чистому Rust без Node (`nanojsllm-shell`) та bare-metal UEFI ШІ-комп'ютером без ОС на `#![no_std]` (`BOOTX64.EFI`).

Працює у браузерах, WebWorkers, Node.js (CJS/ESM), Bun, Deno та Cloudflare Workers без зовнішніх пакетів середовища виконання ([`sbom.cdx.json`](../sbom.cdx.json)), або повністю автономно з 0 Chrome, 0 Node.js і 0 зовнішніх Cargo-крейтів на Windows, Linux, macOS, Docker та bare-metal прошивці x86_64 UEFI. Pure-JS використовує опціональне прискорення WebGPU (85 ліниво компільованих конвеєрів WGSL), 42 вбудовані ядра WASM SIMD128 і неблокуючий багатоядерний `WorkerPool` з автоматичним плавним переходом на тайлові CPU-ядра.

## Можливості

| Напрям | Деталі |
| --- | --- |
| Архітектури | Незалежне від архітектури структурне автовиявлення для нових/майбутніх Transformer і гібридних моделей (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, пошаровий NoPE, split 2D/3D MLA, зв'язані K=V, QK/V-Norm, векторний LayerScale, зміщення linear/FFN/router/head), а також перевірена підтримка DeepSeek-V4.1 (282.85 GB 7-шардовий MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, BPE пре-токенізатор `\p{N}{1,3}` для `"llama4"`/`"joyai-llm"`, UTF-8-безпечний `ReasoningBudgetGuard` + захищений від взаємоблокувань `CompositeConstraint`, підтверджено до `11.22 tok/s` у режимі `49/52L + Head GPU` Split-Resident на 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) і GPU-резидентних `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), нативного `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (як у Pure-JS, так і в Pure-Rust) |
| Квантування (39 форматів GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (із супутніми `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` та інші (39 форматів квантування GGUF, 15 кодованих типів даних + 9 рецептів змішаної точності `QUANT_RECIPES`; `21` тип даних `#![no_std]` в UEFI) |
| Формати та сховище | `.gguf` (включно з потоковим завантаженням багатошардових `-NNNNN-of-NNNNN` і OPFS), `.safetensors`, ієрархічні контейнери `.photon` v1, `llama2.c .bin`, Pure-JS і Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, декодер PNG/BMP/PPM без крейтів), аудіо WAV/Log-Mel |
| Прискорення та KV | Pure-JS: 85 ліниво компільованих конвеєрів WebGPU WGSL, 42 вбудовані ядра WASM SIMD128, неблокуючий `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, усі 7 нативних ядер IQ-сітки PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, частково-пошаровий `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU-офлоад `0..split_l` + `Head` GPU включно з 2-рядковим AVX2 `IQ3_XXS`/`IQ4_XS`, керування VRAM з урахуванням виділеної пам'яті Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, апаратні Tensor Core MMA `m16n8k16`, асинхронний `copy_stream`, розділений Permanent/Dynamic 8-класовий банк VRAM MoE `CRF-LRU`, міжшаровий маршрутизуючий оракул `Q4O3`, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM лінивий CPU `KvCache`, що зростає слебами по 512 токенів (`0` байтів CPU на GPU-резидентних шарах) + багаторівневий 4.5-бітний `NVFP4` KV-кеш BasinKV + індексування холодних блоків `SPHERE_INT4` + ліниві слеби CUDA `NVFP4`, KV-кеш `f16`/`q8`/`k8v4` і SSD-знімки KV `NJKV2` |
| Високорівневі API, навчання та MCP | Сумісні з OpenAI `createEngine` і `--serve` (Continuous Batching `GET /v1/batch/stats`, нативні `tools`/`tool_calls`, беззупинна 2-секундна телеметрія NVML `/v1/telemetry`, `/betelgeuse/telemetry`, автентифікований `POST /v1/telemetry/profile`; набір спекулятивного декодування: послотовий `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` із 2-ступеневою згорткою + білінійним селектором + кільцем 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` та точна ймовірнісна верифікація), сервер і клієнт MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust тренер QLoRA/DoRA (`--train-lora`, AdamW + RSLoRA + LoRA+ + експорт PEFT/GGUF), `pipeline()` у стилі Transformers.js, навчання з нуля (`Value`, `createMicroGPT`) |
| Редактор моделей | Однопрохідний і потоковий (>2 ГБ) експорт `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + шардування), резервне копіювання в пам'яті та IndexedDB (CRC32/SHA-256), скасування/повторення, переквантування (15 типів + 9 рецептів) та imatrix, редагування шарів і `frankenmerge`, злиття Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, портативний LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) і немутабельне гаряче стекування Multi-LoRA/DoRA під час виконання |
| Мультимодельність і живі медіа | Офлайн-гібридний RAG (BM25 + Dense + RRF + завантажувач тек), O(1) LRU семантичний кеш, спекулятивне декодування, завантажувач кількох моделей, адаптивний пул реплік, Рада моделей (`createModelCouncil`), голосове введення/запис WAV/TTS/вебкамера (`createLiveMedia`) |
| Безпека | Відхиляє `.pt` / `.pkl` ще до парсингу, шифрування моделей AES-256-GCM, 5-рівневий бар'єр від ін'єкцій у промптах/RAG/інструментах (`createInjectionBarrier`), ізольований `runJsSandboxAsync`, брандмауер PII (`createPrivacyFirewall`), захищений від симлінків користувацький `EndpointRegistryGuard`, багатопрохідний змагальний red-team аудит (91 виправлена помилка, включно із перевірками вирівнювання/NULL для device-вказівників CUDA, пакетним SIMD з маскуванням за CPUID, усіченням застарілого KV у `KvCache::copy_prefix_from` та автономною таблицею `f16Tbl` у JS-heap під час `mem.grow`), захищені `nanojsllm serve` / MCP / робочий простір Pure-Rust (блокування симлінків, ADS і зарезервованих пристроїв, обмежена пісочниця, захист від loopback SSRF/CRLF, атомарні оновлення лише через HTTPS) та верифікація PE32+/GPT/FAT32/SHA-256 для UEFI ([`SECURITY.md`](../SECURITY.md)) |

## Швидкий старт

### Локальний запуск після клонування (не потребує `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Запуск демо Node.js із вбудованою моделлю js-nano
npm run demo

# Або запустіть локальний статичний сервер для Web UI (відкрийте http://localhost:8000/index.html)
npx http-server . -p 8000
# Альтернатива: python -m http.server 8000
# Або відкрийте NanoJSLLM-all.html безпосередньо у браузері без сервера
```

### `pipeline()` (сумісний із Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Чат, сумісний з OpenAI, із бар'єром від ін'єкцій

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

## Web UI та Embed Kit

Усі сторінки мають повну локалізацію на 30 мов (449 ключів x 30 мов у `i18n.js`, нульовий fallback), збереження активності сторінки без вивантаження (`NanoKeepAlive`), адаптивну верстку для смартфона/планшета/десктопа (`NanoLayout`), опціональне збереження сесії (`NanoSession`) та завантаження drag-and-drop для багатошардових моделей, DFlash, Vision і LoRA.

- [`index.html`](../index.html): Повний робочий простір із режимами чату та автономного код-агента, живою стрічкою телеметрії (tok/s, TPM, ETA, завантаження GPU, шкала контексту), завантажувачем multi-shard/DFlash/Vision mmproj, RAG для тек, голосовими та камерними медіа, інспектором тензорів і генератором коду вбудовування.
- [`chat.html`](../chat.html): Спрощений інтерфейс лише для чату без панелей Code/Agent (також зібраний в офлайн-версію в одному файлі `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Однопрохідний редактор моделей із резервними копіями, статистикою, переквантуванням, видаленням шарів, злиттям і донавчанням LoRA/DoRA.
- [`multi.html`](../multi.html): Віртуальна підкачка кількох моделей, конектори зовнішніх ШІ, Broadcast / Pipeline / Debate та Рада моделей.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Компактний віджет для вбудовування та однорядковий скрипт-завантажувач.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Мінімальний автономний приклад для браузера.

## Імпорт одного файлу або модулів

Імпортуйте єдиний пакет (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) або окремі підшляхи (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Нативний Pure-Rust без Node та Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Запускайте повний 7-вкладковий настільний браузерний рушій, CLI для інференсу, OpenAI-сервер, сервер MCP 2025-03-26, тренер QLoRA/DoRA, локальну mesh-мережу RAG/Workspace/Editor/Council і збирач bare-metal UEFI-образів ОС на `#![no_std]` (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` тип даних `#![no_std]`, універсальний мульти-вендорний bare-metal PCIe GPU-рушій, уніфікована клавіатура `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, миша/сенсор `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse та жива енумерація `EFI_USB_IO_PROTOCOL` + повторне сканування USB hot-plug після завантаження) з 0 Node.js, 0 Chrome і 0 зовнішніх Cargo-крейтів (перевірено на Windows, Linux x86_64 Docker без `node` та під час живого завантаження прошивки QEMU/OVMF UEFI з dual-GPU + xHCI USB/PS2 — див. [`shell/README.md`](../shell/README.md) та [`uefi/README.uk.md`](uefi/README.uk.md) для повних посібників із завантаження через USB/QEMU/Docker і команд Ring-0):

```bash
./nanojsllm-shell                                         # 7-вкладковий 30-мовний Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Перевірка 7 вкладок, 30 мов, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust компіляція BOOTX64.EFI + перевірений GPT/FAT32 ESP образ (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust збирач src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Тести та бенчмарки

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust unit і doc тестів (101 lib + 11 bin + 1 doc, 0 попереджень із RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI тестів (21 тип даних #![no_std], SIMD/GPU/Input/USB/PS2/рушій/драйвер, 0 попереджень)
npm test                                     # 129 JS-наборів тестів + статична перевірка 126 експортів + 85 лінивих WGSL-конвеєрів + тести MCP
npm run test:diff                            # 3-шарова крос-рантаймова звірка Golden Logits (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Статична перевірка прив'язок CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Двомовна оцінка якості JP/EN
npm run bench                                # Швидкість інференсу та точність квантування
npm run demo                                 # Опціональне демо Node.js
npm run verify:watermark                     # Перевірка водяних знаків Ed25519 у 29 файлах (53 шари)
```

Еталонна пропускна здатність CPU на вбудованих моделях (`goldenMaxErr = 0`):

| Модель | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms завантаження, 8 MB всього RAM (0 ОС) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Походження (Provenance)

Усі 29 вихідних/HTML-файлів (53 шари) та 3 вбудовані моделі (9 шарів) містять пасивні ASCII-водяні знаки Ed25519 (`PROVENANCE.json`):

- Версія: `v2.0.0` (`2026-12-23`, див. [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) та [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Автор: `kk9287lo` (також відомий як `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Публічний ключ Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Підтримка

Якщо NanoJSLLM став вам у пригоді, ви можете підтримати подальшу розробку на Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Ліцензія

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
