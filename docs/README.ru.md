<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Языки: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | Русский | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

LLM-рантайм без зависимостей, редактор моделей и локальная/внешняя сеть (mesh) на чистом JavaScript — в связке со 100% Zero-Node мульти-GPU движком на чистом Rust (`nanojsllm-shell`) и bare-metal UEFI ИИ-компьютером без ОС на базе `#![no_std]` (`BOOTX64.EFI`).

Работает в браузерах, WebWorkers, Node.js (CJS/ESM), Bun, Deno и Cloudflare Workers без внешних пакетов времени выполнения ([`sbom.cdx.json`](../sbom.cdx.json)) — либо полностью автономно с 0 Chrome, 0 Node.js и 0 внешних крейтов Cargo в Windows, Linux, macOS, Docker и на bare-metal прошивке x86_64 UEFI. Pure-JS использует опциональное ускорение WebGPU (85 лениво компилируемых WGSL-конвейеров), 42 встроенных ядра WASM SIMD128 и многоядерный `WorkerPool` без блокировок (lock-free), автоматически и плавно переключаясь на тайловые CPU-ядра.

## Возможности

| Область | Подробности |
| --- | --- |
| Архитектуры | Архитектурно-независимое структурное автообнаружение для новых и будущих трансформеров и гибридов (LayerNorm/RMSNorm, параллельный Attn+FFN, двойной MoE+Dense FFN, послойный NoPE, разделённый 2D/3D MLA, связанные K=V, QK/V-Norm, векторный LayerScale, смещения linear/FFN/router/head), а также проверенная поддержка DeepSeek-V4.1 (282.85 GB, 7 шардов, MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + BPE-претокенизатор `\p{N}{1,3}` `"llama4"`/`"joyai-llm"` + UTF-8-безопасный `ReasoningBudgetGuard` + свободный от взаимных блокировок `CompositeConstraint`, подтверждено до `11.22 tok/s` в режиме Split-Resident `49/52L + Head GPU` на 13.44 GB `GSQ-RCO-IQ3_S`), нативного `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) и GPU-резидентного `DFlash`/`DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (как в Pure-JS, так и в Pure-Rust) |
| Квантование (39 форматов GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (с сопутствующими `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` и др. (39 форматов квантования GGUF, 15 кодируемых типов данных + 9 рецептов смешанной точности `QUANT_RECIPES`; `21` тип данных `#![no_std]` в UEFI) |
| Форматы и хранилище | `.gguf` (включая потоковую загрузку многошардовых файлов `-NNNNN-of-NNNNN` и OPFS), `.safetensors`, иерархические контейнеры `.photon` v1, `llama2.c .bin`, Vision GGUF `mmproj` в Pure-JS и Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, декодер PNG/BMP/PPM без крейтов), аудио WAV/Log-Mel |
| Ускорение и KV | Pure-JS: 85 лениво компилируемых конвейеров WebGPU WGSL, 42 встроенных ядра WASM SIMD128, lock-free `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, все 7 нативных IQ-grid ядер PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, частичная послойная выгрузка `Split-Resident` Zero-Sync GPU + 2-строчный AVX2 CPU `0..split_l` + `Head` GPU, включая 2-строчный AVX2 `IQ3_XXS`/`IQ4_XS`, управление VRAM с учётом лимита выделения памяти Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, аппаратные Tensor Core MMA `m16n8k16`, асинхронный `copy_stream`, разделённый Permanent/Dynamic 8-классовый банк VRAM MoE `CRF-LRU`, межслойный маршрутизирующий оракул `Q4O3`, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM ленивый расширяемый слэбами по 512 токенов CPU `KvCache` (`0` байт ОЗУ на GPU-резидентных слоях) + многоуровневый 4.5-битный `NVFP4` KV-кэш BasinKV + индексирование холодных блоков `SPHERE_INT4` + ленивые слэбы CUDA `NVFP4`, KV-кэш `f16`/`q8`/`k8v4` и SSD KV-снимки `NJKV2` |
| Высокоуровневые API, обучение и MCP | Совместимые с OpenAI `createEngine` и `--serve` (Continuous Batching `GET /v1/batch/stats`, нативные `tools`/`tool_calls`, безостановочная 2-секундная телеметрия NVML `/v1/telemetry`, `/betelgeuse/telemetry`, аутентифицированный `POST /v1/telemetry/profile`; набор спекулятивного декодирования: послотовый `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` с 2-ступенчатой свёрткой + билинейным селектором + кольцом 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` и точная вероятностная верификация), сервер и клиент MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), тренер QLoRA/DoRA на Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + экспорт PEFT/GGUF), `pipeline()` в стиле Transformers.js, обучение с нуля (`Value`, `createMicroGPT`) |
| Редактор моделей | Однопроходный и потоковый (>2 GB) экспорт в `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + шардирование), резервное копирование в память и IndexedDB (CRC32/SHA-256), отмена/повтор (Undo/Redo), переквантование по 15 типам + 9 рецептам и imatrix, редактирование слоёв и `frankenmerge`, слияние Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, переносимые LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) и немутирующее горячее наложение Runtime Multi-LoRA/DoRA |
| Мультимодельность и живые медиа | Офлайн Hybrid RAG (BM25 + Dense + RRF + загрузчик папок), семантический кэш O(1) LRU, спекулятивное декодирование, Multi-Model Loader, адаптивный пул реплик (Adaptive Replica Pool), совет моделей (`createModelCouncil`), голосовой ввод/запись WAV/TTS/веб-камера (`createLiveMedia`) |
| Безопасность | Отклоняет `.pt` / `.pkl` до парсинга, шифрование моделей AES-256-GCM, 5-уровневый барьер от инъекций в промпты/RAG/инструменты (`createInjectionBarrier`), изолированная в realm песочница `runJsSandboxAsync`, межсетевой экран PII (`createPrivacyFirewall`), устойчивый к симлинкам пользовательский `EndpointRegistryGuard`, многопроходный состязательный red-team аудит с исправлением 91 ошибки (включая проверки выравнивания/NULL указателей устройств CUDA, батчевый SIMD с маскированием по CPUID, усечение устаревшего KV в `KvCache::copy_prefix_from` и автономную таблицу `f16Tbl` в JS-куче при `mem.grow`), защищённая рабочая область `nanojsllm serve` / MCP / Pure-Rust (блокировка симлинков, ADS и зарезервированных имён устройств, ограниченная песочница, защита от loopback SSRF/CRLF, атомарные обновления только по HTTPS) и верификация UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Быстрый старт

### Локальный запуск после клонирования (`npm install` не требуется)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Запустить демо на Node.js со встроенной моделью js-nano
npm run demo

# Или запустить локальный статический сервер для Web UI (откройте http://localhost:8000/index.html)
npx http-server . -p 8000
# Альтернатива: python -m http.server 8000
# Или откройте NanoJSLLM-all.html напрямую в браузере без сервера
```

### `pipeline()` (совместимость с Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-совместимый чат с защитой от инъекций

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

## Web UI и Embed Kit

Все страницы включают полную локализацию на 30 языков (449 ключей x 30 языков в `i18n.js`, без отката на запасной язык), поддержание активности страниц без выгрузки (`NanoKeepAlive`), адаптивную вёрстку для смартфонов/планшетов/ПК (`NanoLayout`), опциональное сохранение сессий (`NanoSession`) и загрузку файлов multi-shard/DFlash/Vision/LoRA перетаскиванием (drag-and-drop).

- [`index.html`](../index.html): Полноценное рабочее пространство с режимами Chat и автономного Code Agent, лентой телеметрии в реальном времени (tok/s, TPM, ETA, загрузка GPU, индикатор контекста), загрузчиком multi-shard/DFlash/Vision mmproj, RAG по папкам, голосовыми/камерными медиа, инспектором тензоров и генератором кода встраивания.
- [`chat.html`](../chat.html): Упрощённый интерфейс только для чата без панелей Code/Agent (также собран в автономный однофайловый `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Однопроходный редактор моделей с резервными копиями, статистикой, переквантованием, удалением слоёв, слиянием и дообучением LoRA/DoRA.
- [`multi.html`](../multi.html): Мультимодельный виртуальный пейджинг, внешние ИИ-коннекторы, Broadcast / Pipeline / Debate и Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Компактный встраиваемый виджет и однострочный скрипт-загрузчик.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Минимальный автономный пример для браузера.

## Однофайловый или модульный импорт

Импортируйте однофайловый бандл (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) или отдельные подпути (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Нативный Zero-Node Pure-Rust и Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Запускайте весь 7-вкладочный настольный браузерный движок, CLI для инференса, OpenAI-сервер, сервер MCP 2025-03-26, тренер QLoRA/DoRA, локальную сеть RAG/Workspace/Editor/Council и сборщик образов bare-metal UEFI ОС на `#![no_std]` (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` тип данных `#![no_std]`, универсальный мультивендорный bare-metal PCIe GPU движок, унифицированная клавиатура `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, мышь/тач `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse и живое перечисление `EFI_USB_IO_PROTOCOL` + повторное сканирование USB hot-plug после загрузки) с 0 Node.js, 0 Chrome и 0 внешних крейтов Cargo (проверено в Windows, Linux x86_64 Docker без `node` и при реальной загрузке прошивки UEFI в QEMU/OVMF с двумя GPU + xHCI USB/PS2 — см. [`shell/README.md`](../shell/README.md) и [`uefi/README.ru.md`](uefi/README.ru.md) для полных руководств по загрузке с USB/QEMU/Docker и командам Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI: 7 вкладок, 30 языков (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Проверка 7 вкладок, 30 языков, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Компиляция BOOTX64.EFI на Pure-Rust + проверенный образ ESP GPT/FAT32 (0 Node)
./nanojsllm-shell --rebuild                               # Сборщик Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Тесты и бенчмарки

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 модульных и doc-тестов Pure-Rust (101 lib + 11 bin + 1 doc, 0 предупреждений с RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 тестов #![no_std] bare-metal UEFI (21 тип данных #![no_std], SIMD/GPU/Input/USB/PS2/ATEM/engine/driver, 0 предупреждений)
npm test                                     # 129 наборов JS-тестов + статическая проверка 126 экспортов + 85 ленивых WGSL-конвейеров + тесты MCP
npm run test:diff                            # 3-слойная кросс-рантаймовая сверка Golden Logits (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Статическая проверка привязок CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Двуязычная оценка качества JP/EN
npm run bench                                # Скорость инференса и точность квантования
npm run demo                                 # Опциональное демо Node.js
npm run verify:watermark                     # Проверка водяных знаков Ed25519 на 29 файлах (53 слоя)
```

Эталонная пропускная способность CPU на встроенных моделях (`goldenMaxErr = 0`):

| Модель | JS CPU Prefill / Decode (`npm run bench`) | Нативный Pure-Rust (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms загрузка, 8 MB всего ОЗУ (0 ОС) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Происхождение (Provenance)

Все 29 исходных/HTML-файлов (53 слоя) и 3 встроенные модели (9 слоёв) содержат пассивные ASCII-водяные знаки Ed25519 (`PROVENANCE.json`):

- Версия: `v2.0.0` (`2026-12-23`, см. [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) и [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Автор: `kk9287lo` (он же `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Публичный ключ Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Поддержка

Если NanoJSLLM оказался для вас полезен, вы можете поддержать дальнейшую разработку на Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Лицензия

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
