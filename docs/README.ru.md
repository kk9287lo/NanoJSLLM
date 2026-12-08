<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Языки: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | Русский | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Движок инференса Transformer в стиле LLaMA, безопасный парсер `.safetensors` / `.gguf`, однопроходный редактор моделей, мультимодельный / виртуальный рантайм и сеть взаимодействия LLM-to-LLM и внешних ИИ на чистом JavaScript без зависимостей.

Работает везде (Браузер, WebWorker, Node.js (CJS / ESM), Bun, Deno и Cloudflare Workers / Edge) без единого внешнего пакета ([`sbom.cdx.json`](../sbom.cdx.json)), с опциональным ускорением WebGPU и автоматическим откатом на CPU.

## Основные возможности

- Инференс Transformer на чистом JS: Pre-RMSNorm, RoPE, Multi-Head Attention и GQA (`head_count_kv`) с KV-кэшем, SwiGLU FFN, общий или отдельный `output.weight`, детерминированный `rng32`, сэмплинг Temperature + Top-K.
- Поддержка квантования: Нативное декодирование `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` и `Q6_K`; однопроходное кодирование `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Чат-движок, совместимый с OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, переиспользование KV-кэша префикса, кэширование удалённых моделей через Cache API (`fetchModel`) и вычислительный шейдер WebGPU без зависимостей с откатом на CPU.
- Адаптивные лимиты и Edge-профили (`probe` / `limits` / `edgeProfile`): Автоматически измеряет ОЗУ и видеопамять GPU (без жёсткого лимита в 64 МБ) и подстраивает бюджеты файлов, заголовков, тензоров и контекста.
- Мультимодельный загрузчик и виртуальный рантайм (`createMultiLoader` / `createVirtualRuntime`): Параллельная загрузка со строгим LRU-вытеснением по монотонным часам, ленивая виртуальная подкачка, квоты токенов по арендаторам и широковещание `broadcast`.
- LLM-to-LLM и внешние ИИ (`createMesh` / `createExternalProvider`): Оркестрация локальных моделей NanoJSLLM вместе с внешними провайдерами (OpenAI / совместимые API, Ollama, Google Gemini, Anthropic Claude или пользовательские функции) через `pipeline`, `debate`, `ensemble` (с судьёй) и `routeSmart` со встроенным Circuit Breaker.
- Редактор моделей без двойного сканирования (`openEditor`): Хранилище резервных копий в памяти + IndexedDB (CRC32 / SHA-256 + Undo/Redo), однопроходная статистика и гистограммы, прунинг, переквантование, удаление слоёв (с авто-переиндексацией), слияние Linear/SLERP и однопроходный кросс-экспорт `.gguf` ↔ `.safetensors`.
- Глубокоэшелонированная безопасность ([`SECURITY.md`](../SECURITY.md)):
  - Отклоняет `.pt` (ZIP) и `.pkl` / `.bin` (pickle) ещё до чтения.
  - Блокирует SSRF к облачным метаданным (`169.254.169.254`, `metadata.google.internal`), локальным/частным IP, встроенным учётным данным в URL и опасным схемам (`javascript:`, `data:`, `file:`), ограничивает объём потока (`reader.cancel()`).
  - Очищает escape-последовательности ANSI CSI/OSC (`termsafe`) и атомарно записывает вывод CLI (`atomicio`).
  - Защищает от загрязнения прототипов, рендерит DOM только через `textContent` со строгой CSP + `no-referrer` и включает CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Новые возможности (Архитектуры GGUF, API Transformers.js/MicroGPT, Переносимые LoRA, Защита от перехвата и Мобильный режим)

- Архитектуры и мультимодальность: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, зрение `mmproj`, аудио WAV/Mel, 28 форматов квантования, стриминг OPFS и `llama2.c` (`parseLlama2C`).
- Высокоуровневые API: `pipeline()` совместимый с Transformers.js (QA с цитированием), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, автодифференцирование `Value` / `createMicroGPT()` и переключение LoRA-адаптеров (`exportLoRA` / `applyLoRA`).
- Производительность и безопасность: zero-alloc `pick()`, BPE O(N log N), офлайн RAG с инвертированным индексом, O(1) семантический кэш (`createSemanticCache`), барьер от инъекций (`createInjectionBarrier`), защищённый `nanojsllm serve` (DNS rebinding, строгий CORS, Bearer, защита SSRF/3xx) и `nanojsllm pack`.
- Мобильная адаптация и сохранение сессии (30 языков): автоопределение Смартфон/Планшет/ПК и ориентации Авто/ВКЛ/ВЫКЛ (`NanoLayout`), выбор сохранения сессии (`NanoSession`), 116 наборов тестов.
<!-- NANOJSLLM_LATEST_END -->
## Быстрый старт

### Чат, совместимый с OpenAI (Node.js / Браузер / Edge)

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const engine = NanoJSLLM.createEngine();
await engine.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const res = await engine.chat.completions.create({
  messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }],
  max_tokens: 64,
  temperature: 0
});
console.log(res.choices[0].message.content);
```

### Сеть LLM-to-LLM и внешних ИИ

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // или 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Конвейер: локальный черновик -> внешняя проверка
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Умное переключение: приоритет локальной модели, резерв в облаке
const smart = await mesh.routeSmart({ messages: [{ role: 'user', content: 'Hi' }] }, { preferLocal: true });
```

### CLI (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
```

## Веб-страницы и встраивание в 1 строку

Все веб-страницы поддерживают автоопределение 30 языков (`i18n.js`) и перетаскивание файлов (Drag & Drop):

- [`index.html`](../index.html): Главный локальный чат, загрузка по URL/файлу, инспектор тензоров и генератор кода встраивания.
- [`editor.html`](../editor.html): Редактор моделей с хранилищем резервных копий (ОЗУ + IndexedDB), однопроходной статистикой, переквантованием, удалением слоёв, слиянием Linear/SLERP и экспортом `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Мультимодельный загрузчик, стенд виртуального рантайма, коннектор внешних ИИ и запуск Broadcast / Pipeline / ИИ-дебатов.
- [`embed.html`](../embed.html) и [`embed-kit.js`](../embed-kit.js): Компактный встраиваемый виджет и скрипт в 1 строку.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Минимальный автономный пример для браузера.

### Встраивание в 1 строку (`embed-kit.js`)

```html
<!-- Встроенный виджет -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Плавающая кнопка в правом нижнем углу -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Тестирование и проверка

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Происхождение и проверка подписей

Все 27 исходных/HTML-файлов (47 слоя) и 3 встроенные модели (9 слоёв) содержат пассивные ASCII-водяные знаки атрибуции с подписью Ed25519 (`PROVENANCE.json`).

- Авторы: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Авторы

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Лицензия

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
