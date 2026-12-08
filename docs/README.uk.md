<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Мови: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | Українська | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Рушій інференсу Transformer у стилі LLaMA, безпечний парсер `.safetensors` / `.gguf`, однопрохідний редактор моделей, мультимодельний / віртуальний рантайм та мережа LLM-to-LLM і зовнішніх ШІ на чистому JavaScript без жодних залежностей.

Працює будь-де (Браузер, WebWorker, Node.js (CJS / ESM), Bun, Deno та Cloudflare Workers / Edge) без зовнішніх пакетів ([`sbom.cdx.json`](../sbom.cdx.json)), з опціональним прискоренням WebGPU (автоматичний перехід на CPU).

## Ключові можливості

- Інференс Transformer на чистому JS: Pre-RMSNorm, RoPE, Multi-Head Attention та GQA (`head_count_kv`) із KV-кешем, SwiGLU FFN, спільна або окрема `output.weight`, детермінований `rng32`, семплінг Temperature + Top-K.
- Підтримка квантування: Нативне декодування `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` та `Q6_K`; однопрохідне кодування `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Чат-рушій, сумісний з OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, повторне використання KV-кешу префікса, кешування віддалених моделей через Cache API (`fetchModel`) і обчислювальний шейдер WebGPU без залежностей з резервом на CPU.
- Адаптивні ліміти та Edge-профілі (`probe` / `limits` / `edgeProfile`): Автоматично вимірює ОЗП та відеопам'ять GPU (без фіксованого обмеження 64 МБ) і підлаштовує бюджети файлів, заголовків, тензорів і контексту.
- Мультимодельний завантажувач і віртуальний рантайм (`createMultiLoader` / `createVirtualRuntime`): Паралельне завантаження зі суворим LRU-витисненням за монотонним годинником, лінива віртуальна підкачка, квоти токенів для орендарів і `broadcast`.
- LLM-to-LLM та зовнішні ШІ (`createMesh` / `createExternalProvider`): Оркестрація локальних моделей NanoJSLLM разом із зовнішніми провайдерами (OpenAI / сумісні API, Ollama, Google Gemini, Anthropic Claude або власні функції) через `pipeline`, `debate`, `ensemble` (із суддею) та `routeSmart` із вбудованим Circuit Breaker.
- Редактор моделей без подвійного сканування (`openEditor`): Сховище резервних копій у пам'яті + IndexedDB (CRC32 / SHA-256 + Undo/Redo), однопрохідна статистика й гістограми, прунінг, переквантування, видалення шарів (з автопереіндексацією), злиття Linear/SLERP і однопрохідний крос-експорт `.gguf` ↔ `.safetensors`.
- Глибоко ешелонована безпека ([`SECURITY.md`](../SECURITY.md)):
  - Відхиляє `.pt` (ZIP) та `.pkl` / `.bin` (pickle) до читання.
  - Блокує SSRF до хмарних метаданих (`169.254.169.254`, `metadata.google.internal`), приватних/loopback IP, облікових даних в URL та небезпечних схем (`javascript:`, `data:`, `file:`) з обмеженням байтів потоку (`reader.cancel()`).
  - Видаляє ANSI CSI/OSC escape-послідовності (`termsafe`) і атомарно записує вивід CLI (`atomicio`).
  - Захищає від prototype pollution, рендерить DOM лише через `textContent` зі суворою CSP + `no-referrer` і включає CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Нові можливості (Архітектури GGUF, API Transformers.js/MicroGPT, Портативні LoRA, Захист і Мобільний режим)

- Архітектури та мультимодальність: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, зір `mmproj`, WAV/Mel, 28 квантувань і `llama2.c` (`parseLlama2C`).
- Високорівневі API: `pipeline()` сумісний із Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` та перемикання LoRA-адаптерів (`exportLoRA` / `applyLoRA`).
- Продуктивність і безпека: zero-alloc `pick()`, BPE O(N log N), офлайн RAG з інвертованим індексом, O(1) семантичний кеш (`createSemanticCache`), барʼєр від інʼєкцій (`createInjectionBarrier`), посилений `nanojsllm serve` і `nanojsllm pack`.
- Мобільна адаптація та збереження сесії (30 мов): автовизначення Смартфон/Планшет/ПК, орієнтація Авто/УВІМК/ВИМК (`NanoLayout`), вибір збереження сесії (`NanoSession`) та 116 наборів тестів.
<!-- NANOJSLLM_LATEST_END -->
## Швидкий старт

### Чат, сумісний з OpenAI (Node.js / Браузер / Edge)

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

### Мережа LLM-to-LLM та зовнішніх ШІ

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // або 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Конвеєр: локальна чернетка -> зовнішня перевірка
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Розумний failover: спершу локально, резерв у хмарі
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

## Вебсторінки та вбудовування в 1 рядок

Усі вебсторінки підтримують автовизначення 30 мов (`i18n.js`) та перетягування файлів (Drag & Drop):

- [`index.html`](../index.html): Головний локальний чат, завантаження за URL/файлом, інспектор тензорів і генератор коду вбудовування.
- [`editor.html`](../editor.html): Редактор моделей зі сховищем резервних копій (ОЗП + IndexedDB), однопрохідною статистикою, переквантуванням, видаленням шарів, злиттям Linear/SLERP і експортом `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Мультимодельний завантажувач, віртуальний стенд, конектор зовнішніх ШІ та Broadcast / Pipeline / ШІ-дебати.
- [`embed.html`](../embed.html) і [`embed-kit.js`](../embed-kit.js): Компактний віджет і скрипт вбудовування в 1 рядок.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Мінімальний автономний приклад для браузера.

### Вбудовування в 1 рядок (`embed-kit.js`)

```html
<!-- Вбудований віджет -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Плаваюча кнопка в правому нижньому куті -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Тестування та перевірка

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Походження та перевірка підписів

Усі 27 вихідних/HTML-файлів (47 шари) та 3 вбудовані моделі (9 шарів) містять пасивні ASCII-водяні знаки атрибуції, підписані Ed25519 (`PROVENANCE.json`).

- Автори: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Автори

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Ліцензія

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
