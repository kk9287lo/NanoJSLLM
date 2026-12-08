<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

زبان‌ها: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | فارسی | [Română](README.ro.md) | [Magyar](README.hu.md)

موتور استنتاج Transformer به سبک LLaMA، تحلیلگر امن `.safetensors` / `.gguf`، ویرایشگر مدل تک‌گذره، محیط اجرای چندمدلی / مجازی و شبکه اتصال LLM به LLM و هوش مصنوعی خارجی با جاوااسکریپت خالص و بدون هیچ وابستگی خارجی.

در همه‌جا اجرا می‌شود (مرورگر، WebWorker، Node.js (CJS / ESM)، Bun، Deno و Cloudflare Workers / Edge) بدون بسته خارجی ([`sbom.cdx.json`](../sbom.cdx.json)) و با شتاب‌دهی اختیاری WebGPU (بازگشت خودکار به CPU).

## ویژگی‌های کلیدی

- استنتاج Transformer با JS خالص: Pre-RMSNorm، RoPE، Multi-Head Attention و GQA (`head_count_kv`) با کش KV، SwiGLU FFN، `output.weight` مشترک یا جدا، `rng32` قطعی و نمونه‌گیری Temperature + Top-K.
- پشتیبانی از کوانتیزاسیون: رمزگشایی بومی برای `F32`، `F16`، `BF16`، `I8` (+ `.scale`)، `Q8_0`، `Q4_0`، `Q4_K` و `Q6_K`؛ رمزگذاری تک‌گذره برای `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- موتور گفت‌وگوی سازگار با OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`، استفاده مجدد از پیشوند کش KV، کش مدل‌های راه دور با Cache API (`fetchModel`) و شیدر WebGPU بدون وابستگی با پشتیبان CPU.
- محدودیت‌های هوشمند سخت‌افزاری و پروفایل Edge (`probe` / `limits` / `edgeProfile`): RAM و VRAM کارت گرافیک را خودکار می‌سنجد (بدون سقف ثابت 64 مگابایت) و بودجه فایل، هدر، تنسور و بافت را تنظیم می‌کند.
- بارگذار چندمدلی و زمان اجرای مجازی (`createMultiLoader` / `createVirtualRuntime`): بارگذاری هم‌زمان با حذف LRU دقیق بر پایه ساعت یکنواخت، صفحه‌بندی مجازی تنبل، سهمیه توکن به ازای هر مستأجر و `broadcast`.
- شبکه LLM به LLM و هوش مصنوعی خارجی (`createMesh` / `createExternalProvider`): هماهنگ‌سازی چند مدل محلی NanoJSLLM در کنار ارائه‌دهندگان خارجی (OpenAI / سازگار، Ollama، Google Gemini، Anthropic Claude یا توابع سفارشی) از طریق `pipeline`، `debate`، `ensemble` (با داور) و `routeSmart` با Circuit Breaker داخلی.
- ویرایشگر مدل بدون اسکن دوباره (`openEditor`): گاوصندوق پشتیبان مطلق در حافظه + IndexedDB (اعتبارسنجی CRC32 / SHA-256 + واگرد/ازنو)، آمار و هیستوگرام تک‌گذره، هرس وزن‌ها، کوانتیزاسیون مجدد، حذف لایه (با نمایه‌گذاری مجدد خودکار)، ادغام Linear/SLERP و خروجی `.gguf` ↔ `.safetensors` در یک گذر.
- امنیت چندلایه ([`SECURITY.md`](../SECURITY.md)):
  - فایل‌های `.pt` (ZIP) و `.pkl` / `.bin` (pickle) را پیش از خواندن رد می‌کند.
  - از SSRF به متادیتای ابری (`169.254.169.254`, `metadata.google.internal`)، IPهای خصوصی/محلی، اطلاعات ورود در URL و طرح‌های ناامن (`javascript:`, `data:`, `file:`) جلوگیری کرده و سقف بایت جریان (`reader.cancel()`) را اعمال می‌کند.
  - دنباله‌های فرار ترمینال ANSI CSI/OSC را پاک‌سازی می‌کند (`termsafe`) و خروجی CLI را به صورت اتمی می‌نویسد (`atomicio`).
  - از آلودگی نمونه اولیه (Prototype Pollution) جلوگیری می‌کند، DOM را فقط با `textContent` تحت CSP سخت‌گیرانه + `no-referrer` رندر می‌کند و شامل CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) است.


<!-- NANOJSLLM_LATEST_START -->
## جدیدترین قابلیت‌ها (معماری‌های GGUF، سازگاری Transformers.js/MicroGPT، آداپتور LoRA، امنیت و موبایل)

- معماری‌ها و چندوجهی: NVIDIA Nemotron-3.5 (nemotron_h_moe)، DFlash، Qwen4، LLM-jp 4.1، PLaMo-3، Inkling-2، Llama 2/3/4، Mistral/Mixtral (MoE)، Phi-3، Qwen 2/2.5/3/3.5، Gemma 2/3/4، LFM2/3، Granite 3/4/5 (Mamba-2)، BitNet b1.58، GPT-2، BERT، RWKV، بینایی `mmproj`، صوت WAV/Mel، ۲۸ فرمت کوانتیزاسیون و `llama2.c` (`parseLlama2C`).
- APIهای سطح بالا: `pipeline()` سازگار با Transformers.js، `AutoTokenizer`، `AutoModelForCausalLM`، `TextStreamer`، مشتق خودکار `Value` / `createMicroGPT()` و جابه‌جایی آداپتورهای قابل‌حمل LoRA (`exportLoRA` / `applyLoRA`).
- کارایی و امنیت: `pick()` بدون تخصیص، BPE با پیچیدگی O(N log N)، RAG آفلاین با نمایه معکوس، کش معنایی O(1) (`createSemanticCache`)، سد ضد تزریق (`createInjectionBarrier`)، سرور امن‌شده `nanojsllm serve` و `nanojsllm pack`.
- موبایل و حفظ نشست (۳۰ زبان): تشخیص خودکار موبایل/تبلت/PC، چرخش خودکار/روشن/خاموش (`NanoLayout`)، حفظ نشست انتخابی (`NanoSession`) و ۱۱۶ مجموعه تست.
<!-- NANOJSLLM_LATEST_END -->
## شروع سریع

### گفت‌وگوی سازگار با OpenAI (Node.js / مرورگر / Edge)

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

### شبکه LLM به LLM و هوش مصنوعی خارجی

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // یا 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// خط لوله: پیش‌نویس محلی -> بازبینی خارجی
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// جابه‌جایی هوشمند: اولویت محلی، بازگشت به ابر در صورت خطا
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

## صفحات وب و ابزار جاسازی یک‌خطی

همه صفحات وب دارای رابط کاربری ۳۰ زبانه با تشخیص خودکار (`i18n.js`) و پشتیبانی کامل از کشیدن و رها کردن (Drag & Drop) هستند:

- [`index.html`](../index.html): صفحه اصلی گفت‌وگوی محلی، بارگذار URL/فایل، بازرس تنسور و سازنده کد جاسازی.
- [`editor.html`](../editor.html): ویرایشگر مدل با گاوصندوق پشتیبان مطلق (حافظه + IndexedDB)، آمار تک‌گذره، کوانتیزاسیون مجدد، حذف لایه، ادغام Linear/SLERP و خروجی `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): بارگذار چندمدلی، میزکار مجازی، متصل‌کننده هوش مصنوعی خارجی و اجرای Broadcast / Pipeline / مناظره هوش مصنوعی.
- [`embed.html`](../embed.html) و [`embed-kit.js`](../embed-kit.js): ویجت فشرده قابل جاسازی و اسکریپت یک‌خطی.
- [`examples/browser-demo.html`](../examples/browser-demo.html): نمونه مستقل و حداقلی برای مرورگر.

### جاسازی یک‌خطی (`embed-kit.js`)

```html
<!-- ویجت درون‌خطی -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- دکمه شناور پایین سمت راست -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## آزمون‌ها و اعتبارسنجی

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## اصالت و اعتبارسنجی امضا

هر ۱۳ فایل منبع/HTML (۳۳ لایه) و ۳ مدل همراه (۹ لایه) دارای واترمارک چندلایه غیرفعال ASCII با امضای Ed25519 (`PROVENANCE.json`) هستند.

- نویسندگان: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## نویسندگان

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## مجوز

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
