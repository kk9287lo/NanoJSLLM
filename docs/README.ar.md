<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

اللغات: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | العربية | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

محرك استدلال Transformer بأسلوب LLaMA، ومحلل آمن لملفات `.safetensors` / `.gguf`، ومحرر نماذج أحادي التمريرة، وبيئة تشغيل متعددة النماذج / افتراضية، وشبكة ربط بين النماذج والذكاء الاصطناعي الخارجي بلغة JavaScript نقية دون أي اعتماديات خارجية.

يعمل في كل مكان (المتصفح، WebWorker، Node.js (CJS / ESM)، Bun، Deno، وCloudflare Workers / Edge) بلا حزم خارجية ([`sbom.cdx.json`](../sbom.cdx.json)) ومع تسريع WebGPU اختياري (مع تراجع تلقائي إلى CPU).

## المزايا الرئيسية

- استدلال Transformer بـ JS خالص: Pre-RMSNorm وRoPE وMulti-Head Attention وGQA (`head_count_kv`) مع ذاكرة تخزين KV، وSwiGLU FFN، و`output.weight` مشترك أو منفصل، و`rng32` حتمي، وأخذ عينات Temperature + Top-K.
- دعم التكميم (Quantization): فك تشفير أصلي لـ `F32` و`F16` و`BF16` و`I8` (+ `.scale`) و`Q8_0` و`Q4_0` و`Q4_K` و`Q6_K`؛ وتشفير أحادي التمريرة لـ `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- محرك محادثة متوافق مع OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`، وإعادة استخدام بادئة KV cache، وتخزين النماذج البعيدة عبر Cache API (`fetchModel`)، ومظلّل WebGPU بلا اعتماديات مع تراجع تلقائي إلى CPU.
- حدود ذكية حسب العتاد وملفات Edge (`probe` / `limits` / `edgeProfile`): يقيس ذاكرة RAM وVRAM تلقائيًا (دون سقف ثابت 64 ميجابايت) ويضبط حدود الملفات والترويسات والموترات والسياق.
- محمّل متعدد النماذج وبيئة افتراضية (`createMultiLoader` / `createVirtualRuntime`): تحميل متزامن مع إخلاء LRU صارم بساعة رتيبة، وتصفح افتراضي كسول، وحصص رموز لكل مستأجر، وبث متعدد النماذج (`broadcast`).
- شبكة LLM-to-LLM والذكاء الاصطناعي الخارجي (`createMesh` / `createExternalProvider`): تنسيق عدة نماذج NanoJSLLM محلية مع مزودين خارجيين (OpenAI / متوافق، Ollama، Google Gemini، Anthropic Claude أو دوال مخصصة) عبر `pipeline` و`debate` و`ensemble` (مع حَكَم) و`routeSmart` مع قاطع دائرة (Circuit Breaker) مدمج.
- محرر نماذج بلا مسح مزدوج (`openEditor`): خزنة نسخ احتياطي مطلق في الذاكرة + IndexedDB (التحقق عبر CRC32 / SHA-256 + تراجع/إعادة)، إحصاءات ومخططات أحادية التمريرة، تقليم الأوزان، إعادة التكميم، حذف الطبقات (مع إعادة الفهرسة تلقائيًا)، دمج Linear/SLERP وتصدير `.gguf` ↔ `.safetensors` بتمريرة واحدة.
- أمن متعدد الطبقات ([`SECURITY.md`](../SECURITY.md)):
  - يرفض `.pt` (ZIP) و`.pkl` / `.bin` (pickle) قبل القراءة.
  - يمنع هجمات SSRF نحو بيانات السحابة (`169.254.169.254`, `metadata.google.internal`) وعناوين IP الخاصة والمحلية وبيانات الاعتماد داخل الروابط والمخططات غير الآمنة (`javascript:`, `data:`, `file:`) مع حد أقصى لبايتات التدفق (`reader.cancel()`).
  - ينظف تسلسلات ANSI CSI/OSC الطرفية (`termsafe`) ويكتب مخرجات CLI بشكل ذري (`atomicio`).
  - يمنع تلوث النماذج الأولية (Prototype Pollution)، ويعرض DOM عبر `textContent` فقط مع CSP صارمة + `no-referrer` وملف CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## أحدث الميزات (بنى GGUF، توافق Transformers.js/MicroGPT، محولات LoRA، الحماية من الاختطاف، والهاتف المحمول)

- البنى والوسائط المتعددة: NVIDIA Nemotron-3.5 (nemotron_h_moe)، DFlash، Qwen4، LLM-jp 4.1، PLaMo-3، Inkling-2، Llama 2/3/4 وMistral/Mixtral (MoE) وPhi-3 وQwen 2/2.5/3/3.5 وGemma 2/3/4 وLFM2/3 وGranite 3/4/5 (Mamba-2) وBitNet b1.58 وGPT-2 وBERT وRWKV ورؤية `mmproj` وWAV/Mel و28 صيغة تكميم و`llama2.c` (`parseLlama2C`).
- واجهات عالية المستوى: `pipeline()` متوافق مع Transformers.js و`AutoTokenizer` و`AutoModelForCausalLM` و`TextStreamer` و`Value` / `createMicroGPT()` وحفظ/تبديل محولات LoRA (`exportLoRA` / `applyLoRA`).
- الأداء والأمان: `pick()` بدون تخصيص وBPE بزمن O(N log N) وRAG بفهرس معكوس وذاكرة تخزين دلالية O(1) (`createSemanticCache`) وحاجز ضد الحقن (`createInjectionBarrier`) وخادم `nanojsllm serve` محصّن و`nanojsllm pack`.
- الهاتف وحفظ الجلسة (30 لغة): كشف تلقائي للهاتف/الجهاز اللوحي/الحاسوب مع تبديل الاتجاه تلقائي/تشغيل/إيقاف (`NanoLayout`) وحفظ الجلسة القابل للاختيار (`NanoSession`) و116 مجموعة اختبارات.
<!-- NANOJSLLM_LATEST_END -->
## البداية السريعة

### محادثة متوافقة مع OpenAI (Node.js / المتصفح / Edge)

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

### شبكة LLM-to-LLM والذكاء الاصطناعي الخارجي

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // أو 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// خط أنابيب تتابعي: مسودة محلية -> مراجعة خارجية
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// تبديل ذكي: أولوية للمحلي مع الرجوع للسحابة عند الفشل
const smart = await mesh.routeSmart({ messages: [{ role: 'user', content: 'Hi' }] }, { preferLocal: true });
```

### واجهة سطر الأوامر (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
```

## صفحات الويب وأداة التضمين بسطر واحد

تشمل جميع صفحات الويب واجهة بـ 30 لغة مع كشف تلقائي (`i18n.js`) ودعمًا كاملًا لـ السحب والإفلات:

- [`index.html`](../index.html): ساحة المحادثة المحلية الرئيسية، محمّل الروابط/الملفات، فاحص الموترات ومولّد كود التضمين.
- [`editor.html`](../editor.html): محرر النماذج مع خزنة النسخ الاحتياطي المطلق (الذاكرة + IndexedDB)، إحصاءات أحادية التمريرة، إعادة التكميم، حذف الطبقات، دمج Linear/SLERP وتصدير `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): محمّل متعدد النماذج، بيئة افتراضية، موصّل ذكاء اصطناعي خارجي ومشغّل Broadcast / Pipeline / مناظرة الذكاء الاصطناعي.
- [`embed.html`](../embed.html) و[`embed-kit.js`](../embed-kit.js): أداة مضمنة مدمجة وسكربت بسطر واحد.
- [`examples/browser-demo.html`](../examples/browser-demo.html): مثال متصفح مستقل ومبسّط.

### التضمين بسطر واحد (`embed-kit.js`)

```html
<!-- أداة مضمنة -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- زر عائم أسفل اليمين -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## الاختبارات والتحقق

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## إثبات المصدر والتحقق

تحمل جميع الملفات المصدرية/HTML الـ 27 (47 طبقة) والنماذج المرفقة الـ 3 (9 طبقات) علامات مائية سلبية متعددة الطبقات بصيغة ASCII وموقّعة بـ Ed25519 (`PROVENANCE.json`).

- المؤلفون: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## المؤلفون

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## الرخصة

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
