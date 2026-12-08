<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

שפות: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | עברית | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

מנוע הסקה Transformer בסגנון LLaMA, מנתח מאובטח ל-`.safetensors` / `.gguf`, עורך מודלים במעבר יחיד, סביבת ריצה מרובת-מודלים / וירטואלית, ורשת חיבור LLM-to-LLM ובינה מלאכותית חיצונית ב-JavaScript טהור ללא תלויות חיצוניות.

רץ בכל מקום (דפדפן, WebWorker, Node.js (CJS / ESM), Bun, Deno ו-Cloudflare Workers / Edge) ללא חבילות חיצוניות ([`sbom.cdx.json`](../sbom.cdx.json)) ועם האצת WebGPU אופציונלית (חזרה אוטומטית ל-CPU).

## תכונות עיקריות

- הסקת Transformer ב-JS טהור: Pre-RMSNorm, RoPE, Multi-Head Attention ו-GQA (`head_count_kv`) עם מטמון KV, SwiGLU FFN, `output.weight` משותף או נפרד, `rng32` דטרמיניסטי ודגימת Temperature + Top-K.
- תמיכה בקוונטיזציה: פענוח מקורי ל-`F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` ו-`Q6_K`; קידוד במעבר יחיד ל-`F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- מנוע צ'אט תואם OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, שימוש חוזר במטמון קידומת KV, מטמון מודלים מרוחקים דרך Cache API (`fetchModel`) ו-WebGPU compute shader ללא תלויות עם גיבוי CPU.
- מגבלות מותאמות חומרה ופרופילי Edge (`probe` / `limits` / `edgeProfile`): מודד אוטומטית RAM ו-GPU VRAM (ללא תקרה קבועה של 64 MB) ומתאים תקציבי קובץ, כותרת, טנזורים והקשר.
- טוען מרובה-מודלים וריצה וירטואלית (`createMultiLoader` / `createVirtualRuntime`): טעינה מקבילית עם פינוי LRU קפדני לפי שעון מונוטוני, דפדוף וירטואלי עצל, מכסות טוקנים לפי דייר ו-`broadcast`.
- רשת LLM-to-LLM ובינה מלאכותית חיצונית (`createMesh` / `createExternalProvider`): תזמור מספר מודלי NanoJSLLM מקומיים יחד עם ספקים חיצוניים (OpenAI / תואמים, Ollama, Google Gemini, Anthropic Claude או פונקציות מותאמות) באמצעות `pipeline`, `debate`, `ensemble` (עם שופט) ו-`routeSmart` עם Circuit Breaker מובנה.
- עורך מודלים ללא סריקה כפולה (`openEditor`): כספת גיבוי מוחלט בזיכרון + IndexedDB (אימות CRC32 / SHA-256 + Undo/Redo), סטטיסטיקות והיסטוגרמות במעבר יחיד, גיזום משקולות, קוונטיזציה מחדש, הסרת שכבות (עם אינדוקס מחדש אוטומטי), מיזוג Linear/SLERP וייצוא `.gguf` ↔ `.safetensors` במעבר יחיד.
- אבטחה רב-שכבתית ([`SECURITY.md`](../SECURITY.md)):
  - דוחה `.pt` (ZIP) ו-`.pkl` / `.bin` (pickle) לפני הקריאה.
  - חוסם SSRF למטא-דאטה בענן (`169.254.169.254`, `metadata.google.internal`), כתובות IP פרטיות/מקומיות, פרטי התחברות ב-URL וסכמות לא בטוחות (`javascript:`, `data:`, `file:`) עם מגבלת בייטים בסטרימינג (`reader.cancel()`).
  - מנקה רצפי בריחה ANSI CSI/OSC (`termsafe`) וכותב פלט CLI באופן אטומי (`atomicio`).
  - מונע זיהום פרוטוטייפ, מרנדר DOM דרך `textContent` בלבד עם CSP קפדני + `no-referrer`, וכולל CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## יכולות חדשות (ארכיטקטורות GGUF, תאימות Transformers.js/MicroGPT, מתאמי LoRA, אבטחה ומובייל)

- ארכיטקטורות ורב-מודאליות: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, ראייה `mmproj`, אודיו WAV/Mel, 28 פורמטי קוונטיזציה ו-`llama2.c` (`parseLlama2C`).
- ממשקי API מתקדמים: `pipeline()` תואם Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` והחלפת מתאמי LoRA ניידים (`exportLoRA` / `applyLoRA`).
- ביצועים ואבטחה: `pick()` ללא הקצאות, BPE ב-O(N log N), RAG לא מקוון עם אינדקס הפוך, מטמון סמנטי O(1) (`createSemanticCache`), מחסום הזרקות (`createInjectionBarrier`), שרת `nanojsllm serve` מוקשח ו-`nanojsllm pack`.
- מובייל ושמירת הפעלה (30 שפות): זיהוי אוטומטי של נייד/טאבלט/מחשב, כיוון אוטומטי/פעיל/כבוי (`NanoLayout`), שמירת הפעלה לבחירה (`NanoSession`) ו-116 סוויטות בדיקה.
<!-- NANOJSLLM_LATEST_END -->
## התחלה מהירה

### צ'אט תואם OpenAI (Node.js / דפדפן / Edge)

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

### רשת LLM-to-LLM ובינה מלאכותית חיצונית

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // או 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// צינור ממסר: טיוטה מקומית -> סקירה חיצונית
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// גיבוי חכם: עדיפות למקומי, מעבר לענן בכשל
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

## דפי אינטרנט וערכת הטמעה בשורה אחת

כל דפי האינטרנט כוללים ממשק ב-30 שפות עם זיהוי אוטומטי (`i18n.js`) ותמיכה מלאה ב-גרירה ושחרור:

- [`index.html`](../index.html): צ'אט מקומי ראשי, טוען URL/קבצים, בודק טנזורים ומחולל קוד הטמעה.
- [`editor.html`](../editor.html): עורך מודלים עם כספת גיבוי מוחלט (זיכרון + IndexedDB), סטטיסטיקות במעבר יחיד, קוונטיזציה מחדש, הסרת שכבות, מיזוג Linear/SLERP וייצוא `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): טוען מרובה-מודלים, סביבה וירטואלית, מחבר AI חיצוני והרצת Broadcast / Pipeline / דיון AI.
- [`embed.html`](../embed.html) ו-[`embed-kit.js`](../embed-kit.js): ווידג'ט קומפקטי להטמעה וסקריפט בשורה אחת.
- [`examples/browser-demo.html`](../examples/browser-demo.html): דוגמת דפדפן עצמאית ומינימלית.

### הטמעה בשורה אחת (`embed-kit.js`)

```html
<!-- ווידג'ט מוטמע -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- כפתור צף בפינה הימנית התחתונה -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## בדיקות ואימות

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## מקוריות ואימות חתימות

כל 27 קבצי המקור/HTML (47 שכבות) ו-3 המודלים המצורפים (9 שכבות) נושאים סימני מים פסיביים רב-שכבתיים ב-ASCII החתומים ב-Ed25519 (`PROVENANCE.json`).

- יוצרים: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## יוצרים

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## רישיון

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
