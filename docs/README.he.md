<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

שפות: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | עברית | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

סביבת ריצה ל-LLM, עורך מודלים ורשת mesh מקומית/חיצונית ב-JavaScript טהור ללא תלויות — בשילוב מנוע מרובה-GPU ב-Rust טהור ללא Node ב-100% (`nanojsllm-shell`) ומחשב בינה מלאכותית bare-metal ב-UEFI מסוג `#![no_std]` ללא מערכת הפעלה (`BOOTX64.EFI`).

רץ בדפדפנים, WebWorkers, Node.js (CJS/ESM), Bun, Deno ו-Cloudflare Workers ללא חבילות ריצה חיצוניות ([`sbom.cdx.json`](../sbom.cdx.json)), או באופן עצמאי לחלוטין עם 0 Chrome, 0 Node.js ו-0 Cargo crates חיצוניים על Windows, Linux, macOS, Docker וקושחת x86_64 UEFI bare-metal. גרסת Pure-JS משתמשת בהאצת WebGPU אופציונלית (85 צינורות WGSL בהידור עצל), 42 גרעיני WASM SIMD128 מוטמעים ו-`WorkerPool` מרובה-ליבות ללא נעילות (lock-free), עם חזרה חלקה ואוטומטית לגרעיני CPU מרוצפים (tiled).

## יכולות

| תחום | פרטים |
| --- | --- |
| ארכיטקטורות | גילוי מבני אוטומטי שאינו תלוי ארכיטקטורה עבור מודלי Transformer והיברידיים חדשים/עתידיים (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE לכל שכבה, MLA מפוצל 2D/3D, K=V קשורים, QK/V-Norm, LayerScale וקטורי, הטיות linear/FFN/router/head), בנוסף לתמיכה מקורית ב-`qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), Muse-Glimmer ATEM (`--reasoning off` + שומר תקציב הנמקה בטוח ל-UTF-8 `ReasoningBudgetGuard`), קשב לטנטי משותף ל-KV מסוג `INK2LAT2`/`CISA` + `Ink2RoutingConveyor` ותמיכה מאומתת ב-NVIDIA Nemotron-3.5 (`nemotron_h_moe`) ו-DFlash (`dflash`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (גם ב-Pure-JS וגם ב-Pure-Rust) |
| קוונטיזציה (39 פורמטי GGUF) | 39 פורמטי קוונטיזציה של GGUF כולל `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (עם שדות נלווים `.scale`/`.input_scale`) ו-`Q2_0_g64` (15 טיפוסי קידוד + 9 מתכוני דיוק מעורב `QUANT_RECIPES`; 21 טיפוסי `#![no_std]` ב-UEFI) |
| פורמטים ואחסון | `.gguf` (כולל הזרמה מרובת-חלקים `-NNNNN-of-NNNNN` ו-OPFS), `.safetensors`, מכולות היררכיות `.photon` v1, `llama2.c .bin`, ראייה ממוחשבת GGUF `mmproj` ב-Pure-JS וב-Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, מפענח PNG/BMP/PPM ללא crates), אודיו WAV/Log-Mel |
| האצה ו-KV | Pure-JS: 85 צינורות WebGPU WGSL בהידור עצל, 42 גרעיני WASM SIMD128 מוטמעים, `WorkerPool` ללא נעילות; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, ליבות CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, חומרת Tensor Core MMA `m16n8k16`, זרם `copy_stream` אסינכרוני, בנק VRAM ל-MoE מפוצל Permanent/Dynamic ב-8 מחלקות `CRF-LRU`, אורקל ניתוב בין-שכבתי Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; מטמון KV מדורג BasinKV 4.5-bit `NVFP4` + אינדוקס בלוקים קרים `SPHERE_INT4` + לוחות עצלים CUDA `NVFP4`, וכן מטמון KV מסוג `f16`/`q8`/`k8v4` ותמונות מצב KV ב-SSD מסוג `NJKV2` |
| ממשקי API ברמה גבוהה, אימון ו-MCP | `createEngine` ו-`--serve` תואמי OpenAI (Continuous Batching `GET /v1/batch/stats`, תמיכה מקורית ב-`tools`/`tool_calls`, חבילת פענוח ספקולטיבי: `NgramModPool` לכל חריץ, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` עם קונבולוציה דו-שלבית + בורר דו-ליניארי + טבעת 2304, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, אימות הסתברותי מדויק ו-Gemma-4 `nextn` MTP), טלמטריית NVML ללא השהיה כל 2 שניות (`/v1/telemetry`, `/betelgeuse/telemetry`, נקודת קצה מאומתת `POST /v1/telemetry/profile`), שרת ולקוח MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), מאמן QLoRA/DoRA ב-Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + ייצוא PEFT/GGUF), `pipeline()` תואם Transformers.js, אימון מאפס (`Value`, `createMicroGPT`) |
| עורך מודלים | ייצוא `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + מפוצל לחלקים) במעבר יחיד ובהזרמה מעל 2 GB, גיבוי בזיכרון וב-IndexedDB (CRC32/SHA-256), ביטול/ביצוע מחדש (Undo/Redo), קוונטיזציה מחדש ל-15 טיפוסים + 9 מתכונים ו-imatrix, עריכת שכבות ו-`frankenmerge`, מיזוג Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA נייד (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) וערמה דינמית בזמן ריצה של Multi-LoRA/DoRA ללא שינוי המודל |
| ריבוי מודלים ומדיה חיה | RAG היברידי לא מקוון (BM25 + Dense + RRF + טוען תיקיות), מטמון סמנטי LRU בזמן O(1), Speculative Decoding, טוען מרובה-מודלים, Adaptive Replica Pool, Model Council (`createModelCouncil`), קלט קולי/הקלטת WAV/TTS/מצלמת רשת (`createLiveMedia`) |
| אבטחה | דחיית `.pt` / `.pkl` לפני הפענוח, הצפנת מודלים AES-256-GCM, מחסום 5 שכבות נגד הזרקות prompt/RAG/tool (`createInjectionBarrier`), הרצה מבודדת realm ב-`runJsSandboxAsync`, חומת אש למידע אישי PII (`createPrivacyFirewall`), שומר רישום נקודות קצה לכל משתמש בטוח נגד קישורים סמליים `EndpointRegistryGuard`, סבב הקשחה אדברסריאלי של צוות אדום ל-56 באגים, סביבת עבודה מוקשחת עבור `nanojsllm serve` / MCP / Pure-Rust (חסימת קישורים סמליים, ADS והתקנים שמורים, ארגז חול תחום, הגנת loopback SSRF/CRLF, עדכונים אטומיים ב-HTTPS בלבד) ואימות UEFI מסוג PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## התחלה מהירה

### התנסות מקומית לאחר שיבוט (ללא צורך ב-`npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# הרצת הדגמת Node.js עם מודל js-nano המובנה
npm run demo

# או הפעלת שרת סטטי מקומי עבור ממשק הווב (פתחו http://localhost:8000/index.html)
npx http-server . -p 8000
# חלופה: python -m http.server 8000
# או פתחו את NanoJSLLM-all.html ישירות בדפדפן ללא שרת
```

### `pipeline()` (תואם Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### צ'אט תואם OpenAI עם מחסום הזרקה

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

### ממשק שורת פקודה CLI (`bin/nanojsllm.mjs`)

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

## ממשק ווב וערכת הטמעה (Web UI & Embed Kit)

כל הדפים כוללים לוקליזציה מלאה ל-30 שפות (449 מפתחות x 30 שפות ב-`i18n.js`, ללא fallback), שמירה על הדף פעיל ללא פריקה (`NanoKeepAlive`), פריסה רספונסיבית לטלפון/טאבלט/מחשב (`NanoLayout`), התמדת סשן אופציונלית (`NanoSession`), וטעינה בגרירה ושחרור עבור multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): סביבת עבודה מלאה עם מצבי Chat ו-Autonomous Code Agent, סרגל טלמטריה חי (tok/s, TPM, ETA, ניצול GPU, מד הקשר), טוען multi-shard/DFlash/Vision mmproj, RAG תיקיות, מדיית קול/מצלמה, מפקח טנזורים ומחולל קוד הטמעה.
- [`chat.html`](../chat.html): ממשק צ'אט ממוקד בלבד ללא לוחות Code/Agent (ארוז גם כקובץ יחיד לא מקוון `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): עורך מודלים במעבר יחיד עם גיבויים, סטטיסטיקות, קוונטיזציה מחדש, הסרת שכבות, מיזוג וכוונון עדין LoRA/DoRA.
- [`multi.html`](../multi.html): דפדוף וירטואלי מרובה-מודלים, מחברי AI חיצוניים, Broadcast / Pipeline / Debate ו-Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): ווידג'ט הטמעה קומפקטי וסקריפט טעינה בשורה אחת.
- [`examples/browser-demo.html`](../examples/browser-demo.html): דוגמת דפדפן עצמאית מינימלית.

## ייבוא קובץ יחיד או מודולרי

ייבאו את חבילת הקובץ היחיד (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) או תת-נתיבים נפרדים (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## הרצה מקומית Pure-Rust ללא Node ו-Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

הריצו את כל מנוע הדפדפן השולחני בעל 7 הכרטיסיות, ממשק שורת הפקודה להסקה, שרת OpenAI, שרת MCP 2025-03-26, מאמן QLoRA/DoRA, רשת RAG/Workspace/Editor/Council המקומית ובונה תמונת מערכת ההפעלה `#![no_std]` bare-metal UEFI (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 טיפוסי `#![no_std]`, מנוע PCIe GPU אוניברסלי bare-metal מרובה יצרנים, מקלדת מאוחדת `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, עכבר/מגע `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse ומיפוי חי `EFI_USB_IO_PROTOCOL` + סריקת USB hot-plug חוזרת לאחר האתחול) עם 0 Node.js, 0 Chrome ו-0 Cargo crates חיצוניים (מאומת על Windows, Linux x86_64 Docker ללא `node`, ואתחול חי בקושחת QEMU/OVMF UEFI עם dual-GPU + xHCI USB/PS2 — ראו [`shell/README.md`](../shell/README.md) ו-[`uefi/README.he.md`](uefi/README.he.md) למדריכי אתחול מלאים ב-USB/QEMU/Docker ופקודות Ring-0):

```bash
./nanojsllm-shell                                         # ממשק Win32 GUI / Unix TUI עם 7 כרטיסיות ו-30 שפות (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # אימות 7 כרטיסיות, 30 שפות, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # הידור Pure-Rust ל-BOOTX64.EFI + תמונת GPT/FAT32 ESP מאומתת (0 Node)
./nanojsllm-shell --rebuild                               # אורז Pure-Rust עבור src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## בדיקות ומדדי ביצועים

```bash
cargo test --manifest-path shell/Cargo.toml  # 109 בדיקות Pure-Rust (97 lib + 11 bin + 1 doc, 0 אזהרות עם RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 12 בדיקות #![no_std] bare-metal UEFI (21 טיפוסי #![no_std], 0 אזהרות)
npm test                                     # 129 חבילות בדיקות JS + 126 ייצואים סטטיים + 85 צינורות WGSL בהידור עצל + בדיקות MCP
npm run test:diff                            # בדיקה דיפרנציאלית תלת-שכבתית של Golden Logits בין סביבות ריצה (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # בדיקת קישורים סטטית עבור CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # הערכת איכות דו-לשונית JP/EN
npm run bench                                # מהירות הסקה ודיוק קוונטיזציה
npm run demo                                 # הדגמת Node.js אופציונלית
npm run verify:watermark                     # אימות סימני מים Ed25519 עבור 29 קבצים (53 שכבות)
```

תפוקת CPU ייחוס על המודלים המובנים (`goldenMaxErr = 0`):

| מודל | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | טעינה 293.3 ms, סך 8 MB RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## מקוריות (Provenance)

כל 29 קובצי המקור/HTML (53 שכבות) ו-3 המודלים המובנים (9 שכבות) נושאים סימני מים פסיביים של ASCII Ed25519 (`PROVENANCE.json`):

- גרסה: `v2.0.0` (`2026-12-22`, ראו [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) ו-[`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- מחבר: `kk9287lo` (הידוע גם כ-`Phoenix_APT`)
- Build ID: `a650428bdcc04aa44b93be76df2b7ccd`
- מפתח ציבורי Ed25519: `1c658d7c9ecc62ed248903ce8c2c10cf2fd7444d4a50567a93ed46db3c0bf5a5`

## תמיכה

אם NanoJSLLM מועיל לכם, תוכלו לתמוך בהמשך הפיתוח ב-Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## רישיון

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
