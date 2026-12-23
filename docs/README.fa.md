<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

زبان‌ها: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | فارسی | [Română](README.ro.md) | [Magyar](README.hu.md)

محیط اجرای LLM، ویرایشگر مدل و شبکه مش محلی/خارجی با جاوااسکریپت خالص و بدون هیچ وابستگی — همراه با موتور چند-GPU صددرصد بدون Node با Rust خالص (`nanojsllm-shell`) و رایانه هوش مصنوعی bare-metal بدون سیستم‌عامل UEFI از نوع `#![no_std]` (`BOOTX64.EFI`).

در مرورگرها، WebWorkerها، Node.js (CJS/ESM)، Bun، Deno و Cloudflare Workers بدون بسته اجرایی خارجی ([`sbom.cdx.json`](../sbom.cdx.json)) یا به‌صورت کاملاً مستقل با 0 Chrome، 0 Node.js و 0 Cargo crate خارجی روی Windows، Linux، macOS، Docker و میان‌افزار x86_64 UEFI bare-metal اجرا می‌شود. نسخه Pure-JS از شتاب‌دهی اختیاری WebGPU (85 خط لوله WGSL با کامپایل تنبل)، 42 هسته درون‌خطی WASM SIMD128 و `WorkerPool` چند‌هسته‌ای بدون قفل (lock-free) بهره می‌برد و در صورت نیاز به‌صورت خودکار و روان به هسته‌های CPU کاشی‌بندی‌شده (tiled) بازمی‌گردد.

## قابلیت‌ها

| حوزه | جزئیات |
| --- | --- |
| معماری‌ها | کشف خودکار ساختاری مستقل از معماری برای Transformerها و مدل‌های ترکیبی جدید/آینده (LayerNorm/RMSNorm، Parallel Attn+FFN، Dual MoE+Dense FFN، NoPE به‌ازای هر لایه، MLA تفکیک‌شده 2D/3D، K=V مشترک، QK/V-Norm، LayerScale برداری، بایاس‌های linear/FFN/router/head)، به همراه پشتیبانی تاییدشده از DeepSeek-V4.1 (282.85 GB هفت‌تکه MLA+DSA+Engram+1,024 MoE)، NemoChonk-95B (MQA+Delta-Product+512 MoE)، Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + پیش‌توکنایزر BPE مدل `"llama4"`/`"joyai-llm"` با الگوی `\p{N}{1,3}` + محافظ بودجه استدلال ایمن برای UTF-8 `ReasoningBudgetGuard` + قید بدون بن‌بست `CompositeConstraint`، تاییدشده تا سرعت `11.22 tok/s` در حالت Split-Resident با `49/52L + Head GPU` روی مدل 13.44 GB `GSQ-RCO-IQ3_S`)، NVIDIA Nemotron-3.5 (`nemotron_h_moe`، `Bolt-E4B`، `Lightning-30B`) و `DFlash` / `DFlash-2` مقیم در GPU، Edama-petit-31B، Loyal-6GB (`qwen35`)، Llama 2/3/4، Mistral/Ministral-3/Mixtral، Phi-3/4، Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections، QSA `kpool=4` Lightning Indexer، گیت GDN `sigmoid`، PLE N-Gram Hash، `prism.hadamard` v2)، LLM-jp 4.1 Thinking، MiniCPM5 MoE، PLaMo-3، Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`)، Gemma 2/3/4، DeepSeek V2/V3/R1، LFM2/2.5/3، Granite 3/4/5، PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT)، BitNet b1.58 (`I2_S`)، GPT-2، BERT، RWKV (هم در Pure-JS و هم در Pure-Rust) |
| کوانتیزاسیون (39 فرمت GGUF) | 39 فرمت کوانتیزاسیون GGUF شامل `F32`، `F16`، `BF16`، `F8_E4M3`، `F8_E5M2`، `I8`، `Q8_0`، `Q8_1`، `Q4_0`، `Q4_1`، `Q5_0`، `Q5_1`، `Q1_0`، `Q2_0`، `Q2_K`، `Q3_K`، `Q4_K`، `Q5_K`، `Q6_K`، `Q8_K`، `IQ4_NL`، `IQ4_XS`، `IQ3_XXS`، `IQ3_S`، `IQ2_XXS`، `IQ2_XS`، `IQ2_S`، `IQ1_S`، `IQ1_M`، `TQ1_0`، `TQ2_0`، `I2_S`، `PTQ1_0`، `FQ4_G256`، `MXFP4`، `NVFP4` (با مقیاس‌های همراه `.scale`/`.input_scale`) و `Q2_0_g64` (15 نوع قابل رمزگذاری + 9 دستورالعمل دقت ترکیبی `QUANT_RECIPES`؛ 21 نوع `#![no_std]` در UEFI) |
| فرمت‌ها و ذخیره‌سازی | `.gguf` (شامل جریان چندتکه‌ای `-NNNNN-of-NNNNN` و OPFS)، `.safetensors`، کانتینرهای سلسله‌مراتبی `.photon` v1، `llama2.c .bin`، بینایی GGUF `mmproj` در Pure-JS و Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL، رمزگشای PNG/BMP/PPM بدون crate)، صدای WAV/Log-Mel |
| شتاب‌دهی و KV | Pure-JS: 85 خط لوله WebGPU WGSL با کامپایل تنبل، 42 هسته درون‌خطی WASM SIMD128، `WorkerPool` بدون قفل؛ Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`، هر 7 هسته بومی شبکه IQ در CUDA PTX 7.0 شامل `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`، اجرای لایه‌های جزئی `Split-Resident` Zero-Sync GPU + تخلیه بار دو‌سطری AVX2 CPU برای `0..split_l` + `Head` GPU شامل AVX2 دو‌سطری `IQ3_XXS`/`IQ4_XS`، مدیریت VRAM آگاه از حافظه تعهدشده Windows WDDM `ullAvailPageFile`، هسته تانسوری INT8 برای CUDA SM86+ با `mma.sync.aligned.m16n8k32`، سخت‌افزار Tensor Core MMA `m16n8k16`، جریان ناهمزمان `copy_stream`، بانک VRAM تفکیک‌شده Permanent/Dynamic برای MoE با 8 کلاس `CRF-LRU`، اوراکل مسیریابی بین‌لایه‌ای Cross-Layer `Q4O3` Routing Oracle، CUDA Graph Capture)، Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA)، Apple Metal MSL (macOS)، AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd؛ کش CPU بدون خطای کمبود حافظه (Zero-OOM) و تنبل `KvCache` با رشد اسلب 512 توکنی (`0` بایت حافظه CPU روی لایه‌های مقیم در GPU) + کش KV لایه‌بندی‌شده 4.5 بیتی BasinKV `NVFP4` + نمایه‌سازی بلوک سرد `SPHERE_INT4` + اسلب‌های تنبل CUDA `NVFP4`، همراه با کش KV از نوع `f16`/`q8`/`k8v4` و اسنپ‌شات‌های KV روی SSD با فرمت `NJKV2` |
| APIهای سطح بالا، آموزش و MCP | `createEngine` و `--serve` سازگار با OpenAI (دسته‌بندی پیوسته `GET /v1/batch/stats`، پشتیبانی بومی از `tools`/`tool_calls`، مجموعه رمزگشایی حدسی: `NgramModPool` به‌ازای هر اسلات، `NgramMapK4V`، `CodePhaseGate`، `DFlash-2` با کانولوشن دو‌مرحله‌ای + انتخابگر دوخطی + حلقه 2304، `DSparkMarkovHead`، `SoloSpec` (`3D+2`)، `ChainedSpecDrafter`، راستی‌آزمایی احتمالاتی دقیق و Gemma-4 `nextn` MTP)، تله‌متری بدون توقف 2 ثانیه‌ای NVML (`/v1/telemetry`، `/betelgeuse/telemetry`، نقطه پایانی احراز هویت‌شده `POST /v1/telemetry/profile`)، سرور و کلاینت MCP 2025-03-26 (`--mcp-server`، `POST /mcp`، `nanojsllm mcp-server`، `createMcpClient`)، آموزش‌دهنده QLoRA/DoRA با Pure-Rust (`--train-lora`، AdamW + RSLoRA + LoRA+ + خروجی PEFT/GGUF)، `pipeline()` سازگار با Transformers.js، آموزش از صفر (`Value`، `createMicroGPT`) |
| ویرایشگر مدل | خروجی `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + تکه‌بندی‌شده) تک‌گذره و جریانی بیش از 2 GB، پشتیبان‌گیری در حافظه و IndexedDB (CRC32/SHA-256)، واگرد/انجام مجدد (Undo/Redo)، بازکوانتیزاسیون 15 نوع + 9 دستورالعمل و imatrix، ویرایش لایه‌ها و `frankenmerge`، ادغام Linear/SLERP/TIES/DARE/Model Stock/DELLA، SVD `extractLoRA`، `abliterate`، `inspectLoRA`، `diffModels`، LoRA/DoRA قابل حمل (`finetuneLoRA`، `exportLoRA`، `applyLoRA`، `mergeLoRAs`، `resizeLoRA`) و پشته‌سازی پویا در زمان اجرا برای Multi-LoRA/DoRA بدون تغییر مدل پایه |
| چندمدلی و رسانه زنده | RAG ترکیبی آفلاین (BM25 + Dense + RRF + بارگذار پوشه)، کش معنایی LRU با پیچیدگی O(1)، Speculative Decoding، بارگذار چندمدلی، Adaptive Replica Pool، Model Council (`createModelCouncil`)، ورودی صوتی/ضبط WAV/TTS/وب‌کم (`createLiveMedia`) |
| امنیت | رد فایل‌های `.pt` / `.pkl` پیش از تحلیل، رمزنگاری مدل AES-256-GCM، سد 5 لایه در برابر تزریق prompt/RAG/tool (`createInjectionBarrier`)، اجرای ایزوله realm در `runJsSandboxAsync`، دیواره آتش حریم خصوصی PII (`createPrivacyFirewall`)، محافظ رجیستری نقطه پایانی ایمن در برابر symlink برای هر کاربر `EndpointRegistryGuard`، ممیزی خصمانه چندمرحله‌ای تیم قرمز با رفع 91 باگ (شامل محافظ‌های ترازبندی/NULL اشاره‌گر دستگاه CUDA، SIMD دسته‌ای ماسک‌شده با CPUID، برش داده‌های قدیمی KV در `KvCache::copy_prefix_from` و جدول مستقل `f16Tbl` در هیپ JS هنگام `mem.grow`)، فضای کاری مقاوم‌سازی‌شده برای `nanojsllm serve` / MCP / Pure-Rust (مسدودسازی symlink، ADS و دستگاه‌های رزروشده، سندباکس محدود، محافظ loopback SSRF/CRLF، به‌روزرسانی‌های اتمی صرفاً روی HTTPS) و راستی‌آزمایی UEFI از نوع PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## شروع سریع

### آزمایش محلی پس از کلون کردن (بدون نیاز به `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# اجرای دموی Node.js با مدل همراه js-nano
npm run demo

# یا راه‌اندازی سرور استاتیک محلی برای رابط وب (باز کردن http://localhost:8000/index.html)
npx http-server . -p 8000
# روش جایگزین: python -m http.server 8000
# یا باز کردن مستقیم NanoJSLLM-all.html در مرورگر بدون سرور
```

### `pipeline()` (سازگار با Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### گفت‌وگوی سازگار با OpenAI همراه با سد تزریق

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

### خط فرمان CLI (`bin/nanojsllm.mjs`)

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

## رابط وب و کیت جاسازی (Web UI & Embed Kit)

همه صفحات شامل بومی‌سازی کامل برای 30 زبان (449 کلید x 30 زبان در `i18n.js`، بدون fallback)، زنده نگه‌داشتن صفحه بدون تخلیه (`NanoKeepAlive`)، چیدمان واکنش‌گرا برای موبایل/تبلت/دسکتاپ (`NanoLayout`)، ذخیره اختیاری نشست (`NanoSession`) و بارگذاری با کشیدن و رها کردن برای multi-shard/DFlash/Vision/LoRA هستند.

- [`index.html`](../index.html): فضای کاری کامل با حالت‌های Chat و Autonomous Code Agent، نوار تله‌متری زنده (tok/s، TPM، ETA، مصرف GPU، نشانگر زمینه)، بارگذار multi-shard/DFlash/Vision mmproj، RAG پوشه‌ای، رسانه صدا/دوربین، بازرس تنسور و مولد کد جاسازی.
- [`chat.html`](../chat.html): رابط کاربری ساده و اختصاصی برای گفت‌وگو بدون پنل‌های Code/Agent (همچنین به‌صورت فایل آفلاین تک‌فایلی `NanoJSLLM-chat.html` بسته‌بندی شده است).
- [`editor.html`](../editor.html): ویرایشگر مدل تک‌گذره با پشتیبان‌گیری، آمار، بازکوانتیزاسیون، حذف لایه، ادغام و تنظیم دقیق LoRA/DoRA.
- [`multi.html`](../multi.html): صفحه‌بندی مجازی چندمدلی، اتصال‌دهنده‌های هوش مصنوعی خارجی، Broadcast / Pipeline / Debate و Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): ویجت فشرده قابل جاسازی و اسکریپت بارگذار تک‌خطی.
- [`examples/browser-demo.html`](../examples/browser-demo.html): نمونه مستقل و حداقلی برای مرورگر.

## ایمپورت تک‌فایلی یا ماژولار

بسته تک‌فایلی (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) یا زیرمسیرهای مجزا (`nanojsllm/parser`، `nanojsllm/quant`، `nanojsllm/engine`، `nanojsllm/editor`، `nanojsllm/mesh`) را ایمپورت کنید.

```bash
npm run build
```

## اجرای بومی Pure-Rust بدون Node و Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

کل موتور مرورگر دسکتاپ 7 زبانه‌ای، خط فرمان استنتاج، سرور OpenAI، سرور MCP 2025-03-26، آموزش‌دهنده QLoRA/DoRA، مش محلی RAG/Workspace/Editor/Council و سازنده ایمیج سیستم‌عامل `#![no_std]` bare-metal UEFI (`BOOTX64.EFI`، `700 KB` لینوکس / `901 KB` ویندوز PE32+، 21 نوع `#![no_std]`، موتور همگانی bare-metal PCIe GPU چندفروشنده، صفحه‌کلید یکپارچه `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`، ماوس/لمس `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse و شمارش زنده `EFI_USB_IO_PROTOCOL` + اسکن مجدد USB hot-plug پس از بوت) را با 0 Node.js، 0 Chrome و 0 Cargo crate خارجی اجرا کنید (آزموده‌شده روی Windows، Linux x86_64 Docker بدون `node` و بوت زنده روی میان‌افزار dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI — برای راهنمای کامل بوت USB/QEMU/Docker و دستورهای Ring-0، فایل‌های [`shell/README.md`](../shell/README.md) و [`uefi/README.fa.md`](uefi/README.fa.md) را ببینید):

```bash
./nanojsllm-shell                                         # رابط Win32 GUI / Unix TUI با 7 زبانه و 30 زبان (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # بررسی 7 زبانه، 30 زبان، chrome_procs=0، node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # کامپایل Pure-Rust برای BOOTX64.EFI + ایمیج تاییدشده GPT/FAT32 ESP (0 Node)
./nanojsllm-shell --rebuild                               # باندلر Pure-Rust برای src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## آزمون‌ها و محک‌ها

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 آزمون Pure-Rust (101 lib + 11 bin + 1 doc، 0 هشدار با RUSTFLAGS="-D warnings"، 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 آزمون #![no_std] bare-metal UEFI (21 نوع #![no_std]، 0 هشدار)
npm test                                     # 129 مجموعه آزمون JS + 126 خروجی استاتیک + 85 خط لوله WGSL با کامپایل تنبل + آزمون‌های MCP
npm run test:diff                            # آزمون تفاضلی 3 لایه Golden Logits در محیط‌های اجرا (js_vs_rust=3.13e-6، js_vs_uefi=4.53e-6، rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # بررسی استاتیک اتصالات CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # ارزیابی کیفیت دوزبانه JP/EN
npm run bench                                # سرعت استنتاج و دقت کوانتیزاسیون
npm run demo                                 # دموی اختیاری Node.js
npm run verify:watermark                     # راستی‌آزمایی واترمارک Ed25519 برای 29 فایل (53 لایه)
```

توان عملیاتی مرجع CPU روی مدل‌های همراه (`goldenMaxErr = 0`):

| مدل | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`، 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`، OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker، 10.1 MB RSS) | بارگذاری 293.3 ms، کل 8 MB RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## اصالت (Provenance)

هر 29 فایل منبع/HTML (53 لایه) و 3 مدل همراه (9 لایه) دارای واترمارک غیرفعال ASCII Ed25519 هستند (`PROVENANCE.json`):

- نسخه: `v2.0.0` (`2026-12-23`، ببینید [`RELEASE_NOTES.md`](../RELEASE_NOTES.md)، [`CHANGELOG.md`](../CHANGELOG.md) و [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- نویسنده: `kk9287lo` (معروف به `Phoenix_APT`)
- شناسه ساخت (Build ID): `86369598481b55a14c43f55a78fed8cf`
- کلید عمومی Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## حمایت

اگر NanoJSLLM برایتان مفید است، می‌توانید از ادامه توسعه آن در Ko-fi حمایت کنید: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## مجوز

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
