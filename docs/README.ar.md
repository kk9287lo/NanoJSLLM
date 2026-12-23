<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

اللغات: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | العربية | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

بيئة تشغيل LLM خالية من الاعتماديات، ومحرر نماذج، وشبكة ربط محلية وخارجية بلغة JavaScript نقية — مقترنة بمحرك متعدد البطاقات الرسومية (Multi-GPU) بلغة Rust نقية خالٍ 100% من Node (`nanojsllm-shell`) وحاسوب ذكاء اصطناعي يعمل مباشرة على العتاد عبر UEFI بدون نظام تشغيل باستخدام `#![no_std]` (`BOOTX64.EFI`).

يعمل في المتصفحات وWebWorkers وNode.js (CJS/ESM) وBun وDeno وCloudflare Workers دون أي حزم تشغيل خارجية ([`sbom.cdx.json`](../sbom.cdx.json))، أو يعمل بشكل مستقل تماماً مع 0 Chrome و0 Node.js و0 حزم Cargo خارجية على Windows وLinux وmacOS وDocker وبرمجيات x86_64 UEFI الثابتة مباشرة على العتاد. يستخدم Pure-JS تسريع WebGPU الاختياري (85 خط أنابيب WGSL يُجمّع عند الطلب)، و42 نواة WASM SIMD128 مضمنة، ومجمع `WorkerPool` متعدد الأنوية بدون أقفال (lock-free)، مع التراجع التلقائي السلس إلى أنوية CPU المقسّمة (tiled).

## القدرات

| المجال | التفاصيل |
| --- | --- |
| المعماريات | اكتشاف تلقائي بنيوي مستقل عن المعمارية لنماذج Transformer والنماذج الهجينة غير المرئية أو المستقبلية (LayerNorm/RMSNorm، وAttn+FFN المتوازي، وDual MoE+Dense FFN، وNoPE لكل طبقة، وMLA ثنائي/ثلاثي الأبعاد مقسّم، وK=V مشترك، وQK/V-Norm، وLayerScale متجهي، وانحيازات linear/FFN/router/head)، إلى جانب دعم أصلي وموثّق لـ DeepSeek-V4.1 (282.85 GB بـ 7 أجزاء MLA+DSA+Engram+1,024 MoE)، وNemoChonk-95B (MQA+Delta-Product+512 MoE)، وMuse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`، ومقسّم الرموز المسبق BPE بنمط `\p{N}{1,3}` لـ `"llama4"`/`"joyai-llm"`، وحارس ميزانية الاستدلال الآمن لـ UTF-8 `ReasoningBudgetGuard`، و`CompositeConstraint` الخالي من الاختناق، وموثّق بسرعة تصل إلى `11.22 tok/s` بوضع `49/52L + Head GPU` Split-Resident على نموذج 13.44 GB `GSQ-RCO-IQ3_S`)، وNVIDIA Nemotron-3.5 (`nemotron_h_moe` و`Bolt-E4B` و`Lightning-30B`) وDFlash / `DFlash-2` المقيم على GPU، وEdama-petit-31B، وLoyal-6GB (`qwen35`)، و`qwen4exp` (Hyper-Connections، وQSA `kpool=4`، وGDN `sigmoid`، وPLE N-Gram)، وانتباه KV الكامن المشترك `INK2LAT2`/`CISA` مع `Ink2RoutingConveyor`، وLlama 2/3/4 وMistral/Ministral-3/Mixtral وPhi-3/4 وQwen 2/2.5/3/3.5/4 وLLM-jp 4.1 Thinking وMiniCPM5 MoE وPLaMo-3 وInkling-2/Loop وGemma 2/3/4 وDeepSeek V2/V3/R1 وLFM2/2.5/3 وGranite 3/4/5 وPrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT) وBitNet b1.58 (`I2_S`) وGPT-2 وBERT وRWKV (في كل من Pure-JS وPure-Rust) |
| التكميم (39 صيغة GGUF) | 39 صيغة تكميم GGUF تشمل `F32` و`F16` و`BF16` و`F8_E4M3` و`F8_E5M2` و`I8` و`Q8_0` و`Q8_1` و`Q4_0` و`Q4_1` و`Q5_0` و`Q5_1` و`Q1_0` و`Q2_0` و`Q2_K` و`Q3_K` و`Q4_K` و`Q5_K` و`Q6_K` و`Q8_K` و`IQ4_NL` و`IQ4_XS` و`IQ3_XXS` و`IQ3_S` و`IQ2_XXS` و`IQ2_XS` و`IQ2_S` و`IQ1_S` و`IQ1_M` و`TQ1_0` و`TQ2_0` و`I2_S` و`PTQ1_0` و`FQ4_G256` و`MXFP4` و`NVFP4` (مع حقول القياس المرافقة `.scale`/`.input_scale`) و`Q2_0_g64` (15 نوع بيانات قابل للتشفير + 9 وصفات دقة مختلطة `QUANT_RECIPES`؛ 21 نوع بيانات `#![no_std]` في UEFI) |
| الصيغ والتخزين | `.gguf` (بما في ذلك البث متعدد الأجزاء `-NNNNN-of-NNNNN` وOPFS) و`.safetensors` وحاويات `.photon` v1 الهرمية و`llama2.c .bin` والرؤية GGUF `mmproj` في Pure-JS وPure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL، ومفكك تشفير PNG/BMP/PPM بدون حزم خارجية)، وصوت WAV/Log-Mel |
| التسريع وذاكرة KV | Pure-JS: 85 خط أنابيب WebGPU WGSL يُجمّع عند الطلب، و42 نواة WASM SIMD128 مضمنة، و`WorkerPool` بدون أقفال؛ Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`، وجميع أنوية شبكات IQ السبع الأصلية لـ PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`، وتفريغ الطبقات الجزئي `Split-Resident` Zero-Sync بين GPU (`0..split_l` + `Head` GPU) وCPU بـ 2-Row AVX2 بما يشمل 2-row AVX2 لـ `IQ3_XXS`/`IQ4_XS`، وحوكمة VRAM الواعية بحجز الذاكرة في Windows WDDM عبر `ullAvailPageFile`، وأنوية Tensor Core INT8 لمعمارية SM86+ عبر `mma.sync.aligned.m16n8k32`، وHardware Tensor Core MMA `m16n8k16`، وتدفق `copy_stream` غير المتزامن، وبنك VRAM لـ MoE مقسّم إلى Permanent/Dynamic بـ 8 فئات `CRF-LRU`، وCross-Layer `Q4O3` Routing Oracle، وCUDA Graph Capture)، وVulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA)، وApple Metal MSL (macOS)، وAVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd؛ وذاكرة `KvCache` على CPU خالية من نفاد الذاكرة (Zero-OOM) تنمو عند الطلب بشرائح 512 رمزاً (`0` بايت على CPU للطبقات المقيمة على GPU)، وذاكرة تخزين KV متدرجة BasinKV بدقة 4.5 بت `NVFP4` مع فهرسة الكتل الباردة `SPHERE_INT4` وشرائح CUDA `NVFP4` الكسولة، إضافة إلى `f16`/`q8`/`k8v4` ولقطات SSD KV بصيغة `NJKV2` |
| واجهات عالية المستوى والتدريب وMCP | `createEngine` و`--serve` المتوافقان مع OpenAI (معالجة دفعية مستمرة Continuous Batching عبر `GET /v1/batch/stats`، ودعم أصلي لـ `tools`/`tool_calls`، ومجموعة فك التشفير التخميني: `NgramModPool` لكل فتحة، و`NgramMapK4V`، و`CodePhaseGate`، و`DFlash-2` بالتفاف ثنائي المراحل ومحدد ثنائي الخطية وحلقة 2304، و`DSparkMarkovHead`، و`SoloSpec` (`3D+2`)، و`ChainedSpecDrafter`، والتحقق الاحتمالي الدقيق، إضافة إلى Gemma-4 `nextn` MTP)، وقياس أداء NVML بدون توقف كل ثانيتين (`/v1/telemetry` و`/betelgeuse/telemetry` ونقطة `POST /v1/telemetry/profile` المصادق عليها)، وخادم وعميل MCP 2025-03-26 (`--mcp-server` و`POST /mcp` و`nanojsllm mcp-server` و`createMcpClient`)، ومدرب QLoRA/DoRA بلغة Pure-Rust (`--train-lora` مع AdamW + RSLoRA + LoRA+ وتصدير PEFT/GGUF)، و`pipeline()` المتوافقة مع Transformers.js، والتدريب من الصفر (`Value` و`createMicroGPT`) |
| محرر النماذج | تصدير أحادي التمريرة وبث لملفات >2 GB بصيغة `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + متعدد الأجزاء)، ونسخ احتياطي في الذاكرة وIndexedDB (CRC32/SHA-256)، والتراجع والإعادة (Undo/Redo)، وإعادة التكميم بـ 15 نوع بيانات + 9 وصفات وimatrix، وتحرير الطبقات و`frankenmerge`، والدمج عبر Linear/SLERP/TIES/DARE/Model Stock/DELLA، واستخراج SVD `extractLoRA`، و`abliterate` و`inspectLoRA` و`diffModels`، وLoRA/DoRA المحمول (`finetuneLoRA` و`exportLoRA` و`applyLoRA` و`mergeLoRAs` و`resizeLoRA`) وتكديس Runtime Multi-LoRA/DoRA الفوري غير المعدِّل للأوزان |
| تعدد النماذج والوسائط الحية | Hybrid RAG دون اتصال (BM25 + Dense + RRF + محمّل المجلدات)، وذاكرة تخزين دلالية O(1) LRU Semantic Cache، وفك التشفير التخميني، ومحمّل متعدد النماذج (Multi-Model Loader)، ومجمع نسخ تكيفي (Adaptive Replica Pool)، ومجلس النماذج (`createModelCouncil`)، والإدخال الصوتي/تسجيل WAV/تحويل النص إلى كلام TTS/كاميرا الويب (`createLiveMedia`) |
| الأمان | رفض ملفات `.pt` / `.pkl` قبل التحليل، وتشفير النماذج بـ AES-256-GCM، وحاجز حماية من 5 طبقات ضد حقن الأوامر وRAG والأدوات (`createInjectionBarrier`)، وصندوق رمل معزول النطاق `runJsSandboxAsync`، وجدار حماية البيانات الشخصية PII (`createPrivacyFirewall`)، وحارس سجل نقاط النهاية لكل مستخدم الآمن ضد الروابط الرمزية `EndpointRegistryGuard`، وجولة تدقيق هجومي متعددة المراحل للفريق الأحمر شملت 91 ثغرة (بما في ذلك حراس محاذاة المؤشرات وNULL لأجهزة CUDA، وSIMD الدفعي المقنّع بـ CPUID، واقتطاع KV القديم في `KvCache::copy_prefix_from`، وجدول `f16Tbl` المستقل في كومة JS عبر `mem.grow`)، ومساحة عمل محصّنة لـ `nanojsllm serve` / MCP / Pure-Rust (حظر الروابط الرمزية وADS وأسماء الأجهزة المحجوزة، وصندوق رمل مقيّد، وحماية loopback ضد SSRF/CRLF، وتحديثات ذرية عبر HTTPS فقط) والتحقق من UEFI بصيغ PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## البدء السريع

### التجربة محلياً بعد الاستنساخ (لا حاجة إلى `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# تشغيل العرض التجريبي لـ Node.js مع نموذج js-nano المدمج
npm run demo

# أو تشغيل خادم محلي ثابت لواجهة الويب (افتح http://localhost:8000/index.html)
npx http-server . -p 8000
# بديل: python -m http.server 8000
# أو افتح NanoJSLLM-all.html مباشرة في المتصفح دون خادم
```

### `pipeline()` (متوافقة مع Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### محادثة متوافقة مع OpenAI مع حاجز الحماية من الحقن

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

### واجهة سطر الأوامر CLI (`bin/nanojsllm.mjs`)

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

## واجهة الويب وحزمة التضمين (Web UI & Embed Kit)

تتضمن جميع الصفحات تعريباً وتوطيناً كاملاً بـ 30 لغة (449 مفتاحاً x 30 لغة في `i18n.js` بدون تراجع للغة احتياطية)، وإبقاء الصفحة نشطة دون إلغاء تحميل (`NanoKeepAlive`)، وتخطيطاً متجاوباً للهاتف/الجهاز اللوحي/سطح المكتب (`NanoLayout`)، وحفظاً اختيارياً للجلسة (`NanoSession`)، وتحميلاً بالسحب والإفلات لملفات multi-shard وDFlash وVision وLoRA.

- [`index.html`](../index.html): مساحة عمل كاملة مع وضعي المحادثة ووكيل البرمجة المستقل (Code Agent)، وشريط قياس فوري للأداء (tok/s، وTPM، وETA، واستهلاك GPU، ومؤشر السياق)، ومحمّل multi-shard/DFlash/Vision mmproj، وRAG للمجلدات، ووسائط الصوت/الكاميرا، وفاحص الموتّرات (tensor inspector)، ومولّد شفرة التضمين.
- [`chat.html`](../chat.html): واجهة محادثة مبسّطة فقط دون لوحات Code/Agent (مجمّعة أيضاً كملف واحد يعمل دون اتصال `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): محرر نماذج أحادي التمريرة مع النسخ الاحتياطي، والإحصائيات، وإعادة التكميم، وإزالة الطبقات، والدمج، والضبط الدقيق عبر LoRA/DoRA.
- [`multi.html`](../multi.html): ترحيل افتراضي متعدد النماذج (virtual paging)، وموصّلات ذكاء اصطناعي خارجية، وأنماط Broadcast / Pipeline / Debate، ومجلس النماذج (Model Council).
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): أداة مدمجة مصغّرة وسكربت تحميل من سطر واحد.
- [`examples/browser-demo.html`](../examples/browser-demo.html): مثال متصفح مستقل ومصغّر.

## الاستيراد كملف واحد أو كوحدات منفصلة

استورد الحزمة أحادية الملف (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) أو المسارات الفرعية الفردية (`nanojsllm/parser`، و`nanojsllm/quant`، و`nanojsllm/engine`، و`nanojsllm/editor`، و`nanojsllm/mesh`).

```bash
npm run build
```

## Pure-Rust الأصلي بدون Node وUEFI مباشرة على العتاد (`nanojsllm-shell` / `BOOTX64.EFI`)

شغّل محرك متصفح سطح المكتب الكامل ذي 7 علامات تبويب، وواجهة سطر أوامر الاستدلال، وخادم OpenAI، وخادم MCP 2025-03-26، ومدرب QLoRA/DoRA، وشبكة RAG/Workspace/Editor/Council المحلية، وباني صور نظام تشغيل UEFI المباشر على العتاد `#![no_std]` (`BOOTX64.EFI`، بحجم `700 KB` على Linux / `901 KB` على Windows PE32+ مع 21 نوع بيانات `#![no_std]`، ومحرك PCIe GPU شامل متعدد المورّدين مباشر على العتاد، ولوحة مفاتيح موحّدة `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`، وفأرة/لمس `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse، وتعداد حي عبر `EFI_USB_IO_PROTOCOL` + إعادة فحص التوصيل السريع لـ USB بعد الإقلاع) مع 0 Node.js و0 Chrome و0 حزم Cargo خارجية (تم التحقق منه على Windows وDocker Linux x86_64 مع غياب `node` وإقلاع فعلي لبرمجيات UEFI على QEMU/OVMF مع GPU مزدوج وxHCI USB/PS2 — راجع [`shell/README.md`](../shell/README.md) و[`uefi/README.ar.md`](uefi/README.ar.md) للاطلاع على الأدلة الكاملة للإقلاع عبر USB وQEMU وDocker وأوامر Ring-0):

```bash
./nanojsllm-shell                                         # واجهة Win32 GUI / Unix TUI بـ 7 تبويبات و30 لغة (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # التحقق من 7 تبويبات، و30 لغة، وchrome_procs=0، وnode_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # ترجمة BOOTX64.EFI بـ Pure-Rust + صورة ESP GPT/FAT32 موثّقة (0 Node)
./nanojsllm-shell --rebuild                               # مجمّع Pure-Rust من src/*.js إلى nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## الاختبارات ومعايير الأداء

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 اختباراً بـ Pure-Rust (101 lib + 11 bin + 1 doc، و0 تحذيرات مع RUSTFLAGS="-D warnings"، و0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 اختباراً #![no_std] bare-metal UEFI (21 نوع بيانات #![no_std]، 0 تحذيرات)
npm test                                     # 129 حزمة اختبار JS + فحص ثابت لـ 126 تصديراً + 85 خط أنابيب WGSL عند الطلب + اختبارات MCP
npm run test:diff                            # اختبار التفاضل الثلاثي لـ Golden Logits عبر بيئات التشغيل (js_vs_rust=3.13e-6، js_vs_uefi=4.53e-6، rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # فحص ثابت لروابط CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # تقييم جودة ثنائي اللغة JP/EN
npm run bench                                # سرعة الاستدلال ودقة التكميم
npm run demo                                 # عرض Node.js التجريبي الاختياري
npm run verify:watermark                     # التحقق من العلامات المائية Ed25519 لـ 29 ملفاً (53 طبقة)
```

معدل نقل CPU المرجعي على النماذج المدمجة (`goldenMaxErr = 0`):

| النموذج | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust الأصلي (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms تحميل، 8 MB إجمالي RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## المصدر والتحقق (Provenance)

تحمل جميع ملفات المصدر وHTML البالغ عددها 29 ملفاً (53 طبقة) والنماذج المدمجة الـ 3 (9 طبقات) علامات مائية سلبية بصيغة ASCII Ed25519 (`PROVENANCE.json`):

- الإصدار: `v2.0.0` (`2026-12-23`، راجع [`RELEASE_NOTES.md`](../RELEASE_NOTES.md) و[`CHANGELOG.md`](../CHANGELOG.md) و[`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- المؤلف: `kk9287lo` (المعروف أيضاً بـ `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- المفتاح العام Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## الدعم

إذا كان NanoJSLLM مفيداً لك، يمكنك دعم التطوير المستمر على Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## الترخيص

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
