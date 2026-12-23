<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

ภาษา: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | ไทย | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

รันไทม์ LLM ด้วย JavaScript ล้วนไร้ไลบรารีภายนอก เครื่องมือแก้ไขโมเดล และเมชเชื่อมต่อภายใน/ภายนอก — จับคู่กับเอนจินหลาย GPU แบบ Pure-Rust 100% Zero-Node (`nanojsllm-shell`) และคอมพิวเตอร์ AI บน UEFI bare-metal ไร้ระบบปฏิบัติการแบบ `#![no_std]` (`BOOTX64.EFI`)

ทำงานได้บนเบราว์เซอร์, WebWorker, Node.js (CJS/ESM), Bun, Deno และ Cloudflare Workers โดยไม่ต้องใช้แพ็กเกจรันไทม์ภายนอก ([`sbom.cdx.json`](../sbom.cdx.json)) หรือทำงานแบบสแตนด์อโลนเต็มรูปแบบด้วย 0 Chrome, 0 Node.js และ 0 Cargo crate ภายนอก บน Windows, Linux, macOS, Docker และเฟิร์มแวร์ UEFI x86_64 bare-metal โดย Pure-JS รองรับการเร่งความเร็ว WebGPU เสริม (85 ไปป์ไลน์ WGSL แบบ lazy-compiled), เคอร์เนล WASM SIMD128 อินไลน์ 42 ตัว และ `WorkerPool` มัลติคอร์แบบไร้ล็อก พร้อมสลับกลับไปยังเคอร์เนล CPU แบบ tiled โดยอัตโนมัติอย่างราบรื่น

## ความสามารถ

| ด้าน | รายละเอียด |
| --- | --- |
| สถาปัตยกรรม | การตรวจจับโครงสร้างอัตโนมัติแบบไม่ยึดติดสถาปัตยกรรมสำหรับ Transformer และ Hybrid รุ่นใหม่หรือในอนาคต (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, linear/FFN/router/head biases) พร้อมการรองรับที่ผ่านการตรวจสอบแล้วสำหรับ DeepSeek-V4.1 (282.85 GB 7 ชาร์ด MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, พรีโทเคไนเซอร์ BPE `\p{N}{1,3}` สำหรับ `"llama4"`/`"joyai-llm"`, `ReasoningBudgetGuard` ที่ปลอดภัยต่อ UTF-8 และ `CompositeConstraint` ไร้เดดล็อก, ตรวจสอบความเร็วสูงสุดถึง `11.22 tok/s` แบบ `49/52L + Head GPU` Split-Resident บนโมเดล 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) และ `DFlash` / `DFlash-2` บน GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), `qwen4exp` เนทีฟ (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (ทั้ง Pure-JS และ Pure-Rust) |
| การบีบอัดข้อมูล (39 รูปแบบ GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (รองรับเทนเซอร์คู่ `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` และรูปแบบอื่น ๆ (39 รูปแบบการบีบอัด GGUF, 15 dtype ที่เข้ารหัสได้ + 9 สูตรผสมความแม่นยำ `QUANT_RECIPES`; `21` dtype แบบ `#![no_std]` ใน UEFI) |
| รูปแบบไฟล์และการจัดเก็บ | `.gguf` (รองรับสตรีมมิ่งแบบหลายชาร์ด `-NNNNN-of-NNNNN` และ OPFS), `.safetensors`, คอนเทนเนอร์ลำดับชั้น `.photon` v1, `llama2.c .bin`, วิชัน GGUF `mmproj` บน Pure-JS และ Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, ตัวถอดรหัส PNG/BMP/PPM ไร้ crate), เสียง WAV/Log-Mel |
| การเร่งความเร็วและ KV | Pure-JS: 85 ไปป์ไลน์ WebGPU WGSL แบบ lazy-compiled, 42 เคอร์เนล WASM SIMD128 อินไลน์, `WorkerPool` ไร้ล็อก; Multi-GPU Pure-Rust ไร้ crate: NVIDIA CUDA PTX 7.0 (`dp4a`, เคอร์เนล IQ-grid เนทีฟ PTX 7.0 ครบทั้ง 7 ตัว `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, การแบ่งโหลดบางเลเยอร์แบบ `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU `0..split_l` + `Head` GPU รวมถึง 2-row AVX2 `IQ3_XXS`/`IQ4_XS`, การกำกับดูแล VRAM ตามหน่วยความจำที่จองไว้ผ่าน Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Hardware Tensor Core MMA `m16n8k16`, `copy_stream` แบบอะซิงโครนัส, ธนาคาร VRAM MoE แบบ `CRF-LRU` 8 คลาสที่แยกส่วน Permanent/Dynamic, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` บน CPU แบบ Zero-OOM ขยายตามสแล็บละ 512 โทเคนเมื่อใช้งาน (`0` ไบต์บน CPU สำหรับเลเยอร์ที่อยู่บน GPU) + แคช KV แบบแบ่งชั้น BasinKV 4.5-bit `NVFP4` + การทำดัชนีบล็อกเย็น `SPHERE_INT4` + lazy slabs `NVFP4` บน CUDA, แคช KV แบบ `f16`/`q8`/`k8v4` และสแนปช็อต KV บน SSD `NJKV2` |
| API ระดับสูง, การฝึกฝน และ MCP | `createEngine` และ `--serve` ที่เข้ากันได้กับ OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` เนทีฟ, เทเลเมทรี NVML ทุก 2 วินาทีแบบไม่สะดุด `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` แบบมีการยืนยันตัวตน; ชุด Speculative Decoding: `NgramModPool` ต่อสล็อต, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` พร้อมคอนโวลูชัน 2 ขั้น + ตัวเลือกแบบไบลิเนียร์ + ริง 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` และการตรวจยืนยันเชิงความน่าจะเป็นแบบแม่นยำ), เซิร์ฟเวอร์และไคลเอนต์ MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), ตัวฝึก QLoRA/DoRA บน Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + ส่งออก PEFT/GGUF), `pipeline()` แบบ Transformers.js, การฝึกจากศูนย์ (`Value`, `createMicroGPT`) |
| เครื่องมือแก้ไขโมเดล | ส่งออก `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + แบบแบ่งชาร์ด) ทั้งรอบเดียวและสตรีมมิ่ง >2 GB, สำรองข้อมูลในหน่วยความจำและ IndexedDB (CRC32/SHA-256), เลิกทำ/ทำซ้ำ, รีควอนไทซ์ 15-dtype + 9-สูตร และ imatrix, แก้ไขเลเยอร์และ `frankenmerge`, ผสานโมเดล Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA แบบพกพา (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) และซ้อนสลับ Runtime Multi-LoRA/DoRA โดยไม่แก้ค่าน้ำหนักเดิม |
| หลายโมเดลและสื่อสด | Hybrid RAG ออฟไลน์ (BM25 + Dense + RRF + ตัวโหลดโฟลเดอร์), Semantic Cache แบบ LRU O(1), Speculative Decoding, ตัวโหลดหลายโมเดล, Adaptive Replica Pool, สภาโมเดล (`createModelCouncil`), อินพุตเสียง/บันทึก WAV/TTS/เว็บแคม (`createLiveMedia`) |
| ความปลอดภัย | ปฏิเสธ `.pt` / `.pkl` ก่อนการแยกวิเคราะห์, การเข้ารหัสโมเดล AES-256-GCM, แนวป้องกันการแทรกคำสั่ง prompt/RAG/tool 5 ชั้น (`createInjectionBarrier`), `runJsSandboxAsync` แยก realm, ไฟร์วอลล์ PII (`createPrivacyFirewall`), `EndpointRegistryGuard` แยกตามผู้ใช้ที่ปลอดภัยต่อ symlink, การตรวจสอบและเสริมแกร่งแบบ red-team เชิงรุกหลายรอบแก้ไขบั๊ก 91 รายการ (รวมถึงตัวป้องกันการจัดแนวพอยน์เตอร์อุปกรณ์ CUDA และค่า NULL, แบตช์ SIMD ที่มาสก์ด้วย CPUID, การตัด KV ค้างใน `KvCache::copy_prefix_from` และตาราง `f16Tbl` แยกอิสระบน JS-heap ข้ามการเรียก `mem.grow`), การเสริมแกร่ง `nanojsllm serve` / MCP / เวิร์กสเปซ Pure-Rust (บล็อก symlink, ADS และอุปกรณ์สงวน, แซนด์บ็อกซ์แบบจำกัดขอบเขต, ป้องกัน SSRF/CRLF loopback, อัปเดตอะตอมมิกเฉพาะ HTTPS) และการตรวจสอบ UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## เริ่มต้นอย่างรวดเร็ว

### ทดลองใช้ในเครื่องหลังโคลน (ไม่ต้องรัน `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# รันเดโม Node.js ด้วยโมเดล js-nano ที่ติดมากับโปรเจกต์
npm run demo

# หรือเปิดเซิร์ฟเวอร์ไฟล์สแตติกในเครื่องสำหรับ Web UI (เปิด http://localhost:8000/index.html)
npx http-server . -p 8000
# ทางเลือกอื่น: python -m http.server 8000
# หรือเปิด NanoJSLLM-all.html ในเบราว์เซอร์โดยตรงโดยไม่ต้องมีเซิร์ฟเวอร์
```

### `pipeline()` (เข้ากันได้กับ Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### แชตที่เข้ากันได้กับ OpenAI พร้อมแนวป้องกันการแทรกคำสั่ง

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

## Web UI และ Embed Kit

ทุกหน้ามาพร้อมการแปลภาษาครบ 30 ภาษา (449 คีย์ x 30 ภาษาใน `i18n.js` ไม่มี fallback), ระบบคงสถานะหน้าโดยไม่ปลดหน่วยความจำ (`NanoKeepAlive`), เลย์เอาต์ตอบสนองสำหรับมือถือ/แท็บเล็ต/เดสก์ท็อป (`NanoLayout`), ตัวเลือกบันทึกเซสชัน (`NanoSession`) และการลากวางเพื่อโหลด multi-shard/DFlash/Vision/LoRA

- [`index.html`](../index.html): พื้นที่ทำงานเต็มรูปแบบพร้อมโหมด Chat และ Autonomous Code Agent, แถบเทเลเมทรีแบบเรียลไทม์ (tok/s, TPM, ETA, การใช้ GPU, เกจบริบท), ตัวโหลด multi-shard/DFlash/Vision mmproj, RAG จากโฟลเดอร์, สื่อเสียง/กล้อง, ตัวตรวจสอบเทนเซอร์ และตัวสร้างโค้ดฝัง
- [`chat.html`](../chat.html): อินเทอร์เฟซเฉพาะแชตที่กระชับโดยไม่มีแผง Code/Agent (รวมเป็นไฟล์เดี่ยวออฟไลน์ `NanoJSLLM-chat.html` ด้วย)
- [`editor.html`](../editor.html): เครื่องมือแก้ไขโมเดลแบบรอบเดียวพร้อมการสำรองข้อมูล, สถิติ, รีควอนไทซ์, ลบเลเยอร์, ผสานโมเดล และปรับแต่ง LoRA/DoRA
- [`multi.html`](../multi.html): การแบ่งหน้าเสมือนหลายโมเดล, ตัวเชื่อมต่อ AI ภายนอก, Broadcast / Pipeline / Debate และ Model Council
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): วิดเจ็ตขนาดกะทัดรัดสำหรับฝังและสคริปต์โหลดบรรทัดเดียว
- [`examples/browser-demo.html`](../examples/browser-demo.html): ตัวอย่างบนเบราว์เซอร์แบบสแตนด์อโลนที่เรียบง่าย

## การนำเข้าแบบไฟล์เดียวหรือแบบโมดูลาร์

นำเข้าชุดรวมไฟล์เดียว (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) หรือแยกตามซับพาธ (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`)

```bash
npm run build
```

## เนทีฟ Pure-Rust Zero-Node และ UEFI Bare-Metal (`nanojsllm-shell` / `BOOTX64.EFI`)

รันเอนจินเบราว์เซอร์เดสก์ท็อป 7 แท็บเต็มรูปแบบ, CLI อนุมาน, เซิร์ฟเวอร์ OpenAI, เซิร์ฟเวอร์ MCP 2025-03-26, ตัวฝึก QLoRA/DoRA, เมช RAG/Workspace/Editor/Council ในเครื่อง และตัวสร้างอิมเมจ OS UEFI bare-metal แบบ `#![no_std]` (`BOOTX64.EFI`, `700 KB` บน Linux / `901 KB` PE32+ บน Windows, `21` dtype แบบ `#![no_std]`, เอนจิน PCIe GPU bare-metal หลายผู้ผลิตแบบสากล, คีย์บอร์ดรวมศูนย์ `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, เมาส์/สัมผัส `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse และการแจงนับสดผ่าน `EFI_USB_IO_PROTOCOL` + สแกนซ้ำ USB hot-plug หลังบูต) โดยใช้ 0 Node.js, 0 Chrome และ 0 Cargo crate ภายนอก (ผ่านการตรวจสอบบน Windows, Docker Linux x86_64 ที่ไม่มี `node` และการบูตจริงบนเฟิร์มแวร์ UEFI QEMU/OVMF แบบ dual-GPU + xHCI USB/PS2 — ดู [`shell/README.md`](../shell/README.md) และ [`uefi/README.th.md`](uefi/README.th.md) สำหรับคู่มือการบูตผ่าน USB/QEMU/Docker และคำสั่ง Ring-0 ฉบับสมบูรณ์):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI 7 แท็บ 30 ภาษา (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # ตรวจสอบ 7 แท็บ, 30 ภาษา, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # คอมไพล์ Pure-Rust BOOTX64.EFI + อิมเมจ ESP GPT/FAT32 ที่ตรวจสอบแล้ว (0 Node)
./nanojsllm-shell --rebuild                               # บันเดิลเลอร์ Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## การทดสอบและการวัดประสิทธิภาพ

```bash
cargo test --manifest-path shell/Cargo.toml  # การทดสอบยูนิตและ doc ของ Pure-Rust 113 รายการ (101 lib + 11 bin + 1 doc, 0 คำเตือนด้วย RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # การทดสอบ UEFI bare-metal #![no_std] 13 รายการ (21 dtype #![no_std], SIMD/GPU/Input/USB/PS2/engine/driver, 0 คำเตือน)
npm test                                     # ชุดทดสอบ JS 129 ชุด + ตรวจการผูกแบบสแตติก 126-export + 85 ไปป์ไลน์ WGSL แบบ lazy + การทดสอบ MCP
npm run test:diff                            # การทดสอบเปรียบเทียบ Golden Logits ข้ามรันไทม์ 3 ชั้น (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # ตรวจการผูกแบบสแตติก CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # ประเมินคุณภาพสองภาษา JP/EN
npm run bench                                # ความเร็วการอนุมานและความแม่นยำการบีบอัด
npm run demo                                 # เดโม Node.js เสริม
npm run verify:watermark                     # ตรวจสอบลายน้ำที่มา Ed25519 ครบ 29 ไฟล์ (53 เลเยอร์)
```

ค่าอ้างอิงปริมาณงาน CPU บนโมเดลที่แนบมา (`goldenMaxErr = 0`):

| โมเดล | JS CPU Prefill / Decode (`npm run bench`) | เนทีฟ Pure-Rust (`--native-run`, 0 Node) | UEFI Bare-Metal (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | โหลด 293.3 ms, RAM รวม 8 MB (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## ที่มาและความน่าเชื่อถือ

ไฟล์ซอร์สโค้ด/HTML ทั้ง 29 ไฟล์ (53 เลเยอร์) และโมเดลที่แนบมา 3 โมเดล (9 เลเยอร์) มีลายน้ำ ASCII Ed25519 แบบพาสซีฟกำกับอยู่ (`PROVENANCE.json`):

- เวอร์ชัน: `v2.0.0` (`2026-12-23`, ดู [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) และ [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- ผู้พัฒนา: `kk9287lo` (หรือ `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- กุญแจสาธารณะ Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## สนับสนุน

หาก NanoJSLLM เป็นประโยชน์ต่อคุณ สามารถร่วมสนับสนุนการพัฒนาอย่างต่อเนื่องได้ที่ Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## สัญญาอนุญาต

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
