<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

ภาษา: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | ไทย | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

เอนจินอนุมาน Transformer สไตล์ LLaMA, ตัวแยกวิเคราะห์ `.safetensors` / `.gguf` ที่ปลอดภัย, เครื่องมือแก้ไขโมเดลแบบรอบเดียว (1-pass), รันไทม์หลายโมเดล / เสมือนจริง, และ เครือข่ายเชื่อมต่อ LLM-to-LLM และ AI ภายนอก ที่เขียนด้วย JavaScript ล้วนโดยไม่มีไลบรารีภายนอก

รันได้ทุกที่ (เบราว์เซอร์, WebWorker, Node.js (CJS / ESM), Bun, Deno, และ Cloudflare Workers / Edge) ไร้แพ็กเกจภายนอก ([`sbom.cdx.json`](../sbom.cdx.json)) พร้อมตัวเลือกเร่งความเร็ว WebGPU (สลับกลับ CPU อัตโนมัติ)

## ฟีเจอร์หลัก

- อนุมาน Transformer ด้วย JS ล้วน: Pre-RMSNorm, RoPE, Multi-Head Attention และ GQA (`head_count_kv`) พร้อม KV cache, SwiGLU FFN, `output.weight` แบบใช้ร่วมหรือแยก, `rng32` แบบกำหนดผลซ้ำได้, และการสุ่ม Temperature + Top-K
- รองรับการบีบอัด (Quantization): ถอดรหัสในตัวสำหรับ `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` และ `Q6_K`; เข้ารหัสแบบรอบเดียวสำหรับ `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`
- เอนจินแชตที่เข้ากันได้กับ OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, การใช้ KV prefix cache ซ้ำ, แคชโมเดลระยะไกลผ่าน Cache API (`fetchModel`), และเชดเดอร์ WebGPU ไร้ไลบรารีพร้อมสลับกลับ CPU
- ขีดจำกัดตามฮาร์ดแวร์และโปรไฟล์ Edge (`probe` / `limits` / `edgeProfile`): วัด RAM และ GPU VRAM อัตโนมัติ (ไม่มีเพดานตายตัว 64 MB) และปรับงบไฟล์ ส่วนหัว เทนเซอร์ และบริบทตามระดับเครื่อง
- ตัวโหลดหลายโมเดลและรันไทม์เสมือน (`createMultiLoader` / `createVirtualRuntime`): โหลดพร้อมกันด้วย LRU แบบนาฬิกาทางเดียวที่แม่นยำ, เพจจิงเสมือนแบบหน่วง, โควตาโทเค็นแยกตามผู้เช่า และ `broadcast`
- เครือข่าย LLM-to-LLM และ AI ภายนอก (`createMesh` / `createExternalProvider`): ประสานงานโมเดล NanoJSLLM ในเครื่องร่วมกับผู้ให้บริการภายนอก (OpenAI / ที่เข้ากันได้, Ollama, Google Gemini, Anthropic Claude หรือฟังก์ชันกำหนดเอง) ผ่าน `pipeline`, `debate`, `ensemble` (พร้อมกรรมการ) และ `routeSmart` ที่มี Circuit Breaker ในตัว
- เครื่องมือแก้ไขโมเดลไร้การสแกนซ้ำ (`openEditor`): ตู้นิรภัยสำรองข้อมูลในหน่วยความจำ + IndexedDB (CRC32 / SHA-256 + Undo/Redo), สถิติและฮิสโทแกรมรอบเดียว, พรูนนิง, รีควอนไทซ์, ลบเลเยอร์ (จัดดัชนีใหม่อัตโนมัติ), รวมโมเดล Linear/SLERP และส่งออกข้ามฟอร์แมต `.gguf` ↔ `.safetensors` ในรอบเดียว
- ความปลอดภัยเชิงลึก ([`SECURITY.md`](../SECURITY.md)):
  - ปฏิเสธ `.pt` (ZIP) และ `.pkl` / `.bin` (pickle) ก่อนเริ่มอ่าน
  - บล็อก SSRF ไปยังข้อมูลเมตาคลาวด์ (`169.254.169.254`, `metadata.google.internal`), IP ส่วนตัว/loopback, ข้อมูลรับรองใน URL และสคีมอันตราย (`javascript:`, `data:`, `file:`) พร้อมจำกัดไบต์สตรีม (`reader.cancel()`)
  - ลบอักขระควบคุม ANSI CSI/OSC (`termsafe`) และเขียนไฟล์ CLI แบบอะตอมมิก (`atomicio`)
  - ป้องกัน prototype pollution, แสดงผล DOM ผ่าน `textContent` เท่านั้นพร้อม CSP เข้มงวด + `no-referrer` และแนบ CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json)


<!-- NANOJSLLM_LATEST_START -->
## ฟีเจอร์ล่าสุด (สถาปัตยกรรม GGUF, API แบบ Transformers.js/MicroGPT, LoRA พกพา, ความปลอดภัย และมือถือ)

- สถาปัตยกรรมและมัลติโมดอล: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj` Vision, WAV/Mel, ควอนไทซ์ 28 แบบ และ `llama2.c` (`parseLlama2C`).
- API ระดับสูง: `pipeline()` แบบ Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` และการสลับอะแดปเตอร์ LoRA (`exportLoRA` / `applyLoRA`).
- ประสิทธิภาพและความปลอดภัย: `pick()` แบบ zero-alloc, BPE O(N log N), RAG ดัชนีกลับหัว, แคชเชิงความหมาย O(1) (`createSemanticCache`), ป้องกันการฉีดคำสั่ง (`createInjectionBarrier`), `nanojsllm serve` เสริมความปลอดภัย และ `nanojsllm pack`.
- มือถือและการเก็บเซสชัน (30 ภาษา): ตรวจจับมือถือ/แท็บเล็ต/PC อัตโนมัติ สลับแนวตั้ง-แนวนอน อัตโนมัติ/เปิด/ปิด (`NanoLayout`), เลือกเก็บเซสชันได้ (`NanoSession`) และชุดทดสอบ 116 รายการ
<!-- NANOJSLLM_LATEST_END -->
## เริ่มต้นอย่างรวดเร็ว

### แชตที่เข้ากันได้กับ OpenAI (Node.js / เบราว์เซอร์ / Edge)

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

### เครือข่าย LLM-to-LLM และ AI ภายนอก

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // หรือ 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// ไปป์ไลน์ส่งต่อ: ร่างในเครื่อง -> ตรวจทานด้วย AI ภายนอก
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// สลับอัจฉริยะ: เน้นในเครื่องก่อน หากล้มเหลวค่อยใช้คลาวด์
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

## หน้าเว็บและชุดฝังแบบ 1 บรรทัด

ทุกหน้าเว็บรองรับ UI 30 ภาษาตรวจจับอัตโนมัติ (`i18n.js`) และ ลากแล้ววาง (Drag & Drop) เต็มรูปแบบ:

- [`index.html`](../index.html): หน้าแชตในเครื่องหลัก, โหลด URL/ไฟล์, ตรวจสอบเทนเซอร์ และสร้างโค้ดฝัง
- [`editor.html`](../editor.html): เครื่องมือแก้ไขโมเดลพร้อมตู้นิรภัยสำรองข้อมูล (หน่วยความจำ + IndexedDB), สถิติรอบเดียว, รีควอนไทซ์, ลบเลเยอร์, รวมโมเดล Linear/SLERP และส่งออก `.gguf` / `.safetensors`
- [`multi.html`](../multi.html): ตัวโหลดหลายโมเดล, รันไทม์เสมือน, ตัวเชื่อม AI ภายนอก และ Broadcast / Pipeline / AI Debate
- [`embed.html`](../embed.html) และ [`embed-kit.js`](../embed-kit.js): วิดเจ็ตขนาดกะทัดรัดและสคริปต์ฝัง 1 บรรทัด
- [`examples/browser-demo.html`](../examples/browser-demo.html): ตัวอย่างเบราว์เซอร์แบบสแตนด์อโลนขนาดเล็ก

### ฝังด้วยโค้ด 1 บรรทัด (`embed-kit.js`)

```html
<!-- วิดเจ็ตแบบอินไลน์ -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- ปุ่มลอยมุมขวาล่าง -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## การทดสอบและการตรวจสอบ

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## แหล่งที่มาและการตรวจสอบลายเซ็น

ไฟล์ซอร์ส/HTML ทั้ง 27 ไฟล์ (47 ชั้น) และโมเดลที่แนบมา 3 ไฟล์ (9 ชั้น) มีลายน้ำแสดงที่มาแบบ ASCII หลายชั้นที่ลงนามด้วย Ed25519 (`PROVENANCE.json`)

- ผู้สร้าง: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## ผู้สร้าง

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## สัญญาอนุญาต

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
