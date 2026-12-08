<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Ngôn ngữ: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | Tiếng Việt | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Công cụ suy luận Transformer kiểu LLaMA, trình phân tích `.safetensors` / `.gguf` an toàn, trình chỉnh sửa mô hình 1-pass, runtime đa mô hình / ảo hóa và mạng lưới kết nối LLM-to-LLM & AI bên ngoài viết hoàn toàn bằng JavaScript thuần, không phụ thuộc gói ngoài.

Chạy mọi nơi (Trình duyệt, WebWorker, Node.js (CJS / ESM), Bun, Deno và Cloudflare Workers / Edge) với 0 thư viện ngoài ([`sbom.cdx.json`](../sbom.cdx.json)) và tùy chọn tăng tốc WebGPU (tự động chuyển về CPU).

## Tính năng nổi bật

- Suy luận Transformer thuần JS: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) kèm bộ nhớ đệm KV, SwiGLU FFN, `output.weight` dùng chung hoặc tách rời, `rng32` tất định, lấy mẫu Temperature + Top-K.
- Hỗ trợ lượng tử hóa: Giải mã gốc `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` và `Q6_K`; mã hóa 1-pass cho `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Công cụ chat tương thích OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, tái sử dụng tiền tố KV cache, lưu đệm mô hình từ xa qua Cache API (`fetchModel`) và shader WebGPU không phụ thuộc với cơ chế dự phòng CPU.
- Giới hạn theo phần cứng & hồ sơ Edge (`probe` / `limits` / `edgeProfile`): Tự động đo RAM & GPU VRAM (không giới hạn cứng 64 MB) để điều chỉnh ngân sách tệp, tiêu đề, tensor và ngữ cảnh.
- Trình nạp đa mô hình & Runtime ảo (`createMultiLoader` / `createVirtualRuntime`): Nạp đồng thời với cơ chế loại bỏ LRU nghiêm ngặt theo đồng hồ đơn điệu, phân trang ảo lười, hạn mức token theo tenant và `broadcast`.
- Mạng lưới LLM-to-LLM & AI bên ngoài (`createMesh` / `createExternalProvider`): Điều phối nhiều mô hình NanoJSLLM cục bộ cùng các nhà cung cấp bên ngoài (OpenAI / tương thích, Ollama, Google Gemini, Anthropic Claude hoặc hàm tùy chỉnh) qua `pipeline`, `debate`, `ensemble` (có trọng tài) và `routeSmart` tích hợp Circuit Breaker.
- Trình chỉnh sửa mô hình không quét kép (`openEditor`): Két sao lưu tuyệt đối trên RAM + IndexedDB (CRC32 / SHA-256 + Hoàn tác/Làm lại), thống kê & biểu đồ 1-pass, tỉa trọng số, lượng tử hóa lại, xóa lớp (tự động đánh lại chỉ mục), gộp Linear/SLERP và xuất chéo `.gguf` ↔ `.safetensors` trong 1 lượt.
- Bảo mật nhiều lớp ([`SECURITY.md`](../SECURITY.md)):
  - Từ chối `.pt` (ZIP) và `.pkl` / `.bin` (pickle) trước khi đọc.
  - Chặn SSRF tới metadata đám mây (`169.254.169.254`, `metadata.google.internal`), IP nội bộ/loopback, thông tin xác thực trong URL và giao thức nguy hiểm (`javascript:`, `data:`, `file:`) kèm giới hạn byte luồng (`reader.cancel()`).
  - Loại bỏ chuỗi thoát ANSI CSI/OSC (`termsafe`) và ghi đầu ra CLI nguyên tử (`atomicio`).
  - Chống prototype pollution, chỉ dựng DOM bằng `textContent` với CSP nghiêm ngặt + `no-referrer` và đi kèm CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Tính năng mới nhất (Kiến trúc GGUF, API Transformers.js/MicroGPT, LoRA di động, Chống chiếm quyền & Di động)

- Kiến trúc & Đa phương thức: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, thị giác `mmproj`, âm thanh WAV/Mel, 28 định dạng lượng tử hóa và `llama2.c` (`parseLlama2C`).
- API cấp cao: `pipeline()` tương thích Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()`, và bộ chuyển đổi LoRA di động (`exportLoRA` / `applyLoRA`).
- Hiệu năng & Bảo mật: `pick()` không cấp phát, BPE O(N log N), RAG chỉ mục ngược, bộ nhớ đệm ngữ nghĩa O(1) (`createSemanticCache`), lá chắn chống tiêm lệnh (`createInjectionBarrier`), `nanojsllm serve` tăng cường bảo mật và `nanojsllm pack`.
- Di động & Giữ phiên (30 ngôn ngữ): tự nhận diện Điện thoại/MTB/PC, xoay Tự động/BẬT/TẮT (`NanoLayout`), giữ phiên tùy chọn (`NanoSession`) và 116 bộ kiểm thử.
<!-- NANOJSLLM_LATEST_END -->
## Bắt đầu nhanh

### Chat tương thích OpenAI (Node.js / Trình duyệt / Edge)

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

### Mạng lưới LLM-to-LLM & AI bên ngoài

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // hoặc 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline nối tiếp: bản nháp cục bộ -> đánh giá bên ngoài
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Chuyển đổi thông minh: ưu tiên cục bộ, dự phòng đám mây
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

## Trang Web & Bộ nhúng 1 dòng

Mọi trang web đều hỗ trợ giao diện 30 ngôn ngữ tự nhận diện (`i18n.js`) và kéo-thả đầy đủ:

- [`index.html`](../index.html): Giao diện chat cục bộ chính, tải URL/tệp, kiểm tra tensor và tạo mã nhúng.
- [`editor.html`](../editor.html): Trình chỉnh sửa mô hình với két sao lưu tuyệt đối (RAM + IndexedDB), thống kê 1-pass, lượng tử hóa lại, xóa lớp, gộp Linear/SLERP và xuất `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Trình nạp đa mô hình, bàn thử runtime ảo, kết nối AI bên ngoài và chạy Broadcast / Pipeline / Tranh luận AI.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Widget nhúng gọn nhẹ và tập lệnh 1 dòng.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ví dụ trình duyệt độc lập tối giản.

### Nhúng 1 dòng (`embed-kit.js`)

```html
<!-- Widget nội tuyến -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Nút nổi góc dưới bên phải -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Kiểm thử & Xác minh

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Nguồn gốc & Xác minh chữ ký

Toàn bộ 27 tệp mã nguồn/HTML (47 lớp) và 3 mô hình đi kèm (9 lớp) đều có thủy vân ghi công đa lớp dạng ASCII thụ động, ký bằng Ed25519 (`PROVENANCE.json`).

- Tác giả: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Tác giả

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Giấy phép

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
