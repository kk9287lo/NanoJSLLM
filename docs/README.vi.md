<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Ngôn ngữ: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | Tiếng Việt | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Runtime LLM bằng JavaScript thuần không phụ thuộc, trình chỉnh sửa mô hình và mạng lưới kết nối nội bộ/bên ngoài — kết hợp với động cơ đa GPU Pure-Rust 100% Zero-Node (`nanojsllm-shell`) và máy tính AI UEFI bare-metal không hệ điều hành `#![no_std]` (`BOOTX64.EFI`).

Chạy trên trình duyệt, WebWorker, Node.js (CJS/ESM), Bun, Deno và Cloudflare Workers mà không cần gói runtime bên ngoài ([`sbom.cdx.json`](../sbom.cdx.json)), hoặc chạy hoàn toàn độc lập với 0 Chrome, 0 Node.js và 0 crate Cargo bên ngoài trên Windows, Linux, macOS, Docker và firmware UEFI x86_64 bare-metal. Pure-JS hỗ trợ tùy chọn tăng tốc WebGPU (85 pipeline WGSL biên dịch trễ), 42 kernel WASM SIMD128 nội tuyến và `WorkerPool` đa lõi không khóa (lock-free), tự động chuyển mượt sang kernel CPU chia khối (tiled) khi cần.

## Khả năng

| Lĩnh vực | Chi tiết |
| --- | --- |
| Kiến trúc | Tự động phát hiện cấu trúc không phụ thuộc kiến trúc cho các Transformer & Hybrid chưa từng thấy/tương lai (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, các bias linear/FFN/router/head), cùng hỗ trợ đã xác minh cho DeepSeek-V4.1 (282.85 GB 7 phân mảnh MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, bộ tiền tách từ BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"`, `ReasoningBudgetGuard` an toàn UTF-8 + `CompositeConstraint` chống bế tắc, đã xác minh tới `11.22 tok/s` ở chế độ `49/52L + Head GPU` Split-Resident trên bản 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & `DFlash` / `DFlash-2` thường trú GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), `qwen4exp` gốc (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (trên cả Pure-JS và Pure-Rust) |
| Lượng tử hóa (39 định dạng GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (kèm tensor `.scale`/`.input_scale`), `FQ4_G256`, `Q2_0_g64` và các định dạng khác (39 định dạng lượng tử hóa GGUF, 15 kiểu dữ liệu có thể mã hóa + 9 công thức độ chính xác hỗn hợp `QUANT_RECIPES`; `21` kiểu dữ liệu `#![no_std]` trên UEFI) |
| Định dạng & Lưu trữ | `.gguf` (bao gồm truyền phát đa phân mảnh `-NNNNN-of-NNNNN` & OPFS), `.safetensors`, container phân cấp `.photon` v1, `llama2.c .bin`, GGUF `mmproj` Vision trên Pure-JS & Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, bộ giải mã PNG/BMP/PPM zero-crate), âm thanh WAV/Log-Mel |
| Tăng tốc & KV | Pure-JS: 85 pipeline WebGPU WGSL biên dịch trễ, 42 kernel WASM SIMD128 nội tuyến, `WorkerPool` không khóa; Đa GPU Zero-Crate Pure-Rust: NVIDIA CUDA PTX 7.0 (`dp4a`, đủ cả 7 kernel lưới IQ gốc PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, giảm tải từng phần theo lớp `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU `0..split_l` + `Head` GPU bao gồm 2-row AVX2 `IQ3_XXS`/`IQ4_XS`, quản trị VRAM nhận biết bộ nhớ cam kết Windows WDDM `ullAvailPageFile`, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Hardware Tensor Core MMA `m16n8k16`, `copy_stream` bất đồng bộ, ngân hàng VRAM MoE `CRF-LRU` 8 lớp tách Permanent/Dynamic, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` CPU Zero-OOM cấp phát trễ mở rộng theo slab 512 token (`0` byte CPU ở các lớp thường trú trên GPU) + bộ nhớ đệm KV phân tầng BasinKV 4.5-bit `NVFP4` + đánh chỉ mục khối lạnh `SPHERE_INT4` + lazy slabs `NVFP4` trên CUDA, KV-cache `f16`/`q8`/`k8v4` & ảnh chụp nhanh KV trên SSD `NJKV2` |
| API Cấp cao, Huấn luyện & MCP | `createEngine` & `--serve` tương thích OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` gốc, đo đạc NVML chu kỳ 2 giây không gây nghẽn `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` có xác thực; bộ giải mã suy đoán: `NgramModPool` theo từng khe, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` với tích chập 2 giai đoạn + bộ chọn song tuyến + vòng đệm 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` và xác minh xác suất chính xác), Máy chủ & Máy khách MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), bộ huấn luyện QLoRA/DoRA Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + xuất PEFT/GGUF), `pipeline()` kiểu Transformers.js, huấn luyện từ đầu (`Value`, `createMicroGPT`) |
| Trình chỉnh sửa mô hình | Xuất `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + phân mảnh) một lượt & truyền phát >2 GB, sao lưu bộ nhớ & IndexedDB (CRC32/SHA-256), Hoàn tác/Làm lại, tái lượng tử hóa 15 kiểu dữ liệu + 9 công thức & imatrix, chỉnh sửa lớp & `frankenmerge`, hợp nhất Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA di động (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) & xếp chồng nóng Runtime Multi-LoRA/DoRA không biến đổi gốc |
| Đa mô hình & Truyền thông trực tiếp | Hybrid RAG ngoại tuyến (BM25 + Dense + RRF + trình nạp thư mục), Bộ nhớ đệm ngữ nghĩa LRU O(1), Giải mã suy đoán, Trình nạp đa mô hình, Nhóm bản sao thích ứng (Adaptive Replica Pool), Hội đồng mô hình (`createModelCouncil`), nhập giọng nói/ghi WAV/TTS/webcam (`createLiveMedia`) |
| Bảo mật | Từ chối `.pt` / `.pkl` trước khi phân tích, mã hóa mô hình AES-256-GCM, rào chắn chống tiêm nhiễm prompt/RAG/công cụ 5 lớp (`createInjectionBarrier`), `runJsSandboxAsync` cách ly realm, tường lửa PII (`createPrivacyFirewall`), `EndpointRegistryGuard` theo từng người dùng an toàn với symlink, đợt kiểm toán red-team đối kháng đa lượt khắc phục 91 lỗi (gồm chốt kiểm tra căn chỉnh/NULL cho con trỏ thiết bị CUDA, SIMD theo lô có mặt nạ CPUID, cắt bỏ KV cũ trong `KvCache::copy_prefix_from` và bảng `f16Tbl` độc lập trên JS-heap qua các lần `mem.grow`), tăng cường bảo mật `nanojsllm serve` / MCP / không gian làm việc Pure-Rust (chặn symlink, ADS & thiết bị dành riêng, sandbox giới hạn, bảo vệ SSRF/CRLF loopback, cập nhật nguyên tử chỉ qua HTTPS) và xác minh UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Bắt đầu nhanh

### Dùng thử cục bộ sau khi sao chép mã nguồn (không cần `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Chạy bản demo Node.js với mô hình js-nano đi kèm
npm run demo

# Hoặc khởi chạy máy chủ tĩnh cục bộ cho Web UI (mở http://localhost:8000/index.html)
npx http-server . -p 8000
# Cách khác: python -m http.server 8000
# Hoặc mở trực tiếp NanoJSLLM-all.html trong trình duyệt mà không cần máy chủ
```

### `pipeline()` (tương thích Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Trò chuyện tương thích OpenAI kèm rào chắn chống tiêm nhiễm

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

## Giao diện Web & Bộ nhúng

Tất cả các trang đều tích hợp đầy đủ bản địa hóa 30 ngôn ngữ (449 khóa x 30 ngôn ngữ trong `i18n.js`, không cần dự phòng), giữ trang không bị giải phóng (`NanoKeepAlive`), bố cục đáp ứng điện thoại/máy tính bảng/máy tính để bàn (`NanoLayout`), tùy chọn lưu phiên (`NanoSession`) và kéo-thả để nạp đa phân mảnh/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Không gian làm việc đầy đủ với chế độ Chat & Tác nhân Mã tự trị (Autonomous Code Agent), dải đo đạc trực tiếp (tok/s, TPM, ETA, mức sử dụng GPU, thanh đo ngữ cảnh), trình nạp multi-shard/DFlash/Vision mmproj, RAG thư mục, truyền thông giọng nói/camera, trình kiểm tra tensor và bộ sinh mã nhúng.
- [`chat.html`](../chat.html): Giao diện chỉ trò chuyện tinh gọn không có bảng Code/Agent (cũng được đóng gói thành tệp đơn ngoại tuyến `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Trình chỉnh sửa mô hình một lượt hỗ trợ sao lưu, thống kê, tái lượng tử hóa, xóa lớp, hợp nhất và tinh chỉnh LoRA/DoRA.
- [`multi.html`](../multi.html): Phân trang ảo đa mô hình, bộ kết nối AI bên ngoài, Broadcast / Pipeline / Debate và Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Tiện ích nhúng gọn nhẹ và tập lệnh tải một dòng.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ví dụ trình duyệt độc lập tối giản.

## Nhập tệp đơn hoặc theo mô-đun

Nhập gói tệp đơn (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) hoặc từng đường dẫn con riêng lẻ (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Bản gốc Pure-Rust Zero-Node & UEFI Bare-Metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Chạy toàn bộ động cơ trình duyệt desktop 7 thẻ, CLI suy luận, máy chủ OpenAI, máy chủ MCP 2025-03-26, bộ huấn luyện QLoRA/DoRA, mạng lưới RAG/Workspace/Editor/Council cục bộ và trình tạo ảnh hệ điều hành UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` kiểu dữ liệu `#![no_std]`, bộ xử lý GPU PCIe bare-metal đa nhà cung cấp phổ quát, Bàn phím hợp nhất `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Chuột/Cảm ứng `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, và liệt kê trực tiếp `EFI_USB_IO_PROTOCOL` + quét lại USB hot-plug sau khởi động) với 0 Node.js, 0 Chrome và 0 crate Cargo bên ngoài (đã xác minh trên Windows, Docker Linux x86_64 không có `node` và khởi động thực tế trên firmware UEFI QEMU/OVMF với dual-GPU + xHCI USB/PS2 — xem [`shell/README.md`](../shell/README.md) và [`uefi/README.vi.md`](uefi/README.vi.md) để biết hướng dẫn đầy đủ về khởi động USB/QEMU/Docker và lệnh Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI 7 thẻ, 30 ngôn ngữ (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Xác minh 7 thẻ, 30 ngôn ngữ, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Biên dịch Pure-Rust BOOTX64.EFI + ảnh ESP GPT/FAT32 đã xác minh (0 Node)
./nanojsllm-shell --rebuild                               # Trình đóng gói Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Kiểm thử & Đánh giá hiệu năng

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 bài kiểm thử đơn vị & doc Pure-Rust (101 lib + 11 bin + 1 doc, 0 cảnh báo với RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 bài kiểm thử UEFI bare-metal #![no_std] (21 kiểu dữ liệu #![no_std], SIMD/GPU/Input/USB/PS2/engine/driver, 0 cảnh báo)
npm test                                     # 129 bộ kiểm thử JS + kiểm tra liên kết tĩnh 126-export + 85 pipeline WGSL biên dịch trễ + kiểm thử MCP
npm run test:diff                            # Đối chiếu sai phân Golden Logits 3 tầng xuyên runtime (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Kiểm tra liên kết tĩnh CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Đánh giá chất lượng song ngữ JP/EN
npm run bench                                # Tốc độ suy luận & độ chính xác lượng tử hóa
npm run demo                                 # Bản demo Node.js tùy chọn
npm run verify:watermark                     # Xác minh thủy vân nguồn gốc Ed25519 trên 29 tệp (53 lớp)
```

Thông lượng CPU tham chiếu trên các mô hình đi kèm (`goldenMaxErr = 0`):

| Mô hình | Prefill / Decode CPU JS (`npm run bench`) | Bản gốc Pure-Rust (`--native-run`, 0 Node) | UEFI Bare-Metal (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | Tải 293.3 ms, tổng RAM 8 MB (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Nguồn gốc xuất xứ

Tất cả 29 tệp mã nguồn/HTML (53 lớp) và 3 mô hình đi kèm (9 lớp) đều mang thủy vân ASCII Ed25519 thụ động (`PROVENANCE.json`):

- Phiên bản: `v2.0.0` (`2026-12-23`, xem [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) và [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Tác giả: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Khóa công khai Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Ủng hộ

Nếu NanoJSLLM hữu ích với bạn, hãy cân nhắc ủng hộ quá trình phát triển tiếp theo trên Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Giấy phép

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
