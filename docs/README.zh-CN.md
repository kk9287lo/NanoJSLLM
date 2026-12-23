<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

语言: [English](../README.md) | [日本語](README.ja.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

零依赖纯 JavaScript LLM 运行时、模型编辑器及本地／外部网格，并配套 100% 零 Node 纯 Rust 多 GPU 引擎（`nanojsllm-shell`）和零操作系统 `#![no_std]` 裸机 UEFI AI 计算机（`BOOTX64.EFI`）。

可在浏览器、WebWorker、Node.js（CJS / ESM）、Bun、Deno 与 Cloudflare Workers 中无外部运行时依赖运行（[`sbom.cdx.json`](../sbom.cdx.json)），也可在 Windows、Linux、macOS、Docker 以及裸机 x86_64 UEFI 固件上以 0 Chrome、0 Node.js、0 外部 Cargo crate 完全独立运行。Pure-JS 支持可选 WebGPU 加速（85 条延迟编译 WGSL 管线）、42 个内联 WASM SIMD128 内核与无锁多核 `WorkerPool`，并可在无加速环境自动平滑回退至分块 CPU 内核。

## 核心能力

| 领域 | 详情 |
| --- | --- |
| 模型架构 | 面向未知与未来 Transformer 及混合架构的架构无关结构自动发现（LayerNorm / RMSNorm、Parallel Attn+FFN、Dual MoE+Dense FFN、逐层 NoPE、拆分 2D / 3D MLA、绑定 K=V、QK / V-Norm、向量 LayerScale、linear / FFN / router / head 偏置），并已验证支持 DeepSeek-V4.1（282.85 GB 7 分片 MLA+DSA+Engram+1,024 MoE）、NemoChonk-95B（MQA+Delta-Product+512 MoE）、Muse-Glimmer-30B ATEM（`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"` / `"joyai-llm"` `\p{N}{1,3}` BPE 预分词器 + UTF-8 安全的 `ReasoningBudgetGuard` + 无死锁 `CompositeConstraint`，在 13.44 GB `GSQ-RCO-IQ3_S` 上以 `49/52L + Head GPU` Split-Resident 实测高达 `11.22 tok/s`）、原生 `qwen4exp`（Hyper-Connections、QSA `kpool=4`、GDN `sigmoid`、PLE N-Gram）、`INK2LAT2` / `CISA` 联合 KV 潜在注意力 + `Ink2RoutingConveyor`、NVIDIA Nemotron-3.5（`nemotron_h_moe`、`Bolt-E4B`、`Lightning-30B`）与 GPU 常驻 `DFlash` / `DFlash-2`、Edama-petit-31B、Loyal-6GB（`qwen35`）、Llama 2/3/4、Mistral / Ministral-3 / Mixtral、Phi-3/4、Qwen 2/2.5/3/3.5/4、LLM-jp 4.1 Thinking、MiniCPM5 MoE、PLaMo-3、Inkling-2 / Loop、Gemma 2/3/4、DeepSeek V2/V3/R1、LFM2/2.5/3、Granite 3/4/5、PrismML `Ternary-Bonsai`（`PTQ1_0` + FWHT）、BitNet b1.58（`I2_S`）、GPT-2、BERT、RWKV（Pure-JS 与 Pure-Rust 均支持） |
| 量化（39 种 GGUF 格式） | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`（支持伴随 `.scale` / `.input_scale` 张量）、`FQ4_G256`, `Q2_0_g64` 等共 39 种 GGUF 量化格式（15 种可编码 dtype + 9 种混合精度 `QUANT_RECIPES`；UEFI 原生支持 `21` 种 `#![no_std]` dtype） |
| 格式与存储 | `.gguf`（含多分片 `-NNNNN-of-NNNNN` 流式加载与 OPFS）、`.safetensors`、`.photon` v1 分层容器、`llama2.c .bin`、Pure-JS 与 Pure-Rust GGUF `mmproj` 视觉（`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL，零外部 crate 的 PNG / BMP / PPM 解码器）、WAV / Log-Mel 音频 |
| 加速与 KV 缓存 | Pure-JS: 85 条延迟编译 WebGPU WGSL 管线、42 个内联 WASM SIMD128 内核、无锁 `WorkerPool`；Pure-Rust 零外部 crate 多 GPU: NVIDIA CUDA PTX 7.0（`dp4a`、全部 7 个原生 IQ 网格 PTX 7.0 内核 `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`、含双行 AVX2 `IQ3_XXS` / `IQ4_XS` 的部分层 `Split-Resident` 零同步 GPU + 双行 AVX2 CPU 卸载 `0..split_l` + `Head` GPU、Windows WDDM `ullAvailPageFile` 提交感知显存治理、SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`、硬件 Tensor Core MMA `m16n8k16`、异步 `copy_stream`、拆分常驻／动态的 8 级 `CRF-LRU` MoE 显存库、跨层 `Q4O3` 路由预言机、CUDA Graph Capture）、Vulkan 1.1+ SPIR-V 1.3 Compute（AMD / Intel / NVIDIA）、Apple Metal MSL（macOS）、AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd；零 OOM 延迟按 512-Token 分片扩展的 CPU `KvCache`（GPU 常驻层占用 `0` CPU 字节）+ BasinKV 4.5-bit `NVFP4` 分层 KV 缓存 + `SPHERE_INT4` 冷块索引 + CUDA `NVFP4` 延迟分片（lazy slabs）、`f16` / `q8` / `k8v4` KV 缓存与 `NJKV2` SSD KV 快照 |
| 高层 API、训练与 MCP | 兼容 OpenAI 的 `createEngine` 与 `--serve`（Continuous Batching `GET /v1/batch/stats`、原生 `tools` / `tool_calls`、零卡顿 2 秒 NVML 遥测 `/v1/telemetry`、`/betelgeuse/telemetry`、带认证的 `POST /v1/telemetry/profile`；投机解码套件：按槽位隔离的 `NgramModPool`、`NgramMapK4V`、`CodePhaseGate`、`DFlash-2` 2 级卷积 + 双线性选择器 + 2304 环形缓冲、`DSparkMarkovHead`、`SoloSpec` `3D+2`、`ChainedSpecDrafter` 与精确概率校验）、MCP 2025-03-26 服务端与客户端（`--mcp-server`、`POST /mcp`、`nanojsllm mcp-server`、`createMcpClient`）、Pure-Rust QLoRA / DoRA 训练器（`--train-lora`，AdamW + RSLoRA + LoRA+ + PEFT / GGUF 导出）、兼容 Transformers.js 的 `pipeline()`、从零训练（`Value`, `createMicroGPT`） |
| 模型编辑器 | 单遍及大于 2 GB 流式 `.gguf` / `.safetensors`（`F32` / `F16` / `BF16` / `FP8` + 分片）导出、内存与 IndexedDB 备份（CRC32 / SHA-256）、撤销／重做、15 种 dtype + 9 种配方的重量化与 imatrix、层编辑与 `frankenmerge`、Linear / SLERP / TIES / DARE / Model Stock / DELLA 合并、SVD `extractLoRA`、`abliterate`、`inspectLoRA`、`diffModels`、便携式 LoRA / DoRA（`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`）以及无损运行时 Multi-LoRA / DoRA 热叠加 |
| 多模型与实时媒体 | 离线混合 RAG（BM25 + Dense + RRF + 文件夹加载器）、O(1) LRU 语义缓存、投机解码、多模型加载器、自适应副本池、Model Council（`createModelCouncil`）、语音输入 / WAV 录音 / TTS / 摄像头（`createLiveMedia`） |
| 安全性 | 解析前拒绝 `.pt` / `.pkl`、AES-256-GCM 模型加密、5 层提示词／RAG／工具注入屏障（`createInjectionBarrier`）、域隔离 `runJsSandboxAsync`、PII 隐私防火墙（`createPrivacyFirewall`）、防符号链接劫持的按用户隔离 `EndpointRegistryGuard`、91 项缺陷多轮对抗式红队审计加固（含 CUDA 设备指针对齐／空指针守卫、CPUID 掩码批量 SIMD、`KvCache::copy_prefix_from` 陈旧 KV 截断、跨 `mem.grow` 的独立 JS 堆 `f16Tbl`）、加固的 `nanojsllm serve` / MCP / Pure-Rust 工作区（拦截符号链接、ADS 与保留设备名、受限沙箱、回环 SSRF / CRLF 防护、仅限 HTTPS 的原子更新）以及 PE32+ / GPT / FAT32 / SHA-256 UEFI 校验（[`SECURITY.md`](../SECURITY.md)） |

## 快速开始

### 克隆后本地试用（无需 `npm install`）

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# 使用内置的 js-nano 模型运行 Node.js 示例
npm run demo

# 或启动本地静态服务器以使用 Web UI（打开 http://localhost:8000/index.html）
npx http-server . -p 8000
# 备选方案: python -m http.server 8000
# 或无需服务器直接在浏览器中打开 NanoJSLLM-all.html
```

### `pipeline()`（兼容 Transformers.js）

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### 带注入屏障的 OpenAI 兼容对话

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

### CLI（`bin/nanojsllm.mjs`）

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

## Web UI 与嵌入套件

所有页面均包含完整的 30 语言本地化（`i18n.js` 中 449 个键 x 30 种语言，零回退）、不卸载页面保活（`NanoKeepAlive`）、手机／平板／桌面响应式布局（`NanoLayout`）、可选会话持久化（`NanoSession`），以及多分片 / DFlash / Vision / LoRA 拖放加载。

- [`index.html`](../index.html): 完整工作台，集成对话与自主代码代理模式、实时遥测条（tok/s、TPM、ETA、GPU 利用率、上下文仪表）、多分片 / DFlash / Vision mmproj 加载器、文件夹 RAG、语音／摄像头媒体、张量检视器及嵌入代码生成器。
- [`chat.html`](../chat.html): 精简纯对话界面，不含代码／代理面板（同时打包为离线单文件 `NanoJSLLM-chat.html`）。
- [`editor.html`](../editor.html): 单遍模型编辑器，提供备份、统计、重量化、层移除、合并与 LoRA / DoRA 微调。
- [`multi.html`](../multi.html): 多模型虚拟分页、外部 AI 连接器、Broadcast / Pipeline / Debate 与 Model Council。
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): 紧凑型可嵌入微件与一行加载脚本。
- [`examples/browser-demo.html`](../examples/browser-demo.html): 极简单页浏览器示例。

## 单文件或按模块导入

可导入单文件构建产物（`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`）或按需导入子路径模块（`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`）。

```bash
npm run build
```

## 零 Node 纯 Rust 原生与裸机 UEFI（`nanojsllm-shell` / `BOOTX64.EFI`）

在 0 Node.js、0 Chrome、0 外部 Cargo crate 的环境中运行完整的 7 标签页桌面浏览器引擎、推理 CLI、OpenAI 服务端、MCP 2025-03-26 服务端、QLoRA / DoRA 训练器、本地 RAG / Workspace / Editor / Council 网格以及 `#![no_std]` 裸机 UEFI OS 镜像构建器（`BOOTX64.EFI`，`700 KB` Linux / `901 KB` Windows PE32+，`21` 种 `#![no_std]` dtype，通用多厂商裸机 PCIe GPU 引擎、统一键盘 `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`、鼠标/触控 `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse，以及 `EFI_USB_IO_PROTOCOL` 实时枚举 + 启动后 USB 热插拔重扫）（已在 Windows、未安装 `node` 的 Linux x86_64 Docker 及双 GPU + xHCI USB/PS2 实时 QEMU / OVMF UEFI 固件引导中验证；完整的 USB / QEMU / Docker 启动步骤与 Ring-0 命令指南请参阅 [`shell/README.md`](../shell/README.md) 和 [`uefi/README.zh-CN.md`](uefi/README.zh-CN.md)）：

```bash
./nanojsllm-shell                                         # 7 标签页 30 语言 Win32 GUI / Unix TUI（0 Chrome，0 Node）
./nanojsllm-shell --smoke-test                            # 验证 7 标签页、30 语言、chrome_procs=0、node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # 纯 Rust 编译 BOOTX64.EFI + 已验证 GPT/FAT32 ESP 镜像（0 Node）
./nanojsllm-shell --rebuild                               # 纯 Rust 实现的 src/*.js -> nanojsllm.js 打包器（0 Node）
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## 测试与基准评测

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 项纯 Rust 单元与文档测试（101 lib + 11 bin + 1 doc，RUSTFLAGS="-D warnings" 下零警告，0 Node）
cargo test --manifest-path uefi/Cargo.toml   # 13 项 #![no_std] 裸机 UEFI 测试（21 种 #![no_std] dtype、SIMD/GPU/Input/USB/PS2/ATEM/engine/driver，零警告）
npm test                                     # 129 套 JS 测试套件 + 126 项导出静态绑定校验 + 85 条延迟编译 WGSL 管线 + MCP 测试
npm run test:diff                            # 三层跨运行时 Golden Logits 差分校验（js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6）
npm run verify:bindings                      # CJS / ESM / 子路径 / d.ts / WGSL 静态绑定校验
npm run eval                                 # 日英双语质量评测
npm run bench                                # 推理速度与量化精度基准测试
npm run demo                                 # 可选 Node.js 示例
npm run verify:watermark                     # 29 个文件（53 层）Ed25519 溯源水印验证
```

内置模型参考 CPU 吞吐量（`goldenMaxErr = 0`）：

| 模型 | JS CPU Prefill / Decode（`npm run bench`） | 纯 Rust 原生（`--native-run`，0 Node） | 裸机 UEFI（`BOOTX64.EFI`，OVMF） |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s（Win） / 3,122.7 tok/s（Linux Docker，10.1 MB RSS） | 加载 293.3 ms，总内存 8 MB（0 OS） |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## 溯源信息

全部 29 个源码／HTML 文件（53 层）与 3 个内置模型（9 层）均带有被动 ASCII Ed25519 水印（`PROVENANCE.json`）：

- 版本: `v2.0.0`（`2026-12-23`，详见 [`RELEASE_NOTES.md`](../RELEASE_NOTES.md)、[`CHANGELOG.md`](../CHANGELOG.md) 和 [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md)）
- 作者: `kk9287lo`（又名 `Phoenix_APT`）
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 公钥: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## 支持项目

如果 NanoJSLLM 对你有所帮助，欢迎通过 Ko-fi 支持后续开发: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 许可证

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
