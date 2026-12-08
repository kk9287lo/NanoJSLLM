<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

语言: [English](../README.md) | [日本語](README.ja.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

零依赖、纯 JavaScript 实现的 LLaMA 风格 Transformer 推理引擎、安全 `.safetensors` / `.gguf` 解析器、单遍模型编辑器、多模型／虚拟运行时，以及 LLM 互联与外部 AI 网格。

随处运行：支持 浏览器、WebWorker、Node.js（CJS / ESM）、Bun、Deno 和 Cloudflare Workers / Edge，无任何外部依赖（[`sbom.cdx.json`](../sbom.cdx.json)），并支持可选的 WebGPU 加速（自动回退 CPU）。

## 核心特性

- 纯 JS Transformer 推理：Pre-RMSNorm、RoPE、多头注意力与 GQA（`head_count_kv`）+ KV 缓存、SwiGLU FFN、绑定或独立 `output.weight`、确定性 `rng32`、Temperature + Top-K 采样。
- 量化格式支持：原生解码 `F32`、`F16`、`BF16`、`I8`（+ `.scale`）、`Q8_0`、`Q4_0`、`Q4_K`、`Q6_K`；单遍编码导出 `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`。
- OpenAI 兼容对话引擎（`createEngine`）：`chat.completions.create({ messages, stream, ... })`、KV 前缀缓存复用、基于 Cache API 的远程模型缓存（`fetchModel`），以及零依赖 WebGPU 计算着色器（支持 CPU 回退）。
- 硬件感知限额与边缘配置（`probe` / `limits` / `edgeProfile`）：自动检测内存与显存（取消 64 MB 固定上限），按边缘、移动、桌面与工作站级别动态调整文件、头部、张量和上下文预算。
- 多模型加载器与虚拟运行时（`createMultiLoader` / `createVirtualRuntime`）：基于单调时钟的严格 LRU 自动淘汰、惰性虚拟分页、按租户分配 Token 配额以及多模型并行广播（`broadcast`）。
- LLM 互联与外部 AI 网格（`createMesh` / `createExternalProvider`）：将多个本地 NanoJSLLM 模型与外部 AI（OpenAI / 兼容接口、Ollama、Google Gemini、Anthropic Claude 或自定义函数）通过 `pipeline`、`debate`、`ensemble`（含裁判）和 `routeSmart` 故障转移链协同编排，内置熔断器（Circuit Breaker）。
- 零二次扫描模型编辑器（`openEditor`）：内存 + IndexedDB 绝对备份保险库（CRC32 / SHA-256 校验 + 撤销/重做）、单遍权重统计与直方图、幅度剪枝、重量化、删层（自动重编号）、Linear / SLERP 模型融合以及单遍 `.gguf` ↔ `.safetensors` 互转导出。
- 纵深防御安全（[`SECURITY.md`](../SECURITY.md)）：
  - 读取前即拒绝 `.pt`（ZIP）与 `.pkl` / `.bin`（pickle）。
  - 拦截指向云元数据（`169.254.169.254`、`metadata.google.internal`）、回环／私网 IP、内嵌凭据 URL 与危险协议（`javascript:`、`data:`、`file:`）的 SSRF，并强制流式字节上限（`reader.cancel()`）。
  - 清洗 ANSI CSI/OSC 终端转义序列（`termsafe`）并通过原子临时文件写入 CLI 输出（`atomicio`）。
  - 防范原型链污染、仅用 `textContent` 渲染 DOM 并启用严格 CSP + `no-referrer`，附带 CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json)。


<!-- NANOJSLLM_LATEST_START -->
## 最新特性（全架构、Transformers.js/MicroGPT 兼容、LoRA 差分切换、安全防劫持与移动端适配）

- 全架构与多模态: 支持 NVIDIA Nemotron-3.5 (nemotron_h_moe)、DFlash、Qwen4、LLM-jp 4.1、PLaMo-3、Inkling-2、Llama 2/3/4、Mistral/Mixtral (MoE)、Phi-3、Qwen 2/2.5/3/3.5 (DeltaNet)、Gemma 2/3/4、LFM2/3、Granite 3/4/5 (Mamba-2)、BitNet b1.58、GPT-2、BERT、RWKV、GGUF `mmproj` 视觉与 WAV/Mel 音频、28 种量化格式、OPFS 流式加载与 `llama2.c` (`.bin` / `parseLlama2C`)。
- 高级 API 与端侧训练: 提供 Transformers.js 兼容 `pipeline()`（含带证据的问答）/ `AutoTokenizer` / `AutoModelForCausalLM` / `TextStreamer` / `env`，MicroGPT 兼容 `Value` 自动微分与 `createMicroGPT()`，以及可切换小型 LoRA 适配器（`finetuneLoRA` / `exportLoRA` / `applyLoRA`）。
- 性能与防劫持安全: 零分配 `pick()`、O(N log N) BPE 合并、倒排索引离线 RAG（`createOfflineRAG`）、O(1) 语义缓存（`createSemanticCache`）、提示词/工具注入防护（`createInjectionBarrier`），以及加固版 `nanojsllm serve`（DNS 重绑定防护、严格 CORS、常量时间 Bearer 认证与防暴力锁定、SSRF/3xx 重定向阻断）与 `nanojsllm pack`。
- 移动端与会话保持（30 语言）: 自动识别手机/平板/PC 与横竖屏自动/开/关（`NanoLayout`），支持关闭手机后恢复对话的可选会话保持（`NanoSession`），并通过 116 套测试与双语质量评估（`npm run eval`）。
<!-- NANOJSLLM_LATEST_END -->
## 快速开始

### OpenAI 兼容对话（Node.js / 浏览器 / Edge）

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

### LLM 互联与外部 AI 网格

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // 或 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// 接力流水线：本地起草 -> 外部 AI 审核
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// 智能故障转移：本地优先，失败回退云端
const smart = await mesh.routeSmart({ messages: [{ role: 'user', content: 'Hi' }] }, { preferLocal: true });
```

### 命令行工具（`bin/nanojsllm.mjs`）

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
```

## Web 页面与一行嵌入套件

所有 Web 页面均内置 30 语言自动检测 UI（`i18n.js`）与完整拖拽上传支持：

- [`index.html`](../index.html)：本地对话主界面、URL/文件加载、张量检查与嵌入代码生成器。
- [`editor.html`](../editor.html)：模型编辑器，包含绝对备份保险库（内存 + IndexedDB）、单遍统计、重量化、删层、Linear/SLERP 融合及单遍 `.gguf` / `.safetensors` 导出。
- [`multi.html`](../multi.html)：多模型加载器、虚拟运行时工作台、外部 AI 连接器以及 Broadcast / Pipeline / AI 辩论运行器。
- [`embed.html`](../embed.html) 与 [`embed-kit.js`](../embed-kit.js)：轻量可嵌入组件与一行脚本引入。
- [`examples/browser-demo.html`](../examples/browser-demo.html)：极简独立浏览器示例。

### 一行嵌入（`embed-kit.js`）

```html
<!-- 内联组件 -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- 右下角悬浮按钮 -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## 测试与验证

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## 溯源与签名验证

全部 27 个源码/HTML 文件（47 层）与 3 个内置模型（9 层）均嵌入了被动式、纯 ASCII、基于 Ed25519 签名的多层归属水印（`PROVENANCE.json`）。

- 作者：`kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## 作者

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 许可证

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
