<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

語言: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

零依賴、純 JavaScript 實作的 LLaMA 風格 Transformer 推論引擎、安全 `.safetensors` / `.gguf` 解析器、單趟模型編輯器、多模型／虛擬執行期，以及 LLM 互連與外部 AI 網格。

隨處執行：支援 瀏覽器、WebWorker、Node.js（CJS / ESM）、Bun、Deno 與 Cloudflare Workers / Edge，完全零外部套件（[`sbom.cdx.json`](../sbom.cdx.json)），並提供可選的 WebGPU 加速（自動回退 CPU）。

## 核心特色

- 純 JS Transformer 推論：Pre-RMSNorm、RoPE、多頭注意力與 GQA（`head_count_kv`）+ KV 快取、SwiGLU FFN、綁定或獨立 `output.weight`、決定性 `rng32`、Temperature + Top-K 取樣。
- 量化格式支援：原生解碼 `F32`、`F16`、`BF16`、`I8`（+ `.scale`）、`Q8_0`、`Q4_0`、`Q4_K`、`Q6_K`；單趟編碼匯出 `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`。
- OpenAI 相容對話引擎（`createEngine`）：`chat.completions.create({ messages, stream, ... })`、KV 前綴快取重用、Cache API 遠端模型快取（`fetchModel`），以及零依賴 WebGPU 計算著色器（支援 CPU 回退）。
- 硬體感知上限與邊緣設定（`probe` / `limits` / `edgeProfile`）：自動量測系統記憶體與顯示卡 VRAM（無 64 MB 固定上限），依邊緣、行動、桌面與工作站等級動態調整檔案、標頭、張量與上下文預算。
- 多模型載入器與虛擬執行期（`createMultiLoader` / `createVirtualRuntime`）：以單調時鐘實作嚴格 LRU 自動淘汰、延遲虛擬分頁、租戶 Token 配額以及多模型廣播（`broadcast`）。
- LLM 互連與外部 AI 網格（`createMesh` / `createExternalProvider`）：將多個本地 NanoJSLLM 模型與外部 AI（OpenAI / 相容介面、Ollama、Google Gemini、Anthropic Claude 或自訂函式）透過 `pipeline`、`debate`、`ensemble`（含裁判）與 `routeSmart` 容錯轉移鏈串接，內建斷路器（Circuit Breaker）。
- 零雙重掃描模型編輯器（`openEditor`）：記憶體 + IndexedDB 絕對備份金庫（CRC32 / SHA-256 驗證 + 復原/重做）、單趟權重統計與直方圖、幅度剪枝、重量化、刪層（自動重編索引）、Linear / SLERP 模型融合與單趟 `.gguf` ↔ `.safetensors` 互轉匯出。
- 縱深防禦安全性（[`SECURITY.md`](../SECURITY.md)）：
  - 讀取前即拒絕 `.pt`（ZIP）與 `.pkl` / `.bin`（pickle）。
  - 封鎖指向雲端中繼資料（`169.254.169.254`、`metadata.google.internal`）、本機／私網 IP、內嵌憑證 URL 與危險協定（`javascript:`、`data:`、`file:`）的 SSRF，並強制串流位元組上限（`reader.cancel()`）。
  - 清除 ANSI CSI/OSC 終端轉義序列（`termsafe`）並透過原子暫存檔寫入 CLI 輸出（`atomicio`）。
  - 阻擋原型鏈污染、僅以 `textContent` 渲染 DOM 並啟用嚴格 CSP + `no-referrer`，隨附 CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json)。


<!-- NANOJSLLM_LATEST_START -->
## 最新功能（全架構、Transformers.js/MicroGPT 相容、LoRA 差分切換、安全防劫持與行動裝置適配）

- 全架構與多模態: 支援 NVIDIA Nemotron-3.5 (nemotron_h_moe)、DFlash、Qwen4、LLM-jp 4.1、PLaMo-3、Inkling-2、Llama 2/3/4、Mistral/Mixtral (MoE)、Phi-3、Qwen 2/2.5/3/3.5、Gemma 2/3/4、LFM2/3、Granite 3/4/5 (Mamba-2)、BitNet b1.58、GPT-2、BERT、RWKV、GGUF `mmproj` 視覺與 WAV/Mel、28 種量化、OPFS 串流與 `llama2.c` (`parseLlama2C`)。
- 高階 API 與端側訓練: 提供 Transformers.js 相容 `pipeline()` / `AutoTokenizer` / `AutoModelForCausalLM` / `TextStreamer`，MicroGPT 相容 `Value` 自動微分與 `createMicroGPT()`，以及可攜式 LoRA 轉接器切換（`exportLoRA` / `applyLoRA`）。
- 效能與防劫持安全: 零配置 `pick()`、O(N log N) BPE、倒排索引離線 RAG、O(1) 語意快取（`createSemanticCache`）、注入防護（`createInjectionBarrier`）、加固版 `nanojsllm serve`（DNS 重綁定/CORS/Bearer/速率限制/SSRF 阻斷）與 `nanojsllm pack`。
- 行動裝置與工作階段保持（30 語言）: 自動偵測手機/平板/PC 與直橫向自動/開/關（`NanoLayout`），可選工作階段保持（`NanoSession`），共 116 套測試通過。
<!-- NANOJSLLM_LATEST_END -->
## 快速開始

### OpenAI 相容對話（Node.js / 瀏覽器 / Edge）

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

### LLM 互連與外部 AI 網格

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

// 接力管線：本地草稿 -> 外部 AI 審閱
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// 智慧容錯轉移：本地優先，失敗回退雲端
const smart = await mesh.routeSmart({ messages: [{ role: 'user', content: 'Hi' }] }, { preferLocal: true });
```

### CLI 工具（`bin/nanojsllm.mjs`）

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
```

## Web 頁面與一行嵌入套件

所有 Web 頁面皆內建 30 語言自動偵測 UI（`i18n.js`）與完整拖放上傳支援：

- [`index.html`](../index.html)：本地對話主畫面、URL/檔案載入、張量檢視與嵌入程式碼產生器。
- [`editor.html`](../editor.html)：模型編輯器，內建絕對備份金庫（記憶體 + IndexedDB）、單趟統計、重量化、刪層、Linear/SLERP 融合與單趟 `.gguf` / `.safetensors` 匯出。
- [`multi.html`](../multi.html)：多模型載入器、虛擬執行期工作台、外部 AI 連接器，以及 Broadcast / Pipeline / AI 辯論執行器。
- [`embed.html`](../embed.html) 與 [`embed-kit.js`](../embed-kit.js)：輕量可嵌入小工具與一行引入腳本。
- [`examples/browser-demo.html`](../examples/browser-demo.html)：極簡獨立瀏覽器範例。

### 一行嵌入（`embed-kit.js`）

```html
<!-- 行內小工具 -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- 右下角浮動按鈕 -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## 測試與驗證

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## 來源證明與簽章驗證

全部 27 個原始碼/HTML 檔案（47 層）與 3 個隨附模型（9 層）皆嵌入被動式、純 ASCII、採用 Ed25519 簽章的多層歸屬浮水印（`PROVENANCE.json`）。

- 作者：`kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## 作者

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 授權條款

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
