<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

語言: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

零依賴純 JavaScript LLM 執行期、模型編輯器及本機／外部網格，並搭配 100% 零 Node 純 Rust 多 GPU 引擎（`nanojsllm-shell`）與零作業系統 `#![no_std]` 裸機 UEFI AI 電腦（`BOOTX64.EFI`）。

可在瀏覽器、WebWorker、Node.js（CJS / ESM）、Bun、Deno 與 Cloudflare Workers 中無外部執行期套件運行（[`sbom.cdx.json`](../sbom.cdx.json)），亦可在 Windows、Linux、macOS、Docker 與裸機 x86_64 UEFI 韌體上以 0 Chrome、0 Node.js、0 外部 Cargo crate 完全獨立運作。Pure-JS 支援可選的 WebGPU 加速（85 條延遲編譯 WGSL 管線）、42 個內嵌 WASM SIMD128 核心與無鎖多核 `WorkerPool`，並可在無加速環境自動平順回退至分塊 CPU 核心。

## 核心能力

| 領域 | 詳情 |
| --- | --- |
| 模型架構 | 針對未知與未來 Transformer 及混合架構的架構無關結構自動偵測（LayerNorm / RMSNorm、Parallel Attn+FFN、Dual MoE+Dense FFN、逐層 NoPE、拆分 2D / 3D MLA、綁定 K=V、QK / V-Norm、向量 LayerScale、linear / FFN / router / head 偏置），並經實測支援 DeepSeek-V4.1（282.85 GB 7 分片 MLA+DSA+Engram+1,024 MoE）、NemoChonk-95B（MQA+Delta-Product+512 MoE）、Muse-Glimmer-30B ATEM（`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"` / `"joyai-llm"` `\p{N}{1,3}` BPE 預分詞器 + UTF-8 安全的 `ReasoningBudgetGuard` + 無死鎖 `CompositeConstraint`，於 13.44 GB `GSQ-RCO-IQ3_S` 上以 `49/52L + Head GPU` Split-Resident 實測高達 `11.22 tok/s`）、原生 `qwen4exp`（Hyper-Connections、QSA `kpool=4`、GDN `sigmoid`、PLE N-Gram）、`INK2LAT2` / `CISA` 聯合 KV 潛在注意力 + `Ink2RoutingConveyor`、NVIDIA Nemotron-3.5（`nemotron_h_moe`、`Bolt-E4B`、`Lightning-30B`）與 GPU 常駐 `DFlash` / `DFlash-2`、Edama-petit-31B、Loyal-6GB（`qwen35`）、Llama 2/3/4、Mistral / Ministral-3 / Mixtral、Phi-3/4、Qwen 2/2.5/3/3.5/4、LLM-jp 4.1 Thinking、MiniCPM5 MoE、PLaMo-3、Inkling-2 / Loop、Gemma 2/3/4、DeepSeek V2/V3/R1、LFM2/2.5/3、Granite 3/4/5、PrismML `Ternary-Bonsai`（`PTQ1_0` + FWHT）、BitNet b1.58（`I2_S`）、GPT-2、BERT、RWKV（Pure-JS 與 Pure-Rust 皆支援） |
| 量化（39 種 GGUF 格式） | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`（支援伴隨 `.scale` / `.input_scale` 張量）、`FQ4_G256`, `Q2_0_g64` 等共 39 種 GGUF 量化格式（15 種可編碼 dtype + 9 種混合精度 `QUANT_RECIPES`；UEFI 原生支援 `21` 種 `#![no_std]` dtype） |
| 格式與儲存 | `.gguf`（含多分片 `-NNNNN-of-NNNNN` 串流載入與 OPFS）、`.safetensors`、`.photon` v1 階層容器、`llama2.c .bin`、Pure-JS 與 Pure-Rust GGUF `mmproj` 視覺（`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL，零外部 crate 的 PNG / BMP / PPM 解碼器）、WAV / Log-Mel 音訊 |
| 加速與 KV 快取 | Pure-JS: 85 條延遲編譯 WebGPU WGSL 管線、42 個內嵌 WASM SIMD128 核心、無鎖 `WorkerPool`；Pure-Rust 零外部 crate 多 GPU: NVIDIA CUDA PTX 7.0（`dp4a`、全部 7 個原生 IQ 網格 PTX 7.0 核心 `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`、含雙列 AVX2 `IQ3_XXS` / `IQ4_XS` 的部分層 `Split-Resident` 零同步 GPU + 雙列 AVX2 CPU 卸載 `0..split_l` + `Head` GPU、Windows WDDM `ullAvailPageFile` 提交感知顯存治理、SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`、硬體 Tensor Core MMA `m16n8k16`、非同步 `copy_stream`、拆分常駐／動態的 8 級 `CRF-LRU` MoE 顯存庫、跨層 `Q4O3` 路由預言機、CUDA Graph Capture）、Vulkan 1.1+ SPIR-V 1.3 Compute（AMD / Intel / NVIDIA）、Apple Metal MSL（macOS）、AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd；零 OOM 延遲依 512-Token 分片擴展的 CPU `KvCache`（GPU 常駐層佔用 `0` CPU 位元組）+ BasinKV 4.5-bit `NVFP4` 分層 KV 快取 + `SPHERE_INT4` 冷區塊索引 + CUDA `NVFP4` 延遲分片（lazy slabs）、`f16` / `q8` / `k8v4` KV 快取與 `NJKV2` SSD KV 快照 |
| 高階 API、訓練與 MCP | 相容 OpenAI 的 `createEngine` 與 `--serve`（Continuous Batching `GET /v1/batch/stats`、原生 `tools` / `tool_calls`、零停頓 2 秒 NVML 遙測 `/v1/telemetry`、`/betelgeuse/telemetry`、經驗證的 `POST /v1/telemetry/profile`；投機解碼套件：依插槽隔離的 `NgramModPool`、`NgramMapK4V`、`CodePhaseGate`、`DFlash-2` 2 階卷積 + 雙線性選擇器 + 2304 環形緩衝、`DSparkMarkovHead`、`SoloSpec` `3D+2`、`ChainedSpecDrafter` 與精確機率驗證）、MCP 2025-03-26 伺服器與用戶端（`--mcp-server`、`POST /mcp`、`nanojsllm mcp-server`、`createMcpClient`）、Pure-Rust QLoRA / DoRA 訓練器（`--train-lora`，AdamW + RSLoRA + LoRA+ + PEFT / GGUF 匯出）、相容 Transformers.js 的 `pipeline()`、從零訓練（`Value`, `createMicroGPT`） |
| 模型編輯器 | 單趟及超過 2 GB 串流 `.gguf` / `.safetensors`（`F32` / `F16` / `BF16` / `FP8` + 分片）匯出、記憶體與 IndexedDB 備份（CRC32 / SHA-256）、復原／重做、15 種 dtype + 9 種配方的重新量化與 imatrix、層編輯與 `frankenmerge`、Linear / SLERP / TIES / DARE / Model Stock / DELLA 合併、SVD `extractLoRA`、`abliterate`、`inspectLoRA`、`diffModels`、可攜式 LoRA / DoRA（`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`）與非破壞性執行期 Multi-LoRA / DoRA 熱疊加 |
| 多模型與即時媒體 | 離線混合 RAG（BM25 + Dense + RRF + 資料夾載入器）、O(1) LRU 語意快取、投機解碼、多模型載入器、自適應副本池、Model Council（`createModelCouncil`）、語音輸入 / WAV 錄音 / TTS / 攝影機（`createLiveMedia`） |
| 安全性 | 解析前拒絕 `.pt` / `.pkl`、AES-256-GCM 模型加密、5 層提示詞／RAG／工具注入屏障（`createInjectionBarrier`）、域隔離 `runJsSandboxAsync`、PII 隱私防火牆（`createPrivacyFirewall`）、防符號連結劫持的依使用者隔離 `EndpointRegistryGuard`、91 項缺陷多輪對抗式紅隊稽核強化（含 CUDA 裝置指標對齊／空指標守衛、CPUID 遮罩批次 SIMD、`KvCache::copy_prefix_from` 陳舊 KV 截斷、跨 `mem.grow` 的獨立 JS 堆積 `f16Tbl`）、強化的 `nanojsllm serve` / MCP / Pure-Rust 工作區（阻擋符號連結、ADS 與保留裝置名稱、受限沙箱、本機回環 SSRF / CRLF 防護、僅限 HTTPS 的原子更新）以及 PE32+ / GPT / FAT32 / SHA-256 UEFI 驗證（[`SECURITY.md`](../SECURITY.md)） |

## 快速開始

### 複製後本機試用（不需 `npm install`）

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# 使用內附的 js-nano 模型執行 Node.js 範例
npm run demo

# 或啟動本機靜態伺服器以使用 Web UI（開啟 http://localhost:8000/index.html）
npx http-server . -p 8000
# 替代方式: python -m http.server 8000
# 或不啟動伺服器直接在瀏覽器開啟 NanoJSLLM-all.html
```

### `pipeline()`（相容 Transformers.js）

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### 附帶注入屏障的 OpenAI 相容對話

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

## Web UI 與嵌入套件

所有頁面皆具備完整的 30 語言在地化（`i18n.js` 內含 449 個鍵 x 30 種語言，零回退）、不卸載頁面保活（`NanoKeepAlive`）、手機／平板／桌面響應式版面（`NanoLayout`）、可選工作階段持久化（`NanoSession`），以及多分片 / DFlash / Vision / LoRA 拖放載入。

- [`index.html`](../index.html): 完整工作區，整合對話與自主程式碼代理模式、即時遙測列（tok/s、TPM、ETA、GPU 使用率、上下文儀表）、多分片 / DFlash / Vision mmproj 載入器、資料夾 RAG、語音／攝影機媒體、張量檢視器與嵌入程式碼產生器。
- [`chat.html`](../chat.html): 精簡純對話介面，不含程式碼／代理面板（同時打包為離線單檔 `NanoJSLLM-chat.html`）。
- [`editor.html`](../editor.html): 單趟模型編輯器，提供備份、統計、重新量化、層移除、合併與 LoRA / DoRA 微調。
- [`multi.html`](../multi.html): 多模型虛擬分頁、外部 AI 連接器、Broadcast / Pipeline / Debate 與 Model Council。
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): 精巧可嵌入元件與單行載入腳本。
- [`examples/browser-demo.html`](../examples/browser-demo.html): 最小化獨立瀏覽器範例。

## 單檔或模組化匯入

可匯入單檔封裝（`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`）或個別子路徑模組（`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`）。

```bash
npm run build
```

## 零 Node 純 Rust 原生與裸機 UEFI（`nanojsllm-shell` / `BOOTX64.EFI`）

在 0 Node.js、0 Chrome、0 外部 Cargo crate 的環境下執行完整的 7 分頁桌面瀏覽器引擎、推論 CLI、OpenAI 伺服器、MCP 2025-03-26 伺服器、QLoRA / DoRA 訓練器、本機 RAG / Workspace / Editor / Council 網格，以及 `#![no_std]` 裸機 UEFI OS 映像建置器（`BOOTX64.EFI`，`700 KB` Linux / `901 KB` Windows PE32+，`21` 種 `#![no_std]` dtype，通用多廠商裸機 PCIe GPU 引擎、統一鍵盤 `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`、滑鼠/觸控 `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse，以及 `EFI_USB_IO_PROTOCOL` 即時列舉 + 開機後 USB 熱插拔重掃）（已於 Windows、未安裝 `node` 的 Linux x86_64 Docker 及雙 GPU + xHCI USB/PS2 即時 QEMU / OVMF UEFI 韌體開機驗證；完整的 USB / QEMU / Docker 開機步驟與 Ring-0 指令指南請參閱 [`shell/README.md`](../shell/README.md) 與 [`uefi/README.zh-TW.md`](uefi/README.zh-TW.md)）：

```bash
./nanojsllm-shell                                         # 7 分頁 30 語言 Win32 GUI / Unix TUI（0 Chrome，0 Node）
./nanojsllm-shell --smoke-test                            # 驗證 7 分頁、30 語言、chrome_procs=0、node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # 純 Rust 編譯 BOOTX64.EFI + 已驗證 GPT/FAT32 ESP 映像（0 Node）
./nanojsllm-shell --rebuild                               # 純 Rust 實作的 src/*.js -> nanojsllm.js 打包器（0 Node）
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## 測試與效能基準

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 項純 Rust 單元與文件測試（101 lib + 11 bin + 1 doc，RUSTFLAGS="-D warnings" 下零警告，0 Node）
cargo test --manifest-path uefi/Cargo.toml   # 13 項 #![no_std] 裸機 UEFI 測試（21 種 #![no_std] dtype、SIMD/GPU/Input/USB/PS2/ATEM/engine/driver，零警告）
npm test                                     # 129 套 JS 測試套件 + 126 項匯出靜態繫結檢查 + 85 條延遲編譯 WGSL 管線 + MCP 測試
npm run test:diff                            # 三層跨執行期 Golden Logits 差分驗證（js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6）
npm run verify:bindings                      # CJS / ESM / 子路徑 / d.ts / WGSL 靜態繫結檢查
npm run eval                                 # 日英雙語品質評測
npm run bench                                # 推論速度與量化準確度測試
npm run demo                                 # 可選 Node.js 範例
npm run verify:watermark                     # 29 個檔案（53 層）Ed25519 來源浮水印驗證
```

內附模型參考 CPU 吞吐量（`goldenMaxErr = 0`）：

| 模型 | JS CPU Prefill / Decode（`npm run bench`） | 純 Rust 原生（`--native-run`，0 Node） | 裸機 UEFI（`BOOTX64.EFI`，OVMF） |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s（Win） / 3,122.7 tok/s（Linux Docker，10.1 MB RSS） | 載入 293.3 ms，總 RAM 8 MB（0 OS） |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## 來源驗證（Provenance）

全部 29 個原始碼／HTML 檔案（53 層）與 3 個內附模型（9 層）均內嵌被動式 ASCII Ed25519 浮水印（`PROVENANCE.json`）：

- 版本: `v2.0.0`（`2026-12-23`，請參閱 [`RELEASE_NOTES.md`](../RELEASE_NOTES.md)、[`CHANGELOG.md`](../CHANGELOG.md) 與 [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md)）
- 作者: `kk9287lo`（又名 `Phoenix_APT`）
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 公鑰: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## 贊助支持

若 NanoJSLLM 對您有所幫助，歡迎透過 Ko-fi 支持持續開發: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 授權條款

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
