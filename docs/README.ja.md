<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

言語: [English](../README.md) | 日本語 | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

外部依存ゼロの純 JavaScript 製 LLM ランタイム、モデルエディタ、ローカル／外部メッシュです。さらに 100% Zero-Node・純 Rust 製のマルチ GPU エンジン（`nanojsllm-shell`）と、OS 不要の `#![no_std]` ベアメタル UEFI AI コンピュータ（`BOOTX64.EFI`）を備えています。

ブラウザ、WebWorker、Node.js（CJS / ESM）、Bun、Deno、Cloudflare Workers で外部ランタイムパッケージなし（[`sbom.cdx.json`](../sbom.cdx.json)）で動作します。また、Windows、Linux、macOS、Docker、ベアメタル x86_64 UEFI ファームウェア上で、Chrome 0、Node.js 0、外部 Cargo クレート 0 の完全スタンドアロン実行にも対応します。Pure-JS では任意の WebGPU アクセラレーション（85 本の遅延コンパイル WGSL パイプライン）、42 個のインライン WASM SIMD128 カーネル、ロックフリーなマルチコア `WorkerPool` を使用し、非対応環境ではタイル化 CPU カーネルへ自動でフォールバックします。

## 主な機能

| 分野 | 詳細 |
| --- | --- |
| アーキテクチャ | 未知・将来の Transformer およびハイブリッド向けのアーキテクチャ非依存な構造自動検出（LayerNorm / RMSNorm、Parallel Attn+FFN、Dual MoE+Dense FFN、レイヤーごとの NoPE、分割 2D / 3D MLA、共有 K=V、QK / V-Norm、ベクトル LayerScale、linear / FFN / router / head バイアス）、加えて DeepSeek-V4.1（282.85 GB 7 シャード MLA+DSA+Engram+1,024 MoE）、NemoChonk-95B（MQA+Delta-Product+512 MoE）、Muse-Glimmer-30B ATEM（`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"` / `"joyai-llm"` `\p{N}{1,3}` BPE プリトークナイザ + UTF-8 安全な `ReasoningBudgetGuard` + デッドロックフリー `CompositeConstraint`、13.44 GB `GSQ-RCO-IQ3_S` 上の `49/52L + Head GPU` Split-Resident で最大 `11.22 tok/s` を実測検証）、ネイティブ `qwen4exp`（Hyper-Connections、QSA `kpool=4`、GDN `sigmoid`、PLE N-Gram）、`INK2LAT2` / `CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`、NVIDIA Nemotron-3.5（`nemotron_h_moe`、`Bolt-E4B`、`Lightning-30B`）および GPU 常駐 `DFlash` / `DFlash-2`、Edama-petit-31B、Loyal-6GB（`qwen35`）、Llama 2/3/4、Mistral / Ministral-3 / Mixtral、Phi-3/4、Qwen 2/2.5/3/3.5/4、LLM-jp 4.1 Thinking、MiniCPM5 MoE、PLaMo-3、Inkling-2 / Loop、Gemma 2/3/4、DeepSeek V2/V3/R1、LFM2/2.5/3、Granite 3/4/5、PrismML `Ternary-Bonsai`（`PTQ1_0` + FWHT）、BitNet b1.58（`I2_S`）、GPT-2、BERT、RWKV の検証済みサポート（Pure-JS および Pure-Rust 両対応） |
| 量子化（39 種の GGUF 形式） | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`（コンパニオン `.scale` / `.input_scale` 対応）, `FQ4_G256`, `Q2_0_g64` など計 39 種の GGUF 量子化形式（エンコード可能 dtype 15 種 + 混合精度 `QUANT_RECIPES` 9 種、`#![no_std]` UEFI では 21 dtype 対応） |
| 形式・ストレージ | `.gguf`（マルチシャード `-NNNNN-of-NNNNN` ストリーミングおよび OPFS 対応）、`.safetensors`、`.photon` v1 階層コンテナ、`llama2.c .bin`、Pure-JS および Pure-Rust の GGUF `mmproj` Vision（`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL、外部クレートなしの PNG / BMP / PPM デコーダ）、WAV / Log-Mel 音声 |
| 高速化・KV キャッシュ | Pure-JS: 85 本の遅延コンパイル WebGPU WGSL パイプライン、42 個のインライン WASM SIMD128 カーネル、ロックフリー `WorkerPool`。Pure-Rust 外部クレートゼロ・マルチ GPU: NVIDIA CUDA PTX 7.0（`dp4a`、全 7 種のネイティブ IQ グリッド PTX 7.0 カーネル `IQ1_S` / `IQ1_M` / `IQ2_XXS` / `IQ2_XS` / `IQ2_S` / `IQ3_XXS` / `IQ3_S`、2 行 AVX2 `IQ3_XXS` / `IQ4_XS` を含む部分レイヤー `Split-Resident` ゼロ同期 GPU + 2 行 AVX2 CPU オフロード `0..split_l` + `Head` GPU、Windows WDDM `ullAvailPageFile` コミット認識型 VRAM ガバナンス、SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`、FP16 MMA `m16n8k16`、CUDA Graph Capture）、非同期 `copy_stream`、分割型 Permanent / Dynamic 8-Class `CRF-LRU` MoE VRAM バンク、クロスレイヤー `Q4O3` Routing Oracle、Vulkan 1.1+ SPIR-V 1.3 Compute（AMD / Intel / NVIDIA）、Apple Metal MSL（macOS）、AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd。ゼロ OOM の遅延 512 トークン・スラブ拡張 CPU `KvCache`（GPU 常駐レイヤーでの CPU 消費 `0` バイト）+ BasinKV 4.5-bit `NVFP4` 階層型 KV キャッシュ + `SPHERE_INT4` コールドブロック索引 + CUDA `NVFP4` 遅延スラブ、`f16` / `q8` / `k8v4` KV キャッシュおよび `NJKV2` SSD KV スナップショット |
| 高レベル API・学習・MCP | OpenAI 互換 `createEngine` および `--serve`（Continuous Batching `GET /v1/batch/stats`、ネイティブ `tools` / `tool_calls`、ゼロストール 2 秒 NVML テレメトリ `/v1/telemetry`、`/betelgeuse/telemetry`、認証付き `POST /v1/telemetry/profile`）、投機的デコーディングスイート（スロット別 `NgramModPool`、`NgramMapK4V`、`CodePhaseGate`、`DFlash-2` 2 段畳み込み + 双線形セレクタ + 2304 リング、`DSparkMarkovHead`、`SoloSpec` `3D+2`、`ChainedSpecDrafter`、厳密確率検証）、MCP 2025-03-26 サーバー＆クライアント（`--mcp-server`、`POST /mcp`、`nanojsllm mcp-server`、`createMcpClient`）、Pure-Rust QLoRA / DoRA トレーナー（`--train-lora`、AdamW + RSLoRA + LoRA+ + PEFT / GGUF エクスポート）、Transformers.js 互換 `pipeline()`、スクラッチ学習（`Value`, `createMicroGPT`） |
| モデルエディタ | 単一パスおよび 2 GB 超ストリーミング `.gguf` / `.safetensors`（`F32` / `F16` / `BF16` / `FP8` + シャード分割）エクスポート、メモリ＆IndexedDB バックアップ（CRC32 / SHA-256）、Undo / Redo、15 種 dtype + 9 種レシピの再量子化および imatrix、レイヤー編集と `frankenmerge`、Linear / SLERP / TIES / DARE / Model Stock / DELLA マージ、SVD `extractLoRA`、`abliterate`、`inspectLoRA`、`diffModels`、ポータブル LoRA / DoRA（`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`）および非破壊ランタイム Multi-LoRA / DoRA ホットスタック |
| マルチモデル・ライブメディア | オフラインハイブリッド RAG（BM25 + Dense + RRF + フォルダローダー）、O(1) LRU セマンティックキャッシュ、投機的デコーディング、マルチモデルローダー、Adaptive Replica Pool、Model Council（`createModelCouncil`）、音声入力 / WAV 録音 / TTS / Web カメラ（`createLiveMedia`） |
| セキュリティ | パース前に `.pt` / `.pkl` を拒否、AES-256-GCM モデル暗号化、5 層プロンプト / RAG / ツールインジェクション防御（`createInjectionBarrier`）、レルム分離 `runJsSandboxAsync`、PII ファイアウォール（`createPrivacyFirewall`）、シンボリックリンク安全なユーザー別 `EndpointRegistryGuard`、91 バグのマルチパス敵対的レッドチーム監査パス（CUDA デバイスポインタのアライメント / NULL ガード、CPUID マスク付きバッチ SIMD、`KvCache::copy_prefix_from` での古い KV 切り詰め、`mem.grow` を跨ぐ独立 JS ヒープ `f16Tbl` を含む）、堅牢化された `nanojsllm serve` / MCP / Pure-Rust ワークスペース（シンボリックリンク、ADS、予約デバイス名ブロック、制限付きサンドボックス、ループバック SSRF / CRLF 防御、HTTPS 専用アトミック更新）および PE32+ / GPT / FAT32 / SHA-256 UEFI 検証（[`SECURITY.md`](../SECURITY.md)） |

## クイックスタート

### クローン後にローカルで試す（`npm install` 不要）

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# 同梱の js-nano モデルで Node.js デモを実行
npm run demo

# または Web UI 用のローカル静的サーバーを起動（http://localhost:8000/index.html を開く）
npx http-server . -p 8000
# 代替手段: python -m http.server 8000
# もしくはサーバーなしで NanoJSLLM-all.html をブラウザで直接開く
```

### `pipeline()`（Transformers.js 互換）

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### インジェクション防御付き OpenAI 互換チャット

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

## Web UI・埋め込みキット

すべてのページで 30 言語の完全ローカライズ（`i18n.js` に 449 キー x 30 言語、フォールバックゼロ）、アンロードしないページ常駐（`NanoKeepAlive`）、スマートフォン / タブレット / デスクトップ向けレスポンシブレイアウト（`NanoLayout`）、任意のセッション永続化（`NanoSession`）、マルチシャード / DFlash / Vision / LoRA のドラッグ＆ドロップ読み込みに対応しています。

- [`index.html`](../index.html): チャット＆自律コードエージェントモード、ライブテレメトリリボン（tok/s、TPM、ETA、GPU 使用率、コンテキストゲージ）、マルチシャード / DFlash / Vision mmproj ローダー、フォルダ RAG、音声 / カメラメディア、テンソルインスペクタ、埋め込みコードジェネレータを備えたフルワークスペース。
- [`chat.html`](../chat.html): コード / エージェントパネルを省いたシンプルなチャット専用 UI（オフライン単一ファイル版 `NanoJSLLM-chat.html` としても同梱）。
- [`editor.html`](../editor.html): バックアップ、統計情報、再量子化、レイヤー削除、マージ、LoRA / DoRA ファインチューニングを備えた単一パスモデルエディタ。
- [`multi.html`](../multi.html): マルチモデル仮想ページング、外部 AI コネクタ、Broadcast / Pipeline / Debate、Model Council。
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): コンパクトな埋め込みウィジェットと 1 行ローダースクリプト。
- [`examples/browser-demo.html`](../examples/browser-demo.html): 最小構成のスタンドアロンブラウザデモ。

## 単一ファイルまたはモジュール単位のインポート

単一ファイルバンドル（`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`）または個別のサブパス（`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`）をインポートできます。

```bash
npm run build
```

## Zero-Node 純 Rust ネイティブ＆ベアメタル UEFI（`nanojsllm-shell` / `BOOTX64.EFI`）

7 タブ構成のデスクトップブラウザエンジン、推論 CLI、OpenAI サーバー、MCP 2025-03-26 サーバー、QLoRA / DoRA トレーナー、ローカル RAG / Workspace / Editor / Council メッシュ、さらに `#![no_std]` ベアメタル UEFI OS イメージビルダー（`BOOTX64.EFI`、Linux 700 KB / Windows PE32+ 901 KB、21 dtype `#![no_std]`、汎用マルチベンダー ベアメタル PCIe GPU エンジン、統合キーボード `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`、マウス／タッチ `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse、および `EFI_USB_IO_PROTOCOL` ライブ列挙＋起動後 USB ホットプラグ再スキャン）のすべてを、Node.js 0、Chrome 0、外部 Cargo クレート 0 で実行できます（Windows、Node 不在の Linux x86_64 Docker、およびデュアル GPU＋xHCI USB/PS2 実機 QEMU / OVMF UEFI ファームウェア起動で検証済み。詳しい使い方・USB 実機起動・QEMU/Docker 手順・全 Ring-0 コマンドは [`shell/README.md`](../shell/README.md) および [`uefi/README.ja.md`](uefi/README.ja.md) を参照してください）。

```bash
./nanojsllm-shell                                         # 7 タブ 30 言語 Win32 GUI / Unix TUI（Chrome 0、Node 0）
./nanojsllm-shell --smoke-test                            # 7 タブ、30 言語、chrome_procs=0、node_procs=0 を検証
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # 純 Rust で BOOTX64.EFI をコンパイル + 検証済み GPT/FAT32 ESP イメージ生成（Node 0）
./nanojsllm-shell --rebuild                               # 純 Rust 製 src/*.js -> nanojsllm.js バンドラー（Node 0）
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## テスト・ベンチマーク

```bash
cargo test --manifest-path shell/Cargo.toml  # 純 Rust テスト 113 件（lib 101 + bin 11 + doc 1、RUSTFLAGS="-D warnings" で警告 0、Node 0）
cargo test --manifest-path uefi/Cargo.toml   # #![no_std] ベアメタル UEFI テスト 13 件（21 dtype #![no_std]、ATEM 対応、警告 0）
npm test                                     # JS テストスイート 129 件 + 126 静的エクスポート検証 + 85 遅延 WGSL パイプライン + MCP テスト
npm run test:diff                            # 3 層 Golden Logits クロスランタイム差分検証（js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6）
npm run verify:bindings                      # CJS / ESM / サブパス / d.ts / WGSL 静的バインディング検証
npm run eval                                 # 日英バイリンガル品質評価
npm run bench                                # 推論速度および量子化精度ベンチマーク
npm run demo                                 # 任意の Node.js デモ
npm run verify:watermark                     # 29 ファイル（53 層）Ed25519 ウォーターマーク来歴検証
```

同梱モデルでの参考 CPU スループット（`goldenMaxErr = 0`）:

| モデル | JS CPU Prefill / Decode（`npm run bench`） | 純 Rust ネイティブ（`--native-run`、Node 0） | ベアメタル UEFI（`BOOTX64.EFI`、OVMF） |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s（Win） / 3,122.7 tok/s（Linux Docker、10.1 MB RSS） | 読み込み 293.3 ms、総 RAM 8 MB（OS 0） |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## 来歴（プロベナンス）

全 29 個のソース／HTML ファイル（53 層）および同梱 3 モデル（9 層）にパッシブ ASCII Ed25519 ウォーターマーク（`PROVENANCE.json`）が埋め込まれています。

- バージョン: `v2.0.0`（`2026-12-23`、[`RELEASE_NOTES.md`](../RELEASE_NOTES.md)、[`CHANGELOG.md`](../CHANGELOG.md)、[`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md) を参照）
- 作者: `kk9287lo`（別名 `Phoenix_APT`）
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Ed25519 公開鍵: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## サポート

NanoJSLLM がお役に立ちましたら、Ko-fi での継続的な開発支援をご検討ください: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## ライセンス

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
