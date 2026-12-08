<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

言語: [English](../README.md) | 日本語 | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

外部依存ゼロの純 JavaScript 製 LLM 推論エンジン、モデルエディタ、ローカル／外部 AI 連携メッシュです。

ブラウザ、WebWorker、Node.js（CJS / ESM）、Bun、Deno、Cloudflare Workers で追加パッケージなし（[`sbom.cdx.json`](../sbom.cdx.json)）で動作します。WebGPU（85 本の遅延コンパイル WGSL パイプライン）、42 カーネルのインライン WASM SIMD128、ロックフリー並列 `WorkerPool` に対応し、非対応環境ではタイル化 CPU カーネルへ自動で切り替わります。

## 主な機能

| 分野 | 内容 |
| --- | --- |
| 対応モデル | NVIDIA Nemotron-3.5（`nemotron_h_moe` Mamba-2 + Attention + 非ゲート ReLU² MoE）& DFlash ブロック拡散ドラフタ（`dflash`）、Llama 2/3/4、Mistral/Ministral-3/Mixtral（MoE）、Phi-3、Qwen 2/2.5/3/3.5/4（`qwen4exp` Hyper-Connections + Gated DeltaNet + QK-Norm）、LLM-jp 4.1 Thinking（`qwen3moe` Harmony）、PLaMo-3-Translate（`plamo3`）、Inkling-2/Loop（`inkling2`）、Gemma 2/3/4（SWA/Global・K=V・GeGLU・128 Expert MoE）、DeepSeek V2/V3/R1（MLA）、LFM2/2.5/3（ShortConv + `lfm3vl` Vision）、Granite 3/4/5（Mamba-2 Hybrid）、PrismML `Ternary-Bonsai`（`PTQ1_0` + FWHT）、BitNet b1.58（`I2_S`）、GPT-2、BERT、RWKV |
| 量子化（実行可能 28 形式） | `F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`, `Q2_0_g64` |
| 形式・読み込み | `.gguf`（`-NNNNN-of-NNNNN` マルチシャード順次読込・ストリーミング・OPFS 対応）、`.safetensors`、`.photon` v1 階層コンテナ、`llama2.c .bin`、GGUF `mmproj` Vision（Pixtral / Qwen3-VL / LFM3-VL）、WAV / Log-Mel 音声 |
| 高速化・KV 圧縮 | 85 本の遅延コンパイル WebGPU WGSL（`Batch-4` / `Batch-16` タイル化 GEMM、融合 Add+RMS、2 段階 SRAM Top-64、GPU 常駐 MoE）、42 カーネルのインライン WASM SIMD128（`Q8xQ8`・`Batch-4`・WASM 常駐デコード）、`f16`/`q8`/`k8v4` KV キャッシュ、PHOTON 階層 KV 圧縮・ターンチェックポイント |
| API | OpenAI 互換 `createEngine`（`loadDraft`/`proposeDraft` DFlash・プロンプト参照投機検証）、Transformers.js 互換 `pipeline()` / `AutoTokenizer` / `AutoModelForCausalLM`、スクラッチ学習（`Value`, `createMicroGPT`） |
| モデル編集 | 1 パス `.gguf` / `.safetensors` 書き出し、メモリ＆IndexedDB バックアップ（CRC32/SHA-256）、Undo/Redo、再量子化・imatrix、層編集、Linear/SLERP/TIES/DARE マージ、LoRA / DoRA 差分学習＆切替（`finetuneLoRA`, `exportLoRA`, `applyLoRA`） |
| 連携・メディア | オフライン Hybrid RAG（BM25 + Dense + RRF + フォルダ一括読込）、O(1) LRU セマンティックキャッシュ、投機的デコード、マルチローダー、Adaptive Replica Pool、モデル会議（`createModelCouncil`）、音声入力・WAV 録音・TTS・カメラ連携（`createLiveMedia`） |
| セキュリティ | `.pt` / `.pkl` 事前拒否、AES-256-GCM 暗号化、5 層プロンプト／RAG／ツール乗っ取り防止（`createInjectionBarrier`）、隔離実行 `runJsSandboxAsync`、PII マスク（`createPrivacyFirewall`）、`nanojsllm serve` 防御と SSRF 遮断（[`SECURITY.md`](../SECURITY.md)） |

## 使い方

### クローン直後の起動（`npm install` 不要）

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# 同梱モデル (js-nano) で Node.js デモをすぐ実行
npm run demo

# Web UI をローカル起動（http://localhost:8000/index.html を開く）
npx http-server . -p 8000
# Python を使う場合: python -m http.server 8000
# サーバー不要で試す場合: NanoJSLLM-all.html をブラウザで直接開く
```

### `pipeline()`（Transformers.js 互換）

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI 互換チャット＋乗っ取り防止バリア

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
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
npx nanojsllm serve model/js-nano.q4_0.gguf --port 11435 --token my-secret --rpm 120
npx nanojsllm pack model/js-nano.q4_0.gguf offline-ai.html --title "Offline AI"
```

## Web 画面と 1 行埋め込み

全ページとも 30 言語完全対応（`i18n.js` 400 キー × 30 言語、フォールバックゼロ）、ページ遷移時ゼロアンロード保持（`NanoKeepAlive`）、スマホ／タブレット／PC 自動レイアウト（`NanoLayout`）、選択式セッション保持（`NanoSession`）、分割 GGUF / DFlash ドラッグ＆ドロップに対応しています。

- [`index.html`](../index.html): チャット＆自律コードエージェント、リアルタイムテレメトリ（tok/s・TPM・ETA・GPU 使用率・コンテキストゲージ）、分割 GGUF / DFlash / Vision mmproj 読込、フォルダ RAG、音声・カメラ連携、テンソル検査、埋め込みコード生成。
- [`chat.html`](../chat.html): コード／エージェントパネルを省いたチャット専用 UI（単一ファイル版 `NanoJSLLM-chat.html` 同梱）。
- [`editor.html`](../editor.html): バックアップ、統計、再量子化、層削除、マージ、LoRA / DoRA 追加学習に対応したモデルエディタ。
- [`multi.html`](../multi.html): マルチモデル仮想ページング、外部 AI 接続、Broadcast / Pipeline / 討論、モデル会議。
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): 埋め込み用ウィジェットと 1 行導入スクリプト。
- [`examples/browser-demo.html`](../examples/browser-demo.html): 最小構成のブラウザサンプル。

## 単一ファイル版とモジュール分割版

単一ファイル版（`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`）と、必要な機能だけ読み込むサブパス分割版（`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`）を選べます。

```bash
npm run build
```

## テスト・ベンチマーク

```bash
npm test                  # 全 116 テストスイート
npm run verify:bindings   # 公開 API・WGSL 静的結合検証
npm run eval              # 日英回答品質評価
npm run bench             # 推論速度・量子化精度ベンチマーク
npm run demo              # Node.js デモ
npm run verify:watermark  # Ed25519 署名検証
```

同梱モデルでの CPU 推論速度（`npm run bench`、`goldenMaxErr = 0`）：

| モデル | Prefill | Decode |
| --- | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 tok/s | 444.6 tok/s |
| `js-nano.safetensors` | 308.3 tok/s | 278.9 tok/s |
| `js-nano.q8_0.gguf` | 280.9 tok/s | 265.8 tok/s |

## 署名と検証

ソース／HTML 27 ファイル（47 層）と同梱モデル 3 ファイル（9 層）に、ASCII 形式の Ed25519 署名透かし（`PROVENANCE.json`）が入っています。

- バージョン: `1.2.0`（`2026-12-09`、詳細は [`RELEASE_NOTES.md`](../RELEASE_NOTES.md)・[`CHANGELOG.md`](../CHANGELOG.md)・[`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md)）
- 作者: `kk9287lo`（別名: `Phoenix_APT`）
- Build ID: `b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 公開鍵: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## 開発を支援する

NanoJSLLM の開発を応援していただける場合は、Ko-fi からご支援いただけます: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## ライセンス

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
