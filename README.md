<p align="center"><img src="assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Languages: English | [日本語](docs/README.ja.md) | [简体中文](docs/README.zh-CN.md) | [繁體中文](docs/README.zh-TW.md) | [한국어](docs/README.ko.md) | [Español](docs/README.es.md) | [Français](docs/README.fr.md) | [Deutsch](docs/README.de.md) | [Italiano](docs/README.it.md) | [Português](docs/README.pt.md) | [Русский](docs/README.ru.md) | [العربية](docs/README.ar.md) | [हिन्दी](docs/README.hi.md) | [Bahasa Indonesia](docs/README.id.md) | [Tiếng Việt](docs/README.vi.md) | [ไทย](docs/README.th.md) | [Türkçe](docs/README.tr.md) | [Nederlands](docs/README.nl.md) | [Polski](docs/README.pl.md) | [Українська](docs/README.uk.md) | [Svenska](docs/README.sv.md) | [Dansk](docs/README.da.md) | [Suomi](docs/README.fi.md) | [Norsk](docs/README.nb.md) | [Čeština](docs/README.cs.md) | [Ελληνικά](docs/README.el.md) | [עברית](docs/README.he.md) | [فارسی](docs/README.fa.md) | [Română](docs/README.ro.md) | [Magyar](docs/README.hu.md)

Zero-dependency pure JavaScript LLM runtime, model editor, and local/external mesh.

Runs in browsers, WebWorkers, Node.js (CJS/ESM), Bun, Deno, and Cloudflare Workers without external runtime packages ([`sbom.cdx.json`](sbom.cdx.json)). Uses optional WebGPU acceleration (85 lazy-compiled WGSL pipelines), 42 inline WASM SIMD128 kernels, and a lock-free multi-core `WorkerPool`, falling back cleanly to tiled CPU kernels automatically.

## Capabilities

| Area | Details |
| --- | --- |
| Architectures | NVIDIA Nemotron-3.5 (`nemotron_h_moe` Mamba-2 + Attention + non-gated ReLU² MoE) & DFlash block-diffusion drafter (`dflash`), Llama 2/3/4, Mistral/Ministral-3/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5/4 (`qwen4exp` Hyper-Connections + Gated DeltaNet + QK-Norm), LLM-jp 4.1 Thinking (`qwen3moe` Harmony), PLaMo-3-Translate (`plamo3`), Inkling-2/Loop (`inkling2`), Gemma 2/3/4 (SWA/Global, K=V, GeGLU, 128-Expert MoE), DeepSeek V2/V3/R1 (MLA), LFM2/2.5/3 (ShortConv + `lfm3vl` Vision), Granite 3/4/5 (Mamba-2 Hybrid), PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV |
| Quantization (28 executable formats) | `F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`, `Q2_0_g64` |
| Formats & Storage | `.gguf` (including multi-shard `-NNNNN-of-NNNNN` streaming & OPFS), `.safetensors`, `.photon` v1 hierarchical containers, `llama2.c .bin`, GGUF `mmproj` Vision (Pixtral / Qwen3-VL / LFM3-VL), WAV/Log-Mel audio |
| Acceleration & KV | 85 lazy-compiled WebGPU WGSL pipelines (`Batch-4` / `Batch-16` tiled GEMM, fused Add+RMS, 2-stage SRAM Top-64, GPU-resident MoE), 42 inline WASM SIMD128 kernels (`Q8xQ8`, `Batch-4`, WASM-resident decode), `f16`/`q8`/`k8v4` KV-cache, PHOTON hierarchical KV compaction & turn checkpoints |
| High-Level APIs | OpenAI-compatible `createEngine` (with `loadDraft`/`proposeDraft` DFlash & prompt-lookup speculative verification), Transformers.js-compatible `pipeline()` / `AutoTokenizer` / `AutoModelForCausalLM`, scratch training (`Value`, `createMicroGPT`) |
| Model Editor | Single-pass `.gguf` / `.safetensors` export, memory & IndexedDB backup (CRC32/SHA-256), Undo/Redo, re-quantization & imatrix, layer editing, Linear/SLERP/TIES/DARE merge, portable LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`) |
| Multi-Model & Live Media | Offline Hybrid RAG (BM25 + Dense + RRF + folder loader), O(1) LRU Semantic Cache, Speculative Decoding, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), voice input/WAV recording/TTS/webcam (`createLiveMedia`) |
| Security | Rejects `.pt` / `.pkl` before parsing, AES-256-GCM model encryption, 5-layer prompt/RAG/tool injection barrier (`createInjectionBarrier`), realm-isolated `runJsSandboxAsync`, PII firewall (`createPrivacyFirewall`), hardened `nanojsllm serve` and SSRF guard ([`SECURITY.md`](SECURITY.md)) |

## Quick Start

### Try locally after cloning (zero `npm install` required)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Run the Node.js demo with the bundled js-nano model
npm run demo

# Or start a local static server for the Web UI (open http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternative: python -m http.server 8000
# Or open NanoJSLLM-all.html directly in a browser without a server
```

### `pipeline()` (Transformers.js-compatible)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-compatible chat with injection barrier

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
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
npx nanojsllm serve model/js-nano.q4_0.gguf --port 11435 --token my-secret --rpm 120
npx nanojsllm pack model/js-nano.q4_0.gguf offline-ai.html --title "Offline AI"
```

## Web UI & Embed Kit

All pages include complete 30-language localization (400 keys x 30 languages in `i18n.js`, zero fallback), zero-unload page keep-alive (`NanoKeepAlive`), responsive phone/tablet/desktop layout (`NanoLayout`), optional session persistence (`NanoSession`), and multi-shard/DFlash drag-and-drop loading.

- [`index.html`](index.html): Full workspace with Chat & Autonomous Code Agent modes, live telemetry ribbon (tok/s, TPM, ETA, GPU utilization, context gauge), multi-shard/DFlash/Vision mmproj loader, folder RAG, voice/camera media, tensor inspector, and embed code generator.
- [`chat.html`](chat.html): Streamlined chat-only UI without Code/Agent panels (also bundled as offline single-file `NanoJSLLM-chat.html`).
- [`editor.html`](editor.html): Single-pass model editor with backups, stats, re-quantization, layer removal, merging, and LoRA/DoRA fine-tuning.
- [`multi.html`](multi.html): Multi-model virtual paging, external AI connectors, Broadcast / Pipeline / Debate, and Model Council.
- [`embed.html`](embed.html) / [`embed-kit.js`](embed-kit.js): Compact embeddable widget and one-line loader script.
- [`examples/browser-demo.html`](examples/browser-demo.html): Minimal standalone browser example.

## Single-File or Modular Import

Import the single-file bundle (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) or individual subpaths (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Tests & Benchmarks

```bash
npm test                  # 116 test suites
npm run verify:bindings   # Static API/export/WGSL binding check
npm run eval              # Bilingual JP/EN quality evaluation
npm run bench             # Inference speed & quantization accuracy
npm run demo              # Node.js demo
npm run verify:watermark  # Ed25519 provenance verification
```

Reference CPU throughput on bundled models (`npm run bench`, `goldenMaxErr = 0`):

| Model | Prefill | Decode |
| --- | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 tok/s | 444.6 tok/s |
| `js-nano.safetensors` | 308.3 tok/s | 278.9 tok/s |
| `js-nano.q8_0.gguf` | 280.9 tok/s | 265.8 tok/s |

## Provenance

All 27 source/HTML files (47 layers) and 3 bundled models (9 layers) carry passive ASCII Ed25519 watermarks (`PROVENANCE.json`):

- Version: `1.2.0` (`2026-12-09`, see [`RELEASE_NOTES.md`](RELEASE_NOTES.md), [`CHANGELOG.md`](CHANGELOG.md), and [`VERIFIED_MODELS.md`](VERIFIED_MODELS.md))
- Author: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Support

If NanoJSLLM is useful to you, consider supporting ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## License

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
