<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Bahasa: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | Bahasa Indonesia | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Mesin inferensi Transformer bergaya LLaMA, parser aman `.safetensors` / `.gguf`, editor model 1-pass, runtime multi-model / virtual, dan mesh LLM-ke-LLM & AI eksternal dalam JavaScript murni tanpa dependensi.

Berjalan di mana saja (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno, dan Cloudflare Workers / Edge) tanpa paket eksternal ([`sbom.cdx.json`](../sbom.cdx.json)), dengan akselerasi WebGPU opsional (fallback CPU otomatis).

## Fitur Utama

- Inferensi Transformer JS Murni: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) dengan cache KV, SwiGLU FFN, `output.weight` terikat atau terpisah, `rng32` deterministik, sampling Temperature + Top-K.
- Dukungan Kuantisasi: Dekode bawaan untuk `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K`, dan `Q6_K`; enkode 1-pass untuk `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Mesin Chat Kompatibel OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, penggunaan ulang cache prefiks KV, cache model jarak jauh via Cache API (`fetchModel`), dan shader WebGPU tanpa dependensi dengan fallback CPU.
- Batas Adaptif Perangkat Keras & Profil Edge (`probe` / `limits` / `edgeProfile`): Mengukur RAM & VRAM GPU secara otomatis (tanpa batas tetap 64 MB) dan menyesuaikan anggaran berkas, header, tensor, dan konteks.
- Loader Multi-Model & Runtime Virtual (`createMultiLoader` / `createVirtualRuntime`): Pemuatan serentak dengan penggusuran LRU ketat berbasis jam monotonik, paging virtual malas, kuota token per tenant, dan `broadcast` multi-model.
- Mesh LLM-ke-LLM & AI Eksternal (`createMesh` / `createExternalProvider`): Orkestrasi beberapa model NanoJSLLM lokal bersama penyedia eksternal (OpenAI / kompatibel, Ollama, Google Gemini, Anthropic Claude, atau fungsi kustom) melalui `pipeline`, `debate`, `ensemble` (dengan juri), dan `routeSmart` dengan Circuit Breaker bawaan.
- Editor Model Tanpa Pemindaian Ganda (`openEditor`): Brankas cadangan absolut di memori + IndexedDB (CRC32 / SHA-256 + Undo/Redo), statistik & histogram 1-pass, pruning, re-kuantisasi, penghapusan lapisan (dengan pengindeksan ulang otomatis), penggabungan Linear/SLERP, dan ekspor silang `.gguf` ↔ `.safetensors` 1-pass.
- Keamanan Berlapis ([`SECURITY.md`](../SECURITY.md)):
  - Menolak `.pt` (ZIP) dan `.pkl` / `.bin` (pickle) sebelum dibaca.
  - Memblokir SSRF ke metadata cloud (`169.254.169.254`, `metadata.google.internal`), IP lokal/privat, kredensial dalam URL, dan skema tidak aman (`javascript:`, `data:`, `file:`) dengan batas byte streaming (`reader.cancel()`).
  - Membersihkan urutan escape ANSI CSI/OSC (`termsafe`) dan menulis output CLI secara atomik (`atomicio`).
  - Mencegah polusi prototipe, merender DOM hanya via `textContent` dengan CSP ketat + `no-referrer`, serta menyertakan CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Fitur Terbaru (Arsitektur GGUF, API Transformers.js/MicroGPT, LoRA Portabel, Anti-Hijacking & Mobile)

- Arsitektur & Multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, visi `mmproj`, WAV/Mel, 28 kuantisasi, streaming OPFS, dan `llama2.c` (`parseLlama2C`).
- API Tingkat Tinggi: `pipeline()` kompatibel Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, autograd `Value` / `createMicroGPT()`, serta adaptor LoRA portabel (`exportLoRA` / `applyLoRA`).
- Performa & Keamanan: `pick()` zero-alloc, BPE O(N log N), RAG indeks terbalik, cache semantik O(1) (`createSemanticCache`), penghalang injeksi (`createInjectionBarrier`), `nanojsllm serve` diperkeras, dan `nanojsllm pack`.
- Mobile & Persistensi Sesi (30 bahasa): deteksi otomatis HP/Tablet/PC, orientasi Auto/ON/OFF (`NanoLayout`), persistensi sesi opsional (`NanoSession`), dan 116 suite pengujian.
<!-- NANOJSLLM_LATEST_END -->
## Mulai Cepat

### Chat Kompatibel OpenAI (Node.js / Browser / Edge)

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

### Mesh LLM-ke-LLM & AI Eksternal

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // atau 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline estafet: draf lokal -> tinjauan eksternal
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Failover cerdas: utamakan lokal, cadangan ke cloud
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

## Halaman Web & Kit Semat 1 Baris

Semua halaman web menyertakan UI 30 bahasa deteksi otomatis (`i18n.js`) dan dukungan drag-and-drop penuh:

- [`index.html`](../index.html): Playground chat lokal utama, pemuat URL/berkas, inspektor tensor, dan generator kode semat.
- [`editor.html`](../editor.html): Editor model dengan Brankas Cadangan Absolut (Memori + IndexedDB), statistik 1-pass, re-kuantisasi, hapus lapisan, penggabungan Linear/SLERP, dan ekspor `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Loader multi-model, workbench runtime virtual, konektor AI eksternal, serta pelaksana Broadcast / Pipeline / Debat AI.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Widget semat ringkas dan skrip 1 baris.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Contoh browser mandiri minimal.

### Semat 1 Baris (`embed-kit.js`)

```html
<!-- Widget inline -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Tombol mengambang di kanan bawah -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Pengujian & Verifikasi

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Provenance & Verifikasi

Seluruh 27 berkas sumber/HTML (47 lapisan) dan 3 model bawaan (9 lapisan) dilengkapi tanda air atribusi multilapis ASCII pasif bertanda tangan Ed25519 (`PROVENANCE.json`).

- Penulis: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Penulis

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisensi

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
