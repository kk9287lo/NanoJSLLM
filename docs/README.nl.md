<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Talen: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | Nederlands | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Een afhankelijkheidsvrije LLaMA-stijl Transformer-inferentie-engine, veilige `.safetensors` / `.gguf`-parser, 1-pass modeleditor, multi-model / virtuele runtime en LLM-naar-LLM & externe AI-mesh in puur JavaScript.

Draait overal (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno en Cloudflare Workers / Edge) zonder externe pakketten ([`sbom.cdx.json`](../sbom.cdx.json)) en met optionele WebGPU-versnelling (automatische CPU-fallback).

## Belangrijkste functies

- Puur JS Transformer-inferentie: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) met KV-cache, SwiGLU FFN, gedeelde of aparte `output.weight`, deterministische `rng32`, Temperature + Top-K sampling.
- Kwantisatie-ondersteuning: Natieve decodering voor `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` en `Q6_K`; 1-pass codering voor `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-compatibele chat-engine (`createEngine`): `chat.completions.create({ messages, stream, ... })`, hergebruik van KV-prefixcache, Cache API voor externe modellen (`fetchModel`) en afhankelijkheidsvrije WebGPU-computeshader met CPU-fallback.
- Hardware-bewuste limieten & Edge-profielen (`probe` / `limits` / `edgeProfile`): Meet automatisch RAM en GPU-VRAM (geen vaste 64 MB-limiet) en past bestands-, header-, tensor- en contextbudgetten aan.
- Multi-model loader & virtuele runtime (`createMultiLoader` / `createVirtualRuntime`): Gelijktijdig laden met strikte monotone LRU-verwijdering, lazy virtuele paging, tokenquota's per tenant en multi-model `broadcast`.
- LLM-naar-LLM & externe AI-mesh (`createMesh` / `createExternalProvider`): Orkestreer lokale NanoJSLLM-modellen samen met externe providers (OpenAI / compatibel, Ollama, Google Gemini, Anthropic Claude of eigen functies) via `pipeline`, `debate`, `ensemble` (met jury) en `routeSmart` met ingebouwde Circuit Breaker.
- Modeleditor zonder dubbele scan (`openEditor`): Geheugen + IndexedDB-backupkluis (CRC32 / SHA-256 + Undo/Redo), 1-pass statistieken & histogrammen, pruning, herkwantisatie, lagen verwijderen (met automatische herindexering), Linear/SLERP-samenvoegen en 1-pass `.gguf` ↔ `.safetensors`-export.
- Defense-in-Depth beveiliging ([`SECURITY.md`](../SECURITY.md)):
  - Weigert `.pt` (ZIP) en `.pkl` / `.bin` (pickle) nog vóór het lezen.
  - Blokkeert SSRF naar cloudmetadata (`169.254.169.254`, `metadata.google.internal`), loopback/privé-IP's, URL-inloggegevens en onveilige schema's (`javascript:`, `data:`, `file:`) met streaming-bytelimiet (`reader.cancel()`).
  - Verwijdert ANSI CSI/OSC-escapereeksen (`termsafe`) en schrijft CLI-uitvoer atomisch weg (`atomicio`).
  - Voorkomt prototype pollution, rendert DOM enkel via `textContent` met strikte CSP + `no-referrer` en levert CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) mee.


<!-- NANOJSLLM_LATEST_START -->
## Nieuwste functies (GGUF-architecturen, Transformers.js/MicroGPT-API, Draagbare LoRA, Beveiliging & Mobiel)

- Architecturen & Multimodaal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-visie, WAV/Mel, 28 kwantisaties en `llama2.c` (`parseLlama2C`).
- High-level API: Transformers.js-compatibele `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` en draagbare LoRA-adapters (`exportLoRA` / `applyLoRA`).
- Prestaties & Beveiliging: zero-alloc `pick()`, O(N log N) BPE, omgekeerde-index RAG, O(1) semantische cache (`createSemanticCache`), injectiebarrière (`createInjectionBarrier`), geharde `nanojsllm serve` en `nanojsllm pack`.
- Mobiel & Sessiebehoud (30 talen): automatische Mobiel/Tablet/PC-detectie met oriëntatie Auto/AAN/UIT (`NanoLayout`), instelbaar sessiebehoud (`NanoSession`) en 116 testsuites.
<!-- NANOJSLLM_LATEST_END -->
## Snelstart

### OpenAI-compatibele chat (Node.js / Browser / Edge)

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

### LLM-naar-LLM & externe AI-mesh

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // of 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline: lokaal concept -> externe controle
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Slimme failover: lokaal eerst, cloud als reserve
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

## Webpagina's & 1-regel insluitkit

Alle webpagina's bevatten automatisch gedetecteerde 30-talige UI (`i18n.js`) en volledige drag-and-drop-ondersteuning:

- [`index.html`](../index.html): Lokale chatomgeving, URL/bestandslader, tensorinspecteur en embedcodegenerator.
- [`editor.html`](../editor.html): Modeleditor met backupkluis (geheugen + IndexedDB), 1-pass statistieken, herkwantisatie, lagen verwijderen, Linear/SLERP-merge en `.gguf` / `.safetensors`-export.
- [`multi.html`](../multi.html): Multi-model lader, virtuele runtime-werkbank, externe AI-connector en Broadcast / Pipeline / AI-debat.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Compacte insluitbare widget en 1-regel script.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimaal zelfstandig browservoorbeeld.

### Insluiten in 1 regel (`embed-kit.js`)

```html
<!-- Inline widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Zwevende knop rechtsonder -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tests & verificatie

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Herkomst & verificatie

Alle 27 bron-/HTML-bestanden (47 lagen) en 3 meegeleverde modellen (9 lagen) bevatten passieve, ASCII-veilige, Ed25519-ondertekende meerlaagse watermerken (`PROVENANCE.json`).

- Auteurs: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Auteurs

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licentie

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
