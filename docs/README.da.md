<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Sprog: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | Dansk | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Afhængighedsfri LLaMA-lignende Transformer-inferensmotor, sikker `.safetensors`- / `.gguf`-parser, 1-pass modelredigerer, multi-model / virtuel runtime og LLM-til-LLM- & eksternt AI-mesh i ren JavaScript.

Kører overalt (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno og Cloudflare Workers / Edge) uden eksterne pakker ([`sbom.cdx.json`](../sbom.cdx.json)) og med valgfri WebGPU-acceleration (automatisk CPU-fallback).

## Hovedfunktioner

- Ren JS Transformer-inferens: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) med KV-cache, SwiGLU FFN, delt eller separat `output.weight`, deterministisk `rng32`, Temperature + Top-K-sampling.
- Kvantiseringsunderstøttelse: Indbygget dekodning til `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` og `Q6_K`; 1-pass kodning til `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-kompatibel chatmotor (`createEngine`): `chat.completions.create({ messages, stream, ... })`, genbrug af KV-præfikscache, fjernmodel-caching via Cache API (`fetchModel`) og afhængighedsfri WebGPU-shader med CPU-fallback.
- Hardwarebevidste grænser & Edge-profiler (`probe` / `limits` / `edgeProfile`): Måler automatisk RAM og GPU-VRAM (ingen fast 64 MB-grænse) og tilpasser fil-, header-, tensor- og kontekstbudgetter.
- Multi-model-loader & virtuel runtime (`createMultiLoader` / `createVirtualRuntime`): Samtidig indlæsning med streng monoton LRU-udskiftning, doven virtuel paging, tokenkvoter pr. lejer og `broadcast`.
- LLM-til-LLM- & eksternt AI-mesh (`createMesh` / `createExternalProvider`): Orkestrer lokale NanoJSLLM-modeller med eksterne udbydere (OpenAI / kompatible, Ollama, Google Gemini, Anthropic Claude eller brugerdefinerede funktioner) via `pipeline`, `debate`, `ensemble` (med dommer) og `routeSmart` med indbygget Circuit Breaker.
- Modelredigerer uden dobbeltscanning (`openEditor`): Sikkerhedskopi-boks i hukommelse + IndexedDB (CRC32 / SHA-256 + Fortryd/Gentag), 1-pass statistik & histogrammer, beskæring, omkvantisering, lagfjernelse (med automatisk genindeksering), Linear/SLERP-fletning og 1-pass `.gguf` ↔ `.safetensors`-eksport.
- Dybdeforsvarssikkerhed ([`SECURITY.md`](../SECURITY.md)):
  - Afviser `.pt` (ZIP) og `.pkl` / `.bin` (pickle) før indlæsning.
  - Blokerer SSRF mod cloud-metadata (`169.254.169.254`, `metadata.google.internal`), private/loopback-IP'er, URL-legitimationsoplysninger og usikre skemaer (`javascript:`, `data:`, `file:`) med streaming-bytegrænse (`reader.cancel()`).
  - Renser ANSI CSI/OSC-sekvenser (`termsafe`) og skriver CLI-output atomisk (`atomicio`).
  - Blokerer prototype pollution, renderer DOM udelukkende via `textContent` med streng CSP + `no-referrer` og inkluderer CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Nyeste funktioner (GGUF-arkitekturer, Transformers.js/MicroGPT-API, Bærbar LoRA, Sikkerhed & Mobil)

- Arkitekturer & Multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-syn, WAV/Mel, 28 kvantiseringer og `llama2.c` (`parseLlama2C`).
- Højniveau-API: Transformers.js-kompatibel `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` og bærbare LoRA-adaptere (`exportLoRA` / `applyLoRA`).
- Ydeevne & Sikkerhed: zero-alloc `pick()`, O(N log N) BPE, omvendt indeks RAG, O(1) semantisk cache (`createSemanticCache`), injektionsbarriere (`createInjectionBarrier`), hærdet `nanojsllm serve` og `nanojsllm pack`.
- Mobil & Sessionsbevarelse (30 sprog): automatisk Mobil/Tablet/PC-detektion, retning Auto/TIL/FRA (`NanoLayout`), valgfri sessionsbevarelse (`NanoSession`) og 116 testsuiter.
<!-- NANOJSLLM_LATEST_END -->
## Hurtig start

### OpenAI-kompatibel chat (Node.js / Browser / Edge)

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

### LLM-til-LLM- & eksternt AI-mesh

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // eller 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline: lokalt udkast -> ekstern gennemgang
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Smart failover: foretræk lokalt, fald tilbage på skyen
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

## Websider & 1-linjes indlejringskit

Alle websider har automatisk registreret 30-sprogs brugerflade (`i18n.js`) og fuld træk-og-slip-understøttelse:

- [`index.html`](../index.html): Lokal hovedchat, URL-/filindlæser, tensorinspektør og indlejringskodegenerator.
- [`editor.html`](../editor.html): Modelredigerer med sikkerhedskopi-boks (RAM + IndexedDB), 1-pass statistik, omkvantisering, lagfjernelse, Linear/SLERP-fletning og `.gguf` / `.safetensors`-eksport.
- [`multi.html`](../multi.html): Multi-model-loader, virtuel arbejdsbænk, ekstern AI-forbindelse og Broadcast / Pipeline / AI-debat.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakt indlejringswidget og 1-linjes script.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalt selvstændigt browsereksempel.

### 1-linjes indlejring (`embed-kit.js`)

```html
<!-- Inline-widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Svævende knap nederst til højre -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tests & verifikation

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Oprindelse & verifikation

Alle 27 kilde-/HTML-filer (47 lag) og 3 medfølgende modeller (9 lag) bærer passive, ASCII-sikre, Ed25519-signerede flerlags vandmærker (`PROVENANCE.json`).

- Forfattere: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Forfattere

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licens

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
