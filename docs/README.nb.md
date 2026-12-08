<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Språk: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | Norsk | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Avhengighetsfri LLaMA-lignende Transformer-inferensmotor, sikker `.safetensors`- / `.gguf`-parser, 1-pass modellredigerer, multi-modell / virtuell kjøretid og LLM-til-LLM- & eksternt AI-mesh i ren JavaScript.

Kjører overalt (Nettleser, WebWorker, Node.js (CJS / ESM), Bun, Deno og Cloudflare Workers / Edge) uten eksterne pakker ([`sbom.cdx.json`](../sbom.cdx.json)) og med valgfri WebGPU-akselerasjon (automatisk CPU-fallback).

## Hovedfunksjoner

- Ren JS Transformer-inferens: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) med KV-cache, SwiGLU FFN, delt eller separat `output.weight`, deterministisk `rng32`, Temperature + Top-K-sampling.
- Kvantiseringsstøtte: Innebygd dekoding for `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` og `Q6_K`; 1-pass koding for `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-kompatibel chatmotor (`createEngine`): `chat.completions.create({ messages, stream, ... })`, gjenbruk av KV-prefikscache, fjernmodell-caching via Cache API (`fetchModel`) og avhengighetsfri WebGPU-shader med CPU-fallback.
- Maskinvarebevisste grenser & Edge-profiler (`probe` / `limits` / `edgeProfile`): Måler automatisk RAM og GPU-VRAM (ingen fast 64 MB-grense) og tilpasser fil-, header-, tensor- og kontekstbudsjetter.
- Multi-modell-laster & virtuell kjøretid (`createMultiLoader` / `createVirtualRuntime`): Samtidig lasting med streng monoton LRU-utkasting, lat virtuell sideveksling, tokenkvoter per leietaker og `broadcast`.
- LLM-til-LLM- & eksternt AI-mesh (`createMesh` / `createExternalProvider`): Orkestrer lokale NanoJSLLM-modeller med eksterne leverandører (OpenAI / kompatible, Ollama, Google Gemini, Anthropic Claude eller egne funksjoner) via `pipeline`, `debate`, `ensemble` (med dommer) og `routeSmart` med innebygd Circuit Breaker.
- Modellredigerer uten dobbeltskanning (`openEditor`): Sikkerhetskopihvelv i minne + IndexedDB (CRC32 / SHA-256 + Angre/Gjør om), 1-pass statistikk & histogrammer, beskjæring, omkvantisering, lagfjerning (med automatisk reindeksering), Linear/SLERP-sammenslåing og 1-pass `.gguf` ↔ `.safetensors`-eksport.
- Dybdeforsvarssikkerhet ([`SECURITY.md`](../SECURITY.md)):
  - Avviser `.pt` (ZIP) og `.pkl` / `.bin` (pickle) før lesing.
  - Blokkerer SSRF mot skymetadata (`169.254.169.254`, `metadata.google.internal`), private/loopback-IP-er, URL-pålogginger og usikre skjemaer (`javascript:`, `data:`, `file:`) med bytegrense i strømmer (`reader.cancel()`).
  - Fjerner ANSI CSI/OSC-sekvenser (`termsafe`) og skriver CLI-utdata atomisk (`atomicio`).
  - Hindrer prototype pollution, rendrer DOM kun via `textContent` med streng CSP + `no-referrer` og inkluderer CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Nyeste funksjoner (GGUF-arkitekturer, Transformers.js/MicroGPT-API, Portabel LoRA, Sikkerhet & Mobil)

- Arkitekturer & Multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-syn, WAV/Mel, 28 kvantiseringer og `llama2.c` (`parseLlama2C`).
- Høynivå-API: Transformers.js-kompatibel `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` og portable LoRA-adaptere (`exportLoRA` / `applyLoRA`).
- Ytelse & Sikkerhet: zero-alloc `pick()`, O(N log N) BPE, invertert indeks RAG, O(1) semantisk cache (`createSemanticCache`), injeksjonsbarriere (`createInjectionBarrier`), herdet `nanojsllm serve` og `nanojsllm pack`.
- Mobil & Øktbevaring (30 språk): automatisk Mobil/Brett/PC-deteksjon, retning Auto/PÅ/AV (`NanoLayout`), valgbar øktbevaring (`NanoSession`) og 116 testsuiter.
<!-- NANOJSLLM_LATEST_END -->
## Hurtigstart

### OpenAI-kompatibel chat (Node.js / Nettleser / Edge)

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

// Pipeline: lokalt utkast -> ekstern gjennomgang
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Smart failover: foretrekk lokalt, fall tilbake på skyen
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

## Nettsider & 1-linjes innbyggingskit

Alle nettsider inkluderer automatisk gjenkjent 30-språks grensesnitt (`i18n.js`) og full dra-og-slipp-støtte:

- [`index.html`](../index.html): Lokal hovedchat, URL-/fillaster, tensorinspektør og innbyggingskodegenerator.
- [`editor.html`](../editor.html): Modellredigerer med sikkerhetskopihvelv (RAM + IndexedDB), 1-pass statistikk, omkvantisering, lagfjerning, Linear/SLERP-sammenslåing og `.gguf` / `.safetensors`-eksport.
- [`multi.html`](../multi.html): Multi-modell-laster, virtuell arbeidsbenk, ekstern AI-tilkobling og Broadcast / Pipeline / AI-debatt.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakt innbyggbar widget og 1-linjes skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalt frittstående nettlesereksempel.

### 1-linjes innbygging (`embed-kit.js`)

```html
<!-- Inline-widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Flytende knapp nederst til høyre -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tester & verifisering

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Opprinnelse & verifisering

Alle 27 kilde-/HTML-filer (47 lag) og 3 medfølgende modeller (9 lag) bærer passive, ASCII-sikre, Ed25519-signerte flerlagsvannmerker (`PROVENANCE.json`).

- Forfattere: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Forfattere

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisens

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
