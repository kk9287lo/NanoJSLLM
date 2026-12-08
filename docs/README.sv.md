<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Språk: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | Svenska | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Beroendefri LLaMA-liknande Transformer-inferensmotor, säker `.safetensors`- / `.gguf`-parser, 1-pass modellredigerare, multi-modell / virtuell körtid och LLM-till-LLM- & externt AI-mesh i ren JavaScript.

Körs överallt (Webbläsare, WebWorker, Node.js (CJS / ESM), Bun, Deno och Cloudflare Workers / Edge) helt utan externa paket ([`sbom.cdx.json`](../sbom.cdx.json)) och med valfri WebGPU-acceleration (automatisk CPU-fallback).

## Huvudfunktioner

- Ren JS Transformer-inferens: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) med KV-cache, SwiGLU FFN, delad eller separat `output.weight`, deterministisk `rng32`, Temperature + Top-K-sampling.
- Kvantiseringsstöd: Inbyggd avkodning för `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` och `Q6_K`; 1-pass kodning för `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-kompatibel chattmotor (`createEngine`): `chat.completions.create({ messages, stream, ... })`, återanvändning av KV-prefixcache, fjärrmodellcachning via Cache API (`fetchModel`) och beroendefri WebGPU-beräkningsshader med CPU-fallback.
- Hårdvaruanpassade gränser & Edge-profiler (`probe` / `limits` / `edgeProfile`): Mäter automatiskt RAM och GPU-VRAM (ingen fast 64 MB-gräns) och anpassar budgetar för filer, headers, tensorer och kontext.
- Multi-modell-laddare & virtuell körtid (`createMultiLoader` / `createVirtualRuntime`): Samtidig laddning med strikt monoton LRU-utrensning, lat virtuell sidväxling, tokenkvoter per hyresgäst och `broadcast`.
- LLM-till-LLM- & externt AI-mesh (`createMesh` / `createExternalProvider`): Orkestrera lokala NanoJSLLM-modeller med externa leverantörer (OpenAI / kompatibla, Ollama, Google Gemini, Anthropic Claude eller egna funktioner) via `pipeline`, `debate`, `ensemble` (med domare) och `routeSmart` med inbyggd Circuit Breaker.
- Modellredigerare utan dubbelskanning (`openEditor`): Reservkopievalv i minne + IndexedDB (CRC32 / SHA-256 + Ångra/Gör om), 1-pass statistik & histogram, beskärning, omkvantisering, lagerborttagning (med automatisk omindexering), Linear/SLERP-sammanslagning och 1-pass `.gguf` ↔ `.safetensors`-export.
- Djupförsvarssäkerhet ([`SECURITY.md`](../SECURITY.md)):
  - Avvisar `.pt` (ZIP) och `.pkl` / `.bin` (pickle) före läsning.
  - Blockerar SSRF mot molnmetadata (`169.254.169.254`, `metadata.google.internal`), privata/loopback-IP:er, URL-inloggningar och osäkra scheman (`javascript:`, `data:`, `file:`) med bytegräns i strömmar (`reader.cancel()`).
  - Rensar ANSI CSI/OSC-sekvenser (`termsafe`) och skriver CLI-utdata atomiskt (`atomicio`).
  - Skyddar mot prototype pollution, renderar DOM enbart via `textContent` med strikt CSP + `no-referrer` och inkluderar CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Senaste funktioner (GGUF-arkitekturer, Transformers.js/MicroGPT-API, Portabel LoRA, Säkerhet & Mobil)

- Arkitekturer & Multimodalt: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-syn, WAV/Mel, 28 kvantiseringar och `llama2.c` (`parseLlama2C`).
- Högnivå-API: Transformers.js-kompatibel `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` och portabla LoRA-adaptrar (`exportLoRA` / `applyLoRA`).
- Prestanda & Säkerhet: zero-alloc `pick()`, O(N log N) BPE, inverterat index RAG, O(1) semantisk cache (`createSemanticCache`), injektionsbarriär (`createInjectionBarrier`), härdad `nanojsllm serve` och `nanojsllm pack`.
- Mobil & Sessionslagring (30 språk): automatisk Mobil/Platta/PC-detektering, riktning Auto/PÅ/AV (`NanoLayout`), valbar sessionslagring (`NanoSession`) och 116 testsviter.
<!-- NANOJSLLM_LATEST_END -->
## Snabbstart

### OpenAI-kompatibel chatt (Node.js / Webbläsare / Edge)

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

### LLM-till-LLM- & externt AI-mesh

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

// Pipeline: lokalt utkast -> extern granskning
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Smart failover: föredra lokalt, fall tillbaka till molnet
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

## Webbsidor & 1-rads inbäddningskit

Alla webbsidor inkluderar automatiskt detekterat 30-språksgränssnitt (`i18n.js`) och fullt dra-och-släpp-stöd:

- [`index.html`](../index.html): Lokal huvudchatt, URL-/filladdare, tensorinspektör och inbäddningsgenerator.
- [`editor.html`](../editor.html): Modellredigerare med backupvalv (minne + IndexedDB), 1-pass statistik, omkvantisering, lagerborttagning, Linear/SLERP-sammanslagning och `.gguf` / `.safetensors`-export.
- [`multi.html`](../multi.html): Multi-modell-laddare, virtuell arbetsbänk, extern AI-anslutning samt Broadcast / Pipeline / AI-debatt.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakt inbäddningsbar widget och 1-rads skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalt fristående webbläsarexempel.

### 1-rads inbäddning (`embed-kit.js`)

```html
<!-- Inline-widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Flytande knapp längst ned till höger -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tester & verifiering

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Ursprung & verifiering

Alla 27 käll-/HTML-filer (47 lager) och 3 medföljande modeller (9 lager) bär passiva, ASCII-säkra, Ed25519-signerade flerlagers vattenmärken (`PROVENANCE.json`).

- Författare: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Författare

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licens

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
