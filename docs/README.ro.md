<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Limbi: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | Română | [Magyar](README.hu.md)

Motor de inferență Transformer în stil LLaMA, parser sigur `.safetensors` / `.gguf`, editor de modele într-o singură trecere, runtime multi-model / virtual și rețea LLM-la-LLM & AI extern, scrise în JavaScript pur fără dependențe externe.

Rulează oriunde (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno și Cloudflare Workers / Edge) fără pachete externe ([`sbom.cdx.json`](../sbom.cdx.json)) și cu accelerare WebGPU opțională (revenire automată pe CPU).

## Caracteristici principale

- Inferență Transformer în JS pur: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) cu cache KV, SwiGLU FFN, `output.weight` partajat sau separat, `rng32` determinist, eșantionare Temperature + Top-K.
- Suport pentru cuantizare: Decodare nativă pentru `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` și `Q6_K`; codare într-o trecere pentru `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Motor de chat compatibil OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, reutilizare cache prefix KV, caching modele la distanță prin Cache API (`fetchModel`) și shader WebGPU fără dependențe cu fallback pe CPU.
- Limite adaptate hardware-ului & profiluri Edge (`probe` / `limits` / `edgeProfile`): Măsoară automat memoria RAM și VRAM GPU (fără plafon fix de 64 MB) și ajustează bugetele de fișiere, antete, tensori și context.
- Încărcător multi-model & runtime virtual (`createMultiLoader` / `createVirtualRuntime`): Încărcare concurentă cu evacuare LRU strictă bazată pe ceas monotonic, paginare virtuală leneșă, cote de tokeni per chiriaș și `broadcast`.
- Rețea LLM-la-LLM & AI extern (`createMesh` / `createExternalProvider`): Orchestrează mai multe modele NanoJSLLM locale cu furnizori externi (OpenAI / compatibili, Ollama, Google Gemini, Anthropic Claude sau funcții personalizate) prin `pipeline`, `debate`, `ensemble` (cu arbitru) și `routeSmart` cu Circuit Breaker integrat.
- Editor de modele fără scanare dublă (`openEditor`): Seif de backup absolut în memorie + IndexedDB (CRC32 / SHA-256 + Anulare/Refacere), statistici și histograme într-o trecere, tăiere ponderi, recuantizare, eliminare straturi (cu reindexare automată), îmbinare Linear/SLERP și export `.gguf` ↔ `.safetensors` într-o trecere.
- Securitate în profunzime ([`SECURITY.md`](../SECURITY.md)):
  - Respinge `.pt` (ZIP) și `.pkl` / `.bin` (pickle) înainte de citire.
  - Blochează SSRF către metadate cloud (`169.254.169.254`, `metadata.google.internal`), IP-uri private/loopback, acreditări în URL și scheme nesigure (`javascript:`, `data:`, `file:`) cu limită de octeți în flux (`reader.cancel()`).
  - Elimină secvențele escape ANSI CSI/OSC (`termsafe`) și scrie rezultatele CLI atomic (`atomicio`).
  - Previne prototype pollution, redă DOM doar prin `textContent` cu CSP strictă + `no-referrer` și include CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Funcții noi (Arhitecturi GGUF, API Transformers.js/MicroGPT, LoRA portabil, Securitate Anti-Hijacking și Mobil)

- Arhitecturi și multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, viziune `mmproj`, WAV/Mel, 28 cuantizări și `llama2.c` (`parseLlama2C`).
- API de nivel înalt: `pipeline()` compatibil Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` și adaptoare LoRA portabile (`exportLoRA` / `applyLoRA`).
- Performanță și securitate: `pick()` fără alocări, BPE O(N log N), RAG cu index inversat, cache semantic O(1) (`createSemanticCache`), barieră anti-injecție (`createInjectionBarrier`), `nanojsllm serve` securizat și `nanojsllm pack`.
- Mobil și persistență sesiune (30 limbi): detecție automată Telefon/Tabletă/PC, orientare Auto/ON/OFF (`NanoLayout`), persistență sesiune selectabilă (`NanoSession`) și 116 suite de teste.
<!-- NANOJSLLM_LATEST_END -->
## Pornire rapidă

### Chat compatibil OpenAI (Node.js / Browser / Edge)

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

### Rețea LLM-la-LLM & AI extern

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // sau 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline: schiță locală -> revizuire externă
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Failover inteligent: prioritate local, rezervă în cloud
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

## Pagini Web & kit de integrare pe 1 linie

Toate paginile web includ interfață în 30 de limbi cu detectare automată (`i18n.js`) și suport complet drag-and-drop:

- [`index.html`](../index.html): Chat local principal, încărcător URL/fișiere, inspector de tensori și generator de cod de integrare.
- [`editor.html`](../editor.html): Editor de modele cu seif de backup absolut (RAM + IndexedDB), statistici, recuantizare, eliminare straturi, îmbinare Linear/SLERP și export `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Încărcător multi-model, banc virtual, conector AI extern și Broadcast / Pipeline / Dezbatere AI.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Widget compact integrabil și script pe 1 linie.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Exemplu minimal independent pentru browser.

### Integrare pe 1 linie (`embed-kit.js`)

```html
<!-- Widget inline -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Buton flotant dreapta-jos -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Teste & verificare

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Proveniență & verificare

Toate cele 27 fișiere sursă/HTML (47 straturi) și cele 3 modele incluse (9 straturi) conțin filigrane pasive multistrat în ASCII semnate cu Ed25519 (`PROVENANCE.json`).

- Autori: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autori

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licență

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
