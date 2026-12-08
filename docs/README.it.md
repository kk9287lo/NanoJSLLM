<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Lingue: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | Italiano | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Motore di inferenza Transformer in stile LLaMA, parser sicuro `.safetensors` / `.gguf`, editor di modelli a singolo passaggio, runtime multi-modello / virtuale e mesh LLM-to-LLM e IA esterna, interamente in JavaScript puro senza dipendenze.

Funziona ovunque (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno e Cloudflare Workers / Edge) senza pacchetti esterni ([`sbom.cdx.json`](../sbom.cdx.json)) e con accelerazione WebGPU opzionale (fallback automatico su CPU).

## Funzionalità principali

- Inferenza Transformer in JS puro: Pre-RMSNorm, RoPE, Multi-Head Attention e GQA (`head_count_kv`) con cache KV, SwiGLU FFN, `output.weight` condiviso o separato, `rng32` deterministico e campionamento Temperature + Top-K.
- Supporto quantizzazione: Decodifica nativa per `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` e `Q6_K`; codifica a singolo passaggio per `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Motore di chat compatibile con OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, riutilizzo della cache prefisso KV, caching remoto tramite Cache API (`fetchModel`) e compute shader WebGPU senza dipendenze con fallback CPU.
- Limiti adattivi all'hardware e profili Edge (`probe` / `limits` / `edgeProfile`): Misura automaticamente RAM e VRAM GPU (nessun limite fisso di 64 MB) e adatta i budget di file, header, tensori e contesto.
- Caricatore multi-modello e runtime virtuale (`createMultiLoader` / `createVirtualRuntime`): Caricamento concorrente con rimozione LRU rigorosa a clock monotono, paginazione virtuale pigra, quote di token per tenant e `broadcast` multi-modello.
- Mesh LLM-to-LLM e IA esterna (`createMesh` / `createExternalProvider`): Orchestra più modelli NanoJSLLM locali con provider esterni (OpenAI / compatibili, Ollama, Google Gemini, Anthropic Claude o funzioni personalizzate) tramite `pipeline`, `debate`, `ensemble` (con giudice) e `routeSmart` con Circuit Breaker integrato.
- Editor di modelli senza doppia scansione (`openEditor`): Caveau di backup assoluto in memoria + IndexedDB (CRC32 / SHA-256 + Annulla/Ripeti), statistiche e istogrammi a singolo passaggio, pruning, riquantizzazione, rimozione di layer (con reindicizzazione automatica), fusione Linear/SLERP ed esportazione incrociata `.gguf` ↔ `.safetensors` in un solo passaggio.
- Sicurezza Defense-in-Depth ([`SECURITY.md`](../SECURITY.md)):
  - Rifiuta `.pt` (ZIP) e `.pkl` / `.bin` (pickle) prima della lettura.
  - Blocca SSRF verso metadati cloud (`169.254.169.254`, `metadata.google.internal`), IP privati/loopback, credenziali nell'URL e schemi non sicuri (`javascript:`, `data:`, `file:`), con limite di byte in streaming (`reader.cancel()`).
  - Rimuove sequenze di escape ANSI CSI/OSC (`termsafe`) e scrive gli output CLI in modo atomico (`atomicio`).
  - Blocca la prototype pollution, renderizza il DOM tramite `textContent` con CSP rigorosa + `no-referrer` e include CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Novità (Architetture GGUF, API Transformers.js/MicroGPT, LoRA portatile, Sicurezza Anti-Hijacking e Mobile)

- Architetture e multimodale: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, visione `mmproj`, audio WAV/Mel, 28 quantizzazioni, streaming OPFS e `llama2.c` (`parseLlama2C`).
- API ad alto livello: `pipeline()` compatibile Transformers.js (QA con evidenza), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, autograd `Value` / `createMicroGPT()` e adattatori LoRA portatili (`exportLoRA` / `applyLoRA`).
- Prestazioni e sicurezza: `pick()` zero-alloc, BPE O(N log N), RAG con indice invertito, cache semantica O(1) (`createSemanticCache`), barriera anti-iniezione (`createInjectionBarrier`), `nanojsllm serve` protetto (DNS rebinding, CORS, Bearer a tempo costante, blocco SSRF/3xx) e `nanojsllm pack`.
- Mobile e persistenza sessione (30 lingue): rilevamento Telefono/Tablet/PC con orientamento Auto/ON/OFF (`NanoLayout`), persistenza sessione selezionabile (`NanoSession`) e 116 suite di test.
<!-- NANOJSLLM_LATEST_END -->
## Avvio rapido

### Chat compatibile con OpenAI (Node.js / Browser / Edge)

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

### Mesh LLM-to-LLM e IA esterna

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // oppure 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline a staffetta: bozza locale -> revisione esterna
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Failover intelligente: priorità al locale, fallback sul cloud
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

## Pagine Web e kit di integrazione in 1 riga

Tutte le pagine web includono interfaccia in 30 lingue con rilevamento automatico (`i18n.js`) e drag-and-drop completo:

- [`index.html`](../index.html): Chat locale principale, caricatore URL/file, ispettore tensori e generatore di codice di incorporamento.
- [`editor.html`](../editor.html): Editor di modelli con backup assoluto (memoria + IndexedDB), statistiche a singolo passaggio, riquantizzazione, rimozione layer, fusione Linear/SLERP ed export `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Caricatore multi-modello, workbench virtuale, connettore IA esterna e runner Broadcast / Pipeline / Dibattito IA.
- [`embed.html`](../embed.html) e [`embed-kit.js`](../embed-kit.js): Widget compatto incorporabile e script in 1 riga.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Esempio minimo autonomo per browser.

### Integrazione in 1 riga (`embed-kit.js`)

```html
<!-- Widget inline -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Pulsante flottante in basso a destra -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Test e verifica

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Provenienza e verifica

Tutti i 27 file sorgente/HTML (47 livelli) e i 3 modelli inclusi (9 livelli) contengono filigrane passive di attribuzione multilivello in ASCII firmate con Ed25519 (`PROVENANCE.json`).

- Autori: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autori

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licenza

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
