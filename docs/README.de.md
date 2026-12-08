<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Sprachen: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | Deutsch | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Abhängigkeitsfreie LLaMA-Transformer-Inferenz-Engine, sicherer `.safetensors`- / `.gguf`-Parser, 1-Pass-Modelleditor, Multi-Modell-/Virtual-Runtime und LLM-zu-LLM- & externes KI-Mesh in reinem JavaScript.

Läuft überall (Browser, WebWorker, Node.js (CJS / ESM), Bun, Deno und Cloudflare Workers / Edge) ohne externe Pakete ([`sbom.cdx.json`](../sbom.cdx.json)) und mit optionaler WebGPU-Beschleunigung (automatischer CPU-Fallback).

## Hauptfunktionen

- Reine JS-Transformer-Inferenz: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) mit KV-Cache, SwiGLU-FFN, gebundene oder getrennte `output.weight`, deterministisches `rng32`, Temperature- + Top-K-Sampling.
- Quantisierungs-Support: Natives Dekodieren für `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` und `Q6_K`; 1-Pass-Kodierung für `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-kompatible Chat-Engine (`createEngine`): `chat.completions.create({ messages, stream, ... })`, Wiederverwendung des KV-Präfix-Caches, Cache-API-Caching für Remote-Modelle (`fetchModel`) und abhängigkeitsfreier WebGPU-Compute-Shader mit CPU-Fallback.
- Hardware-bewusste Limits & Edge-Profile (`probe` / `limits` / `edgeProfile`): Misst automatisch RAM und GPU-VRAM (kein festes 64-MB-Limit) und passt Datei-, Header-, Tensor- und Kontext-Budgets an.
- Multi-Modell-Loader & Virtual Runtime (`createMultiLoader` / `createVirtualRuntime`): Gleichzeitiges Laden mit strikter monotoner LRU-Verdrängung, Lazy Virtual Paging, Mandanten-Token-Quotas und Multi-Modell-`broadcast`.
- LLM-zu-LLM- & externes KI-Mesh (`createMesh` / `createExternalProvider`): Orchestriert mehrere lokale NanoJSLLM-Modelle mit externen Anbietern (OpenAI / kompatibel, Ollama, Google Gemini, Anthropic Claude oder benutzerdefinierten Funktionen) über `pipeline`, `debate`, `ensemble` (mit Jury) und `routeSmart` inklusive integriertem Circuit Breaker.
- Modelleditor ohne Doppel-Scan (`openEditor`): Speicher- + IndexedDB-Backup-Tresor (CRC32 / SHA-256 + Undo/Redo), 1-Pass-Statistiken & Histogramme, Pruning, Re-Quantisierung, Layer-Entfernung (mit automatischer Neuindizierung), Linear/SLERP-Merging und 1-Pass-`.gguf` ↔ `.safetensors`-Export.
- Defense-in-Depth-Sicherheit ([`SECURITY.md`](../SECURITY.md)):
  - Lehnt `.pt` (ZIP) und `.pkl` / `.bin` (Pickle) vor dem Einlesen ab.
  - Blockiert SSRF zu Cloud-Metadaten (`169.254.169.254`, `metadata.google.internal`), Loopback-/Privat-IPs, eingebetteten URL-Zugangsdaten und unsicheren Schemata (`javascript:`, `data:`, `file:`) mit Streaming-Byte-Limit (`reader.cancel()`).
  - Entfernt ANSI-CSI/OSC-Escape-Sequenzen (`termsafe`) und schreibt CLI-Ausgaben atomar (`atomicio`).
  - Verhindert Prototype Pollution, rendert DOM nur via `textContent` mit strikter CSP + `no-referrer` und liefert CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) mit.


<!-- NANOJSLLM_LATEST_START -->
## Neuheiten (GGUF-Architekturen, Transformers.js/MicroGPT-API, Portables LoRA, Anti-Hijacking & Mobil)

- Architekturen & Multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-Vision, WAV/Mel-Audio, 28 Quantisierungen, OPFS-Streaming und `llama2.c` (`parseLlama2C`).
- High-Level-APIs & Training: Transformers.js-kompatible `pipeline()` (mit belegbasierter QA), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value`-Autograd / `createMicroGPT()` sowie portable LoRA-Adapter (`exportLoRA` / `applyLoRA`).
- Leistung & Anti-Hijacking: Zero-Alloc `pick()`, O(N log N)-BPE, Invertierter-Index-RAG, O(1)-Semantik-Cache (`createSemanticCache`), Injection-Barriere (`createInjectionBarrier`), gehärteter `nanojsllm serve` (DNS-Rebinding, striktes CORS, Konstantzeit-Bearer, SSRF/3xx-Schutz) und `nanojsllm pack`.
- Mobil & Sitzungserhalt (30 Sprachen): Automatische Handy/Tablet/PC-Erkennung mit Hoch/Quer Auto/EIN/AUS (`NanoLayout`), wählbare Sitzungspersistenz (`NanoSession`) und 116 Test-Suiten.
<!-- NANOJSLLM_LATEST_END -->
## Schnellstart

### OpenAI-kompatibler Chat (Node.js / Browser / Edge)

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

### LLM-zu-LLM- & externes KI-Mesh

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // oder 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Relay-Pipeline: lokaler Entwurf -> externe Prüfung
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Smart-Failover: lokal bevorzugen, bei Ausfall Cloud nutzen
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

## Webseiten & 1-Zeilen-Embed-Kit

Alle Webseiten bieten eine automatisch erkannte 30-Sprachen-UI (`i18n.js`) und vollständiges Drag & Drop:

- [`index.html`](../index.html): Lokaler Chat-Playground, URL-/Datei-Loader, Tensor-Inspektor und Embed-Code-Generator.
- [`editor.html`](../editor.html): Modelleditor mit Backup-Tresor (RAM + IndexedDB), 1-Pass-Statistiken, Re-Quantisierung, Layer-Entfernung, Linear/SLERP-Merge und `.gguf`- / `.safetensors`-Export.
- [`multi.html`](../multi.html): Multi-Modell-Loader, Virtual-Runtime-Workbench, externer KI-Connector und Broadcast / Pipeline / AI-Debatte.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompaktes einbettbares Widget und 1-Zeilen-Skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimales eigenständiges Browser-Beispiel.

### 1-Zeilen-Einbettung (`embed-kit.js`)

```html
<!-- Inline-Widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Schwebender Button unten rechts -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tests & Verifizierung

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Herkunftsnachweis & Verifizierung

Alle 27 Quell-/HTML-Dateien (47 Schichten) und 3 mitgelieferten Modelle (9 Schichten) tragen passive, ASCII-sichere, Ed25519-signierte Mehrschicht-Wasserzeichen (`PROVENANCE.json`).

- Autoren: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autoren

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lizenz

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
