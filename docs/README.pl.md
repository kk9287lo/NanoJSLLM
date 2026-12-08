<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Języki: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | Polski | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Bez zewnętrznych zależności, napisany w czystym JavaScript silnik wnioskowania Transformer w stylu LLaMA, bezpieczny parser `.safetensors` / `.gguf`, jednoprzebiegowy edytor modeli, wielomodelowe / wirtualne środowisko uruchomieniowe oraz siatka LLM-do-LLM i zewnętrznych AI.

Działa wszędzie (Przeglądarka, WebWorker, Node.js (CJS / ESM), Bun, Deno oraz Cloudflare Workers / Edge) bez zewnętrznych pakietów ([`sbom.cdx.json`](../sbom.cdx.json)), z opcjonalnym przyspieszeniem WebGPU (automatyczny fallback na CPU).

## Najważniejsze funkcje

- Wnioskowanie Transformer w czystym JS: Pre-RMSNorm, RoPE, Multi-Head Attention i GQA (`head_count_kv`) z pamięcią podręczną KV, SwiGLU FFN, współdzielone lub osobne `output.weight`, deterministyczny `rng32`, próbkowanie Temperature + Top-K.
- Obsługa kwantyzacji: Natywne dekodowanie `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` i `Q6_K`; jednoprzebiegowe kodowanie `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Silnik czatu zgodny z OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, ponowne użycie prefiksu KV cache, buforowanie zdalnych modeli przez Cache API (`fetchModel`) i shader WebGPU bez zależności z fallbackiem na CPU.
- Limity sprzętowe i profile Edge (`probe` / `limits` / `edgeProfile`): Automatycznie mierzy pamięć RAM i VRAM GPU (bez sztywnego limitu 64 MB) i dostosowuje budżety plików, nagłówków, tensorów oraz kontekstu.
- Loader wielomodelowy i wirtualny runtime (`createMultiLoader` / `createVirtualRuntime`): Równoległe ładowanie ze ścisłym usuwaniem LRU (zegar monotoniczny), leniwe stronicowanie wirtualne, limity tokenów per najemca i `broadcast`.
- Siatka LLM-do-LLM i zewnętrznych AI (`createMesh` / `createExternalProvider`): Orkiestracja lokalnych modeli NanoJSLLM wraz z zewnętrznymi dostawcami (OpenAI / zgodne API, Ollama, Google Gemini, Anthropic Claude lub własne funkcje) poprzez `pipeline`, `debate`, `ensemble` (z sędzią) i `routeSmart` z wbudowanym Circuit Breakerem.
- Edytor modeli bez podwójnego skanowania (`openEditor`): Sejf kopii zapasowych w pamięci + IndexedDB (CRC32 / SHA-256 + Cofnij/Ponów), jednoprzebiegowe statystyki i histogramy, przycinanie wag, rekwantyzacja, usuwanie warstw (z automatyczną reindeksacją), łączenie Linear/SLERP i eksport `.gguf` ↔ `.safetensors` w jednym przebiegu.
- Bezpieczeństwo wielowarstwowe ([`SECURITY.md`](../SECURITY.md)):
  - Odrzuca `.pt` (ZIP) oraz `.pkl` / `.bin` (pickle) przed odczytem.
  - Blokuje SSRF do metadanych chmury (`169.254.169.254`, `metadata.google.internal`), adresów prywatnych/loopback, poświadczeń w URL i niebezpiecznych schematów (`javascript:`, `data:`, `file:`) z limitem bajtów strumienia (`reader.cancel()`).
  - Usuwa sekwencje sterujące ANSI CSI/OSC (`termsafe`) i zapisuje wyniki CLI atomowo (`atomicio`).
  - Chroni przed prototype pollution, renderuje DOM wyłącznie przez `textContent` przy ścisłym CSP + `no-referrer` oraz zawiera CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Najnowsze funkcje (Architektury GGUF, API Transformers.js/MicroGPT, Przenośne LoRA, Bezpieczeństwo i Mobile)

- Architektury i multimodalność: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, wizja `mmproj`, WAV/Mel, 28 kwantyzacji i `llama2.c` (`parseLlama2C`).
- API wysokiego poziomu: `pipeline()` zgodny z Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` oraz przenośne adaptery LoRA (`exportLoRA` / `applyLoRA`).
- Wydajność i bezpieczeństwo: zero-alloc `pick()`, BPE O(N log N), RAG z indeksem odwróconym, semantyczny cache O(1) (`createSemanticCache`), bariera przed wstrzyknięciami (`createInjectionBarrier`), wzmocniony `nanojsllm serve` i `nanojsllm pack`.
- Mobile i zachowanie sesji (30 języków): automatyczne wykrywanie Telefon/Tablet/PC, orientacja Auto/WŁ/WYŁ (`NanoLayout`), wybieralne zachowanie sesji (`NanoSession`) i 116 zestawów testów.
<!-- NANOJSLLM_LATEST_END -->
## Szybki start

### Czat zgodny z OpenAI (Node.js / Przeglądarka / Edge)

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

### Siatka LLM-do-LLM i zewnętrznych AI

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // lub 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Potok: lokalny szkic -> zewnętrzna recenzja
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Inteligentny failover: najpierw lokalnie, w razie błędu chmura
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

## Strony WWW i osadzanie w 1 linii

Wszystkie strony zawierają interfejs w 30 językach z automatycznym wykrywaniem (`i18n.js`) i pełną obsługę przeciągnij i upuść:

- [`index.html`](../index.html): Główny lokalny czat, loader URL/plików, inspektor tensorów i generator kodu osadzania.
- [`editor.html`](../editor.html): Edytor modeli z sejfem kopii zapasowych (RAM + IndexedDB), statystykami, rekwantyzacją, usuwaniem warstw, łączeniem Linear/SLERP i eksportem `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Loader wielomodelowy, środowisko wirtualne, łącznik zewnętrznych AI oraz Broadcast / Pipeline / Debata AI.
- [`embed.html`](../embed.html) i [`embed-kit.js`](../embed-kit.js): Kompaktowy widżet i skrypt osadzający w 1 linii.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimalny samodzielny przykład dla przeglądarki.

### Osadzanie w 1 linii (`embed-kit.js`)

```html
<!-- Widżet w treści -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Pływający przycisk w prawym dolnym rogu -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Testy i weryfikacja

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Pochodzenie i weryfikacja

Wszystkie 27 plików źródłowych/HTML (47 warstwy) oraz 3 dołączone modele (9 warstw) zawierają pasywne, wielowarstwowe znaki wodne ASCII podpisane kluczem Ed25519 (`PROVENANCE.json`).

- Autorzy: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autorzy

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licencja

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
