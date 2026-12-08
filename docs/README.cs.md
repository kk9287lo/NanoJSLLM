<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Jazyky: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | Čeština | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Čistě JavaScriptový inferenční engine Transformer stylu LLaMA bez závislostí, bezpečný parser `.safetensors` / `.gguf`, jednoprůchodový editor modelů, vícemodelový / virtuální runtime a síť LLM-to-LLM & externích AI.

Běží kdekoli (Prohlížeč, WebWorker, Node.js (CJS / ESM), Bun, Deno a Cloudflare Workers / Edge) bez jediného externího balíčku ([`sbom.cdx.json`](../sbom.cdx.json)), s volitelnou akcelerací WebGPU (automatický fallback na CPU).

## Hlavní funkce

- Inferenční engine Transformer v čistém JS: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) s KV cache, SwiGLU FFN, sdílené či oddělené `output.weight`, deterministický `rng32`, vzorkování Temperature + Top-K.
- Podpora kvantizace: Nativní dekódování `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` a `Q6_K`; jednoprůchodové kódování pro `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Chatovací engine kompatibilní s OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, znovupoužití KV prefix cache, kešování vzdálených modelů přes Cache API (`fetchModel`) a WebGPU compute shader bez závislostí s CPU fallbackem.
- Hardwarové limity & Edge profily (`probe` / `limits` / `edgeProfile`): Automaticky měří RAM i GPU VRAM (žádný pevný strop 64 MB) a upravuje rozpočty souborů, hlaviček, tenzorů a kontextu.
- Vícemodelový loader & virtuální runtime (`createMultiLoader` / `createVirtualRuntime`): Souběžné načítání se striktním LRU uvolňováním podle monotónních hodin, líné virtuální stránkování, tokenové kvóty podle tenantů a `broadcast`.
- Síť LLM-to-LLM & externích AI (`createMesh` / `createExternalProvider`): Orchestrace lokálních modelů NanoJSLLM s externími poskytovateli (OpenAI / kompatibilní, Ollama, Google Gemini, Anthropic Claude nebo vlastní funkce) přes `pipeline`, `debate`, `ensemble` (s porotcem) a `routeSmart` s vestavěným Circuit Breakerem.
- Editor modelů bez dvojího skenování (`openEditor`): Trezor absolutní zálohy v paměti + IndexedDB (CRC32 / SHA-256 + Zpět/Znovu), jednoprůchodové statistiky & histogramy, prořezávání, rekvantizace, odebírání vrstev (s automatickým přeindexováním), slučování Linear/SLERP a jednoprůchodový export `.gguf` ↔ `.safetensors`.
- Vícevrstvé zabezpečení ([`SECURITY.md`](../SECURITY.md)):
  - Odmítá `.pt` (ZIP) a `.pkl` / `.bin` (pickle) ještě před čtením.
  - Blokuje SSRF na cloudová metadata (`169.254.169.254`, `metadata.google.internal`), privátní/loopback IP, přihlašovací údaje v URL a nebezpečná schémata (`javascript:`, `data:`, `file:`) s limitem bajtů proudu (`reader.cancel()`).
  - Odstraňuje terminálové escape sekvence ANSI CSI/OSC (`termsafe`) a zapisuje CLI výstupy atomicky (`atomicio`).
  - Brání prototype pollution, vykresluje DOM výhradně přes `textContent` se striktní CSP + `no-referrer` a obsahuje CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Nejnovější funkce (Architektury GGUF, API Transformers.js/MicroGPT, Přenosné LoRA, Bezpečnost a Mobil)

- Architektury a multimodalita: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, vidění `mmproj`, WAV/Mel, 28 kvantizací a `llama2.c` (`parseLlama2C`).
- Vysokoúrovňové API: `pipeline()` kompatibilní s Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` a přenosné LoRA adaptéry (`exportLoRA` / `applyLoRA`).
- Výkon a bezpečnost: zero-alloc `pick()`, BPE O(N log N), offline RAG s invertovaným indexem, sémantická cache O(1) (`createSemanticCache`), ochrana proti injekcím (`createInjectionBarrier`), zabezpečený `nanojsllm serve` a `nanojsllm pack`.
- Mobil a zachování relace (30 jazyků): automatická detekce Mobil/Tablet/PC, orientace Auto/ZAP/VYP (`NanoLayout`), volitelné zachování relace (`NanoSession`) a 116 testovacích sad.
<!-- NANOJSLLM_LATEST_END -->
## Rychlý start

### Chat kompatibilní s OpenAI (Node.js / Prohlížeč / Edge)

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

### Síť LLM-to-LLM & externích AI

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // nebo 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline: lokální návrh -> externí kontrola
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Chytrý failover: přednost lokálnímu, při selhání cloud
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

## Webové stránky & vložení na 1 řádek

Všechny webové stránky obsahují automaticky detekované rozhraní ve 30 jazycích (`i18n.js`) a plnou podporu drag-and-drop:

- [`index.html`](../index.html): Hlavní lokální chat, načítání z URL/souboru, inspektor tenzorů a generátor kódu pro vložení.
- [`editor.html`](../editor.html): Editor modelů s trezorem záloh (RAM + IndexedDB), statistikami, rekvantizací, odebráním vrstev, slučováním Linear/SLERP a exportem `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Vícemodelový loader, virtuální pracovní stůl, konektor externích AI a Broadcast / Pipeline / AI debata.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompaktní vkládací widget a jednořádkový skript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimální samostatná ukázka pro prohlížeč.

### Vložení na 1 řádek (`embed-kit.js`)

```html
<!-- Vložený widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Plovoucí tlačítko vpravo dole -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Testy & ověření

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Původ & ověření podpisů

Všech 27 zdrojových/HTML souborů (47 vrstev) a 3 přiložené modely (9 vrstev) nesou pasivní, ASCII-bezpečné, Ed25519 podepsané vícevrstvé vodoznaky (`PROVENANCE.json`).

- Autoři: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autoři

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licence

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
