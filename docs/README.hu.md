<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Nyelvek: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | Magyar

Külső függőségektől mentes, tiszta JavaScriptben írt LLaMA-stílusú Transformer inferenciamotor, biztonságos `.safetensors` / `.gguf` értelmező, egymenetes modellszerkesztő, többmodelles / virtuális futtatókörnyezet és LLM-to-LLM & külső MI-háló.

Mindenhol fut (Böngésző, WebWorker, Node.js (CJS / ESM), Bun, Deno és Cloudflare Workers / Edge) külső csomagok nélkül ([`sbom.cdx.json`](../sbom.cdx.json)), opcionális WebGPU-gyorsítással (automatikus CPU-visszalépéssel).

## Főbb funkciók

- Tiszta JS Transformer inferencia: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) KV-gyorsítótárral, SwiGLU FFN, megosztott vagy különálló `output.weight`, determinisztikus `rng32`, Temperature + Top-K mintavételezés.
- Kvantálás támogatása: Natív dekódolás `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` és `Q6_K` formátumokhoz; egymenetes kódolás `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0` formátumokhoz.
- OpenAI-kompatibilis csevegőmotor (`createEngine`): `chat.completions.create({ messages, stream, ... })`, KV-előtag gyorsítótár újrafelhasználása, távoli modellek gyorsítótárazása Cache API-val (`fetchModel`) és függőségmentes WebGPU compute shader CPU-visszalépéssel.
- Hardverérzékeny korlátok & Edge profilok (`probe` / `limits` / `edgeProfile`): Automatikusan méri a RAM-ot és a GPU VRAM-ot (nincs fix 64 MB korlát), és ehhez igazítja a fájl-, fejléc-, tenzor- és kontextuskereteket.
- Többmodelles betöltő & virtuális futtatókörnyezet (`createMultiLoader` / `createVirtualRuntime`): Párhuzamos betöltés szigorú monoton órás LRU-eltávolítással, lusta virtuális lapozással, bérlőnkénti tokenkvótákkal és `broadcast` funkcióval.
- LLM-to-LLM & külső MI-háló (`createMesh` / `createExternalProvider`): Helyi NanoJSLLM modellek összekapcsolása külső szolgáltatókkal (OpenAI / kompatibilis, Ollama, Google Gemini, Anthropic Claude vagy egyedi függvények) `pipeline`, `debate`, `ensemble` (bíróval) és beépített Circuit Breakerrel ellátott `routeSmart` segítségével.
- Dupla pásztázás nélküli modellszerkesztő (`openEditor`): Memória + IndexedDB biztonsági széf (CRC32 / SHA-256 + Visszavonás/Újra), egymenetes statisztikák és hisztogramok, súlynyírás, újrakvantálás, rétegtörlés (automatikus újraindexeléssel), Linear/SLERP összevonás és egymenetes `.gguf` ↔ `.safetensors` export.
- Mélységi biztonság ([`SECURITY.md`](../SECURITY.md)):
  - Olvasás előtt elutasítja a `.pt` (ZIP) és `.pkl` / `.bin` (pickle) fájlokat.
  - Blokkolja a felhős metaadatok (`169.254.169.254`, `metadata.google.internal`), privát/loopback IP-k, URL-hitelesítő adatok és veszélyes sémák (`javascript:`, `data:`, `file:`) felé irányuló SSRF-kéréseket, stream bájtlimittel (`reader.cancel()`).
  - Eltávolítja az ANSI CSI/OSC terminál escape-szekvenciákat (`termsafe`) és atomi módon írja a CLI-kimenetet (`atomicio`).
  - Védelmet nyújt prototype pollution ellen, kizárólag `textContent` segítségével jeleníti meg a DOM-ot szigorú CSP + `no-referrer` mellett, és tartalmazza a CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) fájlt.


<!-- NANOJSLLM_LATEST_START -->
## Legújabb funkciók (GGUF architektúrák, Transformers.js/MicroGPT API, Hordozható LoRA, Biztonság és Mobil)

- Architektúrák és multimodális: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj` látás, WAV/Mel, 28 kvantálás és `llama2.c` (`parseLlama2C`).
- Magas szintű API: Transformers.js-kompatibilis `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` és hordozható LoRA adapterek (`exportLoRA` / `applyLoRA`).
- Teljesítmény és biztonság: zero-alloc `pick()`, O(N log N) BPE, invertált indexű offline RAG, O(1) szemantikus gyorsítótár (`createSemanticCache`), injekcióvédelem (`createInjectionBarrier`), megerősített `nanojsllm serve` és `nanojsllm pack`.
- Mobil és munkamenet-megőrzés (30 nyelv): automatikus Mobil/Tablet/PC felismerés, álló/fekvő Auto/BE/KI (`NanoLayout`), választható munkamenet-megőrzés (`NanoSession`) és 116 tesztcsomag.
<!-- NANOJSLLM_LATEST_END -->
## Gyors indítás

### OpenAI-kompatibilis csevegés (Node.js / Böngésző / Edge)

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

### LLM-to-LLM & külső MI-háló

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // vagy 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Csővezeték: helyi vázlat -> külső ellenőrzés
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Intelligens átkapcsolás: helyi előnyben, hiba esetén felhő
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

## Weboldalak & 1 soros beágyazó készlet

Minden weboldal automatikusan felismert 30 nyelvű felületet (`i18n.js`) és teljes húzd és ejtsd (Drag & Drop) támogatást tartalmaz:

- [`index.html`](../index.html): Fő helyi csevegőfelület, URL/fájlbetöltő, tenzorvizsgáló és beágyazókód-generátor.
- [`editor.html`](../editor.html): Modellszerkesztő biztonsági széffel (RAM + IndexedDB), statisztikákkal, újrakvantálással, rétegtörléssel, Linear/SLERP összevonással és `.gguf` / `.safetensors` exporttal.
- [`multi.html`](../multi.html): Többmodelles betöltő, virtuális munkaasztal, külső MI-csatlakozó és Broadcast / Pipeline / MI-vita.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakt beágyazható modul és 1 soros szkript.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimális önálló böngészős példa.

### 1 soros beágyazás (`embed-kit.js`)

```html
<!-- Beágyazott modul -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Lebegő gomb a jobb alsó sarokban -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tesztek & ellenőrzés

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Eredet & aláírás-ellenőrzés

Mind a 27 forrás-/HTML-fájl (47 réteg) és a 3 mellékelt modell (9 réteg) passzív, ASCII-biztos, Ed25519 aláírással ellátott többrétegű vízjelet (`PROVENANCE.json`) hordoz.

- Szerzők: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Szerzők

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licenc

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
