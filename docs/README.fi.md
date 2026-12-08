<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Kielet: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | Suomi | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Riippuvuudeton, puhtaalla JavaScriptillä toteutettu LLaMA-tyylinen Transformer-päättelymoottori, turvallinen `.safetensors`- / `.gguf`-jäsennin, yhden läpikäynnin mallieditori, monimalli- / virtuaaliajoympäristö ja LLM-to-LLM- & ulkoisen tekoälyn verkko.

Toimii kaikkialla (Selain, WebWorker, Node.js (CJS / ESM), Bun, Deno ja Cloudflare Workers / Edge) ilman ulkoisia paketteja ([`sbom.cdx.json`](../sbom.cdx.json)) ja valinnaisella WebGPU-kiihdytyksellä (automaattinen CPU-varajärjestelmä).

## Keskeiset ominaisuudet

- Puhdas JS Transformer-päättely: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) KV-välimuistilla, SwiGLU FFN, jaettu tai erillinen `output.weight`, deterministinen `rng32`, Temperature + Top-K -otanta.
- Kvantisointituki: Natiivi purku muodoille `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` ja `Q6_K`; yhden läpikäynnin koodaus muodoille `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- OpenAI-yhteensopiva keskustelumoottori (`createEngine`): `chat.completions.create({ messages, stream, ... })`, KV-etuliitevälimuistin uudelleenkäyttö, etämallien välimuisti Cache API:lla (`fetchModel`) ja riippuvuudeton WebGPU-varjostin CPU-varajärjestelmällä.
- Laitteistotietoiset rajat & Edge-profiilit (`probe` / `limits` / `edgeProfile`): Mittaa automaattisesti RAM- ja GPU-VRAM-muistin (ei kiinteää 64 Mt:n rajaa) ja mukauttaa tiedosto-, otsikko-, tensori- ja kontekstibudjetit.
- Monimallilataaja & virtuaalinen ajoympäristö (`createMultiLoader` / `createVirtualRuntime`): Samanaikainen lataus tiukalla monotonisella LRU-poistolla, laiska virtuaalisivutus, vuokralaiskohtaiset token-kiintiöt ja `broadcast`.
- LLM-to-LLM- & ulkoisen tekoälyn verkko (`createMesh` / `createExternalProvider`): Orkestroi paikalliset NanoJSLLM-mallit yhdessä ulkoisten palvelujen (OpenAI / yhteensopivat, Ollama, Google Gemini, Anthropic Claude tai omat funktiot) kanssa käyttäen `pipeline`, `debate`, `ensemble` (tuomarilla) ja `routeSmart` -ketjuja sisäänrakennetulla Circuit Breakerilla.
- Mallieditori ilman kaksoisskannausta (`openEditor`): Muisti + IndexedDB -varmuuskopioholvi (CRC32 / SHA-256 + Kumoa/Tee uudelleen), yhden läpikäynnin tilastot & histogrammit, karsinta, uudelleenkvantisointi, kerrosten poisto (automaattisella uudelleenindeksoinnilla), Linear/SLERP-yhdistäminen ja yhden läpikäynnin `.gguf` ↔ `.safetensors`-vienti.
- Monikerroksinen tietoturva ([`SECURITY.md`](../SECURITY.md)):
  - Hylkää `.pt` (ZIP) ja `.pkl` / `.bin` (pickle) -tiedostot ennen lukemista.
  - Estää SSRF-hyökkäykset pilvimetatietoihin (`169.254.169.254`, `metadata.google.internal`), yksityisiin/loopback-IP-osoitteisiin, URL-tunnuksiin ja vaarallisiin skeemoihin (`javascript:`, `data:`, `file:`) sekä rajoittaa virran tavumäärää (`reader.cancel()`).
  - Poistaa ANSI CSI/OSC -ohjausmerkit (`termsafe`) ja kirjoittaa CLI-tulosteet atomisesti (`atomicio`).
  - Estää prototyypin saastutuksen, piirtää DOM:n vain `textContent`-ominaisuudella tiukalla CSP + `no-referrer` -suojauksella ja sisältää CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) -tiedoston.


<!-- NANOJSLLM_LATEST_START -->
## Uusimmat ominaisuudet (GGUF-arkkitehtuurit, Transformers.js/MicroGPT-API, Siirrettävä LoRA, Tietoturva & Mobiili)

- Arkkitehtuurit & Multimodaalisuus: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj`-näkö, WAV/Mel, 28 kvantisointia ja `llama2.c` (`parseLlama2C`).
- Korkean tason API: Transformers.js-yhteensopiva `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` ja siirrettävät LoRA-sovittimet (`exportLoRA` / `applyLoRA`).
- Suorituskyky & Tietoturva: zero-alloc `pick()`, O(N log N) BPE, käänteisindeksi-RAG, O(1) semanttinen välimuisti (`createSemanticCache`), injektiosuoja (`createInjectionBarrier`), kovennettu `nanojsllm serve` ja `nanojsllm pack`.
- Mobiili & Istunnon säilytys (30 kieltä): automaattinen Puhelin/Tabletti/PC-tunnistus, suunta Auto/PÄÄLLÄ/POIS (`NanoLayout`), valittava istunnon säilytys (`NanoSession`) ja 116 testisarjaa.
<!-- NANOJSLLM_LATEST_END -->
## Pika-aloitus

### OpenAI-yhteensopiva keskustelu (Node.js / Selain / Edge)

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

### LLM-to-LLM- & ulkoisen tekoälyn verkko

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // tai 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Putki: paikallinen luonnos -> ulkoinen tarkistus
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Älykäs varajärjestelmä: suosi paikallista, siirry pilveen virhetilanteessa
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

## Verkkosivut & 1 rivin upotuspaketti

Kaikki verkkosivut sisältävät automaattisesti tunnistettavan 30 kielen käyttöliittymän (`i18n.js`) ja täyden vedä ja pudota -tuen:

- [`index.html`](../index.html): Paikallinen pääkeskustelu, URL-/tiedostolataaja, tensoritarkastin ja upotuskoodin luonti.
- [`editor.html`](../editor.html): Mallieditori varmuuskopioholvilla (RAM + IndexedDB), tilastoilla, uudelleenkvantisoinnilla, kerrosten poistolla, Linear/SLERP-yhdistämisellä ja `.gguf` / `.safetensors`-viennillä.
- [`multi.html`](../multi.html): Monimallilataaja, virtuaalityöpöytä, ulkoisen tekoälyn liitin ja Broadcast / Pipeline / AI-väittely.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakti upotettava widgetti ja 1 rivin skripti.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimaalinen itsenäinen selain-esimerkki.

### 1 rivin upotus (`embed-kit.js`)

```html
<!-- Upotettu widgetti -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Kelluva painike oikeassa alakulmassa -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Testit & varmennus

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Alkuperä & allekirjoitusten varmennus

Kaikki 27 lähde-/HTML-tiedostoa (47 kerrosta) ja 3 mukana tulevaa mallia (9 kerrosta) sisältävät passiiviset, ASCII-turvalliset, Ed25519-allekirjoitetut monikerrosvesileimat (`PROVENANCE.json`).

- Tekijät: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Tekijät

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisenssi

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
