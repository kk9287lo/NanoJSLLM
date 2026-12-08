<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

भाषाएँ: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | हिन्दी | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

शून्य बाहरी निर्भरता वाला, शुद्ध JavaScript में बना LLaMA-शैली का Transformer इन्फ़रेंस इंजन, सुरक्षित `.safetensors` / `.gguf` पार्सर, 1-पास मॉडल एडिटर, मल्टी-मॉडल / वर्चुअल रनटाइम, और LLM-to-LLM व बाहरी AI मेश।

कहीं भी चलता है (ब्राउज़र, WebWorker, Node.js (CJS / ESM), Bun, Deno, और Cloudflare Workers / Edge) बिना किसी बाहरी पैकेज ([`sbom.cdx.json`](../sbom.cdx.json)) और वैकल्पिक WebGPU त्वरण (स्वचालित CPU फ़ॉलबैक) के साथ।

## मुख्य विशेषताएँ

- शुद्ध JS Transformer इन्फ़रेंस: Pre-RMSNorm, RoPE, Multi-Head Attention व GQA (`head_count_kv`) KV कैश के साथ, SwiGLU FFN, tied या untied `output.weight`, नियतात्मक `rng32`, Temperature + Top-K सैंपलिंग।
- क्वांटाइज़ेशन समर्थन: `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` और `Q6_K` की नेटिव डिकोडिंग; `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0` की 1-पास एन्कोडिंग।
- OpenAI-संगत चैट इंजन (`createEngine`): `chat.completions.create({ messages, stream, ... })`, KV प्रीफ़िक्स कैश पुन: उपयोग, Cache API रिमोट मॉडल कैशिंग (`fetchModel`), और CPU फ़ॉलबैक के साथ शून्य-निर्भरता WebGPU शेडर।
- हार्डवेयर-जागरूक सीमाएँ और Edge प्रोफ़ाइल (`probe` / `limits` / `edgeProfile`): PC RAM व GPU VRAM को स्वतः मापता है (कोई निश्चित 64 MB सीमा नहीं) और फ़ाइल, हेडर, टेंसर व कॉन्टेक्स्ट बजट को अनुकूलित करता है।
- मल्टी-मॉडल लोडर व वर्चुअल रनटाइम (`createMultiLoader` / `createVirtualRuntime`): मोनोटोनिक-क्लॉक आधारित सख़्त LRU ऑटो-इविक्शन, लेज़ी वर्चुअल पेजिंग, टेनेंट टोकन कोटा और मल्टी-मॉडल `broadcast`।
- LLM-to-LLM व बाहरी AI मेश (`createMesh` / `createExternalProvider`): स्थानीय NanoJSLLM मॉडलों को बाहरी AI (OpenAI / संगत, Ollama, Google Gemini, Anthropic Claude या कस्टम फ़ंक्शन) के साथ `pipeline`, `debate`, `ensemble` (जज सहित) और बिल्ट-इन Circuit Breaker वाले `routeSmart` के माध्यम से जोड़ें।
- डबल-स्कैन रहित मॉडल एडिटर (`openEditor`): मेमोरी + IndexedDB पूर्ण बैकअप वॉल्ट (CRC32 / SHA-256 + Undo/Redo), 1-पास वेट आँकड़े व हिस्टोग्राम, प्रूनिंग, री-क्वांटाइज़ेशन, लेयर हटाना (स्वतः री-इंडेक्सिंग सहित), Linear/SLERP मर्ज और 1-पास `.gguf` ↔ `.safetensors` एक्सपोर्ट।
- गहन सुरक्षा ([`SECURITY.md`](../SECURITY.md)):
  - पढ़ने से पहले `.pt` (ZIP) और `.pkl` / `.bin` (pickle) को अस्वीकार करता है।
  - क्लाउड मेटाडेटा (`169.254.169.254`, `metadata.google.internal`), लोकल/प्राइवेट IP, URL क्रेडेंशियल और असुरक्षित स्कीम (`javascript:`, `data:`, `file:`) पर SSRF रोकता है और स्ट्रीमिंग बाइट सीमा (`reader.cancel()`) लागू करता है।
  - ANSI CSI/OSC टर्मिनल एस्केप अनुक्रम हटाता है (`termsafe`) और CLI आउटपुट को एटॉमिक रूप से लिखता है (`atomicio`)।
  - प्रोटोटाइप पॉल्यूशन रोकता है, सख़्त CSP + `no-referrer` के साथ केवल `textContent` से DOM रेंडर करता है, और CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) शामिल है।


<!-- NANOJSLLM_LATEST_START -->
## नवीनतम सुविधाएँ (GGUF आर्किटेक्चर, Transformers.js/MicroGPT API, पोर्टेबल LoRA, एंटी-हाईजैक सुरक्षा और मोबाइल)

- आर्किटेक्चर और मल्टीमोडल: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj` विज़न, WAV/Mel, 28 क्वांटाइज़ेशन और `llama2.c` (`parseLlama2C`).
- हाई-लेवल API: Transformers.js-संगत `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` ऑटोग्रैड / `createMicroGPT()`, तथा पोर्टेबल LoRA एडैप्टर (`exportLoRA` / `applyLoRA`).
- प्रदर्शन और सुरक्षा: ज़ीरो-एलॉक `pick()`, O(N log N) BPE, इनवर्टेड-इंडेक्स ऑफ़लाइन RAG, O(1) सेमांटिक कैश (`createSemanticCache`), इंजेक्शन बैरियर (`createInjectionBarrier`), सुरक्षित `nanojsllm serve` और `nanojsllm pack`.
- मोबाइल और सत्र सुरक्षा (30 भाषाएँ): फ़ोन/टैबलेट/PC ऑटो-डिटेक्शन, दिशा ऑटो/ON/OFF (`NanoLayout`), चयन योग्य सत्र संरक्षण (`NanoSession`) और 116 परीक्षण सूट।
<!-- NANOJSLLM_LATEST_END -->
## त्वरित शुरुआत

### OpenAI-संगत चैट (Node.js / ब्राउज़र / Edge)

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

### LLM-to-LLM और बाहरी AI मेश

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // या 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// रिले पाइपलाइन: स्थानीय ड्राफ्ट -> बाहरी समीक्षा
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// स्मार्ट फ़ेलओवर: पहले स्थानीय, विफल होने पर क्लाउड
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

## वेब पेज और 1-लाइन एम्बेड किट

सभी वेब पेज 30-भाषा स्वतः-पहचान UI (`i18n.js`) और पूर्ण ड्रैग-एंड-ड्रॉप का समर्थन करते हैं:

- [`index.html`](../index.html): मुख्य स्थानीय चैट प्लेग्राउंड, URL/फ़ाइल लोडर, टेंसर इंस्पेक्टर और एम्बेड कोड जनरेटर।
- [`editor.html`](../editor.html): पूर्ण बैकअप वॉल्ट (मेमोरी + IndexedDB), 1-पास आँकड़े, री-क्वांटाइज़ेशन, लेयर हटाना, Linear/SLERP मर्ज और `.gguf` / `.safetensors` एक्सपोर्ट वाला मॉडल एडिटर।
- [`multi.html`](../multi.html): मल्टी-मॉडल लोडर, वर्चुअल रनटाइम वर्कबेंच, बाहरी AI कनेक्टर और Broadcast / Pipeline / AI डिबेट रनर।
- [`embed.html`](../embed.html) और [`embed-kit.js`](../embed-kit.js): कॉम्पैक्ट एम्बेड विजेट और 1-लाइन स्क्रिप्ट।
- [`examples/browser-demo.html`](../examples/browser-demo.html): न्यूनतम स्टैंडअलोन ब्राउज़र उदाहरण।

### 1-लाइन एम्बेड (`embed-kit.js`)

```html
<!-- इनलाइन विजेट -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- नीचे-दाएँ फ़्लोटिंग बटन -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## परीक्षण और सत्यापन

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## स्रोत प्रमाण और सत्यापन

सभी 27 सोर्स/HTML फ़ाइलों (47 परतें) और 3 शामिल मॉडलों (9 परतें) में Ed25519-हस्ताक्षरित निष्क्रिय ASCII बहु-स्तरीय वॉटरमार्क (`PROVENANCE.json`) मौजूद हैं।

- लेखक: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## लेखक

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## लाइसेंस

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
