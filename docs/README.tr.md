<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Diller: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | Türkçe | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Sıfır bağımlılıklı, saf JavaScript ile yazılmış LLaMA tarzı Transformer çıkarım motoru, güvenli `.safetensors` / `.gguf` ayrıştırıcısı, tek geçişli model düzenleyici, çoklu model / sanal çalışma zamanı ve LLM-to-LLM & harici YZ ağı.

Her yerde çalışır (Tarayıcı, WebWorker, Node.js (CJS / ESM), Bun, Deno ve Cloudflare Workers / Edge) harici paket olmadan ([`sbom.cdx.json`](../sbom.cdx.json)) ve isteğe bağlı WebGPU hızlandırmasıyla (otomatik CPU geri dönüşlü).

## Temel Özellikler

- Saf JS Transformer Çıkarımı: Pre-RMSNorm, RoPE, Multi-Head Attention ve KV önbellekli GQA (`head_count_kv`), SwiGLU FFN, bağlı veya bağımsız `output.weight`, deterministik `rng32`, Temperature + Top-K örnekleme.
- Nicemleme (Quantization) Desteği: `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` ve `Q6_K` için yerel çözümleme; `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0` için tek geçişli kodlama.
- OpenAI Uyumlu Sohbet Motoru (`createEngine`): `chat.completions.create({ messages, stream, ... })`, KV önek önbelleği yeniden kullanımı, Cache API ile uzak model önbellekleme (`fetchModel`) ve CPU geri dönüşlü bağımlılıksız WebGPU hesaplama gölgelendiricisi.
- Donanım Duyarlı Sınırlar & Edge Profilleri (`probe` / `limits` / `edgeProfile`): RAM ve GPU VRAM'i otomatik ölçer (sabit 64 MB sınırı yok) ve dosya, başlık, tensör ile bağlam bütçelerini uyarlar.
- Çoklu Model Yükleyici & Sanal Çalışma Zamanı (`createMultiLoader` / `createVirtualRuntime`): Monotonik saatli katı LRU otomatik boşaltma, tembel sanal sayfalama, kiracı bazlı jeton kotaları ve çoklu model `broadcast`.
- LLM-to-LLM & Harici YZ Ağı (`createMesh` / `createExternalProvider`): Yerel NanoJSLLM modellerini harici sağlayıcılarla (OpenAI / uyumlu, Ollama, Google Gemini, Anthropic Claude veya özel işlevler) `pipeline`, `debate`, `ensemble` (hakemli) ve yerleşik Circuit Breaker içeren `routeSmart` ile orkestre edin.
- Çift Taramasız Model Düzenleyici (`openEditor`): Bellek + IndexedDB mutlak yedekleme kasası (CRC32 / SHA-256 + Geri Al/Yinele), tek geçişli ağırlık istatistikleri ve histogramlar, budama, yeniden nicemleme, katman silme (otomatik yeniden indeksleme ile), Linear/SLERP birleştirme ve tek geçişli `.gguf` ↔ `.safetensors` dışa aktarma.
- Derinlemesine Savunma Güvenliği ([`SECURITY.md`](../SECURITY.md)):
  - `.pt` (ZIP) ve `.pkl` / `.bin` (pickle) dosyalarını okumadan önce reddeder.
  - Bulut meta verilerine (`169.254.169.254`, `metadata.google.internal`), yerel/özel IP'lere, URL içi kimlik bilgilerine ve güvensiz şemalara (`javascript:`, `data:`, `file:`) yönelik SSRF saldırılarını engeller ve akış bayt sınırı (`reader.cancel()`) uygular.
  - ANSI CSI/OSC terminal kaçış dizilerini temizler (`termsafe`) ve CLI çıktılarını atomik olarak yazar (`atomicio`).
  - Prototip kirlenmesini engeller, DOM'u yalnızca `textContent` ile katı CSP + `no-referrer` altında işler ve CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) içerir.


<!-- NANOJSLLM_LATEST_START -->
## En Yeni Özellikler (GGUF Mimarileri, Transformers.js/MicroGPT API, Taşınabilir LoRA, Güvenlik ve Mobil)

- Mimariler ve Çok Modlu: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, `mmproj` görüntü, WAV/Mel, 28 nicemleme ve `llama2.c` (`parseLlama2C`).
- Yüksek Düzey API: Transformers.js uyumlu `pipeline()`, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` ve taşınabilir LoRA adaptörleri (`exportLoRA` / `applyLoRA`).
- Performans ve Güvenlik: Sıfır ayırmalı `pick()`, O(N log N) BPE, ters dizinli çevrimdışı RAG, O(1) anlamsal önbellek (`createSemanticCache`), enjeksiyon bariyeri (`createInjectionBarrier`), güçlendirilmiş `nanojsllm serve` ve `nanojsllm pack`.
- Mobil ve Oturum Koruma (30 dil): Telefon/Tablet/PC otomatik algılama, Dikey/Yatay Oto/AÇIK/KAPALI (`NanoLayout`), seçilebilir oturum koruma (`NanoSession`) ve 116 test paketi.
<!-- NANOJSLLM_LATEST_END -->
## Hızlı Başlangıç

### OpenAI Uyumlu Sohbet (Node.js / Tarayıcı / Edge)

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

### LLM-to-LLM & Harici YZ Ağı

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // veya 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Ardışık boru hattı: yerel taslak -> harici inceleme
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Akıllı yük devretme: önce yerel, hata olursa bulut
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

## Web Sayfaları & Tek Satırda Gömme Kiti

Tüm web sayfaları otomatik algılanan 30 dilli arayüz (`i18n.js`) ve tam sürükle-bırak desteği içerir:

- [`index.html`](../index.html): Ana yerel sohbet alanı, URL/dosya yükleyici, tensör inceleyici ve gömme kodu üretici.
- [`editor.html`](../editor.html): Mutlak yedekleme kasası (Bellek + IndexedDB), tek geçişli istatistikler, yeniden nicemleme, katman silme, Linear/SLERP birleştirme ve `.gguf` / `.safetensors` dışa aktarma destekli model düzenleyici.
- [`multi.html`](../multi.html): Çoklu model yükleyici, sanal çalışma alanı, harici YZ bağlayıcısı ve Broadcast / Pipeline / YZ Tartışması çalıştırıcısı.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Kompakt gömülebilir araç ve tek satırlık betik.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimal bağımsız tarayıcı örneği.

### Tek Satırda Gömme (`embed-kit.js`)

```html
<!-- Satır içi araç -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Sağ alt yüzen düğme -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Testler & Doğrulama

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Köken & İmza Doğrulama

27 kaynak/HTML dosyasının tamamı (47 katman) ve 3 paketli model (9 katman) Ed25519 imzalı pasif, ASCII güvenli çok katmanlı filigranlar (`PROVENANCE.json`) taşır.

- Yazarlar: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Yazarlar

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisans

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
