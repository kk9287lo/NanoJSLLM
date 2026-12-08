<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Γλώσσες: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | Ελληνικά | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Μηχανή συμπερασμού Transformer τύπου LLaMA, ασφαλής αναλυτής `.safetensors` / `.gguf`, επεξεργαστής μοντέλων ενός περάσματος, πολυμοντελικό / εικονικό περιβάλλον εκτέλεσης και δίκτυο LLM-σε-LLM & εξωτερικής ΤΝ σε καθαρή JavaScript χωρίς καμία εξάρτηση.

Εκτελείται παντού (Πρόγραμμα περιήγησης, WebWorker, Node.js (CJS / ESM), Bun, Deno και Cloudflare Workers / Edge) χωρίς εξωτερικά πακέτα ([`sbom.cdx.json`](../sbom.cdx.json)) και με προαιρετική επιτάχυνση WebGPU (αυτόματη εναλλαγή σε CPU).

## Κύρια χαρακτηριστικά

- Συμπερασμός Transformer σε καθαρή JS: Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) με κρυφή μνήμη KV, SwiGLU FFN, κοινό ή ανεξάρτητο `output.weight`, ντετερμινιστικό `rng32`, δειγματοληψία Temperature + Top-K.
- Υποστήριξη κβαντισμού: Εγγενής αποκωδικοποίηση για `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` και `Q6_K`· κωδικοποίηση ενός περάσματος για `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Μηχανή συνομιλίας συμβατή με OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, επαναχρησιμοποίηση προθέματος KV cache, προσωρινή αποθήκευση απομακρυσμένων μοντέλων μέσω Cache API (`fetchModel`) και WebGPU compute shader χωρίς εξαρτήσεις με εναλλαγή σε CPU.
- Όρια προσαρμοσμένα στο υλικό & προφίλ Edge (`probe` / `limits` / `edgeProfile`): Μετρά αυτόματα τη RAM και τη VRAM της GPU (χωρίς σταθερό όριο 64 MB) και προσαρμόζει τα όρια αρχείων, κεφαλίδων, τανυστών και πλαισίου.
- Φορτωτής πολλαπλών μοντέλων & εικονικό runtime (`createMultiLoader` / `createVirtualRuntime`): Ταυτόχρονη φόρτωση με αυστηρή εκκαθάριση LRU μονοτονικού ρολογιού, τεμπέλικη εικονική σελιδοποίηση, όρια token ανά μισθωτή και `broadcast`.
- Δίκτυο LLM-σε-LLM & εξωτερικής ΤΝ (`createMesh` / `createExternalProvider`): Ενορχήστρωση τοπικών μοντέλων NanoJSLLM μαζί με εξωτερικούς παρόχους (OpenAI / συμβατά, Ollama, Google Gemini, Anthropic Claude ή προσαρμοσμένες συναρτήσεις) μέσω `pipeline`, `debate`, `ensemble` (με κριτή) και `routeSmart` με ενσωματωμένο Circuit Breaker.
- Επεξεργαστής μοντέλων χωρίς διπλή σάρωση (`openEditor`): Θησαυροφυλάκιο αντιγράφων ασφαλείας σε μνήμη + IndexedDB (CRC32 / SHA-256 + Αναίρεση/Επανάληψη), στατιστικά & ιστογράμματα ενός περάσματος, κλάδεμα, επανακβαντισμός, αφαίρεση επιπέδων (με αυτόματη επαναδεικτοδότηση), συγχώνευση Linear/SLERP και εξαγωγή `.gguf` ↔ `.safetensors` σε ένα πέρασμα.
- Ασφάλεια σε βάθος ([`SECURITY.md`](../SECURITY.md)):
  - Απορρίπτει `.pt` (ZIP) και `.pkl` / `.bin` (pickle) πριν την ανάγνωση.
  - Αποκλείει SSRF προς μεταδεδομένα cloud (`169.254.169.254`, `metadata.google.internal`), ιδιωτικές/τοπικές IP, διαπιστευτήρια σε URL και μη ασφαλή σχήματα (`javascript:`, `data:`, `file:`) με όριο byte ροής (`reader.cancel()`).
  - Αφαιρεί ακολουθίες διαφυγής τερματικού ANSI CSI/OSC (`termsafe`) και γράφει εξόδους CLI ατομικά (`atomicio`).
  - Αποτρέπει τη ρύπανση πρωτοτύπων, αποδίδει το DOM μόνο με `textContent` υπό αυστηρή CSP + `no-referrer` και περιλαμβάνει CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Νεότερα χαρακτηριστικά (Αρχιτεκτονικές GGUF, API Transformers.js/MicroGPT, Φορητό LoRA, Ασφάλεια & Κινητά)

- Αρχιτεκτονικές & Πολυτροπικότητα: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, όραση `mmproj`, WAV/Mel, 28 κβαντισμοί και `llama2.c` (`parseLlama2C`).
- Υψηλού επιπέδου API: `pipeline()` συμβατό με Transformers.js, `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, `Value` autograd / `createMicroGPT()` και φορητοί προσαρμογείς LoRA (`exportLoRA` / `applyLoRA`).
- Απόδοση & Ασφάλεια: zero-alloc `pick()`, BPE O(N log N), offline RAG με ανεστραμμένο ευρετήριο, σημασιολογική cache O(1) (`createSemanticCache`), φράγμα έγχυσης (`createInjectionBarrier`), ενισχυμένο `nanojsllm serve` και `nanojsllm pack`.
- Κινητά & Διατήρηση συνεδρίας (30 γλώσσες): αυτόματη ανίχνευση Κινητό/Tablet/PC, προσανατολισμός Αυτόματο/ΝΑΙ/ΟΧΙ (`NanoLayout`), επιλέξιμη διατήρηση συνεδρίας (`NanoSession`) και 116 σουίτες δοκιμών.
<!-- NANOJSLLM_LATEST_END -->
## Γρήγορη εκκίνηση

### Συνομιλία συμβατή με OpenAI (Node.js / Πρόγραμμα περιήγησης / Edge)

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

### Δίκτυο LLM-σε-LLM & εξωτερικής ΤΝ

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // ή 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Αλυσίδα: τοπικό προσχέδιο -> εξωτερικός έλεγχος
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Έξυπνη εναλλαγή: προτεραιότητα στο τοπικό, εφεδρεία στο cloud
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

## Ιστοσελίδες & ενσωμάτωση σε 1 γραμμή

Όλες οι ιστοσελίδες περιλαμβάνουν διεπαφή 30 γλωσσών με αυτόματη ανίχνευση (`i18n.js`) και πλήρη υποστήριξη μεταφοράς και απόθεσης (Drag & Drop):

- [`index.html`](../index.html): Κύρια τοπική συνομιλία, φόρτωση URL/αρχείων, επιθεωρητής τανυστών και γεννήτρια κώδικα ενσωμάτωσης.
- [`editor.html`](../editor.html): Επεξεργαστής μοντέλων με θησαυροφυλάκιο αντιγράφων (RAM + IndexedDB), στατιστικά, επανακβαντισμό, αφαίρεση επιπέδων, συγχώνευση Linear/SLERP και εξαγωγή `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Φορτωτής πολλαπλών μοντέλων, εικονικός πάγκος, σύνδεση εξωτερικής ΤΝ και Broadcast / Pipeline / Συζήτηση ΤΝ.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): Συμπαγές ενσωματώσιμο widget και σενάριο 1 γραμμής.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ελάχιστο αυτόνομο παράδειγμα περιηγητή.

### Ενσωμάτωση σε 1 γραμμή (`embed-kit.js`)

```html
<!-- Ενσωματωμένο widget -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Αιωρούμενο κουμπί κάτω δεξιά -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Δοκιμές & επαλήθευση

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Προέλευση & επαλήθευση υπογραφών

Και τα 27 αρχεία κώδικα/HTML (47 επίπεδα) και τα 3 ενσωματωμένα μοντέλα (9 επίπεδα) φέρουν παθητικά, ασφαλή σε ASCII, υπογεγραμμένα με Ed25519 πολυεπίπεδα υδατογραφήματα (`PROVENANCE.json`).

- Δημιουργοί: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Δημιουργοί

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Άδεια

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
