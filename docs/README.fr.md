<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Langues: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | Français | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Moteur d'inférence Transformer de style LLaMA, analyseur sécurisé `.safetensors` / `.gguf`, éditeur de modèles en une passe, runtime multi-modèles / virtuel et maillage LLM-à-LLM & IA externe en JavaScript pur sans aucune dépendance.

Fonctionne partout (Navigateur, WebWorker, Node.js (CJS / ESM), Bun, Deno et Cloudflare Workers / Edge) sans paquet externe ([`sbom.cdx.json`](../sbom.cdx.json)), avec accélération WebGPU optionnelle (repli automatique sur CPU).

## Fonctionnalités clés

- Inférence Transformer en JS pur : Pre-RMSNorm, RoPE, Multi-Head Attention & GQA (`head_count_kv`) avec cache KV, SwiGLU FFN, `output.weight` lié ou indépendant, `rng32` déterministe, échantillonnage Temperature + Top-K.
- Prise en charge de la quantification : Décodage natif pour `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` et `Q6_K` ; encodage en une passe pour `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Moteur de chat compatible OpenAI (`createEngine`) : `chat.completions.create({ messages, stream, ... })`, réutilisation du cache de préfixe KV, mise en cache de modèles distants via Cache API (`fetchModel`) et shader de calcul WebGPU sans dépendance avec repli CPU.
- Limites adaptées au matériel & profils Edge (`probe` / `limits` / `edgeProfile`) : Mesure automatiquement la RAM et la VRAM GPU (sans plafond fixe de 64 Mo) et ajuste les budgets de fichiers, d'en-têtes, de tenseurs et de contexte.
- Chargeur multi-modèles & runtime virtuel (`createMultiLoader` / `createVirtualRuntime`) : Chargement concurrent avec éviction LRU stricte à horloge monotone, pagination virtuelle paresseuse, quotas de tokens par locataire et diffusion multi-modèles (`broadcast`).
- Maillage LLM-à-LLM & IA externe (`createMesh` / `createExternalProvider`) : Orchestrez plusieurs modèles NanoJSLLM locaux avec des fournisseurs externes (OpenAI / compatible, Ollama, Google Gemini, Anthropic Claude ou fonctions personnalisées) via `pipeline`, `debate`, `ensemble` (avec juge) et `routeSmart` avec disjoncteur (Circuit Breaker) intégré.
- Éditeur de modèles sans double balayage (`openEditor`) : Coffre de sauvegarde absolue en mémoire + IndexedDB (CRC32 / SHA-256 + Annuler/Rétablir), statistiques et histogrammes en une passe, élagage par amplitude, requantification, suppression de couches (avec réindexation automatique), fusion Linear/SLERP et export croisé `.gguf` ↔ `.safetensors` en une passe.
- Sécurité en profondeur ([`SECURITY.md`](../SECURITY.md)) :
  - Rejette `.pt` (ZIP) et `.pkl` / `.bin` (pickle) avant lecture.
  - Bloque les SSRF vers les métadonnées cloud (`169.254.169.254`, `metadata.google.internal`), les IP locales/privées, les identifiants intégrés dans l'URL et les schémas dangereux (`javascript:`, `data:`, `file:`), avec limite d'octets en streaming (`reader.cancel()`).
  - Supprime les séquences d'échappement ANSI CSI/OSC (`termsafe`) et écrit les sorties CLI de manière atomique (`atomicio`).
  - Bloque la pollution de prototype, affiche le DOM via `textContent` avec CSP stricte + `no-referrer` et fournit le fichier CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Nouveautés (Architectures GGUF, API Transformers.js/MicroGPT, LoRA portable, Sécurité anti-détournement et Mobile)

- Architectures et multimodal : NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, vision `mmproj`, audio WAV/Mel, 28 quantifications, streaming OPFS et `llama2.c` (`parseLlama2C`).
- APIs haut niveau : `pipeline()` compatible Transformers.js (QA sourcé), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, autograd `Value` / `createMicroGPT()` et adaptateurs LoRA portables (`exportLoRA` / `applyLoRA`).
- Performance et sécurité : `pick()` zéro-allocation, BPE O(N log N), RAG à index inversé, cache sémantique O(1) (`createSemanticCache`), barrière anti-injection (`createInjectionBarrier`), `nanojsllm serve` durci (DNS rebinding, CORS strict, auth Bearer temps constant, blocage SSRF/3xx) et `nanojsllm pack`.
- Mobile et persistance de session (30 langues) : détection Mobile/Tablette/PC avec orientation Auto/ON/OFF (`NanoLayout`), sauvegarde de session au choix (`NanoSession`) et 116 suites de tests.
<!-- NANOJSLLM_LATEST_END -->
## Démarrage rapide

### Chat compatible OpenAI (Node.js / Navigateur / Edge)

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

### Maillage LLM-à-LLM & IA externe

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // ou 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline relais : brouillon local -> revue externe
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Bascule intelligente : local en priorité, repli sur le cloud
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

## Pages Web & kit d'intégration en 1 ligne

Toutes les pages web intègrent une interface auto-détectée en 30 langues (`i18n.js`) et le glisser-déposer complet :

- [`index.html`](../index.html) : Chat local principal, chargeur URL/fichier, inspecteur de tenseurs et générateur de code d'intégration.
- [`editor.html`](../editor.html) : Éditeur de modèles avec coffre de sauvegarde absolue (mémoire + IndexedDB), statistiques en une passe, requantification, suppression de couches, fusion Linear/SLERP et export `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html) : Chargeur multi-modèles, banc d'essai virtuel, connecteur d'IA externe et exécuteur Broadcast / Pipeline / Débat IA.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js) : Widget compact intégrable et script en une ligne.
- [`examples/browser-demo.html`](../examples/browser-demo.html) : Exemple minimal autonome pour navigateur.

### Intégration en 1 ligne (`embed-kit.js`)

```html
<!-- Widget intégré -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Bouton flottant en bas à droite -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Tests et vérification

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Provenance et vérification

Les 27 fichiers source/HTML (47 couches) et les 3 modèles intégrés (9 couches) contiennent des filigranes d'attribution passifs en ASCII signés par Ed25519 (`PROVENANCE.json`).

- Auteurs : `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Auteurs

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licence

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
