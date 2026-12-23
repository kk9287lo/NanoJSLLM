<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Langues: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | Français | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Runtime LLM en JavaScript pur sans dépendance, éditeur de modèles et maillage local/externe, associé à un moteur multi-GPU 100% Rust pur sans Node (`nanojsllm-shell`) et à un ordinateur d'IA UEFI bare-metal `#![no_std]` sans système d'exploitation (`BOOTX64.EFI`).

Fonctionne dans les navigateurs, WebWorkers, Node.js (CJS/ESM), Bun, Deno et Cloudflare Workers sans aucun paquet d'exécution externe ([`sbom.cdx.json`](../sbom.cdx.json)), ou de manière totalement autonome avec 0 Chrome, 0 Node.js et 0 crate Cargo externe sous Windows, Linux, macOS, Docker et micrologiciel UEFI x86_64 bare-metal. Pure-JS s'appuie sur l'accélération WebGPU optionnelle (85 pipelines WGSL compilés à la demande), 42 noyaux WASM SIMD128 intégrés et un `WorkerPool` multicœur sans verrou, avec repli automatique et fluide vers des noyaux CPU tuilés.

## Capacités

| Domaine | Détails |
| --- | --- |
| Architectures | Découverte structurelle automatique indépendante de l'architecture pour les Transformers et modèles hybrides inédits ou futurs (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE par couche, MLA séparé 2D/3D, K=V liés, QK/V-Norm, LayerScale vectoriel, biais linear/FFN/router/head), plus prise en charge vérifiée de DeepSeek-V4.1 (282.85 Go 7 fragments MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + pré-tokeniseur BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"` + `ReasoningBudgetGuard` sûr pour UTF-8 + `CompositeConstraint` sans interblocage, vérifié jusqu'à `11.22 tok/s` en mode Split-Resident `49/52L + Head GPU` sur 13.44 Go `GSQ-RCO-IQ3_S`), `qwen4exp` natif (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), attention latente conjointe KV `INK2LAT2`/`CISA` + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) et `DFlash`/`DFlash-2` résident sur GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT et RWKV (en Pure-JS comme en Pure-Rust) |
| Quantification (39 formats GGUF) | 39 formats de quantification GGUF incluant `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (avec échelles associées `.scale`/`.input_scale`) et `Q2_0_g64` (15 dtypes encodables + 9 `QUANT_RECIPES` à précision mixte ; 21 dtypes `#![no_std]` en UEFI) |
| Formats et stockage | `.gguf` (dont streaming multi-fragments `-NNNNN-of-NNNNN` et OPFS), `.safetensors`, conteneurs hiérarchiques `.photon` v1, `llama2.c .bin`, vision GGUF `mmproj` en Pure-JS et Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, décodeur PNG/BMP/PPM sans crate externe), audio WAV/Log-Mel |
| Accélération et KV | Pure-JS : 85 pipelines WebGPU WGSL compilés à la demande, 42 noyaux WASM SIMD128 intégrés, `WorkerPool` sans verrou ; Pure-Rust Multi-GPU zéro crate : NVIDIA CUDA PTX 7.0 (`dp4a`, les 7 noyaux natifs de grille IQ PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, délestage partiel par couches `Split-Resident` Zero-Sync GPU + CPU AVX2 à 2 lignes `0..split_l` + `Head` GPU incluant AVX2 à 2 lignes `IQ3_XXS`/`IQ4_XS`, gouvernance VRAM sensible à la charge engagée Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Tensor Core MMA matériel `m16n8k16`, `copy_stream` asynchrone, banque VRAM MoE scindée Permanent/Dynamic à 8 classes `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd ; `KvCache` CPU Zero-OOM paresseux par dalles extensibles de 512 tokens (`0` octet CPU sur les couches résidentes sur GPU) + cache KV hiérarchisé BasinKV `NVFP4` 4.5 bits + indexation de blocs froids `SPHERE_INT4` + dalles paresseuses CUDA `NVFP4`, ainsi que cache KV `f16`/`q8`/`k8v4` et instantanés KV SSD `NJKV2` |
| APIs haut niveau, entraînement et MCP | `createEngine` et `--serve` compatibles OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` natifs, suite de décodage spéculatif : `NgramModPool` par emplacement, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` avec convolution à 2 étages + sélecteur bilinéaire + anneau 2304, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, vérification probabiliste exacte et Gemma-4 `nextn` MTP), télémétrie NVML 2s sans blocage (`/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` authentifié), serveur et client MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), entraîneur QLoRA/DoRA Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + export PEFT/GGUF), `pipeline()` compatible Transformers.js, entraînement depuis zéro (`Value`, `createMicroGPT`) |
| Éditeur de modèles | Export en une passe et en streaming >2 Go `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + fragmenté), sauvegardes mémoire et IndexedDB (CRC32/SHA-256), Annuler/Rétablir, requantification 15 dtypes + 9 recettes et imatrix, édition de couches et `frankenmerge`, fusion Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portable (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) et empilement à chaud Multi-LoRA/DoRA non destructif à l'exécution |
| Multi-modèles et média en direct | RAG hybride hors ligne (BM25 + Dense + RRF + chargeur de dossiers), cache sémantique LRU O(1), décodage spéculatif, chargeur multi-modèles, pool adaptatif de réplicas, Model Council (`createModelCouncil`), entrée vocale/enregistrement WAV/TTS/webcam (`createLiveMedia`) |
| Sécurité | Rejette `.pt` / `.pkl` avant analyse, chiffrement de modèle AES-256-GCM, barrière à 5 couches contre les injections de prompt/RAG/outil (`createInjectionBarrier`), `runJsSandboxAsync` isolé par royaume, pare-feu PII (`createPrivacyFirewall`), `EndpointRegistryGuard` par utilisateur résistant aux liens symboliques, audit adversarial red-team multi-passes corrigeant 91 bogues (dont gardes d'alignement/NULL des pointeurs périphériques CUDA, SIMD par lots masqué par CPUID, troncature du KV obsolète dans `KvCache::copy_prefix_from` et table `f16Tbl` autonome sur le tas JS lors de `mem.grow`), `nanojsllm serve` / MCP / espace de travail Pure-Rust durci (blocage des liens symboliques, ADS et périphériques réservés, bac à sable borné, garde SSRF/CRLF en boucle locale, mises à jour atomiques HTTPS uniquement) et vérification UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Démarrage rapide

### Essayer localement après clonage (aucun `npm install` requis)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Lancer la démo Node.js avec le modèle js-nano inclus
npm run demo

# Ou démarrer un serveur statique local pour l'interface Web (ouvrir http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternative : python -m http.server 8000
# Ou ouvrir NanoJSLLM-all.html directement dans un navigateur sans serveur
```

### `pipeline()` (compatible Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat compatible OpenAI avec barrière anti-injection

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const engine = NanoJSLLM.createEngine();
await engine.load(fs.readFileSync('model/js-nano.q4_0.gguf'));
const safeEngine = NanoJSLLM.createInjectionBarrier({ blockOnHighRisk: true }).wrapEngine(engine);

const res = await safeEngine.chat.completions.create({
  messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }],
  max_tokens: 64,
  temperature: 0
});
console.log(res.choices[0].message.content);
```

### CLI (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm inspect-lora adapter_model.safetensors
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい" --lora adapter.safetensors:1.0
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm requant model/js-nano.q8_0.gguf out.q4km.gguf Q4_K_M
npx nanojsllm merge base.gguf tuned.gguf merged.gguf --mode slerp --alpha 0.5
npx nanojsllm apply-lora base.gguf adapter.safetensors baked.gguf --scale 1.0
npx nanojsllm extract-lora tuned.gguf base.gguf extracted.safetensors --rank 8
npx nanojsllm serve model/js-nano.q4_0.gguf --port 11435 --lora adapter.safetensors --token my-secret --rpm 120
npx nanojsllm mcp-server model/js-nano.q4_0.gguf
npx nanojsllm uefi-image model/js-nano.q4_0.gguf --out dist/uefi/nanojsllm-uefi.img
npx nanojsllm pack model/js-nano.q4_0.gguf offline-ai.html --title "Offline AI"
```

## Interface Web et Kit d'intégration

Toutes les pages incluent une localisation complète en 30 langues (449 clés x 30 langues dans `i18n.js`, zéro repli), le maintien actif sans déchargement (`NanoKeepAlive`), une mise en page adaptative téléphone/tablette/bureau (`NanoLayout`), la persistance optionnelle de session (`NanoSession`) et le chargement par glisser-déposer multi-fragments/DFlash/Vision/LoRA.

- [`index.html`](../index.html) : Espace de travail complet avec modes Chat et Agent de code autonome, ruban de télémétrie en direct (tok/s, TPM, ETA, utilisation GPU, jauge de contexte), chargeur multi-fragments/DFlash/Vision mmproj, RAG de dossiers, média voix/caméra, inspecteur de tenseurs et générateur de code d'intégration.
- [`chat.html`](../chat.html) : Interface épurée dédiée au chat sans panneaux Code/Agent (également fournie en fichier unique hors ligne `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html) : Éditeur de modèles en une passe avec sauvegardes, statistiques, requantification, suppression de couches, fusion et ajustement fin LoRA/DoRA.
- [`multi.html`](../multi.html) : Pagination virtuelle multi-modèles, connecteurs IA externes, Broadcast / Pipeline / Debate et Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js) : Widget compact intégrable et script de chargement en une ligne.
- [`examples/browser-demo.html`](../examples/browser-demo.html) : Exemple minimal autonome pour navigateur.

## Importation en fichier unique ou modulaire

Importez le bundle en fichier unique (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) ou des sous-chemins individuels (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Natif Pure-Rust sans Node et UEFI bare-metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Exécutez l'intégralité du moteur de navigateur de bureau à 7 onglets, la CLI d'inférence, le serveur OpenAI, le serveur MCP 2025-03-26, l'entraîneur QLoRA/DoRA, le maillage local RAG/Workspace/Editor/Council et le générateur d'image OS UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 dtypes `#![no_std]`, moteur GPU PCIe bare-metal universel multifournisseur, clavier unifié `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, souris/tactile `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, et énumération en direct `EFI_USB_IO_PROTOCOL` + réanalyse USB hot-plug après démarrage) avec 0 Node.js, 0 Chrome et 0 crate Cargo externe (vérifié sous Windows, Docker Linux x86_64 sans `node` et démarrage réel sous firmware UEFI QEMU/OVMF avec double GPU + USB xHCI/PS2 — voir [`shell/README.md`](../shell/README.md) et [`uefi/README.fr.md`](uefi/README.fr.md) pour les guides complets de démarrage USB/QEMU/Docker et des commandes Ring-0) :

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI 7 onglets 30 langues (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Vérifier 7 onglets, 30 langues, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Compilation Pure-Rust BOOTX64.EFI + image ESP GPT/FAT32 vérifiée (0 Node)
./nanojsllm-shell --rebuild                               # Empaqueteur Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Tests et benchmarks

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 tests Pure-Rust (101 lib + 11 bin + 1 doc, 0 avertissement avec RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 tests #![no_std] bare-metal UEFI (21 dtypes #![no_std], support ATEM, 0 avertissement)
npm test                                     # 129 suites de tests JS + 126 exports statiques + 85 pipelines WGSL à la demande + tests MCP
npm run test:diff                            # Test différentiel Golden Logits à 3 couches inter-runtimes (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Vérification statique des liaisons CJS/ESM/sous-chemins/d.ts/WGSL
npm run eval                                 # Évaluation de qualité bilingue JP/EN
npm run bench                                # Vitesse d'inférence et précision de quantification
npm run demo                                 # Démo Node.js optionnelle
npm run verify:watermark                     # Vérification des filigranes Ed25519 sur 29 fichiers (53 couches)
```

Débit CPU de référence sur les modèles inclus (`goldenMaxErr = 0`) :

| Modèle | JS CPU Prefill / Decode (`npm run bench`) | Natif Pure-Rust (`--native-run`, 0 Node) | UEFI bare-metal (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | chargement 293.3 ms, 8 MB RAM totale (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Provenance

Les 29 fichiers source/HTML (53 couches) et les 3 modèles inclus (9 couches) portent des filigranes passifs ASCII Ed25519 (`PROVENANCE.json`) :

- Version : `v2.0.0` (`2026-12-23`, voir [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) et [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Auteur : `kk9287lo` (alias `Phoenix_APT`)
- Build ID : `d83b45e1ef1eca22faf979f59a077805`
- Clé publique Ed25519 : `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Soutien

Si NanoJSLLM vous est utile, pensez à soutenir le développement continu sur Ko-fi : [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licence

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
