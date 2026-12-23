<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Kielet: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | Suomi | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Riippuvuudeton, puhtaalla JavaScriptillä toteutettu LLM-ajoympäristö, mallieditori ja paikallinen/ulkoinen mesh — parinaan 100% Zero-Node Pure-Rust moni-GPU-moottori (`nanojsllm-shell`) sekä käyttöjärjestelmätön `#![no_std]` bare-metal UEFI -tekoälytietokone (`BOOTX64.EFI`).

Toimii selaimissa, WebWorkereissa, Node.js:ssä (CJS/ESM), Bunissa, Denossa ja Cloudflare Workersissa ilman ulkoisia ajonaikaisia paketteja ([`sbom.cdx.json`](../sbom.cdx.json)), tai täysin itsenäisesti ilman Chromea (0), Node.js:ää (0) ja ulkoisia Cargo-paketteja (0) Windowsissa, Linuxissa, macOS:ssä, Dockerissa ja bare-metal x86_64 UEFI -laiteohjelmistossa. Pure-JS hyödyntää valinnaista WebGPU-kiihdytystä (85 laiskasti käännettyä WGSL-putkea), 42 sisäistä WASM SIMD128 -ydintä ja lukotonta moniytimistä `WorkerPool`-ratkaisua, pudoten automaattisesti ja saumattomasti laatoitettuihin CPU-ytimiin.

## Ominaisuudet

| Alue | Tiedot |
| --- | --- |
| Arkkitehtuurit | Arkkitehtuuririippumaton rakenteellinen automaattitunnistus uusille/tuleville Transformer- ja hybridimalleille (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, kerroskohtainen NoPE, jaettu 2D/3D MLA, sidottu K=V, QK/V-Norm, vektori-LayerScale, linear/FFN/router/head-harhat), sekä varmennettu tuki malleille DeepSeek-V4.1 (282.85 GB 7-osainen MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE-esitokenisoija + UTF-8-turvallinen `ReasoningBudgetGuard` + lukkiutumaton `CompositeConstraint`, varmennettu jopa `11.22 tok/s` `49/52L + Head GPU` Split-Resident -tilassa 13.44 GB `GSQ-RCO-IQ3_S` -mallilla), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) ja GPU-residentti `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, GDN `sigmoid` -portti, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (sekä Pure-JS:ssä että Pure-Rustissa) |
| Kvantisointi (39 GGUF-muotoa) | 39 GGUF-kvantisointimuotoa mukaan lukien `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (liitännäisillä `.scale`/`.input_scale`) ja `Q2_0_g64` (15 koodattavaa tietotyyppiä + 9 sekatarkkuuden `QUANT_RECIPES`-reseptiä; 21 `#![no_std]`-tietotyyppiä UEFI:ssa) |
| Tiedostomuodot ja tallennus | `.gguf` (mukaan lukien moniosainen `-NNNNN-of-NNNNN` suoratoisto ja OPFS), `.safetensors`, hierarkkiset `.photon` v1 -säiliöt, `llama2.c .bin`, Pure-JS ja Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, riippuvuudeton PNG/BMP/PPM-dekooderi), WAV/Log-Mel-ääni |
| Kiihdytys ja KV | Pure-JS: 85 laiskasti käännettyä WebGPU WGSL -putkea, 42 sisäistä WASM SIMD128 -ydintä, lukoton `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, kaikki 7 natiivia CUDA PTX 7.0 IQ-ruudukkoydintä `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, osittaisten kerrosten `Split-Resident` Zero-Sync GPU + 2 rivin AVX2 CPU -kuormanjako `0..split_l` + `Head` GPU mukaan lukien 2 rivin AVX2 `IQ3_XXS`/`IQ4_XS`, Windows WDDM `ullAvailPageFile` -sivutusmuistitietoinen VRAM-hallinta, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, laitteistopohjainen Tensor Core MMA `m16n8k16`, asynkroninen `copy_stream`, jaettu Permanent/Dynamic 8-luokkainen `CRF-LRU` MoE VRAM -pankki, kerrosten välinen Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM Lazy 512 tokenin lohkoina kasvava CPU `KvCache` (`0` CPU-tavua GPU-residenteillä kerroksilla) + BasinKV 4.5-bittinen `NVFP4`-tasotettu KV-välimuisti + `SPHERE_INT4` kylmien lohkojen indeksointi + laiskat CUDA `NVFP4` -lohkot sekä `f16`/`q8`/`k8v4` KV-välimuisti ja `NJKV2` SSD KV -tilannevedokset |
| Korkean tason API:t, koulutus ja MCP | OpenAI-yhteensopivat `createEngine` ja `--serve` (Continuous Batching `GET /v1/batch/stats`, natiivit `tools`/`tool_calls`, spekulatiivisen dekoodauksen kokonaisuus: paikkakohtainen `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2-vaiheisella konvoluutiolla + bilineaarisella valitsimella + 2304-renkaalla, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, tarkka todennäköisyyspohjainen varmennus sekä Gemma-4 `nextn` MTP), pysähtymätön 2s NVML-telemetria (`/v1/telemetry`, `/betelgeuse/telemetry`, todennettu `POST /v1/telemetry/profile`), MCP 2025-03-26 -palvelin ja -asiakas (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA-kouluttaja (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF-vienti), Transformers.js `pipeline()`, koulutus alusta alkaen (`Value`, `createMicroGPT`) |
| Mallieditori | Yhden läpikäynnin ja >2 Gt suoratoistava `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + ositettu) vienti, muisti- ja IndexedDB-varmuuskopiointi (CRC32/SHA-256), Kumoa/Tee uudelleen, 15 tietotyypin + 9 reseptin uudelleenkvantisointi ja imatrix, kerrosten muokkaus ja `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA-yhdistäminen, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, siirrettävä LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) ja muuttamaton ajonaikainen Multi-LoRA/DoRA-pikapinoaminen |
| Monimalli ja live-media | Offline Hybrid RAG (BM25 + Dense + RRF + kansionlataaja), O(1) LRU semanttinen välimuisti, spekulatiivinen dekoodaus, monimallilataaja, mukautuva replikapooli, Model Council (`createModelCouncil`), äänisyöte/WAV-tallennus/TTS/verkkokamera (`createLiveMedia`) |
| Tietoturva | Hylkää `.pt` / `.pkl` -tiedostot ennen jäsentämistä, AES-256-GCM-mallisalaus, 5-kerroksinen kehote-/RAG-/työkaluinjektioeste (`createInjectionBarrier`), ympäristöeristetty `runJsSandboxAsync`, PII-palomuuri (`createPrivacyFirewall`), symbolisilta linkeiltä suojattu käyttäjäkohtainen `EndpointRegistryGuard`, monivaiheinen 91 virheen hyökkäyksellinen red-team-tarkastuskierros (mukaan lukien CUDA-laiteosoittimien kohdistus-/NULL-suojat, CPUID-maskattu erä-SIMD, vanhentuneen KV:n katkaisu `KvCache::copy_prefix_from` -kutsussa ja itsenäinen JS-keon `f16Tbl` `mem.grow`-laajennusten yli), kovennettu `nanojsllm serve` / MCP / Pure-Rust-työtila (symbolisten linkkien, ADS:n ja varattujen laitteiden esto, rajattu hiekkalaatikko, loopback SSRF/CRLF-suoja, atomiset vain HTTPS -päivitykset) ja PE32+/GPT/FAT32/SHA-256 UEFI -varmennus ([`SECURITY.md`](../SECURITY.md)) |

## Pika-aloitus

### Kokeile paikallisesti kloonauksen jälkeen (`npm install` ei ole tarpeen)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Suorita Node.js-demo mukana toimitetulla js-nano-mallilla
npm run demo

# Tai käynnistä paikallinen staattinen palvelin Web UI:lle (avaa http://localhost:8000/index.html)
npx http-server . -p 8000
# Vaihtoehto: python -m http.server 8000
# Tai avaa NanoJSLLM-all.html suoraan selaimessa ilman palvelinta
```

### `pipeline()` (Transformers.js-yhteensopiva)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### OpenAI-yhteensopiva keskustelu injektioesteellä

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

## Web UI ja Embed Kit

Kaikki sivut sisältävät täydellisen 30 kielen lokalisoinnin (449 avainta x 30 kieltä tiedostossa `i18n.js`, nolla varatekstiä), sivun elossapidon ilman purkamista (`NanoKeepAlive`), responsiivisen puhelin-/tabletti-/työpöytäasettelun (`NanoLayout`), valinnaisen istunnon tallennuksen (`NanoSession`) sekä vedä ja pudota -latauksen multi-shard-, DFlash-, Vision- ja LoRA-tiedostoille.

- [`index.html`](../index.html): Täydellinen työtila chat- ja autonomisilla koodiagenttitiloilla, reaaliaikaisella telemetrianauhalla (tok/s, TPM, ETA, GPU-käyttöaste, kontekstimittari), multi-shard/DFlash/Vision mmproj -lataajalla, kansio-RAG:lla, ääni-/kameramedialla, tensoritarkastajalla ja upotuskoodin generaattorilla.
- [`chat.html`](../chat.html): Virtaviivaistettu pelkän keskustelun käyttöliittymä ilman Code/Agent-paneeleita (paketoitu myös yhden tiedoston offline-versioksi `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Yhden läpikäynnin mallieditori varmuuskopioilla, tilastoilla, uudelleenkvantisoinnilla, kerrosten poistolla, yhdistämisellä ja LoRA/DoRA-hienosäädöllä.
- [`multi.html`](../multi.html): Monimallin virtuaalinen sivutus, ulkoiset tekoälyliittimet, Broadcast / Pipeline / Debate ja Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompakti upotettava widget ja yhden rivin latausskripti.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimaalinen itsenäinen selain-esimerkki.

## Yhden tiedoston tai modulaarinen tuonti

Tuo yhden tiedoston paketti (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) tai yksittäiset alipolut (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Zero-Node Pure-Rust Native ja Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Suorita koko 7 välilehden työpöytäselainmoottori, päättely-CLI, OpenAI-palvelin, MCP 2025-03-26 -palvelin, QLoRA/DoRA-kouluttaja, paikallinen RAG/Workspace/Editor/Council-mesh ja `#![no_std]` bare-metal UEFI -käyttöjärjestelmäkuvan rakentaja (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 `#![no_std]`-tietotyyppiä, yleiskäyttöinen usean valmistajan bare-metal PCIe GPU -moottori, yhtenäinen näppäimistö `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, hiiri/kosketus `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse sekä `EFI_USB_IO_PROTOCOL` reaaliaikainen luettelointi + käynnistyksen jälkeinen USB hot-plug -uudelleenskannaus) ilman Node.js:ää (0), Chromea (0) ja ulkoisia Cargo-paketteja (0) (varmennettu Windowsissa, Linux x86_64 Dockerissa ilman `node`-komentoa sekä live-käynnistyksessä dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI -laiteohjelmistossa — katso [`shell/README.md`](../shell/README.md) ja [`uefi/README.fi.md`](uefi/README.fi.md) saadaksesi täydelliset USB/QEMU/Docker-käynnistys- ja Ring-0-komento-oppaat):

```bash
./nanojsllm-shell                                         # 7 välilehden 30 kielen Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Varmenna 7 välilehteä, 30 kieltä, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust BOOTX64.EFI -käännös + varmennettu GPT/FAT32 ESP -levykuva (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js -paketoija (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Testit ja suorituskykymittaukset

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust-testiä (101 lib + 11 bin + 1 doc, 0 varoitusta RUSTFLAGS="-D warnings" -lipulla, 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI -testiä (21 #![no_std]-tietotyyppiä, 0 varoitusta)
npm test                                     # 129 JS-testisarjaa + 126 staattista vientiä + 85 laiskaa WGSL-putkea + MCP-testit
npm run test:diff                            # 3-kerroksinen Golden Logits -erotustesti ajoympäristöjen välillä (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Staattinen CJS/ESM/subpath/d.ts/WGSL-sidontatarkistus
npm run eval                                 # Kaksikielinen JP/EN-laatuarviointi
npm run bench                                # Päättelynopeus ja kvantisoinnin tarkkuus
npm run demo                                 # Valinnainen Node.js-demo
npm run verify:watermark                     # 29 tiedoston (53 kerroksen) Ed25519-vesileimatarkistus
```

CPU-vertailusuorituskyky mukana toimitetuilla malleilla (`goldenMaxErr = 0`):

| Malli | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms lataus, 8 MB kokonais-RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Alkuperä (Provenance)

Kaikki 29 lähde-/HTML-tiedostoa (53 kerrosta) ja 3 mukana toimitettua mallia (9 kerrosta) sisältävät passiiviset ASCII Ed25519 -vesileimat (`PROVENANCE.json`):

- Versio: `v2.0.0` (`2026-12-23`, katso [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) ja [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Tekijä: `kk9287lo` (tunnetaan myös nimellä `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Ed25519 julkinen avain: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Tuki

Jos NanoJSLLM on sinulle hyödyllinen, harkitse jatkokehityksen tukemista Ko-fi:ssa: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisenssi

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
