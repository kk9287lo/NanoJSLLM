<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

भाषाएँ: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | हिन्दी | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

शून्य-निर्भरता शुद्ध JavaScript LLM रनटाइम, मॉडल एडिटर और लोकल/बाहरी मेश — जिसके साथ 100% Zero-Node Pure-Rust मल्टी-GPU इंजन (`nanojsllm-shell`) और बिना OS वाला `#![no_std]` बेयर-मेटल UEFI AI कंप्यूटर (`BOOTX64.EFI`) शामिल है।

यह बिना किसी बाहरी रनटाइम पैकेज ([`sbom.cdx.json`](../sbom.cdx.json)) के ब्राउज़र, WebWorkers, Node.js (CJS/ESM), Bun, Deno और Cloudflare Workers में चलता है, या Windows, Linux, macOS, Docker और बेयर-मेटल x86_64 UEFI फ़र्मवेयर पर 0 Chrome, 0 Node.js और 0 बाहरी Cargo क्रेट्स के साथ पूरी तरह स्टैंडअलोन चलता है। Pure-JS वैकल्पिक WebGPU त्वरण (85 लेज़ी-कंपाइल्ड WGSL पाइपलाइन), 42 इनलाइन WASM SIMD128 कर्नेल और लॉक-फ़्री मल्टी-कोर `WorkerPool` का उपयोग करता है, तथा अपने-आप साफ़ तरीके से टाइल्ड CPU कर्नेल पर फ़ॉलबैक करता है।

## क्षमताएँ

| क्षेत्र | विवरण |
| --- | --- |
| आर्किटेक्चर | अनदेखे/भविष्य के Transformers व Hybrids के लिए आर्किटेक्चर-निरपेक्ष संरचनात्मक ऑटो-डिस्कवरी (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, प्रति-लेयर NoPE, स्प्लिट 2D/3D MLA, टाइड K=V, QK/V-Norm, वेक्टर LayerScale, linear/FFN/router/head बायस), साथ ही DeepSeek-V4.1 (282.85 GB 7-शार्ड MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE प्री-टोकनाइज़र, UTF-8-सुरक्षित `ReasoningBudgetGuard` व डेडलॉक-मुक्त `CompositeConstraint`, 13.44 GB `GSQ-RCO-IQ3_S` पर `49/52L + Head GPU` Split-Resident मोड में `11.22 tok/s` तक सत्यापित), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) व GPU-रेज़िडेंट `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), नेटिव `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV के लिए सत्यापित समर्थन (Pure-JS और Pure-Rust दोनों में) |
| क्वांटाइज़ेशन (39 GGUF फ़ॉर्मेट) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (सहचर `.scale`/`.input_scale` सहित), `FQ4_G256`, `Q2_0_g64` आदि कुल 39 GGUF क्वांटाइज़ेशन फ़ॉर्मेट (15 एन्कोड योग्य dtypes + 9 मिक्स्ड-प्रिसिजन `QUANT_RECIPES`; `#![no_std]` UEFI में 21 dtypes) |
| फ़ॉर्मेट व स्टोरेज | `.gguf` (मल्टी-शार्ड `-NNNNN-of-NNNNN` स्ट्रीमिंग व OPFS सहित), `.safetensors`, `.photon` v1 पदानुक्रमित कंटेनर, `llama2.c .bin`, Pure-JS व Pure-Rust GGUF `mmproj` Vision (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, ज़ीरो-क्रेट PNG/BMP/PPM डिकोडर), WAV/Log-Mel ऑडियो |
| त्वरण व KV | Pure-JS: 85 लेज़ी-कंपाइल्ड WebGPU WGSL पाइपलाइन, 42 इनलाइन WASM SIMD128 कर्नेल, लॉक-फ़्री `WorkerPool`; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, सभी 7 नेटिव IQ-ग्रिड PTX 7.0 कर्नेल `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, आंशिक-लेयर `Split-Resident` Zero-Sync GPU + 2-Row AVX2 CPU ऑफ़लोड `0..split_l` + `Head` GPU जिसमें 2-row AVX2 `IQ3_XXS`/`IQ4_XS` शामिल है, Windows WDDM `ullAvailPageFile` कमिट-सजग VRAM गवर्नेंस, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), एसिंक `copy_stream`, विभाजित Permanent/Dynamic 8-Class `CRF-LRU` MoE VRAM बैंक, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Zero-OOM लेज़ी 512-टोकन स्लैब-ग्रोन CPU `KvCache` (GPU-रेज़िडेंट लेयरों पर `0` CPU बाइट्स) + BasinKV 4.5-bit `NVFP4` टियर्ड KV-कैश + `SPHERE_INT4` कोल्ड ब्लॉक इंडेक्सिंग + CUDA `NVFP4` लेज़ी स्लैब, `f16`/`q8`/`k8v4` KV-कैश व `NJKV2` SSD KV स्नैपशॉट |
| उच्च-स्तरीय APIs, प्रशिक्षण व MCP | OpenAI-संगत `createEngine` व `--serve` (Continuous Batching `GET /v1/batch/stats`, नेटिव `tools`/`tool_calls`, शून्य-स्टॉल 2s NVML टेलीमेट्री `/v1/telemetry`, `/betelgeuse/telemetry`, प्रमाणित `POST /v1/telemetry/profile`), स्पेक्युलेटिव डिकोडिंग सूट (प्रति-स्लॉट `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2-स्टेज conv + बाइलीनियर सिलेक्टर + 2304 रिंग, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` व सटीक संभाव्य सत्यापन), MCP 2025-03-26 सर्वर व क्लाइंट (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA ट्रेनर (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF एक्सपोर्ट), Transformers.js `pipeline()`, स्क्रैच से प्रशिक्षण (`Value`, `createMicroGPT`) |
| मॉडल एडिटर | सिंगल-पास व >2 GB स्ट्रीमिंग `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + शार्डेड) एक्सपोर्ट, मेमोरी व IndexedDB बैकअप (CRC32/SHA-256), Undo/Redo, 15-dtype + 9-रेसिपी री-क्वांटाइज़ेशन व imatrix, लेयर एडिटिंग व `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA मर्ज, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, पोर्टेबल LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) व नॉन-म्यूटेटिंग Runtime Multi-LoRA/DoRA हॉट-स्टैकिंग |
| मल्टी-मॉडल व लाइव मीडिया | ऑफ़लाइन Hybrid RAG (BM25 + Dense + RRF + फ़ोल्डर लोडर), O(1) LRU Semantic Cache, स्पेक्युलेटिव डिकोडिंग, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), वॉइस इनपुट/WAV रिकॉर्डिंग/TTS/वेबकैम (`createLiveMedia`) |
| सुरक्षा | पार्सिंग से पहले `.pt` / `.pkl` को अस्वीकार करता है, AES-256-GCM मॉडल एन्क्रिप्शन, 5-स्तरीय प्रॉम्प्ट/RAG/टूल इंजेक्शन बैरियर (`createInjectionBarrier`), realm-आइसोलेटेड `runJsSandboxAsync`, PII फ़ायरवॉल (`createPrivacyFirewall`), सिमलिंक-सुरक्षित प्रति-उपयोगकर्ता `EndpointRegistryGuard`, 91-बग मल्टी-पास एडवरसैरियल रेड-टीम ऑडिट पास (CUDA डिवाइस-पॉइंटर एलाइनमेंट/NULL गार्ड, CPUID-मास्क्ड बैच SIMD, `KvCache::copy_prefix_from` स्टेल-KV ट्रंकेशन, `mem.grow` के पार स्टैंडअलोन JS-हीप `f16Tbl` सहित), कठोरकृत `nanojsllm serve` / MCP / Pure-Rust वर्कस्पेस (सिमलिंक, ADS व आरक्षित डिवाइस नाम अवरोधन, सीमित सैंडबॉक्स, लूपबैक SSRF/CRLF सुरक्षा, केवल HTTPS एटॉमिक अपडेट) और PE32+/GPT/FAT32/SHA-256 UEFI सत्यापन ([`SECURITY.md`](../SECURITY.md)) |

## त्वरित शुरुआत

### क्लोन करने के बाद लोकल में आज़माएँ (`npm install` की आवश्यकता नहीं)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# बंडल किए गए js-nano मॉडल के साथ Node.js डेमो चलाएँ
npm run demo

# या Web UI के लिए लोकल स्टैटिक सर्वर शुरू करें (http://localhost:8000/index.html खोलें)
npx http-server . -p 8000
# विकल्प: python -m http.server 8000
# या बिना सर्वर के सीधे ब्राउज़र में NanoJSLLM-all.html खोलें
```

### `pipeline()` (Transformers.js-संगत)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### इंजेक्शन बैरियर के साथ OpenAI-संगत चैट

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

## Web UI और Embed Kit

सभी पृष्ठों में पूर्ण 30-भाषा स्थानीयकरण (`i18n.js` में 449 कुंजियाँ x 30 भाषाएँ, शून्य फ़ॉलबैक), ज़ीरो-अनलोड पेज कीप-अलाइव (`NanoKeepAlive`), रिस्पॉन्सिव फ़ोन/टैबलेट/डेस्कटॉप लेआउट (`NanoLayout`), वैकल्पिक सेशन पर्सिस्टेंस (`NanoSession`), और मल्टी-शार्ड/DFlash/Vision/LoRA ड्रैग-एंड-ड्रॉप लोडिंग शामिल है।

- [`index.html`](../index.html): Chat व ऑटोनॉमस Code Agent मोड, लाइव टेलीमेट्री रिबन (tok/s, TPM, ETA, GPU उपयोग, कॉन्टेक्स्ट गेज), मल्टी-शार्ड/DFlash/Vision mmproj लोडर, फ़ोल्डर RAG, वॉइस/कैमरा मीडिया, टेंसर इंस्पेक्टर और एम्बेड कोड जनरेटर के साथ पूर्ण वर्कस्पेस।
- [`chat.html`](../chat.html): बिना Code/Agent पैनल वाला सरल केवल-चैट UI (ऑफ़लाइन सिंगल-फ़ाइल `NanoJSLLM-chat.html` के रूप में भी बंडल किया गया)।
- [`editor.html`](../editor.html): बैकअप, आँकड़े, री-क्वांटाइज़ेशन, लेयर रिमूवल, मर्जिंग और LoRA/DoRA फ़ाइन-ट्यूनिंग वाला सिंगल-पास मॉडल एडिटर।
- [`multi.html`](../multi.html): मल्टी-मॉडल वर्चुअल पेजिंग, बाहरी AI कनेक्टर, Broadcast / Pipeline / Debate और Model Council।
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): कॉम्पैक्ट एम्बेड करने योग्य विजेट और एक-पंक्ति लोडर स्क्रिप्ट।
- [`examples/browser-demo.html`](../examples/browser-demo.html): न्यूनतम स्टैंडअलोन ब्राउज़र उदाहरण।

## सिंगल-फ़ाइल या मॉड्यूलर इम्पोर्ट

सिंगल-फ़ाइल बंडल (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) या अलग-अलग सबपाथ (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`) इम्पोर्ट करें।

```bash
npm run build
```

## Zero-Node Pure-Rust नेटिव और बेयर-मेटल UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

संपूर्ण 7-टैब डेस्कटॉप ब्राउज़र इंजन, इन्फ़रेंस CLI, OpenAI सर्वर, MCP 2025-03-26 सर्वर, QLoRA/DoRA ट्रेनर, लोकल RAG/Workspace/Editor/Council मेश और `#![no_std]` बेयर-मेटल UEFI OS इमेज बिल्डर (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 dtypes `#![no_std]`, सार्वभौमिक मल्टी-वेंडर बेयर-मेटल PCIe GPU इंजन, एकीकृत कीबोर्ड `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, माउस/टच `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, और `EFI_USB_IO_PROTOCOL` लाइव एन्यूमरेशन + बूट के बाद USB हॉट-प्लग रीस्कैन) को 0 Node.js, 0 Chrome और 0 बाहरी Cargo क्रेट्स के साथ चलाएँ (Windows, `node`-रहित Linux x86_64 Docker और लाइव ड्यूल-GPU + xHCI USB/PS2 QEMU/OVMF UEFI फ़र्मवेयर बूट पर सत्यापित — संपूर्ण USB/QEMU/Docker बूट और Ring-0 कमांड गाइड के लिए [`shell/README.md`](../shell/README.md) और [`uefi/README.hi.md`](uefi/README.hi.md) देखें):

```bash
./nanojsllm-shell                                         # 7-टैब 30-भाषा Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # 7 टैब, 30 भाषाएँ, chrome_procs=0, node_procs=0 सत्यापित करें
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust से BOOTX64.EFI कंपाइल + सत्यापित GPT/FAT32 ESP इमेज (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js बंडलर (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## परीक्षण और बेंचमार्क

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust टेस्ट (101 lib + 11 bin + 1 doc, RUSTFLAGS="-D warnings" पर 0 चेतावनी, 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] बेयर-मेटल UEFI टेस्ट (21 dtypes #![no_std], 0 चेतावनी)
npm test                                     # 129 JS टेस्ट सूट + 126 स्टैटिक एक्सपोर्ट जाँच + 85 लेज़ी WGSL पाइपलाइन + MCP टेस्ट
npm run test:diff                            # 3-लेयर Golden Logits क्रॉस-रनटाइम डिफरेंशियल (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # स्टैटिक CJS/ESM/subpath/d.ts/WGSL बाइंडिंग जाँच
npm run eval                                 # द्विभाषी JP/EN गुणवत्ता मूल्यांकन
npm run bench                                # इन्फ़रेंस गति व क्वांटाइज़ेशन सटीकता
npm run demo                                 # वैकल्पिक Node.js डेमो
npm run verify:watermark                     # 29 फ़ाइलें (53 लेयर) Ed25519 वॉटरमार्क प्रोवेनेंस सत्यापन
```

बंडल किए गए मॉडलों पर संदर्भ CPU थ्रूपुट (`goldenMaxErr = 0`):

| मॉडल | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust नेटिव (`--native-run`, 0 Node) | बेयर-मेटल UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms लोड, 8 MB कुल RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## प्रोवेनेंस (Provenance)

सभी 29 सोर्स/HTML फ़ाइलें (53 लेयर) और 3 बंडल किए गए मॉडल (9 लेयर) पैसिव ASCII Ed25519 वॉटरमार्क (`PROVENANCE.json`) धारण करते हैं:

- संस्करण: `v2.0.0` (`2026-12-23`, देखें [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md), और [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- लेखक: `kk9287lo` (उर्फ़ `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Ed25519 सार्वजनिक कुंजी: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## समर्थन

यदि NanoJSLLM आपके लिए उपयोगी है, तो Ko-fi पर इसके निरंतर विकास का समर्थन करने पर विचार करें: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## लाइसेंस

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
