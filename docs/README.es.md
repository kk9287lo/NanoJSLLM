<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Idiomas: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | Español | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Entorno de ejecución LLM en JavaScript puro sin dependencias, editor de modelos y malla local/externa, acompañado por un motor multi-GPU 100% en Rust puro sin Node (`nanojsllm-shell`) y una computadora de IA UEFI bare-metal `#![no_std]` sin sistema operativo (`BOOTX64.EFI`).

Se ejecuta en navegadores, WebWorkers, Node.js (CJS/ESM), Bun, Deno y Cloudflare Workers sin paquetes externos en tiempo de ejecución ([`sbom.cdx.json`](../sbom.cdx.json)), o de forma totalmente autónoma con 0 Chrome, 0 Node.js y 0 crates externos de Cargo en Windows, Linux, macOS, Docker y firmware UEFI x86_64 bare-metal. Pure-JS utiliza aceleración opcional por WebGPU (85 pipelines WGSL con compilación diferida), 42 núcleos WASM SIMD128 en línea y un `WorkerPool` multinúcleo sin bloqueos, recurriendo automáticamente y de forma transparente a núcleos CPU en mosaico.

## Capacidades

| Área | Detalles |
| --- | --- |
| Arquitecturas | Autodescubrimiento estructural independiente de la arquitectura para Transformers e híbridos inéditos o futuros (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE por capa, MLA dividido 2D/3D, K=V enlazado, QK/V-Norm, LayerScale vectorial, sesgos linear/FFN/router/head), además de soporte verificado para DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + pretokenizador BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"` + `ReasoningBudgetGuard` seguro para UTF-8 + `CompositeConstraint` libre de interbloqueos, verificado hasta `11.22 tok/s` en modo Split-Resident `49/52L + Head GPU` sobre 13.44 GB `GSQ-RCO-IQ3_S`), `qwen4exp` nativo (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), atención latente conjunta KV `INK2LAT2`/`CISA` + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) y `DFlash`/`DFlash-2` residente en GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT y RWKV (tanto en Pure-JS como en Pure-Rust) |
| Cuantización (39 formatos GGUF) | 39 formatos de cuantización GGUF incluyendo `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (con factores acompañantes `.scale`/`.input_scale`) y `Q2_0_g64` (15 dtypes codificables + 9 `QUANT_RECIPES` de precisión mixta; 21 dtypes `#![no_std]` en UEFI) |
| Formatos y almacenamiento | `.gguf` (incluido streaming multishard `-NNNNN-of-NNNNN` y OPFS), `.safetensors`, contenedores jerárquicos `.photon` v1, `llama2.c .bin`, visión GGUF `mmproj` en Pure-JS y Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, decodificador PNG/BMP/PPM sin crates externos), audio WAV/Log-Mel |
| Aceleración y KV | Pure-JS: 85 pipelines WebGPU WGSL con compilación diferida, 42 núcleos WASM SIMD128 en línea, `WorkerPool` sin bloqueos; Pure-Rust Multi-GPU sin crates: NVIDIA CUDA PTX 7.0 (`dp4a`, los 7 núcleos nativos de rejilla IQ en PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, descarga parcial por capas `Split-Resident` Zero-Sync en GPU + CPU AVX2 de 2 filas `0..split_l` + `Head` GPU incl. AVX2 de 2 filas para `IQ3_XXS`/`IQ4_XS`, gobernanza de VRAM consciente del límite de confirmación Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Tensor Core MMA por hardware `m16n8k16`, `copy_stream` asíncrono, banco VRAM MoE dividido Permanent/Dynamic de 8 clases `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` en CPU Zero-OOM perezosa por bloques crecientes de 512 tokens (`0` bytes de CPU en capas residentes en GPU) + caché KV escalonada BasinKV `NVFP4` de 4.5 bits + indexación de bloques fríos `SPHERE_INT4` + slabs perezosos CUDA `NVFP4`, además de caché KV `f16`/`q8`/`k8v4` e instantáneas KV en SSD `NJKV2` |
| APIs de alto nivel, entrenamiento y MCP | `createEngine` y `--serve` compatibles con OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` nativos, suite de decodificación especulativa: `NgramModPool` por ranura, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` con convolución de 2 etapas + selector bilineal + anillo 2304, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, verificación probabilística exacta y Gemma-4 `nextn` MTP), telemetría NVML de 2s sin pausas (`/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` autenticado), servidor y cliente MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), entrenador QLoRA/DoRA en Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + exportación PEFT/GGUF), `pipeline()` compatible con Transformers.js, entrenamiento desde cero (`Value`, `createMicroGPT`) |
| Editor de modelos | Exportación en una sola pasada y en streaming >2 GB de `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + fragmentado), copias de seguridad en memoria e IndexedDB (CRC32/SHA-256), Deshacer/Rehacer, recuantización de 15 dtypes + 9 recetas e imatrix, edición de capas y `frankenmerge`, fusión Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portátil (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) y apilado dinámico Multi-LoRA/DoRA sin mutación en tiempo de ejecución |
| Multimodelo y multimedia en vivo | RAG híbrido sin conexión (BM25 + Dense + RRF + cargador de carpetas), caché semántica LRU O(1), decodificación especulativa, cargador multimodelo, grupo de réplicas adaptativo, Model Council (`createModelCouncil`), entrada de voz/grabación WAV/TTS/cámara web (`createLiveMedia`) |
| Seguridad | Rechaza `.pt` / `.pkl` antes de analizar, cifrado de modelos AES-256-GCM, barrera de 5 capas contra inyección de prompts/RAG/herramientas (`createInjectionBarrier`), `runJsSandboxAsync` aislado por reino, cortafuegos PII (`createPrivacyFirewall`), `EndpointRegistryGuard` por usuario resistente a enlaces simbólicos, auditoría adversarial red-team de múltiples pasadas con 91 fallos corregidos (incluidas guardas de alineación/NULL para punteros de dispositivo CUDA, SIMD por lotes enmascarado por CPUID, truncamiento de KV obsoleto en `KvCache::copy_prefix_from` y tabla `f16Tbl` independiente en el heap de JS a través de `mem.grow`), `nanojsllm serve` / MCP / espacio de trabajo Pure-Rust endurecido (bloqueo de enlaces simbólicos, ADS y dispositivos reservados, sandbox acotado, protección SSRF/CRLF en loopback, actualizaciones atómicas solo por HTTPS) y verificación UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Inicio rápido

### Probar localmente tras clonar (sin necesidad de `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Ejecutar la demostración de Node.js con el modelo js-nano incluido
npm run demo

# O iniciar un servidor estático local para la Web UI (abrir http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativa: python -m http.server 8000
# O abrir NanoJSLLM-all.html directamente en el navegador sin servidor
```

### `pipeline()` (compatible con Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat compatible con OpenAI y barrera contra inyecciones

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

## Interfaz Web y Kit de Inserción

Todas las páginas incluyen localización completa en 30 idiomas (449 claves x 30 idiomas en `i18n.js`, cero respaldo), persistencia activa de página sin descarga (`NanoKeepAlive`), diseño adaptable para teléfono/tableta/escritorio (`NanoLayout`), persistencia opcional de sesión (`NanoSession`) y carga mediante arrastrar y soltar de modelos multishard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Espacio de trabajo completo con modos Chat y Agente de Código Autónomo, cinta de telemetría en vivo (tok/s, TPM, ETA, uso de GPU, medidor de contexto), cargador multishard/DFlash/Vision mmproj, RAG de carpetas, medios de voz/cámara, inspector de tensores y generador de código incrustable.
- [`chat.html`](../chat.html): Interfaz minimalista solo de chat sin paneles de Código/Agente (también empaquetada como archivo único sin conexión `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Editor de modelos en una sola pasada con copias de seguridad, estadísticas, recuantización, eliminación de capas, fusión y ajuste fino LoRA/DoRA.
- [`multi.html`](../multi.html): Paginación virtual multimodelo, conectores de IA externos, Broadcast / Pipeline / Debate y Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Widget compacto incrustable y script cargador de una línea.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ejemplo mínimo independiente para navegador.

## Importación de archivo único o modular

Importa el paquete de un solo archivo (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) o subrutas individuales (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Nativo en Rust puro sin Node y UEFI bare-metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Ejecuta todo el motor de navegador de escritorio de 7 pestañas, CLI de inferencia, servidor OpenAI, servidor MCP 2025-03-26, entrenador QLoRA/DoRA, malla local RAG/Workspace/Editor/Council y generador de imágenes de SO UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 dtypes `#![no_std]`, motor GPU PCIe bare-metal universal multifabricante, teclado unificado `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, ratón/táctil `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse y enumeración en vivo `EFI_USB_IO_PROTOCOL` + reescaneo USB hot-plug tras el arranque) con 0 Node.js, 0 Chrome y 0 crates externos de Cargo (verificado en Windows, Docker Linux x86_64 sin `node` y arranque real en firmware UEFI QEMU/OVMF con doble GPU + USB xHCI/PS2 — consulta [`shell/README.md`](../shell/README.md) y [`uefi/README.es.md`](uefi/README.es.md) para las guías completas de arranque USB/QEMU/Docker y comandos Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI de 7 pestañas y 30 idiomas (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verificar 7 pestañas, 30 idiomas, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Compilar BOOTX64.EFI en Rust puro + imagen ESP GPT/FAT32 verificada (0 Node)
./nanojsllm-shell --rebuild                               # Empaquetador Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Pruebas y puntos de referencia

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 pruebas Pure-Rust (101 lib + 11 bin + 1 doc, 0 advertencias con RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 pruebas #![no_std] bare-metal UEFI (21 dtypes #![no_std], soporte ATEM, 0 advertencias)
npm test                                     # 129 suites de pruebas JS + 126 exportaciones estáticas + 85 pipelines WGSL diferidos + pruebas MCP
npm run test:diff                            # Prueba diferencial de 3 capas Golden Logits entre runtimes (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Verificación estática de enlaces CJS/ESM/subrutas/d.ts/WGSL
npm run eval                                 # Evaluación de calidad bilingüe JP/EN
npm run bench                                # Velocidad de inferencia y precisión de cuantización
npm run demo                                 # Demostración opcional de Node.js
npm run verify:watermark                     # Verificación de marcas de agua Ed25519 en 29 archivos (53 capas)
```

Rendimiento de referencia en CPU con los modelos incluidos (`goldenMaxErr = 0`):

| Modelo | JS CPU Prefill / Decode (`npm run bench`) | Nativo Pure-Rust (`--native-run`, 0 Node) | UEFI bare-metal (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms de carga, 8 MB de RAM total (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Procedencia

Todos los 29 archivos fuente/HTML (53 capas) y los 3 modelos incluidos (9 capas) llevan marcas de agua pasivas ASCII Ed25519 (`PROVENANCE.json`):

- Versión: `v2.0.0` (`2026-12-23`, consulta [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) y [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (alias `Phoenix_APT`)
- Build ID: `fb9fc413c05711b9737f55dfa97b64ea`
- Clave pública Ed25519: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Apoyo

Si NanoJSLLM te resulta útil, considera apoyar su desarrollo continuo en Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licencia

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
