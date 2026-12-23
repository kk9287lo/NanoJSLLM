<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Idiomas: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | Português | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Runtime LLM em JavaScript puro sem dependências, editor de modelos e malha local/externa — acompanhado de um motor multi-GPU 100% Zero-Node em Rust puro (`nanojsllm-shell`) e um computador de IA bare-metal UEFI `#![no_std]` sem sistema operacional (`BOOTX64.EFI`).

Roda em navegadores, WebWorkers, Node.js (CJS/ESM), Bun, Deno e Cloudflare Workers sem pacotes de runtime externos ([`sbom.cdx.json`](../sbom.cdx.json)), ou de forma totalmente autônoma com 0 Chrome, 0 Node.js e 0 crates Cargo externas no Windows, Linux, macOS, Docker e firmware UEFI x86_64 bare-metal. O Pure-JS utiliza aceleração opcional por WebGPU (85 pipelines WGSL compilados sob demanda), 42 kernels WASM SIMD128 inline e um `WorkerPool` multi-core lock-free, com fallback automático e limpo para kernels de CPU em blocos (tiled).

## Recursos

| Área | Detalhes |
| --- | --- |
| Arquiteturas | Autodescoberta estrutural independente de arquitetura para Transformers e híbridos inéditos/futuros (LayerNorm/RMSNorm, Attn+FFN paralelos, Dual MoE+Dense FFN, NoPE por camada, MLA 2D/3D dividida, K=V compartilhados, QK/V-Norm, LayerScale vetorial, vieses lineares/FFN/router/head), além de suporte verificado para DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + pré-tokenizador BPE `\p{N}{1,3}` `"llama4"`/`"joyai-llm"` + `ReasoningBudgetGuard` seguro para UTF-8 + `CompositeConstraint` livre de deadlocks, verificado até `11.22 tok/s` em modo Split-Resident `49/52L + Head GPU` em 13.44 GB `GSQ-RCO-IQ3_S`), `qwen4exp` nativo (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) e `DFlash`/`DFlash-2` residente em GPU, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (tanto em Pure-JS quanto em Pure-Rust) |
| Quantização (39 formatos GGUF) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (com `.scale`/`.input_scale` complementares), `FQ4_G256`, `Q2_0_g64`, totalizando 39 formatos de quantização GGUF (15 dtypes codificáveis + 9 `QUANT_RECIPES` de precisão mista; 21 dtypes `#![no_std]` em UEFI) |
| Formatos e armazenamento | `.gguf` (incluindo streaming multi-shard `-NNNNN-of-NNNNN` e OPFS), `.safetensors`, contêineres hierárquicos `.photon` v1, `llama2.c .bin`, Vision GGUF `mmproj` em Pure-JS e Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, decodificador PNG/BMP/PPM sem crates), áudio WAV/Log-Mel |
| Aceleração e KV | Pure-JS: 85 pipelines WebGPU WGSL compilados sob demanda, 42 kernels WASM SIMD128 inline, `WorkerPool` lock-free; Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, todos os 7 kernels nativos de grade IQ PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, offload parcial de camadas `Split-Resident` Zero-Sync em GPU + CPU AVX2 de 2 linhas `0..split_l` + `Head` GPU incl. AVX2 de 2 linhas `IQ3_XXS`/`IQ4_XS`, governança de VRAM consciente de commit Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, MMA `m16n8k16`, CUDA Graph Capture), `copy_stream` assíncrono, banco VRAM MoE dividido Permanent/Dynamic 8-Class `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; `KvCache` em CPU Zero-OOM lazy com crescimento em slabs de 512 tokens (`0` bytes de CPU em camadas residentes na GPU) + cache KV em camadas BasinKV `NVFP4` de 4.5 bits + indexação de blocos frios `SPHERE_INT4` + slabs lazy CUDA `NVFP4`, cache KV `f16`/`q8`/`k8v4` e snapshots KV em SSD `NJKV2` |
| APIs de alto nível, treinamento e MCP | `createEngine` e `--serve` compatíveis com OpenAI (Continuous Batching `GET /v1/batch/stats`, `tools`/`tool_calls` nativos, telemetria NVML 2s sem travamentos `/v1/telemetry`, `/betelgeuse/telemetry`, `POST /v1/telemetry/profile` autenticado), suíte de decodificação especulativa (`NgramModPool` por slot, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` conv em 2 estágios + seletor bilinear + anel 2304, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` e verificação probabilística exata), servidor e cliente MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), treinador QLoRA/DoRA em Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + exportação PEFT/GGUF), `pipeline()` compatível com Transformers.js, treinamento do zero (`Value`, `createMicroGPT`) |
| Editor de modelos | Exportação em uma passada e streaming >2 GB para `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + fragmentado), backup em memória e IndexedDB (CRC32/SHA-256), desfazer/refazer (Undo/Redo), requantização com 15 dtypes + 9 receitas e imatrix, edição de camadas e `frankenmerge`, fusão Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, LoRA/DoRA portável (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) e hot-stacking não mutável de Runtime Multi-LoRA/DoRA |
| Multimodelo e mídia ao vivo | Hybrid RAG offline (BM25 + Dense + RRF + carregador de pastas), Semantic Cache LRU O(1), decodificação especulativa, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), entrada de voz/gravação WAV/TTS/webcam (`createLiveMedia`) |
| Segurança | Rejeita `.pt` / `.pkl` antes da análise, criptografia de modelos AES-256-GCM, barreira de 5 camadas contra injeção de prompt/RAG/ferramentas (`createInjectionBarrier`), `runJsSandboxAsync` isolada em realm, firewall de PII (`createPrivacyFirewall`), `EndpointRegistryGuard` por usuário seguro contra symlinks, auditoria red-team adversarial de múltiplas passadas com 91 falhas corrigidas (incluindo guardas de alinhamento/NULL para ponteiros de dispositivo CUDA, SIMD em lote mascarado por CPUID, truncamento de KV obsoleto em `KvCache::copy_prefix_from` e tabela `f16Tbl` independente no heap JS através de `mem.grow`), workspace endurecido de `nanojsllm serve` / MCP / Pure-Rust (bloqueio de symlinks, ADS e nomes de dispositivos reservados, sandbox limitada, proteção loopback SSRF/CRLF, atualizações atômicas somente HTTPS) e verificação UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Início rápido

### Teste localmente após clonar (sem precisar de `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Execute a demonstração em Node.js com o modelo js-nano incluído
npm run demo

# Ou inicie um servidor estático local para a Web UI (abra http://localhost:8000/index.html)
npx http-server . -p 8000
# Alternativa: python -m http.server 8000
# Ou abra NanoJSLLM-all.html diretamente no navegador sem servidor
```

### `pipeline()` (compatível com Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Chat compatível com OpenAI e barreira contra injeção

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

## Web UI & Embed Kit

Todas as páginas incluem localização completa em 30 idiomas (449 chaves x 30 idiomas em `i18n.js`, zero fallback), manutenção de página sem descarregamento (`NanoKeepAlive`), layout responsivo para celular/tablet/desktop (`NanoLayout`), persistência opcional de sessão (`NanoSession`) e carregamento por arrastar e soltar de arquivos multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Workspace completo com modos Chat e Code Agent autônomo, faixa de telemetria ao vivo (tok/s, TPM, ETA, uso de GPU, medidor de contexto), carregador multi-shard/DFlash/Vision mmproj, RAG por pasta, mídia de voz/câmera, inspetor de tensores e gerador de código para incorporação.
- [`chat.html`](../chat.html): Interface enxuta apenas de chat sem painéis de Code/Agent (também empacotada como arquivo único offline `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Editor de modelos em uma passada com backups, estatísticas, requantização, remoção de camadas, fusão e ajuste fino LoRA/DoRA.
- [`multi.html`](../multi.html): Paginação virtual multimodelo, conectores de IA externos, Broadcast / Pipeline / Debate e Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Widget compacto incorporável e script carregador de uma linha.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Exemplo mínimo autônomo para navegador.

## Importação em arquivo único ou modular

Importe o pacote em arquivo único (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) ou subcaminhos individuais (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Pure-Rust nativo Zero-Node & UEFI Bare-Metal (`nanojsllm-shell` / `BOOTX64.EFI`)

Execute todo o motor de navegador desktop com 7 abas, a CLI de inferência, o servidor OpenAI, o servidor MCP 2025-03-26, o treinador QLoRA/DoRA, a malha local RAG/Workspace/Editor/Council e o construtor de imagens de SO UEFI bare-metal `#![no_std]` (`BOOTX64.EFI`, 700 KB Linux / 901 KB Windows PE32+, 21 dtypes `#![no_std]`, motor GPU PCIe bare-metal universal multifornecedor, teclado unificado `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, mouse/toque `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse e enumeração ao vivo `EFI_USB_IO_PROTOCOL` + nova varredura USB hot-plug pós-boot) com 0 Node.js, 0 Chrome e 0 crates Cargo externas (verificado no Windows, Docker Linux x86_64 sem `node` e inicialização ao vivo em firmware UEFI QEMU/OVMF com GPU dupla + USB xHCI/PS2 — consulte [`shell/README.md`](../shell/README.md) e [`uefi/README.pt.md`](uefi/README.pt.md) para os guias completos de inicialização por USB/QEMU/Docker e comandos Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI de 7 abas e 30 idiomas (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Verifica 7 abas, 30 idiomas, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Compila BOOTX64.EFI em Pure-Rust + imagem ESP GPT/FAT32 verificada (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Testes e benchmarks

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 testes em Pure-Rust (101 lib + 11 bin + 1 doc, 0 avisos com RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 testes #![no_std] bare-metal UEFI (21 dtypes #![no_std], suporte ATEM, 0 avisos)
npm test                                     # 129 suítes de testes JS + 126 exportações estáticas + 85 pipelines WGSL lazy + testes MCP
npm run test:diff                            # Diferencial cross-runtime Golden Logits em 3 camadas (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Verificação estática de bindings CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Avaliação bilíngue JP/EN de qualidade
npm run bench                                # Velocidade de inferência e precisão de quantização
npm run demo                                 # Demonstração opcional em Node.js
npm run verify:watermark                     # Verificação de marca d'água Ed25519 em 29 arquivos (53 camadas)
```

Taxa de transferência de CPU de referência nos modelos incluídos (`goldenMaxErr = 0`):

| Modelo | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust nativo (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms carga, 8 MB RAM total (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Proveniência

Todos os 29 arquivos-fonte/HTML (53 camadas) e 3 modelos incluídos (9 camadas) contêm marcas d'água passivas ASCII Ed25519 (`PROVENANCE.json`):

- Versão: `v2.0.0` (`2026-12-23`, consulte [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) e [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Autor: `kk9287lo` (também conhecido como `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Chave pública Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Apoio

Se o NanoJSLLM for útil para você, considere apoiar o desenvolvimento contínuo no Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licença

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
