# Verified Models

This document lists real-world models that have been loaded and verified on NanoJSLLM across development and release testing (up to `v1.2.0`, `2026-12-09`).

## Reference Test Environment

- Runtime: NanoJSLLM `v1.2.0` (zero external dependencies, pure JavaScript + 42-kernel inline WASM SIMD128 + 85 lazy-compiled WebGPU WGSL pipelines + 8-thread `SharedArrayBuffer` `WorkerPool`)
- Browser WebGPU: Microsoft Edge / Google Chrome on Windows (WDDM) with NVIDIA GeForce RTX 4070 SUPER (12 GB GDDR6X)
- CPU / Host: 14-thread x86-64 CPU, 32 GB RAM, Node.js CLI/runtime

## 1. Bundled Reference Models (`model/`)

Verified on every `npm test` and `npm run bench` run with exact bitwise parity (`goldenMaxErr = 0`):

| Model File | Architecture | Format / Quant | Verified Backends | Observed Throughput |
| --- | --- | --- | --- | --- |
| `js-nano.q4_0.gguf` | `llama` (Dense) | GGUF `Q4_0` | Node CPU, WASM SIMD128 Resident, WebGPU | 497.7 tok/s prefill / 444.6 tok/s decode (JS CPU); 1,539.7 tok/s decode (WASM-resident SIMD128) |
| `js-nano.q8_0.gguf` | `llama` (Dense) | GGUF `Q8_0` | Node CPU, WASM SIMD128, WebGPU | 280.9 tok/s prefill / 265.8 tok/s decode (JS CPU) |
| `js-nano.safetensors` | `llama` (Dense) | Safetensors `F32` | Node CPU, WebGPU | 308.3 tok/s prefill / 278.9 tok/s decode (JS CPU) |

## 2. End-to-End Verified Real-World Models (Load + Generation)

### NVIDIA Nemotron-3.5 and DFlash

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` | `gemma4` | 42L, `D=2560`, `V=262144`, PLE=256 | `UD-Q4_K_XL` | Node CPU, Edge WebGPU | Verified streaming load, generation, and automatic DFlash drafter pairing (`+ DFlash 5L (B=8)`) |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf` | `gemma4` | 42L, `D=2560`, `V=262144`, PLE=256 | `UD-Q8_K_XL` | Node CPU | Verified streaming load and generation |
| `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` | `dflash` | 5L, 360.48M params, `block_size=8`, `target_layers=[6,12,18,24,36]` | `Q8_0` | Node CPU, Edge WebGPU | Verified standalone user guidance, `engine.loadDraft()` (`compatible: true`), and `engine.proposeDraft()` (7 draft tokens) paired with Bolt-E4B |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf` | `nemotron_h_moe` | 52L single-sublayer (23 Mamba-2 + 23 non-gated ReLU² MoE + 6 Attn + MTP), `D=2688`, `V=131072` | `UD-Q4_K_XL` | Node CPU, Edge WebGPU | Verified Japanese generation on Node and streaming WebGPU on Edge (7,008 MiB VRAM, zero WDDM spill, 2.23 tok/s) |

### LLM-jp 4.1 Thinking

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `llm-jp-4.1-8b-thinking-Q4_K_M.gguf` | `llama` | 8B (5.5 GB), SentencePiece Unigram (`t5`), Harmony template | `Q4_K_M` | Node CPU, Edge WebGPU Resident | 61.0–61.6 tok/s prefill / 31.2–31.7 tok/s decode on WebGPU; clean `<think>` channel separation |
| `llm-jp-4.1-32b-a3b-thinking-Q4_K_M.gguf` | `qwen3moe` | 32B-A3B (21.52 GB), 32L, 128 Experts Top-8, NeoX RoPE, Harmony template | `Q4_K_M` | Node 8-thread CPU, Visible Edge WebGPU | Node CPU: 9.24 tok/s prefill / 4.15 tok/s decode; Edge WebGPU: 10.96 tok/s warm avg / 12.69 tok/s peak / 7.06 tok/s cold, 2 `submit`/tok, zero WDDM spill |

### Mistral / Ministral-3 and Pixtral Vision

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Ministral-3-8B-Instruct-2512-Q4_K_M.gguf` | `mistral3` | 8B, Tekken BPE, YaRN + attention temperature scaling | `Q4_K_M` | Chrome/Edge WebGPU Resident + Batch-4 | 66.71 tok/s prefill / 33.66 tok/s decode, 0 MB inference disk I/O, clean multi-byte UTF-8 streaming |
| `Ministral-3-8B-Instruct-2512-Q5_K_M.gguf` | `mistral3` | 8B (6.06 GB), Tekken BPE | `Q5_K_M` | Node WorkerPool, Chrome/Edge WebGPU Resident + Batch-4 | 69.07 tok/s prefill / 31.34–35.9 tok/s decode (`wgslQ5KBatch4`), 6.0s load over `file://`, 0 MB inference disk I/O |
| `Ministral-3-8B-Instruct-2512-BF16-mmproj.gguf` | Pixtral Vision `mmproj` | 858 MB, 2D RoPE, RMSNorm, 2x2 patch merger | `BF16` | Node, Chrome/Edge WebGPU | 247 ms load, verified 4096-dim visual tokens with `img_break` |
| `Ministral-3-14B-Instruct-2512-Q4_K_M.gguf` | `mistral3` | 14B (8.2 GB) | `Q4_K_M` | Edge WebGPU Resident + `subgroups` | 29.27 tok/s warm greedy, 29.19 tok/s cold greedy, 28.02 tok/s Top-40 (`1.00 submit/tok`) |
| `Ministral-3-14B-Instruct-2512-Q5_K_M.gguf` | `mistral3` | 14B | `Q5_K_M` | Node, Edge WebGPU | Verified streaming load, ETA estimation, and generation |

### Google Gemma 4

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf` | `gemma4` | 7.5B (5.34 GB), 42L, PLE + 18 Shared KV layers | `Q4_K_M` | Node WASM SIMD128, WebGPU Resident | Full GPU-resident 42L + `wgslPleFinish` + GPU LM Head/Argmax; streaming SIMD128 `Q4_K` verified on CPU |
| `Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` | `gemma4` | 12B (6.87 GB), 48L, `D=3840`, SWA + Global `K=V` + 25% proportional RoPE | `Q4_K_M` | Node CPU streaming | `parseStream` 0.28s (667 tensors), `loadStream` 9.7s, clean greedy generation |
| `Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` | `gemma4` | 25.2B (16.80 GB), Dual-Branch FFN + 128-Expert MoE | `Q4_K_M` | Node 8-thread CPU, Edge WebGPU Resident MoE | Node CPU: 1.05s load, 9.09 tok/s prefill, 4.99 tok/s decode; Edge WebGPU: 16.21–18.18 tok/s prefill, 7.20–7.45 tok/s decode |

### Qwen 4, Qwen 3.5, and Qwen3-VL Vision

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf` | `qwen4exp` | 35B-A3B (33.03 GB), 40L + MTP, Hyper-Connections + 30L DeltaNet + 256-Expert MoE + 11.52 GB N-gram PLE | `MXFP4` | Node CPU, WebGPU | Verified accurate EN/JA generation with zero-RAM streaming embeddings and N-gram PLE |
| `mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-BF16.gguf` / `mmproj-BF16.gguf` | `qwen3vl_merger` Vision `mmproj` | 0.90 GB, 27L ViT (`D=1152`, `outDim=2048`, 2x2 spatial merge) | `BF16` | Node, Chrome WebGPU | 256x256 encode 1.71s, 512x512 encode 4.76s, multimodal prefill 6.41 tok/s |
| `Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf` + `00002-of-00002.gguf` | `qwen4exp` | 35B-A3B (27.68 GB, 2-shard split GGUF) | `UD-Q2_K_XL` | Chrome WebGPU (`file://`, 8 threads) | Verified progressive 2-shard staging, zero-copy cross-shard streaming (4.10s warm load, 10 MB JS heap), 6.84 tok/s prefill / 2.38 tok/s decode |
| `Qwen3.5-0.8B-Q8_0.gguf` + `mmproj-F16.gguf` | `qwen35` + ViT `mmproj` | 0.8B (774 MB), 24L Gated DeltaNet + 12L Vision (195.5 MB) | `Q8_0` / `F16` | Node CPU, WebGPU Resident | Accurate math/chat output, clean `<|im_end|>` stop, verified GPU DeltaNet reset across turns |
| `Qwen3.5-9B-The-Defiant-Fable-Uncnr-Heretic-NEO-MAX-MTP-Q5_K_S.gguf` | `qwen35` | 9B (6.2–7.32 GB), 32L + MTP `blk.32` auto-skip | `Q5_K_S` | Node CPU streaming | Verified MTP layer filtering, streaming load, and next-token prediction |

### Preferred Networks PLaMo-3-Translate

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `plamo-3-translate-0.8b-Q4_K_M.gguf` | `plamo3` | 0.8B, fused QKV + fused SwiGLU + YaRN/SWA + PFML3 | `Q4_K_M` | Node CPU, CLI | Verified EN->JA, JA->EN, `form=plain` / `glossary` directives, and clean EOM/EOT stopping |
| `plamo-3-translate-2b-Q4_K_M.gguf` | `plamo3` | 2B | `Q4_K_M` | CLI streaming | Verified clean EN->JA translation |
| `plamo-3-translate-8b-Q4_K_M.gguf` | `plamo3` | 8B | `Q4_K_M` | Node 8-thread CPU, Edge WebGPU Resident + Batch-4 | Node CPU: 3.54s load, 5.17 tok/s prefill, 2.68 tok/s decode; Edge WebGPU: 32.75 tok/s decode, 0 MB inference disk I/O |

### Thinking Machines Inkling-2

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Inkling2-mini-unlock-PHOTON.photon` | `inkling2_loop` (`PHOTON1\n` v1 container) | 16.43 GiB (`base.gguf` + `hierarchy.gguf`, 24L x 3 passes = 48 slots, `NVFP4` MoE) | `Q8_0` + `NVFP4` | Node CPU, Edge WebGPU | Verified zero-copy `.photon` streaming load (`+ PHOTON v1`), `1e-6` CPU/WebGPU `SiTU` MoE parity, and full Japanese/English generation (2.62 tok/s on Edge WebGPU, 13 MB JS heap) |
| `Inkling-2-Mini-Unlock-UD-Q4_K_XL.gguf` | `inkling2` | 16.81 GB, 24 physical layers x 3 loop passes (48 slots), AttnRes + ShortConv + SiTU MoE | `NVFP4` + `Q4_K_XL` | Node CPU, WebGPU | Verified end-to-end Looped Transformer + `NVFP4` (dtype 40) execution |
| `Inkling-2-Mini-Unlock-UD-Q2_K_XL.gguf`, `UD-Q3_K_XL.gguf`, `UD-Q8_K_XL.gguf` | `inkling2` | 734 tensors across `IQ1_S`, `IQ2_*`, `IQ3_*`, `MXFP4`, `NVFP4`, `BF16` | `UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q8_K_XL` | Header & kernel verification | Live GGUF header verification passed (`parseStream: true`, 734/734 tensors executable across CPU and WebGPU) |

### PrismML Ternary-Bonsai

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf` | `qwen35` | 27B (5.99 GB), 64L (48 DeltaNet + 16 GQA), Sylvester-Walsh-Hadamard `bs=1024` | `PTQ1_0` (dtype 143) | Node CPU, WebGPU Resident | Verified zero-dequant `_mvPTQ1` + FWHT on CPU and full 64-layer GPU-resident (`wgslFwht` 1024 + `wgslDnRec`, 1 `submit`/tok) |
| `Ternary-Bonsai-8B-Q2_0_g64.gguf` | `qwen35` / Dense | 8B (2.20 GB) | `Q2_0_g64` (dtype 42) | Node CPU, WebGPU (`pipeQ2G64`) | Verified Top-1 logit match (`' Paris'`, `15.052`) and WebGPU execution |

### Liquid AI LFM3 and `lfm3vl` Vision

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `LFM3-1.7B-Uncensored-AD-Q6_K.gguf` | `lfm3` | 1.7B (1.51 GB), 24L ShortConv Hybrid | `Q6_K` | Node CPU streaming | Verified streaming load (14.9s) and reasoning generation |
| `LFM3-Omni-2B-Q8_0.gguf` + `mmproj-LFM3-Omni-2B-Q8_0.gguf` | `lfm3` + `lfm3vl` Vision | 1.76 GB + 483 MB (14L Conv2D + GQA Vision) | `Q8_0` | Node CPU streaming | Verified accurate math output (`"2"`) and `encodeImage()` (512x512 -> 256 x 2048 finite embeddings) |
| `LFM3-Omni-2B-F16.gguf` + `mmproj-LFM3-Omni-2B-F16.gguf` | `lfm3` + `lfm3vl` Vision | 3.31 GB | `F16` | Node CPU streaming | Verified accurate math output (`"2"`) and `mmproj` load |

### IBM Granite 4.2 and 5.0

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `granite-4.2-3b-Q8_0.gguf` | `granite` | 3B (3.71 GB), 40L Mamba-2 Hybrid | `Q8_0` | Node CPU streaming | Verified `granite.attention.scale` handling and accurate output (`"2"`) |
| `granite-4.2-8b-Q8_0.gguf` | `granite` | 8B (8.91 GB), Mamba-2 Hybrid | `Q8_0` | Node CPU streaming | Verified streaming load and accurate output (`"2"`) |
| `granite-vision-5.0-4b-Q8_0.gguf` + Vision `mmproj` | `granite` + ViT `mmproj` | 4B (3.45 GB), 40L + 27L 384px Vision | `Q8_0` | Node CPU streaming | Verified accurate output (`"2"`) and 27-layer `mmproj` load |

## 3. Additional Models Verified for Streaming Parse / Load Compatibility

The following local GGUF files were verified in batch streaming `parseStream` / `loadStream` compatibility audits (without full multi-turn speed benchmarks):

| Model File | Detected Architecture | Dimensions / Details | Audit Result |
| --- | --- | --- | --- |
| `Qwen3.5-9B-Q4_K_M.gguf` | `qwen35` | `L=32`, `D=4096`, `V=248320` | `parseStream` + `loadStream` OK |
| `Qwythos-9B-v2-MTP-Q6_K.gguf` | `qwen35` (MTP) | `Q6_K` | `parseStream` + `loadStream` OK |
| `OrcaSAQ-2-27B-Uncensored.gguf` | `qwen35` | `L=64`, `D=5120`, `V=248320` | `parseStream` + `loadStream` OK |
| `Muse-Glimmer-30B-Abliterated-Q2_K.gguf` | `muse-glimmer` | `L=52`, `D=6656`, `V=202048` | `parseStream` + `loadStream` OK |
| `Underdog-Saluki-27B-1.0-IQ2-mix-MTP-abliterated.gguf` | `IQ2` mixed quant | 866 tensors | `parseStream` OK (`IQ1`/`IQ2`/`IQ3` execution kernels implemented) |

Note: Non-LLM image/video diffusion GGUF files such as `MOSS-Image-SFT-Q4_K_S.gguf` (`arch: moss_image`, lacking `token_embd`) are intentionally rejected by the LLM loader with `shape:token_embd`.

## 4. Additional Architectures Verified via Automated Test Suites (`npm test`)

In addition to the real-world models above, all 116 automated test suites in `test/nanojsllm.test.js` verify end-to-end numerical correctness across synthetic models covering:

- Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3/3.5/4, Qwen 2/2.5/3, Gemma 2/3, DeepSeek V2/V3/R1 (MLA), GLM-4, Cohere Command-R, LG EXAONE
- BitNet b1.58 (`I2_S`), GPT-2, BERT (`encodeBert`), RWKV, and `llama2.c .bin`
- Single-file `.photon` (`PHOTON1\n` v1) hierarchical containers and multi-shard `-NNNNN-of-NNNNN.gguf` virtual-guard streaming
- All 28 executable quantization formats across CPU, inline WASM SIMD128, `WorkerPool`, and WebGPU
