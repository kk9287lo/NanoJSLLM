# Verified Models

This document lists real-world models that have been loaded and verified on NanoJSLLM across development and release testing (up to `v2.0.0`, `2026-12-23`).

## Reference Test Environment

- Runtime: NanoJSLLM `v2.0.0` (zero external dependencies — pure JavaScript + 42-kernel inline WASM SIMD128 + 85 lazy-compiled WebGPU WGSL pipelines + `SharedArrayBuffer` `WorkerPool` incl. parallel `iq1s`/`iq1m`/`q2g64`, plus 100% Zero-Node Pure-Rust zero-crate `nanojsllm-shell` / `nanojsllm.dll` / `libnanojsllm.so` with 39 GGUF quantization formats, AVX2+FMA+F16C incl. 2-row `IQ3_XXS`/`IQ4_XS` / AVX-512 VNNI / NEON DotProd, native CUDA PTX 7.0 `dp4a` + all 7 IQ-grid PTX kernels + Partial-Layer `Split-Resident` GPU+CPU offload + WDDM commit-aware lazy 512-token KV slabs + FP16 Tensor Core MMA `m16n8k16` + SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32.s8` + `BasinKV` `NVFP4` lazy KV slabs + Split Permanent/Dynamic 8-Class `CRF-LRU` MoE bank + Cross-Layer `Q4O3` Routing Oracle + CUDA Graphs, Vulkan 1.1+ SPIR-V 1.3 Compute, and Apple Metal MSL, plus `#![no_std]` Bare-Metal UEFI `BOOTX64.EFI` with `21` native GGUF dtypes)
- Browser WebGPU: Microsoft Edge / Google Chrome on Windows (WDDM) with NVIDIA GeForce RTX 4070 SUPER (12 GB GDDR6X)
- CPU / Host / Containers: 14-thread x86-64 Windows host (32 GB RAM), Docker `rust:slim-bookworm` (Zero-Node Linux x86_64, `node` absent), and Docker `debian:bookworm-slim` + `qemu-system-x86` + real `ovmf` UEFI firmware

## 1. Bundled Reference Models (`model/`)

Verified on every `npm test` and `npm run bench` run with exact bitwise parity (`goldenMaxErr = 0`):

| Model File | Architecture | Format / Quant | Verified Backends | Observed Throughput |
| --- | --- | --- | --- | --- |
| `js-nano.q4_0.gguf` | `llama` (Dense) | GGUF `Q4_0` | Node CPU, WASM SIMD128 Resident, WebGPU, Pure-Rust AVX2+FMA (Windows & Zero-Node Linux Docker), Zero-Sync CUDA PTX, Bare-Metal UEFI (`BOOTX64.EFI` on dual-GPU + xHCI OVMF) | 497.7 tok/s prefill / 444.6 tok/s decode (JS CPU); 1,539.7 tok/s (WASM-resident); 3,821.7–3,941 tok/s `f32` / 3,724 tok/s `k8v4` / 3,442 tok/s JSON-Schema (Pure-Rust Windows CPU, 15.9 MB RSS); 3,122.72 tok/s CLI / 3,854.01 tok/s OpenAI `--serve` (Zero-Node Linux Docker, 10.1 MB RSS); 1,968.39 tok/s (Pure-Rust Zero-Sync CUDA); 3,469 tok/s (C# P/Invoke `nanojsllm.dll`); Bare-Metal UEFI OVMF boot: 37.4 ms load, 43 tensors / 3.02 MB staged in verified GPU VRAM (456.5 MB/s DMA, 1,575 calls, `fallbacks=0`), 5 xHCI USB devices + `SimpleTextInputEx`/`SimplePointer`/`AbsolutePointer`/`PS2 i8042` verified live (0 OS) |
| `js-nano.q8_0.gguf` | `llama` (Dense) | GGUF `Q8_0` | Node CPU, WASM SIMD128, WebGPU | 280.9 tok/s prefill / 265.8 tok/s decode (JS CPU) |
| `js-nano.safetensors` | `llama` (Dense) | Safetensors `F32` | Node CPU, WebGPU | 308.3 tok/s prefill / 278.9 tok/s decode (JS CPU) |

## 2. End-to-End Verified Real-World Models (Load + Generation)

### NVIDIA Nemotron-3.5 and DFlash

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q4_K_XL.gguf` | `gemma4` | 42L (18 shared KV layers), `D=2560`, `V=262144`, PLE=256 (4.71 GB) | `UD-Q4_K_XL` | Node CPU, Edge WebGPU, Pure-Rust Zero-Sync CUDA PTX | Pure-Rust CUDA (RTX 4070 SUPER, 3,214.8 MB pinned, `kv_ctx=16384`): 46.00 tok/s exact Japanese (`日本の首都は東京です。`), RSS 3,500.5 MB; verified automatic `DFlash` drafter pairing (`spec=4/8` 50.0% accept, exact greedy parity) |
| `NVIDIA-Nemotron-3.5-Bolt-E4B-UD-Q8_K_XL.gguf` | `gemma4` | 42L (18 shared KV layers), `D=2560`, `V=262144`, PLE=256 (7.63 GB) | `UD-Q8_K_XL` | Node CPU, Pure-Rust Zero-Sync CUDA PTX | Pure-Rust CUDA (RTX 4070 SUPER, 4,831.9 MB pinned, `kv_ctx=16384`): 34.44 tok/s exact Japanese (`日本の首都は東京です。`), RSS 5,118.1 MB |
| `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` | `dflash` | 5L non-causal block-diffusion drafter (0.37 GB, 360.48M params, `block_size=8`, `target_layers=[6,12,18,24,36]`) | `Q8_0` | Node CPU, Edge WebGPU, Pure-Rust + CUDA (`--draft`) | Pure-Rust CUDA (`DFlash(gpu=true)`): loads from file or directory, exact greedy match with `Bolt-E4B-UD-Q4_K_XL`, 50.0% acceptance (`spec=4/8`, RSS 3,902.9 MB) |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_XL.gguf` | `nemotron_h_moe` | 52L+1 `nextn` single-sublayer (Mamba-2 + non-gated ReLU² MoE + Attn, 23.75 GB), `D=2688`, `V=131072` | `UD-Q4_K_XL` | Node CPU, Edge WebGPU, Pure-Rust Hybrid CUDA | Pure-Rust Hybrid CUDA (RTX 4070 SUPER, 8,900.1 MB pinned, 156 tensors): exact Japanese (`東京です。`), RSS 15,873.0 MB; Edge WebGPU: 7,008 MiB VRAM, 2.23 tok/s |
| `Edama-petit-0.1-31b-a3b-gguf` | `nemotron_h_moe` | 52L Mamba-2 + ReLU² MoE Hybrid (22.54 GB), `D=2688`, `V=65280` | `Q4_K_M` / mixed | Pure-Rust Hybrid CUDA | Pure-Rust Hybrid CUDA (RTX 4070 SUPER, 9,560.1 MB pinned, 160 tensors): 0.55 tok/s coherent `<think>` reasoning, RSS 18,668.9 MB |

### LLM-jp 4.1 Thinking

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `llm-jp-4.1-8b-thinking-Q4_K_M.gguf` | `llama` | 8B (5.5 GB), SentencePiece Unigram (`t5`), Harmony template | `Q4_K_M` | Node CPU, Edge WebGPU Resident | 61.0–61.6 tok/s prefill / 31.2–31.7 tok/s decode on WebGPU; clean `<think>` channel separation |
| `llm-jp-4.1-32b-a3b-thinking-Q4_K_M.gguf` | `qwen3moe` | 32B-A3B (21.52 GB), 32L, 128 Experts Top-8, NeoX RoPE, Harmony template | `Q4_K_M` | Node 12-thread CPU, Edge WebGPU, Pure-Rust Native CPU & Hybrid Zero-Sync CUDA | Node CPU: 1.42s load, 7.12 tok/s decode (`deterministic: true` exact bitwise parity); Edge WebGPU: 9.90 -> 12.08 tok/s (`prior`); Pure-Rust Native CPU: 66 ms mmap load, 446 ms prefill, 12.67 tok/s exact decode (up to 14.01 tok/s with TurboQuant 1-Bit Hadamard POPCNT LM-Head + Top-6); Pure-Rust Hybrid Zero-Sync CUDA (RTX 4070 SUPER, 15/32 MoE GPU layers): 18.75 tok/s average / ~21 tok/s warm steady-state |

### OpenBMB MiniCPM5 MoE

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `MiniCPM5-15B-A2.5B-Uncensored-AD-Q4_K_M.gguf` | `minicpm5_moe` | 15B-A2.5B (8.66 GB), leading dense + 160-expert MoE + shared expert + `attn_gate` sigmoid gating | `Q4_K_M` | Pure-Rust Native CPU & Zero-Sync CUDA PTX `dp4a` (100% VRAM-resident) | Pure-Rust 14T AVX2 CPU: 18.34 tok/s decode; Pure-Rust Zero-Sync GPU-Resident CUDA PTX `dp4a` (RTX 4070 SUPER, 8,721.6 MB pinned, `kv_ctx=16384`): 79.24 tok/s EN greedy (`The capital of Japan is Tokyo.`), 72.00–97.31 tok/s JA (`temp=0.7..1.0`, `日本の首都は東京です。`), up to 131.30 tok/s warm decode, RSS 8,891.8 MB |
| `MiniCPM5-15B-A2.5B-Uncensored-AD-Q5_K_M.gguf` | `minicpm5_moe` | 15B-A2.5B (10.03 GB), leading dense + 160-expert MoE + shared expert + `attn_gate` | `Q5_K_M` | Pure-Rust Hybrid Zero-Sync CUDA PTX `dp4a` (`Q5_K` indirect MoE) | Pure-Rust Hybrid Zero-Sync CUDA (RTX 4070 SUPER, 9,392.5 MB pinned, 25/27 MoE layers GPU, `kv_ctx=16384`): 7.78–16.18 tok/s exact output (`Tokyo is the capital of Japan.`), RSS 10,090.6 MB |

### Muse-Glimmer 1.5 30B, Loyal-6GB, NemoChonk-95B, and DeepSeek-V4.1-Flash (282.85 GB)

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_S.gguf` | `muse-glimmer` | 30B Dense (13.44 GB, 731 tensors), 52L, `D=6656`, `FF=19968`, `H=32/2`, `HD=128`, `V=202048`, `llama4` BPE (`num3_mode=1`, `ignore_merges`), SWA-only RoPE + weightless `embdNorm` + `postNormEps=1e-8`, ATEM (`--reasoning off` / `--reasoning-budget`) | `GSQ-RCO-IQ3_S` (15 dtypes: `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q8_0`, `BF16`, `F32`) | Pure-Rust Split-Resident CUDA PTX 7.0 (all 7 IQ-grid PTX kernels + `Q2_0`/`BF16`) + 2-Row AVX2 (`IQ3_XXS`/`IQ4_XS`), Pure-JS/WASM/WorkerPool/WebGPU, Bare-Metal UEFI | Pure-Rust Split-Resident CUDA (RTX 4070 SUPER, 338.4 ms mmap load, 9,699.3 MB pinned / 393 tensors, `49/52L + Head GPU`, `kv_ctx=4096`): 11.22 tok/s exact Japanese (`東京です。` with `--reasoning off`, RSS 10,467.3 MB); verified full ATEM thinking & `--reasoning-budget` (`日本の首都は東京です。`) + WDDM commit-aware dynamic scaling (`25..49/52L + Head GPU`, RSS 9,572.8 MB, 0 OOM) + lazy 512-token slab CPU `KvCache` (`0` CPU bytes on GPU-resident layers) |
| `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q2_K_XL.gguf` | `muse-glimmer` | 30B Dense (11.59 GB), 52L, `D=6656`, `V=202048`, SWA-only RoPE + weightless `embdNorm` + `postNormEps=1e-8` | `UD-Q2_K_XL` (`IQ2_S`/`IQ3_S`/`IQ3_XXS`/`Q4_K`/`Q5_K`) | Pure-Rust Hybrid CUDA + 2-Row AVX2 `IQ2_S`/`IQ3_S` | Pure-Rust Hybrid CUDA (2,526.0 MB pinned, 189 tensors): 1.05 tok/s exact Japanese (`日本の首都は東京です。`), RSS 11,338.2 MB |
| `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-UD-Q4_K_XL.gguf` | `muse-glimmer` | 30B Dense (14.61 GB), 52L, `D=6656`, `V=202048` | `UD-Q4_K_XL` | Pure-Rust Hybrid CUDA | Pure-Rust Hybrid CUDA (9,740.5 MB pinned, 285 tensors): 5.97 tok/s exact Japanese (`日本の首都は東京です。`), RSS 14,434.7 MB |
| `Muse-Glimmer-1.5-30B-CHiPS-Abliterated-Q8_0.gguf` | `muse-glimmer` | 30B Dense (27.58 GB), 52L, `D=6656`, `V=202048`, ATEM (`--reasoning off` / `reasoning_effort` / `enable_thinking`, UTF-8-safe `ReasoningBudgetGuard`, deadlock-free `CompositeConstraint`) | `Q8_0` (plus `FQ4_G256` dtype 44 asymmetric 4-bit block-256 support) | Pure-Rust Hybrid CUDA | Pure-Rust Hybrid CUDA (9,740.0 MB pinned, 146 tensors): 1.56 tok/s exact Japanese (`日本の首都は東京です。`), RSS 19,057.7 MB; verified ATEM reasoning control (`--reasoning off`) and `FQ4_G256` kernel parity |
| `loyal-6gb-CHiPS-Abliterated.gguf` & `loyal-6gb-CHiPS-Abliterated-Q8_0-edits.gguf` | `qwen35` | 64L+1 `nextn` (5.74 GB / 6.08 GB), Gated DeltaNet + GQA + `prism.hadamard` `explicit-post` | `TQ1_0` / `Q8_0` | Pure-Rust Native CPU & Hybrid CUDA + 2-Row AVX2 `TQ1_0` | Verified both variants live on CUDA: 3.02–3.19 tok/s exact Japanese (`日本の首都は東京です`), RSS 5,847.5–6,047.7 MB |
| `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` (2 shards) | `nemochonk` | 95B-A7B (49.72 GB, 2-shard GGUF), 40L MQA + Gated Delta-Product + Latent ReLU² MoE (512 exp), `V=262144` (532,391 BPE merges) | `MXFP4` + `Q8_0` | Pure-Rust Multi-Shard Streaming Hybrid CUDA | Pure-Rust Hybrid CUDA (7,465.2 MB pinned, 405 tensors, 2/28 MoE layers GPU): 0.44 tok/s accurate bilingual `<THINK>` reasoning quoting prompt verbatim, bounded RSS 17,984.3 MB (0 OOM) |
| `NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ2_M.gguf` | `nemochonk` | 95B-A7B (32.33 GB), 40L MQA + Gated Delta-Product + Latent ReLU² MoE (512 exp), `V=262144` | `IQ2_S` / `IQ3_S` / `Q8_0` | Pure-Rust Streaming Hybrid CUDA + 2-Row AVX2 `IQ2_S`/`IQ3_S` | Pure-Rust Hybrid CUDA (4,201.2 MB pinned, 401 tensors): 0.58–0.69 tok/s streaming decode, bounded RSS 12,429.6–13,295.6 MB (0 OOM) |
| `DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-Q2_K-Fast` (7 shards) | `deepseek41` | 282.85 GB (7-shard GGUF, shard 1 `nt=0` metadata-only), 40L MLA + DSA + Engram + Hyper-Connections + 1,024 MoE Experts, `D=5120`, `V=129280` | `Q2_K` / `Q4_K` / `Q6_K` / `Q8_0` | Pure-Rust Multi-Shard Streaming Tier-1 CUDA (`kv=f16-mla-dsa`) | Loaded 282.85 GB 7-shard GGUF in 3.28s; pinned 603 Tier-1 MLA+SharedExp tensors (5,020.2 MB VRAM); exact Japanese (`東京です。`) at 0.17 tok/s with bounded 20,192.4 MB RSS (0 OOM) |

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
| `Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` | `gemma4` | 12B (6.87 GB), 48L, `D=3840`, SWA + Global `K=V` + 25% proportional RoPE (`rope_freqs.weight`) | `Q4_K_M` | Node CPU streaming, Pure-Rust Native CPU & CUDA (RTX 4070 SUPER) | Node CPU: `parseStream` 0.28s (667 tensors), `loadStream` 9.7s; Pure-Rust + CUDA (`v2.0.0`): 308 ms mmap load, 7,021.4 MB pinned in VRAM (329 tensors), 24.85 tok/s coherent output (`The capital of Japan is Tokyo.`) |
| `mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf` | `gemma4uv` Vision `mmproj` | 175 MB, 2D separable `position_embd`, `mm.input_projection [3840x3840]` | `BF16` | Pure-Rust Vision (`native_vision.rs`) | Verified live GGUF load + PNG/BMP/PPM patch encoding -> finite `[n_tokens, 3840]` embeddings |
| `mtp-gemma-4-12B-it.gguf` | `nextn` MTP Drafter | 253 MB, 4L, `pre_projection [1024x7680]`, `post_projection [3840x1024]` | `Q4_0` | Pure-Rust MTP Drafter (`native_draft.rs`) | Verified live GGUF load + hidden-state proposal step (`target_dim=3840`, `hidden_dim=1024`) |
| `mmproj-Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf` | `gemma4v` Vision `mmproj` | 4D Conv2D `v.patch_embd.weight` (`D=1152`), `attn_q_norm`/`attn_k_norm`, `mm.input_projection [2816x1152]` | `BF16` | Pure-Rust Vision (`native_vision.rs`) | Verified live GGUF load + parallel ViT self-attention -> finite `[n_tokens, 2816]` embeddings |
| `Gemma4-26B-A4B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf` | `gemma4` | 25.2B (16.80 GB), Dual-Branch FFN + 128-Expert MoE | `Q4_K_M` | Node 8-thread CPU, Edge WebGPU Resident MoE | Node CPU: 1.05s load, 9.09 tok/s prefill, 4.99 tok/s decode; Edge WebGPU: 16.21–18.18 tok/s prefill, 7.20–7.45 tok/s decode |

### Qwen 4, Qwen 3.5, and Qwen3-VL Vision

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Qwen4-35B-A3B-Uncensored-ja-fixed-MXFP4-GGUF.gguf` | `qwen4exp` | 35B-A3B (33.03 GB), 40L + MTP, Hyper-Connections + QSA `kpool=4` Lightning Indexer + 30L DeltaNet (GDN `sigmoid` gate) + 256-Expert MoE + 11.52 GB PLE N-Gram Hash + `prism.hadamard` v2 | `MXFP4` | Node CPU, WebGPU, Pure-Rust Native `qwen4exp` primitives | Verified accurate EN/JA generation with zero-RAM streaming embeddings, Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram Hash, and `prism.hadamard` v2 |
| `mmproj-Qwen4-35B-A3B-Uncensored-ja-fixed-BF16.gguf` / `mmproj-BF16.gguf` | `qwen3vl_merger` Vision `mmproj` | 0.90 GB, 27L ViT (`D=1152`, fused QKV, `outDim=2048`, 2x2 spatial concat merger) | `BF16` | Node, Chrome WebGPU, Pure-Rust Vision (`native_vision.rs`) | JS WebGPU: 256x256 encode 1.71s, 512x512 encode 4.76s, multimodal prefill 6.41 tok/s; Pure-Rust: 178.7 ms encode -> finite `[n_tokens, 2048]` embeddings |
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
| `Inkling2-mini-unlock-PHOTON.photon` | `inkling2_loop` (`PHOTON1\n` v1 container) | 16.43 GiB (`base.gguf` + `hierarchy.gguf`, 24L x 3 passes = 48 slots, `NVFP4` MoE) | `Q8_0` + `NVFP4` | Node 12-thread CPU, Edge WebGPU, Pure-Rust Native CPU & CUDA PTX SiTU MoE | Verified zero-copy `.photon` streaming load (`+ PHOTON v1`, 3.88s), `1e-6` CPU/WebGPU `SiTU` parity; Pure-Rust + CUDA PTX (`gemv_q8_0_dp4a` + `moe_gu_situ_nvfp4`/`moe_down_nvfp4`, 3x-looped core VRAM pinning on RTX 4070 SUPER): 2.13–2.36 s TTFT / 12.76–14.19 tok/s decode (6.1x–6.8x faster than Node WASM) with 100% exact Japanese output; Node CPU recurrent edit auto-restores `__sys_root` cutting prefill 9.2x (`24.1s -> 2.63s`); Edge WebGPU `prior`: decode `2.77–2.93 tok/s`, cache hit `93.9%` |
| `Inkling-2-Mini-Unlock-UD-Q4_K_XL.gguf` | `inkling2` | 16.81 GB, 24 physical layers x 3 loop passes (48 slots), AttnRes + ShortConv + SiTU MoE | `NVFP4` + `Q4_K_XL` | Node CPU, WebGPU | Verified end-to-end Looped Transformer + `NVFP4` (dtype 40) execution |
| `Inkling-2-Mini-Unlock-UD-Q2_K_XL.gguf`, `UD-Q3_K_XL.gguf`, `UD-Q8_K_XL.gguf` | `inkling2` (`INK2LAT2` / `CISA`) | 734 tensors across `IQ1_S`, `IQ2_*`, `IQ3_*`, `MXFP4`, `NVFP4` (with general companion `.scale`/`.input_scale`), `BF16`; `INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor` (256-route bitmask grouping) | `UD-Q2_K_XL`, `UD-Q3_K_XL`, `UD-Q8_K_XL` | Header, kernel & Pure-Rust `INK2LAT2`/`CISA` verification | Live GGUF header verification passed (`parseStream: true`, 734/734 tensors executable across CPU and WebGPU), plus verified `INK2LAT2`/`CISA` Joint KV Latent Attention, `I2O2Predictor`, and 256-route `Ink2RoutingConveyor` |

### PrismML Ternary-Bonsai

| Model File | Architecture | Scale / Details | Quantization | Verified Backends | Notes and Observed Results |
| --- | --- | --- | --- | --- | --- |
| `Ternary-Bonsai-2.5-27B-Uncensored-PTQ1_0.gguf` | `qwen35` | 27B (5.58–5.99 GB), 64L (48 DeltaNet + 16 interleaved Q-Gate GQA), Sylvester-Walsh-Hadamard `bs=1024` + `gdn_v_grouped` + `inverse_emb` | `PTQ1_0` (dtype 143) | Node CPU (eager + 3-tier lazy), Edge WebGPU Resident, Pure-Rust Native CPU (`v2.0.0`) | JS CPU/WebGPU: full 64-layer GPU-resident on Edge WebGPU (6.7s load, 99% GPU util, 6.0 GB VRAM, 14 MB JS heap, 10.25 tok/s warm prefill / 8.93 tok/s warm decode); Pure-Rust Native CPU: 298.2 ms mmap load, 5.68 GB RSS, exact coherent output (`The capital of Japan is Tokyo.`) |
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

## 4. Additional Architectures & Backends Verified via Automated Test Suites (`npm test` / `npm run test:diff` / `cargo test`)

In addition to the real-world models above, all `129` automated JS test suites (`npm test`, including `126` static exports / `85` lazy WGSL pipelines, `nanojsllm.js` vs `src/*.js` sync check, and MCP tests), 3-layer Cross-Runtime Golden Logits Differential (`npm run test:diff`: `js_vs_rust=3.13e-6`, `js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`, plus `WorkerSandbox` infinite-loop termination in `148 ms`), `113` Pure-Rust `shell` tests (`cargo test`: `101` lib + `11` bin + `1` doc, `0` warnings under `RUSTFLAGS="-D warnings"` on Windows & Linux `rustc`), and `13` `#![no_std]` bare-metal UEFI tests (`cargo test --manifest-path uefi/Cargo.toml`, `21` dtypes, `0` warnings) verify end-to-end numerical correctness across synthetic & live hardware runs covering:

- Live RTX 4070 SUPER SM 8.9 CUDA PTX 7.0 SM86+ INT8 Tensor Core (`mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`), Marlin `cp.async` + `lop3.b32` `Q4_0 -> FP16` Tensor Core MMA (`gemm_q4_0_marlin_mma_m16n8k16`), `BasinKV` 4.5-bit `NVFP4` lazy KV slabs (`write_kv_nvfp4`, `flash_gqa_decode_nvfp4`) + 64-token `SPHERE_INT4` cold block indexing, async `copy_stream` DMA prefetching, split Permanent + Dynamic 8-Class `CRF-LRU` MoE bank + Cross-Layer `Q4O3` / Online Co-activation Routing Oracle, multi-query causal `flash_gqa_prefill_f16`, and CUDA Graph capture/replay
- Live RTX 4070 SUPER Vulkan 1.4 programmatic SPIR-V 1.3 Subgroup (`OpGroupNonUniformFAdd`) resident `F32` / `Q4_0` / `Q8_0` / `Q4_K` pipelines (with C-ABI `VkPhysicalDeviceLimitsPrefix` & `VkPhysicalDeviceSubgroupProperties` verification) + Apple Metal MSL dynamic-SIMD quantized kernel tests
- Bare-Metal UEFI `21` native `#![no_std]` GGUF dtypes, `M=8` cache-tiled AVX2+FMA Batched GEMM prefill, zero-alloc `Ring0ToolGrammar` FSM logit masking, RLE 16x16 CJK `font.bin` atlas, multi-shard GGUF loading (`BareModel::from_shards`), `IntelGenXeBatchEncoder` PRM DW0..DW14 command encoding, and `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, 0 OS imports) + `nanojsllm-uefi.img` (`34.04 MB` GPT+FAT32 SHA-256) readback verification
- Frontier primitives & speculative decoding verification: native `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram Hash, `prism.hadamard` v2), Muse-Glimmer ATEM (`--reasoning off` / `reasoning_effort` / `enable_thinking` + UTF-8-safe `ReasoningBudgetGuard` + deadlock-free `CompositeConstraint`), `INK2LAT2`/`CISA` Joint KV Latent Attention (`I2O2Predictor` + `Ink2RoutingConveyor` 256-route bitmask grouping), and Speculative Decoding (per-slot isolated `NgramModPool`, 4-way `NgramMapK4V`, `CodePhaseGate`, `DFlash-2`, `DSparkMarkovHead`, `Da2WidthController`/`DaRenewalController`, domain-separated exact `speculative_verify_probabilistic`, `SoloSpecPlan` `3D+2` + Top-2 fallback, `ChainedSpecDrafter`)
- Unseen / future hybrid structural generalization (`alien_chimera_v9` synthetic suite in both Pure-JS and Pure-Rust: LayerNorm + norm bias, linear/FFN/router/head biases, Parallel Attn+FFN, Dual MoE+Dense FFN, per-layer NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vector LayerScale, QuickGELU/ReLU²)
- Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3/3.5/4, Qwen 2/2.5/3, Gemma 2/3, DeepSeek V2/V3/R1 (MLA), GLM-4, Cohere Command-R, LG EXAONE
- BitNet b1.58 (`I2_S`), GPT-2, BERT (`encodeBert`), RWKV, and `llama2.c .bin`
- Single-file `.photon` (`PHOTON1\n` v1) hierarchical containers and multi-shard `-NNNNN-of-NNNNN.gguf` virtual-guard streaming
- All `39` GGUF quantization formats including `Q1_0` (dtype 41, 1-bit block-64), `Q2_0` (dtype 42, 2-bit block-64), `F8_E4M3` (dtype 43, branchless F16 unpack), `FQ4_G256` (dtype 44, asymmetric 4-bit block-256), and general `NVFP4` (dtype 40) companion `.scale`/`.input_scale` (scalar, per-row, per-expert, 2D per-expert-per-row) across Rust AVX2/VNNI/CUDA PTX, UEFI `#![no_std]` (`21` dtypes), and Pure-JS (CPU, inline WASM SIMD128, `WorkerPool`, WebGPU)
