<p align="center"><img src="assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM v1.2.0 Release Notes

Release Date: 2026-12-09  
Author: `kk9287lo` (a.k.a. `Phoenix_APT`)  
License: MPL-2.0

## Highlights

- Pure JavaScript single-file runtime (`nanojsllm.js`, 113 public API exports) and modular subpath exports (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`) with zero runtime dependencies.
- 28 executable quantization formats (37 defined in `src/quant.js`), including `F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`–`Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0` (with zero-allocation FWHT), `MXFP4`, `NVFP4`, and `Q2_0_g64`.
- Broad architecture coverage: NVIDIA Nemotron-3.5 (`nemotron_h_moe` Mamba-2 + Attention + non-gated ReLU² MoE + shared expert) & DFlash block-diffusion speculative drafter (`dflash`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3, Qwen 2/2.5/3/3.5/4 (`qwen4exp` Hyper-Connections + Gated DeltaNet + QK-Norm), LLM-jp 4.1 Thinking (`qwen3moe` Harmony), Preferred Networks PLaMo-3-Translate (`plamo3`), Thinking Machines Inkling-2/Loop (`inkling2`), Gemma 2/3/4 (SWA/Global + 128-Expert MoE), DeepSeek V2/V3/R1 (MLA), LFM2/2.5/3 (`lfm3vl` Vision), Granite 3/4/5 (Mamba-2), PrismML `Ternary-Bonsai`, BitNet b1.58, GPT-2, BERT, RWKV, and `llama2.c .bin`.
- Triple-backend acceleration: 85 lazy-compiled WebGPU WGSL compute pipelines (optional `subgroups`, 4x4 `Batch-4` & 12 KB SRAM `Batch-16` tiled GEMM, fused Add+RMS, 2-stage SRAM Top-64, GPU-resident MoE, asymmetric `k8v4` KV-cache, and WDDM VRAM spill protection), 42 hand-assembled inline WASM SIMD128 kernels (`64.7 KB` binary with integer `Q8xQ8` dot products, 6 `Batch-4` prefill kernels, and transactional WASM-resident decode), and lock-free `SharedArrayBuffer` multi-core `WorkerPool`.
- Native `.gguf` (including multi-shard `-NNNNN-of-NNNNN` virtual-guard streaming & OPFS), `.safetensors`, `.photon` v1 hierarchical containers, GGUF `mmproj` Vision (Pixtral / Qwen3-VL / LFM3-VL), and WAV/Log-Mel audio.
- Transformers.js-compatible `pipeline()` (including grounded QA), OpenAI-compatible `createEngine` (with `loadDraft`/`proposeDraft`, PHOTON hierarchical KV compaction, turn KV checkpoints, and thinking budget), and vectorized `createMicroGPT()` with flat Wengert-tape `Value` autograd.
- Single-pass model editor (`openEditor`) with memory/IndexedDB backup, exact weight-preserving sharded editing, Linear/SLERP/TIES/DARE merge, imatrix quantization, and portable LoRA/DoRA fine-tuning (`json` / `safetensors` / `gguf`).
- Hardened security: `.pt`/`.pkl` rejection, AES-256-GCM encryption, 5-layer indirect prompt injection defense (`createInjectionBarrier`), realm-isolated `runJsSandboxAsync`, `createPrivacyFirewall`, hardened `nanojsllm serve`, and strict SSRF checks.
- Complete 30-language Web UI (400 keys x 30 languages = 12,000 entries, zero fallback) across `index.html`, `chat.html`, `editor.html`, `multi.html`, `embed.html`, `examples/browser-demo.html`, and single-file offline bundles (`NanoJSLLM-all.html`, `NanoJSLLM-chat.html`, `NanoJSLLM-standalone.html`), verified by 116 automated test suites (`npm test`).

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Provenance (`PROVENANCE.json`)

- Format: `nanojsllm-provenance-v1`
- Author: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

```bash
npm run verify:watermark
```
