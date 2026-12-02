# Changelog

All notable changes to NanoJSLLM are documented here.

## [1.0.0] - 2026-12-03

### Added
- Zero-dependency pure JS inference runtime (`nanojsllm.js`, `index.mjs`, `index.d.ts`, modular `src/`, and subpath exports `nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).
- `.gguf` (including sharded & streaming/OPFS), `.safetensors`, and `llama2.c .bin` parsers supporting 19 quantization formats (`F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`–`Q8_K`, `IQ4_NL`, `IQ4_XS`, `I2_S`, `PTQ1_0`).
- Architecture support for Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5 (Gated DeltaNet), Gemma 2/3/4, LFM2/2.5/3 (ShortConv + `lfm3vl` Vision), Granite 3/4/5 (Mamba-2), PrismML `Ternary-Bonsai`, BitNet b1.58, GPT-2, BERT, and RWKV.
- Tiled monomorphic CPU kernels (`_mvF32`, `_mvQ4`, `_mvQ8`, `_mvPTQ1`), WebGPU persistent weight caching, KV cache quantization (`f16`/`q8`), constrained JSON decoding, and Logit Lens.
- OpenAI-compatible `createEngine()`, Transformers.js-compatible `pipeline()` (with grounded QA), and vectorized `createMicroGPT()` with flat-tape `Value` autograd.
- Single-pass Model Editor (`openEditor`) with memory/IndexedDB backups, re-quantization, layer editing, Linear/SLERP/TIES/DARE merge, and portable LoRA fine-tuning.
- Multi-model virtual paging (`createMultiLoader`, `createVirtualRuntime`), LLM mesh & Model Council (`createMesh`, `createModelCouncil`), external AI adapters (`createExternalProvider`), and live media helpers (`createLiveMedia`).
- CLI (`bin/nanojsllm.mjs`) with hardened OpenAI-compatible HTTP server (`nanojsllm serve`), single-file offline packer (`nanojsllm pack`), benchmark suite (`npm run bench`), CycloneDX 1.5 SBOM, SSRF/injection/PII defenses, and Ed25519 provenance verification.
- 30-language Web UI (`index.html`, `editor.html`, `multi.html`, `embed.html`, `examples/browser-demo.html`) and 84 automated test suites.
