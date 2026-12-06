<p align="center"><img src="assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM v1.0.0 Release Notes

Author: `kk9287lo` (a.k.a. `Phoenix_APT`)  
License: MPL-2.0

## Highlights

- Pure JavaScript single-file runtime (`nanojsllm.js`) and modular subpath exports (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`) with zero runtime dependencies.
- 19 native quantization formats including `F32`, `F16`, `BF16`, `I8`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`–`Q8_K`, `IQ4_NL`, `IQ4_XS`, `I2_S`, and PrismML `PTQ1_0` (with zero-allocation FWHT).
- Broad model coverage: Llama 2/3/4, Mistral/Mixtral, Phi-3, Qwen 2/2.5/3/3.5 (Gated DeltaNet), Gemma 2/3/4, LFM2/2.5/3 (`lfm3vl` Vision), Granite 3/4/5 (Mamba-2), PrismML `Ternary-Bonsai`, BitNet b1.58, GPT-2, BERT, RWKV, and `llama2.c .bin`.
- Tiled monomorphic CPU matvec kernels (`_mvF32`, `_mvQ4`, `_mvQ8`, `_mvPTQ1`), unrolled RMSNorm, and branchless greedy token selection reaching up to 497 tok/s prefill and 444 tok/s decode on `js-nano.q4_0.gguf` (`goldenMaxErr = 0`).
- Transformers.js-compatible `pipeline()` (including grounded QA), OpenAI-compatible `createEngine`, and vectorized `createMicroGPT()` with flat Wengert-tape `Value` autograd.
- Single-pass model editor (`openEditor`) with memory/IndexedDB backup, exact weight-preserving sharded editing, Linear/SLERP/TIES/DARE merge, and portable LoRA adapters.
- Live Media (`createLiveMedia`: voice input, WAV recording with VAD, TTS, webcam) and Model Council (`createModelCouncil` with anti-hallucination verification).
- Hardened security: `.pt`/`.pkl` rejection, AES-256-GCM encryption, `createInjectionBarrier`, `createPrivacyFirewall`, hardened `nanojsllm serve`, and strict SSRF checks.
- 30-language Web UI (`index.html`, `editor.html`, `multi.html`, `embed.html`) and 84 automated test suites (`npm test`).

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Provenance (`PROVENANCE.json`)

- Format: `nanojsllm-provenance-v1`
- Author: `kk9287lo` (a.k.a. `Phoenix_APT`)
- Build ID: `4a2c350a3fb19f0fa6a7e2fd3a900049`
- Ed25519 Public Key: `d4f8e4b962889d22dcdbb6db6f6f64f0ce6917a516af482880a22356a97b68a8`

```bash
npm run verify:watermark
```
