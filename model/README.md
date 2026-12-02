# js-nano — Bundled NanoJSLLM Model Card / 同梱モデル説明書

`js-nano` is a compact (~5.64M-parameter) bilingual (Japanese & English) LLaMA-style Transformer model bundled with NanoJSLLM. Trained with Q4_0 / Q8_0 Quantization-Aware Training (QAT), the 3.05 MB 4-bit build runs offline in pure JavaScript with zero external dependencies.

`js-nano` は、NanoJSLLM に同梱されている超軽量・日英バイリンガル対応の LLaMA 系ローカル言語モデル（約 564 万パラメータ）です。Q4_0 / Q8_0 量子化考慮学習（QAT）により、最小 3.05 MB の 4-bit 版でも文字化けせず高速かつ安定して動作します。

## Included Files / 同梱ファイル

| File | Format / Quant | Size | Typical Node.js CPU Speed | Notes |
|---|---|---|---|---|
| [`js-nano.q4_0.gguf`](js-nano.q4_0.gguf) | GGUF v3 (`Q4_0` 2D / `F32` 1D) | ~3.05 MB | ~14 ms load / ~445 tok/s decode (~505 tok/s prefill) | Recommended default (smallest & fastest, QAT-tuned) |
| [`js-nano.q8_0.gguf`](js-nano.q8_0.gguf) | GGUF v3 (`Q8_0` 2D / `F32` 1D) | ~5.74 MB | ~265 tok/s decode | Near-FP32 reference precision |
| [`js-nano.safetensors`](js-nano.safetensors) | Safetensors (`I8` + `F16 .scale`) | ~5.75 MB | ~6 ms load / ~284 tok/s decode | Bit-compatible with `js-nano.q8_0.gguf` |
| [`ref.json`](ref.json) | JSON | ~198 KB | — | Golden reference logits (`logits8`, `logits4`) for regression tests |

## Architecture / モデル仕様

- Parameters: `5,639,424` (~5.64M)
- Layout: `L = 6` layers, `D = 256` hidden size, `FF = 896` SwiGLU FFN
- Attention: Grouped-Query Attention (GQA 4:1 — `H = 8` query heads, `H_kv = 2` KV heads, `head_dim = 32`)
- Normalization & Position: Pre-RMSNorm (`eps = 1e-5`), Interleaved RoPE (`theta = 10000`), `ctx = 512`
- Tokenizer: Byte-level BPE (`V = 2,048` = 16 special tokens + 256 bytes + 1,776 merges)
- Tied Embeddings: `token_embd.weight` shared with output projection

## What js-nano Can Do / できること

1. Multi-OS CLI Commands (JP & EN)
   - Windows (`netstat`, PowerShell `Get-NetTCPConnection`, `Get-PSDrive`, `taskkill`, `winget`, `wsl`)
   - Linux (`ss`, `df`, `du`, `free`, `ps`, `kill`, `ufw`, `systemctl`, `journalctl`, `grep`, `tar`, `chmod`, `apt`)
   - macOS (`lsof`, `brew`, `ipconfig getifaddr`)
   - Android (`adb devices`, `adb logcat`, `adb install`) & FreeBSD (`zpool`, `zfs`, `pkg`, `sysrc`)
   - Dynamic port copying: generalizes to unseen port numbers (e.g. `Macで7321番ポートを使ってるプロセス知りたい` -> `lsof -i :7321`).
2. Developer Tools & Snippets
   - `git`, `docker`, `vim`, `tmux`, `kubectl`, `jq`, `curl`, `ssh-keygen`, `cron`, SHA-256 checksums
   - Concise JavaScript / Python / SQL / Regex patterns
3. CS, Security & NanoJSLLM Concepts
   - TCP vs UDP, HTTP status codes, CORS, XSS / SSRF / prototype pollution, Big-O complexity, CPU vs GPU
   - `Q4_0` vs `Q8_0` vs `F16`, Linear vs SLERP merging, RMSNorm / RoPE / GQA / SwiGLU, NanoJSLLM CLI & embed usage
4. Arithmetic & Computing Units
   - 1–2 digit arithmetic (`+`, `-`, `*`, exact `/`), powers of 2 (`2^4`–`2^32`), KB/KiB/MB/GB & hex conversions
5. Multi-Turn KV Reuse, System Prompts & Mesh Roles
   - `ctx = 512` supports multi-turn follow-ups (e.g. Windows -> Linux -> Mac) with KV prefix caching, `role: "system"` language/style instructions, and `createMesh()` (`pipeline`, `debate`, `ensemble`).
6. Honest Offline Guardrail
   - Politely states that live weather, news, stock/crypto prices, and wall-clock time cannot be fetched offline, and suggests local `date` / `Get-Date` or `NanoJSLLM.createMesh()`.

## Limitations / 得意でないこと（制限事項）

- `js-nano` is a 3–6 MB edge/testing model, not a general-purpose large language model.
- Open-ended creative writing, long multi-file code generation, and broad encyclopedic trivia outside its domain are out of scope; for those tasks, connect an external provider via `NanoJSLLM.createMesh()` / `createExternalProvider()`.

## Sample Prompts / プロンプト例

- `Windowsで開いているポートを確認したい`
- `Macで8080番ポートを使用中のプロセスを調べる`
- `dockerのログをリアルタイムで見るには？`
- `JavaScriptで配列を重複削除するには？`
- `15 + 28 は？` / `2の10乗は？`
- `js-nanoとは何ですか？` / `Q4_0とQ8_0の違いは何ですか？`
- `How do I check open ports on Windows?` / `What is TCP?`

## Origin, Training Data & Redistribution / 出典・学習データ・再配布条件

- Base weights / 元の重みの出典: None — trained from scratch by the NanoJSLLM author (`kk9287lo`, a.k.a. `Phoenix_APT`) with a custom 2,048-token byte-level BPE tokenizer. No third-party pretrained weights are derived, fine-tuned, or redistributed.
- Training data / 学習データ: Original bilingual (Japanese & English) synthetic and curated Q&A / CLI reference corpus authored specifically for NanoJSLLM (multi-OS CLI commands, developer tools, CS/security fundamentals, arithmetic/units, NanoJSLLM API usage, and offline guardrail responses). Contains no third-party copyrighted datasets, web scrapes, or personal data.
- Redistribution & commercial use / 再配布・商用利用条件: Released under the Mozilla Public License 2.0 (`MPL-2.0`, same as NanoJSLLM). Commercial and non-commercial use, embedding in proprietary larger works, and redistribution are permitted; modifications to MPL-covered files themselves must remain available under `MPL-2.0` with copyright and license notices retained.
- Provenance / 来歴証明: All 3 model binaries carry 3-layer Ed25519 provenance metadata (`general.provenance.*` in GGUF / `provenance_*` in Safetensors), verifiable offline via `npm run verify:watermark` against [`../PROVENANCE.json`](../PROVENANCE.json).
- License: MPL-2.0 © 2026 `kk9287lo` (`Phoenix_APT`)
