# Contributing to NanoJSLLM

## Checks

Run these before opening a pull request:

```bash
# Pure-Rust shell & library (113 tests: 101 lib + 11 bin + 1 doc, 0 warnings on Windows & Linux rustc)
RUSTFLAGS="-D warnings" cargo check --all-targets --manifest-path shell/Cargo.toml
cargo test --manifest-path shell/Cargo.toml

# Bare-metal #![no_std] UEFI engine, 21 dtypes, ATEM/llama4 BPE, GPU & Input/USB/PS2 drivers (13 tests, 0 warnings)
cargo test --manifest-path uefi/Cargo.toml

# Pure-Rust Zero-Node UEFI PE32+ (700 KB Linux / 901 KB Windows) & 34.04 MB GPT/FAT32 ESP verification
./nanojsllm-shell --smoke-test
./nanojsllm-shell --build-uefi

# Pure-JS runtime (129 test suites, 126 static exports / 85 lazy WGSL pipelines, MCP tests), 3-layer Golden Logits diff & Ed25519 watermarks (29 files / 53 layers)
npm test
npm run test:diff
npm run verify:watermark
```

If you modify tracked JS/HTML source files and need to rebuild bundles or refresh provenance signatures for a release build:

```bash
./nanojsllm-shell --rebuild   # Pure-Rust Zero-Node src/*.js -> nanojsllm.js
npm run build                 # Optional JS bundler + standalone HTML bundles
npm run stamp:watermark
```

## Guidelines

- Keep `nanojsllm.js`, `i18n.js`, and `embed-kit.js` zero-dependency and compatible with Browser, WebWorker, Node.js, Deno, Bun, and Cloudflare Workers.
- Keep `shell/` and `uefi/` 100% zero external Cargo crates (`[dependencies]` empty) and zero compiler warnings on Windows, Linux, macOS, and `x86_64-unknown-uefi`.
- Keep all native workflows (`nanojsllm-shell`) 100% Zero-Node and Zero-Chrome by default (`chrome_procs=0, node_procs=0`).
- Never use `innerHTML` with untrusted model metadata or tensor names, and validate all file paths, URLs, and binary offsets against traversal, SSRF, and integer overflow.
- Keep Markdown documentation clean and plain (no double-asterisk bold emphasis markers and no emojis).
- Add regression unit tests in `shell/src/`, `uefi/src/`, or `test/nanojsllm.test.js` for every bug fix or new capability.
