# Security Policy

## Built-in Protections

NanoJSLLM parses and runs untrusted local model files across Pure-JS, Pure-Rust (`nanojsllm-shell` / `nanojsllm.dll` / `libnanojsllm.so`), and `#![no_std]` Bare-Metal UEFI (`BOOTX64.EFI`) with zero third-party runtime dependencies:

### Model Parsing & Memory Safety
- No executable containers: Rejects ZIP/PyTorch (`.pt`) and Pickle (`.pkl`, `.bin`) headers before reading payloads.
- Binary bounds & overflow checks: Validates header lengths, tensor counts, dimensions (`ndim`), element counts, checked byte offsets, alignment, and byte-range overlaps across GGUF, Safetensors, and `.photon` v1 containers; `parse()` never throws, and `#![no_std]` UEFI uses fallible `BareSession::try_new` (`try_reserve_exact`) so oversized models fail cleanly instead of halting the machine.
- NaN/Inf resilience: Guards `Q4_0`/`Q8_0` AVX2 dot kernels (`d == 0` check), Q8 KV quantization scales, FlashAttention-2 scores, and sampler parameters against NaN/Inf propagation.

### Network, SSRF & Update Hardening
- Pure-JS SSRF & egress filtering: `fetchModel()` and `createExternalProvider()` block unsafe URL schemes (`javascript:`, `data:`, `file:`, protocol-relative `//`), embedded URL credentials (`user:pass@host`), cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), IPv4-mapped IPv6 (`::ffff:127.0.0.1`, `::ffff:7f00:1`), NAT64/CGNAT, and private/loopback IP ranges by default (`allowLocal: true` opt-in for local Ollama). `fetchModel()` uses `redirect: 'manual'` to re-validate every redirect hop (up to 5 hops) and enforces streaming byte caps (`reader.cancel()`).
- Pure-Rust update & download hardening (`updater.rs`, `nano_bridge.rs`): Enforces `https://` (or strict loopback `localhost` / `127.0.0.1` / `[::1]` without redirect-following for local HTTP), rejects credentials, backslashes, control characters, invalid ports, and Windows reserved device names (`CON`, `PRN`, `AUX`, `NUL`, `COM1..9`, `LPT1..9`), validates downloaded payloads (`validate_payload`), writes via atomic `.part`/`.tmp` renames with generation checks, and supports snapshot rollback.
- Pure-Rust external mesh, HTTP & MCP hardening (`http.rs`, `native_local.rs`, `mcp.rs`, `openai_api.rs`): `--serve` refuses non-loopback bind without `--api-key`; `http.rs` and `openai_api.rs` enforce constant-time bearer auth, cumulative Slowloris header deadlines, connection caps, RFC 9112 `Transfer-Encoding`/`Content-Length` smuggling rejection, and JSON-escaped UI bootstrap values; external TCP HTTP/1.1 calls strictly require loopback endpoints, reject CRLF injection, disable streaming (`"stream":false`), enforce a 4 MiB bounded response cap, validate HTTP 2xx status, and support immediate `AtomicBool` abort cancellation.
- Circuit breaker: External AI providers open a cooldown circuit breaker after consecutive failures so `createMesh.routeSmart()` falls back to healthy local or backup nodes.

### Sandbox, Workspace & AI Safety
- Prompt / RAG / tool injection defense: 5-layer `createInjectionBarrier` and `createPrivacyFirewall` (PII redaction) protect chat, RAG, and tool workflows.
- Forced Worker-isolated JS & Pure-Rust sandboxes: `runJsSandboxAsync` enforces isolated `node:worker_threads` / WebWorker execution with zero outer-realm closures (`vm.createContext(Object.create(null), { codeGeneration: { strings: false, wasm: false }, microtaskMode: 'afterEvaluate' })` + `vm.compileFunction`), captured `JSON.stringify`, frozen `JSON`/prototypes, and hard `worker.terminate()` timeouts (fail-closed without silent main-thread fallback); Pure-Rust `eval_sandbox_native` enforces a 64 KiB source cap, strict parser recursion depth, and per-iteration execution tick limits with zero filesystem or network access.
- Path-safe Workspace & PKZIP32 export (`NativeWorkspace`): Blocks `..` traversal, symlinks (`symlink_metadata`), `canonicalize` escapes, NTFS Alternate Data Streams (`:`), and Windows reserved device filenames, and validates file sizes before reading or archiving.
- Prototype pollution & XSS checks: Rejects `__proto__`, `constructor`, and `prototype` keys in editor metadata/tensor operations; web pages render untrusted strings via `textContent` under CSP and `no-referrer`.
- Terminal escape sanitization & atomic I/O: Strips ANSI CSI/OSC escape sequences from untrusted model output before terminal display and writes converted/quantized models via atomic temp-file rename.

### Bare-Metal UEFI Integrity & Provenance
- Verified PE32+ & GPT/FAT32 ESP images (`uefi_builder.rs`): Every built `BOOTX64.EFI` is verified as x86_64 PE32+ `Subsystem=10 EFI_APPLICATION` with 0 OS DLL imports, valid section bounds, and `.reloc` table; every generated ESP image undergoes streaming readback verification of Protective MBR, Primary+Backup GPT CRC32, FAT1==FAT2, FSInfo, multi-entry LFN checksums/surrogate pairs, `config.ini` newline-injection prevention, and full file SHA-256 digests.
- Ring-0 hardware & live hot-unplug safety (`uefi/src/{gpu_bare,input_bare,hw,main}.rs`): GPU VRAM probing guards `D3hot` power states, non-prefetchable CSR BARs, and all active GOP framebuffers; live USB HID (`SimpleTextInputEx`, `SimplePointer`, `AbsolutePointer`) and FAT32 storage (`SimpleFileSystem`) handles are validated via `HandleProtocol` / `is_sfs_alive` before dereference to prevent use-after-free crashes on hot-unplug; COM1 (`0x3F8`) and PS/2 `i8042` (`0x60`/`0x64`) enforce `0xFF` floating-bus and 16550 scratch-register guards with bounded FIFO drains.
- SBOM & signed provenance: Includes CycloneDX 1.5 `sbom.cdx.json` attesting zero third-party runtime dependencies; release files (29 files, 53 layers) and bundled models (3 models, 9 layers) carry passive Ed25519 watermarks (`PROVENANCE.json`) verifiable offline with `npm run verify:watermark`.

## Reporting a Vulnerability

If you find a security issue, please open a private security advisory on GitHub or contact the maintainer (`kk9287lo`, a.k.a. `Phoenix_APT`) before public disclosure.
