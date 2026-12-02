# Security Policy

## Built-in Protections

NanoJSLLM parses and runs untrusted local model files without external dependencies:

- No executable containers: Rejects ZIP/PyTorch (`.pt`) and Pickle (`.pkl`, `.bin`) headers before reading payloads.
- Binary bounds checks: Validates header lengths, tensor counts, dimensions, element bounds, alignment, and byte-range overlaps; `parse()` never throws.
- SSRF and egress filtering: `fetchModel()` and `createExternalProvider()` block unsafe URL schemes (`javascript:`, `data:`, `file:`, protocol-relative `//`), embedded URL credentials (`user:pass@host`), cloud metadata endpoints (`169.254.169.254`, `metadata.google.internal`), IPv4-mapped IPv6 (`::ffff:127.0.0.1`, `::ffff:7f00:1`), NAT64/CGNAT, and private/loopback IP ranges by default (`allowLocal: true` opt-in for local Ollama). `fetchModel()` also uses `redirect: 'manual'` to re-validate every redirect hop (up to 5 hops) and enforces streaming byte caps (`reader.cancel()`).
- Circuit breaker: External AI providers open a cooldown circuit breaker after consecutive failures so `createMesh.routeSmart()` falls back to healthy local or backup nodes.
- Terminal escape sanitization and atomic I/O (`bin/nanojsllm.mjs`): Strips ANSI CSI/OSC escape sequences from untrusted model output before terminal display and writes converted/quantized models via atomic temp-file rename.
- SBOM: Includes CycloneDX 1.5 `sbom.cdx.json` attesting zero third-party runtime dependencies.
- Prototype pollution and XSS checks: Rejects `__proto__`, `constructor`, and `prototype` keys in editor metadata/tensor operations; web pages render untrusted strings via `textContent` under CSP and `no-referrer`.
- Signed provenance: Release files and bundled models are signed with Ed25519 (`PROVENANCE.json`) and verifiable offline with `npm run verify:watermark`.

## Reporting a Vulnerability

If you find a security issue, please open a private security advisory on GitHub or contact the maintainer (`kk9287lo`, a.k.a. `Phoenix_APT`) before public disclosure.
