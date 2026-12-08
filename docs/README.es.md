<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Idiomas: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | Español | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Motor de inferencia Transformer estilo LLaMA, analizador seguro de `.safetensors` / `.gguf`, editor de modelos de una sola pasada, entorno multimodelo / virtual y malla LLM-a-LLM e IA externa, todo en JavaScript puro sin dependencias.

Funciona en cualquier lugar (Navegador, WebWorker, Node.js (CJS / ESM), Bun, Deno y Cloudflare Workers / Edge) sin paquetes externos ([`sbom.cdx.json`](../sbom.cdx.json)) y con aceleración opcional WebGPU (con respaldo automático en CPU).

## Características principales

- Inferencia Transformer en JS puro: Pre-RMSNorm, RoPE, Multi-Head Attention y GQA (`head_count_kv`) con caché KV, SwiGLU FFN, `output.weight` compartido o independiente, `rng32` determinista y muestreo Temperature + Top-K.
- Soporte de cuantización: Decodificación nativa para `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` y `Q6_K`; codificación en una pasada para `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Motor de chat compatible con OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, reutilización de caché de prefijo KV, caché de modelos remotos con Cache API (`fetchModel`) y shader de cómputo WebGPU sin dependencias con respaldo en CPU.
- Límites adaptativos al hardware y perfiles Edge (`probe` / `limits` / `edgeProfile`): Mide automáticamente la RAM del equipo y la VRAM de la GPU (sin límite fijo de 64 MB) y ajusta los presupuestos de archivo, cabecera, tensores y contexto.
- Cargador multimodelo y runtime virtual (`createMultiLoader` / `createVirtualRuntime`): Carga concurrente con desalojo LRU estricto por reloj monótono, paginación virtual diferida, cuotas de tokens por inquilino y difusión multimodelo (`broadcast`).
- Malla LLM-a-LLM e IA externa (`createMesh` / `createExternalProvider`): Orquesta múltiples modelos NanoJSLLM locales junto con proveedores externos (OpenAI / compatibles, Ollama, Google Gemini, Anthropic Claude o funciones personalizadas) mediante `pipeline`, `debate`, `ensemble` (con juez) y `routeSmart` con Circuit Breaker integrado.
- Editor de modelos sin doble escaneo (`openEditor`): Bóveda de respaldo absoluto en memoria + IndexedDB (CRC32 / SHA-256 + Deshacer/Rehacer), estadísticas e histogramas en una pasada, poda por magnitud, recuantización, eliminación de capas (con reindexado automático), fusión Linear/SLERP y exportación cruzada `.gguf` ↔ `.safetensors` en una pasada.
- Seguridad de defensa en profundidad ([`SECURITY.md`](../SECURITY.md)):
  - Rechaza `.pt` (ZIP) y `.pkl` / `.bin` (pickle) antes de leer.
  - Bloquea SSRF hacia metadatos en la nube (`169.254.169.254`, `metadata.google.internal`), IP privadas/loopback, credenciales en URL y esquemas inseguros (`javascript:`, `data:`, `file:`), con límite de bytes en streaming (`reader.cancel()`).
  - Elimina secuencias de escape ANSI CSI/OSC (`termsafe`) y escribe salidas CLI de forma atómica (`atomicio`).
  - Bloquea la contaminación de prototipos, renderiza el DOM con `textContent` bajo CSP estricta + `no-referrer` e incluye CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Novedades (Arquitecturas GGUF, API Transformers.js/MicroGPT, LoRA portable, Seguridad Anti-Secuestro y Móvil)

- Arquitecturas y multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, visión `mmproj`, audio WAV/Mel, 28 cuantizaciones, streaming OPFS y `llama2.c` (`parseLlama2C`).
- APIs de alto nivel y entrenamiento: `pipeline()` compatible con Transformers.js (con QA basado en evidencia), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, autograd `Value` / `createMicroGPT()` y adaptadores LoRA portables (`exportLoRA` / `applyLoRA`).
- Rendimiento y seguridad anti-secuestro: `pick()` sin asignaciones, BPE O(N log N), RAG con índice invertido, caché semántica O(1) (`createSemanticCache`), barrera anti-inyección (`createInjectionBarrier`), `nanojsllm serve` endurecido (DNS rebinding, CORS estricto, Bearer en tiempo constante, bloqueo SSRF/3xx) y `nanojsllm pack`.
- Diseño móvil y sesión persistente (30 idiomas): detección automática Teléfono/Tablet/PC con orientación Auto/ON/OFF (`NanoLayout`), persistencia de sesión seleccionable (`NanoSession`) y 116 suites de pruebas.
<!-- NANOJSLLM_LATEST_END -->
## Inicio rápido

### Chat compatible con OpenAI (Node.js / Navegador / Edge)

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const engine = NanoJSLLM.createEngine();
await engine.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const res = await engine.chat.completions.create({
  messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }],
  max_tokens: 64,
  temperature: 0
});
console.log(res.choices[0].message.content);
```

### Malla LLM-a-LLM e IA externa

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // o 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline encadenado: borrador local -> revisión externa
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Conmutación inteligente: local primero, respaldo en la nube
const smart = await mesh.routeSmart({ messages: [{ role: 'user', content: 'Hi' }] }, { preferLocal: true });
```

### CLI (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい"
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm quantize model/js-nano.q8_0.gguf out.q4.gguf Q4_0
```

## Páginas web y kit de inserción en 1 línea

Todas las páginas web incluyen interfaz en 30 idiomas con detección automática (`i18n.js`) y soporte completo de arrastrar y soltar:

- [`index.html`](../index.html): Chat local principal, cargador por URL/archivo, inspector de tensores y generador de código incrustable.
- [`editor.html`](../editor.html): Editor de modelos con bóveda de respaldo absoluto (memoria + IndexedDB), estadísticas en una pasada, recuantización, eliminación de capas, fusión Linear/SLERP y exportación `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Cargador multimodelo, banco de trabajo virtual, conector de IA externa y ejecutor Broadcast / Pipeline / Debate IA.
- [`embed.html`](../embed.html) y [`embed-kit.js`](../embed-kit.js): Widget compacto incrustable y script de una línea.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ejemplo mínimo independiente para navegador.

### Inserción en 1 línea (`embed-kit.js`)

```html
<!-- Widget en línea -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Botón flotante inferior derecho -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Pruebas y verificación

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Procedencia y verificación

Los 27 archivos fuente/HTML (47 capas) y los 3 modelos incluidos (9 capas) llevan marcas de agua pasivas de atribución multicapa en ASCII firmadas con Ed25519 (`PROVENANCE.json`).

- Autores: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autores

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licencia

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
