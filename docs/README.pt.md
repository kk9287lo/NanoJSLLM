<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Idiomas: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | Português | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Motor de inferência Transformer estilo LLaMA, parser seguro `.safetensors` / `.gguf`, editor de modelos em uma passada, runtime multimodelo / virtual e malha LLM-para-LLM e IA externa, tudo em JavaScript puro sem dependências.

Roda em qualquer lugar (Navegador, WebWorker, Node.js (CJS / ESM), Bun, Deno e Cloudflare Workers / Edge) sem pacotes externos ([`sbom.cdx.json`](../sbom.cdx.json)) e com aceleração opcional via WebGPU (fallback automático para CPU).

## Principais recursos

- Inferência Transformer em JS puro: Pre-RMSNorm, RoPE, Multi-Head Attention e GQA (`head_count_kv`) com cache KV, SwiGLU FFN, `output.weight` compartilhado ou separado, `rng32` determinístico e amostragem Temperature + Top-K.
- Suporte a quantização: Decodificação nativa para `F32`, `F16`, `BF16`, `I8` (+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K` e `Q6_K`; codificação em 1 passada para `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0`.
- Motor de chat compatível com OpenAI (`createEngine`): `chat.completions.create({ messages, stream, ... })`, reutilização de cache de prefixo KV, cache remoto com Cache API (`fetchModel`) e shader WebGPU sem dependências com fallback para CPU.
- Limites adaptativos ao hardware e perfis Edge (`probe` / `limits` / `edgeProfile`): Mede automaticamente a RAM e a VRAM da GPU (sem teto fixo de 64 MB) e ajusta os limites de arquivo, cabeçalho, tensores e contexto.
- Carregador multimodelo e runtime virtual (`createMultiLoader` / `createVirtualRuntime`): Carregamento simultâneo com remoção LRU estrita por relógio monotônico, paginação virtual sob demanda, cotas de tokens por locatário e `broadcast` multimodelo.
- Malha LLM-para-LLM e IA externa (`createMesh` / `createExternalProvider`): Orquestre vários modelos NanoJSLLM locais com provedores externos (OpenAI / compatíveis, Ollama, Google Gemini, Anthropic Claude ou funções personalizadas) via `pipeline`, `debate`, `ensemble` (com juiz) e `routeSmart` com Circuit Breaker integrado.
- Editor de modelos sem dupla varredura (`openEditor`): Cofre de backup absoluto em memória + IndexedDB (CRC32 / SHA-256 + Desfazer/Refazer), estatísticas e histogramas em 1 passada, poda por magnitude, requantização, remoção de camadas (com reindexação automática), fusão Linear/SLERP e exportação cruzada `.gguf` ↔ `.safetensors` em 1 passada.
- Segurança em profundidade ([`SECURITY.md`](../SECURITY.md)):
  - Rejeita `.pt` (ZIP) e `.pkl` / `.bin` (pickle) antes da leitura.
  - Bloqueia SSRF para metadados em nuvem (`169.254.169.254`, `metadata.google.internal`), IPs privados/loopback, credenciais na URL e esquemas inseguros (`javascript:`, `data:`, `file:`), com limite de bytes em streaming (`reader.cancel()`).
  - Remove sequências de escape ANSI CSI/OSC (`termsafe`) e grava saídas da CLI de forma atômica (`atomicio`).
  - Bloqueia poluição de protótipo, renderiza o DOM via `textContent` com CSP estrita + `no-referrer` e inclui CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json).


<!-- NANOJSLLM_LATEST_START -->
## Novidades (Arquiteturas GGUF, API Transformers.js/MicroGPT, LoRA portátil, Segurança Anti-Sequestro e Mobile)

- Arquiteturas e multimodal: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral (MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5 (Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, visão `mmproj`, áudio WAV/Mel, 28 quantizações, streaming OPFS e `llama2.c` (`parseLlama2C`).
- APIs de alto nível: `pipeline()` compatível com Transformers.js (QA com evidência), `AutoTokenizer`, `AutoModelForCausalLM`, `TextStreamer`, autograd `Value` / `createMicroGPT()` e adaptadores LoRA portáteis (`exportLoRA` / `applyLoRA`).
- Desempenho e segurança: `pick()` zero-alloc, BPE O(N log N), RAG com índice invertido, cache semântico O(1) (`createSemanticCache`), barreira anti-injeção (`createInjectionBarrier`), `nanojsllm serve` reforçado (DNS rebinding, CORS restrito, Bearer tempo constante, bloqueio SSRF/3xx) e `nanojsllm pack`.
- Mobile e persistência de sessão (30 idiomas): detecção Celular/Tablet/PC com orientação Auto/ON/OFF (`NanoLayout`), persistência de sessão selecionável (`NanoSession`) e 116 suítes de testes.
<!-- NANOJSLLM_LATEST_END -->
## Início rápido

### Chat compatível com OpenAI (Node.js / Navegador / Edge)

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

### Malha LLM-para-LLM e IA externa

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // ou 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// Pipeline em cadeia: rascunho local -> revisão externa
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// Failover inteligente: prioriza o local, recorre à nuvem se falhar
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

## Páginas Web e kit de incorporação em 1 linha

Todas as páginas web incluem interface em 30 idiomas com detecção automática (`i18n.js`) e arrastar e soltar completo:

- [`index.html`](../index.html): Chat local principal, carregador por URL/arquivo, inspetor de tensores e gerador de código de incorporação.
- [`editor.html`](../editor.html): Editor de modelos com cofre de backup absoluto (memória + IndexedDB), estatísticas em 1 passada, requantização, remoção de camadas, fusão Linear/SLERP e exportação `.gguf` / `.safetensors`.
- [`multi.html`](../multi.html): Carregador multimodelo, bancada virtual, conector de IA externa e executor Broadcast / Pipeline / Debate IA.
- [`embed.html`](../embed.html) e [`embed-kit.js`](../embed-kit.js): Widget compacto incorporável e script em 1 linha.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Exemplo mínimo independente para navegador.

### Incorporação em 1 linha (`embed-kit.js`)

```html
<!-- Widget inline -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- Botão flutuante no canto inferior direito -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## Testes e verificação

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## Proveniência e verificação

Todos os 27 arquivos-fonte/HTML (47 camadas) e 3 modelos incluídos (9 camadas) possuem marcas d'água passivas multicamada em ASCII assinadas com Ed25519 (`PROVENANCE.json`).

- Autores: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## Autores

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Licença

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
