<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

언어: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 한국어 | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

외부 의존성 없이 순수 JavaScript로 구현된 LLaMA 스타일 Transformer 추론 엔진, 안전한 `.safetensors` / `.gguf` 파서, 1-패스 모델 에디터, 멀티 모델 / 가상 런타임, 그리고 LLM 간 & 외부 AI 연동 메시입니다.

브라우저, WebWorker, Node.js (CJS / ESM), Bun, Deno, Cloudflare Workers / Edge 등 어디서나 외부 패키지 없이([`sbom.cdx.json`](../sbom.cdx.json)) 실행되며, 선택적 WebGPU 가속(CPU 자동 폴백)을 지원합니다.

## 주요 기능

- 순수 JS Transformer 추론: Pre-RMSNorm, RoPE, Multi-Head Attention 및 GQA(`head_count_kv`) + KV 캐시, SwiGLU FFN, tied/untied `output.weight`, 결정론적 `rng32`, Temperature + Top-K 샘플링.
- 양자화 지원: `F32`, `F16`, `BF16`, `I8`(+ `.scale`), `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K` 네이티브 디코딩 및 `F32` / `F16` / `BF16` / `Q8_0` / `Q4_0` 1-패스 인코딩.
- OpenAI 호환 채팅 엔진 (`createEngine`): `chat.completions.create({ messages, stream, ... })`, KV 프리픽스 캐시 재사용, Cache API 원격 모델 캐싱(`fetchModel`), 의존성 없는 WebGPU 컴퓨트 셰이더(CPU 자동 폴백).
- 하드웨어 인식 한도 및 엣지 프로파일 (`probe` / `limits` / `edgeProfile`): PC RAM과 GPU VRAM을 자동 측정(64 MB 고정 제한 제거)하여 엣지·모바일·데스크톱·워크스테이션 등급별로 파일·헤더·텐서·컨텍스트 예산을 동적 조정.
- 멀티 모델 로더 & 가상 런타임 (`createMultiLoader` / `createVirtualRuntime`): 단조 시계 기반 엄격한 LRU 자동 퇴출, 지연 가상 페이징, 테넌트별 토큰 쿼터, 다중 모델 동시 전송(`broadcast`).
- LLM 간 & 외부 AI 메시 (`createMesh` / `createExternalProvider`): 로컬 NanoJSLLM 모델과 외부 AI(OpenAI / 호환 API, Ollama, Google Gemini, Anthropic Claude, 사용자 정의 함수)를 `pipeline`, `debate`, `ensemble`(심판 포함), `routeSmart` 폴백 체인 및 내장 서킷 브레이커로 오케스트레이션.
- 이중 스캔 없는 모델 에디터 (`openEditor`): 메모리 + IndexedDB 절대 백업 금고(CRC32 / SHA-256 검증 + Undo/Redo), 1-패스 가중치 통계·히스토그램, 크기 기반 프루닝, 재양자화, 레이어 제거(자동 재인덱싱), Linear/SLERP 모델 병합, 1-패스 `.gguf` ↔ `.safetensors` 상호 내보내기.
- 심층 방어 보안 ([`SECURITY.md`](../SECURITY.md)):
  - `.pt`(ZIP) 및 `.pkl` / `.bin`(pickle) 파일을 읽기 전에 차단.
  - 클라우드 메타데이터(`169.254.169.254`, `metadata.google.internal`), 루프백/사설 IP, URL 내장 자격 증명, 위험 스킴(`javascript:`, `data:`, `file:`)으로의 SSRF 차단 및 스트리밍 바이트 상한(`reader.cancel()`) 적용.
  - ANSI CSI/OSC 터미널 이스케이프 시퀀스 제거(`termsafe`) 및 CLI 원자적 파일 쓰기(`atomicio`).
  - 프로토타입 오염 방지, `textContent` 전용 DOM 렌더링 + 엄격한 CSP / `no-referrer`, CycloneDX 1.5 [`sbom.cdx.json`](../sbom.cdx.json) 포함.


<!-- NANOJSLLM_LATEST_START -->
## 최신 기능 (범용 아키텍처, Transformers.js/MicroGPT 호환, LoRA 어댑터 전환, 하이재킹 방지, 모바일/세션 유지)

- 범용 아키텍처 및 멀티모달: NVIDIA Nemotron-3.5 (nemotron_h_moe), DFlash, Qwen4, LLM-jp 4.1, PLaMo-3, Inkling-2, Llama 2/3/4, Mistral/Mixtral(MoE), Phi-3, Qwen 2/2.5/3/3.5, Gemma 2/3/4, LFM2/3, Granite 3/4/5(Mamba-2), BitNet b1.58, GPT-2, BERT, RWKV, GGUF `mmproj` 비전, WAV/Mel 오디오, 28종 양자화, OPFS 스트리밍, `llama2.c` (`parseLlama2C`).
- 고수준 API 및 온디바이스 학습: Transformers.js 호환 `pipeline()`(근거 기반 QA 포함) / `AutoTokenizer` / `AutoModelForCausalLM` / `TextStreamer`, MicroGPT 호환 `Value` 자동미분 및 `createMicroGPT()`, 휴대형 LoRA 어댑터 저장·전환 (`exportLoRA` / `applyLoRA`).
- 성능 및 보안 강화: 제로 할당 `pick()`, O(N log N) BPE 병합, 역인덱스 오프라인 RAG, O(1) 시맨틱 캐시(`createSemanticCache`), 프롬프트/도구 주입 차단(`createInjectionBarrier`), 강화된 `nanojsllm serve`(DNS 리바인딩/CORS/상수시간 Bearer 인증/브루트포스 차단/SSRF·3xx 차단) 및 `nanojsllm pack`.
- 모바일 대응 및 세션 유지(30개 언어): 스마트폰/태블릿/PC 자동 감지 및 세로·가로 자동/ON/OFF(`NanoLayout`), 앱·화면 종료 후에도 복원되는 선택형 세션 유지(`NanoSession`), 총 116개 테스트 스위트 통과.
<!-- NANOJSLLM_LATEST_END -->
## 빠른 시작

### OpenAI 호환 채팅 (Node.js / 브라우저 / Edge)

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

### LLM 간 & 외부 AI 메시

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const localA = NanoJSLLM.createEngine();
await localA.load(fs.readFileSync('model/js-nano.q4_0.gguf'));

const ext = NanoJSLLM.createExternalProvider({
  kind: 'openai', // 또는 'ollama' | 'gemini' | 'anthropic' | 'custom'
  model: 'gpt-4o-mini',
  apiKey: process.env.OPENAI_API_KEY
});

const mesh = NanoJSLLM.createMesh();
mesh.addNode('local', localA, { role: 'drafter' });
mesh.addNode('cloud', ext, { role: 'reviewer' });

// 릴레이 파이프라인: 로컬 초안 -> 외부 AI 검토
const piped = await mesh.pipeline(['local', 'cloud'], 'Explain TCP listening ports');
// 스마트 페일오버: 로컬 우선, 실패 시 클라우드 폴백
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

## 웹 페이지 & 한 줄 임베드 키트

모든 웹 페이지는 30개 언어 자동 감지 UI(`i18n.js`)와 드래그 앤 드롭을 지원합니다:

- [`index.html`](../index.html): 메인 로컬 채팅 플레이그라운드, URL/파일 로더, 텐서 검사기, 임베드 코드 생성기.
- [`editor.html`](../editor.html): 절대 백업 금고(메모리 + IndexedDB), 1-패스 통계, 재양자화, 레이어 제거, Linear/SLERP 병합, 1-패스 `.gguf` / `.safetensors` 내보내기 지원 모델 에디터.
- [`multi.html`](../multi.html): 멀티 모델 로더, 가상 런타임 워크벤치, 외부 AI 커넥터, Broadcast / Pipeline / AI 토론 실행기.
- [`embed.html`](../embed.html) & [`embed-kit.js`](../embed-kit.js): 경량 임베드 위젯 및 한 줄 스크립트.
- [`examples/browser-demo.html`](../examples/browser-demo.html): 최소 독립 브라우저 예제.

### 한 줄 임베드 (`embed-kit.js`)

```html
<!-- 인라인 위젯 -->
<script src="./embed-kit.js"
        data-model="./model/js-nano.q4_0.gguf"
        data-autoload="1"></script>

<!-- 우측 하단 플로팅 버튼 -->
<script src="./embed-kit.js"
        data-mode="floating"
        data-model="./model/js-nano.q4_0.gguf"
        data-theme="dark"
        data-autoload="1"></script>
```

## 테스트 및 검증

```bash
npm run build
npm test
npm run bench
npm run demo
npm run verify:watermark
```

## 출처 증명(프로비넌스) 및 서명 검증

27개 소스/HTML 파일(47계층)과 3개 번들 모델(9계층) 모두 수동적 ASCII 기반 Ed25519 서명 다중 계층 워터마크(`PROVENANCE.json`)를 포함합니다.

- 작성자: `kk9287lo` (a.k.a. `Phoenix_APT`)- Version: 1.2.0 (2026-12-09)\`b0ef5ee1ef1a5d128debdcfbe99a9cd2`
- Ed25519 Public Key: `e21fc5827f0944c243c98c807536b9a8339d27def520419cf92dddde59c357bc`

## 작성자

- kk9287lo
- Phoenix_APT

## Support

Support ongoing development on Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 라이선스

MPL-2.0 © 2026 kk9287lo (Phoenix_APT)
