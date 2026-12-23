<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

언어: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 한국어 | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

외부 의존성이 없는 순수 JavaScript LLM 런타임, 모델 에디터, 로컬/외부 메시이며, 100% Zero-Node 순수 Rust 멀티 GPU 엔진(`nanojsllm-shell`) 및 OS 없는 `#![no_std]` 베어메탈 UEFI AI 컴퓨터(`BOOTX64.EFI`)와 함께 제공됩니다.

브라우저, WebWorker, Node.js(CJS/ESM), Bun, Deno, Cloudflare Workers에서 외부 런타임 패키지 없이([`sbom.cdx.json`](../sbom.cdx.json)) 실행되며, Windows, Linux, macOS, Docker, 베어메탈 x86_64 UEFI 펌웨어에서 Chrome 0, Node.js 0, 외부 Cargo 크레이트 0의 완전 독립 실행도 지원합니다. Pure-JS는 선택적 WebGPU 가속(지연 컴파일 WGSL 파이프라인 85개), 인라인 WASM SIMD128 커널 42개, 락 프리 멀티코어 `WorkerPool`을 사용하며, 미지원 환경에서는 타일링 CPU 커널로 자동 폴백합니다.

## 주요 기능

| 영역 | 세부 사항 |
| --- | --- |
| 아키텍처 | 미공개 및 미래 Transformer·하이브리드 모델을 위한 아키텍처 비종속 구조 자동 탐색(LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, 레이어별 NoPE, 분할 2D/3D MLA, 공유 K=V, QK/V-Norm, 벡터 LayerScale, linear/FFN/router/head 바이어스) 및 검증된 지원 모델: DeepSeek-V4.1(282.85 GB 7샤드 MLA+DSA+Engram+1,024 MoE), NemoChonk-95B(MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM(`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE 사전 토크나이저 + UTF-8 안전 `ReasoningBudgetGuard` + 교착 상태 없는 `CompositeConstraint`, 13.44 GB `GSQ-RCO-IQ3_S` 기반 `49/52L + Head GPU` Split-Resident에서 최대 `11.22 tok/s` 검증), 네이티브 `qwen4exp`(Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, NVIDIA Nemotron-3.5(`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) 및 GPU 상주 `DFlash`/`DFlash-2`, Edama-petit-31B, Loyal-6GB(`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai`(`PTQ1_0` + FWHT), BitNet b1.58(`I2_S`), GPT-2, BERT, RWKV (Pure-JS 및 Pure-Rust 모두 지원) |
| 양자화 (GGUF 포맷 39종) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4`(동반 `.scale`/`.input_scale` 지원), `FQ4_G256`, `Q2_0_g64` 등 총 39종 GGUF 양자화 포맷(인코딩 가능 dtype 15종 + 혼합 정밀도 `QUANT_RECIPES` 9종, `#![no_std]` UEFI에서 21종 dtype 지원) |
| 포맷 및 스토리지 | `.gguf`(멀티 샤드 `-NNNNN-of-NNNNN` 스트리밍 및 OPFS 포함), `.safetensors`, `.photon` v1 계층 컨테이너, `llama2.c .bin`, Pure-JS 및 Pure-Rust GGUF `mmproj` 비전(`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, 외부 크레이트 없는 PNG/BMP/PPM 디코더), WAV/Log-Mel 오디오 |
| 가속 및 KV 캐시 | Pure-JS: 지연 컴파일 WebGPU WGSL 파이프라인 85개, 인라인 WASM SIMD128 커널 42개, 락 프리 `WorkerPool`; Pure-Rust 제로 크레이트 멀티 GPU: NVIDIA CUDA PTX 7.0(`dp4a`, 네이티브 IQ 그리드 PTX 7.0 커널 7종 전체 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, 2행 AVX2 `IQ3_XXS`/`IQ4_XS`를 포함한 부분 레이어 `Split-Resident` 제로 동기화 GPU + 2행 AVX2 CPU 오프로드 `0..split_l` + `Head` GPU, Windows WDDM `ullAvailPageFile` 커밋 인식형 VRAM 거버넌스, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, FP16 MMA `m16n8k16`, CUDA Graph Capture), 비동기 `copy_stream`, 분할 Permanent/Dynamic 8-Class `CRF-LRU` MoE VRAM 뱅크, 크로스 레이어 `Q4O3` Routing Oracle, Vulkan 1.1+ SPIR-V 1.3 Compute(AMD/Intel/NVIDIA), Apple Metal MSL(macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; 제로 OOM 지연 512-Token 슬랩 확장형 CPU `KvCache`(GPU 상주 레이어의 CPU 사용량 `0`바이트) + BasinKV 4.5-bit `NVFP4` 계층형 KV 캐시 + `SPHERE_INT4` 콜드 블록 인덱싱 + CUDA `NVFP4` 지연 슬랩, `f16`/`q8`/`k8v4` KV 캐시 및 `NJKV2` SSD KV 스냅샷 |
| 고수준 API, 학습 및 MCP | OpenAI 호환 `createEngine` 및 `--serve`(Continuous Batching `GET /v1/batch/stats`, 네이티브 `tools`/`tool_calls`, 제로 스톨 2초 NVML 텔레메트리 `/v1/telemetry`, `/betelgeuse/telemetry`, 인증된 `POST /v1/telemetry/profile`), 추측적 디코딩 스위트(슬롯별 `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2단계 합성곱 + 이중선형 셀렉터 + 2304 링, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` 및 정밀 확률 검증), MCP 2025-03-26 서버 및 클라이언트(`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA 트레이너(`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF 내보내기), Transformers.js 호환 `pipeline()`, 스크래치 학습(`Value`, `createMicroGPT`) |
| 모델 에디터 | 단일 패스 및 2 GB 초과 스트리밍 `.gguf` / `.safetensors`(`F32`/`F16`/`BF16`/`FP8` + 샤드 분할) 내보내기, 메모리 및 IndexedDB 백업(CRC32/SHA-256), 실행 취소/다시 실행, 15종 dtype + 9종 레시피 재양자화 및 imatrix, 레이어 편집 및 `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA 병합, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, 포터블 LoRA/DoRA(`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) 및 비파괴 런타임 Multi-LoRA/DoRA 핫 스태킹 |
| 멀티 모델 및 라이브 미디어 | 오프라인 하이브리드 RAG(BM25 + Dense + RRF + 폴더 로더), O(1) LRU 시맨틱 캐시, 추측적 디코딩, 멀티 모델 로더, 적응형 레플리카 풀, Model Council(`createModelCouncil`), 음성 입력/WAV 녹음/TTS/웹캠(`createLiveMedia`) |
| 보안 | 파싱 전 `.pt` / `.pkl` 차단, AES-256-GCM 모델 암호화, 5계층 프롬프트/RAG/도구 인젝션 방어막(`createInjectionBarrier`), 렐름 격리 `runJsSandboxAsync`, PII 방화벽(`createPrivacyFirewall`), 심볼릭 링크 안전 사용자별 `EndpointRegistryGuard`, 91개 버그 다중 패스 적대적 레드팀 감사 패스(CUDA 디바이스 포인터 정렬/NULL 가드, CPUID 마스킹 배치 SIMD, `KvCache::copy_prefix_from` 스테일 KV 절단, `mem.grow` 전반에 걸친 독립 JS 힙 `f16Tbl` 포함), 강화된 `nanojsllm serve` / MCP / Pure-Rust 워크스페이스(심볼릭 링크·ADS·예약 장치명 차단, 제한 샌드박스, 루프백 SSRF/CRLF 가드, HTTPS 전용 원자적 업데이트) 및 PE32+/GPT/FAT32/SHA-256 UEFI 검증([`SECURITY.md`](../SECURITY.md)) |

## 빠른 시작

### 클론 후 로컬에서 바로 실행 (`npm install` 불필요)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# 내장 js-nano 모델로 Node.js 데모 실행
npm run demo

# 또는 Web UI용 로컬 정적 서버 실행 (http://localhost:8000/index.html 접속)
npx http-server . -p 8000
# 대안: python -m http.server 8000
# 또는 서버 없이 브라우저에서 NanoJSLLM-all.html 직접 열기
```

### `pipeline()` (Transformers.js 호환)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### 인젝션 방어막이 적용된 OpenAI 호환 채팅

```js
import fs from 'node:fs';
import NanoJSLLM from 'nanojsllm';

const engine = NanoJSLLM.createEngine();
await engine.load(fs.readFileSync('model/js-nano.q4_0.gguf'));
const safeEngine = NanoJSLLM.createInjectionBarrier({ blockOnHighRisk: true }).wrapEngine(engine);

const res = await safeEngine.chat.completions.create({
  messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }],
  max_tokens: 64,
  temperature: 0
});
console.log(res.choices[0].message.content);
```

### CLI (`bin/nanojsllm.mjs`)

```bash
npx nanojsllm probe
npx nanojsllm inspect model/js-nano.q4_0.gguf
npx nanojsllm inspect-lora adapter_model.safetensors
npx nanojsllm chat model/js-nano.q4_0.gguf "Windowsで開いているポートを確認したい" --lora adapter.safetensors:1.0
npx nanojsllm convert model/js-nano.q4_0.gguf out.safetensors
npx nanojsllm requant model/js-nano.q8_0.gguf out.q4km.gguf Q4_K_M
npx nanojsllm merge base.gguf tuned.gguf merged.gguf --mode slerp --alpha 0.5
npx nanojsllm apply-lora base.gguf adapter.safetensors baked.gguf --scale 1.0
npx nanojsllm extract-lora tuned.gguf base.gguf extracted.safetensors --rank 8
npx nanojsllm serve model/js-nano.q4_0.gguf --port 11435 --lora adapter.safetensors --token my-secret --rpm 120
npx nanojsllm mcp-server model/js-nano.q4_0.gguf
npx nanojsllm uefi-image model/js-nano.q4_0.gguf --out dist/uefi/nanojsllm-uefi.img
npx nanojsllm pack model/js-nano.q4_0.gguf offline-ai.html --title "Offline AI"
```

## Web UI 및 임베드 키트

모든 페이지는 완전한 30개 언어 현지화(`i18n.js`의 449개 키 x 30개 언어, 폴백 없음), 언로드 방지 페이지 유지(`NanoKeepAlive`), 스마트폰/태블릿/데스크톱 반응형 레이아웃(`NanoLayout`), 선택적 세션 영속화(`NanoSession`), 멀티 샤드/DFlash/Vision/LoRA 드래그 앤 드롭 로딩을 지원합니다.

- [`index.html`](../index.html): 채팅 및 자율 코드 에이전트 모드, 실시간 텔레메트리 리본(tok/s, TPM, ETA, GPU 사용률, 컨텍스트 게이지), 멀티 샤드/DFlash/Vision mmproj 로더, 폴더 RAG, 음성/카메라 미디어, 텐서 인스펙터, 임베드 코드 생성기를 갖춘 전체 워크스페이스.
- [`chat.html`](../chat.html): 코드/에이전트 패널을 제외한 간결한 채팅 전용 UI(오프라인 단일 파일 `NanoJSLLM-chat.html`로도 번들 제공).
- [`editor.html`](../editor.html): 백업, 통계, 재양자화, 레이어 제거, 병합, LoRA/DoRA 파인튜닝을 지원하는 단일 패스 모델 에디터.
- [`multi.html`](../multi.html): 멀티 모델 가상 페이징, 외부 AI 커넥터, Broadcast / Pipeline / Debate, Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): 컴팩트한 임베드 위젯 및 한 줄 로더 스크립트.
- [`examples/browser-demo.html`](../examples/browser-demo.html): 최소 구성 단독 브라우저 예제.

## 단일 파일 또는 모듈 단위 가져오기

단일 파일 번들(`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) 또는 개별 하위 경로(`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`)를 가져와 사용할 수 있습니다.

```bash
npm run build
```

## Zero-Node 순수 Rust 네이티브 및 베어메탈 UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

7개 탭 데스크톱 브라우저 엔진, 추론 CLI, OpenAI 서버, MCP 2025-03-26 서버, QLoRA/DoRA 트레이너, 로컬 RAG/Workspace/Editor/Council 메시, 그리고 `#![no_std]` 베어메탈 UEFI OS 이미지 빌더(`BOOTX64.EFI`, Linux 700 KB / Windows PE32+ 901 KB, 21종 `#![no_std]` dtype, 범용 멀티벤더 베어메탈 PCIe GPU 엔진, 통합 키보드 `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, 마우스/터치 `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse, 및 `EFI_USB_IO_PROTOCOL` 라이브 열거 + 부팅 후 USB 핫플러그 재스캔) 전체를 Node.js 0, Chrome 0, 외부 Cargo 크레이트 0으로 실행할 수 있습니다(Windows, `node`가 없는 Linux x86_64 Docker, 듀얼 GPU + xHCI USB/PS2 실제 QEMU/OVMF UEFI 펌웨어 부팅에서 검증 완료 — 전체 USB/QEMU/Docker 부팅 및 Ring-0 명령어 가이드는 [`shell/README.md`](../shell/README.md) 및 [`uefi/README.ko.md`](uefi/README.ko.md) 참조):

```bash
./nanojsllm-shell                                         # 7탭 30개 언어 Win32 GUI / Unix TUI (Chrome 0, Node 0)
./nanojsllm-shell --smoke-test                            # 7탭, 30개 언어, chrome_procs=0, node_procs=0 검증
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # 순수 Rust로 BOOTX64.EFI 컴파일 + 검증된 GPT/FAT32 ESP 이미지 생성 (Node 0)
./nanojsllm-shell --rebuild                               # 순수 Rust src/*.js -> nanojsllm.js 번들러 (Node 0)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## 테스트 및 벤치마크

```bash
cargo test --manifest-path shell/Cargo.toml  # 순수 Rust 테스트 113개 (lib 101 + bin 11 + doc 1, RUSTFLAGS="-D warnings" 경고 0, Node 0)
cargo test --manifest-path uefi/Cargo.toml   # #![no_std] 베어메탈 UEFI 테스트 13개 (21종 #![no_std] dtype, ATEM 지원, 경고 0)
npm test                                     # JS 테스트 스위트 129개 + 126개 정적 내보내기 + 85개 지연 WGSL 파이프라인 + MCP 테스트
npm run test:diff                            # 3계층 Golden Logits 크로스 런타임 차분 검증 (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # CJS/ESM/서브패스/d.ts/WGSL 정적 바인딩 검사
npm run eval                                 # 일본어/영어 이중 언어 품질 평가
npm run bench                                # 추론 속도 및 양자화 정확도 벤치마크
npm run demo                                 # 선택적 Node.js 데모
npm run verify:watermark                     # 29개 파일(53개 레이어) Ed25519 워터마크 출처 검증
```

내장 모델 기준 CPU 처리량 참고치(`goldenMaxErr = 0`):

| 모델 | JS CPU Prefill / Decode (`npm run bench`) | 순수 Rust 네이티브 (`--native-run`, Node 0) | 베어메탈 UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 로드 293.3 ms, 총 RAM 8 MB (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## 출처 및 무결성 (Provenance)

전체 29개 소스/HTML 파일(53개 레이어)과 내장 모델 3종(9개 레이어)에 패시브 ASCII Ed25519 워터마크(`PROVENANCE.json`)가 포함되어 있습니다:

- 버전: `v2.0.0` (`2026-12-23`, [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md), [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md) 참조)
- 작성자: `kk9287lo` (별칭 `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 공개 키: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## 후원

NanoJSLLM이 유용하셨다면 Ko-fi를 통해 지속적인 개발을 후원해 주세요: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## 라이선스

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
