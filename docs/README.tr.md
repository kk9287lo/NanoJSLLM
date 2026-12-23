<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Diller: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | Türkçe | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Sıfır bağımlılıklı saf JavaScript LLM çalışma zamanı, model düzenleyici ve yerel/harici ağ (mesh) — %100 Zero-Node Pure-Rust çoklu GPU motoru (`nanojsllm-shell`) ve işletim sistemsiz `#![no_std]` bare-metal UEFI yapay zeka bilgisayarı (`BOOTX64.EFI`) ile eşleştirilmiştir.

Harici çalışma zamanı paketleri olmadan ([`sbom.cdx.json`](../sbom.cdx.json)) tarayıcılarda, WebWorker'larda, Node.js (CJS/ESM), Bun, Deno ve Cloudflare Workers üzerinde çalışır; ya da Windows, Linux, macOS, Docker ve bare-metal x86_64 UEFI donanım yazılımında 0 Chrome, 0 Node.js ve 0 harici Cargo crate ile tamamen bağımsız olarak çalışır. Pure-JS isteğe bağlı WebGPU hızlandırması (85 tembel derlemeli WGSL işlem hattı), 42 satır içi WASM SIMD128 çekirdeği ve kilitsiz (lock-free) çok çekirdekli `WorkerPool` kullanır; gerektiğinde otomatik olarak döşemeli (tiled) CPU çekirdeklerine sorunsuzca geri döner.

## Yetenekler

| Alan | Ayrıntılar |
| --- | --- |
| Mimariler | Görülmemiş/gelecek Transformer ve Hibrit modeller için mimariden bağımsız yapısal otomatik keşif (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, katman başına NoPE, split 2D/3D MLA, tied K=V, QK/V-Norm, vektör LayerScale, linear/FFN/router/head sapmaları), ayrıca DeepSeek-V4.1 (282.85 GB 7 parçalı MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking`, `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` BPE ön-belirteçleyici, UTF-8 güvenli `ReasoningBudgetGuard` + kilitlenmesiz `CompositeConstraint`, 13.44 GB `GSQ-RCO-IQ3_S` üzerinde `49/52L + Head GPU` Split-Resident modunda `11.22 tok/s` hıza kadar doğrulanmış), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) ve GPU yerleşik `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), yerel `qwen4exp` (Hyper-Connections, QSA `kpool=4`, GDN `sigmoid`, PLE N-Gram), `INK2LAT2`/`CISA` Joint KV Latent Attention + `Ink2RoutingConveyor`, Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4, LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop, Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV için doğrulanmış destek (hem Pure-JS hem Pure-Rust) |
| Nicemleme (39 GGUF biçimi) | `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q1_0`, `Q2_0`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `MXFP4`, `NVFP4` (eşlikçi `.scale`/`.input_scale` desteğiyle), `FQ4_G256`, `Q2_0_g64` ve diğerleri (39 GGUF nicemleme biçimi, 15 kodlanabilir dtype + 9 karma duyarlıklı `QUANT_RECIPES`; UEFI'de `21` `#![no_std]` dtype) |
| Biçimler ve Depolama | `.gguf` (çok parçalı `-NNNNN-of-NNNNN` akış ve OPFS dahil), `.safetensors`, `.photon` v1 hiyerarşik kapsayıcıları, `llama2.c .bin`, Pure-JS ve Pure-Rust GGUF `mmproj` Görüş (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, sıfır crate PNG/BMP/PPM çözücü), WAV/Log-Mel ses |
| Hızlandırma ve KV | Pure-JS: 85 tembel derlemeli WebGPU WGSL işlem hattı, 42 satır içi WASM SIMD128 çekirdeği, kilitsiz `WorkerPool`; Pure-Rust Zero-Crate Çoklu GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, tüm 7 yerel IQ-grid PTX 7.0 çekirdeği `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, 2 satırlı AVX2 `IQ3_XXS`/`IQ4_XS` dahil Kısmi Katmanlı `Split-Resident` Sıfır Senkronizasyonlu GPU + 2-Row AVX2 CPU yük devri `0..split_l` + `Head` GPU, Windows WDDM `ullAvailPageFile` bellek taahhüdü duyarlı VRAM yönetişimi, SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Donanımsal Tensor Core MMA `m16n8k16`, eşzamansız `copy_stream`, ayrık Permanent/Dynamic 8 sınıflı `CRF-LRU` MoE VRAM bankası, Katmanlar Arası `Q4O3` Yönlendirme Kahini, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd; Sıfır-OOM Tembel 512-Token Dilim Büyümeli CPU `KvCache` (GPU yerleşik katmanlarda `0` CPU baytı) + BasinKV 4.5-bit `NVFP4` katmanlı KV önbelleği + `SPHERE_INT4` soğuk blok indeksleme + CUDA `NVFP4` tembel dilimleri (lazy slabs), `f16`/`q8`/`k8v4` KV önbelleği ve `NJKV2` SSD KV anlık görüntüleri |
| Üst Düzey API'ler, Eğitim ve MCP | OpenAI uyumlu `createEngine` ve `--serve` (Continuous Batching `GET /v1/batch/stats`, yerel `tools`/`tool_calls`, duraksamasız 2 sn NVML telemetrisi `/v1/telemetry`, `/betelgeuse/telemetry`, kimlik doğrulamalı `POST /v1/telemetry/profile`; spekülatif çözümleme paketi: yuva başına `NgramModPool`, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` 2 aşamalı evrişim + çift doğrusal seçici + 2304 halka, `DSparkMarkovHead`, `SoloSpec` `3D+2`, `ChainedSpecDrafter` ve kesin olasılıksal doğrulama), MCP 2025-03-26 Sunucu ve İstemci (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), Pure-Rust QLoRA/DoRA eğiticisi (`--train-lora`, AdamW + RSLoRA + LoRA+ + PEFT/GGUF dışa aktarım), Transformers.js `pipeline()`, sıfırdan eğitim (`Value`, `createMicroGPT`) |
| Model Düzenleyici | Tek geçişli ve >2 GB akışlı `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + parçalı) dışa aktarımı, bellek ve IndexedDB yedekleme (CRC32/SHA-256), Geri Al/Yinele, 15-dtype + 9-tarif yeniden nicemleme ve imatrix, katman düzenleme ve `frankenmerge`, Linear/SLERP/TIES/DARE/Model Stock/DELLA birleştirme, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, taşınabilir LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) ve ana ağırlıkları değiştirmeyen Runtime Multi-LoRA/DoRA sıcak yığınlama |
| Çoklu Model ve Canlı Medya | Çevrimdışı Hibrit RAG (BM25 + Dense + RRF + klasör yükleyici), O(1) LRU Anlamsal Önbellek, Spekülatif Çözümleme, Çoklu Model Yükleyici, Uyarlanabilir Kopya Havuzu (Adaptive Replica Pool), Model Konseyi (`createModelCouncil`), ses girişi/WAV kayıt/TTS/web kamerası (`createLiveMedia`) |
| Güvenlik | `.pt` / `.pkl` dosyalarını ayrıştırmadan önce reddeder, AES-256-GCM model şifreleme, 5 katmanlı istem/RAG/araç enjeksiyon bariyeri (`createInjectionBarrier`), realm yalıtımlı `runJsSandboxAsync`, PII güvenlik duvarı (`createPrivacyFirewall`), sembolik bağlantı güvenli kullanıcı bazlı `EndpointRegistryGuard`, 91 hatayı gideren çok geçişli karşıt red-team denetim turu (CUDA aygıt işaretçisi hizalama/NULL korumaları, CPUID maskeli toplu SIMD, `KvCache::copy_prefix_from` bayat KV kırpma ve `mem.grow` boyunca bağımsız JS yığını `f16Tbl` dahil), sertleştirilmiş `nanojsllm serve` / MCP / Pure-Rust çalışma alanı (sembolik bağlantı, ADS ve ayrılmış aygıt engelleme, sınırlı korumalı alan, loopback SSRF/CRLF koruması, yalnızca HTTPS atomik güncellemeler) ve PE32+/GPT/FAT32/SHA-256 UEFI doğrulaması ([`SECURITY.md`](../SECURITY.md)) |

## Hızlı Başlangıç

### Klonladıktan sonra yerel olarak deneyin (`npm install` gerekmez)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Dahili js-nano modeli ile Node.js demosunu çalıştırın
npm run demo

# Veya Web UI için yerel statik sunucu başlatın (http://localhost:8000/index.html adresini açın)
npx http-server . -p 8000
# Alternatif: python -m http.server 8000
# Veya sunucu olmadan doğrudan tarayıcıda NanoJSLLM-all.html dosyasını açın
```

### `pipeline()` (Transformers.js uyumlu)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Enjeksiyon bariyerli OpenAI uyumlu sohbet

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

## Web Arayüzü ve Gömme Kiti

Tüm sayfalar eksiksiz 30 dil yerelleştirmesi (`i18n.js` içinde 449 anahtar x 30 dil, sıfır geri dönüş), bellekten boşaltmasız sayfa canlı tutma (`NanoKeepAlive`), telefon/tablet/masaüstü duyarlı düzen (`NanoLayout`), isteğe bağlı oturum kalıcılığı (`NanoSession`) ve çok parçalı/DFlash/Vision/LoRA sürükle-bırak yükleme içerir.

- [`index.html`](../index.html): Sohbet ve Otonom Kod Ajanı modlarına sahip tam çalışma alanı, canlı telemetri şeridi (tok/s, TPM, ETA, GPU kullanımı, bağlam göstergesi), çok parçalı/DFlash/Vision mmproj yükleyici, klasör RAG, ses/kamera medyası, tensör denetleyici ve gömme kodu oluşturucu.
- [`chat.html`](../chat.html): Kod/Ajan panelleri olmadan sadeleştirilmiş yalnızca sohbet arayüzü (çevrimdışı tek dosya `NanoJSLLM-chat.html` olarak da paketlenir).
- [`editor.html`](../editor.html): Yedekleme, istatistikler, yeniden nicemleme, katman kaldırma, birleştirme ve LoRA/DoRA ince ayar özellikli tek geçişli model düzenleyici.
- [`multi.html`](../multi.html): Çoklu model sanal sayfalama, harici yapay zeka bağlayıcıları, Broadcast / Pipeline / Debate ve Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Kompakt gömülebilir bileşen ve tek satırlık yükleyici betiği.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Minimal bağımsız tarayıcı örneği.

## Tek Dosya veya Modüler İçe Aktarma

Tek dosyalı paketi (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) veya tekil alt yolları (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`) içe aktarın.

```bash
npm run build
```

## Zero-Node Pure-Rust Yerel ve Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Tüm 7 sekmeli masaüstü tarayıcı motorunu, çıkarım CLI'sini, OpenAI sunucusunu, MCP 2025-03-26 sunucusunu, QLoRA/DoRA eğiticisini, yerel RAG/Workspace/Editor/Council ağını ve `#![no_std]` bare-metal UEFI işletim sistemi imaj oluşturucusunu (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, `21` `#![no_std]` dtype, evrensel çok satıcılı bare-metal PCIe GPU motoru, birleşik Klavye `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, Fare/Dokunmatik `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse ve `EFI_USB_IO_PROTOCOL` canlı numaralandırma + önyükleme sonrası USB hot-plug yeniden tarama) 0 Node.js, 0 Chrome ve 0 harici Cargo crate ile çalıştırın (Windows, `node` bulunmayan Linux x86_64 Docker ve canlı çift GPU + xHCI USB/PS2 QEMU/OVMF UEFI donanım yazılımı önyüklemesinde doğrulanmıştır — tam USB/QEMU/Docker önyükleme ve Ring-0 komut kılavuzları için bkz. [`shell/README.md`](../shell/README.md) ve [`uefi/README.tr.md`](uefi/README.tr.md)):

```bash
./nanojsllm-shell                                         # 7 sekmeli 30 dilli Win32 GUI / Unix TUI (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # 7 sekme, 30 dil, chrome_procs=0, node_procs=0 doğrulaması
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Pure-Rust BOOTX64.EFI derlemesi + doğrulanmış GPT/FAT32 ESP imajı (0 Node)
./nanojsllm-shell --rebuild                               # Pure-Rust src/*.js -> nanojsllm.js paketleyicisi (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Testler ve Kıyaslamalar

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 Pure-Rust birim ve dokümantasyon testi (101 lib + 11 bin + 1 doc, RUSTFLAGS="-D warnings" ile 0 uyarı, 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 #![no_std] bare-metal UEFI testi (21 #![no_std] dtype, SIMD/GPU/Input/USB/PS2/motor/sürücü, 0 uyarı)
npm test                                     # 129 JS test paketi + 126 dışa aktarım statik bağlama kontrolü + 85 tembel WGSL işlem hattı + MCP testleri
npm run test:diff                            # 3 katmanlı çalışma zamanları arası Golden Logits fark doğrulaması (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Statik CJS/ESM/alt yol/d.ts/WGSL bağlama kontrolü
npm run eval                                 # İki dilli JP/EN kalite değerlendirmesi
npm run bench                                # Çıkarım hızı ve nicemleme doğruluğu
npm run demo                                 # İsteğe bağlı Node.js demosu
npm run verify:watermark                     # 29 dosya (53 katman) Ed25519 filigran ve köken doğrulaması
```

Dahili modellerde referans CPU iş hacmi (`goldenMaxErr = 0`):

| Model | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Yerel (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms yükleme, 8 MB toplam RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Köken ve Doğrulama

Tüm 29 kaynak/HTML dosyası (53 katman) ve 3 dahili model (9 katman) pasif ASCII Ed25519 filigranı taşır (`PROVENANCE.json`):

- Sürüm: `v2.0.0` (`2026-12-23`, bkz. [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) ve [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Yazar: `kk9287lo` (diğer adıyla `Phoenix_APT`)
- Build ID: `86369598481b55a14c43f55a78fed8cf`
- Ed25519 Açık Anahtarı: `c0310734bb7b1169441626a43ceb17fa219552a24cddc61b559bedad08c3c61f`

## Destek

NanoJSLLM işinize yarıyorsa, Ko-fi üzerinden süregelen geliştirmeyi desteklemeyi düşünebilirsiniz: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Lisans

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
