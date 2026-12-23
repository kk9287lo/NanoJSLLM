<p align="center"><img src="../assets/logo.png" alt="NanoJSLLM" width="220"></p>

# NanoJSLLM

Γλώσσες: [English](../README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | Ελληνικά | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Περιβάλλον εκτέλεσης LLM, επεξεργαστής μοντέλων και τοπικό/εξωτερικό πλέγμα σε καθαρή JavaScript χωρίς καμία εξάρτηση — σε συνδυασμό με μια 100% Zero-Node Pure-Rust μηχανή πολλαπλών GPU (`nanojsllm-shell`) και έναν υπολογιστή ΤΝ bare-metal UEFI `#![no_std]` χωρίς λειτουργικό σύστημα (`BOOTX64.EFI`).

Εκτελείται σε προγράμματα περιήγησης, WebWorkers, Node.js (CJS/ESM), Bun, Deno και Cloudflare Workers χωρίς εξωτερικά πακέτα χρόνου εκτέλεσης ([`sbom.cdx.json`](../sbom.cdx.json)), ή εντελώς αυτόνομα με 0 Chrome, 0 Node.js και 0 εξωτερικά Cargo crates σε Windows, Linux, macOS, Docker και bare-metal υλικολογισμικό x86_64 UEFI. Η έκδοση Pure-JS χρησιμοποιεί προαιρετική επιτάχυνση WebGPU (85 pipelines WGSL με lazy μεταγλώττιση), 42 ενσωματωμένους πυρήνες WASM SIMD128 και ένα lock-free πολυπύρηνο `WorkerPool`, με αυτόματη και ομαλή εναλλαγή σε tiled πυρήνες CPU.

## Δυνατότητες

| Τομέας | Λεπτομέρειες |
| --- | --- |
| Αρχιτεκτονικές | Δομική αυτόματη ανακάλυψη ανεξάρτητη από αρχιτεκτονική για άγνωστα/μελλοντικά Transformers και υβριδικά μοντέλα (LayerNorm/RMSNorm, Parallel Attn+FFN, Dual MoE+Dense FFN, NoPE ανά επίπεδο, split 2D/3D MLA, tied K=V, QK/V-Norm, διανυσματικό LayerScale, biases σε linear/FFN/router/head), συν επαληθευμένη υποστήριξη για DeepSeek-V4.1 (282.85 GB 7-shard MLA+DSA+Engram+1,024 MoE), NemoChonk-95B (MQA+Delta-Product+512 MoE), Muse-Glimmer-30B ATEM (`--reasoning` / `--reasoning-budget` / `reasoning_effort` / `enable_thinking` + BPE pre-tokenizer `"llama4"`/`"joyai-llm"` `\p{N}{1,3}` + ασφαλές για UTF-8 `ReasoningBudgetGuard` + ελεύθερο από αδιέξοδα `CompositeConstraint`, επαληθευμένο έως `11.22 tok/s` σε λειτουργία Split-Resident `49/52L + Head GPU` στο 13.44 GB `GSQ-RCO-IQ3_S`), NVIDIA Nemotron-3.5 (`nemotron_h_moe`, `Bolt-E4B`, `Lightning-30B`) & GPU-resident `DFlash` / `DFlash-2`, Edama-petit-31B, Loyal-6GB (`qwen35`), Llama 2/3/4, Mistral/Ministral-3/Mixtral, Phi-3/4, Qwen 2/2.5/3/3.5/4 (`qwen4exp`: Hyper-Connections, QSA `kpool=4` Lightning Indexer, πύλη GDN `sigmoid`, PLE N-Gram Hash, `prism.hadamard` v2), LLM-jp 4.1 Thinking, MiniCPM5 MoE, PLaMo-3, Inkling-2/Loop (`INK2LAT2` / `CISA` Joint KV Latent Attention + `I2O2Predictor` + `Ink2RoutingConveyor`), Gemma 2/3/4, DeepSeek V2/V3/R1, LFM2/2.5/3, Granite 3/4/5, PrismML `Ternary-Bonsai` (`PTQ1_0` + FWHT), BitNet b1.58 (`I2_S`), GPT-2, BERT, RWKV (τόσο σε Pure-JS όσο και σε Pure-Rust) |
| Κβαντισμός (39 μορφές GGUF) | 39 μορφές κβαντισμού GGUF συμπεριλαμβανομένων των `F32`, `F16`, `BF16`, `F8_E4M3`, `F8_E5M2`, `I8`, `Q8_0`, `Q8_1`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q1_0`, `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`, `IQ4_NL`, `IQ4_XS`, `IQ3_XXS`, `IQ3_S`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ1_S`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `I2_S`, `PTQ1_0`, `FQ4_G256`, `MXFP4`, `NVFP4` (με συνοδευτικά `.scale`/`.input_scale`) και `Q2_0_g64` (15 κωδικοποιήσιμοι τύποι + 9 συνταγές μικτής ακρίβειας `QUANT_RECIPES`· 21 `#![no_std]` τύποι δεδομένων στο UEFI) |
| Μορφές & Αποθήκευση | `.gguf` (συμπεριλαμβανομένης ροής πολλαπλών τμημάτων `-NNNNN-of-NNNNN` & OPFS), `.safetensors`, ιεραρχικοί περιέκτες `.photon` v1, `llama2.c .bin`, GGUF `mmproj` Vision σε Pure-JS & Pure-Rust (`gemma4uv` / `qwen3vl_merger` / Pixtral / LFM3-VL, αποκωδικοποιητής PNG/BMP/PPM χωρίς crates), ήχος WAV/Log-Mel |
| Επιτάχυνση & KV | Pure-JS: 85 pipelines WebGPU WGSL με lazy μεταγλώττιση, 42 ενσωματωμένοι πυρήνες WASM SIMD128, lock-free `WorkerPool`· Pure-Rust Zero-Crate Multi-GPU: NVIDIA CUDA PTX 7.0 (`dp4a`, και οι 7 εγγενείς πυρήνες IQ-grid CUDA PTX 7.0 `IQ1_S`/`IQ1_M`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`, μερικών επιπέδων `Split-Resident` Zero-Sync GPU + εκφόρτωση CPU AVX2 2 γραμμών `0..split_l` + `Head` GPU συμπεριλαμβανομένων των AVX2 2 γραμμών `IQ3_XXS`/`IQ4_XS`, διαχείριση VRAM με επίγνωση δέσμευσης Windows WDDM `ullAvailPageFile`, CUDA SM86+ INT8 Tensor Core `mma.sync.aligned.m16n8k32`, Hardware Tensor Core MMA `m16n8k16`, ασύγχρονο `copy_stream`, διαχωρισμένη τράπεζα VRAM MoE Permanent/Dynamic 8 κλάσεων `CRF-LRU`, Cross-Layer `Q4O3` Routing Oracle, CUDA Graph Capture), Vulkan 1.1+ SPIR-V 1.3 Compute (AMD/Intel/NVIDIA), Apple Metal MSL (macOS), AVX-512 VNNI / AVX2+FMA+F16C / NEON DotProd· Zero-OOM Lazy CPU `KvCache` με ανάπτυξη κατά πλάκες 512-token (`0` bytes CPU στα επίπεδα που κατοικούν στην GPU) + κλιμακωτή κρυφή μνήμη KV BasinKV 4.5-bit `NVFP4` + ευρετηρίαση ψυχρών μπλοκ `SPHERE_INT4` + lazy slabs CUDA `NVFP4`, καθώς και κρυφή μνήμη KV `f16`/`q8`/`k8v4` και στιγμιότυπα KV σε SSD `NJKV2` |
| APIs Υψηλού Επιπέδου, Εκπαίδευση & MCP | `createEngine` & `--serve` συμβατά με OpenAI (Continuous Batching `GET /v1/batch/stats`, εγγενή `tools`/`tool_calls`, σουίτα υποθετικής αποκωδικοποίησης: `NgramModPool` ανά υποδοχή, `NgramMapK4V`, `CodePhaseGate`, `DFlash-2` με συνέλιξη 2 σταδίων + διγραμμικό επιλογέα + δακτύλιο 2304, `DSparkMarkovHead`, `SoloSpec` (`3D+2`), `ChainedSpecDrafter`, ακριβής πιθανολογική επαλήθευση και Gemma-4 `nextn` MTP), τηλεμετρία NVML 2s χωρίς καθυστέρηση (`/v1/telemetry`, `/betelgeuse/telemetry`, πιστοποιημένο `POST /v1/telemetry/profile`), διακομιστής και πελάτης MCP 2025-03-26 (`--mcp-server`, `POST /mcp`, `nanojsllm mcp-server`, `createMcpClient`), εκπαιδευτής QLoRA/DoRA σε Pure-Rust (`--train-lora`, AdamW + RSLoRA + LoRA+ + εξαγωγή PEFT/GGUF), `pipeline()` συμβατό με Transformers.js, εκπαίδευση από το μηδέν (`Value`, `createMicroGPT`) |
| Επεξεργαστής Μοντέλων | Εξαγωγή `.gguf` / `.safetensors` (`F32`/`F16`/`BF16`/`FP8` + sharded) σε ένα πέρασμα και σε ροή >2 GB, αντίγραφα ασφαλείας σε μνήμη & IndexedDB (CRC32/SHA-256), Αναίρεση/Επανάληψη (Undo/Redo), επανακβαντισμός 15 τύπων + 9 συνταγών & imatrix, επεξεργασία επιπέδων & `frankenmerge`, συγχώνευση Linear/SLERP/TIES/DARE/Model Stock/DELLA, SVD `extractLoRA`, `abliterate`, `inspectLoRA`, `diffModels`, φορητό LoRA/DoRA (`finetuneLoRA`, `exportLoRA`, `applyLoRA`, `mergeLoRAs`, `resizeLoRA`) και δυναμική στοίβαξη Runtime Multi-LoRA/DoRA χωρίς τροποποίηση του βασικού μοντέλου |
| Πολλαπλά Μοντέλα & Ζωντανά Μέσα | Υβριδικό RAG εκτός σύνδεσης (BM25 + Dense + RRF + φόρτωση φακέλων), σημασιολογική κρυφή μνήμη LRU O(1), Speculative Decoding, Multi-Model Loader, Adaptive Replica Pool, Model Council (`createModelCouncil`), φωνητική είσοδος/εγγραφή WAV/TTS/κάμερα (`createLiveMedia`) |
| Ασφάλεια | Απόρριψη `.pt` / `.pkl` πριν την ανάλυση, κρυπτογράφηση μοντέλων AES-256-GCM, φράγμα 5 επιπέδων κατά prompt/RAG/tool injection (`createInjectionBarrier`), απομονωμένο ανά realm `runJsSandboxAsync`, τείχος προστασίας PII (`createPrivacyFirewall`), ασφαλές έναντι symlink ανά χρήστη `EndpointRegistryGuard`, έλεγχος ασφαλείας red-team πολλαπλών περασμάτων 91 σφαλμάτων (συμπεριλαμβανομένων ελέγχων ευθυγράμμισης/NULL δεικτών συσκευής CUDA, batch SIMD με μάσκα CPUID, περικοπής παρωχημένου KV στο `KvCache::copy_prefix_from` και αυτόνομου `f16Tbl` στο JS-heap κατά το `mem.grow`), θωρακισμένος χώρος εργασίας `nanojsllm serve` / MCP / Pure-Rust (αποκλεισμός symlinks, ADS & δεσμευμένων συσκευών, οριοθετημένο sandbox, προστασία loopback SSRF/CRLF, ατομικές ενημερώσεις μόνο μέσω HTTPS) και επαλήθευση UEFI PE32+/GPT/FAT32/SHA-256 ([`SECURITY.md`](../SECURITY.md)) |

## Γρήγορη εκκίνηση

### Τοπική δοκιμή μετά την κλωνοποίηση (δεν απαιτείται `npm install`)

```bash
git clone https://github.com/kk9287lo/NanoJSLLM.git
cd NanoJSLLM

# Εκτέλεση του demo Node.js με το ενσωματωμένο μοντέλο js-nano
npm run demo

# Ή εκκίνηση τοπικού στατικού διακομιστή για το Web UI (άνοιγμα http://localhost:8000/index.html)
npx http-server . -p 8000
# Εναλλακτικά: python -m http.server 8000
# Ή άνοιγμα του NanoJSLLM-all.html απευθείας στο πρόγραμμα περιήγησης χωρίς διακομιστή
```

### `pipeline()` (συμβατό με Transformers.js)

```js
import { pipeline, TextStreamer } from 'nanojsllm';

const gen = await pipeline('text-generation', './model/js-nano.q4_0.gguf', { device: 'cpu' });
const streamer = new TextStreamer(null, { callback_function: (t) => process.stdout.write(t) });
await gen([{ role: 'user', content: '1+1は？' }], { max_new_tokens: 32, streamer });
gen.dispose();
```

### Συνομιλία συμβατή με OpenAI με φράγμα κατά injection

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

## Web UI & Embed Kit

Όλες οι σελίδες περιλαμβάνουν πλήρη τοπικοποίηση σε 30 γλώσσες (449 κλειδιά x 30 γλώσσες στο `i18n.js`, χωρίς fallback), διατήρηση ενεργής σελίδας χωρίς εκφόρτωση (`NanoKeepAlive`), προσαρμοστική διάταξη για κινητό/tablet/υπολογιστή (`NanoLayout`), προαιρετική διατήρηση συνεδρίας (`NanoSession`) και φόρτωση με μεταφορά και απόθεση (drag-and-drop) για multi-shard/DFlash/Vision/LoRA.

- [`index.html`](../index.html): Πλήρης χώρος εργασίας με λειτουργίες Chat & Autonomous Code Agent, ζωντανή μπάρα τηλεμετρίας (tok/s, TPM, ETA, χρήση GPU, δείκτης πλαισίου), φορτωτή multi-shard/DFlash/Vision mmproj, RAG φακέλων, μέσα φωνής/κάμερας, επιθεωρητή τανυστών και γεννήτρια κώδικα ενσωμάτωσης.
- [`chat.html`](../chat.html): Απλοποιημένη διεπαφή αποκλειστικά για συνομιλία χωρίς πίνακες Code/Agent (διατίθεται και ως αυτόνομο αρχείο εκτός σύνδεσης `NanoJSLLM-chat.html`).
- [`editor.html`](../editor.html): Επεξεργαστής μοντέλων ενός περάσματος με αντίγραφα ασφαλείας, στατιστικά, επανακβαντισμό, αφαίρεση επιπέδων, συγχώνευση και βελτιστοποίηση LoRA/DoRA.
- [`multi.html`](../multi.html): Εικονική σελιδοποίηση πολλαπλών μοντέλων, συνδέσεις με εξωτερικές ΤΝ, Broadcast / Pipeline / Debate και Model Council.
- [`embed.html`](../embed.html) / [`embed-kit.js`](../embed-kit.js): Συμπαγές ενσωματώσιμο γραφικό στοιχείο και σενάριο φόρτωσης μίας γραμμής.
- [`examples/browser-demo.html`](../examples/browser-demo.html): Ελάχιστο αυτόνομο παράδειγμα για πρόγραμμα περιήγησης.

## Εισαγωγή μονού αρχείου ή αρθρωτή εισαγωγή

Εισαγάγετε το πακέτο μονού αρχείου (`nanojsllm.js` / `import NanoJSLLM from 'nanojsllm'`) ή μεμονωμένες υποδιαδρομές (`nanojsllm/parser`, `nanojsllm/quant`, `nanojsllm/engine`, `nanojsllm/editor`, `nanojsllm/mesh`).

```bash
npm run build
```

## Εγγενής Zero-Node Pure-Rust & Bare-Metal UEFI (`nanojsllm-shell` / `BOOTX64.EFI`)

Εκτελέστε ολόκληρη την επιτραπέζια μηχανή 7 καρτελών, το CLI συμπερασμού, τον διακομιστή OpenAI, τον διακομιστή MCP 2025-03-26, τον εκπαιδευτή QLoRA/DoRA, το τοπικό πλέγμα RAG/Workspace/Editor/Council και το εργαλείο δημιουργίας εικόνας λειτουργικού συστήματος `#![no_std]` bare-metal UEFI (`BOOTX64.EFI`, `700 KB` Linux / `901 KB` Windows PE32+, 21 `#![no_std]` τύποι δεδομένων, καθολική bare-metal μηχανή PCIe GPU πολλαπλών κατασκευαστών, ενοποιημένο πληκτρολόγιο `SimpleTextInputEx`+COM1 VT100+PS/2 `i8042`, ποντίκι/αφή `SimplePointer`+`AbsolutePointer`+PS/2 IntelliMouse και ζωντανή απαρίθμηση `EFI_USB_IO_PROTOCOL` + επανασάρωση USB hot-plug μετά την εκκίνηση) με 0 Node.js, 0 Chrome και 0 εξωτερικά Cargo crates (επαληθευμένο σε Windows, Linux x86_64 Docker χωρίς εγκατεστημένο `node` και ζωντανή εκκίνηση υλικολογισμικού dual-GPU + xHCI USB/PS2 QEMU/OVMF UEFI — δείτε [`shell/README.md`](../shell/README.md) και [`uefi/README.el.md`](uefi/README.el.md) για πλήρεις οδηγούς εκκίνησης USB/QEMU/Docker και εντολών Ring-0):

```bash
./nanojsllm-shell                                         # Win32 GUI / Unix TUI 7 καρτελών και 30 γλωσσών (0 Chrome, 0 Node)
./nanojsllm-shell --smoke-test                            # Επαλήθευση 7 καρτελών, 30 γλωσσών, chrome_procs=0, node_procs=0
./nanojsllm-shell --native-run model/js-nano.q4_0.gguf "Hello" --max 32
./nanojsllm-shell --build-uefi                            # Μεταγλώττιση Pure-Rust BOOTX64.EFI + επαληθευμένη εικόνα GPT/FAT32 ESP (0 Node)
./nanojsllm-shell --rebuild                               # Bundler Pure-Rust src/*.js -> nanojsllm.js (0 Node)
./nanojsllm-shell --serve model/js-nano.q4_0.gguf --port 11435
./nanojsllm-shell --mcp-server model/js-nano.q4_0.gguf
```

## Δοκιμές & Μετρήσεις Επίδοσης

```bash
cargo test --manifest-path shell/Cargo.toml  # 113 δοκιμές Pure-Rust (101 lib + 11 bin + 1 doc, 0 προειδοποιήσεις με RUSTFLAGS="-D warnings", 0 Node)
cargo test --manifest-path uefi/Cargo.toml   # 13 δοκιμές #![no_std] bare-metal UEFI (21 #![no_std] τύποι δεδομένων, 0 προειδοποιήσεις)
npm test                                     # 129 σουίτες δοκιμών JS + 126 στατικές εξαγωγές + 85 lazy WGSL pipelines + δοκιμές MCP
npm run test:diff                            # Διαφορικός έλεγχος Golden Logits 3 επιπέδων μεταξύ runtimes (js_vs_rust=3.13e-6, js_vs_uefi=4.53e-6, rust_vs_uefi=2.90e-6)
npm run verify:bindings                      # Στατικός έλεγχος δεσμεύσεων CJS/ESM/subpath/d.ts/WGSL
npm run eval                                 # Δίγλωσση αξιολόγηση ποιότητας JP/EN
npm run bench                                # Ταχύτητα συμπερασμού & ακρίβεια κβαντισμού
npm run demo                                 # Προαιρετικό demo Node.js
npm run verify:watermark                     # Επαλήθευση υδατογραφήματος Ed25519 για 29 αρχεία (53 επίπεδα)
```

Αναφορά απόδοσης CPU στα ενσωματωμένα μοντέλα (`goldenMaxErr = 0`):

| Μοντέλο | JS CPU Prefill / Decode (`npm run bench`) | Pure-Rust Native (`--native-run`, 0 Node) | Bare-Metal UEFI (`BOOTX64.EFI`, OVMF) |
| --- | ---: | ---: | ---: |
| `js-nano.q4_0.gguf` | 497.7 / 444.6 tok/s | 3,821.7 tok/s (Win) / 3,122.7 tok/s (Linux Docker, 10.1 MB RSS) | 293.3 ms φόρτωση, 8 MB συνολική RAM (0 OS) |
| `js-nano.safetensors` | 308.3 / 278.9 tok/s | — | — |
| `js-nano.q8_0.gguf` | 280.9 / 265.8 tok/s | — | — |

## Προέλευση

Και τα 29 αρχεία πηγαίου κώδικα/HTML (53 επίπεδα) καθώς και τα 3 ενσωματωμένα μοντέλα (9 επίπεδα) φέρουν παθητικά υδατογραφήματα ASCII Ed25519 (`PROVENANCE.json`):

- Έκδοση: `v2.0.0` (`2026-12-23`, δείτε [`RELEASE_NOTES.md`](../RELEASE_NOTES.md), [`CHANGELOG.md`](../CHANGELOG.md) και [`VERIFIED_MODELS.md`](../VERIFIED_MODELS.md))
- Δημιουργός: `kk9287lo` (γνωστός και ως `Phoenix_APT`)
- Build ID: `d83b45e1ef1eca22faf979f59a077805`
- Δημόσιο κλειδί Ed25519: `0b4e7ca4873e22c3412e92d2cbb17ad16b5ce6459264b8c63a8d78b4722f6a00`

## Υποστήριξη

Εάν το NanoJSLLM σας είναι χρήσιμο, μπορείτε να υποστηρίξετε τη συνεχή ανάπτυξή του στο Ko-fi: [https://ko-fi.com/phoenix_apt](https://ko-fi.com/phoenix_apt)

## Άδεια χρήσης

MPL-2.0 Copyright 2026 kk9287lo (Phoenix_APT)
