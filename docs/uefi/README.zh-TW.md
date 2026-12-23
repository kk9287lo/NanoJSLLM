# NanoJSLLM-UEFI（零作業系統自適應裸機 AI 電腦）

語言: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | 繁體中文 | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0（`uefi/`）是一個獨立的 `#![no_std]` `#![no_main]` 零外部 crate 純 Rust UEFI PE32+ 應用程式（`BOOTX64.EFI`，Linux `x86_64-unknown-uefi` 為 `700 KB` / Windows PE32+ 為 `901 KB`，`Subsystem=10 EFI_APPLICATION`，0 個作業系統 DLL 匯入），能將任何 x86_64 UEFI 電腦或虛擬機瞬間變成即時本機 AI 電腦——零 Linux、零 Windows、零 libc、零 Chrome、零 Node.js。量化支援已擴展至 `21` 種裸機 `#![no_std]` dtype（包含 `F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`NVFP4`，以及新增的 `Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43 與 `FQ4_G256` dtype 44，皆配備 AVX2/F16C + 純量邊界強化且 `d == 0.0` NaN 安全核心），並支援 `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE 預分詞（`\p{N}{1,3}` 3 位數切分、`ignore_merges`、`<0xXX>` 位元組回退）、Muse-Glimmer ATEM 對話格式化與 SWA／逐層 RoPE（`freq_base_swa`、`no_rope_layer_interval`、`embd_norm`、`attn_gate`、`post_norm_eps`）、`M=8` 分塊 Q8xQ8 批次 GEMM 預填充、繞過 FAT32 4 GiB 限制的多分片 GGUF（`-00001-of-0000N.gguf`）、搭載 Ring-0 語法狀態機（`Ring0ToolGrammar`）的 `/agent` 多步 ReAct 迴圈、外部 CJK 字型延遲載入（`\EFI\nanojsllm\font.bin`）、Intel Gen9-Xe Ring-0 批次運算，以及跨多廠商的通用裸機 PCIe GPU（NVIDIA、AMD、Intel、VirtIO-GPU、QEMU/Bochs、RedHat QXL、VMware SVGA、VirtualBox VMSVGA、Hyper-V、ASPEED、Matrox、Moore Threads、Qualcomm、ARM、Apple 及任何 PCIe `0x03`/`0x12` GPU／加速器）與統一的裸機鍵盤（`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`）、滑鼠／觸控螢幕（`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse）、USB（`EFI_USB_IO_PROTOCOL` 即時列舉 + 開機後 USB 熱插拔重新掃描）、音訊與 GFX 驅動程式。

## 快速開始：3 種開機方式

### 1. 透過 USB 隨身碟於真實 x86_64 電腦開機

系統需求：具備 UEFI 韌體（UEFI 2.x 以上）的 64 位元 x86_64 電腦，並於 BIOS/UEFI 設定中關閉安全開機（Secure Boot）。

方式 A — 簡易 FAT32 檔案複製（最簡單，適用於任何現有的 FAT32 USB 隨身碟）：
1. 將 USB 隨身碟格式化為 `FAT32`。
2. 將預先建置的 EFI 執行檔複製到以下精確路徑：
   `\EFI\BOOT\BOOTX64.EFI`（來源為 `dist/uefi/EFI/BOOT/BOOTX64.EFI`）。
3. 在 USB 隨身碟根目錄建立 `\models\` 資料夾，並放入任何 `.gguf`（單檔或繞過 FAT32 4 GiB 限制的多分片 `-00001-of-0000N.gguf`）或 `.photon` 模型檔案。
4. 可選：複製或編輯 `\EFI\nanojsllm\config.ini` 以自訂預設設定，並可放置 `\EFI\nanojsllm\font.bin` 以啟用外部 CJK 字型延遲載入。
5. 重新啟動電腦，開啟 UEFI 開機選單（`F12` / `F8` / `Esc` / `Del`），並選擇您的 USB 隨身碟。

方式 B — 直接寫入原始磁碟映像（`dist/uefi/nanojsllm-uefi.img`）：
- Windows：使用 Rufus（DD 映像模式）或 balenaEtcher，將 `dist/uefi/nanojsllm-uefi.img` 直接寫入 USB 隨身碟。
- Linux / macOS：
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- 警告：原始寫入會徹底清除目標 USB 隨身碟上的所有資料，請務必再次確認目標裝置路徑。

### 2. QEMU + OVMF 虛擬機（Windows / Linux / macOS）

在啟用 AVX2+FMA+F16C 與 SMP 的真實 OVMF UEFI 韌體上啟動經驗證的 `34.04 MB` 預先建置 GPT+FAT32 ESP 映像（`dist/uefi/nanojsllm-uefi.img`）：

```bash
# Linux（Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# 無介面／純序列埠模式（不需 GUI 視窗）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker 單一指令即時 UEFI 測試（零主機環境設定）

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## 建置與封裝自訂模型（100% 零 Node 純 Rust）

使用 `nanojsllm-shell --build-uefi` 為 `x86_64-unknown-uefi` 編譯 `BOOTX64.EFI`（Linux `x86_64-unknown-uefi` 為 `700 KB` / Windows PE32+ 為 `901 KB`），驗證其 PE32+ 標頭（0 個作業系統匯入、有效的 `.reloc`），產生經驗證的 `34.04 MB` 保護性 MBR + 主／備份 GPT + FAT32 ESP 映像（`nanojsllm-uefi.img`），並串流驗證 CRC32、FAT1==FAT2、LFN 與 SHA-256 雜湊摘要：

```bash
# 1. 初次安裝 UEFI Rust 目標（需要 rustup）
rustup target add x86_64-unknown-uefi

# 2. 建置 BOOTX64.EFI + 可開機 GPT/FAT32 ESP 映像（若存在 model/js-nano.q4_0.gguf 則預設封裝）
./nanojsllm-shell --build-uefi

# 3. 將指定的自訂 GGUF / PHOTON 模型封裝進 dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. 不重新編譯 BOOTX64.EFI 直接重新封裝 ESP 映像（不到 1 秒）
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. 在 Win32 GUI 應用程式中，只需在網址列輸入：
#    nano://uefi
```

執行 `13` 項裸機 `#![no_std]` UEFI 單元測試套件（於 Windows 與 Linux `rustc 1.100.1` 的 `RUSTFLAGS="-D warnings"` 下達成 `0` 警告），涵蓋數學運算、`21` 種裸機 `#![no_std]` 量化 dtype（`F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`NVFP4` `.scale`，以及配備 AVX2/F16C + 純量邊界強化與 `d == 0.0` NaN 安全核心的 `Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43、`FQ4_G256` dtype 44）、`M=8` 分塊 Q8xQ8 批次 GEMM 預填充、2 列微核心、FlashAttention-2、Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE 一致性、Intel Gen9-Xe Ring-0 批次運算、自適應 DeviceHub/GFX/Audio 驅動、NVRAM/RAMFS、真實 GGUF 推論，以及三層 Golden Logits 一致性驗證（`js_vs_uefi=4.53e-6`，`rust_vs_uefi=2.90e-6`）：

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## 互動式 Ring-0 主控台與斜線指令

開機後，NanoJSLLM-UEFI 會自動解鎖 Ring-0 AVX2+FMA+F16C（`CR0`/`CR4`/`XCR0`），初始化 SMP 多核心（`EFI_MP_SERVICES_PROTOCOL`），偵測 PCIe/GOP/Audio/Pointer 硬體，載入 `\EFI\nanojsllm\config.ini` 與 UEFI NVRAM，還原 `\EFI\nanojsllm\ramfs.pak`，並從 `\models\` 自動載入第一個模型（或已儲存的 `default_model`）。

直接在 `nano-uefi> ` 提示字元輸入任何提示詞即可對話，或使用內建 Ring-0 指令：

| 指令 | 說明 |
| --- | --- |
| `/help` | 顯示所有 Ring-0 指令 |
| `/sys` | 顯示 CPU、Ring-0 AVX2/FMA/F16C 狀態、SMP 核心、RAM、GOP、音訊與設定來源 |
| `/devices`（或 `/pci`） | 列舉完整 PCIe 樹狀結構（所有 GPU 廠商／架構、NVMe、AHCI、HDA、USB、NIC/MAC、VirtIO）與指標裝置 |
| `/gpu` / `/gpu status` | 檢查所有偵測到的 GPU、PCIe 世代／位寬、6-BAR ACPI 大小、ReBAR、GOP 保留區、已驗證 VRAM 池與 DMA 統計 |
| `/gpu auto\|vram\|off` | 切換通用 GPU 模式（`auto`：EFI Compute / VRAM+SIMD，`vram`：即時實體 GPU VRAM 突發 DMA 串流，`off`：CPU） |
| `/gpu bench` | 執行即時實體 GPU VRAM PCIe DMA 讀寫頻寬 + 分塊 Batch-4 GEMM 基準測試 |
| `/usb` / `/usb status` | 透過 `EFI_USB_IO_PROTOCOL` 列舉所有已連接的 USB 裝置（`VID:PID`、USB 1.1/2.0/3.x、HID 鍵盤／滑鼠／繪圖板、大量儲存裝置、集線器、音訊） |
| `/usb rescan` | 重新連接所有 PCIe USB 主機控制器（`xHCI`/`EHCI`/`OHCI`/`UHCI`），無需重新開機即可熱掛載新插入的 FAT32 USB 隨身碟與 HID 裝置 |
| `/input` / `/input status` | 檢查鍵盤（`InputEx`/修飾鍵/LED/歷史紀錄/Tab）、滑鼠／觸控（`SimplePointer` + `AbsolutePointer`）、COM1 VT100 RX 與 PS/2 `i8042` 狀態 |
| `/input ps2 auto\|direct\|off\|init-mouse` | 控制 Ring-0 `i8042`（`0x60`/`0x64`）PS/2 掃描碼集 1 鍵盤與 3/4 位元組 Aux IntelliMouse 硬體後備方案 |
| `/input serial auto\|on\|off` | 控制直連 Ring-0 COM1 UART（`0x3F8`）UTF-8 / ANSI VT100 輸入 |
| `/input leds C N S` | 透過 `SimpleTextInputEx::SetState` 設定實體鍵盤 CapsLock / NumLock / ScrollLock LED（`0` 或 `1`） |
| `/time` | 讀取硬體即時時鐘（`UEFI RuntimeServices::GetTime`） |
| `/gfx` / `/gfx modes` | 列出所有可用的 UEFI GOP 顯示解析度與像素格式 |
| `/gfx mode N` | 即時切換顯示解析度至 GOP 模式 `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | 即時切換介面主題（或點擊 HUD 工具列中的 `[Theme]`） |
| `/gfx scale 1\|2` | 切換 1x / 2x HiDPI 點陣字型與 HUD 縮放 |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | 控制 Intel HDA MMIO / PIT PC 喇叭裸機音訊 |
| `/models` / `/models rescan` | 列出（或熱插拔重新掃描）UEFI FAT32 磁碟區上偵測到的所有 `.gguf` 與 `.photon` 模型 |
| `/load N` | 將模型 `#N` 載入裸機 RAM（採用可失敗配置的 `BareSession::try_new`） |
| `/kv f32\|q8` | 切換 KV 快取精度（`f32` 或 8 位元 `q8`） |
| `/temp F` / `/max N` | 設定取樣溫度（`0.0` = 貪婪解碼）與最大產生 token 數 |
| `/smp on\|off` | 切換透過 `EFI_MP_SERVICES_PROTOCOL` 執行的多核 SMP 推論 |
| `/reset` | 清除對話的 KV 快取 |
| `/bench` | 執行裸機 SIMD / 記憶體微基準測試 |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | 管理記憶體內的 RAMFS 檔案（執行 `/save` 時持久化） |
| `/eval EXPR` / `/run F` | 在 Ring-0 微型虛擬機中執行 NanoScript 運算式或 RAMFS 指令碼 |
| `/agent <goal>` | 執行搭載 Ring-0 語法狀態機（`Ring0ToolGrammar`，最多 6 步、持久化 KV、遇到 `]` 立即停止）與 `[TOOL:...]` 硬體／RAMFS 動作的自主多步 ReAct 裸機 LLM 迴圈 |
| `/config` | 輸出目前生效的設定（`INI` 格式與來源） |
| `/save` | 將設定同時持久化至 ESP `\EFI\nanojsllm\config.ini` 與 UEFI NVRAM，並將 RAMFS 儲存至 `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | 從 ESP / NVRAM 重新載入設定（套用 `gfx_mode`、主題、縮放、音訊與 KV 量化） |
| `/factory-reset` | 清除 ESP 設定與 UEFI NVRAM，並重新套用依硬體調整的預設值 |
| `/hotload <path.efi>` | 不需重新開機直接鏈式載入另一個 `.efi` 執行檔 |
| `/mascot`（或 `/bird` / `/logo`） | 顯示內建 `32x32` 48 色零配置藍鳥像素藝術吉祥物展示卡（亦可點擊左上角 HUD 圖示開啟） |
| `/clear` / `/reboot` / `/shutdown` | 清除畫面、暖重開機或透過 `ResetSystem` 執行 ACPI 關機 |

## 持久化設定（`\EFI\nanojsllm\config.ini` 與 UEFI NVRAM）

執行 `/save` 會同時寫入位於 FAT32 ESP、可供人工編輯的 `\EFI\nanojsllm\config.ini`，以及 UEFI SPI Flash NVRAM 中經 CRC32 驗證的二進位紀錄（`GUID_NANOJSLLM_CONFIG`）。您也可以在開機前先從其他作業系統編輯 `\EFI\nanojsllm\config.ini`：

```ini
default_model=models\js-nano.q4_0.gguf
kv_quant=q8
ctx_limit=2048
max_tokens=256
temp=0.0
top_k=40
top_p=0.95
repeat_penalty=1.10
theme=obsidian
ui_scale=0
audio_mode=auto
audio_volume=70
boot_chime=1
smp_enabled=1
gpu_mode=auto
```

## 注意事項與疑難排解

- 安全開機（Secure Boot）：未簽章的自訂 `BOOTX64.EFI` 執行檔需要在 UEFI 設定中停用安全開機（或使用您自己的 MOK / db 金鑰自行簽章）。
- 雙重輸出：在具備 GOP 幀緩衝區的機器上，輸出會同時繪製於螢幕（含 HUD RAM/KV 狀態條）與 COM1 序列埠（`0x3F8`，115200 8N1），便於無介面除錯。
- 大型模型與 RAM：請確認您的實體機或虛擬機具備足夠 RAM 以容納模型檔案與 KV 快取。若模型在配置 KV 時失敗，請在載入前先切換至 `/kv q8`。
- FAT32 4 GiB 單檔限制：FAT32 ESP 上的個別檔案大小必須嚴格小於 `4 GiB - 1`（`4,294,967,295` 位元組）；較大的模型可透過多分片 GGUF 檔案（`-00001-of-0000N.gguf`）無縫繞過此限制。
