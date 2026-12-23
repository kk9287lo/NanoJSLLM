# NanoJSLLM-UEFI（零操作系统自适应裸机 AI 计算机）

语言: [English](../../uefi/README.md) | [日本語](README.ja.md) | 简体中文 | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0（`uefi/`）是一个独立的 `#![no_std]` `#![no_main]` 零外部 crate 纯 Rust UEFI PE32+ 应用程序（`BOOTX64.EFI`，Linux `x86_64-unknown-uefi` 为 `700 KB` / Windows PE32+ 为 `901 KB`，`Subsystem=10 EFI_APPLICATION`，0 个操作系统 DLL 导入），可将任意 x86_64 UEFI 电脑或虚拟机瞬间变为本地 AI 计算机——无需 Linux、无需 Windows、无需 libc、无需 Chrome、无需 Node.js。量化覆盖已扩展至 `21` 种裸机 `#![no_std]` dtype（包含 `F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`NVFP4`，以及新增的 `Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43 与 `FQ4_G256` dtype 44，均配备 AVX2/F16C + 标量边界加固且 `d == 0.0` NaN 安全内核），支持 `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE 预分词（`\p{N}{1,3}` 3 位数字切分、`ignore_merges`、`<0xXX>` 字节回退）、Muse-Glimmer ATEM 对话格式化与 SWA／逐层 RoPE（`freq_base_swa`、`no_rope_layer_interval`、`embd_norm`、`attn_gate`、`post_norm_eps`）、`M=8` 分块 Q8xQ8 批处理 GEMM 预填充、绕过 FAT32 4 GiB 限制的多分片 GGUF（`-00001-of-0000N.gguf`）、带 Ring-0 语法状态机（`Ring0ToolGrammar`）的 `/agent` 多步 ReAct 循环、外部 CJK 字库按需延迟加载（`\EFI\nanojsllm\font.bin`）、Intel Gen9-Xe Ring-0 批处理计算以及跨多厂商的通用裸机 PCIe GPU（NVIDIA、AMD、Intel、VirtIO-GPU、QEMU/Bochs、RedHat QXL、VMware SVGA、VirtualBox VMSVGA、Hyper-V、ASPEED、Matrox、摩尔线程、高通、ARM、Apple 及任意 PCIe `0x03`/`0x12` GPU/加速器），并内置统一的裸机键盘（`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`）、鼠标/触摸屏（`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse）、USB（`EFI_USB_IO_PROTOCOL` 实时枚举 + 启动后 USB 热插拔重新扫描）、音频与 GFX 驱动。

## 快速开始：3 种启动方式

### 1. 通过 U 盘在真实 x86_64 电脑上启动

硬件要求：搭载 UEFI 固件（UEFI 2.x 及以上）的 64 位 x86_64 电脑，并在 BIOS/UEFI 设置中关闭安全启动（Secure Boot）。

方式 A — 简易 FAT32 文件复制（最简单，适用于任意现有 FAT32 U 盘）：
1. 将 U 盘格式化为 `FAT32`。
2. 将预构建的 EFI 二进制文件复制到以下准确路径：
   `\EFI\BOOT\BOOTX64.EFI`（来自 `dist/uefi/EFI/BOOT/BOOTX64.EFI`）。
3. 在 U 盘根目录创建 `\models\` 文件夹，并将任意 `.gguf`（单文件或绕过 FAT32 4 GiB 限制的多分片 `-00001-of-0000N.gguf`）或 `.photon` 模型文件放入其中。
4. 可选：复制或编辑 `\EFI\nanojsllm\config.ini` 以自定义默认设置，并可放置 `\EFI\nanojsllm\font.bin` 以启用外部 CJK 字库按需延迟加载。
5. 重启电脑，打开 UEFI 启动菜单（`F12` / `F8` / `Esc` / `Del`），并选择你的 U 盘。

方式 B — 直接写入原始磁盘镜像（`dist/uefi/nanojsllm-uefi.img`）：
- Windows：使用 Rufus（DD 镜像模式）或 balenaEtcher 将 `dist/uefi/nanojsllm-uefi.img` 直接写入 U 盘。
- Linux / macOS：
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- 警告：原始写入会彻底清空目标 U 盘。请务必反复确认目标设备路径。

### 2. QEMU + OVMF 虚拟机（Windows / Linux / macOS）

在启用 AVX2+FMA+F16C 与 SMP 的真实 OVMF UEFI 固件上启动经验证的 `34.04 MB` 预构建 GPT+FAT32 ESP 镜像（`dist/uefi/nanojsllm-uefi.img`）：

```bash
# Linux（Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# 无界面／纯串口模式（无需 GUI 窗口）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker 单命令实时 UEFI 测试（零宿主机配置）

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## 构建与打包自定义模型（100% 零 Node 纯 Rust）

使用 `nanojsllm-shell --build-uefi` 为 `x86_64-unknown-uefi` 目标编译 `BOOTX64.EFI`（Linux `x86_64-unknown-uefi` 为 `700 KB` / Windows PE32+ 为 `901 KB`），校验其 PE32+ 文件头（0 个操作系统导入、有效 `.reloc`），生成经验证的 `34.04 MB` 保护性 MBR + 主／备 GPT + FAT32 ESP 镜像（`nanojsllm-uefi.img`），并流式校验 CRC32、FAT1==FAT2、LFN 与 SHA-256 摘要：

```bash
# 1. 首次安装 UEFI Rust 目标（需要 rustup）
rustup target add x86_64-unknown-uefi

# 2. 构建 BOOTX64.EFI + 可启动 GPT/FAT32 ESP 镜像（若存在 model/js-nano.q4_0.gguf 则默认打包）
./nanojsllm-shell --build-uefi

# 3. 将指定的自定义 GGUF / PHOTON 模型打包进 dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. 不重新编译 BOOTX64.EFI 直接重新打包 ESP 镜像（耗时不到 1 秒）
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. 在 Win32 GUI 应用内，只需在地址栏输入：
#    nano://uefi
```

运行 `13` 项裸机 `#![no_std]` UEFI 单元测试套件（在 Windows 与 Linux `rustc 1.100.1` 的 `RUSTFLAGS="-D warnings"` 下 `0` 警告），覆盖数学运算、`21` 种裸机 `#![no_std]` 量化 dtype（`F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`NVFP4` `.scale`，以及具备 AVX2/F16C + 标量边界加固和 `d == 0.0` NaN 安全内核的 `Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43、`FQ4_G256` dtype 44）、`M=8` 分块 Q8xQ8 批处理 GEMM 预填充、2 行微内核、FlashAttention-2、Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE 一致性、Intel Gen9-Xe Ring-0 批处理计算、自适应 DeviceHub/GFX/Audio 驱动、NVRAM/RAMFS、真实 GGUF 推理，以及三层 Golden Logits 一致性校验（`js_vs_uefi=4.53e-6`，`rust_vs_uefi=2.90e-6`）：

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## 交互式 Ring-0 控制台与斜杠命令

启动后，NanoJSLLM-UEFI 会自动解锁 Ring-0 AVX2+FMA+F16C（`CR0`/`CR4`/`XCR0`），初始化 SMP 多核（`EFI_MP_SERVICES_PROTOCOL`），探测 PCIe/GOP/Audio/Pointer 硬件，加载 `\EFI\nanojsllm\config.ini` 与 UEFI NVRAM，恢复 `\EFI\nanojsllm\ramfs.pak`，并自动从 `\models\` 加载第一个模型（或已保存的 `default_model`）。

直接在 `nano-uefi> ` 提示符后输入任意提示词即可对话，或使用内置 Ring-0 命令：

| 命令 | 说明 |
| --- | --- |
| `/help` | 显示所有 Ring-0 命令 |
| `/sys` | 显示 CPU、Ring-0 AVX2/FMA/F16C 状态、SMP 核心、内存、GOP、音频及配置来源 |
| `/devices`（或 `/pci`） | 枚举完整 PCIe 设备树（所有 GPU 厂商／架构、NVMe、AHCI、HDA、USB、NIC/MAC、VirtIO）与指针设备 |
| `/gpu` / `/gpu status` | 检查所有已检测到的 GPU、PCIe 世代／位宽、6-BAR ACPI 大小、ReBAR、GOP 预留区、已验证显存池与 DMA 统计 |
| `/gpu auto\|vram\|off` | 切换通用 GPU 模式（`auto`：EFI Compute / VRAM+SIMD，`vram`：实时物理 GPU 显存突发 DMA 流式传输，`off`：CPU） |
| `/gpu bench` | 运行实时物理 GPU 显存 PCIe DMA 读写带宽 + 分块 Batch-4 GEMM 基准测试 |
| `/usb` / `/usb status` | 通过 `EFI_USB_IO_PROTOCOL` 枚举所有已连接的 USB 设备（`VID:PID`、USB 1.1/2.0/3.x、HID 键盘／鼠标／数位板、大容量存储、集线器、音频） |
| `/usb rescan` | 重新连接所有 PCIe USB 主机控制器（`xHCI`/`EHCI`/`OHCI`/`UHCI`），无需重启即可热挂载新插入的 FAT32 U 盘与 HID 设备 |
| `/input` / `/input status` | 检查键盘（`InputEx`/修饰键/LED/历史/Tab）、鼠标／触摸（`SimplePointer` + `AbsolutePointer`）、COM1 VT100 RX 与 PS/2 `i8042` 状态 |
| `/input ps2 auto\|direct\|off\|init-mouse` | 控制 Ring-0 `i8042`（`0x60`/`0x64`）PS/2 扫描码集 1 键盘与 3/4 字节 Aux IntelliMouse 硬件回退 |
| `/input serial auto\|on\|off` | 控制直连 Ring-0 COM1 UART（`0x3F8`）UTF-8 / ANSI VT100 输入 |
| `/input leds C N S` | 通过 `SimpleTextInputEx::SetState` 设置物理键盘 CapsLock / NumLock / ScrollLock LED 状态（`0` 或 `1`） |
| `/time` | 读取硬件实时时钟（`UEFI RuntimeServices::GetTime`） |
| `/gfx` / `/gfx modes` | 列出所有可用的 UEFI GOP 显示分辨率与像素格式 |
| `/gfx mode N` | 实时切换显示分辨率至 GOP 模式 `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | 实时切换界面主题（或点击 HUD 工具栏中的 `[Theme]`） |
| `/gfx scale 1\|2` | 切换 1x / 2x HiDPI 点阵字体与 HUD 缩放 |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | 控制 Intel HDA MMIO / PIT PC 扬声器裸机音频 |
| `/models` / `/models rescan` | 列出（或热插拔重新扫描）UEFI FAT32 卷上发现的所有 `.gguf` 与 `.photon` 模型 |
| `/load N` | 将第 `#N` 个模型加载到裸机内存（使用可失败分配的 `BareSession::try_new`） |
| `/kv f32\|q8` | 切换 KV 缓存精度（`f32` 或 8 位 `q8`） |
| `/temp F` / `/max N` | 设置采样温度（`0.0` = 贪婪解码）与最大生成 token 数 |
| `/smp on\|off` | 切换基于 `EFI_MP_SERVICES_PROTOCOL` 的多核 SMP 推理 |
| `/reset` | 清空当前对话的 KV 缓存 |
| `/bench` | 运行裸机 SIMD / 内存微基准测试 |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | 管理内存中的 RAMFS 文件（执行 `/save` 时持久化） |
| `/eval EXPR` / `/run F` | 在 Ring-0 微型虚拟机中执行 NanoScript 表达式或 RAMFS 脚本 |
| `/agent <goal>` | 运行带 Ring-0 语法状态机（`Ring0ToolGrammar`，最多 6 步、持久化 KV、遇到 `]` 立即停止）与 `[TOOL:...]` 硬件／RAMFS 操作的自主多步 ReAct 裸机 LLM 循环 |
| `/config` | 输出当前生效的配置（`INI` 格式与来源） |
| `/save` | 将设置同时持久化到 ESP `\EFI\nanojsllm\config.ini` 与 UEFI NVRAM，并将 RAMFS 保存至 `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | 从 ESP / NVRAM 重新加载设置（应用 `gfx_mode`、主题、缩放、音频与 KV 量化） |
| `/factory-reset` | 清除 ESP 配置与 UEFI NVRAM，并重新应用适配硬件的默认值 |
| `/hotload <path.efi>` | 无需重启直接链式加载另一个 `.efi` 二进制文件 |
| `/mascot`（或 `/bird` / `/logo`） | 显示内置 `32x32` 48 色零分配蓝鸟像素艺术吉祥物卡片（也可点击左上角 HUD 图标触发） |
| `/clear` / `/reboot` / `/shutdown` | 清屏、热重启或通过 `ResetSystem` 执行 ACPI 关机 |

## 持久化配置（`\EFI\nanojsllm\config.ini` 与 UEFI NVRAM）

执行 `/save` 会同时写入 FAT32 ESP 上便于人工编辑的 `\EFI\nanojsllm\config.ini`，以及 UEFI SPI Flash NVRAM 中经 CRC32 校验的二进制记录（`GUID_NANOJSLLM_CONFIG`）。你也可以在启动前于其他操作系统中预先编辑 `\EFI\nanojsllm\config.ini`：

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

## 注意事项与故障排除

- 安全启动（Secure Boot）：未签名的自定义 `BOOTX64.EFI` 二进制文件需要在 UEFI 设置中禁用安全启动（或使用你自己的 MOK / db 密钥自行签名）。
- 双路输出：在带有 GOP 帧缓冲的机器上，输出会同时渲染到屏幕（附带 HUD RAM/KV 状态条）和 COM1 串口（`0x3F8`，115200 8N1），方便无界面调试。
- 大模型与内存：请确保你的物理机或虚拟机拥有足够内存以容纳模型文件及 KV 缓存。若模型在分配 KV 缓存时失败，请在加载前切换为 `/kv q8`。
- FAT32 4 GiB 单文件限制：FAT32 ESP 上的单个文件大小必须严格小于 `4 GiB - 1`（`4,294,967,295` 字节）；更大的模型可通过多分片 GGUF 文件（`-00001-of-0000N.gguf`）无缝绕过该限制。
