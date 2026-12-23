# NanoJSLLM-UEFI (Zero-OS Self-Adapting Bare-Metal AI Computer)

Languages: English | [日本語](../docs/uefi/README.ja.md) | [简体中文](../docs/uefi/README.zh-CN.md) | [繁體中文](../docs/uefi/README.zh-TW.md) | [한국어](../docs/uefi/README.ko.md) | [Español](../docs/uefi/README.es.md) | [Français](../docs/uefi/README.fr.md) | [Deutsch](../docs/uefi/README.de.md) | [Italiano](../docs/uefi/README.it.md) | [Português](../docs/uefi/README.pt.md) | [Русский](../docs/uefi/README.ru.md) | [العربية](../docs/uefi/README.ar.md) | [हिन्दी](../docs/uefi/README.hi.md) | [Bahasa Indonesia](../docs/uefi/README.id.md) | [Tiếng Việt](../docs/uefi/README.vi.md) | [ไทย](../docs/uefi/README.th.md) | [Türkçe](../docs/uefi/README.tr.md) | [Nederlands](../docs/uefi/README.nl.md) | [Polski](../docs/uefi/README.pl.md) | [Українська](../docs/uefi/README.uk.md) | [Svenska](../docs/uefi/README.sv.md) | [Dansk](../docs/uefi/README.da.md) | [Suomi](../docs/uefi/README.fi.md) | [Norsk](../docs/uefi/README.nb.md) | [Čeština](../docs/uefi/README.cs.md) | [Ελληνικά](../docs/uefi/README.el.md) | [עברית](../docs/uefi/README.he.md) | [فارسی](../docs/uefi/README.fa.md) | [Română](../docs/uefi/README.ro.md) | [Magyar](../docs/uefi/README.hu.md)

NanoJSLLM-UEFI (`uefi/`) is a standalone `#![no_std]` `#![no_main]` zero-crate Pure-Rust UEFI PE32+ application (`BOOTX64.EFI`, `700 KB` on Linux `x86_64-unknown-uefi` / `901 KB` on Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS DLL imports, `34.04 MB` verified GPT+FAT32 ESP image) that turns any x86_64 UEFI PC or VM into an instant local AI computer — with zero Linux, zero Windows, zero libc, zero Chrome, zero Node.js, `21` native `#![no_std]` GGUF quantization dtypes (including `Q1_0` dtype 41 1-bit block-64, `Q2_0` dtype 42 2-bit block-64, `F8_E4M3` dtype 43 with branchless F16 unpack, `FQ4_G256` dtype 44 asymmetric 4-bit block-256, and general `NVFP4` dtype 40 companion `.scale`/`.input_scale`), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE pre-tokenization (`\p{N}{1,3}` 3-digit splits, `ignore_merges`, `<0xXX>` byte fallback) + Muse-Glimmer ATEM chat formatting + SWA/per-layer RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` cache-tiled AVX2+FMA Batched GEMM prefill, multi-step ReAct `/agent` with zero-alloc `Ring0ToolGrammar`, multi-shard GGUF loading beyond FAT32's 4 GiB limit, lazy-loaded RLE 16x16 CJK bitmap font (`\EFI\nanojsllm\font.bin`), universal multi-vendor bare-metal PCIe GPU support + VRAM overflow swap cache + Intel Gen9-Xe batch encoder (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple, and any PCIe `0x03`/`0x12` GPU/accelerator), and unified bare-metal Keyboard (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Mouse/Touchscreen (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), and USB (`EFI_USB_IO_PROTOCOL` live enumeration + post-boot USB hot-plug rescan) support.

## Quick Start: 3 Ways to Boot

### 1. Real x86_64 PC via USB Flash Drive

Requirements: 64-bit x86_64 PC with UEFI firmware (UEFI 2.x+), Secure Boot disabled in BIOS/UEFI settings.

Option A — Simple FAT32 File Copy (easiest; works with any existing FAT32 USB stick):
1. Format a USB flash drive as `FAT32`.
2. Copy the prebuilt EFI binary to the exact path:
   `\EFI\BOOT\BOOTX64.EFI` (from `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Create a `\models\` folder at the root of the USB drive and place any `.gguf` (single or multi-shard `-00001-of-0000N.gguf` for >4 GiB models) or `.photon` model files inside.
4. Optional: copy or edit `\EFI\nanojsllm\config.ini` for default settings, and place an RLE 16x16 CJK font atlas at `\EFI\nanojsllm\font.bin` for full Japanese/CJK display.
5. Reboot your PC, open the UEFI Boot Menu (`F12` / `F8` / `Esc` / `Del`), and select your USB drive.

Option B — Direct Raw Disk Image (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Write `dist/uefi/nanojsllm-uefi.img` directly to a USB stick using Rufus (DD Image mode) or balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Warning: Raw writing erases the target USB drive completely. Double-check the target device path.

### 2. QEMU + OVMF Virtual Machine (Windows / Linux / macOS)

Boot the prebuilt GPT+FAT32 ESP image (`dist/uefi/nanojsllm-uefi.img`) on real OVMF UEFI firmware with AVX2+FMA+F16C and SMP enabled:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Headless / serial-only mode (no GUI window required)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker One-Command Live UEFI Test (Zero Host Setup)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Building & Bundling Your Own Models (100% Zero-Node Pure-Rust)

Use `nanojsllm-shell --build-uefi` to compile `BOOTX64.EFI` for `x86_64-unknown-uefi`, verify its PE32+ headers (0 OS imports, valid `.reloc`), generate a Protective MBR + Primary/Backup GPT + FAT32 ESP image, and streaming-verify CRC32, FAT1==FAT2, LFN, and SHA-256 digests:

```bash
# 1. Install the UEFI Rust target once (requires rustup)
rustup target add x86_64-unknown-uefi

# 2. Build BOOTX64.EFI + bootable GPT/FAT32 ESP image (default bundles model/js-nano.q4_0.gguf if present)
./nanojsllm-shell --build-uefi

# 3. Bundle specific custom GGUF / PHOTON models into dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Repack ESP image without recompiling BOOTX64.EFI (under 1 second)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Inside the Win32 GUI app, simply enter in the address bar:
#    nano://uefi
```

Run the `13`-test `#![no_std]` unit test suite (math, `21`-dtype AVX2+FMA+F16C SIMD including `Q1_0`/`Q2_0`/`F8_E4M3`/`FQ4_G256`/`NVFP4` `.scale`, 2-row microkernels, `M=8` Batched GEMM, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, self-adapting DeviceHub/GFX/Audio/GPU/Input/USB/PS2 drivers, NVRAM/RAMFS, and real GGUF inference with 3-layer Golden Logits parity `js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`, 0 warnings):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interactive Ring-0 Console & Slash Commands

After booting, NanoJSLLM-UEFI automatically unlocks Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), initializes SMP cores (`EFI_MP_SERVICES_PROTOCOL`), probes PCIe/GOP/Audio/Pointer hardware, loads `\EFI\nanojsllm\config.ini` + UEFI NVRAM, restores `\EFI\nanojsllm\ramfs.pak`, and auto-loads the first (or saved `default_model`) model from `\models\`.

Type any prompt directly at `nano-uefi> ` to chat, or use built-in Ring-0 commands:

| Command | Description |
| --- | --- |
| `/help` | Show all Ring-0 commands |
| `/sys` | Display CPU, Ring-0 AVX2/FMA/F16C status, SMP cores, RAM, GOP, Audio, and config source |
| `/devices` (or `/pci`) | Enumerate full PCIe tree (all GPU vendors/architectures, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & Pointer |
| `/gpu` / `/gpu status` | Inspect all detected GPUs, PCIe Gen/width, 6-BAR ACPI sizes, ReBAR, GOP carve-out, verified VRAM pool & DMA stats |
| `/gpu auto\|vram\|off` | Switch universal GPU mode (`auto`: EFI Compute / VRAM+SIMD, `vram`: live physical GPU VRAM burst-DMA streaming, `off`: CPU) |
| `/gpu bench` | Run live physical GPU VRAM PCIe DMA read/write bandwidth + Tiled Batch-4 GEMM benchmark |
| `/usb` / `/usb status` | Enumerate all connected USB devices via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID Keyboard/Mouse/Tablet, Mass Storage, Hub, Audio) |
| `/usb rescan` | Reconnect all PCIe USB host controllers (`xHCI`/`EHCI`/`OHCI`/`UHCI`) and hot-mount newly plugged-in FAT32 USB drives & HID devices without rebooting |
| `/input` / `/input status` | Inspect Keyboard (`InputEx`/Modifiers/LEDs/History/Tab), Mouse/Touch (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX, and PS/2 `i8042` state |
| `/input ps2 auto\|direct\|off\|init-mouse` | Control Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 keyboard & 3/4-byte Aux IntelliMouse hardware fallback |
| `/input serial auto\|on\|off` | Control direct Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 input |
| `/input leds C N S` | Set physical keyboard CapsLock / NumLock / ScrollLock LEDs (`0` or `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Read hardware Real-Time Clock (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | List all available UEFI GOP display resolutions and pixel formats |
| `/gfx mode N` | Switch live display resolution to GOP Mode `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Switch UI theme live (or click `[Theme]` in the HUD toolbar) |
| `/gfx scale 1\|2` | Toggle 1x / 2x HiDPI bitmap font & HUD scaling |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Control Intel HDA MMIO / PIT PC Speaker bare-metal audio |
| `/models` / `/models rescan` | List (or hot-plug rescan) all `.gguf` and `.photon` models across UEFI FAT32 volumes |
| `/load N` | Load model `#N` into bare-metal RAM (uses fallible `BareSession::try_new`) |
| `/kv f32\|q8` | Switch KV-cache precision (`f32` or 8-bit `q8`) |
| `/temp F` / `/max N` | Set sampling temperature (`0.0` = greedy) and maximum generated tokens |
| `/smp on\|off` | Toggle multi-core SMP inference via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Clear conversation KV cache |
| `/bench` | Run bare-metal SIMD/memory microbenchmark |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Manage in-memory RAMFS files (persisted on `/save`) |
| `/eval EXPR` / `/run F` | Execute NanoScript expressions or RAMFS scripts in the Ring-0 micro-VM |
| `/agent <goal>` | Run autonomous multi-step bare-metal ReAct LLM loop (up to 6 steps, persistent KV, zero-alloc `Ring0ToolGrammar`, immediate `]` halt) with `[TOOL:...]` hardware/RAMFS actions |
| `/config` | Print active configuration (`INI` format and source) |
| `/save` | Persist settings to both ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM and save RAMFS to `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Reload settings from ESP / NVRAM (applies `gfx_mode`, theme, scale, audio, and KV quant) |
| `/factory-reset` | Clear ESP config + UEFI NVRAM and re-apply hardware-adapted defaults |
| `/hotload <path.efi>` | Chainload another `.efi` binary directly without rebooting |
| `/mascot` (or `/bird` / `/logo`) | Display the built-in 32x32 48-color zero-alloc Blue Bird pixel-art mascot splash card (also clickable in top-left HUD) |
| `/clear` / `/reboot` / `/shutdown` | Clear screen, warm reboot, or ACPI power off via `ResetSystem` |

## Persistent Configuration (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Running `/save` writes both human-editable `\EFI\nanojsllm\config.ini` on the FAT32 ESP and a CRC32-verified binary record in UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). You can also pre-edit `\EFI\nanojsllm\config.ini` from another OS before booting:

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

## Notes & Troubleshooting

- Secure Boot: Unsigned custom `BOOTX64.EFI` binaries require Secure Boot to be disabled in UEFI setup (or self-signed with your own MOK / db key).
- Dual Output: On machines with a GOP framebuffer, output renders simultaneously on screen (with HUD RAM/KV bars) and on COM1 serial (`0x3F8`, 115200 8N1) for headless debugging.
- Large Models & RAM: Ensure your machine or VM has enough RAM for the model file plus KV cache. If a model fails KV allocation, switch to `/kv q8` before loading.
- FAT32 4 GiB File Limit: Individual files on a FAT32 ESP must be strictly under `4 GiB - 1` (`4,294,967,295` bytes); larger 7B/14B/32B models are supported seamlessly via multi-shard GGUF files (`*-00001-of-0000N.gguf`).
