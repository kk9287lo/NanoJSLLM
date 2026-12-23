# NanoJSLLM-UEFI (Zelfaanpassende Bare-Metal AI-computer zonder besturingssysteem)

Talen: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | Nederlands | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) is een zelfstandige `#![no_std]` `#![no_main]` zero-crate Pure-Rust UEFI PE32+-applicatie (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS-DLL-imports) die elke x86_64 UEFI-pc of VM direct verandert in een lokale AI-computer — zonder Linux, zonder Windows, zonder libc, zonder Chrome en zonder Node.js. De engine ondersteunt `21` bare-metal `#![no_std]` kwantisatie-dtypes (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, plus de nieuwe `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 en `FQ4_G256` dtype 44 met AVX2/F16C + scalaire grensgeharde en `d == 0.0` NaN-veilige kernels), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE-voor-tokenisatie (`\p{N}{1,3}` 3-cijferige splitsingen, `ignore_merges`, `<0xXX>` byte-fallback) + Muse-Glimmer ATEM-chatopmaak + SWA/per-laag RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` getegelde Q8xQ8 Batched GEMM Prefill, multi-shard GGUF (`-00001-of-0000N.gguf`) waarmee de FAT32-limiet van 4 GiB wordt omzeild, een meerstaps ReAct `/agent`-lus met Ring-0 grammatica-FSM (`Ring0ToolGrammar`), lazy loading van externe CJK-lettertypen (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 batch-compute en universele multi-vendor bare-metal PCIe-GPU-ondersteuning (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple en elke PCIe `0x03`/`0x12` GPU/accelerator), evenals uniforme bare-metal drivers voor Toetsenbord (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Muis/Touchscreen (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (`EFI_USB_IO_PROTOCOL` live enumeratie + post-boot USB hot-plug herscan), Audio en GFX.

## Snelstart: 3 manieren om op te starten

### 1. Echte x86_64-pc via USB-stick

Vereisten: 64-bit x86_64-pc met UEFI-firmware (UEFI 2.x+), Secure Boot uitgeschakeld in de BIOS/UEFI-instellingen.

Optie A — Eenvoudige FAT32-bestandskopie (het gemakkelijkst; werkt met elke bestaande FAT32-USB-stick):
1. Formatteer een USB-stick als `FAT32`.
2. Kopieer de vooraf gebouwde EFI-binary naar het exacte pad:
   `\EFI\BOOT\BOOTX64.EFI` (vanuit `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Maak een map `\models\` aan in de hoofdmap van de USB-stick en plaats daarin `.gguf`-bestanden (enkel bestand of multi-shard `-00001-of-0000N.gguf` om de FAT32-limiet van 4 GiB te omzeilen) of `.photon`-modelbestanden.
4. Optioneel: kopieer of bewerk `\EFI\nanojsllm\config.ini` voor standaardinstellingen, en plaats `\EFI\nanojsllm\font.bin` voor lazy loading van externe CJK-lettertypen.
5. Herstart je pc, open het UEFI-opstartmenu (`F12` / `F8` / `Esc` / `Del`) en selecteer je USB-stick.

Optie B — Directe raw schijfimage (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Schrijf `dist/uefi/nanojsllm-uefi.img` rechtstreeks naar een USB-stick met Rufus (DD Image-modus) of balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Waarschuwing: Raw schrijven wist de doel-USB-stick volledig. Controleer het pad van het doelapparaat dubbel.

### 2. QEMU + OVMF virtuele machine (Windows / Linux / macOS)

Start de geverifieerde `34.04 MB` vooraf gebouwde GPT+FAT32 ESP-image (`dist/uefi/nanojsllm-uefi.img`) op echte OVMF UEFI-firmware met AVX2+FMA+F16C en SMP ingeschakeld:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Headless / alleen-seriële modus (geen GUI-venster vereist)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker één-commando live UEFI-test (geen hostconfiguratie nodig)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Je eigen modellen bouwen en bundelen (100% Zero-Node Pure-Rust)

Gebruik `nanojsllm-shell --build-uefi` om `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) te compileren voor `x86_64-unknown-uefi`, de PE32+-headers te verifiëren (0 OS-imports, geldige `.reloc`), de geverifieerde `34.04 MB` Protective MBR + primaire/back-up GPT + FAT32 ESP-image (`nanojsllm-uefi.img`) te genereren en CRC32, FAT1==FAT2, LFN en SHA-256-digests streaming te verifiëren:

```bash
# 1. Installeer het UEFI Rust-doel eenmalig (vereist rustup)
rustup target add x86_64-unknown-uefi

# 2. Bouw BOOTX64.EFI + opstartbare GPT/FAT32 ESP-image (bundelt standaard model/js-nano.q4_0.gguf indien aanwezig)
./nanojsllm-shell --build-uefi

# 3. Bundel specifieke aangepaste GGUF- / PHOTON-modellen in `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Herpak de ESP-image zonder BOOTX64.EFI opnieuw te compileren (binnen 1 seconde)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Typ in de Win32 GUI-app simpelweg in de adresbalk:
#    nano://uefi
```

Voer de suite met `13` bare-metal `#![no_std]` UEFI-unittests uit (`0` waarschuwingen onder `RUSTFLAGS="-D warnings"` op Windows en Linux `rustc 1.100.1`), die wiskunde, `21` bare-metal `#![no_std]` kwantisatie-dtypes (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, en `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, `FQ4_G256` dtype 44 met AVX2/F16C + scalaire grensgeharde en `d == 0.0` NaN-veilige kernels), `M=8` getegelde Q8xQ8 Batched GEMM Prefill, 2-rij microkernels, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE-pariteit, Intel Gen9-Xe Ring-0 batch-compute, zelfaanpassende DeviceHub/GFX/Audio-drivers, NVRAM/RAMFS, echte GGUF-inferentie en 3-laags Golden Logits-pariteit (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`) verifieert:

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interactieve Ring-0-console & slashcommando's

Na het opstarten ontgrendelt NanoJSLLM-UEFI automatisch Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), initialiseert het SMP-cores (`EFI_MP_SERVICES_PROTOCOL`), detecteert het PCIe/GOP/Audio/Pointer-hardware, laadt het `\EFI\nanojsllm\config.ini` + UEFI NVRAM, herstelt het `\EFI\nanojsllm\ramfs.pak` en laadt het automatisch het eerste (of opgeslagen `default_model`) model uit `\models\`.

Typ elke prompt rechtstreeks bij `nano-uefi> ` om te chatten, of gebruik ingebouwde Ring-0-commando's:

| Commando | Beschrijving |
| --- | --- |
| `/help` | Toon alle Ring-0-commando's |
| `/sys` | Toon CPU, Ring-0 AVX2/FMA/F16C-status, SMP-cores, RAM, GOP, Audio en configuratiebron |
| `/devices` (of `/pci`) | Som de volledige PCIe-boom op (alle GPU-fabrikanten/architecturen, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & aanwijsapparaat |
| `/gpu` / `/gpu status` | Inspecteer alle gedetecteerde GPU's, PCIe Gen/breedte, 6-BAR ACPI-groottes, ReBAR, GOP carve-out, geverifieerde VRAM-pool & DMA-statistieken |
| `/gpu auto\|vram\|off` | Schakel universele GPU-modus om (`auto`: EFI Compute / VRAM+SIMD, `vram`: live fysieke GPU VRAM burst-DMA-streaming, `off`: CPU) |
| `/gpu bench` | Voer live fysieke GPU VRAM PCIe DMA lees-/schrijfbandbreedte + Tiled Batch-4 GEMM-benchmark uit |
| `/usb` / `/usb status` | Som alle aangesloten USB-apparaten op via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID Toetsenbord/Muis/Tablet, Massaopslag, Hub, Audio) |
| `/usb rescan` | Verbind alle PCIe USB-hostcontrollers (`xHCI`/`EHCI`/`OHCI`/`UHCI`) opnieuw en koppel nieuw aangesloten FAT32 USB-sticks & HID-apparaten direct zonder opnieuw op te starten |
| `/input` / `/input status` | Inspecteer de status van Toetsenbord (`InputEx`/Modifiers/LEDs/Geschiedenis/Tab), Muis/Touch (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX en PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Beheer Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 toetsenbord & 3/4-byte Aux IntelliMouse hardware-fallback |
| `/input serial auto\|on\|off` | Beheer directe Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100-invoer |
| `/input leds C N S` | Stel fysieke toetsenbord CapsLock / NumLock / ScrollLock LED's (`0` of `1`) in via `SimpleTextInputEx::SetState` |
| `/time` | Lees de hardware Real-Time Clock uit (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Som alle beschikbare UEFI GOP-schermresoluties en pixelformaten op |
| `/gfx mode N` | Schakel live de schermresolutie naar GOP-modus `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Schakel het UI-thema live om (of klik op `[Theme]` in de HUD-werkbalk) |
| `/gfx scale 1\|2` | Schakel 1x / 2x HiDPI-bitmaplettertype- en HUD-schaling om |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Bedien bare-metal audio via Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Som alle gevonden `.gguf`- en `.photon`-modellen op UEFI FAT32-volumes op (of herscan bij hot-plug) |
| `/load N` | Laad model `#N` in bare-metal RAM (gebruikt foutveilige `BareSession::try_new`) |
| `/kv f32\|q8` | Schakel KV-cache-precisie om (`f32` of 8-bit `q8`) |
| `/temp F` / `/max N` | Stel samplingtemperatuur (`0.0` = greedy) en maximaal aantal gegenereerde tokens in |
| `/smp on\|off` | Schakel multi-core SMP-inferentie via `EFI_MP_SERVICES_PROTOCOL` in of uit |
| `/reset` | Wis de KV-cache van het gesprek |
| `/bench` | Voer de bare-metal SIMD/geheugen-microbenchmark uit |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Beheer in-memory RAMFS-bestanden (opgeslagen bij `/save`) |
| `/eval EXPR` / `/run F` | Voer NanoScript-expressies of RAMFS-scripts uit in de Ring-0 micro-VM |
| `/agent <goal>` | Voer een autonome meerstaps ReAct bare-metal LLM-lus uit met Ring-0 grammatica-FSM (`Ring0ToolGrammar`, tot 6 stappen, persistente KV, directe `]`-stop) en `[TOOL:...]` hardware-/RAMFS-acties |
| `/config` | Druk de actieve configuratie af (`INI`-formaat en bron) |
| `/save` | Sla instellingen op in zowel ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM en sla RAMFS op in `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Herlaad instellingen uit ESP / NVRAM (past `gfx_mode`, thema, schaal, audio en KV-kwantisatie toe) |
| `/factory-reset` | Wis ESP-configuratie + UEFI NVRAM en pas hardware-aangepaste standaardwaarden opnieuw toe |
| `/hotload <path.efi>` | Chainload een andere `.efi`-binary direct zonder opnieuw op te starten |
| `/mascot` (of `/bird` / `/logo`) | Toon de ingebouwde 32x32 48-kleuren zero-alloc Blauwe Vogel pixel-art mascotte-splashkaart (ook klikbaar linksboven in de HUD) |
| `/clear` / `/reboot` / `/shutdown` | Wis het scherm, herstart warm of schakel ACPI-stroom uit via `ResetSystem` |

## Persistente configuratie (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Het uitvoeren van `/save` schrijft zowel het door mensen bewerkbare `\EFI\nanojsllm\config.ini` op de FAT32 ESP als een CRC32-geverifieerd binair record in UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Je kunt `\EFI\nanojsllm\config.ini` ook vooraf vanuit een ander besturingssysteem bewerken voordat je opstart:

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

## Opmerkingen & probleemoplossing

- Secure Boot: Niet-ondertekende aangepaste `BOOTX64.EFI`-binaries vereisen dat Secure Boot is uitgeschakeld in de UEFI-instellingen (of zelfondertekend met je eigen MOK / db-sleutel).
- Dubbele uitvoer: Op machines met een GOP-framebuffer wordt de uitvoer gelijktijdig op het scherm (met HUD RAM/KV-balken) en op COM1 serieel (`0x3F8`, 115200 8N1) weergegeven voor headless foutopsporing.
- Grote modellen & RAM: Zorg dat je machine of VM voldoende RAM heeft voor het modelbestand plus de KV-cache. Als een model faalt bij KV-allocatie, schakel dan voor het laden over naar `/kv q8`.
- FAT32-bestandslimiet van 4 GiB: Afzonderlijke bestanden op een FAT32 ESP moeten strikt kleiner zijn dan `4 GiB - 1` (`4,294,967,295` bytes), terwijl grotere modellen deze limiet naadloos omzeilen via multi-shard GGUF-bestanden (`-00001-of-0000N.gguf`).
