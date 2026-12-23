# NanoJSLLM-UEFI (Selvtilpassende Bare-Metal AI-computer uden OS)

Sprog: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | Dansk | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) er en selvstændig `#![no_std]` `#![no_main]` crate-fri Pure-Rust UEFI PE32+-applikation (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS-DLL-importer), som forvandler enhver x86_64 UEFI-PC eller VM til en øjeblikkelig lokal AI-computer — med nul Linux, nul Windows, nul libc, nul Chrome og nul Node.js. Den tilbyder kvantiseringsparitet på tværs af `21` bare-metal `#![no_std]`-datatyper (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, nu inklusiv `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 og `FQ4_G256` dtype 44 med AVX2/F16C + skalar grænsesikrede og `d == 0.0` NaN-sikre kerner), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE-prætokenisering (`\p{N}{1,3}` 3-cifrede opdelinger, `ignore_merges`, `<0xXX>` byte-fallback) + Muse-Glimmer ATEM-chatformatering + SWA/pr.-lag RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` tiled Q8xQ8 Batched GEMM prefill, flertrins ReAct `/agent`-løkke med Ring-0 grammatik-FSM (`Ring0ToolGrammar`), multi-shard GGUF (`-00001-of-0000N.gguf`), der omgår FAT32's 4 GiB-grænse, doven indlæsning af ekstern CJK-skrifttype (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 batch-compute samt universelle bare-metal drivere til PCIe GPU på tværs af producenter (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple og enhver PCIe `0x03`/`0x12` GPU/accelerator) og samlet HID/USB/PS2/Audio/GFX-understøttelse til tastatur (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), mus/touchskærm (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) og USB (`EFI_USB_IO_PROTOCOL` live-opregning + USB hot-plug-genskanning efter boot).

## Hurtig start: 3 måder at boote på

### 1. Rigtig x86_64-PC via USB-nøgle

Krav: 64-bit x86_64-PC med UEFI-firmware (UEFI 2.x+), Secure Boot deaktiveret i BIOS/UEFI-indstillingerne.

Mulighed A — Simpel FAT32-filkopiering (nemmest; virker med enhver eksisterende FAT32 USB-nøgle):
1. Formatér en USB-nøgle som `FAT32`.
2. Kopiér den forudbyggede EFI-binær til den nøjagtige sti:
   `\EFI\BOOT\BOOTX64.EFI` (fra `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Opret mappen `\models\` i roden af USB-drevet og placer valgfrie `.gguf`-filer (enkeltfil eller multi-shard `-00001-of-0000N.gguf` til modeller over 4 GiB) eller `.photon`-modelfiler deri.
4. Valgfrit: kopiér eller rediger `\EFI\nanojsllm\config.ini` for standardindstillinger, og placer en ekstern CJK-skrifttype på `\EFI\nanojsllm\font.bin` til doven indlæsning af CJK-tegn.
5. Genstart din PC, åbn UEFI-bootmenuen (`F12` / `F8` / `Esc` / `Del`), og vælg dit USB-drev.

Mulighed B — Direkte råt disk-image (`dist/uefi/nanojsllm-uefi.img`, verificeret GPT+FAT32 ESP-image på `34.04 MB`):
- Windows: Skriv `dist/uefi/nanojsllm-uefi.img` direkte til en USB-nøgle med Rufus (DD Image-tilstand) eller balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Advarsel: Rå skrivning sletter hele mål-USB-drevet. Dobbelttjek stien til målenheden.

### 2. QEMU + OVMF virtuel maskine (Windows / Linux / macOS)

Boot det forudbyggede GPT+FAT32 ESP-image (`dist/uefi/nanojsllm-uefi.img`) på ægte OVMF UEFI-firmware med AVX2+FMA+F16C og SMP aktiveret:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Skærmløs / kun seriel tilstand (intet GUI-vindue påkrævet)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Live UEFI-test med én Docker-kommando (nul værtsopsætning)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Bygning og pakning af dine egne modeller (100% Zero-Node Pure-Rust)

Brug `nanojsllm-shell --build-uefi` til at kompilere `BOOTX64.EFI` til `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), verificere dets PE32+-headere (0 OS-importer, gyldig `.reloc`), generere et verificeret Protective MBR + Primary/Backup GPT + FAT32 ESP-image (`nanojsllm-uefi.img`, `34.04 MB`) og streamende verificere CRC32, FAT1==FAT2, LFN og SHA-256-kontrolsummer:

```bash
# 1. Installér UEFI Rust-målet én gang (kræver rustup)
rustup target add x86_64-unknown-uefi

# 2. Byg BOOTX64.EFI + bootbart GPT/FAT32 ESP-image (pakker som standard model/js-nano.q4_0.gguf hvis den findes)
./nanojsllm-shell --build-uefi

# 3. Pak specifikke brugerdefinerede GGUF- / PHOTON-modeller i dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Ompak ESP-image uden at genkompilere BOOTX64.EFI (under 1 sekund)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. I Win32 GUI-appen skal du blot indtaste i adresselinjen:
#    nano://uefi
```

Kør den verificerede enhedstestsuite for `#![no_std]` (`13` bare-metal UEFI-enhedstests, `0` advarsler under `RUSTFLAGS="-D warnings"` på Windows og Linux med `rustc 1.100.1`): matematik, kvantiseringsparitet for `21` datatyper (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 og `FQ4_G256` dtype 44 med AVX2/F16C + skalar grænsesikrede og `d == 0.0` NaN-sikre kerner), `M=8` tiled Q8xQ8 Batched GEMM prefill, 2-rækkers mikrokerner, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE-paritet, selvtilpassende DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2-drivere + Intel Gen9-Xe Ring-0 batch-compute, NVRAM/RAMFS, rigtig GGUF-inferens og 3-lags Golden Logits-paritet (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktiv Ring-0-konsol og skråstregskommandoer

Efter boot låser NanoJSLLM-UEFI automatisk Ring-0 AVX2+FMA+F16C op (`CR0`/`CR4`/`XCR0`), initialiserer SMP-kerner (`EFI_MP_SERVICES_PROTOCOL`), sonderer PCIe/GOP/Audio/Pointer-hardware, indlæser `\EFI\nanojsllm\config.ini` + UEFI NVRAM, gendanner `\EFI\nanojsllm\ramfs.pak` og indlæser automatisk den første (eller gemte `default_model`) model fra `\models\`.

Skriv enhver prompt direkte ved `nano-uefi> ` for at chatte, eller brug indbyggede Ring-0-kommandoer:

| Kommando | Beskrivelse |
| --- | --- |
| `/help` | Vis alle Ring-0-kommandoer |
| `/sys` | Vis CPU, Ring-0 AVX2/FMA/F16C-status, SMP-kerner, RAM, GOP, Audio og konfigurationskilde |
| `/devices` (eller `/pci`) | Oplist hele PCIe-træet (alle GPU-producenter/-arkitekturer, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) og Pointer |
| `/gpu` / `/gpu status` | Undersøg alle registrerede GPU'er, PCIe Gen/bredde, 6-BAR ACPI-størrelser, ReBAR, GOP carve-out, verificeret VRAM-pulje og DMA-statistik |
| `/gpu auto\|vram\|off` | Skift universel GPU-tilstand (`auto`: EFI Compute / VRAM+SIMD, `vram`: live fysisk GPU VRAM burst-DMA-streaming, `off`: CPU) |
| `/gpu bench` | Kør live fysisk GPU VRAM PCIe DMA læse-/skrivebåndbredde + Tiled Batch-4 GEMM-benchmark |
| `/usb` / `/usb status` | Oplist alle tilsluttede USB-enheder via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID-tastatur/mus/tablet, masselager, hub, lyd) |
| `/usb rescan` | Genforbind alle PCIe USB-værtscontrollere (`xHCI`/`EHCI`/`OHCI`/`UHCI`) og hot-mount nytilsluttede FAT32 USB-drev og HID-enheder uden genstart |
| `/input` / `/input status` | Undersøg tilstanden for tastatur (`InputEx`/Modifiers/LEDs/History/Tab), mus/touch (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX og PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Styr Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 tastatur- og 3/4-byte Aux IntelliMouse-hardwarefallback |
| `/input serial auto\|on\|off` | Styr direkte Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100-input |
| `/input leds C N S` | Indstil fysiske tastatur-LED'er for CapsLock / NumLock / ScrollLock (`0` eller `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Aflæs hardwarens realtidsur (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Oplist alle tilgængelige UEFI GOP-skærmopløsninger og pixelformater |
| `/gfx mode N` | Skift skærmopløsning live til GOP-tilstand `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Skift brugerfladetema live (eller klik på `[Theme]` i HUD-værktøjslinjen) |
| `/gfx scale 1\|2` | Skift mellem 1x / 2x HiDPI bitmap-skrifttype og HUD-skalering |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Styr bare-metal-lyd via Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Oplist (eller hot-plug-genskan) alle `.gguf`- og `.photon`-modeller på UEFI FAT32-diskenheder |
| `/load N` | Indlæs model `#N` i bare-metal RAM (bruger fejlsikker `BareSession::try_new`) |
| `/kv f32\|q8` | Skift KV-cache-præcision (`f32` eller 8-bit `q8`) |
| `/temp F` / `/max N` | Indstil samplingtemperatur (`0.0` = grådig dekodning) og maksimalt antal genererede tokens |
| `/smp on\|off` | Slå flerkernet SMP-inferens til eller fra via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Ryd samtalens KV-cache |
| `/bench` | Kør bare-metal SIMD-/hukommelsesmikrobenchmark |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Administrér RAMFS-filer i hukommelsen (gemmes med `/save`) |
| `/eval EXPR` / `/run F` | Kør NanoScript-udtryk eller RAMFS-scripts i Ring-0 mikro-VM |
| `/agent <goal>` | Kør autonom flertrins bare-metal ReAct LLM-løkke med Ring-0 grammatik-FSM (`Ring0ToolGrammar`) og `[TOOL:...]` hardware-/RAMFS-handlinger |
| `/config` | Udskriv aktiv konfiguration (`INI`-format og kilde) |
| `/save` | Gem indstillinger i både ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM og gem RAMFS til `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Genindlæs indstillinger fra ESP / NVRAM (anvender `gfx_mode`, tema, skala, lyd og KV-kvantisering) |
| `/factory-reset` | Ryd ESP-konfiguration + UEFI NVRAM og gendan hardwaretilpassede standardværdier |
| `/hotload <path.efi>` | Kædeindlæs en anden `.efi`-binær direkte uden genstart |
| `/mascot` (eller `/bird` / `/logo`) | Vis det indbyggede allokeringsfri 32x32 pixel-art splashkort i 48 farver med Blå Fugl-maskotten (også klikbart øverst til venstre i HUD) |
| `/clear` / `/reboot` / `/shutdown` | Ryd skærmen, varm genstart eller ACPI-slukning via `ResetSystem` |

## Vedvarende konfiguration (`\EFI\nanojsllm\config.ini` og UEFI NVRAM)

Når du kører `/save`, skrives både den menneskeligt redigerbare `\EFI\nanojsllm\config.ini` på FAT32 ESP og en CRC32-verificeret binær post i UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Du kan også forudredigere `\EFI\nanojsllm\config.ini` fra et andet operativsystem før boot:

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

## Bemærkninger og fejlfinding

- Secure Boot: Usignerede brugerdefinerede `BOOTX64.EFI`-binærer kræver, at Secure Boot er deaktiveret i UEFI-opsætningen (eller at de er selvsigneret med din egen MOK-/db-nøgle).
- Dobbelt output: På maskiner med en GOP-framebuffer vises output samtidigt på skærmen (med HUD RAM/KV-bjælker) og på COM1 serielport (`0x3F8`, 115200 8N1) til skærmløs fejlfinding.
- Store modeller og RAM: Sørg for, at din maskine eller VM har nok RAM til modelfilen plus KV-cache. Hvis en model fejler KV-allokering, skift til `/kv q8` før indlæsning.
- FAT32 4 GiB filgrænse: Enkeltfiler på en FAT32 ESP skal være strengt under `4 GiB - 1` (`4,294,967,295` bytes); større modeller omgår denne grænse problemfrit via multi-shard GGUF-filer (`-00001-of-0000N.gguf`).
