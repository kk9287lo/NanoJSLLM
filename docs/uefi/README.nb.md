# NanoJSLLM-UEFI (Selvtilpassende Bare-Metal AI-datamaskin uten OS)

Språk: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | Norsk | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI (`uefi/`) er en frittstående `#![no_std]` `#![no_main]` crate-fri Pure-Rust UEFI PE32+-applikasjon (`BOOTX64.EFI`, 748.0 KB, `Subsystem=10 EFI_APPLICATION`, 0 OS-DLL-importer) som forvandler enhver x86_64 UEFI-PC eller VM til en umiddelbar lokal AI-datamaskin — helt uten Linux, Windows, libc, Chrome og Node.js, med universell bare-metal PCIe GPU-støtte på tvers av produsenter (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple og enhver PCIe `0x03`/`0x12` GPU/akselerator) samt samlet bare-metal-støtte for tastatur (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), mus/berøringsskjerm (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) og USB (`EFI_USB_IO_PROTOCOL` direkteoppregning + USB hot-plug-ny skanning etter oppstart).

## Hurtigstart: 3 måter å starte på

### 1. Ekte x86_64-PC via USB-minnepinne

Krav: 64-bits x86_64-PC med UEFI-fastvare (UEFI 2.x+), Secure Boot deaktivert i BIOS/UEFI-innstillingene.

Alternativ A — Enkel FAT32-filkopiering (enklest; fungerer med enhver eksisterende FAT32 USB-minnepinne):
1. Formater en USB-minnepinne som `FAT32`.
2. Kopier den ferdigbygde EFI-binærfilen til den nøyaktige banen:
   `\EFI\BOOT\BOOTX64.EFI` (fra `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Opprett mappen `\models\` i roten av USB-stasjonen og legg inn ønskede `.gguf`- eller `.photon`-modellfiler (hver fil opptil 4 GiB - 1 på grunn av FAT32-grensen).
4. Valgfritt: kopier eller rediger `\EFI\nanojsllm\config.ini` for standardinnstillinger.
5. Start PC-en på nytt, åpne UEFI-oppstartsmenyen (`F12` / `F8` / `Esc` / `Del`), og velg USB-stasjonen din.

Alternativ B — Direkte rå diskavbildning (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Skriv `dist/uefi/nanojsllm-uefi.img` direkte til en USB-minnepinne med Rufus (DD Image-modus) eller balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Advarsel: Rå skriving sletter mål-USB-stasjonen fullstendig. Dobbeltsjekk banen til målenheten.

### 2. Virtuell maskin med QEMU + OVMF (Windows / Linux / macOS)

Start den ferdigbygde GPT+FAT32 ESP-avbildningen (`dist/uefi/nanojsllm-uefi.img`) på ekte OVMF UEFI-fastvare med AVX2+FMA+F16C og SMP aktivert:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Skjermløs / kun seriell modus (intet GUI-vindu kreves)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Live UEFI-test med én Docker-kommando (null vertsoppsett)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Bygging og pakking av egne modeller (100% Zero-Node Pure-Rust)

Bruk `nanojsllm-shell --build-uefi` for å kompilere `BOOTX64.EFI` for `x86_64-unknown-uefi`, verifisere PE32+-hodene (0 OS-importer, gyldig `.reloc`), generere en Protective MBR + Primary/Backup GPT + FAT32 ESP-avbildning og strømmende verifisere CRC32, FAT1==FAT2, LFN og SHA-256-kontrollsummer:

```bash
# 1. Installer UEFI Rust-målet én gang (krever rustup)
rustup target add x86_64-unknown-uefi

# 2. Bygg BOOTX64.EFI + oppstartbar GPT/FAT32 ESP-avbildning (pakker som standard model/js-nano.q4_0.gguf hvis den finnes)
./nanojsllm-shell --build-uefi

# 3. Pakk spesifikke egendefinerte GGUF- / PHOTON-modeller i dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Pakk om ESP-avbildningen uten å kompilere BOOTX64.EFI på nytt (under 1 sekund)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. I Win32 GUI-appen skriver du bare i adressefeltet:
#    nano://uefi
```

Kjør enhetstestsuiten for `#![no_std]` (matematikk, 17-datatyper AVX2+FMA+F16C SIMD, 2-raders mikrokjerner, FlashAttention-2, selvtilpassende DeviceHub/GFX/Audio-drivere, NVRAM/RAMFS og ekte GGUF-inferens):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktiv Ring-0-konsoll og skråstrekkommandoer

Etter oppstart låser NanoJSLLM-UEFI automatisk opp Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), initialiserer SMP-kjerner (`EFI_MP_SERVICES_PROTOCOL`), sonderer PCIe/GOP/Audio/Pointer-maskinvare, laster inn `\EFI\nanojsllm\config.ini` + UEFI NVRAM, gjenoppretter `\EFI\nanojsllm\ramfs.pak` og laster automatisk inn den første (eller lagrede `default_model`) modellen fra `\models\`.

Skriv inn en hvilken som helst prompt direkte ved `nano-uefi> ` for å chatte, eller bruk innebygde Ring-0-kommandoer:

| Kommando | Beskrivelse |
| --- | --- |
| `/help` | Vis alle Ring-0-kommandoer |
| `/sys` | Vis CPU, Ring-0 AVX2/FMA/F16C-status, SMP-kjerner, RAM, GOP, Audio og konfigurasjonskilde |
| `/devices` (eller `/pci`) | List opp hele PCIe-treet (alle GPU-produsenter/-arkitekturer, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) og Pointer |
| `/gpu` / `/gpu status` | Undersøk alle oppdagede GPU-er, PCIe Gen/bredde, 6-BAR ACPI-størrelser, ReBAR, GOP carve-out, verifisert VRAM-utvalg og DMA-statistikk |
| `/gpu auto\|vram\|off` | Bytt universell GPU-modus (`auto`: EFI Compute / VRAM+SIMD, `vram`: direkte fysisk GPU VRAM burst-DMA-strømming, `off`: CPU) |
| `/gpu bench` | Kjør direkte ytelsestest for fysisk GPU VRAM PCIe DMA lese-/skrivebåndbredde + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | List opp alle tilkoblede USB-enheter via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID-tastatur/mus/tegnebrett, masselagring, hub, lyd) |
| `/usb rescan` | Koble til alle PCIe USB-vertskontrollere (`xHCI`/`EHCI`/`OHCI`/`UHCI`) på nytt og hot-monter nylig tilkoblede FAT32 USB-stasjoner og HID-enheter uten omstart |
| `/input` / `/input status` | Undersøk tilstand for tastatur (`InputEx`/Modifiers/LEDs/History/Tab), mus/berøring (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX og PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Styr Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 tastatur og 3/4-byte Aux IntelliMouse maskinvarereseve |
| `/input serial auto\|on\|off` | Styr direkte Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100-inndata |
| `/input leds C N S` | Angi fysiske tastatur-LED-er for CapsLock / NumLock / ScrollLock (`0` eller `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Les maskinvarens sanntidsklokke (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | List opp alle tilgjengelige UEFI GOP-skjermoppløsninger og pikselformater |
| `/gfx mode N` | Bytt skjermoppløsning direkte til GOP-modus `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Bytt brukergrensesnittema direkte (eller klikk på `[Theme]` i HUD-verktøylinjen) |
| `/gfx scale 1\|2` | Veksle 1x / 2x HiDPI punktgrafikkskrift og HUD-skalering |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Styr bare-metal-lyd via Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | List opp (eller hot-plug-skann på nytt) alle `.gguf`- og `.photon`-modeller på UEFI FAT32-volumer |
| `/load N` | Last inn modell `#N` i bare-metal RAM (bruker feilsikker `BareSession::try_new`) |
| `/kv f32\|q8` | Bytt KV-cache-presisjon (`f32` eller 8-bits `q8`) |
| `/temp F` / `/max N` | Angi samplingstemperatur (`0.0` = grådig dekoding) og maksimalt antall genererte tokens |
| `/smp on\|off` | Slå flerkjernet SMP-inferens på eller av via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Tøm samtalens KV-cache |
| `/bench` | Kjør bare-metal SIMD-/minnemikrobenchmark |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Administrer RAMFS-filer i minnet (lagres med `/save`) |
| `/eval EXPR` / `/run F` | Kjør NanoScript-uttrykk eller RAMFS-skript i Ring-0 mikro-VM |
| `/agent <goal>` | Kjør autonom bare-metal LLM-løkke med `[TOOL:...]` maskinvare-/RAMFS-handlinger |
| `/config` | Skriv ut aktiv konfigurasjon (`INI`-format og kilde) |
| `/save` | Lagre innstillinger til både ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM og lagre RAMFS til `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Last innstillinger på nytt fra ESP / NVRAM (bruker `gfx_mode`, tema, skala, lyd og KV-kvantisering) |
| `/factory-reset` | Tøm ESP-konfigurasjon + UEFI NVRAM og gjenopprett maskinvaretilpassede standardverdier |
| `/hotload <path.efi>` | Kjedelast en annen `.efi`-binærfil direkte uten omstart |
| `/clear` / `/reboot` / `/shutdown` | Tøm skjermen, varm omstart eller ACPI-avslåing via `ResetSystem` |

## Vedvarende konfigurasjon (`\EFI\nanojsllm\config.ini` og UEFI NVRAM)

Når du kjører `/save`, skrives både den redigerbare `\EFI\nanojsllm\config.ini` på FAT32 ESP og en CRC32-verifisert binærpost i UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Du kan også forhåndsredigere `\EFI\nanojsllm\config.ini` fra et annet operativsystem før oppstart:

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

## Merknader og feilsøking

- Secure Boot: Usignerte egendefinerte `BOOTX64.EFI`-binærfiler krever at Secure Boot er deaktivert i UEFI-oppsettet (eller at de er selvsignert med din egen MOK-/db-nøkkel).
- Dobbel utdata: På maskiner med en GOP-bildebuffer tegnes utdata samtidig på skjermen (med HUD RAM/KV-målere) og på COM1 serieport (`0x3F8`, 115200 8N1) for skjermløs feilsøking.
- Store modeller og RAM: Sørg for at maskinen eller VM-en har nok RAM til modellfilen pluss KV-cache. Hvis en modell mislykkes med KV-allokering, bytt til `/kv q8` før lasting.
- FAT32 4 GiB filgrense: Enkeltfiler på en FAT32 ESP må være strengt mindre enn `4 GiB - 1` (`4,294,967,295` byte).
