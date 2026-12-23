# NanoJSLLM-UEFI (Självanpassande Bare-Metal AI-dator utan operativsystem)

Språk: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | Svenska | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) är en fristående `#![no_std]` `#![no_main]` crate-fri Pure-Rust UEFI PE32+-applikation (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS-DLL-importer) som förvandlar valfri x86_64 UEFI-dator eller virtuell maskin till en omedelbar lokal AI-dator — helt utan Linux, Windows, libc, Chrome och Node.js. Den erbjuder kvantiseringsparitet utökad till `21` bare-metal `#![no_std]`-datatyper (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, samt nya `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 och `FQ4_G256` dtype 44 med AVX2/F16C + skalära gränshärdade och `d == 0.0` NaN-säkra kärnor), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE-förtokenisering (`\p{N}{1,3}` 3-siffriga uppdelningar, `ignore_merges`, `<0xXX>` byte-reserv) + Muse-Glimmer ATEM-chattformatering + SWA/per-lager RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` blockuppdelad Q8xQ8 Batched GEMM Prefill, flerdelad GGUF-inläsning (`-00001-of-0000N.gguf`) som kringgår FAT32-gränsen på 4 GiB, flerstegs ReAct `/agent`-loop med Ring-0-grammatik-FSM (`Ring0ToolGrammar`), lat inläsning av externt CJK-typsnitt (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 batch-beräkning och universellt stöd för bare-metal PCIe GPU från flera tillverkare (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple och valfri PCIe `0x03`/`0x12` GPU/accelerator), samt enhetliga bare-metal-drivrutiner för tangentbord (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), mus/pekskärm (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (`EFI_USB_IO_PROTOCOL` direktuppräkning + hot-plug-omskanning av USB efter uppstart), ljud och GFX.

## Snabbstart: 3 sätt att starta

### 1. Riktig x86_64-dator via USB-minne

Krav: 64-bitars x86_64-dator med UEFI-firmware (UEFI 2.x+), Secure Boot inaktiverat i BIOS/UEFI-inställningarna.

Alternativ A — Enkel FAT32-filkopiering (enklast; fungerar med valfritt befintligt FAT32 USB-minne):
1. Formatera ett USB-minne som `FAT32`.
2. Kopiera den förbyggda EFI-binären till den exakta sökvägen:
   `\EFI\BOOT\BOOTX64.EFI` (från `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Skapa mappen `\models\` i roten av USB-minnet och lägg valfria `.gguf`-filer (enstaka fil eller flerdelade `-00001-of-0000N.gguf` som kringgår FAT32-gränsen på 4 GiB) eller `.photon`-modellfiler där.
4. Valfritt: kopiera eller redigera `\EFI\nanojsllm\config.ini` för standardinställningar, och placera `\EFI\nanojsllm\font.bin` för lat inläsning av externt CJK-typsnitt.
5. Starta om datorn, öppna UEFI-startmenyn (`F12` / `F8` / `Esc` / `Del`) och välj ditt USB-minne.

Alternativ B — Direkt rå skrivning av diskavbildning (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Skriv `dist/uefi/nanojsllm-uefi.img` direkt till ett USB-minne med Rufus (DD Image-läge) eller balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Varning: Rå skrivning raderar mål-USB-minnet fullständigt. Dubbelkolla sökvägen till målenheten.

### 2. Virtuell maskin med QEMU + OVMF (Windows / Linux / macOS)

Starta den verifierade `34.04 MB` förbyggda GPT+FAT32 ESP-avbildningen (`dist/uefi/nanojsllm-uefi.img`) på riktig OVMF UEFI-firmware med AVX2+FMA+F16C och SMP aktiverat:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Skärmlöst / enbart seriellt läge (inget GUI-fönster krävs)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Live-test av UEFI med ett Docker-kommando (ingen värdkonfiguration)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Bygga och paketera egna modeller (100% Zero-Node Pure-Rust)

Använd `nanojsllm-shell --build-uefi` för att kompilera `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) för `x86_64-unknown-uefi`, verifiera dess PE32+-huvuden (0 OS-importer, giltig `.reloc`), generera den verifierade `34.04 MB` Protective MBR + Primary/Backup GPT + FAT32 ESP-avbildningen (`nanojsllm-uefi.img`) samt strömmande verifiera CRC32, FAT1==FAT2, LFN och SHA-256-kontrollsummor:

```bash
# 1. Installera UEFI-målet för Rust en gång (kräver rustup)
rustup target add x86_64-unknown-uefi

# 2. Bygg BOOTX64.EFI + startbar GPT/FAT32 ESP-avbildning (paketerar som standard model/js-nano.q4_0.gguf om den finns)
./nanojsllm-shell --build-uefi

# 3. Paketera specifika egna GGUF- / PHOTON-modeller i `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Packa om ESP-avbildningen utan att kompilera om BOOTX64.EFI (under 1 sekund)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. I Win32 GUI-appen skriver du helt enkelt i adressfältet:
#    nano://uefi
```

Kör enhetstestsviten med `13` bare-metal `#![no_std]` UEFI-enhetstester (`0` varningar under `RUSTFLAGS="-D warnings"` på Windows och Linux `rustc 1.100.1`), som verifierar matematik, `21` bare-metal `#![no_std]` kvantiseringsdatatyper (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, samt `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 och `FQ4_G256` dtype 44 med AVX2/F16C + skalära gränshärdade och `d == 0.0` NaN-säkra kärnor), `M=8` blockuppdelad Q8xQ8 Batched GEMM Prefill, 2-raders mikrokärnor, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE-paritet, Intel Gen9-Xe Ring-0 batch-beräkning, självanpassande DeviceHub/GFX/Audio-drivrutiner, NVRAM/RAMFS, verklig GGUF-inferens och 3-lagers Golden Logits-paritet (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktiv Ring-0-konsol och snedstreckskommandon

Efter uppstart låser NanoJSLLM-UEFI automatiskt upp Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), initierar SMP-kärnor (`EFI_MP_SERVICES_PROTOCOL`), sonderar PCIe/GOP/Audio/Pointer-hårdvara, läser in `\EFI\nanojsllm\config.ini` + UEFI NVRAM, återställer `\EFI\nanojsllm\ramfs.pak` och läser automatiskt in den första (eller sparade `default_model`) modellen från `\models\`.

Skriv valfri prompt direkt vid `nano-uefi> ` för att chatta, eller använd inbyggda Ring-0-kommandon:

| Kommando | Beskrivning |
| --- | --- |
| `/help` | Visa alla Ring-0-kommandon |
| `/sys` | Visa CPU, Ring-0 AVX2/FMA/F16C-status, SMP-kärnor, RAM, GOP, Audio och konfigurationskälla |
| `/devices` (eller `/pci`) | Lista hela PCIe-trädet (alla GPU-tillverkare/arkitekturer, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) och Pointer |
| `/gpu` / `/gpu status` | Inspektera alla upptäckta GPU:er, PCIe Gen/bredd, 6-BAR ACPI-storlekar, ReBAR, GOP carve-out, verifierad VRAM-pool och DMA-statistik |
| `/gpu auto\|vram\|off` | Växla universellt GPU-läge (`auto`: EFI Compute / VRAM+SIMD, `vram`: direkt fysisk GPU VRAM burst-DMA-strömning, `off`: CPU) |
| `/gpu bench` | Kör benchmark för direkt fysisk GPU VRAM PCIe DMA läs-/skrivbandbredd + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Räkna upp alla anslutna USB-enheter via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID tangentbord/mus/ritplatta, masslagring, hubb, ljud) |
| `/usb rescan` | Återanslut alla PCIe USB-värdstyrenheter (`xHCI`/`EHCI`/`OHCI`/`UHCI`) och hot-montera nyanslutna FAT32 USB-enheter och HID-enheter utan omstart |
| `/input` / `/input status` | Inspektera tillstånd för tangentbord (`InputEx`/modifierare/lysdioder/historik/Tab), mus/pek (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX och PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Styr Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 tangentbord och 3/4-bytes Aux IntelliMouse hårdvarureserv |
| `/input serial auto\|on\|off` | Styr direkt Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100-inmatning |
| `/input leds C N S` | Ställ in fysiska tangentbordets CapsLock / NumLock / ScrollLock-lysdioder (`0` eller `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Läs hårdvarans realtidsklocka (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Lista alla tillgängliga UEFI GOP-skärmupplösningar och pixelformat |
| `/gfx mode N` | Byt skärmupplösning i realtid till GOP-läge `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Byt gränssnittstema i realtid (eller klicka på `[Theme]` i HUD-verktygsfältet) |
| `/gfx scale 1\|2` | Växla 1x / 2x HiDPI-skalning för bitmappstypsnitt och HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Styr bare-metal-ljud via Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Lista (eller hot-plug-omskanna) alla `.gguf`- och `.photon`-modeller på UEFI FAT32-volymer |
| `/load N` | Läs in modell `#N` i bare-metal RAM (använder feltolerant `BareSession::try_new`) |
| `/kv f32\|q8` | Byt precision för KV-cache (`f32` eller 8-bitars `q8`) |
| `/temp F` / `/max N` | Ställ in samplingstemperatur (`0.0` = girig avkodning) och max antal genererade tokens |
| `/smp on\|off` | Slå på eller av flerkärnig SMP-inferens via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Rensa konversationens KV-cache |
| `/bench` | Kör bare-metal SIMD-/minnesmikrobenchmark |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Hantera RAMFS-filer i minnet (sparas med `/save`) |
| `/eval EXPR` / `/run F` | Kör NanoScript-uttryck eller RAMFS-skript i Ring-0 mikro-VM |
| `/agent <goal>` | Kör autonom flerstegs ReAct bare-metal LLM-loop med Ring-0-grammatik-FSM (`Ring0ToolGrammar`, upp till 6 steg, beständig KV, omedelbart `]`-stopp) och `[TOOL:...]` hårdvaru-/RAMFS-åtgärder |
| `/config` | Skriv ut aktiv konfiguration (`INI`-format och källa) |
| `/save` | Spara inställningar till både ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM och spara RAMFS till `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Läs om inställningar från ESP / NVRAM (tillämpar `gfx_mode`, tema, skala, ljud och KV-kvantisering) |
| `/factory-reset` | Rensa ESP-konfiguration + UEFI NVRAM och återställ hårdvaruanpassade standardvärden |
| `/hotload <path.efi>` | Kedjeladda en annan `.efi`-binär direkt utan omstart |
| `/mascot` (eller `/bird` / `/logo`) | Visa det inbyggda allokeringsfria 32x32 pixelkonst-splashkortet i 48 färger med Blå Fågel-maskoten (även klickbart längst upp till vänster i HUD) |
| `/clear` / `/reboot` / `/shutdown` | Rensa skärmen, varm omstart eller ACPI-avstängning via `ResetSystem` |

## Beständig konfiguration (`\EFI\nanojsllm\config.ini` och UEFI NVRAM)

När du kör `/save` skrivs både den redigerbara filen `\EFI\nanojsllm\config.ini` på FAT32 ESP-partitionen och en CRC32-verifierad binärpost i UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Du kan även förredigera `\EFI\nanojsllm\config.ini` från ett annat operativsystem före uppstart:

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

## Anteckningar och felsökning

- Secure Boot: Osignerade anpassade `BOOTX64.EFI`-binärer kräver att Secure Boot är inaktiverat i UEFI-inställningarna (eller att du signerar dem själv med din egen MOK-/db-nyckel).
- Dubbel utdata: På maskiner med GOP-bildbuffert ritas utdata samtidigt på skärmen (med HUD-mätare för RAM/KV) och på seriell COM1 (`0x3F8`, 115200 8N1) för skärmlös felsökning.
- Stora modeller och RAM: Kontrollera att din maskin eller virtuella maskin har tillräckligt med RAM för modellfilen plus KV-cache. Om en modell misslyckas med KV-allokering, byt till `/kv q8` före inläsning.
- FAT32-gräns på 4 GiB per fil: Enskilda filer på en FAT32 ESP måste vara strikt mindre än `4 GiB - 1` (`4,294,967,295` byte), medan större modeller sömlöst kringgår denna gräns via flerdelade GGUF-filer (`-00001-of-0000N.gguf`).
