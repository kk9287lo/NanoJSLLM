# NanoJSLLM-UEFI (Operációs rendszer nélküli, önadaptív bare-metal MI-számítógép)

Nyelvek: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | Magyar

A NanoJSLLM-UEFI `v2.0.0` (`uefi/`) egy önálló, `#![no_std]` `#![no_main]`, külső crate-ektől mentes Pure-Rust UEFI PE32+ alkalmazás (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS DLL import), amely bármely x86_64 UEFI PC-t vagy virtuális gépet azonnali helyi MI-számítógéppé alakít — Linux, Windows, libc, Chrome és Node.js nélkül. Kvantálási paritást nyújt `21` bare-metal `#![no_std]` adattípuson (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, immár a `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 és `FQ4_G256` dtype 44 típusokkal együtt, határellenőrzéssel megerősített és `d == 0.0` esetén NaN-biztos AVX2/F16C + skaláris kernelekkel), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE előtokenizálással (`\p{N}{1,3}` 3 számjegyes felosztások, `ignore_merges`, `<0xXX>` bájtos tartalék) + Muse-Glimmer ATEM csevegésformázással + SWA/rétegenkénti RoPE támogatással (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` csempézett Q8xQ8 Batched GEMM előtöltéssel (prefill), többlépéses ReAct `/agent` ciklussal és Ring-0 nyelvtani véges állapotgéppel (`Ring0ToolGrammar`), a FAT32 4 GiB-os korlátját megkerülő többdarabos GGUF (`-00001-of-0000N.gguf`) betöltéssel, külső CJK betűtípus lusta betöltésével (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 kötegelt számítással, univerzális többgyártós bare-metal PCIe GPU-illesztőprogramokkal (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple és bármely PCIe `0x03`/`0x12` GPU/gyorsító), valamint egységes bare-metal HID/USB/PS2/Audio/GFX illesztőprogramokkal — billentyűzet (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), egér/érintőképernyő (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) és USB (`EFI_USB_IO_PROTOCOL` élő felsorolás + rendszerindítás utáni USB hot-plug újrakeresés).

## Gyorsindítás: 3 rendszerindítási mód

### 1. Valódi x86_64 PC USB pendrive-ról

Követelmények: 64 bites x86_64 PC UEFI firmware-rel (UEFI 2.x+), a BIOS/UEFI beállításokban kikapcsolt Secure Boot opcióval.

A lehetőség — Egyszerű FAT32 fájlmásolás (a legegyszerűbb; bármely meglévő FAT32 USB meghajtóval működik):
1. Formázzon meg egy USB pendrive-ot `FAT32` fájlrendszerre.
2. Másolja az előre lefordított EFI binárist a pontos útvonalra:
   `\EFI\BOOT\BOOTX64.EFI` (a `dist/uefi/EFI/BOOT/BOOTX64.EFI` helyről).
3. Hozzon létre egy `\models\` mappát az USB meghajtó gyökerében, és helyezze bele a kívánt `.gguf` (egyfájlos vagy 4 GiB feletti modellekhez többdarabos `-00001-of-0000N.gguf`) vagy `.photon` modellfájlokat.
4. Opcionális: másolja át vagy szerkessze a `\EFI\nanojsllm\config.ini` fájlt az alapértelmezett beállításokhoz, és helyezzen el egy külső CJK betűtípust a `\EFI\nanojsllm\font.bin` helyre a lusta CJK-betöltéshez.
5. Indítsa újra a számítógépet, nyissa meg az UEFI rendszerindítási menüt (`F12` / `F8` / `Esc` / `Del`), és válassza ki az USB meghajtót.

B lehetőség — Közvetlen nyers lemezkép kiírása (`dist/uefi/nanojsllm-uefi.img`, ellenőrzött `34.04 MB` méretű GPT+FAT32 ESP lemezkép):
- Windows: Írja ki a `dist/uefi/nanojsllm-uefi.img` fájlt közvetlenül egy USB pendrive-ra a Rufus (DD Image mód) vagy a balenaEtcher segítségével.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Figyelmeztetés: A nyers kiírás teljesen törli a cél USB meghajtót. Ellenőrizze kétszer a céleszköz útvonalát.

### 2. QEMU + OVMF virtuális gép (Windows / Linux / macOS)

Indítsa el az előre elkészített GPT+FAT32 ESP lemezképet (`dist/uefi/nanojsllm-uefi.img`) valódi OVMF UEFI firmware-en, engedélyezett AVX2+FMA+F16C és SMP támogatással:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Headless / csak soros konzol mód (nincs szükség grafikus ablakra)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Egysoros élő UEFI teszt Dockerrel (Gazdagép-beállítás nélkül)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Saját modellek fordítása és csomagolása (100% Zero-Node Pure-Rust)

Használja a `nanojsllm-shell --build-uefi` parancsot a `BOOTX64.EFI` lefordításához `x86_64-unknown-uefi` célplatformra (`700 KB` Linux / `901 KB` Windows PE32+), a PE32+ fejlécek ellenőrzéséhez (0 OS import, érvényes `.reloc`), egy ellenőrzött Protective MBR + Primary/Backup GPT + FAT32 ESP lemezkép (`nanojsllm-uefi.img`, `34.04 MB`) létrehozásához, valamint a CRC32, FAT1==FAT2, LFN és SHA-256 kivonatok streamelt ellenőrzéséhez:

```bash
# 1. A Rust UEFI célplatform egyszeri telepítése (rustup szükséges)
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + indítható GPT/FAT32 ESP lemezkép készítése (alapértelmezetten becsomagolja a model/js-nano.q4_0.gguf fájlt, ha jelen van)
./nanojsllm-shell --build-uefi

# 3. Egyedi GGUF / PHOTON modellek csomagolása a dist/uefi/nanojsllm-uefi.img fájlba
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. ESP lemezkép újracsomagolása a BOOTX64.EFI újrafordítása nélkül (kevesebb mint 1 másodperc)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. A Win32 GUI alkalmazásban egyszerűen írja be a címsorba:
#    nano://uefi
```

Futtassa az ellenőrzött `#![no_std]` egységteszt-csomagot (`13` bare-metal UEFI egységteszt, `0` figyelmeztetés `RUSTFLAGS="-D warnings"` mellett Windows és Linux alatt `rustc 1.100.1` fordítóval): matematika, `21` adattípus kvantálási paritása (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 és `FQ4_G256` dtype 44 határellenőrzött és `d == 0.0` NaN-biztos AVX2/F16C + skaláris kernelekkel), `M=8` csempézett Q8xQ8 Batched GEMM előtöltés, 2 soros mikrokernelek, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE paritás, önadaptív DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 illesztőprogramok + Intel Gen9-Xe Ring-0 kötegelt számítás, NVRAM/RAMFS, valódi GGUF inferencia és 3 rétegű Golden Logits paritás (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktív Ring-0 konzol és perjeles parancsok

Rendszerindítás után a NanoJSLLM-UEFI automatikusan feloldja a Ring-0 AVX2+FMA+F16C utasításokat (`CR0`/`CR4`/`XCR0`), inicializálja az SMP magokat (`EFI_MP_SERVICES_PROTOCOL`), felderíti a PCIe/GOP/Audio/Pointer hardvert, betölti a `\EFI\nanojsllm\config.ini` + UEFI NVRAM beállításokat, visszaállítja a `\EFI\nanojsllm\ramfs.pak` fájlt, és automatikusan betölti az első (vagy a mentett `default_model`) modellt a `\models\` mappából.

Csevegéshez írjon be bármilyen promptot közvetlenül a `nano-uefi> ` sorba, vagy használja a beépített Ring-0 parancsokat:

| Parancs | Leírás |
| --- | --- |
| `/help` | Az összes Ring-0 parancs megjelenítése |
| `/sys` | CPU, Ring-0 AVX2/FMA/F16C állapot, SMP magok, RAM, GOP, hang és konfigurációs forrás megjelenítése |
| `/devices` (vagy `/pci`) | A teljes PCIe fa (minden GPU-gyártó/architektúra, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) és Pointer felsorolása |
| `/gpu` / `/gpu status` | Az összes észlelt GPU, PCIe Gen/sávszélesség, 6-BAR ACPI méretek, ReBAR, GOP carve-out, ellenőrzött VRAM-készlet és DMA-statisztikák vizsgálata |
| `/gpu auto\|vram\|off` | Univerzális GPU-mód váltása (`auto`: EFI Compute / VRAM+SIMD, `vram`: élő fizikai GPU VRAM burst-DMA adatfolyam, `off`: CPU) |
| `/gpu bench` | Élő fizikai GPU VRAM PCIe DMA olvasási/írási sávszélesség + Tiled Batch-4 GEMM teljesítményteszt futtatása |
| `/usb` / `/usb status` | Az összes csatlakoztatott USB-eszköz felsorolása az `EFI_USB_IO_PROTOCOL` segítségével (`VID:PID`, USB 1.1/2.0/3.x, HID billentyűzet/egér/rajztábla, háttértár, hub, hang) |
| `/usb rescan` | Az összes PCIe USB gazdavezérlő (`xHCI`/`EHCI`/`OHCI`/`UHCI`) újracsatlakoztatása és az újonnan csatlakoztatott FAT32 USB-meghajtók és HID-eszközök azonnali csatolása újraindítás nélkül |
| `/input` / `/input status` | A billentyűzet (`InputEx`/Modifiers/LEDs/History/Tab), az egér/érintés (`SimplePointer` + `AbsolutePointer`), a COM1 VT100 RX és a PS/2 `i8042` állapotának vizsgálata |
| `/input ps2 auto\|direct\|off\|init-mouse` | A Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 billentyűzet és 3/4 bájtos Aux IntelliMouse hardveres tartalék vezérlése |
| `/input serial auto\|on\|off` | Közvetlen Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 bemenet vezérlése |
| `/input leds C N S` | A billentyűzet fizikai CapsLock / NumLock / ScrollLock LED-jeinek beállítása (`0` vagy `1`) a `SimpleTextInputEx::SetState` segítségével |
| `/time` | A hardveres valós idejű óra kiolvasása (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Az összes elérhető UEFI GOP képernyőfelbontás és pixelformátum listázása |
| `/gfx mode N` | A képernyőfelbontás élő átváltása a `#N` GOP módra |
| `/gfx theme obsidian\|warm\|amber\|next` | A felhasználói felület témájának élő váltása (vagy kattintson a `[Theme]` gombra a HUD eszköztárán) |
| `/gfx scale 1\|2` | 1x / 2x HiDPI bittérképes betűtípus és HUD nagyítás váltása |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Intel HDA MMIO / PIT PC Speaker bare-metal hang vezérlése |
| `/models` / `/models rescan` | Az összes `.gguf` és `.photon` modell listázása (vagy hot-plug újrakeresése) az UEFI FAT32 köteteken |
| `/load N` | A `#N` modell betöltése bare-metal RAM-ba (hibakezelt `BareSession::try_new` használatával) |
| `/kv f32\|q8` | A KV-gyorsítótár pontosságának váltása (`f32` vagy 8 bites `q8`) |
| `/temp F` / `/max N` | Mintavételezési hőmérséklet (`0.0` = mohó / greedy) és a generált tokenek maximális számának beállítása |
| `/smp on\|off` | Többmagos SMP inferencia ki-/bekapcsolása az `EFI_MP_SERVICES_PROTOCOL` protokollon keresztül |
| `/reset` | A beszélgetés KV-gyorsítótárának törlése |
| `/bench` | Bare-metal SIMD/memória mikrobenchmark futtatása |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Memóriabeli RAMFS fájlok kezelése (`/save` paranccsal tartósan mentve) |
| `/eval EXPR` / `/run F` | NanoScript kifejezések vagy RAMFS szkriptek futtatása a Ring-0 mikro-VM-ben |
| `/agent <goal>` | Autonóm, többlépéses bare-metal ReAct LLM ciklus futtatása Ring-0 nyelvtani FSM-mel (`Ring0ToolGrammar`) és `[TOOL:...]` hardver/RAMFS műveletekkel |
| `/config` | Az aktív konfiguráció kiírása (`INI` formátum és forrás) |
| `/save` | Beállítások tartós mentése az ESP `\EFI\nanojsllm\config.ini` fájlba és az UEFI NVRAM-ba, valamint a RAMFS mentése a `\EFI\nanojsllm\ramfs.pak` fájlba |
| `/reload` | Beállítások újratöltése ESP-ből / NVRAM-ból (alkalmazza a `gfx_mode`, téma, nagyítás, hang és KV-kvantálás értékeket) |
| `/factory-reset` | ESP konfiguráció + UEFI NVRAM törlése és a hardverhez igazított alapértékek újraalkalmazása |
| `/hotload <path.efi>` | Másik `.efi` bináris közvetlen láncolt betöltése (chainload) újraindítás nélkül |
| `/mascot` (vagy `/bird` / `/logo`) | A beépített, 32x32-es, 48 színű, foglalásmentes Kék Madár pixel-art kabala nyitókártyájának megjelenítése (a HUD bal felső sarkában is kattintható) |
| `/clear` / `/reboot` / `/shutdown` | Képernyőtörlés, meleg újraindítás vagy ACPI kikapcsolás a `ResetSystem` hívással |

## Tartós konfiguráció (`\EFI\nanojsllm\config.ini` és UEFI NVRAM)

A `/save` futtatása egyszerre írja meg az ember által szerkeszthető `\EFI\nanojsllm\config.ini` fájlt a FAT32 ESP partíción és egy CRC32-vel ellenőrzött bináris rekordot az UEFI SPI Flash NVRAM memóriában (`GUID_NANOJSLLM_CONFIG`). A `\EFI\nanojsllm\config.ini` fájlt rendszerindítás előtt más operációs rendszerből is előre szerkesztheti:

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

## Megjegyzések és hibaelhárítás

- Secure Boot: Az aláíratlan, egyedi `BOOTX64.EFI` binárisokhoz ki kell kapcsolni a Secure Boot opciót az UEFI beállításokban (vagy saját MOK / db kulccsal kell aláírni őket).
- Kettős kimenet: GOP framebufferrel rendelkező gépeken a kimenet egyidejűleg jelenik meg a képernyőn (HUD RAM/KV sávokkal) és a COM1 soros porton (`0x3F8`, 115200 8N1) a headless hibakereséshez.
- Nagy modellek és RAM: Győződjön meg róla, hogy a gép vagy virtuális gép elegendő RAM-mal rendelkezik a modellfájlhoz és a KV-gyorsítótárhoz. Ha egy modellnél sikertelen a KV-foglalás, betöltés előtt váltson `/kv q8` módra.
- FAT32 4 GiB fájlméret-korlát: A FAT32 ESP partíción lévő egyes fájloknak szigorúan kisebbnek kell lenniük, mint `4 GiB - 1` (`4,294,967,295` bájt); a nagyobb modellek zökkenőmentesen megkerülik ezt a korlátot többdarabos GGUF fájlokkal (`-00001-of-0000N.gguf`).
