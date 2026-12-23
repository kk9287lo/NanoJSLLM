# NanoJSLLM-UEFI (Samoadaptivní Bare-Metal AI počítač bez OS)

Jazyky: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | Čeština | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) je samostatná `#![no_std]` `#![no_main]` UEFI PE32+ aplikace v čistém Rustu bez externích crates (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importů OS DLL), která promění jakékoli x86_64 UEFI PC nebo virtuální stroj v okamžitý lokální AI počítač — bez Linuxu, bez Windows, bez libc, bez Chrome, bez Node.js. Nabízí paritu kvantizace pro `21` bare-metal `#![no_std]` datových typů (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, a nově `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 a `FQ4_G256` dtype 44 s jádry AVX2/F16C + skalárními jádry s kontrolou mezí a ochranou proti NaN při `d == 0.0`), BPE předtokenizaci `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (3místné dělení číslic `\p{N}{1,3}`, `ignore_merges`, bajtová záloha `<0xXX>`) + formátování chatu Muse-Glimmer ATEM + SWA/vrstvové RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), dlaždicovaný `M=8` Q8xQ8 Batched GEMM prefill, vícekrokovou ReAct smyčku `/agent` s gramatickým konečným automatem (FSM) v Ring-0 (`Ring0ToolGrammar`), načítání vícedílných modelů GGUF (`-00001-of-0000N.gguf`) obcházející 4 GiB limit FAT32, líné načítání externího CJK písma (`\EFI\nanojsllm\font.bin`), dávkové výpočty Intel Gen9-Xe v Ring-0, univerzální bare-metal ovladače PCIe GPU napříč výrobci (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple a jakékoli PCIe `0x03`/`0x12` GPU/akcelerátory) a sjednocené bare-metal ovladače HID/USB/PS2/Audio/GFX — klávesnice (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), myš/dotyková obrazovka (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) a USB (`EFI_USB_IO_PROTOCOL` živý výčet + opětovné skenování USB hot-plug po spuštění).

## Rychlý start: 3 způsoby spuštění

### 1. Skutečné x86_64 PC z USB flash disku

Požadavky: 64bitové x86_64 PC s UEFI firmwarem (UEFI 2.x+), vypnutý Secure Boot v nastavení BIOS/UEFI.

Možnost A — Jednoduché zkopírování souborů na FAT32 (nejjednodušší; funguje s jakýmkoli stávajícím USB diskem FAT32):
1. Naformátujte USB flash disk na souborový systém `FAT32`.
2. Zkopírujte předkompilovanou binárku EFI přesně na cestu:
   `\EFI\BOOT\BOOTX64.EFI` (z `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Vytvořte v kořenovém adresáři USB disku složku `\models\` a vložte do ní libovolné soubory modelů `.gguf` (jednodílné nebo vícedílné `-00001-of-0000N.gguf` pro modely nad 4 GiB) nebo `.photon`.
4. Volitelně: zkopírujte nebo upravte `\EFI\nanojsllm\config.ini` pro výchozí nastavení a umístěte externí CJK písmo na `\EFI\nanojsllm\font.bin` pro líné načítání znaků CJK.
5. Restartujte PC, otevřete bootovací menu UEFI (`F12` / `F8` / `Esc` / `Del`) a vyberte svůj USB disk.

Možnost B — Přímý zápis surového obrazu disku (`dist/uefi/nanojsllm-uefi.img`, ověřený obraz GPT+FAT32 ESP o velikosti `34.04 MB`):
- Windows: Zapište `dist/uefi/nanojsllm-uefi.img` přímo na USB disk pomocí Rufus (režim DD Image) nebo balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Varování: Přímý zápis úplně smaže cílový USB disk. Dvakrát si ověřte cestu k cílovému zařízení.

### 2. Virtuální stroj QEMU + OVMF (Windows / Linux / macOS)

Spusťte předpřipravený obraz GPT+FAT32 ESP (`dist/uefi/nanojsllm-uefi.img`) na skutečném OVMF UEFI firmwaru se zapnutým AVX2+FMA+F16C a SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Bezhlavý / pouze sériový režim (není potřeba okno GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Živý test UEFI jediným příkazem Dockeru (nulová konfigurace hostitele)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Sestavení a zabalení vlastních modelů (100% Zero-Node Pure-Rust)

Použijte `nanojsllm-shell --build-uefi` pro kompilaci `BOOTX64.EFI` pro cíl `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), ověření hlaviček PE32+ (0 importů OS, platná sekce `.reloc`), vygenerování ověřeného obrazu Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`, `34.04 MB`) a proudové ověření kontrolních součtů CRC32, FAT1==FAT2, LFN a SHA-256:

```bash
# 1. Jednorázově nainstalujte UEFI cíl pro Rust (vyžaduje rustup)
rustup target add x86_64-unknown-uefi

# 2. Sestavte BOOTX64.EFI + bootovatelný obraz GPT/FAT32 ESP (výchozí nastavení přibalí model/js-nano.q4_0.gguf, pokud existuje)
./nanojsllm-shell --build-uefi

# 3. Zabalte konkrétní vlastní modely GGUF / PHOTON do dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Přebalte obraz ESP bez nové kompilace BOOTX64.EFI (pod 1 sekundu)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Ve Win32 GUI aplikaci jednoduše zadejte do adresního řádku:
#    nano://uefi
```

Spusťte ověřenou sadu jednotkových testů `#![no_std]` (`13` bare-metal UEFI jednotkových testů, `0` varování při `RUSTFLAGS="-D warnings"` na Windows i Linuxu s `rustc 1.100.1`): matematika, kvantizační parita `21` datových typů (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 a `FQ4_G256` dtype 44 s jádry AVX2/F16C + skalárními jádry s ochranou mezí a bez NaN při `d == 0.0`), dlaždicovaný `M=8` Q8xQ8 Batched GEMM prefill, 2řádková mikrojádra, FlashAttention-2, parita Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, samoadaptivní ovladače DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + Intel Gen9-Xe Ring-0 batch compute, NVRAM/RAMFS, skutečná GGUF inference a 3vrstvá parita Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktivní konzole Ring-0 a příkazy s lomítkem

Po spuštění NanoJSLLM-UEFI automaticky odemkne Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), inicializuje jádra SMP (`EFI_MP_SERVICES_PROTOCOL`), otestuje hardware PCIe/GOP/Audio/Pointer, načte `\EFI\nanojsllm\config.ini` + UEFI NVRAM, obnoví `\EFI\nanojsllm\ramfs.pak` a automaticky načte první (nebo uložený `default_model`) model z `\models\`.

Zadejte jakýkoli prompt přímo za `nano-uefi> ` pro chat nebo použijte vestavěné příkazy Ring-0:

| Příkaz | Popis |
| --- | --- |
| `/help` | Zobrazit všechny příkazy Ring-0 |
| `/sys` | Zobrazit CPU, stav Ring-0 AVX2/FMA/F16C, jádra SMP, RAM, GOP, Audio a zdroj konfigurace |
| `/devices` (nebo `/pci`) | Vypsat celý strom PCIe (všichni výrobci/architektury GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) a Pointer |
| `/gpu` / `/gpu status` | Zkontrolovat všechny detekované GPU, PCIe Gen/šířku, velikosti 6-BAR ACPI, ReBAR, GOP carve-out, ověřený fond VRAM a statistiky DMA |
| `/gpu auto\|vram\|off` | Přepnout univerzální režim GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: živé burst-DMA streamování do fyzické VRAM GPU, `off`: CPU) |
| `/gpu bench` | Spustit živý benchmark šířky pásma čtení/zápisu PCIe DMA fyzické VRAM GPU + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Vypsat všechna připojená zařízení USB přes `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID klávesnice/myš/tablet, velkokapacitní úložiště, rozbočovač, zvuk) |
| `/usb rescan` | Znovu připojit všechny hostitelské řadiče PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) a za běhu připojit nově zasunuté disky FAT32 USB a zařízení HID bez restartu |
| `/input` / `/input status` | Zkontrolovat stav klávesnice (`InputEx`/Modifiers/LEDs/History/Tab), myši/dotyku (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX a PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ovládat hardwarovou zálohu Ring-0 `i8042` (`0x60`/`0x64`) pro klávesnici PS/2 Scancode Set 1 a 3/4bajtovou myš Aux IntelliMouse |
| `/input serial auto\|on\|off` | Ovládat přímý vstup Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Nastavit fyzické kontrolky LED CapsLock / NumLock / ScrollLock na klávesnici (`0` nebo `1`) přes `SimpleTextInputEx::SetState` |
| `/time` | Přečíst hardwarové hodiny reálného času (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Vypsat všechna dostupná rozlišení displeje UEFI GOP a formáty pixelů |
| `/gfx mode N` | Přepnout rozlišení displeje za běhu na režim GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Přepnout motiv rozhraní za běhu (nebo kliknout na `[Theme]` na panelu nástrojů HUD) |
| `/gfx scale 1\|2` | Přepnout 1x / 2x škálování bitmapového písma HiDPI a HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Ovládat bare-metal zvuk Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Vypsat (nebo přeskenovat při hot-plug) všechny modely `.gguf` a `.photon` napříč svazky UEFI FAT32 |
| `/load N` | Načíst model `#N` do bare-metal RAM (používá bezpečnou alokaci `BareSession::try_new`) |
| `/kv f32\|q8` | Přepnout přesnost KV-cache (`f32` nebo 8bitové `q8`) |
| `/temp F` / `/max N` | Nastavit teplotu vzorkování (`0.0` = chamtivé dekódování) a maximální počet generovaných tokenů |
| `/smp on\|off` | Zapnout nebo vypnout vícejádrovou SMP inferenci přes `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Vymazat KV-cache konverzace |
| `/bench` | Spustit bare-metal mikrobenchmark SIMD/paměti |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Spravovat soubory RAMFS v paměti (uloží se příkazem `/save`) |
| `/eval EXPR` / `/run F` | Vykonat výrazy NanoScript nebo skripty RAMFS v mikro-VM Ring-0 |
| `/agent <goal>` | Spustit autonomní vícekrokovou bare-metal ReAct LLM smyčku s gramatickým FSM v Ring-0 (`Ring0ToolGrammar`) a hardwarovými/RAMFS akcemi `[TOOL:...]` |
| `/config` | Vypsat aktivní konfiguraci (formát `INI` a zdroj) |
| `/save` | Uložit nastavení současně do ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM a uložit RAMFS do `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Znovu načíst nastavení z ESP / NVRAM (použije `gfx_mode`, motiv, měřítko, zvuk a kvantizaci KV) |
| `/factory-reset` | Vymazat konfiguraci ESP + UEFI NVRAM a znovu použít výchozí hodnoty přizpůsobené hardwaru |
| `/hotload <path.efi>` | Řetězově zavést jinou binárku `.efi` přímo bez restartu |
| `/mascot` (nebo `/bird` / `/logo`) | Zobrazit vestavěnou 48barevnou pixel-artovou uvítací kartu maskota Modrého ptáka 32x32 bez alokací (také klikatelná vlevo nahoře v HUD) |
| `/clear` / `/reboot` / `/shutdown` | Vymazat obrazovku, teplý restart nebo vypnutí napájení ACPI přes `ResetSystem` |

## Trvalá konfigurace (`\EFI\nanojsllm\config.ini` a UEFI NVRAM)

Spuštění `/save` zapíše jak člověkem upravitelný soubor `\EFI\nanojsllm\config.ini` na oddíl FAT32 ESP, tak binární záznam ověřený CRC32 do UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Soubor `\EFI\nanojsllm\config.ini` můžete také předem upravit z jiného operačního systému ještě před bootem:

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

## Poznámky a řešení potíží

- Secure Boot: Nepodepsané vlastní binárky `BOOTX64.EFI` vyžadují vypnutí Secure Boot v nastavení UEFI (nebo vlastní podpis pomocí vlastního klíče MOK / db).
- Duální výstup: Na strojích s framebufferem GOP se výstup vykresluje současně na obrazovku (s ukazateli HUD RAM/KV) i na sériový port COM1 (`0x3F8`, 115200 8N1) pro bezhlavé ladění.
- Velké modely a RAM: Ujistěte se, že má váš stroj nebo VM dostatek paměti RAM pro soubor modelu i KV-cache. Pokud u modelu selže alokace KV, přepněte před načtením na `/kv q8`.
- Limit FAT32 4 GiB na soubor: Jednotlivé soubory na FAT32 ESP musí být striktně menší než `4 GiB - 1` (`4,294,967,295` bajtů); větší modely tento limit plynule obcházejí pomocí vícedílných souborů GGUF (`-00001-of-0000N.gguf`).
