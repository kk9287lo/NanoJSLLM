# NanoJSLLM-UEFI (Calculator AI Bare-Metal auto-adaptiv fără sistem de operare)

Limbi: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | Română | [Magyar](README.hu.md)

NanoJSLLM-UEFI (`uefi/`) este o aplicație UEFI PE32+ autonomă în Pure-Rust `#![no_std]` `#![no_main]` fără crate-uri externe (`BOOTX64.EFI`, 748.0 KB, `Subsystem=10 EFI_APPLICATION`, 0 importuri OS DLL) care transformă orice PC x86_64 cu UEFI sau mașină virtuală într-un calculator AI local instantaneu — fără Linux, fără Windows, fără libc, fără Chrome, fără Node.js, cu suport universal bare-metal pentru GPU-uri PCIe de la mai mulți producători (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple și orice GPU/accelerator PCIe `0x03`/`0x12`) și suport unificat bare-metal pentru tastatură (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), mouse/ecran tactil (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) și USB (enumerare live `EFI_USB_IO_PROTOCOL` + rescanare USB hot-plug după bootare).

## Pornire rapidă: 3 moduri de bootare

### 1. PC real x86_64 prin unitate flash USB

Cerințe: PC x86_64 pe 64 de biți cu firmware UEFI (UEFI 2.x+), cu Secure Boot dezactivat în setările BIOS/UEFI.

Opțiunea A — Copiere simplă de fișiere pe FAT32 (cea mai simplă; funcționează cu orice stick USB FAT32 existent):
1. Formatați o unitate flash USB ca `FAT32`.
2. Copiați binarul EFI precompilat la calea exactă:
   `\EFI\BOOT\BOOTX64.EFI` (din `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Creați un folder `\models\` în rădăcina unității USB și puneți în interior orice fișiere de model `.gguf` sau `.photon` (fiecare fișier până la 4 GiB - 1 din cauza limitei FAT32).
4. Opțional: copiați sau editați `\EFI\nanojsllm\config.ini` pentru setările implicite.
5. Reporniți PC-ul, deschideți meniul de boot UEFI (`F12` / `F8` / `Esc` / `Del`) și selectați unitatea USB.

Opțiunea B — Scriere directă a imaginii raw de disc (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Scrieți `dist/uefi/nanojsllm-uefi.img` direct pe un stick USB folosind Rufus (modul DD Image) sau balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Avertisment: Scrierea raw șterge complet unitatea USB țintă. Verificați de două ori calea dispozitivului țintă.

### 2. Mașină virtuală QEMU + OVMF (Windows / Linux / macOS)

Bootați imaginea precompilată GPT+FAT32 ESP (`dist/uefi/nanojsllm-uefi.img`) pe firmware UEFI OVMF real cu AVX2+FMA+F16C și SMP activate:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Mod headless / doar serial (nu necesită fereastră GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Test live UEFI dintr-o singură comandă în Docker (Fără configurare pe gazdă)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Compilarea și împachetarea propriilor modele (100% Zero-Node Pure-Rust)

Folosiți `nanojsllm-shell --build-uefi` pentru a compila `BOOTX64.EFI` pentru `x86_64-unknown-uefi`, a verifica antetele PE32+ (0 importuri OS, `.reloc` valid), a genera o imagine Protective MBR + Primary/Backup GPT + FAT32 ESP și a verifica în streaming sumele CRC32, FAT1==FAT2, LFN și SHA-256:

```bash
# 1. Instalați o singură dată ținta Rust UEFI (necesită rustup)
rustup target add x86_64-unknown-uefi

# 2. Compilați BOOTX64.EFI + imaginea bootabilă GPT/FAT32 ESP (implicit include model/js-nano.q4_0.gguf dacă există)
./nanojsllm-shell --build-uefi

# 3. Împachetați modele GGUF / PHOTON personalizate în dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Reîmpachetați imaginea ESP fără a recompila BOOTX64.EFI (sub 1 secundă)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. În aplicația Win32 GUI, introduceți pur și simplu în bara de adrese:
#    nano://uefi
```

Rulați suita de teste unitare `#![no_std]` (matematică, SIMD 17 tipuri AVX2+FMA+F16C, micronuclee pe 2 rânduri, FlashAttention-2, drivere auto-adaptive DeviceHub/GFX/Audio, NVRAM/RAMFS și inferență GGUF reală):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Consolă interactivă Ring-0 & Comenzi slash

După bootare, NanoJSLLM-UEFI deblochează automat Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), inițializează nucleele SMP (`EFI_MP_SERVICES_PROTOCOL`), detectează hardware-ul PCIe/GOP/Audio/Pointer, încarcă `\EFI\nanojsllm\config.ini` + UEFI NVRAM, restaurează `\EFI\nanojsllm\ramfs.pak` și încarcă automat primul model (sau `default_model` salvat) din `\models\`.

Tastați orice prompt direct la `nano-uefi> ` pentru chat sau folosiți comenzile Ring-0 integrate:

| Comandă | Descriere |
| --- | --- |
| `/help` | Afișează toate comenzile Ring-0 |
| `/sys` | Afișează CPU, starea Ring-0 AVX2/FMA/F16C, nucleele SMP, RAM, GOP, Audio și sursa configurației |
| `/devices` (sau `/pci`) | Enumeră arborele complet PCIe (toți producătorii/arhitecturile GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & Pointer |
| `/gpu` / `/gpu status` | Inspectează toate GPU-urile detectate, generația/lățimea PCIe, dimensiunile 6-BAR ACPI, ReBAR, GOP carve-out, pool-ul VRAM verificat și statisticile DMA |
| `/gpu auto\|vram\|off` | Comută modul universal GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: streaming live burst-DMA în VRAM-ul fizic al GPU-ului, `off`: CPU) |
| `/gpu bench` | Rulează benchmark live pentru lățimea de bandă de citire/scriere PCIe DMA a VRAM-ului fizic GPU + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Enumeră toate dispozitivele USB conectate prin `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, tastatură/mouse/tabletă HID, stocare în masă, hub, audio) |
| `/usb rescan` | Reconectează toate controllerele gazdă PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) și montează la cald unitățile USB FAT32 și dispozitivele HID nou conectate fără repornire |
| `/input` / `/input status` | Inspectează starea tastaturii (`InputEx`/Modifiers/LEDs/History/Tab), mouse/tactil (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX și PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Controlează fallback-ul hardware Ring-0 `i8042` (`0x60`/`0x64`) pentru tastatura PS/2 Scancode Set 1 și mouse-ul Aux IntelliMouse pe 3/4 octeți |
| `/input serial auto\|on\|off` | Controlează intrarea directă Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Setează LED-urile fizice CapsLock / NumLock / ScrollLock ale tastaturii (`0` sau `1`) prin `SimpleTextInputEx::SetState` |
| `/time` | Citește ceasul hardware în timp real (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Listează toate rezoluțiile de afișare UEFI GOP și formatele de pixeli disponibile |
| `/gfx mode N` | Comută live rezoluția de afișare la modul GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Schimbă live tema interfeței (sau faceți clic pe `[Theme]` în bara de instrumente HUD) |
| `/gfx scale 1\|2` | Comută scalarea 1x / 2x pentru fontul bitmap HiDPI și HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Controlează sunetul bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Listează (sau rescanează la cald) toate modelele `.gguf` și `.photon` pe volumele UEFI FAT32 |
| `/load N` | Încarcă modelul `#N` în RAM bare-metal (folosește `BareSession::try_new` cu tratare de erori) |
| `/kv f32\|q8` | Comută precizia cache-ului KV (`f32` sau `q8` pe 8 biți) |
| `/temp F` / `/max N` | Setează temperatura de eșantionare (`0.0` = greedy) și numărul maxim de tokenuri generate |
| `/smp on\|off` | Activează sau dezactivează inferența multi-core SMP prin `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Curăță cache-ul KV al conversației |
| `/bench` | Rulează un microbenchmark bare-metal pentru SIMD și memorie |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Gestionează fișierele RAMFS din memorie (salvate persistent cu `/save`) |
| `/eval EXPR` / `/run F` | Execută expresii NanoScript sau scripturi RAMFS în micro-VM-ul Ring-0 |
| `/agent <goal>` | Rulează bucla autonomă bare-metal LLM cu acțiuni hardware/RAMFS `[TOOL:...]` |
| `/config` | Afișează configurația activă (format `INI` și sursă) |
| `/save` | Salvează persistent setările atât în ESP `\EFI\nanojsllm\config.ini`, cât și în UEFI NVRAM, și salvează RAMFS în `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Reîncarcă setările din ESP / NVRAM (aplică `gfx_mode`, tema, scalarea, audio și cuantizarea KV) |
| `/factory-reset` | Șterge configurația ESP + UEFI NVRAM și reaplică valorile implicite adaptate hardware-ului |
| `/hotload <path.efi>` | Încarcă în lanț (chainload) un alt binar `.efi` direct, fără repornire |
| `/clear` / `/reboot` / `/shutdown` | Curăță ecranul, repornire caldă sau oprire ACPI prin `ResetSystem` |

## Configurație persistentă (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Rularea `/save` scrie atât fișierul editabil `\EFI\nanojsllm\config.ini` pe partiția FAT32 ESP, cât și o înregistrare binară verificată cu CRC32 în memoria UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). De asemenea, puteți pre-edita `\EFI\nanojsllm\config.ini` dintr-un alt sistem de operare înainte de bootare:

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

## Note & Depanare

- Secure Boot: Binarele personalizate nesemnate `BOOTX64.EFI` necesită dezactivarea Secure Boot în setările UEFI (sau auto-semnarea cu propria cheie MOK / db).
- Ieșire duală: Pe mașinile cu framebuffer GOP, ieșirea este randată simultan pe ecran (cu bare HUD RAM/KV) și pe portul serial COM1 (`0x3F8`, 115200 8N1) pentru depanare headless.
- Modele mari & RAM: Asigurați-vă că mașina sau VM-ul dispune de suficientă memorie RAM pentru fișierul modelului plus cache-ul KV. Dacă alocarea KV eșuează pentru un model, comutați la `/kv q8` înainte de încărcare.
- Limita de 4 GiB per fișier în FAT32: Fișierele individuale de pe un ESP FAT32 trebuie să fie strict mai mici de `4 GiB - 1` (`4,294,967,295` octeți).
