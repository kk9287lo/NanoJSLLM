# NanoJSLLM-UEFI (Calculator AI Bare-Metal auto-adaptiv fără sistem de operare)

Limbi: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | Română | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) este o aplicație UEFI PE32+ autonomă în Pure-Rust `#![no_std]` `#![no_main]` fără crate-uri externe (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importuri OS DLL) care transformă orice PC x86_64 cu UEFI sau mașină virtuală într-un calculator AI local instantaneu — fără Linux, fără Windows, fără libc, fără Chrome și fără Node.js. Oferă paritate de cuantizare extinsă la `21` de tipuri bare-metal `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, plus noile `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 și `FQ4_G256` dtype 44 cu nuclee AVX2/F16C + scalare protejate la limite și sigure la NaN pentru `d == 0.0`), pre-tokenizare BPE `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (împărțiri pe 3 cifre `\p{N}{1,3}`, `ignore_merges`, fallback la nivel de octet `<0xXX>`) + formatare de chat Muse-Glimmer ATEM + RoPE SWA/per-strat (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), prefill Batched GEMM Q8xQ8 în blocuri `M=8`, încărcare GGUF multi-shard (`-00001-of-0000N.gguf`) care depășește limita de 4 GiB a FAT32, buclă ReAct în mai mulți pași `/agent` cu FSM de gramatică Ring-0 (`Ring0ToolGrammar`), încărcare leneșă a fontului CJK extern (`\EFI\nanojsllm\font.bin`), calcul batch Ring-0 Intel Gen9-Xe și suport universal bare-metal pentru GPU-uri PCIe de la mai mulți producători (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple și orice GPU/accelerator PCIe `0x03`/`0x12`), precum și drivere unificate bare-metal pentru tastatură (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), mouse/ecran tactil (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (enumerare live `EFI_USB_IO_PROTOCOL` + rescanare USB hot-plug după bootare), Audio și GFX.

## Pornire rapidă: 3 moduri de bootare

### 1. PC real x86_64 prin unitate flash USB

Cerințe: PC x86_64 pe 64 de biți cu firmware UEFI (UEFI 2.x+), cu Secure Boot dezactivat în setările BIOS/UEFI.

Opțiunea A — Copiere simplă de fișiere pe FAT32 (cea mai simplă; funcționează cu orice stick USB FAT32 existent):
1. Formatați o unitate flash USB ca `FAT32`.
2. Copiați binarul EFI precompilat la calea exactă:
   `\EFI\BOOT\BOOTX64.EFI` (din `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Creați un folder `\models\` în rădăcina unității USB și puneți în interior orice fișiere de model `.gguf` (fișier unic sau multi-shard `-00001-of-0000N.gguf` care depășește limita de 4 GiB a FAT32) sau `.photon`.
4. Opțional: copiați sau editați `\EFI\nanojsllm\config.ini` pentru setările implicite și plasați `\EFI\nanojsllm\font.bin` pentru încărcarea leneșă a fontului CJK extern.
5. Reporniți PC-ul, deschideți meniul de boot UEFI (`F12` / `F8` / `Esc` / `Del`) și selectați unitatea USB.

Opțiunea B — Scriere directă a imaginii raw de disc (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Scrieți `dist/uefi/nanojsllm-uefi.img` direct pe un stick USB folosind Rufus (modul DD Image) sau balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Avertisment: Scrierea raw șterge complet unitatea USB țintă. Verificați de două ori calea dispozitivului țintă.

### 2. Mașină virtuală QEMU + OVMF (Windows / Linux / macOS)

Bootați imaginea precompilată și verificată de `34.04 MB` GPT+FAT32 ESP (`dist/uefi/nanojsllm-uefi.img`) pe firmware UEFI OVMF real cu AVX2+FMA+F16C și SMP activate:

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

Folosiți `nanojsllm-shell --build-uefi` pentru a compila `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) pentru `x86_64-unknown-uefi`, a verifica antetele PE32+ (0 importuri OS, `.reloc` valid), a genera imaginea verificată de `34.04 MB` Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`) și a verifica în streaming sumele CRC32, FAT1==FAT2, LFN și SHA-256:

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

Rulați suita de `13` teste unitare bare-metal UEFI `#![no_std]` (`0` avertismente cu `RUSTFLAGS="-D warnings"` pe Windows și Linux `rustc 1.100.1`), care verifică matematica, `21` de tipuri bare-metal de cuantizare `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, precum și `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 și `FQ4_G256` dtype 44 cu nuclee AVX2/F16C + scalare protejate la limite și sigure la NaN pentru `d == 0.0`), prefill Batched GEMM Q8xQ8 în blocuri `M=8`, micronuclee pe 2 rânduri, FlashAttention-2, paritatea Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, calcul batch Ring-0 Intel Gen9-Xe, drivere auto-adaptive DeviceHub/GFX/Audio, NVRAM/RAMFS, inferență GGUF reală și paritatea pe 3 straturi Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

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
| `/agent <goal>` | Rulează bucla autonomă ReAct în mai mulți pași bare-metal LLM cu FSM de gramatică Ring-0 (`Ring0ToolGrammar`, până la 6 pași, KV persistent, oprire imediată la `]`) și acțiuni hardware/RAMFS `[TOOL:...]` |
| `/config` | Afișează configurația activă (format `INI` și sursă) |
| `/save` | Salvează persistent setările atât în ESP `\EFI\nanojsllm\config.ini`, cât și în UEFI NVRAM, și salvează RAMFS în `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Reîncarcă setările din ESP / NVRAM (aplică `gfx_mode`, tema, scalarea, audio și cuantizarea KV) |
| `/factory-reset` | Șterge configurația ESP + UEFI NVRAM și reaplică valorile implicite adaptate hardware-ului |
| `/hotload <path.efi>` | Încarcă în lanț (chainload) un alt binar `.efi` direct, fără repornire |
| `/mascot` (sau `/bird` / `/logo`) | Afișează cardul splash integrat pixel-art 32x32 în 48 de culori fără alocări cu mascota Pasărea Albastră (de asemenea clicabil în stânga-sus în HUD) |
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
- Limita de 4 GiB per fișier în FAT32: Fișierele individuale de pe un ESP FAT32 trebuie să fie strict mai mici de `4 GiB - 1` (`4,294,967,295` octeți), însă modelele mai mari depășesc fără probleme această limită prin fișiere GGUF multi-shard (`-00001-of-0000N.gguf`).
