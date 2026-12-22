# NanoJSLLM-UEFI (Betriebssystemfreier, selbstanpassender Bare-Metal-KI-Computer)

Sprachen: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | Deutsch | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI (`uefi/`) ist eine eigenständige `#![no_std]` `#![no_main]` Zero-Crate-UEFI-PE32+-Anwendung in reinem Rust (`BOOTX64.EFI`, 748.0 KB, `Subsystem=10 EFI_APPLICATION`, 0 OS-DLL-Importe), die jeden x86_64-UEFI-PC oder jede VM sofort in einen lokalen KI-Computer verwandelt — ohne Linux, ohne Windows, ohne libc, ohne Chrome, ohne Node.js, mit universeller herstellerübergreifender Bare-Metal-PCIe-GPU-Unterstützung (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple und jede PCIe-`0x03`/`0x12`-GPU/Beschleunigerkarte) sowie einheitlicher Bare-Metal-Unterstützung für Tastatur (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Maus/Touchscreen (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) und USB (`EFI_USB_IO_PROTOCOL` Live-Enumeration + USB-Hot-Plug-Rescan nach dem Booten).

## Schnellstart: 3 Möglichkeiten zum Booten

### 1. Echter x86_64-PC über USB-Stick

Voraussetzungen: 64-Bit-x86_64-PC mit UEFI-Firmware (UEFI 2.x+), Secure Boot in den BIOS-/UEFI-Einstellungen deaktiviert.

Option A — Einfaches FAT32-Dateikopieren (am einfachsten; funktioniert mit jedem vorhandenen FAT32-USB-Stick):
1. Formatieren Sie einen USB-Stick als `FAT32`.
2. Kopieren Sie die vorgefertigte EFI-Binärdatei genau an diesen Pfad:
   `\EFI\BOOT\BOOTX64.EFI` (aus `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Erstellen Sie einen Ordner `\models\` im Stammverzeichnis des USB-Sticks und legen Sie dort beliebige `.gguf`- oder `.photon`-Modelldateien ab (jede Datei bis zu 4 GiB - 1 aufgrund des FAT32-Limits).
4. Optional: Kopieren oder bearbeiten Sie `\EFI\nanojsllm\config.ini` für Standardeinstellungen.
5. Starten Sie Ihren PC neu, öffnen Sie das UEFI-Bootmenü (`F12` / `F8` / `Esc` / `Del`) und wählen Sie Ihren USB-Stick aus.

Option B — Direktes Raw-Disk-Image (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Schreiben Sie `dist/uefi/nanojsllm-uefi.img` mit Rufus (DD-Image-Modus) oder balenaEtcher direkt auf einen USB-Stick.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Warnung: Das direkte Raw-Schreiben löscht den Ziel-USB-Stick vollständig. Überprüfen Sie den Zielgerätepfad unbedingt doppelt.

### 2. QEMU + OVMF Virtuelle Maschine (Windows / Linux / macOS)

Booten Sie das vorgefertigte GPT+FAT32-ESP-Image (`dist/uefi/nanojsllm-uefi.img`) auf echter OVMF-UEFI-Firmware mit aktiviertem AVX2+FMA+F16C und SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Headless- / rein serieller Modus (kein GUI-Fenster erforderlich)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker-Einzeiler für Live-UEFI-Tests (ohne Host-Einrichtung)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Eigene Modelle bauen & bündeln (100% Zero-Node Pure-Rust)

Verwenden Sie `nanojsllm-shell --build-uefi`, um `BOOTX64.EFI` für `x86_64-unknown-uefi` zu kompilieren, dessen PE32+-Header zu verifizieren (0 OS-Importe, gültige `.reloc`), ein Protective-MBR + Primary/Backup-GPT + FAT32-ESP-Image zu erzeugen und CRC32, FAT1==FAT2, LFN sowie SHA-256-Prüfsummen im Streaming zu verifizieren:

```bash
# 1. UEFI-Rust-Target einmalig installieren (erfordert rustup)
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + bootfähiges GPT/FAT32-ESP-Image bauen (bündelt standardmäßig model/js-nano.q4_0.gguf, falls vorhanden)
./nanojsllm-shell --build-uefi

# 3. Bestimmte eigene GGUF- / PHOTON-Modelle in dist/uefi/nanojsllm-uefi.img bündeln
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. ESP-Image neu packen, ohne BOOTX64.EFI neu zu kompilieren (unter 1 Sekunde)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. In der Win32-GUI-App einfach in der Adressleiste eingeben:
#    nano://uefi
```

Führen Sie die `#![no_std]`-Unit-Testsuite aus (Mathematik, 17-Dtype AVX2+FMA+F16C SIMD, 2-Zeilen-Mikrokernel, FlashAttention-2, selbstanpassende DeviceHub-/GFX-/Audio-Treiber, NVRAM/RAMFS und echte GGUF-Inferenz):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktive Ring-0-Konsole & Slash-Befehle

Nach dem Booten schaltet NanoJSLLM-UEFI automatisch Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`) frei, initialisiert SMP-Kerne (`EFI_MP_SERVICES_PROTOCOL`), erkennt PCIe-/GOP-/Audio-/Pointer-Hardware, lädt `\EFI\nanojsllm\config.ini` + UEFI-NVRAM, stellt `\EFI\nanojsllm\ramfs.pak` wieder her und lädt automatisch das erste (oder als `default_model` gespeicherte) Modell aus `\models\`.

Geben Sie einen beliebigen Prompt direkt bei `nano-uefi> ` zum Chatten ein oder nutzen Sie die integrierten Ring-0-Befehle:

| Befehl | Beschreibung |
| --- | --- |
| `/help` | Alle Ring-0-Befehle anzeigen |
| `/sys` | CPU, Ring-0 AVX2/FMA/F16C-Status, SMP-Kerne, RAM, GOP, Audio und Konfigurationsquelle anzeigen |
| `/devices` (oder `/pci`) | Vollständigen PCIe-Baum (alle GPU-Hersteller/-Architekturen, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & Pointer auflisten |
| `/gpu` / `/gpu status` | Alle erkannten GPUs, PCIe-Gen/-Breite, 6-BAR-ACPI-Größen, ReBAR, GOP-Carve-out, verifizierten VRAM-Pool & DMA-Statistiken prüfen |
| `/gpu auto\|vram\|off` | Universellen GPU-Modus umschalten (`auto`: EFI Compute / VRAM+SIMD, `vram`: Live-Burst-DMA-Streaming im physischen GPU-VRAM, `off`: CPU) |
| `/gpu bench` | Live-PCIe-DMA-Lese-/Schreibbandbreite im physischen GPU-VRAM + Tiled Batch-4 GEMM-Benchmark ausführen |
| `/usb` / `/usb status` | Alle verbundenen USB-Geräte über `EFI_USB_IO_PROTOCOL` auflisten (`VID:PID`, USB 1.1/2.0/3.x, HID-Tastatur/Maus/Tablet, Massenspeicher, Hub, Audio) |
| `/usb rescan` | Alle PCIe-USB-Host-Controller (`xHCI`/`EHCI`/`OHCI`/`UHCI`) neu verbinden und neu eingesteckte FAT32-USB-Laufwerke & HID-Geräte ohne Neustart hot-mounten |
| `/input` / `/input status` | Status von Tastatur (`InputEx`/Modifikatoren/LEDs/Verlauf/Tab), Maus/Touch (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX und PS/2 `i8042` prüfen |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ring-0-`i8042`-Hardware-Fallback (`0x60`/`0x64`) für PS/2 Scancode Set 1-Tastatur & 3/4-Byte-Aux-IntelliMouse steuern |
| `/input serial auto\|on\|off` | Direkte Ring-0-COM1-UART-Eingabe (`0x3F8`) UTF-8 / ANSI VT100 steuern |
| `/input leds C N S` | Physische Tastatur-LEDs für CapsLock / NumLock / ScrollLock (`0` oder `1`) über `SimpleTextInputEx::SetState` setzen |
| `/time` | Hardware-Echtzeituhr auslesen (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Alle verfügbaren UEFI-GOP-Bildschirmauflösungen und Pixelformate auflisten |
| `/gfx mode N` | Live-Bildschirmauflösung auf GOP-Modus `#N` umschalten |
| `/gfx theme obsidian\|warm\|amber\|next` | UI-Farbschema im laufenden Betrieb wechseln (oder in der HUD-Symbolleiste auf `[Theme]` klicken) |
| `/gfx scale 1\|2` | 1x- / 2x-HiDPI-Bitmap-Schrift- und HUD-Skalierung umschalten |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Bare-Metal-Audio über Intel HDA MMIO / PIT PC Speaker steuern |
| `/models` / `/models rescan` | Alle erkannten `.gguf`- und `.photon`-Modelle auf UEFI-FAT32-Volumes auflisten (oder per Hot-Plug neu scannen) |
| `/load N` | Modell `#N` in den Bare-Metal-RAM laden (verwendet fehlertolerantes `BareSession::try_new`) |
| `/kv f32\|q8` | KV-Cache-Präzision umschalten (`f32` oder 8-Bit `q8`) |
| `/temp F` / `/max N` | Sampling-Temperatur (`0.0` = greedy) und maximale Anzahl generierter Tokens festlegen |
| `/smp on\|off` | Multi-Core-SMP-Inferenz über `EFI_MP_SERVICES_PROTOCOL` ein-/ausschalten |
| `/reset` | KV-Cache der Konversation leeren |
| `/bench` | Bare-Metal-SIMD-/Speicher-Mikrobenchmark ausführen |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Dateien im Arbeitsspeicher-RAMFS verwalten (werden mit `/save` gespeichert) |
| `/eval EXPR` / `/run F` | NanoScript-Ausdrücke oder RAMFS-Skripte in der Ring-0-Mikro-VM ausführen |
| `/agent <goal>` | Autonome Bare-Metal-LLM-Schleife mit `[TOOL:...]` Hardware-/RAMFS-Aktionen ausführen |
| `/config` | Aktive Konfiguration ausgeben (`INI`-Format und Quelle) |
| `/save` | Einstellungen sowohl in ESP `\EFI\nanojsllm\config.ini` + UEFI-NVRAM sichern als auch RAMFS in `\EFI\nanojsllm\ramfs.pak` speichern |
| `/reload` | Einstellungen aus ESP / NVRAM neu laden (wendet `gfx_mode`, Theme, Skalierung, Audio und KV-Quantisierung an) |
| `/factory-reset` | ESP-Konfiguration + UEFI-NVRAM löschen und hardwareangepasste Standardwerte wiederherstellen |
| `/hotload <path.efi>` | Eine andere `.efi`-Binärdatei direkt ohne Neustart nachladen (Chainload) |
| `/clear` / `/reboot` / `/shutdown` | Bildschirm leeren, Warmstart oder ACPI-Ausschalten über `ResetSystem` |

## Persistente Konfiguration (`\EFI\nanojsllm\config.ini` & UEFI-NVRAM)

Das Ausführen von `/save` schreibt sowohl eine menschenlesbare `\EFI\nanojsllm\config.ini` auf die FAT32-ESP als auch einen CRC32-verifizierten Binärdatensatz in das UEFI-SPI-Flash-NVRAM (`GUID_NANOJSLLM_CONFIG`). Sie können `\EFI\nanojsllm\config.ini` auch vor dem Booten von einem anderen Betriebssystem aus vorbearbeiten:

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

## Hinweise & Fehlerbehebung

- Secure Boot: Unsignierte benutzerdefinierte `BOOTX64.EFI`-Binärdateien erfordern, dass Secure Boot im UEFI-Setup deaktiviert ist (oder eine eigene Signierung mit Ihrem eigenen MOK-/db-Schlüssel).
- Duale Ausgabe: Auf Geräten mit GOP-Framebuffer wird die Ausgabe gleichzeitig auf dem Bildschirm (mit HUD-RAM-/KV-Balken) und über die serielle Schnittstelle COM1 (`0x3F8`, 115200 8N1) für Headless-Debugging gerendert.
- Große Modelle & RAM: Stellen Sie sicher, dass Ihr Rechner oder Ihre VM über genügend RAM für die Modelldatei plus KV-Cache verfügt. Falls die KV-Zuweisung für ein Modell fehlschlägt, wechseln Sie vor dem Laden zu `/kv q8`.
- FAT32-Dateigrößenlimit von 4 GiB: Einzelne Dateien auf einer FAT32-ESP müssen strikt kleiner als `4 GiB - 1` (`4,294,967,295` Bytes) sein.
