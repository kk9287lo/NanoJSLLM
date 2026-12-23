# NanoJSLLM-UEFI (Bezsystemowy, samoadaptujący się komputer AI bare-metal)

Języki: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | Polski | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) to samodzielna aplikacja UEFI PE32+ typu `#![no_std]` `#![no_main]` w czystym Rust bez zewnętrznych crate'ów (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importów DLL systemu operacyjnego), która zmienia dowolny komputer lub maszynę wirtualną x86_64 z UEFI w natychmiastowy lokalny komputer AI — bez Linuxa, bez Windowsa, bez libc, bez Chrome i bez Node.js. Silnik zapewnia parytet kwantyzacji rozszerzony do `21` bare-metalowych typów `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, a także nowych `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 i `FQ4_G256` dtype 44 z jądrami AVX2/F16C + skalarnymi z twardą ochroną granic oraz bezpieczeństwem NaN dla `d == 0.0`), wstępną tokenizację BPE `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (3-cyfrowe podziały `\p{N}{1,3}`, `ignore_merges`, bajtowy fallback `<0xXX>`) + formatowanie czatu Muse-Glimmer ATEM + SWA/warstwowe RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), kafelkowy `M=8` Q8xQ8 Batched GEMM Prefill, wieloczęściowe GGUF (`-00001-of-0000N.gguf`) omijające limit 4 GiB systemu FAT32, wielokrokową pętlę ReAct `/agent` z automatem gramatycznym Ring-0 (`Ring0ToolGrammar`), leniwe ładowanie zewnętrznej czcionki CJK (`\EFI\nanojsllm\font.bin`), obliczenia wsadowe Ring-0 Intel Gen9-Xe oraz uniwersalną wieloproducencką obsługę GPU PCIe bare-metal (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple oraz dowolnego GPU/akceleratora PCIe `0x03`/`0x12`), a także zunifikowane sterowniki bare-metal klawiatury (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), myszy/ekranu dotykowego (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (wyliczanie na żywo `EFI_USB_IO_PROTOCOL` + ponowne skanowanie hot-plug USB po uruchomieniu), dźwięku i GFX.

## Szybki start: 3 sposoby uruchomienia

### 1. Fizyczny komputer x86_64 przez pendrive USB

Wymagania: 64-bitowy komputer x86_64 z firmware UEFI (UEFI 2.x+) oraz wyłączonym Secure Boot w ustawieniach BIOS/UEFI.

Opcja A — Proste kopiowanie plików FAT32 (najprostsza; działa z dowolnym istniejącym pendrive'em FAT32):
1. Sformatuj pendrive USB w systemie plików `FAT32`.
2. Skopiuj gotowy plik binarny EFI dokładnie pod ścieżkę:
   `\EFI\BOOT\BOOTX64.EFI` (z `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Utwórz katalog `\models\` w katalogu głównym pendrive'a USB i umieść w nim dowolne pliki modeli `.gguf` (pojedyncze lub wieloczęściowe `-00001-of-0000N.gguf` omijające limit 4 GiB systemu FAT32) albo `.photon`.
4. Opcjonalnie: skopiuj lub edytuj `\EFI\nanojsllm\config.ini`, aby ustawić domyślne parametry, oraz umieść `\EFI\nanojsllm\font.bin` do leniwego ładowania zewnętrznej czcionki CJK.
5. Uruchom ponownie komputer, otwórz menu rozruchowe UEFI (`F12` / `F8` / `Esc` / `Del`) i wybierz swój pendrive USB.

Opcja B — Bezpośredni surowy obraz dysku (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Zapisz `dist/uefi/nanojsllm-uefi.img` bezpośrednio na pendrive USB za pomocą programu Rufus (tryb DD Image) lub balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Ostrzeżenie: Zapis surowy całkowicie usuwa zawartość docelowego pendrive'a USB. Dokładnie sprawdź ścieżkę urządzenia docelowego.

### 2. Maszyna wirtualna QEMU + OVMF (Windows / Linux / macOS)

Uruchom zweryfikowany gotowy obraz GPT+FAT32 ESP o rozmiarze `34.04 MB` (`dist/uefi/nanojsllm-uefi.img`) na rzeczywistym firmware UEFI OVMF z włączonymi instrukcjami AVX2+FMA+F16C oraz SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Tryb bez ekranu / wyłącznie port szeregowy (nie wymaga okna GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Test UEFI na żywo jednym poleceniem w Dockerze (bez konfiguracji hosta)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Budowanie i pakowanie własnych modeli (100% Zero-Node Pure-Rust)

Użyj `nanojsllm-shell --build-uefi`, aby skompilować `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) dla celu `x86_64-unknown-uefi`, zweryfikować jego nagłówki PE32+ (0 importów OS, poprawna sekcja `.reloc`), wygenerować zweryfikowany obraz ESP `34.04 MB` z Protective MBR + głównym/zapasowym GPT + FAT32 (`nanojsllm-uefi.img`) oraz strumieniowo zweryfikować CRC32, FAT1==FAT2, LFN i skróty SHA-256:

```bash
# 1. Zainstaluj jednorazowo cel Rust dla UEFI (wymaga rustup)
rustup target add x86_64-unknown-uefi

# 2. Zbuduj BOOTX64.EFI + rozruchowy obraz GPT/FAT32 ESP (domyślnie dołącza model/js-nano.q4_0.gguf, jeśli istnieje)
./nanojsllm-shell --build-uefi

# 3. Zapakuj wybrane własne modele GGUF / PHOTON do `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Przepakuj obraz ESP bez ponownej kompilacji BOOTX64.EFI (poniżej 1 sekundy)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. W aplikacji Win32 GUI wystarczy wpisać w pasku adresu:
#    nano://uefi
```

Uruchom pakiet `13` bare-metalowych testów jednostkowych `#![no_std]` UEFI (`0` ostrzeżeń z `RUSTFLAGS="-D warnings"` w Windows i Linux na `rustc 1.100.1`), obejmujący matematykę, `21` bare-metalowych typów kwantyzacji `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` oraz `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 i `FQ4_G256` dtype 44 z jądrami AVX2/F16C + skalarnymi z ochroną granic i bezpieczeństwem NaN dla `d == 0.0`), kafelkowy `M=8` Q8xQ8 Batched GEMM Prefill, 2-wierszowe mikrojądra, FlashAttention-2, parytet Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, obliczenia wsadowe Ring-0 Intel Gen9-Xe, samoadaptujące się sterowniki DeviceHub/GFX/Audio, NVRAM/RAMFS, rzeczywiste wnioskowanie GGUF oraz 3-warstwowy parytet Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktywna konsola Ring-0 i polecenia ukośnikowe

Po uruchomieniu NanoJSLLM-UEFI automatycznie odblokowuje Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), inicjalizuje rdzenie SMP (`EFI_MP_SERVICES_PROTOCOL`), wykrywa sprzęt PCIe/GOP/Audio/Pointer, wczytuje `\EFI\nanojsllm\config.ini` + UEFI NVRAM, przywraca `\EFI\nanojsllm\ramfs.pak` oraz automatycznie ładuje pierwszy (lub zapisany `default_model`) model z `\models\`.

Wpisz dowolny prompt bezpośrednio po zachęcie `nano-uefi> `, aby rozmawiać, albo użyj wbudowanych poleceń Ring-0:

| Polecenie | Opis |
| --- | --- |
| `/help` | Pokaż wszystkie polecenia Ring-0 |
| `/sys` | Wyświetl CPU, status Ring-0 AVX2/FMA/F16C, rdzenie SMP, RAM, GOP, Audio oraz źródło konfiguracji |
| `/devices` (lub `/pci`) | Wyświetl pełne drzewo PCIe (wszyscy producenci/architektury GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) oraz urządzenie wskazujące |
| `/gpu` / `/gpu status` | Sprawdź wszystkie wykryte GPU, PCIe Gen/szerokość linii, rozmiary 6-BAR ACPI, ReBAR, wydzielenie GOP, zweryfikowaną pulę VRAM i statystyki DMA |
| `/gpu auto\|vram\|off` | Przełącz uniwersalny tryb GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: strumieniowanie burst-DMA na żywo z fizycznej pamięci VRAM GPU, `off`: CPU) |
| `/gpu bench` | Uruchom test przepustowości odczytu/zapisu PCIe DMA fizycznej pamięci VRAM GPU na żywo + test Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Wylicz wszystkie podłączone urządzenia USB przez `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, Klawiatura/Mysz/Tablet HID, Pamięć masowa, Hub, Audio) |
| `/usb rescan` | Połącz ponownie wszystkie kontrolery hosta USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) i zamontuj na gorąco nowo podłączone dyski USB FAT32 oraz urządzenia HID bez ponownego uruchamiania |
| `/input` / `/input status` | Sprawdź stan klawiatury (`InputEx`/Modyfikatory/Diody LED/Historia/Tab), myszy/ekranu dotykowego (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX oraz PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Steruj sprzętowym trybem awaryjnym Ring-0 `i8042` (`0x60`/`0x64`) dla klawiatury PS/2 Scancode Set 1 oraz 3/4-bajtowej myszy Aux IntelliMouse |
| `/input serial auto\|on\|off` | Steruj bezpośrednim wejściem Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Ustaw diody LED CapsLock / NumLock / ScrollLock na fizycznej klawiaturze (`0` lub `1`) przez `SimpleTextInputEx::SetState` |
| `/time` | Odczytaj sprzętowy zegar czasu rzeczywistego (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Wyświetl wszystkie dostępne rozdzielczości UEFI GOP i formaty pikseli |
| `/gfx mode N` | Przełącz na żywo rozdzielczość ekranu na tryb GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Przełącz motyw interfejsu na żywo (lub kliknij `[Theme]` na pasku narzędzi HUD) |
| `/gfx scale 1\|2` | Przełącz skalowanie 1x / 2x bitmapowej czcionki HiDPI i HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Steruj dźwiękiem bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Wyświetl (lub przeskanuj ponownie po podłączeniu) wszystkie modele `.gguf` i `.photon` na woluminach UEFI FAT32 |
| `/load N` | Załaduj model `#N` do pamięci RAM bare-metal (używa bezpiecznego wobec błędów `BareSession::try_new`) |
| `/kv f32\|q8` | Przełącz precyzję pamięci podręcznej KV (`f32` lub 8-bitowe `q8`) |
| `/temp F` / `/max N` | Ustaw temperaturę próbkowania (`0.0` = zachłanne) i maksymalną liczbę generowanych tokenów |
| `/smp on\|off` | Włącz/wyłącz wielordzeniowe wnioskowanie SMP przez `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Wyczyść pamięć podręczną KV rozmowy |
| `/bench` | Uruchom mikrobenchmark bare-metal SIMD/pamięci |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Zarządzaj plikami RAMFS w pamięci (utrwalanymi przy `/save`) |
| `/eval EXPR` / `/run F` | Wykonuj wyrażenia NanoScript lub skrypty RAMFS w mikro-VM Ring-0 |
| `/agent <goal>` | Uruchom autonomiczną wielokrokową pętlę ReAct LLM bare-metal z automatem gramatycznym Ring-0 (`Ring0ToolGrammar`, do 6 kroków, trwałe KV, natychmiastowe zatrzymanie na `]`) i akcjami sprzętowymi/RAMFS `[TOOL:...]` |
| `/config` | Wyświetl aktywną konfigurację (format `INI` i źródło) |
| `/save` | Zapisz ustawienia zarówno do ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM, jak i RAMFS do `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Przeładuj ustawienia z ESP / NVRAM (stosuje `gfx_mode`, motyw, skalę, audio i kwantyzację KV) |
| `/factory-reset` | Wyczyść konfigurację ESP + UEFI NVRAM i przywróć domyślne wartości dopasowane do sprzętu |
| `/hotload <path.efi>` | Załaduj łańcuchowo inny plik binarny `.efi` bezpośrednio bez ponownego uruchamiania |
| `/mascot` (lub `/bird` / `/logo`) | Wyświetl wbudowaną 48-kolorową pixel-artową kartę powitalną maskotki Niebieskiego Ptaka 32x32 bez alokacji (również klikalną w lewym górnym rogu HUD) |
| `/clear` / `/reboot` / `/shutdown` | Wyczyść ekran, uruchom ponownie na ciepło lub wyłącz zasilanie ACPI przez `ResetSystem` |

## Trwała konfiguracja (`\EFI\nanojsllm\config.ini` i UEFI NVRAM)

Wykonanie `/save` zapisuje zarówno czytelny i edytowalny plik `\EFI\nanojsllm\config.ini` na partycji FAT32 ESP, jak i zweryfikowany sumą CRC32 rekord binarny w UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Możesz również wcześniej edytować `\EFI\nanojsllm\config.ini` z poziomu innego systemu operacyjnego przed rozruchem:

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

## Uwagi i rozwiązywanie problemów

- Secure Boot: Niepodpisane własne pliki binarne `BOOTX64.EFI` wymagają wyłączenia Secure Boot w ustawieniach UEFI (lub samodzielnego podpisania własnym kluczem MOK / db).
- Podwójne wyjście: Na komputerach z buforem ramki GOP wyjście jest wyświetlane jednocześnie na ekranie (z paskami HUD RAM/KV) oraz na porcie szeregowym COM1 (`0x3F8`, 115200 8N1) na potrzeby debugowania bez monitora.
- Duże modele i pamięć RAM: Upewnij się, że komputer lub maszyna wirtualna ma wystarczającą ilość RAM dla pliku modelu oraz pamięci podręcznej KV. Jeśli alokacja KV dla modelu nie powiedzie się, przed jego załadowaniem przełącz się na `/kv q8`.
- Limit pliku 4 GiB w FAT32: Pojedyncze pliki na partycji FAT32 ESP muszą być ściśle mniejsze niż `4 GiB - 1` (`4,294,967,295` bajtów), natomiast większe modele bezproblemowo omijają ten limit dzięki wieloczęściowym plikom GGUF (`-00001-of-0000N.gguf`).
