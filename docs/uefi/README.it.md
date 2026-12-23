# NanoJSLLM-UEFI (Computer IA Bare-Metal Auto-Adattivo senza Sistema Operativo)

Lingue: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | Italiano | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) è un'applicazione UEFI PE32+ autonoma in Rust puro `#![no_std]` `#![no_main]` a zero crate (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importazioni DLL di sistema operativo) che trasforma qualsiasi PC o macchina virtuale x86_64 con UEFI in un computer IA locale istantaneo — senza Linux, senza Windows, senza libc, senza Chrome e senza Node.js. Offre parità di quantizzazione su `21` tipi di dati `#![no_std]` bare-metal (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, includendo ora `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 e `FQ4_G256` dtype 44 con kernel AVX2/F16C e scalari protetti sui limiti e sicuri contro NaN quando `d == 0.0`), pre-tokenizzazione BPE `#![no_std]` per `"llama4"`/`"joyai-llm"`/`"llama3"` (suddivisioni numeriche a 3 cifre `\p{N}{1,3}`, `ignore_merges`, fallback di byte `<0xXX>`) + formattazione chat Muse-Glimmer ATEM + RoPE SWA/per livello (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), prefill Batched GEMM Q8xQ8 a tasselli `M=8`, ciclo ReAct multi-step `/agent` con FSM grammaticale Ring-0 (`Ring0ToolGrammar`), caricamento GGUF multi-shard (`-00001-of-0000N.gguf`) che supera il limite di 4 GiB di FAT32, caricamento differito di font CJK esterno (`\EFI\nanojsllm\font.bin`), calcolo batch Ring-0 Intel Gen9-Xe, driver bare-metal universali multi-produttore per GPU PCIe (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple e qualsiasi GPU/acceleratore PCIe `0x03`/`0x12`), e driver bare-metal unificati HID/USB/PS2/Audio/GFX per Tastiera (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Mouse/Touchscreen (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) e USB (enumerazione live `EFI_USB_IO_PROTOCOL` + riscansione hot-plug USB dopo il boot).

## Avvio rapido: 3 modi per effettuare il boot

### 1. PC x86_64 reale tramite chiavetta USB

Requisiti: PC x86_64 a 64 bit con firmware UEFI (UEFI 2.x+), Secure Boot disabilitato nelle impostazioni BIOS/UEFI.

Opzione A — Semplice copia di file su FAT32 (la più semplice; funziona con qualsiasi chiavetta USB FAT32 esistente):
1. Formatta una chiavetta USB in `FAT32`.
2. Copia il binario EFI precompilato nel percorso esatto:
   `\EFI\BOOT\BOOTX64.EFI` (da `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Crea una cartella `\models\` nella radice della chiavetta USB e inserisci al suo interno qualsiasi file di modello `.gguf` (file singolo o multi-shard `-00001-of-0000N.gguf` per superare il limite FAT32 di 4 GiB) o `.photon`.
4. Opzionale: copia o modifica `\EFI\nanojsllm\config.ini` per le impostazioni predefinite, e posiziona un font CJK esterno in `\EFI\nanojsllm\font.bin` per il caricamento differito dei caratteri CJK.
5. Riavvia il PC, apri il menu di avvio UEFI (`F12` / `F8` / `Esc` / `Del`) e seleziona la tua chiavetta USB.

Opzione B — Immagine disco raw diretta (`dist/uefi/nanojsllm-uefi.img`, immagine GPT+FAT32 ESP verificata da `34.04 MB`):
- Windows: Scrivi `dist/uefi/nanojsllm-uefi.img` direttamente su una chiavetta USB usando Rufus (modalità Immagine DD) o balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Attenzione: La scrittura raw cancella completamente la chiavetta USB di destinazione. Controlla due volte il percorso del dispositivo di destinazione.

### 2. Macchina virtuale QEMU + OVMF (Windows / Linux / macOS)

Avvia l'immagine ESP GPT+FAT32 precompilata (`dist/uefi/nanojsllm-uefi.img`) su vero firmware UEFI OVMF con AVX2+FMA+F16C e SMP abilitati:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Modalità headless / solo seriale (nessuna finestra grafica richiesta)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Test UEFI live con un solo comando Docker (nessuna configurazione sull'host)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Compilazione e impacchettamento dei propri modelli (100% Zero-Node Pure-Rust)

Usa `nanojsllm-shell --build-uefi` per compilare `BOOTX64.EFI` per `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), verificare i suoi header PE32+ (0 importazioni OS, `.reloc` valida), generare un'immagine verificata Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`, `34.04 MB`) e verificare in streaming CRC32, FAT1==FAT2, LFN e digest SHA-256:

```bash
# 1. Installa una sola volta il target Rust per UEFI (richiede rustup)
rustup target add x86_64-unknown-uefi

# 2. Compila BOOTX64.EFI + immagine ESP GPT/FAT32 avviabile (include per impostazione predefinita model/js-nano.q4_0.gguf se presente)
./nanojsllm-shell --build-uefi

# 3. Includi modelli GGUF / PHOTON personalizzati in dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Ricrea l'immagine ESP senza ricompilare BOOTX64.EFI (meno di 1 secondo)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Nell'app Win32 GUI, inserisci semplicemente nella barra degli indirizzi:
#    nano://uefi
```

Esegui la suite verificata di test unitari `#![no_std]` (`13` test unitari UEFI bare-metal, `0` avvisi con `RUSTFLAGS="-D warnings"` su Windows e Linux con `rustc 1.100.1`): matematica, parità di quantizzazione per `21` dtype (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 e `FQ4_G256` dtype 44 con kernel AVX2/F16C + scalari protetti sui limiti e NaN-safe quando `d == 0.0`), prefill Batched GEMM Q8xQ8 a tasselli `M=8`, microkernel a 2 righe, FlashAttention-2, parità Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, driver auto-adattivi DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + calcolo batch Ring-0 Intel Gen9-Xe, NVRAM/RAMFS, inferenza GGUF reale e parità Golden Logits a 3 livelli (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Console interattiva Ring-0 e comandi slash

Dopo l'avvio, NanoJSLLM-UEFI sblocca automaticamente Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), inizializza i core SMP (`EFI_MP_SERVICES_PROTOCOL`), rileva l'hardware PCIe/GOP/Audio/Pointer, carica `\EFI\nanojsllm\config.ini` + UEFI NVRAM, ripristina `\EFI\nanojsllm\ramfs.pak` e carica automaticamente il primo modello (o `default_model` salvato) da `\models\`.

Digita qualsiasi prompt direttamente al prompt `nano-uefi> ` per chattare, oppure usa i comandi Ring-0 integrati:

| Comando | Descrizione |
| --- | --- |
| `/help` | Mostra tutti i comandi Ring-0 |
| `/sys` | Mostra CPU, stato Ring-0 AVX2/FMA/F16C, core SMP, RAM, GOP, Audio e sorgente della configurazione |
| `/devices` (o `/pci`) | Enumera l'intero albero PCIe (tutti i produttori/architetture GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) e Pointer |
| `/gpu` / `/gpu status` | Ispeziona tutte le GPU rilevate, generazione/ampiezza PCIe, dimensioni ACPI 6-BAR, ReBAR, carve-out GOP, pool VRAM verificato e statistiche DMA |
| `/gpu auto\|vram\|off` | Cambia modalità GPU universale (`auto`: EFI Compute / VRAM+SIMD, `vram`: streaming burst-DMA live su VRAM fisica della GPU, `off`: CPU) |
| `/gpu bench` | Esegue benchmark live della larghezza di banda DMA PCIe in lettura/scrittura su VRAM fisica della GPU + GEMM a tasselli Batch-4 |
| `/usb` / `/usb status` | Enumera tutti i dispositivi USB connessi tramite `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, tastiera/mouse/tavoletta HID, archiviazione di massa, hub, audio) |
| `/usb rescan` | Riconnette tutti i controller host USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) e monta a caldo unità USB FAT32 e dispositivi HID appena collegati senza riavviare |
| `/input` / `/input status` | Ispeziona lo stato di Tastiera (`InputEx`/Modificatori/LED/Cronologia/Tab), Mouse/Touch (`SimplePointer` + `AbsolutePointer`), ricezione COM1 VT100 e PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Controlla il fallback hardware Ring-0 `i8042` (`0x60`/`0x64`) per tastiera PS/2 Scancode Set 1 e mouse Aux IntelliMouse a 3/4 byte |
| `/input serial auto\|on\|off` | Controlla l'input diretto Ring-0 tramite UART COM1 (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Imposta i LED fisici della tastiera CapsLock / NumLock / ScrollLock (`0` o `1`) tramite `SimpleTextInputEx::SetState` |
| `/time` | Legge l'orologio hardware in tempo reale (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Elenca tutte le risoluzioni video UEFI GOP e i formati pixel disponibili |
| `/gfx mode N` | Cambia la risoluzione dello schermo in tempo reale alla modalità GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Cambia il tema dell'interfaccia in tempo reale (o clicca `[Theme]` nella barra HUD) |
| `/gfx scale 1\|2` | Alterna la scalatura HiDPI 1x / 2x del font bitmap e dell'HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Controlla l'audio bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Elenca (o riscansiona hot-plug) tutti i modelli `.gguf` e `.photon` rilevati sui volumi UEFI FAT32 |
| `/load N` | Carica il modello `#N` nella RAM bare-metal (usa `BareSession::try_new` con gestione degli errori) |
| `/kv f32\|q8` | Cambia la precisione della cache KV (`f32` oppure `q8` a 8 bit) |
| `/temp F` / `/max N` | Imposta la temperatura di campionamento (`0.0` = greedy) e il numero massimo di token generati |
| `/smp on\|off` | Attiva o disattiva l'inferenza SMP multi-core tramite `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Svuota la cache KV della conversazione |
| `/bench` | Esegue il microbenchmark SIMD/memoria bare-metal |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Gestisce i file nel RAMFS in memoria (salvati su disco con `/save`) |
| `/eval EXPR` / `/run F` | Esegue espressioni NanoScript o script RAMFS nella micro-VM Ring-0 |
| `/agent <goal>` | Esegue un ciclo ReAct LLM autonomo multi-step bare-metal con FSM grammaticale Ring-0 (`Ring0ToolGrammar`) e azioni hardware/RAMFS `[TOOL:...]` |
| `/config` | Stampa la configurazione attiva (formato `INI` e sorgente) |
| `/save` | Salva le impostazioni sia su ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM sia il RAMFS su `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Ricarica le impostazioni da ESP / NVRAM (applica `gfx_mode`, tema, scala, audio e quantizzazione KV) |
| `/factory-reset` | Cancella la configurazione ESP + UEFI NVRAM e riapplica i valori predefiniti adattati all'hardware |
| `/hotload <path.efi>` | Esegue il chainload diretto di un altro binario `.efi` senza riavviare |
| `/mascot` (o `/bird` / `/logo`) | Mostra la scheda integrata `32x32` a 48 colori e zero allocazioni della mascotte pixel-art Uccellino Blu (cliccabile anche in alto a sinistra nell'HUD) |
| `/clear` / `/reboot` / `/shutdown` | Pulisce lo schermo, esegue il riavvio a caldo o lo spegnimento ACPI tramite `ResetSystem` |

## Configurazione persistente (`\EFI\nanojsllm\config.ini` e UEFI NVRAM)

L'esecuzione di `/save` scrive sia il file leggibile `\EFI\nanojsllm\config.ini` sulla partizione ESP FAT32 sia un record binario verificato con CRC32 nella NVRAM SPI Flash UEFI (`GUID_NANOJSLLM_CONFIG`). Puoi anche modificare in anticipo `\EFI\nanojsllm\config.ini` da un altro sistema operativo prima del boot:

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

## Note e risoluzione dei problemi

- Secure Boot: I binari personalizzati `BOOTX64.EFI` non firmati richiedono la disattivazione di Secure Boot nelle impostazioni UEFI (oppure la firma autonoma con la propria chiave MOK / db).
- Doppio output: Su macchine dotate di framebuffer GOP, l'output viene renderizzato simultaneamente sullo schermo (con barre HUD di RAM/KV) e sulla seriale COM1 (`0x3F8`, 115200 8N1) per il debug headless.
- Modelli grandi e RAM: Assicurati che la tua macchina o VM disponga di RAM sufficiente per il file del modello e la cache KV. Se un modello fallisce l'allocazione della cache KV, passa a `/kv q8` prima di caricarlo.
- Limite FAT32 di 4 GiB per file: I singoli file su una ESP FAT32 devono essere strettamente inferiori a `4 GiB - 1` (`4,294,967,295` byte); i modelli più grandi superano questo limite in modo trasparente tramite file GGUF multi-shard (`-00001-of-0000N.gguf`).
