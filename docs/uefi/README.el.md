# NanoJSLLM-UEFI (Υπολογιστής ΤΝ Bare-Metal χωρίς λειτουργικό σύστημα με αυτοπροσαρμογή)

Γλώσσες: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | Ελληνικά | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

Το NanoJSLLM-UEFI `v2.0.0` (`uefi/`) είναι μια αυτόνομη εφαρμογή UEFI PE32+ σε Pure-Rust `#![no_std]` `#![no_main]` χωρίς εξωτερικά crates (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 εισαγωγές OS DLL) που μετατρέπει οποιονδήποτε x86_64 υπολογιστή UEFI ή εικονική μηχανή σε έναν άμεσο τοπικό υπολογιστή ΤΝ — χωρίς Linux, χωρίς Windows, χωρίς libc, χωρίς Chrome και χωρίς Node.js. Διαθέτει ισοδυναμία κβαντισμού για `21` bare-metal `#![no_std]` τύπους δεδομένων (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, συμπεριλαμβανομένων πλέον των `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 και `FQ4_G256` dtype 44 με πυρήνες AVX2/F16C + βαθμωτούς πυρήνες θωρακισμένους ως προς τα όρια και ασφαλείς έναντι NaN για `d == 0.0`), προ-διακριτοποίηση BPE `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (διαχωρισμοί 3 ψηφίων `\p{N}{1,3}`, `ignore_merges`, εφεδρεία byte `<0xXX>`) + μορφοποίηση συνομιλίας Muse-Glimmer ATEM + SWA/ανά επίπεδο RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), προπλήρωση `M=8` tiled Q8xQ8 Batched GEMM, πολυβηματικό βρόχο ReAct `/agent` με γραμματική FSM σε Ring-0 (`Ring0ToolGrammar`), φόρτωση πολυτμηματικών GGUF (`-00001-of-0000N.gguf`) που παρακάμπτει το όριο 4 GiB του FAT32, καθυστερημένη φόρτωση εξωτερικής γραμματοσειράς CJK (`\EFI\nanojsllm\font.bin`), ομαδικούς υπολογισμούς Intel Gen9-Xe σε Ring-0, καθολικούς bare-metal οδηγούς PCIe GPU πολλών κατασκευαστών (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple και οποιαδήποτε PCIe `0x03`/`0x12` GPU/επιταχυντή) και ενοποιημένους bare-metal οδηγούς HID/USB/PS2/Audio/GFX για πληκτρολόγιο (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), ποντίκι/οθόνη αφής (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) και USB (ζωντανή απαρίθμηση `EFI_USB_IO_PROTOCOL` + εκ νέου σάρωση USB hot-plug μετά την εκκίνηση).

## Γρήγορη εκκίνηση: 3 τρόποι εκκίνησης

### 1. Πραγματικός υπολογιστής x86_64 μέσω μονάδας USB

Απαιτήσεις: υπολογιστής 64-bit x86_64 με υλικολογισμικό UEFI (UEFI 2.x+), με απενεργοποιημένο το Secure Boot στις ρυθμίσεις BIOS/UEFI.

Επιλογή A — Απλή αντιγραφή αρχείων σε FAT32 (η πιο εύκολη· λειτουργεί με οποιοδήποτε υπάρχον στικάκι USB FAT32):
1. Διαμορφώστε μια μονάδα USB ως `FAT32`.
2. Αντιγράψτε το προμεταγλωττισμένο εκτελέσιμο EFI στην ακριβή διαδρομή:
   `\EFI\BOOT\BOOTX64.EFI` (από `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Δημιουργήστε έναν φάκελο `\models\` στη ρίζα της μονάδας USB και τοποθετήστε μέσα οποιαδήποτε αρχεία μοντέλων `.gguf` (μονό αρχείο ή πολυτμηματικό `-00001-of-0000N.gguf` για μοντέλα άνω των 4 GiB) ή `.photon`.
4. Προαιρετικά: αντιγράψτε ή επεξεργαστείτε το `\EFI\nanojsllm\config.ini` για προεπιλεγμένες ρυθμίσεις και τοποθετήστε μια εξωτερική γραμματοσειρά CJK στο `\EFI\nanojsllm\font.bin` για καθυστερημένη φόρτωση γραμματοσειράς CJK.
5. Επανεκκινήστε τον υπολογιστή σας, ανοίξτε το μενού εκκίνησης UEFI (`F12` / `F8` / `Esc` / `Del`) και επιλέξτε τη μονάδα USB σας.

Επιλογή B — Απευθείας εγγραφή raw εικόνας δίσκου (`dist/uefi/nanojsllm-uefi.img`, επαληθευμένη εικόνα GPT+FAT32 ESP μεγέθους `34.04 MB`):
- Windows: Γράψτε το `dist/uefi/nanojsllm-uefi.img` απευθείας σε μια μονάδα USB χρησιμοποιώντας το Rufus (λειτουργία DD Image) ή το balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Προειδοποίηση: Η απευθείας εγγραφή (raw writing) διαγράφει πλήρως τη μονάδα USB προορισμού. Ελέγξτε ξανά προσεκτικά τη διαδρομή της συσκευής προορισμού.

### 2. Εικονική μηχανή QEMU + OVMF (Windows / Linux / macOS)

Εκκινήστε την προμεταγλωττισμένη εικόνα GPT+FAT32 ESP (`dist/uefi/nanojsllm-uefi.img`) σε πραγματικό υλικολογισμικό OVMF UEFI με ενεργοποιημένα AVX2+FMA+F16C και SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Λειτουργία headless / μόνο σειριακή κονσόλα (δεν απαιτείται παράθυρο GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Ζωντανή δοκιμή UEFI μίας εντολής με Docker (Χωρίς ρυθμίσεις στο host)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Μεταγλώττιση & ενσωμάτωση δικών σας μοντέλων (100% Zero-Node Pure-Rust)

Χρησιμοποιήστε το `nanojsllm-shell --build-uefi` για να μεταγλωττίσετε το `BOOTX64.EFI` για `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), να επαληθεύσετε τις κεφαλίδες PE32+ (0 εισαγωγές OS, έγκυρο `.reloc`), να δημιουργήσετε μια επαληθευμένη εικόνα Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`, `34.04 MB`) και να επαληθεύσετε σε ροή τα αθροίσματα CRC32, FAT1==FAT2, LFN και SHA-256:

```bash
# 1. Εγκατάσταση του στόχου Rust UEFI μία φορά (απαιτεί rustup)
rustup target add x86_64-unknown-uefi

# 2. Μεταγλώττιση BOOTX64.EFI + εκκινήσιμης εικόνας GPT/FAT32 ESP (προεπιλεγμένα ενσωματώνει το model/js-nano.q4_0.gguf εάν υπάρχει)
./nanojsllm-shell --build-uefi

# 3. Ενσωμάτωση συγκεκριμένων προσαρμοσμένων μοντέλων GGUF / PHOTON στο dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Ανασυσκευασία εικόνας ESP χωρίς εκ νέου μεταγλώττιση του BOOTX64.EFI (κάτω από 1 δευτερόλεπτο)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Μέσα στην εφαρμογή Win32 GUI, απλώς πληκτρολογήστε στη γραμμή διευθύνσεων:
#    nano://uefi
```

Εκτελέστε την επαληθευμένη σουίτα δοκιμών μονάδας `#![no_std]` (`13` bare-metal UEFI δοκιμές μονάδας, `0` προειδοποιήσεις με `RUSTFLAGS="-D warnings"` σε Windows & Linux με `rustc 1.100.1`): μαθηματικά, ισοδυναμία κβαντισμού για `21` τύπους δεδομένων (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 και `FQ4_G256` dtype 44 με πυρήνες AVX2/F16C + βαθμωτούς θωρακισμένους στα όρια και ασφαλείς από NaN όταν `d == 0.0`), προπλήρωση `M=8` tiled Q8xQ8 Batched GEMM, μικροπυρήνες 2 γραμμών, FlashAttention-2, ισοδυναμία Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, αυτοπροσαρμοζόμενοι οδηγοί DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + Intel Gen9-Xe Ring-0 batch compute, NVRAM/RAMFS, πραγματικό συμπέρασμα GGUF και ισοδυναμία Golden Logits 3 επιπέδων (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Διαδραστική κονσόλα Ring-0 & εντολές με κάθετο (Slash Commands)

Μετά την εκκίνηση, το NanoJSLLM-UEFI ξεκλειδώνει αυτόματα τα Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), αρχικοποιεί τους πυρήνες SMP (`EFI_MP_SERVICES_PROTOCOL`), ανιχνεύει το υλικό PCIe/GOP/Audio/Pointer, φορτώνει τα `\EFI\nanojsllm\config.ini` + UEFI NVRAM, επαναφέρει το `\EFI\nanojsllm\ramfs.pak` και φορτώνει αυτόματα το πρώτο (ή το αποθηκευμένο `default_model`) μοντέλο από το `\models\`.

Πληκτρολογήστε οποιαδήποτε προτροπή απευθείας στο `nano-uefi> ` για συνομιλία ή χρησιμοποιήστε τις ενσωματωμένες εντολές Ring-0:

| Εντολή | Περιγραφή |
| --- | --- |
| `/help` | Εμφάνιση όλων των εντολών Ring-0 |
| `/sys` | Εμφάνιση CPU, κατάστασης Ring-0 AVX2/FMA/F16C, πυρήνων SMP, RAM, GOP, ήχου και πηγής ρυθμίσεων |
| `/devices` (ή `/pci`) | Απαρίθμηση πλήρους δέντρου PCIe (όλοι οι κατασκευαστές/αρχιτεκτονικές GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & Pointer |
| `/gpu` / `/gpu status` | Επιθεώρηση όλων των εντοπισμένων GPU, PCIe Gen/πλάτους, μεγεθών 6-BAR ACPI, ReBAR, GOP carve-out, επαληθευμένου pool VRAM & στατιστικών DMA |
| `/gpu auto\|vram\|off` | Εναλλαγή καθολικής λειτουργίας GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: ζωντανή ροή burst-DMA σε φυσική VRAM GPU, `off`: CPU) |
| `/gpu bench` | Εκτέλεση ζωντανού μετροπρογράμματος εύρους ζώνης ανάγνωσης/εγγραφής PCIe DMA φυσικής VRAM GPU + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Απαρίθμηση όλων των συνδεδεμένων συσκευών USB μέσω `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID Πληκτρολόγιο/Ποντίκι/Tablet, Μαζική Αποθήκευση, Hub, Ήχος) |
| `/usb rescan` | Επανασύνδεση όλων των ελεγκτών κεντρικού υπολογιστή PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) και άμεση προσάρτηση (hot-mount) νεοσυνδεδεμένων μονάδων FAT32 USB & συσκευών HID χωρίς επανεκκίνηση |
| `/input` / `/input status` | Επιθεώρηση κατάστασης πληκτρολογίου (`InputEx`/Modifiers/LEDs/History/Tab), ποντικιού/αφής (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX και PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Έλεγχος εφεδρικού υλικού Ring-0 `i8042` (`0x60`/`0x64`) για πληκτρολόγιο PS/2 Scancode Set 1 & Aux IntelliMouse 3/4 byte |
| `/input serial auto\|on\|off` | Έλεγχος άμεσης εισόδου Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Ορισμός φυσικών ενδείξεων LED CapsLock / NumLock / ScrollLock πληκτρολογίου (`0` ή `1`) μέσω `SimpleTextInputEx::SetState` |
| `/time` | Ανάγνωση ρολογιού πραγματικού χρόνου υλικού (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Λίστα όλων των διαθέσιμων αναλύσεων οθόνης UEFI GOP και μορφών pixel |
| `/gfx mode N` | Άμεση αλλαγή ανάλυσης οθόνης στη λειτουργία GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Άμεση αλλαγή θέματος διεπαφής χρήστη (ή κλικ στο `[Theme]` στη γραμμή εργαλείων HUD) |
| `/gfx scale 1\|2` | Εναλλαγή κλίμακας 1x / 2x για HiDPI bitmap γραμματοσειρά & HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Έλεγχος ήχου bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Λίστα (ή εκ νέου σάρωση hot-plug) όλων των μοντέλων `.gguf` και `.photon` στους τόμους UEFI FAT32 |
| `/load N` | Φόρτωση του μοντέλου `#N` στη bare-metal RAM (χρησιμοποιεί ασφαλές `BareSession::try_new`) |
| `/kv f32\|q8` | Εναλλαγή ακρίβειας κρυφής μνήμης KV (`f32` ή 8-bit `q8`) |
| `/temp F` / `/max N` | Ορισμός θερμοκρασίας δειγματοληψίας (`0.0` = greedy) και μέγιστου αριθμού παραγόμενων tokens |
| `/smp on\|off` | Εναλλαγή πολυπύρηνου συμπεράσματος SMP μέσω `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Εκκαθάριση κρυφής μνήμης KV της συνομιλίας |
| `/bench` | Εκτέλεση μικρο-μετροπρογράμματος bare-metal SIMD/μνήμης |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Διαχείριση αρχείων RAMFS στη μνήμη (αποθηκεύονται μόνιμα με `/save`) |
| `/eval EXPR` / `/run F` | Εκτέλεση εκφράσεων NanoScript ή σεναρίων RAMFS στη μικρο-VM Ring-0 |
| `/agent <goal>` | Εκτέλεση αυτόνομου πολυβηματικού βρόχου bare-metal ReAct LLM με γραμματική FSM σε Ring-0 (`Ring0ToolGrammar`) και ενέργειες υλικού/RAMFS `[TOOL:...]` |
| `/config` | Εκτύπωση ενεργής διαμόρφωσης (μορφή `INI` και πηγή) |
| `/save` | Μόνιμη αποθήκευση ρυθμίσεων τόσο στο ESP `\EFI\nanojsllm\config.ini` όσο και στη UEFI NVRAM, και αποθήκευση RAMFS στο `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Επαναφόρτωση ρυθμίσεων από ESP / NVRAM (εφαρμόζει `gfx_mode`, θέμα, κλίμακα, ήχο και κβαντισμό KV) |
| `/factory-reset` | Εκκαθάριση ρυθμίσεων ESP + UEFI NVRAM και επανεφαρμογή προεπιλογών προσαρμοσμένων στο υλικό |
| `/hotload <path.efi>` | Αλυσιδωτή φόρτωση (chainload) άλλου εκτελέσιμου `.efi` απευθείας χωρίς επανεκκίνηση |
| `/mascot` (ή `/bird` / `/logo`) | Εμφάνιση της ενσωματωμένης κάρτας υποδοχής pixel-art 32x32 48 χρωμάτων χωρίς δεσμεύσεις μνήμης με τη μασκότ Μπλε Πουλί (επίσης με δυνατότητα κλικ πάνω αριστερά στο HUD) |
| `/clear` / `/reboot` / `/shutdown` | Καθαρισμός οθόνης, θερμή επανεκκίνηση ή τερματισμός ACPI μέσω `ResetSystem` |

## Μόνιμη διαμόρφωση (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Η εκτέλεση του `/save` εγγράφει τόσο το επεξεργάσιμο από άνθρωπο `\EFI\nanojsllm\config.ini` στο FAT32 ESP όσο και μια δυαδική εγγραφή επαληθευμένη με CRC32 στη μνήμη UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Μπορείτε επίσης να προ-επεξεργαστείτε το `\EFI\nanojsllm\config.ini` από άλλο λειτουργικό σύστημα πριν την εκκίνηση:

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

## Σημειώσεις & αντιμετώπιση προβλημάτων

- Secure Boot: Τα ανυπόγραφα προσαρμοσμένα εκτελέσιμα `BOOTX64.EFI` απαιτούν απενεργοποίηση του Secure Boot στις ρυθμίσεις UEFI (ή αυτοϋπογραφή με το δικό σας κλειδί MOK / db).
- Διπλή έξοδος: Σε μηχανήματα με GOP framebuffer, η έξοδος αποδίδεται ταυτόχρονα στην οθόνη (με μπάρες HUD RAM/KV) και στη σειριακή θύρα COM1 (`0x3F8`, 115200 8N1) για αποσφαλμάτωση headless.
- Μεγάλα μοντέλα & RAM: Βεβαιωθείτε ότι ο υπολογιστής ή η εικονική μηχανή διαθέτει επαρκή RAM για το αρχείο του μοντέλου συν την κρυφή μνήμη KV. Εάν ένα μοντέλο αποτύχει στην εκχώρηση KV, αλλάξτε σε `/kv q8` πριν τη φόρτωση.
- Όριο αρχείου 4 GiB του FAT32: Μεμονωμένα αρχεία σε ένα FAT32 ESP πρέπει να είναι αυστηρά μικρότερα από `4 GiB - 1` (`4,294,967,295` bytes)· τα μεγαλύτερα μοντέλα παρακάμπτουν απρόσκοπτα αυτό το όριο μέσω πολυτμηματικών αρχείων GGUF (`-00001-of-0000N.gguf`).
