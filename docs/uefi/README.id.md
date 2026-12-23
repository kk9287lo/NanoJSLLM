# NanoJSLLM-UEFI (Komputer AI Bare-Metal Adaptif Mandiri Tanpa OS)

Bahasa: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | Bahasa Indonesia | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) adalah aplikasi UEFI PE32+ mandiri berarsitektur `#![no_std]` `#![no_main]` Pure-Rust tanpa crate eksternal (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 impor DLL OS) yang mengubah PC atau VM UEFI x86_64 mana pun menjadi komputer AI lokal instan — tanpa Linux, tanpa Windows, tanpa libc, tanpa Chrome, dan tanpa Node.js. Versi ini menghadirkan paritas kuantisasi untuk `21` tipe data `#![no_std]` bare-metal (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, kini mencakup `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, dan `FQ4_G256` dtype 44 dengan kernel AVX2/F16C + skalar yang diperkuat batasnya serta aman NaN saat `d == 0.0`), pra-tokenisasi BPE `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (pemisahan angka 3-digit `\p{N}{1,3}`, `ignore_merges`, fallback byte `<0xXX>`) + pemformatan obrolan Muse-Glimmer ATEM + RoPE SWA/per-lapis (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), prefill Batched GEMM Q8xQ8 bertile `M=8`, loop ReAct multi-langkah `/agent` dengan FSM tata bahasa Ring-0 (`Ring0ToolGrammar`), pemuatan GGUF multi-shard (`-00001-of-0000N.gguf`) untuk melewati batas 4 GiB FAT32, lazy loading font CJK eksternal (`\EFI\nanojsllm\font.bin`), komputasi batch Ring-0 Intel Gen9-Xe, driver GPU PCIe bare-metal multi-vendor universal (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple, serta GPU/akselerator PCIe `0x03`/`0x12` apa pun), serta driver bare-metal terpadu untuk HID/USB/PS2/Audio/GFX termasuk Keyboard (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Mouse/Layar Sentuh (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), dan USB (enumerasi langsung `EFI_USB_IO_PROTOCOL` + pemindaian ulang hot-plug USB pasca-boot).

## Mulai Cepat: 3 Cara Booting

### 1. PC x86_64 Asli melalui Flashdisk USB

Persyaratan: PC x86_64 64-bit dengan firmware UEFI (UEFI 2.x+), Secure Boot dinonaktifkan di pengaturan BIOS/UEFI.

Opsi A — Salin File FAT32 Sederhana (paling mudah; bekerja dengan flashdisk USB FAT32 yang sudah ada):
1. Format flashdisk USB sebagai `FAT32`.
2. Salin biner EFI prabangun ke jalur persis:
   `\EFI\BOOT\BOOTX64.EFI` (dari `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Buat folder `\models\` di direktori root drive USB dan tempatkan file model `.gguf` (berkas tunggal atau multi-shard `-00001-of-0000N.gguf` untuk melewati batas 4 GiB FAT32) atau `.photon` di dalamnya.
4. Opsional: salin atau edit `\EFI\nanojsllm\config.ini` untuk pengaturan bawaan, dan letakkan font CJK eksternal di `\EFI\nanojsllm\font.bin` untuk lazy loading tampilan CJK.
5. Nyalakan ulang PC Anda, buka Menu Boot UEFI (`F12` / `F8` / `Esc` / `Del`), lalu pilih drive USB Anda.

Opsi B — Penulisan Citra Disk Mentah Langsung (`dist/uefi/nanojsllm-uefi.img`, citra GPT+FAT32 ESP terverifikasi berukuran `34.04 MB`):
- Windows: Tulis `dist/uefi/nanojsllm-uefi.img` langsung ke flashdisk USB menggunakan Rufus (mode DD Image) atau balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Peringatan: Penulisan mentah akan menghapus seluruh isi drive USB target. Periksa kembali jalur perangkat target dengan teliti.

### 2. Mesin Virtual QEMU + OVMF (Windows / Linux / macOS)

Boot citra ESP GPT+FAT32 prabangun (`dist/uefi/nanojsllm-uefi.img`) pada firmware UEFI OVMF asli dengan AVX2+FMA+F16C dan SMP aktif:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Mode headless / khusus serial (tanpa jendela GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Uji UEFI Langsung Satu Perintah dengan Docker (Tanpa Pengaturan Host)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Membangun & Membundel Model Anda Sendiri (100% Pure-Rust Zero-Node)

Gunakan `nanojsllm-shell --build-uefi` untuk mengompilasi `BOOTX64.EFI` untuk target `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), memverifikasi header PE32+ (0 impor OS, `.reloc` valid), membuat citra ESP Protective MBR + Primary/Backup GPT + FAT32 terverifikasi (`nanojsllm-uefi.img`, `34.04 MB`), serta melakukan verifikasi streaming CRC32, FAT1==FAT2, LFN, dan digest SHA-256:

```bash
# 1. Pasang target Rust UEFI sekali saja (memerlukan rustup)
rustup target add x86_64-unknown-uefi

# 2. Bangun BOOTX64.EFI + citra ESP GPT/FAT32 bootable (bawaan membundel model/js-nano.q4_0.gguf jika ada)
./nanojsllm-shell --build-uefi

# 3. Bundel model GGUF / PHOTON kustom tertentu ke dalam `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Kemas ulang citra ESP tanpa mengompilasi ulang BOOTX64.EFI (di bawah 1 detik)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Di dalam aplikasi GUI Win32, cukup ketik di bilah alamat:
#    nano://uefi
```

Jalankan rangkaian uji unit `#![no_std]` terverifikasi (`13` uji unit UEFI bare-metal, `0` peringatan di bawah `RUSTFLAGS="-D warnings"` pada Windows & Linux `rustc 1.100.1`): matematika, paritas kuantisasi `21` tipe data (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, dan `FQ4_G256` dtype 44 dengan kernel AVX2/F16C + skalar yang diperkuat batasnya serta aman NaN saat `d == 0.0`), prefill Batched GEMM Q8xQ8 bertile `M=8`, mikrokernel 2-baris, FlashAttention-2, paritas Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, driver DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 adaptif mandiri + komputasi batch Ring-0 Intel Gen9-Xe, NVRAM/RAMFS, inferensi GGUF nyata, serta paritas Golden Logits 3-lapis (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Konsol Ring-0 Interaktif & Perintah Slash

Setelah booting, NanoJSLLM-UEFI secara otomatis membuka kunci AVX2+FMA+F16C Ring-0 (`CR0`/`CR4`/`XCR0`), menginisialisasi inti SMP (`EFI_MP_SERVICES_PROTOCOL`), mendeteksi perangkat keras PCIe/GOP/Audio/Pointer, memuat `\EFI\nanojsllm\config.ini` + UEFI NVRAM, memulihkan `\EFI\nanojsllm\ramfs.pak`, dan memuat otomatis model pertama (atau `default_model` tersimpan) dari `\models\`.

Ketik prompt apa pun langsung di `nano-uefi> ` untuk mengobrol, atau gunakan perintah Ring-0 bawaan:

| Perintah | Deskripsi |
| --- | --- |
| `/help` | Tampilkan semua perintah Ring-0 |
| `/sys` | Tampilkan CPU, status AVX2/FMA/F16C Ring-0, inti SMP, RAM, GOP, Audio, dan sumber konfigurasi |
| `/devices` (atau `/pci`) | Tampilkan seluruh pohon PCIe (semua vendor/arsitektur GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & Pointer |
| `/gpu` / `/gpu status` | Periksa semua GPU yang terdeteksi, Gen/lebar PCIe, ukuran ACPI 6-BAR, ReBAR, carve-out GOP, pool VRAM terverifikasi & statistik DMA |
| `/gpu auto\|vram\|off` | Alihkan mode GPU universal (`auto`: EFI Compute / VRAM+SIMD, `vram`: streaming burst-DMA VRAM GPU fisik secara langsung, `off`: CPU) |
| `/gpu bench` | Jalankan tolok ukur bandwidth baca/tulis PCIe DMA VRAM GPU fisik langsung + GEMM Batch-4 Tiled |
| `/usb` / `/usb status` | Enumerasi semua perangkat USB yang terhubung melalui `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, Keyboard/Mouse/Tablet HID, Penyimpanan Massal, Hub, Audio) |
| `/usb rescan` | Sambungkan kembali semua pengontrol host USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) dan mount langsung drive USB FAT32 & perangkat HID yang baru dicolokkan tanpa reboot |
| `/input` / `/input status` | Periksa status Keyboard (`InputEx`/Modifier/LED/Riwayat/Tab), Mouse/Sentuh (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX, dan PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Kendalikan fallback perangkat keras keyboard PS/2 Scancode Set 1 `i8042` (`0x60`/`0x64`) Ring-0 & Aux IntelliMouse 3/4-byte |
| `/input serial auto\|on\|off` | Kendalikan input COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 Ring-0 langsung |
| `/input leds C N S` | Atur LED CapsLock / NumLock / ScrollLock keyboard fisik (`0` atau `1`) melalui `SimpleTextInputEx::SetState` |
| `/time` | Baca Real-Time Clock perangkat keras (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Tampilkan semua resolusi tampilan UEFI GOP dan format piksel yang tersedia |
| `/gfx mode N` | Ganti resolusi tampilan secara langsung ke Mode GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Ganti tema UI secara langsung (atau klik `[Theme]` di bilah alat HUD) |
| `/gfx scale 1\|2` | Alihkan penskalaan font bitmap HiDPI & HUD 1x / 2x |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Kendalikan audio bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Tampilkan (atau pindai ulang hot-plug) semua model `.gguf` dan `.photon` pada volume FAT32 UEFI |
| `/load N` | Muat model `#N` ke RAM bare-metal (menggunakan `BareSession::try_new` yang aman dari kegagalan alokasi) |
| `/kv f32\|q8` | Alihkan presisi KV-cache (`f32` atau `q8` 8-bit) |
| `/temp F` / `/max N` | Atur suhu sampling (`0.0` = greedy) dan jumlah maksimum token yang dihasilkan |
| `/smp on\|off` | Aktifkan/nonaktifkan inferensi SMP multi-core melalui `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Bersihkan KV cache percakapan |
| `/bench` | Jalankan mikrotolok ukur SIMD/memori bare-metal |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Kelola file RAMFS dalam memori (disimpan saat `/save`) |
| `/eval EXPR` / `/run F` | Jalankan ekspresi NanoScript atau skrip RAMFS di mikro-VM Ring-0 |
| `/agent <goal>` | Jalankan loop ReAct LLM bare-metal otonom multi-langkah dengan FSM tata bahasa Ring-0 (`Ring0ToolGrammar`) dan aksi perangkat keras/RAMFS `[TOOL:...]` |
| `/config` | Cetak konfigurasi aktif (format `INI` dan sumbernya) |
| `/save` | Simpan pengaturan ke ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM dan simpan RAMFS ke `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Muat ulang pengaturan dari ESP / NVRAM (menerapkan `gfx_mode`, tema, skala, audio, dan kuantisasi KV) |
| `/factory-reset` | Hapus konfigurasi ESP + UEFI NVRAM dan terapkan ulang bawaan yang disesuaikan dengan perangkat keras |
| `/hotload <path.efi>` | Muat berantai (chainload) biner `.efi` lain secara langsung tanpa memulai ulang |
| `/mascot` (atau `/bird` / `/logo`) | Tampilkan kartu splash maskot seni piksel Burung Biru `32x32` 48-warna tanpa alokasi bawaan (juga dapat diklik di HUD kiri atas) |
| `/clear` / `/reboot` / `/shutdown` | Bersihkan layar, mulai ulang hangat, atau matikan daya ACPI melalui `ResetSystem` |

## Konfigurasi Persisten (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Menjalankan `/save` menulis file `\EFI\nanojsllm\config.ini` yang dapat diedit manusia pada ESP FAT32 sekaligus rekaman biner terverifikasi CRC32 di UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Anda juga dapat mengedit `\EFI\nanojsllm\config.ini` terlebih dahulu dari OS lain sebelum booting:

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

## Catatan & Pemecahan Masalah

- Secure Boot: Biner `BOOTX64.EFI` kustom yang tidak ditandatangani memerlukan Secure Boot dinonaktifkan di pengaturan UEFI (atau ditandatangani sendiri dengan kunci MOK / db milik Anda).
- Keluaran Ganda: Pada mesin dengan framebuffer GOP, keluaran ditampilkan secara bersamaan di layar (dengan bilah HUD RAM/KV) dan di serial COM1 (`0x3F8`, 115200 8N1) untuk debugging headless.
- Model Besar & RAM: Pastikan mesin atau VM Anda memiliki RAM yang cukup untuk file model ditambah KV cache. Jika model gagal mengalokasikan KV, beralihlah ke `/kv q8` sebelum memuat.
- Batas File FAT32 4 GiB: Setiap file pada ESP FAT32 harus berukuran benar-benar di bawah `4 GiB - 1` (`4,294,967,295` byte); model yang lebih besar melewati batas ini secara mulus melalui file GGUF multi-shard (`-00001-of-0000N.gguf`).
