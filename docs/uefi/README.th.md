# NanoJSLLM-UEFI (คอมพิวเตอร์ AI Bare-Metal ปรับตัวอัตโนมัติไร้ระบบปฏิบัติการ)

ภาษา: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | ไทย | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) คือแอปพลิเคชัน UEFI PE32+ แบบสแตนด์อโลน `#![no_std]` `#![no_main]` เขียนด้วย Pure-Rust ไร้ crate ภายนอก (`BOOTX64.EFI`, ขนาด `700 KB` บน Linux `x86_64-unknown-uefi` / `901 KB` บน Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 การนำเข้า DLL ของระบบปฏิบัติการ) ที่เปลี่ยนพีซีหรือเครื่องเสมือน UEFI x86_64 ให้เป็นคอมพิวเตอร์ AI ในเครื่องได้ทันที — โดยไม่ต้องมี Linux, Windows, libc, Chrome หรือ Node.js มาพร้อมความเข้ากันได้ของการควอนไทซ์ที่ขยายเป็น `21` ชนิดข้อมูล bare-metal `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` รวมถึงชนิดใหม่ `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 และ `FQ4_G256` dtype 44 พร้อมเคอร์เนล AVX2/F16C + สเกลาร์ที่เสริมการตรวจสอบขอบเขตและปลอดภัยต่อ NaN เมื่อ `d == 0.0`), การแบ่งโทเค็นล่วงหน้า BPE `#![no_std]` สำหรับ `"llama4"`/`"joyai-llm"`/`"llama3"` (การแบ่งตัวเลขทีละ 3 หลัก `\p{N}{1,3}`, `ignore_merges`, การถอยกลับระดับไบต์ `<0xXX>`) + การจัดรูปแบบแชต Muse-Glimmer ATEM + SWA/RoPE รายเลเยอร์ (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` Tiled Q8xQ8 Batched GEMM Prefill, การโหลด GGUF แบบหลายชาร์ด (`-00001-of-0000N.gguf`) เพื่อก้าวข้ามขีดจำกัด 4 GiB ของ FAT32, ลูป ReAct หลายขั้นตอน `/agent` พร้อมเครื่องสถานะไวยากรณ์ Ring-0 (`Ring0ToolGrammar`), การโหลดฟอนต์ CJK ภายนอกแบบ Lazy Loading (`\EFI\nanojsllm\font.bin`), การคำนวณแบบแบตช์ Ring-0 Intel Gen9-Xe และการรองรับ PCIe GPU แบบ bare-metal หลากหลายผู้ผลิตอย่างครอบคลุม (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple และ GPU/ตัวเร่งความเร็ว PCIe `0x03`/`0x12` ใดๆ) พร้อมไดรเวอร์ bare-metal แบบรวมศูนย์สำหรับคีย์บอร์ด (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), เมาส์/หน้าจอสัมผัส (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (การตรวจนับแบบเรียลไทม์ผ่าน `EFI_USB_IO_PROTOCOL` + การสแกน USB hot-plug ใหม่หลังบูต), เสียง และ GFX

## เริ่มต้นอย่างรวดเร็ว: 3 วิธีในการบูต

### 1. พีซี x86_64 จริงผ่านแฟลชไดรฟ์ USB

ความต้องการ: พีซี 64-bit x86_64 ที่มีเฟิร์มแวร์ UEFI (UEFI 2.x+) และปิด Secure Boot ในการตั้งค่า BIOS/UEFI แล้ว

ตัวเลือก A — คัดลอกไฟล์ FAT32 แบบง่าย (ง่ายที่สุด ใช้งานได้กับแฟลชไดรฟ์ USB FAT32 ที่มีอยู่แล้ว):
1. ฟอร์แมตแฟลชไดรฟ์ USB เป็น `FAT32`
2. คัดลอกไฟล์ไบนารี EFI ที่คอมไพล์ไว้แล้วไปยังเส้นทางที่กำหนดอย่างแม่นยำ:
   `\EFI\BOOT\BOOTX64.EFI` (จาก `dist/uefi/EFI/BOOT/BOOTX64.EFI`)
3. สร้างโฟลเดอร์ `\models\` ที่รูทของไดรฟ์ USB แล้ววางไฟล์โมเดล `.gguf` (ไฟล์เดี่ยวหรือแบบหลายชาร์ด `-00001-of-0000N.gguf` เพื่อก้าวข้ามขีดจำกัด 4 GiB ของ FAT32) หรือ `.photon` ไว้ข้างใน
4. ตัวเลือกเสริม: คัดลอกหรือแก้ไข `\EFI\nanojsllm\config.ini` สำหรับการตั้งค่าเริ่มต้น และวาง `\EFI\nanojsllm\font.bin` สำหรับการโหลดฟอนต์ CJK ภายนอกแบบ Lazy Loading
5. รีบูตพีซีของคุณ เปิดเมนูบูต UEFI (`F12` / `F8` / `Esc` / `Del`) แล้วเลือกไดรฟ์ USB ของคุณ

ตัวเลือก B — เขียนอิมเมจดิสก์แบบดิบโดยตรง (`dist/uefi/nanojsllm-uefi.img`):
- Windows: เขียน `dist/uefi/nanojsllm-uefi.img` ลงในแฟลชไดรฟ์ USB โดยตรงด้วย Rufus (โหมด DD Image) หรือ balenaEtcher
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- คำเตือน: การเขียนแบบดิบจะลบข้อมูลทั้งหมดบนไดรฟ์ USB เป้าหมาย โปรดตรวจสอบพาธของอุปกรณ์เป้าหมายให้แน่ใจอีกครั้ง

### 2. เครื่องเสมือน QEMU + OVMF (Windows / Linux / macOS)

บูตอิมเมจ ESP GPT+FAT32 ขนาด `34.04 MB` ที่สร้างและตรวจสอบแล้ว (`dist/uefi/nanojsllm-uefi.img`) บนเฟิร์มแวร์ UEFI OVMF จริงพร้อมเปิดใช้งาน AVX2+FMA+F16C และ SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# โหมด headless / serial เท่านั้น (ไม่จำเป็นต้องมีหน้าต่าง GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. ทดสอบ UEFI จริงด้วยคำสั่งเดียวผ่าน Docker (ไม่ต้องตั้งค่าเครื่องโฮสต์)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## การคอมไพล์และรวมโมเดลของคุณเอง (100% Pure-Rust Zero-Node)

ใช้ `nanojsllm-shell --build-uefi` เพื่อคอมไพล์ `BOOTX64.EFI` (`700 KB` บน Linux `x86_64-unknown-uefi` / `901 KB` บน Windows PE32+) สำหรับ `x86_64-unknown-uefi`, ตรวจสอบส่วนหัว PE32+ (0 การนำเข้าจาก OS, `.reloc` ถูกต้อง), สร้างอิมเมจ ESP แบบ Protective MBR + Primary/Backup GPT + FAT32 ขนาด `34.04 MB` ที่ผ่านการตรวจสอบ (`nanojsllm-uefi.img`) และตรวจสอบแบบสตรีมมิ่งทั้ง CRC32, FAT1==FAT2, LFN และค่าแฮช SHA-256:

```bash
# 1. ติดตั้งทาร์เก็ต Rust UEFI เพียงครั้งเดียว (ต้องใช้ rustup)
rustup target add x86_64-unknown-uefi

# 2. สร้าง BOOTX64.EFI + อิมเมจ ESP GPT/FAT32 ที่บูตได้ (ค่าเริ่มต้นจะรวม model/js-nano.q4_0.gguf หากมี)
./nanojsllm-shell --build-uefi

# 3. รวมโมเดล GGUF / PHOTON ที่กำหนดเองลงใน `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. แพ็กอิมเมจ ESP ใหม่โดยไม่ต้องคอมไพล์ BOOTX64.EFI ซ้ำ (ใช้เวลาไม่ถึง 1 วินาที)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. ในแอป Win32 GUI เพียงพิมพ์ในแถบที่อยู่ว่า:
#    nano://uefi
```

รันชุดทดสอบยูนิต bare-metal UEFI `#![no_std]` จำนวน `13` รายการ (`0` คำเตือนภายใต้ `RUSTFLAGS="-D warnings"` บน Windows และ Linux `rustc 1.100.1`) ครอบคลุมคณิตศาสตร์, ชนิดข้อมูลควอนไทซ์ `#![no_std]` ทั้ง `21` ชนิด (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale` รวมถึง `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 และ `FQ4_G256` dtype 44 พร้อมเคอร์เนล AVX2/F16C + สเกลาร์ที่เสริมการตรวจสอบขอบเขตและปลอดภัยต่อ NaN เมื่อ `d == 0.0`), `M=8` Tiled Q8xQ8 Batched GEMM Prefill, ไมโครเคอร์เนล 2 แถว, FlashAttention-2, ความเท่าเทียม Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, การคำนวณแบบแบตช์ Ring-0 Intel Gen9-Xe, ไดรเวอร์ DeviceHub/GFX/Audio แบบปรับตัวอัตโนมัติ, NVRAM/RAMFS, การอนุมาน GGUF จริง และความเท่าเทียม Golden Logits 3 ชั้น (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## คอนโซล Ring-0 แบบโต้ตอบและคำสั่ง Slash

หลังบูตเสร็จ NanoJSLLM-UEFI จะปลดล็อก Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`) โดยอัตโนมัติ, เริ่มต้นคอร์ SMP (`EFI_MP_SERVICES_PROTOCOL`), ตรวจสอบฮาร์ดแวร์ PCIe/GOP/Audio/Pointer, โหลด `\EFI\nanojsllm\config.ini` + UEFI NVRAM, กู้คืน `\EFI\nanojsllm\ramfs.pak` และโหลดโมเดลแรก (หรือ `default_model` ที่บันทึกไว้) จาก `\models\` โดยอัตโนมัติ

พิมพ์พรอมต์ใดก็ได้ที่ `nano-uefi> ` เพื่อแชตโดยตรง หรือใช้คำสั่ง Ring-0 ในตัว:

| คำสั่ง | คำอธิบาย |
| --- | --- |
| `/help` | แสดงคำสั่ง Ring-0 ทั้งหมด |
| `/sys` | แสดงข้อมูล CPU, สถานะ Ring-0 AVX2/FMA/F16C, คอร์ SMP, RAM, GOP, ระบบเสียง และแหล่งที่มาของการตั้งค่า |
| `/devices` (หรือ `/pci`) | แสดงโครงสร้างอุปกรณ์ PCIe ทั้งหมด (GPU ทุกผู้ผลิต/สถาปัตยกรรม, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) และอุปกรณ์ชี้ตำแหน่ง |
| `/gpu` / `/gpu status` | ตรวจสอบ GPU ที่ตรวจพบทั้งหมด, PCIe Gen/width, ขนาด 6-BAR ACPI, ReBAR, GOP carve-out, พูล VRAM ที่ยืนยันแล้ว และสถิติ DMA |
| `/gpu auto\|vram\|off` | สลับโหมด GPU สากล (`auto`: EFI Compute / VRAM+SIMD, `vram`: สตรีม burst-DMA จาก VRAM ของ GPU จริงโดยตรง, `off`: CPU) |
| `/gpu bench` | รันการทดสอบแบนด์วิดท์การอ่าน/เขียน PCIe DMA บน VRAM ของ GPU จริง + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | แสดงรายการอุปกรณ์ USB ที่เชื่อมต่อทั้งหมดผ่าน `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID Keyboard/Mouse/Tablet, Mass Storage, Hub, Audio) |
| `/usb rescan` | เชื่อมต่อตัวควบคุมโฮสต์ USB PCIe ทั้งหมดใหม่ (`xHCI`/`EHCI`/`OHCI`/`UHCI`) และเมานต์ไดรฟ์ USB FAT32 กับอุปกรณ์ HID ที่เสียบใหม่แบบ hot-plug โดยไม่ต้องรีบูต |
| `/input` / `/input status` | ตรวจสอบสถานะคีย์บอร์ด (`InputEx`/Modifiers/LEDs/History/Tab), เมาส์/สัมผัส (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX และ PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | ควบคุมฮาร์ดแวร์สำรอง Ring-0 `i8042` (`0x60`/`0x64`) สำหรับคีย์บอร์ด PS/2 Scancode Set 1 และเมาส์ Aux IntelliMouse แบบ 3/4 ไบต์ |
| `/input serial auto\|on\|off` | ควบคุมอินพุต Ring-0 โดยตรงผ่าน COM1 UART (`0x3F8`) แบบ UTF-8 / ANSI VT100 |
| `/input leds C N S` | ตั้งค่าไฟ LED CapsLock / NumLock / ScrollLock บนคีย์บอร์ดจริง (`0` หรือ `1`) ผ่าน `SimpleTextInputEx::SetState` |
| `/time` | อ่านนาฬิกาเรียลไทม์ของฮาร์ดแวร์ (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | แสดงความละเอียดหน้าจอ UEFI GOP และรูปแบบพิกเซลทั้งหมดที่รองรับ |
| `/gfx mode N` | สลับความละเอียดหน้าจอทันทีไปยังโหมด GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | สลับธีม UI แบบทันที (หรือคลิก `[Theme]` บนแถบเครื่องมือ HUD) |
| `/gfx scale 1\|2` | สลับสเกลฟอนต์บิตแมป HiDPI และ HUD แบบ 1x / 2x |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | ควบคุมเสียง bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | แสดงรายการ (หรือสแกน hot-plug ใหม่) โมเดล `.gguf` และ `.photon` ทั้งหมดในพาร์ติชัน UEFI FAT32 |
| `/load N` | โหลดโมเดล `#N` เข้าสู่ RAM แบบ bare-metal (ใช้ `BareSession::try_new` ที่รองรับการจัดการข้อผิดพลาด) |
| `/kv f32\|q8` | สลับความแม่นยำของ KV-cache (`f32` หรือ `q8` 8 บิต) |
| `/temp F` / `/max N` | ตั้งค่าอุณหภูมิการสุ่ม (`0.0` = greedy) และจำนวนโทเค็นสูงสุดที่สร้าง |
| `/smp on\|off` | เปิดหรือปิดการอนุมานแบบหลายคอร์ SMP ผ่าน `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | ล้าง KV cache ของบทสนทนา |
| `/bench` | รันไมโครเบนช์มาร์ก SIMD/หน่วยความจำแบบ bare-metal |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | จัดการไฟล์ RAMFS ในหน่วยความจำ (บันทึกถาวรเมื่อใช้ `/save`) |
| `/eval EXPR` / `/run F` | รันนิพจน์ NanoScript หรือสคริปต์ใน RAMFS บนไมโคร VM ของ Ring-0 |
| `/agent <goal>` | รันลูป ReAct LLM bare-metal อัตโนมัติหลายขั้นตอนพร้อมเครื่องสถานะไวยากรณ์ Ring-0 (`Ring0ToolGrammar`, สูงสุด 6 ขั้นตอน, KV ต่อเนื่อง, หยุดทันทีที่ `]`) และคำสั่งควบคุมฮาร์ดแวร์/RAMFS `[TOOL:...]` |
| `/config` | แสดงการตั้งค่าที่ใช้งานอยู่ (รูปแบบ `INI` และแหล่งที่มา) |
| `/save` | บันทึกการตั้งค่าลงทั้ง ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM และบันทึก RAMFS ลง `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | โหลดการตั้งค่าใหม่จาก ESP / NVRAM (ปรับใช้ `gfx_mode`, ธีม, สเกล, เสียง และการบีบอัด KV) |
| `/factory-reset` | ล้างการตั้งค่า ESP + UEFI NVRAM แล้วกลับไปใช้ค่าเริ่มต้นที่ปรับให้เหมาะกับฮาร์ดแวร์ |
| `/hotload <path.efi>` | โหลดและรันไฟล์ไบนารี `.efi` อื่นต่อทันทีโดยไม่ต้องรีบูต |
| `/mascot` (หรือ `/bird` / `/logo`) | แสดงการ์ดต้อนรับมาสคอตศิลปะพิกเซลนกสีฟ้า `32x32` 48 สีแบบไร้การจัดสรรหน่วยความจำในตัว (คลิกที่มุมซ้ายบนของ HUD ได้เช่นกัน) |
| `/clear` / `/reboot` / `/shutdown` | ล้างหน้าจอ, รีบูตเครื่อง หรือปิดเครื่องผ่าน ACPI ด้วย `ResetSystem` |

## การตั้งค่าแบบถาวร (`\EFI\nanojsllm\config.ini` และ UEFI NVRAM)

การรัน `/save` จะเขียนทั้งไฟล์ `\EFI\nanojsllm\config.ini` ที่แก้ไขได้ง่ายบนพาร์ติชัน FAT32 ESP และบันทึกไบนารีที่ตรวจสอบด้วย CRC32 ใน UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`) คุณยังสามารถแก้ไข `\EFI\nanojsllm\config.ini` ล่วงหน้าจากระบบปฏิบัติการอื่นก่อนบูตได้เช่นกัน:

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

## หมายเหตุและการแก้ไขปัญหา

- Secure Boot: ไฟล์ไบนารี `BOOTX64.EFI` แบบกำหนดเองที่ไม่ได้ลงลายมือชื่อ จำเป็นต้องปิด Secure Boot ในการตั้งค่า UEFI (หรือลงลายมือชื่อด้วยคีย์ MOK / db ของคุณเอง)
- เอาต์พุตคู่: บนเครื่องที่มี GOP framebuffer ระบบจะแสดงผลพร้อมกันทั้งบนหน้าจอ (พร้อมแถบ HUD แสดง RAM/KV) และทางพอร์ตซีเรียล COM1 (`0x3F8`, 115200 8N1) สำหรับการดีบักแบบไม่มีหน้าจอ
- โมเดลขนาดใหญ่และ RAM: ตรวจสอบให้แน่ใจว่าเครื่องจริงหรือ VM มี RAM เพียงพอสำหรับไฟล์โมเดลรวมกับ KV cache หากจัดสรร KV ไม่สำเร็จ ให้สลับเป็น `/kv q8` ก่อนโหลดโมเดล
- ข้อจำกัดขนาดไฟล์ 4 GiB ของ FAT32: ไฟล์แต่ละไฟล์บนพาร์ติชัน FAT32 ESP ต้องมีขนาดน้อยกว่า `4 GiB - 1` (`4,294,967,295` ไบต์) อย่างเคร่งครัด แต่โมเดลขนาดใหญ่กว่านั้นสามารถก้าวข้ามขีดจำกัดนี้ได้อย่างราบรื่นผ่านไฟล์ GGUF แบบหลายชาร์ด (`-00001-of-0000N.gguf`)
