# NanoJSLLM-UEFI (Máy tính AI Bare-Metal Tự thích ứng Không hệ điều hành)

Ngôn ngữ: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | Tiếng Việt | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) là một ứng dụng UEFI PE32+ độc lập `#![no_std]` `#![no_main]` Pure-Rust không phụ thuộc crate (`BOOTX64.EFI`, `700 KB` trên Linux `x86_64-unknown-uefi` / `901 KB` trên Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 lệnh nhập DLL hệ điều hành) giúp biến bất kỳ máy tính hoặc máy ảo UEFI x86_64 nào thành một máy tính AI cục bộ tức thì — không Linux, không Windows, không libc, không Chrome và không Node.js. Phiên bản này mở rộng độ tương đương lượng tử hóa lên `21` kiểu dữ liệu bare-metal `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, cùng các kiểu mới `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 và `FQ4_G256` dtype 44 với nhân AVX2/F16C + vô hướng được tăng cường kiểm tra biên và an toàn NaN khi `d == 0.0`), tiền tách token BPE `#![no_std]` cho `"llama4"`/`"joyai-llm"`/`"llama3"` (tách số 3 chữ số `\p{N}{1,3}`, `ignore_merges`, dự phòng byte `<0xXX>`) + định dạng hội thoại Muse-Glimmer ATEM + RoPE SWA/theo lớp (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` tiled Q8xQ8 Batched GEMM Prefill, nạp GGUF đa phân mảnh (`-00001-of-0000N.gguf`) vượt qua giới hạn 4 GiB của FAT32, vòng lặp ReAct đa bước `/agent` với máy trạng thái ngữ pháp Ring-0 (`Ring0ToolGrammar`), nạp lười phông chữ CJK ngoài (`\EFI\nanojsllm\font.bin`), tính toán theo lô Ring-0 Intel Gen9-Xe cùng hỗ trợ GPU PCIe bare-metal đa nhà sản xuất phổ quát (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple và bất kỳ GPU/bộ tăng tốc PCIe `0x03`/`0x12` nào), kết hợp các trình điều khiển bare-metal hợp nhất cho Bàn phím (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Chuột/Màn hình cảm ứng (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (liệt kê trực tiếp `EFI_USB_IO_PROTOCOL` + quét lại hot-plug USB sau khi khởi động), Âm thanh và GFX.

## Bắt đầu nhanh: 3 cách khởi động

### 1. Máy tính x86_64 thật qua ổ USB

Yêu cầu: Máy tính x86_64 64-bit có firmware UEFI (UEFI 2.x+), đã tắt Secure Boot trong cài đặt BIOS/UEFI.

Tùy chọn A — Sao chép tệp FAT32 đơn giản (dễ nhất; hoạt động với mọi ổ USB FAT32 sẵn có):
1. Định dạng ổ USB dưới dạng `FAT32`.
2. Sao chép tệp nhị phân EFI đã biên dịch sẵn vào đúng đường dẫn:
   `\EFI\BOOT\BOOTX64.EFI` (từ `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Tạo thư mục `\models\` ở thư mục gốc của ổ USB và đặt các tệp mô hình `.gguf` (tệp đơn hoặc đa phân mảnh `-00001-of-0000N.gguf` vượt qua giới hạn 4 GiB của FAT32) hoặc `.photon` vào trong.
4. Tùy chọn: sao chép hoặc chỉnh sửa `\EFI\nanojsllm\config.ini` cho các cài đặt mặc định, và đặt tệp `\EFI\nanojsllm\font.bin` để nạp lười phông chữ CJK ngoài.
5. Khởi động lại máy tính, mở Menu khởi động UEFI (`F12` / `F8` / `Esc` / `Del`) và chọn ổ USB của bạn.

Tùy chọn B — Ghi trực tiếp ảnh đĩa thô (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Ghi trực tiếp `dist/uefi/nanojsllm-uefi.img` vào ổ USB bằng Rufus (chế độ DD Image) hoặc balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Cảnh báo: Ghi ảnh đĩa thô sẽ xóa sạch hoàn toàn dữ liệu trên ổ USB đích. Hãy kiểm tra kỹ đường dẫn thiết bị đích.

### 2. Máy ảo QEMU + OVMF (Windows / Linux / macOS)

Khởi động ảnh ESP GPT+FAT32 dung lượng `34.04 MB` đã tạo sẵn và xác minh (`dist/uefi/nanojsllm-uefi.img`) trên firmware UEFI OVMF thực tế với AVX2+FMA+F16C và SMP được bật:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Chế độ không màn hình / chỉ cổng nối tiếp (không cần cửa sổ GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Kiểm thử UEFI trực tiếp một lệnh với Docker (Không cần thiết lập máy chủ)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Biên dịch & đóng gói mô hình của riêng bạn (100% Pure-Rust Zero-Node)

Dùng `nanojsllm-shell --build-uefi` để biên dịch `BOOTX64.EFI` (`700 KB` trên Linux `x86_64-unknown-uefi` / `901 KB` trên Windows PE32+) cho đích `x86_64-unknown-uefi`, xác minh tiêu đề PE32+ (0 lệnh nhập OS, `.reloc` hợp lệ), tạo ảnh ESP Protective MBR + Primary/Backup GPT + FAT32 dung lượng `34.04 MB` đã xác minh (`nanojsllm-uefi.img`) và xác minh theo luồng CRC32, FAT1==FAT2, LFN cùng mã băm SHA-256:

```bash
# 1. Cài đặt mục tiêu Rust UEFI một lần duy nhất (yêu cầu rustup)
rustup target add x86_64-unknown-uefi

# 2. Biên dịch BOOTX64.EFI + ảnh ESP GPT/FAT32 có thể khởi động (mặc định đóng gói model/js-nano.q4_0.gguf nếu có)
./nanojsllm-shell --build-uefi

# 3. Đóng gói các mô hình GGUF / PHOTON tùy chỉnh cụ thể vào `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Đóng gói lại ảnh ESP mà không cần biên dịch lại BOOTX64.EFI (dưới 1 giây)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Trong ứng dụng Win32 GUI, chỉ cần nhập vào thanh địa chỉ:
#    nano://uefi
```

Chạy bộ `13` kiểm thử đơn vị bare-metal UEFI `#![no_std]` (`0` cảnh báo dưới `RUSTFLAGS="-D warnings"` trên Windows và Linux `rustc 1.100.1`), bao gồm toán học, `21` kiểu dữ liệu lượng tử hóa `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, cùng `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 và `FQ4_G256` dtype 44 với nhân AVX2/F16C + vô hướng tăng cường kiểm tra biên và an toàn NaN khi `d == 0.0`), `M=8` tiled Q8xQ8 Batched GEMM Prefill, vi nhân 2 hàng, FlashAttention-2, độ tương đương Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, tính toán theo lô Ring-0 Intel Gen9-Xe, trình điều khiển DeviceHub/GFX/Audio tự thích ứng, NVRAM/RAMFS, suy luận GGUF thực tế và độ tương đương Golden Logits 3 lớp (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Bảng điều khiển Ring-0 tương tác & lệnh gạch chéo

Sau khi khởi động, NanoJSLLM-UEFI tự động mở khóa Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), khởi tạo các lõi SMP (`EFI_MP_SERVICES_PROTOCOL`), thăm dò phần cứng PCIe/GOP/Audio/Pointer, nạp `\EFI\nanojsllm\config.ini` + UEFI NVRAM, khôi phục `\EFI\nanojsllm\ramfs.pak` và tự động nạp mô hình đầu tiên (hoặc `default_model` đã lưu) từ `\models\`.

Nhập trực tiếp bất kỳ câu lệnh nào tại dấu nhắc `nano-uefi> ` để trò chuyện, hoặc dùng các lệnh Ring-0 tích hợp sẵn:

| Lệnh | Mô tả |
| --- | --- |
| `/help` | Hiển thị tất cả lệnh Ring-0 |
| `/sys` | Hiển thị CPU, trạng thái Ring-0 AVX2/FMA/F16C, lõi SMP, RAM, GOP, Âm thanh và nguồn cấu hình |
| `/devices` (hoặc `/pci`) | Liệt kê toàn bộ cây PCIe (tất cả nhà sản xuất/kiến trúc GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) & thiết bị trỏ |
| `/gpu` / `/gpu status` | Kiểm tra tất cả GPU được phát hiện, PCIe Gen/độ rộng, kích thước 6-BAR ACPI, ReBAR, GOP carve-out, vùng nhớ VRAM đã xác minh & thống kê DMA |
| `/gpu auto\|vram\|off` | Chuyển đổi chế độ GPU phổ quát (`auto`: EFI Compute / VRAM+SIMD, `vram`: truyền phát burst-DMA trực tiếp từ VRAM GPU vật lý, `off`: CPU) |
| `/gpu bench` | Chạy bài đo băng thông đọc/ghi PCIe DMA VRAM GPU vật lý trực tiếp + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Liệt kê tất cả thiết bị USB đang kết nối qua `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, Bàn phím/Chuột/Bảng vẽ HID, Lưu trữ khối, Hub, Âm thanh) |
| `/usb rescan` | Kết nối lại tất cả bộ điều khiển máy chủ USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) và gắn nóng các ổ USB FAT32 & thiết bị HID mới cắm mà không cần khởi động lại |
| `/input` / `/input status` | Kiểm tra trạng thái Bàn phím (`InputEx`/Phím bổ trợ/LED/Lịch sử/Tab), Chuột/Cảm ứng (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX và PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Điều khiển dự phòng phần cứng Ring-0 `i8042` (`0x60`/`0x64`) cho bàn phím PS/2 Scancode Set 1 & chuột Aux IntelliMouse 3/4-byte |
| `/input serial auto\|on\|off` | Điều khiển đầu vào Ring-0 trực tiếp qua cổng COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Đặt đèn LED CapsLock / NumLock / ScrollLock bàn phím vật lý (`0` hoặc `1`) qua `SimpleTextInputEx::SetState` |
| `/time` | Đọc đồng hồ thời gian thực phần cứng (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Liệt kê tất cả độ phân giải hiển thị UEFI GOP và định dạng điểm ảnh khả dụng |
| `/gfx mode N` | Chuyển độ phân giải màn hình trực tiếp sang chế độ GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Đổi chủ đề giao diện trực tiếp (hoặc nhấp `[Theme]` trên thanh công cụ HUD) |
| `/gfx scale 1\|2` | Chuyển đổi tỷ lệ phông chữ bitmap HiDPI & HUD 1x / 2x |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Điều khiển âm thanh bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Liệt kê (hoặc quét lại hot-plug) tất cả mô hình `.gguf` và `.photon` trên các phân vùng UEFI FAT32 |
| `/load N` | Nạp mô hình `#N` vào RAM bare-metal (sử dụng `BareSession::try_new` xử lý lỗi cấp phát an toàn) |
| `/kv f32\|q8` | Chuyển đổi độ chính xác KV-cache (`f32` hoặc `q8` 8-bit) |
| `/temp F` / `/max N` | Đặt nhiệt độ lấy mẫu (`0.0` = tham lam) và số token sinh tối đa |
| `/smp on\|off` | Bật/tắt suy luận SMP đa lõi qua `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Xóa bộ nhớ đệm KV của cuộc trò chuyện |
| `/bench` | Chạy bài đo hiệu năng vi mô SIMD/bộ nhớ bare-metal |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Quản lý tệp RAMFS trong bộ nhớ (được lưu lại khi chạy `/save`) |
| `/eval EXPR` / `/run F` | Thực thi biểu thức NanoScript hoặc tập lệnh RAMFS trong máy ảo vi mô Ring-0 |
| `/agent <goal>` | Chạy vòng lặp ReAct LLM bare-metal tự trị đa bước với máy trạng thái ngữ pháp Ring-0 (`Ring0ToolGrammar`, tối đa 6 bước, KV bền vững, dừng tức thì tại `]`) và các hành động phần cứng/RAMFS `[TOOL:...]` |
| `/config` | In cấu hình hiện hành (định dạng `INI` và nguồn) |
| `/save` | Lưu cài đặt vào cả ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM và lưu RAMFS vào `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Nạp lại cài đặt từ ESP / NVRAM (áp dụng `gfx_mode`, chủ đề, tỷ lệ, âm thanh và lượng tử hóa KV) |
| `/factory-reset` | Xóa cấu hình ESP + UEFI NVRAM và áp dụng lại mặc định tự thích ứng theo phần cứng |
| `/hotload <path.efi>` | Khởi chạy nối tiếp một tệp nhị phân `.efi` khác trực tiếp không cần khởi động lại |
| `/mascot` (hoặc `/bird` / `/logo`) | Hiển thị thẻ chào mừng linh vật pixel-art Chim Xanh `32x32` 48 màu không cấp phát bộ nhớ tích hợp sẵn (cũng có thể nhấp ở góc trên bên trái HUD) |
| `/clear` / `/reboot` / `/shutdown` | Xóa màn hình, khởi động lại nóng hoặc tắt nguồn ACPI qua `ResetSystem` |

## Cấu hình bền vững (`\EFI\nanojsllm\config.ini` & UEFI NVRAM)

Chạy `/save` sẽ ghi đồng thời tệp `\EFI\nanojsllm\config.ini` có thể chỉnh sửa thủ công trên phân vùng ESP FAT32 và một bản ghi nhị phân đã xác minh CRC32 trong UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Bạn cũng có thể chỉnh sửa trước `\EFI\nanojsllm\config.ini` từ một hệ điều hành khác trước khi khởi động:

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

## Lưu ý & Khắc phục sự cố

- Secure Boot: Các tệp nhị phân `BOOTX64.EFI` tùy chỉnh chưa được ký số yêu cầu tắt Secure Boot trong phần thiết lập UEFI (hoặc tự ký bằng khóa MOK / db của riêng bạn).
- Đầu ra kép: Trên các máy có bộ đệm khung hình GOP, kết quả hiển thị đồng thời trên màn hình (kèm thanh HUD RAM/KV) và trên cổng nối tiếp COM1 (`0x3F8`, 115200 8N1) để gỡ lỗi không màn hình.
- Mô hình lớn & RAM: Đảm bảo máy thật hoặc máy ảo có đủ RAM cho tệp mô hình cộng với KV cache. Nếu mô hình không cấp phát được KV, hãy chuyển sang `/kv q8` trước khi nạp.
- Giới hạn tệp 4 GiB của FAT32: Mỗi tệp riêng lẻ trên phân vùng ESP FAT32 phải nhỏ hơn chặt chẽ `4 GiB - 1` (`4,294,967,295` byte); các mô hình lớn hơn vượt qua giới hạn này mượt mà thông qua các tệp GGUF đa phân mảnh (`-00001-of-0000N.gguf`).
