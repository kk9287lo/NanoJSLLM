# NanoJSLLM-UEFI (رایانه هوش مصنوعی Bare-Metal خودتطبیق بدون سیستم‌عامل)

زبان‌ها: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | فارسی | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI نسخه `v2.0.0` (`uefi/`) یک برنامه مستقل UEFI PE32+ با Rust خالص به صورت `#![no_std]` `#![no_main]` و بدون هیچ crate خارجی (`BOOTX64.EFI`، حجم `700 KB` در Linux `x86_64-unknown-uefi` / `901 KB` در Windows PE32+، `Subsystem=10 EFI_APPLICATION`، صفر ایمپورت OS DLL) است که هر رایانه x86_64 دارای UEFI یا ماشین مجازی را به یک رایانه هوش مصنوعی محلی فوری تبدیل می‌کند — بدون Linux، بدون Windows، بدون libc، بدون Chrome و بدون Node.js. این نسخه شامل برابری کوانتیزاسیون برای `21` نوع داده bare-metal `#![no_std]` (`F32`، `F16`، `BF16`، `Q8_0`، `Q4_0`، `Q4_1`، `Q5_0`، `Q5_1`، `Q2_K`، `Q3_K`، `Q4_K`، `Q5_K`، `Q6_K`، `IQ4_NL`، `IQ4_XS`، `MXFP4`، `NVFP4`، به‌علاوه `Q1_0` نوع 41، `Q2_0` نوع 42، `F8_E4M3` نوع 43 و `FQ4_G256` نوع 44 با کرنل‌های AVX2/F16C و اسکالر مقاوم در برابر مرز حافظه و ایمن در برابر NaN هنگام `d == 0.0`)، پیش‌توکنیزاسیون BPE در `#![no_std]` برای `"llama4"`/`"joyai-llm"`/`"llama3"` (تفکیک‌های 3 رقمی `\p{N}{1,3}`، `ignore_merges`، پشتیبان بایتی `<0xXX>`) + قالب‌بندی گفت‌وگوی Muse-Glimmer ATEM + RoPE مبتنی بر SWA/هر لایه (`freq_base_swa`، `no_rope_layer_interval`، `embd_norm`، `attn_gate`، `post_norm_eps`)، پیش‌پرکردن Batched GEMM کاشی‌بندی‌شده `M=8` از نوع Q8xQ8، حلقه ReAct چندمرحله‌ای `/agent` با ماشین حالت گرامر Ring-0 (`Ring0ToolGrammar`)، بارگذاری GGUF چندبخشی (`-00001-of-0000N.gguf`) برای عبور از محدودیت 4 GiB در FAT32، بارگذاری تنبل فونت خارجی CJK (`\EFI\nanojsllm\font.bin`)، پردازش دسته‌ای Ring-0 برای Intel Gen9-Xe، درایورهای فراگیر bare-metal برای پردازنده‌های گرافیکی PCIe چندسازنده (NVIDIA، AMD، Intel، VirtIO-GPU، QEMU/Bochs، RedHat QXL، VMware SVGA، VirtualBox VMSVGA، Hyper-V، ASPEED، Matrox، Moore Threads، Qualcomm، ARM، Apple و هر GPU یا شتاب‌دهنده PCIe با کلاس `0x03`/`0x12`) و درایورهای یکپارچه bare-metal برای HID/USB/PS2/Audio/GFX از جمله صفحه‌کلید (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`)، ماوس/صفحه‌لمسی (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) و USB (شناسایی زنده `EFI_USB_IO_PROTOCOL` + اسکن مجدد اتصال داغ USB پس از بوت) است.

## شروع سریع: 3 روش برای بوت کردن

### 1. رایانه واقعی x86_64 از طریق فلش USB

پیش‌نیازها: رایانه 64 بیتی x86_64 با میان‌افزار UEFI (نسخه UEFI 2.x+) و غیرفعال بودن Secure Boot در تنظیمات BIOS/UEFI.

روش A — کپی ساده فایل روی FAT32 (ساده‌ترین روش؛ قابل اجرا با هر فلش USB فرمت‌شده با FAT32):
1. یک فلش USB را با سیستم فایل `FAT32` فرمت کنید.
2. فایل اجرایی EFI از پیش کامپایل‌شده را در مسیر دقیق زیر کپی کنید:
   `\EFI\BOOT\BOOTX64.EFI` (از مسیر `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. یک پوشه به نام `\models\` در ریشه فلش USB بسازید و فایل‌های مدل `.gguf` (تک‌فایل یا چندبخشی `-00001-of-0000N.gguf` برای مدل‌های بزرگ‌تر از 4 GiB) یا `.photon` را داخل آن قرار دهید.
4. اختیاری: فایل `\EFI\nanojsllm\config.ini` را برای تنظیمات پیش‌فرض کپی یا ویرایش کنید و فونت خارجی CJK را برای بارگذاری تنبل در مسیر `\EFI\nanojsllm\font.bin` قرار دهید.
5. رایانه را مجدداً راه‌اندازی کنید، منوی بوت UEFI را باز کنید (`F12` / `F8` / `Esc` / `Del`) و فلش USB خود را انتخاب کنید.

روش B — نوشتن مستقیم ایمیج خام دیسک (`dist/uefi/nanojsllm-uefi.img`، ایمیج تاییدشده GPT+FAT32 ESP با حجم `34.04 MB`):
- Windows: فایل `dist/uefi/nanojsllm-uefi.img` را مستقیماً با استفاده از Rufus (در حالت DD Image) یا balenaEtcher روی فلش USB بنویسید.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- هشدار: نوشتن خام، تمام اطلاعات فلش USB مقصد را کاملاً پاک می‌کند. مسیر دستگاه مقصد را با دقت دوچندان بررسی کنید.

### 2. ماشین مجازی QEMU + OVMF (Windows / Linux / macOS)

ایمیج آماده GPT+FAT32 ESP (`dist/uefi/nanojsllm-uefi.img`) را روی میان‌افزار واقعی OVMF UEFI با قابلیت‌های فعال AVX2+FMA+F16C و SMP بوت کنید:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# حالت headless / صرفاً کنسول سریال (بدون نیاز به پنجره گرافیکی)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. آزمایش زنده UEFI با یک دستور در Docker (بدون تنظیمات روی میزبان)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## ساخت و بسته‌بندی مدل‌های اختصاصی شما (100% Pure-Rust بدون Node)

از دستور `nanojsllm-shell --build-uefi` برای کامپایل کردن `BOOTX64.EFI` برای هدف `x86_64-unknown-uefi` (`700 KB` در Linux / `901 KB` در Windows PE32+)، راستی‌آزمایی سرآیندهای PE32+ (صفر ایمپورت سیستم‌عامل، بخش `.reloc` معتبر)، تولید ایمیج تاییدشده Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img` با حجم `34.04 MB`) و راستی‌آزمایی جریانی CRC32، FAT1==FAT2، LFN و چک‌سام‌های SHA-256 استفاده کنید:

```bash
# 1. نصب هدف UEFI برای Rust یک بار برای همیشه (نیازمند rustup)
rustup target add x86_64-unknown-uefi

# 2. ساخت BOOTX64.EFI + ایمیج قابل بوت GPT/FAT32 ESP (به‌طور پیش‌فرض در صورت وجود model/js-nano.q4_0.gguf را بسته‌بندی می‌کند)
./nanojsllm-shell --build-uefi

# 3. بسته‌بندی مدل‌های سفارشی GGUF / PHOTON در dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. بسته‌بندی مجدد ایمیج ESP بدون کامپایل دوباره BOOTX64.EFI (زیر 1 ثانیه)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. در برنامه رابط گرافیکی Win32 GUI، کافی است در نوار آدرس وارد کنید:
#    nano://uefi
```

مجموعه تاییدشده آزمون‌های واحد `#![no_std]` را اجرا کنید (`13` آزمون واحد UEFI bare-metal، با `0` هشدار تحت `RUSTFLAGS="-D warnings"` در Windows و Linux با `rustc 1.100.1`): ریاضیات، برابری کوانتیزاسیون `21` نوع داده (`F32`، `F16`، `BF16`، `Q8_0`، `Q4_0`، `Q4_1`، `Q5_0`، `Q5_1`، `Q2_K`، `Q3_K`، `Q4_K`، `Q5_K`، `Q6_K`، `IQ4_NL`، `IQ4_XS`، `MXFP4`، `NVFP4`، `Q1_0` نوع 41، `Q2_0` نوع 42، `F8_E4M3` نوع 43 و `FQ4_G256` نوع 44 با کرنل‌های AVX2/F16C و اسکالر مقاوم به مرز و ایمن در برابر NaN در `d == 0.0`)، پیش‌پرکردن `M=8` Q8xQ8 Batched GEMM، میکروکرنل‌های 2-ردیفه، FlashAttention-2، برابری Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE، درایورهای خودتطبیق DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + پردازش دسته‌ای Intel Gen9-Xe در Ring-0، NVRAM/RAMFS، استنتاج واقعی GGUF و برابری 3-لایه Golden Logits (`js_vs_uefi=4.53e-6`، `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## کنسول تعاملی Ring-0 و دستورهای اسلش

پس از بوت شدن، NanoJSLLM-UEFI به‌صورت خودکار قابلیت‌های Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`) را باز می‌کند، هسته‌های SMP (`EFI_MP_SERVICES_PROTOCOL`) را مقداردهی اولیه می‌کند، سخت‌افزار PCIe/GOP/Audio/Pointer را شناسایی می‌کند، فایل `\EFI\nanojsllm\config.ini` + UEFI NVRAM را بارگذاری می‌کند، فایل `\EFI\nanojsllm\ramfs.pak` را بازیابی می‌کند و اولین مدل (یا مدل ذخیره‌شده در `default_model`) را از `\models\` به‌صورت خودکار بارگذاری می‌کند.

برای گفت‌وگو، هر پرامپتی را مستقیماً جلوی `nano-uefi> ` تایپ کنید یا از دستورهای داخلی Ring-0 استفاده کنید:

| دستور | توضیحات |
| --- | --- |
| `/help` | نمایش تمام دستورهای Ring-0 |
| `/sys` | نمایش CPU، وضعیت Ring-0 AVX2/FMA/F16C، هسته‌های SMP، RAM، GOP، صدا و منبع پیکربندی |
| `/devices` (یا `/pci`) | فهرست‌کردن درخت کامل PCIe (تمامی سازندگان/معماری‌های GPU، NVMe، AHCI، HDA، USB، NIC/MAC، VirtIO) و Pointer |
| `/gpu` / `/gpu status` | بررسی همه پردازنده‌های گرافیکی شناسایی‌شده، نسل/پهنای باند PCIe، اندازه‌های 6-BAR ACPI، ReBAR، فضای GOP، مخزن تاییدشده VRAM و آمار DMA |
| `/gpu auto\|vram\|off` | تغییر حالت فراگیر GPU (`auto`: محاسبات EFI / VRAM+SIMD، `vram`: جریان زنده burst-DMA روی VRAM فیزیکی GPU، `off`: CPU) |
| `/gpu bench` | اجرای بنچمارک زنده پهنای باند خواندن/نوشتن PCIe DMA در VRAM فیزیکی GPU + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | فهرست‌کردن همه دستگاه‌های USB متصل از طریق `EFI_USB_IO_PROTOCOL` (`VID:PID`، USB 1.1/2.0/3.x، صفحه‌کلید/ماوس/تبلت HID، حافظه انبوه، هاب، صدا) |
| `/usb rescan` | اتصال مجدد همه کنترلرهای میزبان PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) و اتصال داغ درایوهای USB FAT32 و دستگاه‌های HID جدید بدون نیاز به راه‌اندازی مجدد |
| `/input` / `/input status` | بررسی وضعیت صفحه‌کلید (`InputEx`/Modifiers/LEDs/History/Tab)، ماوس/لمس (`SimplePointer` + `AbsolutePointer`)، دریافت COM1 VT100 و PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | کنترل پشتیبان سخت‌افزاری Ring-0 `i8042` (`0x60`/`0x64`) برای صفحه‌کلید PS/2 Scancode Set 1 و ماوس Aux IntelliMouse 3/4 بایتی |
| `/input serial auto\|on\|off` | کنترل ورودی مستقیم Ring-0 COM1 UART (`0x3F8`) با کدگذاری UTF-8 / ANSI VT100 |
| `/input leds C N S` | تنظیم چراغ‌های فیزیکی CapsLock / NumLock / ScrollLock صفحه‌کلید (`0` یا `1`) از طریق `SimpleTextInputEx::SetState` |
| `/time` | خواندن ساعت بی‌درنگ سخت‌افزاری (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | نمایش فهرست تمام وضوح‌های نمایشگر UEFI GOP و فرمت‌های پیکسلی در دسترس |
| `/gfx mode N` | تغییر زنده وضوح تصویر به حالت GOP شماره `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | تغییر زنده پوسته رابط کاربری (یا کلیک روی `[Theme]` در نوار ابزار HUD) |
| `/gfx scale 1\|2` | جابه‌جایی مقیاس 1x / 2x برای فونت بیت‌مپ HiDPI و HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | کنترل صدای bare-metal از طریق Intel HDA MMIO / بلندگوی PC مبتنی بر PIT |
| `/models` / `/models rescan` | فهرست‌کردن (یا اسکن مجدد اتصال داغ) تمام مدل‌های `.gguf` و `.photon` در پارتیشن‌های UEFI FAT32 |
| `/load N` | بارگذاری مدل شماره `#N` در حافظه RAM bare-metal (با استفاده از `BareSession::try_new` ایمن در برابر خطا) |
| `/kv f32\|q8` | تغییر دقت کش KV (`f32` یا `q8` 8 بیتی) |
| `/temp F` / `/max N` | تنظیم دمای نمونه‌برداری (`0.0` = حریصانه / greedy) و حداکثر توکن‌های تولیدی |
| `/smp on\|off` | فعال یا غیرفعال کردن استنتاج چندهسته‌ای SMP از طریق `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | پاک‌سازی کش KV گفت‌وگو |
| `/bench` | اجرای میکروبنچمارک bare-metal برای SIMD و حافظه |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | مدیریت فایل‌های RAMFS داخل حافظه (با دستور `/save` ذخیره دائمی می‌شوند) |
| `/eval EXPR` / `/run F` | اجرای عبارت‌های NanoScript یا اسکریپت‌های RAMFS در ماشین مجازی کوچک Ring-0 |
| `/agent <goal>` | اجرای حلقه خودکار چندمرحله‌ای bare-metal ReAct LLM با ماشین حالت گرامر Ring-0 (`Ring0ToolGrammar`) و اکشن‌های سخت‌افزاری/RAMFS با قالب `[TOOL:...]` |
| `/config` | چاپ پیکربندی فعال (فرمت `INI` و منبع آن) |
| `/save` | ذخیره دائمی تنظیمات هم در ESP `\EFI\nanojsllm\config.ini` و هم در UEFI NVRAM، و ذخیره RAMFS در `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | بارگذاری مجدد تنظیمات از ESP / NVRAM (اعمال `gfx_mode`، پوسته، مقیاس، صدا و کوانتیزاسیون KV) |
| `/factory-reset` | پاک‌کردن پیکربندی ESP + UEFI NVRAM و اعمال مجدد پیش‌فرض‌های منطبق با سخت‌افزار |
| `/hotload <path.efi>` | بارگذاری زنجیره‌ای (chainload) یک فایل اجرایی `.efi` دیگر به‌صورت مستقیم بدون راه‌اندازی مجدد |
| `/mascot` (یا `/bird` / `/logo`) | نمایش کارت خوشامدگویی داخلی هنر پیکسلی 32x32 با 48 رنگ و بدون تخصیص حافظه از نماد پرنده آبی (قابل کلیک در گوشه بالا-چپ HUD نیز هست) |
| `/clear` / `/reboot` / `/shutdown` | پاک‌کردن صفحه، راه‌اندازی مجدد گرم یا خاموش‌کردن ACPI از طریق `ResetSystem` |

## پیکربندی دائمی (`\EFI\nanojsllm\config.ini` و UEFI NVRAM)

اجرای `/save` هم فایل قابل ویرایش `\EFI\nanojsllm\config.ini` را روی پارتیشن FAT32 ESP می‌نویسد و هم یک رکورد باینری تاییدشده با CRC32 در حافظه UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`) ثبت می‌کند. همچنین می‌توانید پیش از بوت شدن، فایل `\EFI\nanojsllm\config.ini` را از طریق سیستم‌عامل دیگری ویرایش کنید:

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

## نکات و عیب‌یابی

- Secure Boot: فایل‌های اجرایی `BOOTX64.EFI` سفارشی و امضانشده نیازمند غیرفعال بودن Secure Boot در تنظیمات UEFI هستند (یا می‌توانید آن‌ها را با کلید MOK / db خودتان امضا کنید).
- خروجی دوگانه: در دستگاه‌های دارای فریم‌بافر GOP، خروجی به‌طور هم‌زمان روی نمایشگر (همراه با نوارهای HUD برای RAM/KV) و روی پورت سریال COM1 (`0x3F8`، نرخ 115200 8N1) جهت اشکال‌زدایی headless نمایش داده می‌شود.
- مدل‌های بزرگ و حافظه RAM: اطمینان حاصل کنید دستگاه یا ماشین مجازی شما به اندازه کافی RAM برای فایل مدل و کش KV داشته باشد. اگر تخصیص کش KV برای یک مدل با خطا مواجه شد، پیش از بارگذاری به `/kv q8` تغییر وضعیت دهید.
- محدودیت 4 GiB فایل در FAT32: اندازه هر فایل منفرد روی پارتیشن FAT32 ESP باید اکیداً کمتر از `4 GiB - 1` (`4,294,967,295` بایت) باشد؛ مدل‌های بزرگ‌تر به‌طور یکپارچه از طریق فایل‌های GGUF چندبخشی (`-00001-of-0000N.gguf`) از این محدودیت عبور می‌کنند.
