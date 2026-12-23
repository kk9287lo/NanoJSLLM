# NanoJSLLM-UEFI (حاسوب ذكاء اصطناعي ذاتي التكيف يعمل مباشرة على العتاد بدون نظام تشغيل)

اللغات: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | العربية | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) هو تطبيق UEFI PE32+ مستقل مكتوب بلغة Rust نقية باستخدام `#![no_std]` و`#![no_main]` دون أي حزم خارجية (`BOOTX64.EFI` بحجم `700 KB` على Linux `x86_64-unknown-uefi` / `901 KB` على Windows PE32+، وبنوع `Subsystem=10 EFI_APPLICATION`، ومع 0 استيرادات DLL من أي نظام تشغيل)، يحوّل أي حاسوب أو جهاز افتراضي x86_64 يدعم UEFI إلى حاسوب ذكاء اصطناعي محلي فوري — دون Linux ودون Windows ودون libc ودون Chrome ودون Node.js. يوفّر النظام تكافؤ تكميم لـ `21` نوع بيانات `#![no_std]` مباشرة على العتاد (`F32` و`F16` و`BF16` و`Q8_0` و`Q4_0` و`Q4_1` و`Q5_0` و`Q5_1` و`Q2_K` و`Q3_K` و`Q4_K` و`Q5_K` و`Q6_K` و`IQ4_NL` و`IQ4_XS` و`MXFP4` و`NVFP4`، بالإضافة إلى `Q1_0` نوع 41 و`Q2_0` نوع 42 و`F8_E4M3` نوع 43 و`FQ4_G256` نوع 44 مع نوى AVX2/F16C ونوى عددية محصّنة للحدود وآمنة من NaN عند `d == 0.0`)، وتقسيم BPE الأولي `#![no_std]` لنماذج `"llama4"`/`"joyai-llm"`/`"llama3"` (تقسيم الأرقام من 3 خانات `\p{N}{1,3}` و`ignore_merges` والرجوع البايتي `<0xXX>`) + تنسيق محادثة Muse-Glimmer ATEM + ترميز RoPE بنمط SWA/لكل طبقة (`freq_base_swa` و`no_rope_layer_interval` و`embd_norm` و`attn_gate` و`post_norm_eps`)، وملء مسبق Batched GEMM مقسّم ببلاطات `M=8` من نوع Q8xQ8، وحلقة `/agent` متعددة الخطوات بنمط ReAct مع آلة حالة نحوية في Ring-0 (`Ring0ToolGrammar`)، وتحميل نماذج GGUF متعددة الأجزاء (`-00001-of-0000N.gguf`) لتجاوز حد 4 GiB في FAT32، وتحميل كسول لخط CJK خارجي (`\EFI\nanojsllm\font.bin`)، وحوسبة دفعات Intel Gen9-Xe في Ring-0، مع برامج تشغيل شاملة مباشرة على العتاد لبطاقات الرسوميات PCIe متعددة المصنّعين (NVIDIA وAMD وIntel وVirtIO-GPU وQEMU/Bochs وRedHat QXL وVMware SVGA وVirtualBox VMSVGA وHyper-V وASPEED وMatrox وMoore Threads وQualcomm وARM وApple وأي بطاقة GPU/مسرّع PCIe من الفئة `0x03`/`0x12`) وأجهزة HID وUSB وPS/2 والصوت والرسوميات (لوحة المفاتيح عبر `SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`، والفأرة/شاشة اللمس عبر `SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse، وسرد حي عبر `EFI_USB_IO_PROTOCOL` + إعادة فحص التوصيل الفوري USB بعد الإقلاع).

## البدء السريع: 3 طرق للإقلاع

### 1. حاسوب x86_64 حقيقي عبر ذاكرة USB

المتطلبات: حاسوب x86_64 بمعمارية 64 بت مع برمجيات UEFI الثابتة (UEFI 2.x+)، وتعطيل Secure Boot في إعدادات BIOS/UEFI.

الخيار أ — نسخ ملفات بسيط على FAT32 (الأسهل؛ يعمل مع أي ذاكرة USB مهيأة مسبقاً بنظام FAT32):
1. هيّئ ذاكرة USB بنظام الملفات `FAT32`.
2. انسخ ملف EFI الثنائي المبني مسبقاً إلى المسار الدقيق:
   `\EFI\BOOT\BOOTX64.EFI` (من `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. أنشئ مجلداً باسم `\models\` في جذر ذاكرة USB وضع بداخله أي ملفات نماذج `.gguf` (ملف واحد أو متعدد الأجزاء `-00001-of-0000N.gguf` لتجاوز حد 4 GiB في FAT32) أو `.photon`.
4. اختياري: انسخ أو عدّل الملف `\EFI\nanojsllm\config.ini` لضبط الإعدادات الافتراضية، وضع خط CJK الخارجي بالمسار `\EFI\nanojsllm\font.bin` للتحميل الكسول وعرض خطوط CJK الكاملة.
5. أعد تشغيل الحاسوب، وافتح قائمة إقلاع UEFI (`F12` / `F8` / `Esc` / `Del`)، ثم اختر ذاكرة USB الخاصة بك.

الخيار ب — كتابة صورة القرص الخام مباشرة (`dist/uefi/nanojsllm-uefi.img`، صورة GPT+FAT32 ESP موثقة بحجم `34.04 MB`):
- Windows: اكتب `dist/uefi/nanojsllm-uefi.img` مباشرة على ذاكرة USB باستخدام Rufus (بوضع DD Image) أو balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- تحذير: تؤدي الكتابة الخام إلى مسح ذاكرة USB المستهدفة بالكامل. تحقق مرتين من مسار الجهاز المستهدف قبل التنفيذ.

### 2. جهاز افتراضي QEMU + OVMF (Windows / Linux / macOS)

أقلع صورة ESP المبنية مسبقاً بنظام GPT+FAT32 (`dist/uefi/nanojsllm-uefi.img`) على برمجيات OVMF UEFI الحقيقية مع تفعيل AVX2+FMA+F16C وSMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# وضع بدون شاشة / منفذ تسلسلي فقط (لا حاجة لنافذة رسومية)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. اختبار UEFI حي عبر Docker بأمر واحد (بدون أي إعداد على الجهاز المضيف)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## بناء وتضمين نماذجك الخاصة (100% Zero-Node Pure-Rust)

استخدم `nanojsllm-shell --build-uefi` لترجمة `BOOTX64.EFI` للهدف `x86_64-unknown-uefi` (`700 KB` على Linux / `901 KB` على Windows PE32+)، والتحقق من ترويسات PE32+ الخاصة به (0 استيرادات نظام تشغيل، وقسم `.reloc` صالح)، وتوليد صورة Protective MBR + Primary/Backup GPT + FAT32 ESP موثقة (`nanojsllm-uefi.img` بحجم `34.04 MB`)، والتحقق بالتدفق من CRC32 وتطابق FAT1==FAT2 وLFN وبصمات SHA-256:

```bash
# 1. تثبيت هدف Rust الخاص بـ UEFI مرة واحدة (يتطلب rustup)
rustup target add x86_64-unknown-uefi

# 2. بناء BOOTX64.EFI + صورة ESP GPT/FAT32 قابلة للإقلاع (تضمّن model/js-nano.q4_0.gguf افتراضياً إن وُجد)
./nanojsllm-shell --build-uefi

# 3. تضمين نماذج GGUF / PHOTON مخصصة داخل dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. إعادة حزم صورة ESP دون إعادة ترجمة BOOTX64.EFI (في أقل من ثانية واحدة)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. داخل تطبيق Win32 GUI، أدخل ببساطة في شريط العنوان:
#    nano://uefi
```

شغّل حزمة اختبارات الوحدة `#![no_std]` الموثقة (`13` اختبار وحدة UEFI مباشرة على العتاد، مع `0` تحذيرات تحت `RUSTFLAGS="-D warnings"` على Windows وLinux بإصدار `rustc 1.100.1`): تغطي الرياضيات، وتكافؤ التكميم لـ `21` نوع بيانات (`F32` و`F16` و`BF16` و`Q8_0` و`Q4_0` و`Q4_1` و`Q5_0` و`Q5_1` و`Q2_K` و`Q3_K` و`Q4_K` و`Q5_K` و`Q6_K` و`IQ4_NL` و`IQ4_XS` و`MXFP4` و`NVFP4` `.scale` و`Q1_0` نوع 41 و`Q2_0` نوع 42 و`F8_E4M3` نوع 43 و`FQ4_G256` نوع 44 بنوى AVX2/F16C وعددية محصّنة للحدود وآمنة من NaN عند `d == 0.0`)، وملء `M=8` Q8xQ8 Batched GEMM المسبق، والنوى المصغرة ثنائية الصفوف، وFlashAttention-2، وتكافؤ Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE، وبرامج تشغيل DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 وحوسبة دفعات Intel Gen9-Xe، وNVRAM/RAMFS، والاستدلال الفعلي لـ GGUF، وتكافؤ Golden Logits ثلاثي الطبقات (`js_vs_uefi=4.53e-6`، `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## وحدة التحكم التفاعلية في Ring-0 وأوامر الشرطة المائلة

بعد الإقلاع، يفتح NanoJSLLM-UEFI تلقائياً تعليمات Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`)، ويهيّئ أنوية SMP (`EFI_MP_SERVICES_PROTOCOL`)، ويفحص عتاد PCIe وGOP والصوت والمؤشر، ويحمّل `\EFI\nanojsllm\config.ini` مع ذاكرة UEFI NVRAM، ويستعيد `\EFI\nanojsllm\ramfs.pak`، ويحمّل تلقائياً أول نموذج (أو النموذج المحفوظ في `default_model`) من `\models\`.

اكتب أي مطالبة مباشرة عند المحث `nano-uefi> ` للمحادثة، أو استخدم أوامر Ring-0 المدمجة:

| الأمر | الوصف |
| --- | --- |
| `/help` | عرض جميع أوامر Ring-0 |
| `/sys` | عرض المعالج، وحالة Ring-0 AVX2/FMA/F16C، وأنوية SMP، والذاكرة RAM، وGOP، والصوت، ومصدر الإعدادات |
| `/devices` (أو `/pci`) | سرد شجرة PCIe الكاملة (جميع مصنّعي/معماريات GPU وNVMe وAHCI وHDA وUSB وNIC/MAC وVirtIO) والمؤشر |
| `/gpu` / `/gpu status` | فحص جميع بطاقات GPU المكتشفة، وجيل/عرض PCIe، وأحجام ACPI للـ 6-BAR، وReBAR، ومنطقة GOP المحجوزة، ومجمع VRAM الموثق، وإحصائيات DMA |
| `/gpu auto\|vram\|off` | تبديل وضع GPU الشامل (`auto`: EFI Compute / VRAM+SIMD، `vram`: بث burst-DMA حي عبر ذاكرة VRAM الفيزيائية للـ GPU، `off`: المعالج CPU) |
| `/gpu bench` | تشغيل اختبار أداء حي لعرض نطاق القراءة/الكتابة لـ PCIe DMA في ذاكرة VRAM الفيزيائية للـ GPU + اختبار Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | سرد جميع أجهزة USB المتصلة عبر `EFI_USB_IO_PROTOCOL` (`VID:PID` وUSB 1.1/2.0/3.x ولوحة المفاتيح/الفأرة/الجهاز اللوحي HID والتخزين كبير السعة والموزع والصوت) |
| `/usb rescan` | إعادة توصيل جميع متحكمات مضيف PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) وتركيب أقراص USB بنظام FAT32 وأجهزة HID الموصولة حديثاً فوراً دون إعادة التشغيل |
| `/input` / `/input status` | فحص حالة لوحة المفاتيح (`InputEx`/المعدّلات/مصابيح LED/السجل/Tab) والفأرة/اللمس (`SimplePointer` + `AbsolutePointer`) واستقبال COM1 VT100 وPS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | التحكم في الاحتياطي العتادي في Ring-0 عبر `i8042` (`0x60`/`0x64`) للوحة مفاتيح PS/2 Scancode Set 1 وفأرة Aux IntelliMouse بـ 3/4 بايت |
| `/input serial auto\|on\|off` | التحكم في الإدخال المباشر في Ring-0 عبر المنفذ التسلسلي COM1 UART (`0x3F8`) بنمط UTF-8 / ANSI VT100 |
| `/input leds C N S` | ضبط مصابيح LED الفيزيائية للوحة المفاتيح CapsLock / NumLock / ScrollLock (`0` أو `1`) عبر `SimpleTextInputEx::SetState` |
| `/time` | قراءة ساعة الوقت الحقيقي العتادية (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | عرض جميع دقات شاشة UEFI GOP وتنسيقات البكسل المتاحة |
| `/gfx mode N` | تبديل دقة الشاشة مباشرة إلى وضع GOP رقم `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | تبديل سمة الواجهة مباشرة (أو النقر على `[Theme]` في شريط أدوات HUD) |
| `/gfx scale 1\|2` | التبديل بين مقياس HiDPI 1x و2x للخط النقطي وشريط HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | التحكم في صوت العتاد المباشر عبر Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | عرض (أو إعادة الفحص الفوري عند التوصيل) جميع نماذج `.gguf` و`.photon` المكتشفة عبر وحدات تخزين UEFI FAT32 |
| `/load N` | تحميل النموذج رقم `#N` إلى ذاكرة RAM المباشرة (يستخدم `BareSession::try_new` القابل لمعالجة الأخطاء) |
| `/kv f32\|q8` | تبديل دقة ذاكرة KV المؤقتة (`f32` أو `q8` بـ 8 بت) |
| `/temp F` / `/max N` | ضبط درجة حرارة أخذ العينات (`0.0` = جشع/حتمي) والحد الأقصى للرموز المولَّدة |
| `/smp on\|off` | تفعيل أو تعطيل الاستدلال متعدد الأنوية SMP عبر `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | مسح ذاكرة KV المؤقتة للمحادثة |
| `/bench` | تشغيل اختبار أداء مصغر لـ SIMD والذاكرة مباشرة على العتاد |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | إدارة ملفات RAMFS في الذاكرة (تُحفظ بشكل دائم عند تنفيذ `/save`) |
| `/eval EXPR` / `/run F` | تنفيذ تعبيرات NanoScript أو سكربتات RAMFS داخل الآلة الافتراضية المصغرة في Ring-0 |
| `/agent <goal>` | تشغيل حلقة ReAct LLM مستقلة متعددة الخطوات مباشرة على العتاد مع آلة حالة نحوية في Ring-0 (`Ring0ToolGrammar`) وإجراءات عتاد/RAMFS بصيغة `[TOOL:...]` |
| `/config` | طباعة الإعدادات النشطة (بتنسيق `INI` ومصدرها) |
| `/save` | حفظ الإعدادات في كل من `\EFI\nanojsllm\config.ini` على ESP وUEFI NVRAM، وحفظ RAMFS في `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | إعادة تحميل الإعدادات من ESP / NVRAM (يطبق `gfx_mode` والسمة والمقياس والصوت وتكميم KV) |
| `/factory-reset` | مسح إعدادات ESP وUEFI NVRAM وإعادة تطبيق الإعدادات الافتراضية المتكيفة مع العتاد |
| `/hotload <path.efi>` | تحميل تسلسلي مباشر لملف `.efi` آخر دون إعادة التشغيل |
| `/mascot` (أو `/bird` / `/logo`) | عرض بطاقة الترحيب المدمجة بدقة `32x32` و48 لوناً دون تخصيص ذاكرة لتميمة الطائر الأزرق بفن البكسل (قابلة للنقر أيضاً في أعلى يسار HUD) |
| `/clear` / `/reboot` / `/shutdown` | مسح الشاشة، أو إعادة التشغيل الدافئ، أو إيقاف التشغيل عبر ACPI باستخدام `ResetSystem` |

## الإعدادات الدائمة (`\EFI\nanojsllm\config.ini` وUEFI NVRAM)

يؤدي تشغيل `/save` إلى كتابة ملف `\EFI\nanojsllm\config.ini` القابل للتحرير البشري على قسم FAT32 ESP، إضافة إلى سجل ثنائي موثق بـ CRC32 داخل ذاكرة UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). يمكنك أيضاً تعديل `\EFI\nanojsllm\config.ini` مسبقاً من نظام تشغيل آخر قبل الإقلاع:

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

## ملاحظات واستكشاف الأخطاء وإصلاحها

- ميزة Secure Boot: تتطلب ملفات `BOOTX64.EFI` المخصصة غير الموقّعة تعطيل Secure Boot في إعدادات UEFI (أو توقيعها ذاتياً باستخدام مفتاح MOK / db الخاص بك).
- الإخراج المزدوج: على الأجهزة المزوّدة بمخزن إطارات GOP، يُعرض الإخراج في آنٍ واحد على الشاشة (مع أشرطة HUD للذاكرة RAM وKV) وعلى المنفذ التسلسلي COM1 (`0x3F8`، بمعدل 115200 8N1) للتنقيح دون شاشة.
- النماذج الكبيرة وذاكرة RAM: تأكد من امتلاك جهازك أو الجهاز الافتراضي ذاكرة RAM كافية لملف النموذج بالإضافة إلى ذاكرة KV المؤقتة. إذا فشل تخصيص ذاكرة KV لأحد النماذج، فانتقل إلى `/kv q8` قبل التحميل.
- حد حجم الملف 4 GiB في FAT32: يجب أن يكون حجم كل ملف منفرد على قسم FAT32 ESP أقل تماماً من `4 GiB - 1` (`4,294,967,295` بايت)؛ أما النماذج الأكبر فيُتجاوز هذا الحد فيها بسلاسة عبر ملفات GGUF متعددة الأجزاء (`-00001-of-0000N.gguf`).
