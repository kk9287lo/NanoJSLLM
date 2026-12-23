# NanoJSLLM-UEFI (מחשב בינה מלאכותית Bare-Metal בעל התאמה עצמית ללא מערכת הפעלה)

שפות: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | עברית | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) הוא יישום UEFI PE32+ עצמאי ב-Pure-Rust מסוג `#![no_std]` `#![no_main]` ללא crates חיצוניים (`BOOTX64.EFI`, `700 KB` ב-Linux `x86_64-unknown-uefi` / `901 KB` ב-Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 ייבואים של OS DLL) ההופך כל מחשב x86_64 עם UEFI או מכונה וירטואלית למחשב AI מקומי מיידי — ללא Linux, ללא Windows, ללא libc, ללא Chrome וללא Node.js. הוא כולל תאימות קוונטיזציה עבור `21` טיפוסי `#![no_std]` bare-metal (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, וכן `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 ו-`FQ4_G256` dtype 44 עם גרעיני AVX2/F16C וגרעינים סקלריים מוקשחי-גבולות ובטוחי-NaN כאשר `d == 0.0`), קדם-טוקניזציית BPE ב-`#![no_std]` עבור `"llama4"`/`"joyai-llm"`/`"llama3"` (פיצולי 3 ספרות `\p{N}{1,3}`, `ignore_merges`, גיבוי בתים `<0xXX>`) + עיצוב צ'אט Muse-Glimmer ATEM + SWA/RoPE לכל שכבה (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), מילוי מוקדם Batched GEMM מסוג Q8xQ8 מרוצף `M=8`, לולאת ReAct רב-שלבית `/agent` עם מכונת מצבים דקדוקית ב-Ring-0 (`Ring0ToolGrammar`), טעינת GGUF מרובת-חלקים (`-00001-of-0000N.gguf`) העוקפת את מגבלת 4 GiB של FAT32, טעינה עצלה של גופן CJK חיצוני (`\EFI\nanojsllm\font.bin`), חישוב אצוות Intel Gen9-Xe ב-Ring-0, דרייברים אוניברסליים ב-bare-metal ל-PCIe GPU ממגוון יצרנים (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple וכל GPU או מאיץ PCIe `0x03`/`0x12`), ודרייברי bare-metal מאוחדים ל-HID/USB/PS2/Audio/GFX עבור מקלדת (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), עכבר/מסך מגע (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) ו-USB (מנייה חיה של `EFI_USB_IO_PROTOCOL` + סריקה מחדש של חיבורי USB חמים לאחר האתחול).

## התחלה מהירה: 3 דרכים לאתחול

### 1. מחשב x86_64 אמיתי באמצעות כונן USB

דרישות: מחשב x86_64 של 64 סיביות עם קושחת UEFI (UEFI 2.x+), כאשר Secure Boot מושבת בהגדרות BIOS/UEFI.

אפשרות A — העתקת קבצים פשוטה ל-FAT32 (הקלה ביותר; עובדת עם כל כונן USB קיים בפורמט FAT32):
1. פרמטו כונן USB כ-`FAT32`.
2. העתיקו את קובץ ה-EFI המהודר מראש לנתיב המדויק:
   `\EFI\BOOT\BOOTX64.EFI` (מתוך `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. צרו תיקיית `\models\` בשורש כונן ה-USB והניחו בתוכה קובצי מודלים מסוג `.gguf` (קובץ יחיד או מרובה-חלקים `-00001-of-0000N.gguf` לעקיפת מגבלת 4 GiB של FAT32) או `.photon`.
4. אופציונלי: העתיקו או ערכו את `\EFI\nanojsllm\config.ini` עבור הגדרות ברירת מחדל, והניחו גופן CJK חיצוני בנתיב `\EFI\nanojsllm\font.bin` לטעינה עצלה של תווי CJK.
5. הפעילו מחדש את המחשב, פתחו את תפריט האתחול של UEFI (`F12` / `F8` / `Esc` / `Del`) ובחרו את כונן ה-USB שלכם.

אפשרות B — צריבה ישירה של תמונת דיסק גולמית (`dist/uefi/nanojsllm-uefi.img`, תמונת GPT+FAT32 ESP מאומתת בגודל `34.04 MB`):
- Windows: כתבו את `dist/uefi/nanojsllm-uefi.img` ישירות לכונן USB באמצעות Rufus (מצב DD Image) או balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- אזהרה: כתיבה גולמית מוחקת לחלוטין את כונן ה-USB היעד. בדקו היטב את נתיב התקן היעד.

### 2. מכונה וירטואלית QEMU + OVMF (Windows / Linux / macOS)

אתחלו את תמונת ה-GPT+FAT32 ESP המוכנה מראש (`dist/uefi/nanojsllm-uefi.img`) על קושחת OVMF UEFI אמיתית עם AVX2+FMA+F16C ו-SMP מופעלים:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# מצב headless / טורי בלבד (ללא צורך בחלון גרפי)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. בדיקת UEFI חיה בפקודה אחת עם Docker (ללא הגדרות במערכת המארחת)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## בנייה ואריזת המודלים שלכם (100% Pure-Rust ללא Node)

השתמשו ב-`nanojsllm-shell --build-uefi` כדי להדר את `BOOTX64.EFI` עבור `x86_64-unknown-uefi` (`700 KB` ב-Linux / `901 KB` ב-Windows PE32+), לאמת את כותרות ה-PE32+ שלו (0 ייבואים ממערכת הפעלה, `.reloc` תקין), ליצור תמונת Protective MBR + Primary/Backup GPT + FAT32 ESP מאומתת (`nanojsllm-uefi.img`, `34.04 MB`), ולאמת בהזרמה את CRC32, FAT1==FAT2, LFN וסיכומי SHA-256:

```bash
# 1. התקנת יעד ה-Rust UEFI פעם אחת (דורש rustup)
rustup target add x86_64-unknown-uefi

# 2. בניית BOOTX64.EFI + תמונת GPT/FAT32 ESP ניתנת לאתחול (כברירת מחדל אורז את model/js-nano.q4_0.gguf אם קיים)
./nanojsllm-shell --build-uefi

# 3. אריזת מודלים מותאמים אישית מסוג GGUF / PHOTON לתוך dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. אריזה מחדש של תמונת ESP ללא הידור מחדש של BOOTX64.EFI (פחות משנייה אחת)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. בתוך יישום ה-Win32 GUI, פשוט הקלידו בשורת הכתובת:
#    nano://uefi
```

הריצו את חבילת בדיקות היחידה המאומתת של `#![no_std]` (`13` בדיקות יחידה bare-metal ל-UEFI, עם `0` אזהרות תחת `RUSTFLAGS="-D warnings"` ב-Windows ו-Linux עם `rustc 1.100.1`): מתמטיקה, תאימות קוונטיזציה עבור `21` טיפוסים (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 ו-`FQ4_G256` dtype 44 עם גרעיני AVX2/F16C וסקלריים מוקשחי-גבולות ובטוחי-NaN ב-`d == 0.0`), מילוי מוקדם `M=8` Q8xQ8 Batched GEMM, מיקרו-גרעיני 2 שורות, FlashAttention-2, תאימות Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, דרייברים בעלי התאמה עצמית DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + חישוב אצוות Intel Gen9-Xe ב-Ring-0, NVRAM/RAMFS, הסקת GGUF אמיתית ותאימות Golden Logits תלת-שכבתית (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## מסוף Ring-0 אינטראקטיבי ופקודות Slash

לאחר האתחול, NanoJSLLM-UEFI פותח אוטומטית את Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), מאתחל את ליבות ה-SMP (`EFI_MP_SERVICES_PROTOCOL`), סורק חומרת PCIe/GOP/Audio/Pointer, טוען את `\EFI\nanojsllm\config.ini` + UEFI NVRAM, משחזר את `\EFI\nanojsllm\ramfs.pak`, וטוען אוטומטית את המודל הראשון (או את `default_model` השמור) מתוך `\models\`.

הקלידו כל פרומפט ישירות בשורת `nano-uefi> ` לצ'אט, או השתמשו בפקודות Ring-0 המובנות:

| פקודה | תיאור |
| --- | --- |
| `/help` | הצגת כל פקודות Ring-0 |
| `/sys` | הצגת CPU, מצב Ring-0 AVX2/FMA/F16C, ליבות SMP, RAM, GOP, אודיו ומקור התצורה |
| `/devices` (או `/pci`) | מניית עץ PCIe מלא (כל יצרני/ארכיטקטורות ה-GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) ו-Pointer |
| `/gpu` / `/gpu status` | בדיקת כל כרטיסי ה-GPU שזוהו, דור/רוחב PCIe, גדלי 6-BAR ACPI, ReBAR, הקצאת GOP, מאגר VRAM מאומת וסטטיסטיקות DMA |
| `/gpu auto\|vram\|off` | החלפת מצב GPU אוניברסלי (`auto`: EFI Compute / VRAM+SIMD, `vram`: הזרמת burst-DMA חיה ל-VRAM הפיזי של ה-GPU, `off`: CPU) |
| `/gpu bench` | הרצת בדיקת ביצועים חיה לרוחב פס קריאה/כתיבה PCIe DMA של VRAM פיזי ב-GPU + Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | מניית כל התקני ה-USB המחוברים דרך `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, מקלדת/עכבר/טאבלט HID, אחסון המוני, רכזת, אודיו) |
| `/usb rescan` | חיבור מחדש של כל בקרי המארח PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) ועגינה חמה של כונני USB FAT32 והתקני HID שנוספו ללא אתחול מחדש |
| `/input` / `/input status` | בדיקת מצב מקלדת (`InputEx`/Modifiers/LEDs/History/Tab), עכבר/מגע (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX ו-PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | שליטה בגיבוי חומרת Ring-0 `i8042` (`0x60`/`0x64`) למקלדת PS/2 Scancode Set 1 ועכבר Aux IntelliMouse של 3/4 בתים |
| `/input serial auto\|on\|off` | שליטה בקלט ישיר Ring-0 COM1 UART (`0x3F8`) בפורמט UTF-8 / ANSI VT100 |
| `/input leds C N S` | הגדרת נוריות LED פיזיות של CapsLock / NumLock / ScrollLock במקלדת (`0` או `1`) דרך `SimpleTextInputEx::SetState` |
| `/time` | קריאת שעון זמן אמת בחומרה (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | רשימת כל רזולוציות התצוגה הזמינות של UEFI GOP ופורמטי הפיקסלים |
| `/gfx mode N` | החלפת רזולוציית התצוגה בזמן אמת למצב GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | החלפת ערכת הנושא של ממשק המשתמש בזמן אמת (או לחיצה על `[Theme]` בסרגל הכלים של ה-HUD) |
| `/gfx scale 1\|2` | מעבר בין קנה מידה 1x / 2x עבור גופן מפת סיביות HiDPI ותצוגת HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | שליטה באודיו bare-metal של Intel HDA MMIO / רמקול PC מסוג PIT |
| `/models` / `/models rescan` | רשימת (או סריקה מחדש של חיבור חם) כל מודלי `.gguf` ו-`.photon` בכל כרכי UEFI FAT32 |
| `/load N` | טעינת מודל `#N` ל-RAM bare-metal (באמצעות `BareSession::try_new` הניתן לטיפול בשגיאות) |
| `/kv f32\|q8` | החלפת דיוק מטמון ה-KV (`f32` או `q8` של 8 סיביות) |
| `/temp F` / `/max N` | הגדרת טמפרטורת דגימה (`0.0` = greedy) ומספר הטוקנים המרבי ליצירה |
| `/smp on\|off` | הפעלה או כיבוי של הסקה מרובת-ליבות SMP דרך `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | ניקוי מטמון ה-KV של השיחה |
| `/bench` | הרצת מיקרו-בנצ'מרק bare-metal ל-SIMD וזיכרון |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | ניהול קובצי RAMFS בזיכרון (נשמרים בהתמדה עם `/save`) |
| `/eval EXPR` / `/run F` | הרצת ביטויי NanoScript או סקריפטי RAMFS במיקרו-VM של Ring-0 |
| `/agent <goal>` | הרצת לולאת ReAct LLM אוטונומית רב-שלבית bare-metal עם מכונת מצבים דקדוקית ב-Ring-0 (`Ring0ToolGrammar`) ופעולות חומרה/RAMFS מסוג `[TOOL:...]` |
| `/config` | הדפסת התצורה הפעילה (פורמט `INI` ומקור) |
| `/save` | שמירת הגדרות גם ל-ESP `\EFI\nanojsllm\config.ini` וגם ל-UEFI NVRAM, ושמירת RAMFS אל `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | טעינה מחדש של הגדרות מ-ESP / NVRAM (מחיל `gfx_mode`, ערכת נושא, קנה מידה, אודיו וקוונטיזציית KV) |
| `/factory-reset` | מחיקת תצורת ESP + UEFI NVRAM והחלה מחדש של ברירות מחדל מותאמות חומרה |
| `/hotload <path.efi>` | טעינה משורשרת (chainload) של קובץ `.efi` אחר ישירות ללא הפעלה מחדש |
| `/mascot` (או `/bird` / `/logo`) | הצגת כרטיס הפתיחה המובנה באומנות פיקסלים 32x32 ב-48 צבעים ללא הקצאות זיכרון של קמיע הציפור הכחולה (לחיץ גם בפינה השמאלית העליונה של ה-HUD) |
| `/clear` / `/reboot` / `/shutdown` | ניקוי מסך, הפעלה מחדש חמה או כיבוי ACPI דרך `ResetSystem` |

## תצורה מתמדת (`\EFI\nanojsllm\config.ini` ו-UEFI NVRAM)

הרצת `/save` כותבת הן קובץ `\EFI\nanojsllm\config.ini` הניתן לעריכה אנושית במחיצת FAT32 ESP והן רשומה בינארית מאומתת CRC32 בזיכרון UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). ניתן גם לערוך מראש את `\EFI\nanojsllm\config.ini` ממערכת הפעלה אחרת לפני האתחול:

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

## הערות ופתרון בעיות

- Secure Boot: קובצי `BOOTX64.EFI` מותאמים אישית ולא חתומים דורשים השבתה של Secure Boot בהגדרות ה-UEFI (או חתימה עצמית עם מפתח MOK / db משלכם).
- פלט כפול: במחשבים בעלי GOP framebuffer, הפלט מוצג במקביל על המסך (עם מדי RAM/KV ב-HUD) וביציאה הטורית COM1 (`0x3F8`, 115200 8N1) לניפוי שגיאות במצב headless.
- מודלים גדולים ו-RAM: ודאו שלמחשב או למכונה הווירטואלית יש מספיק RAM לקובץ המודל ולמטמון ה-KV. אם הקצאת ה-KV נכשלת עבור מודל, עברו אל `/kv q8` לפני הטעינה.
- מגבלת קובץ 4 GiB של FAT32: קבצים בודדים על מחיצת FAT32 ESP חייבים להיות קטנים ממש מ-`4 GiB - 1` (`4,294,967,295` בתים); מודלים גדולים יותר עוקפים מגבלה זו בצורה חלקה באמצעות קובצי GGUF מרובי-חלקים (`-00001-of-0000N.gguf`).
