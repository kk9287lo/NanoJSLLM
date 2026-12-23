# NanoJSLLM-UEFI (Самоадаптивний Bare-Metal ШІ-комп'ютер без ОС)

Мови: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | Українська | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) — це автономний `#![no_std]` `#![no_main]` застосунок UEFI PE32+ на чистому Rust без зовнішніх крейтів (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 імпортів OS DLL), який перетворює будь-який x86_64 UEFI ПК або віртуальну машину на миттєвий локальний ШІ-комп'ютер — без Linux, без Windows, без libc, без Chrome і без Node.js. Рушій забезпечує паритет квантування до `21` bare-metal типу `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, а також нових `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 та `FQ4_G256` dtype 44 із AVX2/F16C та скалярними ядрами із захистом меж і NaN-безпекою за `d == 0.0`), попередню BPE-токенізацію `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (3-цифрові розбиття `\p{N}{1,3}`, `ignore_merges`, байтовий резерв `<0xXX>`) + форматування чату Muse-Glimmer ATEM + SWA/пошаровий RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), блоковий `M=8` Q8xQ8 Batched GEMM Prefill, мультишардове завантаження GGUF (`-00001-of-0000N.gguf`) в обхід ліміту 4 GiB FAT32, багатокроковий цикл ReAct `/agent` зі скінченним автоматом граматики Ring-0 (`Ring0ToolGrammar`), відкладене завантаження зовнішнього CJK-шрифту (`\EFI\nanojsllm\font.bin`), пакетні обчислення Ring-0 Intel Gen9-Xe та універсальну підтримку bare-metal PCIe GPU різних виробників (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple та будь-якого PCIe `0x03`/`0x12` GPU/прискорювача), а також уніфіковані bare-metal драйвери клавіатури (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), миші/сенсорного екрана (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (живий перелік через `EFI_USB_IO_PROTOCOL` + повторне сканування гарячого підключення USB після завантаження), аудіо та GFX.

## Швидкий старт: 3 способи завантаження

### 1. Реальний x86_64 ПК через USB-флешку

Вимоги: 64-розрядний x86_64 ПК із прошивкою UEFI (UEFI 2.x+), вимкнений Secure Boot у налаштуваннях BIOS/UEFI.

Варіант A — Просте копіювання файлів на FAT32 (найпростіший; працює з будь-якою наявною USB-флешкою FAT32):
1. Відформатуйте USB-флешку у файловій системі `FAT32`.
2. Скопіюйте попередньо зібраний виконуваний файл EFI точно за шляхом:
   `\EFI\BOOT\BOOTX64.EFI` (із `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Створіть теку `\models\` у корені USB-накопичувача та помістіть туди будь-які файли моделей `.gguf` (одиночні або мультишардові `-00001-of-0000N.gguf` в обхід ліміту 4 GiB FAT32) чи `.photon`.
4. Опціонально: скопіюйте або відредагуйте `\EFI\nanojsllm\config.ini` для налаштувань за замовчуванням і розмістіть `\EFI\nanojsllm\font.bin` для відкладеного завантаження зовнішнього CJK-шрифту.
5. Перезавантажте ПК, відкрийте меню завантаження UEFI (`F12` / `F8` / `Esc` / `Del`) і виберіть свій USB-накопичувач.

Варіант B — Прямий запис сирого образу диска (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Запишіть `dist/uefi/nanojsllm-uefi.img` безпосередньо на USB-флешку за допомогою Rufus (режим DD Image) або balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Попередження: Прямий запис повністю стирає цільовий USB-накопичувач. Двічі перевірте шлях до цільового пристрою.

### 2. Віртуальна машина QEMU + OVMF (Windows / Linux / macOS)

Завантажте перевірений попередньо зібраний образ GPT+FAT32 ESP розміром `34.04 MB` (`dist/uefi/nanojsllm-uefi.img`) на справжній прошивці OVMF UEFI з увімкненими AVX2+FMA+F16C та SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Безекранний режим / лише послідовний порт (вікно GUI не потрібне)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Живий тест UEFI однією командою Docker (без налаштування хоста)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Збирання та пакування власних моделей (100% Pure-Rust без Node)

Використовуйте `nanojsllm-shell --build-uefi`, щоб скомпілювати `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) для `x86_64-unknown-uefi`, перевірити його заголовки PE32+ (0 імпортів ОС, коректна секція `.reloc`), згенерувати перевірений образ `34.04 MB` Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`) і потоково верифікувати CRC32, FAT1==FAT2, LFN та контрольні суми SHA-256:

```bash
# 1. Один раз встановіть цільову платформу UEFI для Rust (потрібен rustup)
rustup target add x86_64-unknown-uefi

# 2. Зберіть BOOTX64.EFI + завантажувальний образ GPT/FAT32 ESP (за замовчуванням додає model/js-nano.q4_0.gguf, якщо файл існує)
./nanojsllm-shell --build-uefi

# 3. Запакуйте конкретні власні моделі GGUF / PHOTON у `dist/uefi/nanojsllm-uefi.img`
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Перепакуйте образ ESP без перекомпіляції BOOTX64.EFI (менше 1 секунди)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. У Win32 GUI застосунку просто введіть в адресному рядку:
#    nano://uefi
```

Запустіть набір із `13` bare-metal модульних тестів UEFI `#![no_std]` (`0` попереджень під `RUSTFLAGS="-D warnings"` на Windows та Linux `rustc 1.100.1`), які перевіряють математику, `21` bare-metal тип квантування `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, а також `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 та `FQ4_G256` dtype 44 із AVX2/F16C та скалярними ядрами із захистом меж і NaN-безпекою за `d == 0.0`), блоковий `M=8` Q8xQ8 Batched GEMM Prefill, 2-рядкові мікроядра, FlashAttention-2, паритет Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE, пакетні обчислення Ring-0 Intel Gen9-Xe, самоадаптивні драйвери DeviceHub/GFX/Audio, NVRAM/RAMFS, реальний інференс GGUF та 3-шаровий паритет Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Інтерактивна консоль Ring-0 та слеш-команди

Після завантаження NanoJSLLM-UEFI автоматично розблоковує Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), ініціалізує ядра SMP (`EFI_MP_SERVICES_PROTOCOL`), опитує апаратне забезпечення PCIe/GOP/Audio/Pointer, завантажує `\EFI\nanojsllm\config.ini` + UEFI NVRAM, відновлює `\EFI\nanojsllm\ramfs.pak` і автоматично завантажує першу (або збережену в `default_model`) модель із `\models\`.

Введіть будь-який запит безпосередньо після `nano-uefi> ` для спілкування або використовуйте вбудовані команди Ring-0:

| Команда | Опис |
| --- | --- |
| `/help` | Показати всі команди Ring-0 |
| `/sys` | Відобразити CPU, статус Ring-0 AVX2/FMA/F16C, ядра SMP, RAM, GOP, Audio та джерело конфігурації |
| `/devices` (або `/pci`) | Перелічити повне дерево PCIe (усі виробники/архітектури GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) та Pointer |
| `/gpu` / `/gpu status` | Перевірити всі виявлені GPU, PCIe Gen/ширину, розміри 6-BAR ACPI, ReBAR, GOP carve-out, перевірений пул VRAM і статистику DMA |
| `/gpu auto\|vram\|off` | Перемкнути універсальний режим GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: жива потокова передача burst-DMA у фізичній VRAM GPU, `off`: CPU) |
| `/gpu bench` | Запустити тест пропускної здатності читання/запису PCIe DMA фізичної VRAM GPU наживо + бенчмарк Tiled Batch-4 GEMM |
| `/usb` / `/usb status` | Перелічити всі підключені USB-пристрої через `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID клавіатура/миша/планшет, накопичувачі, хаб, аудіо) |
| `/usb rescan` | Повторно підключити всі хост-контролери PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) і змонтувати на гарячу щойно підключені USB-накопичувачі FAT32 та HID-пристрої без перезавантаження |
| `/input` / `/input status` | Перевірити стан клавіатури (`InputEx`/модифікатори/світлодіоди/історія/Tab), миші/сенсорного вводу (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX та PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Керувати апаратним резервним механізмом Ring-0 `i8042` (`0x60`/`0x64`) для клавіатури PS/2 Scancode Set 1 і 3/4-байтної миші Aux IntelliMouse |
| `/input serial auto\|on\|off` | Керувати прямим введенням Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Встановити світлодіоди CapsLock / NumLock / ScrollLock фізичної клавіатури (`0` або `1`) через `SimpleTextInputEx::SetState` |
| `/time` | Прочитати апаратний годинник реального часу (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Показати всі доступні роздільності дисплея UEFI GOP і формати пікселів |
| `/gfx mode N` | Перемкнути роздільність дисплея на льоту на режим GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Перемкнути тему інтерфейсу на льоту (або натисніть `[Theme]` на панелі інструментів HUD) |
| `/gfx scale 1\|2` | Перемкнути масштабування растрового шрифту та HUD HiDPI 1x / 2x |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Керувати bare-metal аудіо Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Показати (або повторно просканувати при гарячому підключенні) всі моделі `.gguf` і `.photon` на томах UEFI FAT32 |
| `/load N` | Завантажити модель `#N` у bare-metal RAM (використовує безпечне виділення `BareSession::try_new`) |
| `/kv f32\|q8` | Перемкнути точність KV-кешу (`f32` або 8-бітний `q8`) |
| `/temp F` / `/max N` | Встановити температуру семплування (`0.0` = жадібне декодування) та максимум згенерованих токенів |
| `/smp on\|off` | Увімкнути або вимкнути багатоядерний SMP-інференс через `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Очистити KV-кеш розмови |
| `/bench` | Запустити bare-metal мікробенчмарк SIMD/пам'яті |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Керувати файлами RAMFS у пам'яті (зберігаються командою `/save`) |
| `/eval EXPR` / `/run F` | Виконати вирази NanoScript або скрипти RAMFS у мікро-ВМ Ring-0 |
| `/agent <goal>` | Запустити автономний багатокроковий цикл ReAct bare-metal LLM зі скінченним автоматом граматики Ring-0 (`Ring0ToolGrammar`, до 6 кроків, постійний KV, миттєва зупинка на `]`) та діями апаратури/RAMFS `[TOOL:...]` |
| `/config` | Вивести активну конфігурацію (формат `INI` та джерело) |
| `/save` | Зберегти налаштування одночасно в ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM і зберегти RAMFS у `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Перезавантажити налаштування з ESP / NVRAM (застосовує `gfx_mode`, тему, масштаб, аудіо та квантування KV) |
| `/factory-reset` | Очистити конфігурацію ESP + UEFI NVRAM і повторно застосувати адаптовані до апаратури значення за замовчуванням |
| `/hotload <path.efi>` | Ланцюгово завантажити інший виконуваний файл `.efi` безпосередньо без перезавантаження |
| `/mascot` (або `/bird` / `/logo`) | Відобразити вбудовану 48-кольорову піксель-арт картку-заставку талісмана Синього Птаха 32x32 без алокацій (також клікабельна у верхньому лівому куті HUD) |
| `/clear` / `/reboot` / `/shutdown` | Очистити екран, виконати тепле перезавантаження або вимкнення живлення ACPI через `ResetSystem` |

## Постійна конфігурація (`\EFI\nanojsllm\config.ini` та UEFI NVRAM)

Команда `/save` записує як зручний для редагування файл `\EFI\nanojsllm\config.ini` на розділі FAT32 ESP, так і перевірений за CRC32 бінарний запис в UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Ви також можете заздалегідь відредагувати `\EFI\nanojsllm\config.ini` з іншої ОС перед завантаженням:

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

## Примітки та усунення несправностей

- Secure Boot: Непідписані власні бінарні файли `BOOTX64.EFI` вимагають вимкнення Secure Boot у налаштуваннях UEFI (або самостійного підписання власним ключем MOK / db).
- Подвійний вивід: На машинах із кадровим буфером GOP вивід одночасно відображається на екрані (з індикаторами HUD RAM/KV) і передається на послідовний порт COM1 (`0x3F8`, 115200 8N1) для безекранного налагодження.
- Великі моделі та RAM: Переконайтеся, що на вашій машині або у віртуальній машині достатньо оперативної пам'яті для файлу моделі та KV-кешу. Якщо виділення пам'яті для KV не вдається, перемкніться на `/kv q8` перед завантаженням.
- Обмеження FAT32 4 GiB на файл: Розмір окремих файлів на FAT32 ESP має бути суворо меншим за `4 GiB - 1` (`4,294,967,295` байтів), натомість більші моделі безперешкодно обходять це обмеження завдяки мультишардовим файлам GGUF (`-00001-of-0000N.gguf`).
