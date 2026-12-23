# NanoJSLLM-UEFI (Самоадаптируемый Bare-Metal ИИ-компьютер без ОС)

Языки: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | Русский | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) — это автономное приложение UEFI PE32+ на чистом Rust с `#![no_std]` `#![no_main]` и нулём внешних крейтов (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 импортов DLL ОС), которое превращает любой x86_64 ПК или виртуальную машину с UEFI в мгновенный локальный ИИ-компьютер — без Linux, без Windows, без libc, без Chrome и без Node.js. Движок обеспечивает паритет квантования для `21` bare-metal типа `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, а также новые `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 и `FQ4_G256` dtype 44 с AVX2/F16C и скалярными ядрами с защитой границ и NaN-безопасностью при `d == 0.0`), BPE-претокенизацию `#![no_std]` для `"llama4"`/`"joyai-llm"`/`"llama3"` (разбиение чисел по 3 цифры `\p{N}{1,3}`, `ignore_merges`, байтовый резерв `<0xXX>`) + чат-форматирование Muse-Glimmer ATEM + SWA/послойный RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), блочный `M=8` Q8xQ8 Batched GEMM Prefill, мультишардовую загрузку GGUF (`-00001-of-0000N.gguf`) в обход лимита 4 GiB FAT32, многошаговый цикл ReAct `/agent` с конечным автоматом грамматики Ring-0 (`Ring0ToolGrammar`), отложенную загрузку внешнего CJK-шрифта (`\EFI\nanojsllm\font.bin`), пакетные вычисления Ring-0 Intel Gen9-Xe и универсальную мультивендорную bare-metal поддержку PCIe GPU (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple и любых PCIe `0x03`/`0x12` GPU/ускорителей), а также унифицированные bare-metal драйверы клавиатуры (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), мыши/сенсорного экрана (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (живое перечисление `EFI_USB_IO_PROTOCOL` + горячее пересканирование USB после загрузки), аудио и GFX.

## Быстрый старт: 3 способа загрузки

### 1. Реальный x86_64 ПК с USB-флешки

Требования: 64-разрядный ПК x86_64 с прошивкой UEFI (UEFI 2.x+), отключённый Secure Boot в настройках BIOS/UEFI.

Вариант A — Простое копирование файлов на FAT32 (самый простой; подходит для любой существующей флешки FAT32):
1. Отформатируйте USB-флешку в `FAT32`.
2. Скопируйте готовый EFI-бинарник строго по пути:
   `\EFI\BOOT\BOOTX64.EFI` (из `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Создайте папку `\models\` в корне USB-накопителя и поместите туда любые файлы моделей `.gguf` (одиночные или мультишардовые `-00001-of-0000N.gguf` в обход лимита 4 GiB FAT32) или `.photon`.
4. Опционально: скопируйте или отредактируйте `\EFI\nanojsllm\config.ini` для настроек по умолчанию и разместите `\EFI\nanojsllm\font.bin` для отложенной загрузки внешнего CJK-шрифта.
5. Перезагрузите ПК, откройте меню загрузки UEFI (`F12` / `F8` / `Esc` / `Del`) и выберите ваш USB-накопитель.

Вариант B — Прямая запись сырого образа диска (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Запишите `dist/uefi/nanojsllm-uefi.img` напрямую на USB-флешку с помощью Rufus (режим DD-образа) или balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Предупреждение: Прямая запись полностью стирает целевой USB-накопитель. Обязательно перепроверьте путь к целевому устройству.

### 2. Виртуальная машина QEMU + OVMF (Windows / Linux / macOS)

Загрузите проверенный готовый образ ESP GPT+FAT32 размером `34.04 MB` (`dist/uefi/nanojsllm-uefi.img`) на реальной прошивке OVMF UEFI с включёнными AVX2+FMA+F16C и SMP:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Безголовый / чисто последовательный режим (без графического окна)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Живой тест UEFI в Docker одной командой (без настройки хоста)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Сборка и упаковка собственных моделей (100% Zero-Node Pure-Rust)

Используйте `nanojsllm-shell --build-uefi`, чтобы скомпилировать `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) для `x86_64-unknown-uefi`, проверить его заголовки PE32+ (0 импортов ОС, корректная секция `.reloc`), сгенерировать проверенный `34.04 MB` образ Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`) и выполнить потоковую проверку CRC32, FAT1==FAT2, LFN и дайджестов SHA-256:

```bash
# 1. Один раз установить цель Rust для UEFI (требуется rustup)
rustup target add x86_64-unknown-uefi

# 2. Собрать BOOTX64.EFI + загрузочный образ GPT/FAT32 ESP (по умолчанию включает model/js-nano.q4_0.gguf, если файл присутствует)
./nanojsllm-shell --build-uefi

# 3. Упаковать конкретные пользовательские модели GGUF / PHOTON в dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Перепаковать образ ESP без перекомпиляции BOOTX64.EFI (менее 1 секунды)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. В настольном приложении Win32 GUI просто введите в адресную строку:
#    nano://uefi
```

Запустите набор из `13` bare-metal модульных тестов UEFI `#![no_std]` (`0` предупреждений при `RUSTFLAGS="-D warnings"` в Windows и Linux на `rustc 1.100.1`), проверяющих математику, `21` bare-metal тип квантования `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, а также `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 и `FQ4_G256` dtype 44 с AVX2/F16C и скалярными ядрами с защитой границ и NaN-безопасностью при `d == 0.0`), блочный `M=8` Q8xQ8 Batched GEMM Prefill, 2-строчные микроядра, FlashAttention-2, паритет Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, пакетные вычисления Ring-0 Intel Gen9-Xe, самоадаптируемые драйверы DeviceHub/GFX/Audio, NVRAM/RAMFS, реальный инференс GGUF и 3-слойный паритет Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Интерактивная консоль Ring-0 и слэш-команды

После загрузки NanoJSLLM-UEFI автоматически разблокирует Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), инициализирует ядра SMP (`EFI_MP_SERVICES_PROTOCOL`), сканирует оборудование PCIe/GOP/Audio/Pointer, загружает `\EFI\nanojsllm\config.ini` + UEFI NVRAM, восстанавливает `\EFI\nanojsllm\ramfs.pak` и автоматически загружает первую (или сохранённую в `default_model`) модель из `\models\`.

Введите любой запрос напрямую в строке `nano-uefi> ` для общения с моделью или используйте встроенные команды Ring-0:

| Команда | Описание |
| --- | --- |
| `/help` | Показать все команды Ring-0 |
| `/sys` | Вывести CPU, статус Ring-0 AVX2/FMA/F16C, ядра SMP, ОЗУ, GOP, Аудио и источник конфигурации |
| `/devices` (или `/pci`) | Вывести полное дерево PCIe (все производители/архитектуры GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) и Pointer |
| `/gpu` / `/gpu status` | Проверить все обнаруженные GPU, поколение/ширину PCIe, размеры 6-BAR ACPI, ReBAR, резерв GOP, проверенный пул VRAM и статистику DMA |
| `/gpu auto\|vram\|off` | Переключить универсальный режим GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: потоковый burst-DMA в реальную физическую VRAM GPU, `off`: CPU) |
| `/gpu bench` | Запустить живой тест пропускной способности чтения/записи PCIe DMA в физическую VRAM GPU + блочный GEMM Batch-4 |
| `/usb` / `/usb status` | Перечислить все подключённые USB-устройства через `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, HID-клавиатура/мышь/планшет, накопители, хабы, аудио) |
| `/usb rescan` | Переподключить все хост-контроллеры PCIe USB (`xHCI`/`EHCI`/`OHCI`/`UHCI`) и на лету примонтировать недавно подключённые FAT32 USB-накопители и HID-устройства без перезагрузки |
| `/input` / `/input status` | Проверить состояние клавиатуры (`InputEx`/модификаторы/LED/история/Tab), мыши/сенсора (`SimplePointer` + `AbsolutePointer`), приёма COM1 VT100 и PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Управлять аппаратным резервом Ring-0 `i8042` (`0x60`/`0x64`) для клавиатуры PS/2 Scancode Set 1 и 3/4-байтной мыши Aux IntelliMouse |
| `/input serial auto\|on\|off` | Управлять прямым вводом Ring-0 через COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Задать физические светодиоды клавиатуры CapsLock / NumLock / ScrollLock (`0` или `1`) через `SimpleTextInputEx::SetState` |
| `/time` | Прочитать аппаратные часы реального времени (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Показать все доступные видеорежимы UEFI GOP и форматы пикселей |
| `/gfx mode N` | Переключить разрешение экрана на лету на режим GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Переключить тему интерфейса на лету (или нажать `[Theme]` на панели HUD) |
| `/gfx scale 1\|2` | Переключить масштабирование 1x / 2x HiDPI растрового шрифта и HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Управлять bare-metal аудио Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Показать (или пересканировать при горячем подключении) все найденные модели `.gguf` и `.photon` на томах UEFI FAT32 |
| `/load N` | Загрузить модель `#N` в bare-metal ОЗУ (использует отказоустойчивый `BareSession::try_new`) |
| `/kv f32\|q8` | Переключить точность KV-кэша (`f32` или 8-битный `q8`) |
| `/temp F` / `/max N` | Задать температуру сэмплирования (`0.0` = жадный режим) и максимум генерируемых токенов |
| `/smp on\|off` | Включить или выключить многоядерный SMP-инференс через `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Очистить KV-кэш диалога |
| `/bench` | Запустить bare-metal микробенчмарк SIMD и памяти |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Управлять файлами в RAMFS в оперативной памяти (сохраняются по `/save`) |
| `/eval EXPR` / `/run F` | Выполнить выражения NanoScript или скрипты из RAMFS в микро-ВМ Ring-0 |
| `/agent <goal>` | Запустить автономный многошаговый цикл ReAct bare-metal LLM с конечным автоматом грамматики Ring-0 (`Ring0ToolGrammar`, до 6 шагов, постоянный KV, мгновенная остановка по `]`) и действиями оборудования/RAMFS `[TOOL:...]` |
| `/config` | Вывести активную конфигурацию (формат `INI` и источник) |
| `/save` | Сохранить настройки одновременно в ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM и записать RAMFS в `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Перезагрузить настройки из ESP / NVRAM (применяет `gfx_mode`, тему, масштаб, аудио и квантование KV) |
| `/factory-reset` | Сбросить конфигурацию ESP + UEFI NVRAM и применить адаптированные к оборудованию значения по умолчанию |
| `/hotload <path.efi>` | Прямая цепная загрузка (chainload) другого бинарника `.efi` без перезагрузки |
| `/mascot` (или `/bird` / `/logo`) | Показать встроенную карточку `32x32` на 48 цветов без аллокаций с пиксель-арт талисманом Синей Птицы (также открывается кликом в левом верхнем углу HUD) |
| `/clear` / `/reboot` / `/shutdown` | Очистить экран, выполнить тёплую перезагрузку или выключение ACPI через `ResetSystem` |

## Постоянная конфигурация (`\EFI\nanojsllm\config.ini` и UEFI NVRAM)

Команда `/save` записывает как человекочитаемый файл `\EFI\nanojsllm\config.ini` на раздел FAT32 ESP, так и проверенную по CRC32 бинарную запись в UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`). Вы также можете заранее отредактировать `\EFI\nanojsllm\config.ini` из другой ОС до загрузки:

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

## Примечания и устранение неполадок

- Secure Boot: Неподписанные пользовательские бинарники `BOOTX64.EFI` требуют отключения Secure Boot в настройках UEFI (либо самостоятельной подписи вашим собственным ключом MOK / db).
- Двойной вывод: На машинах с фреймбуфером GOP вывод одновременно отображается на экране (с полосами HUD для ОЗУ/KV) и дублируется в последовательный порт COM1 (`0x3F8`, 115200 8N1) для безголовой отладки.
- Крупные модели и ОЗУ: Убедитесь, что у вашей машины или ВМ достаточно оперативной памяти для файла модели и KV-кэша. Если модели не хватает памяти для выделения KV-кэша, переключитесь на `/kv q8` перед загрузкой.
- Ограничение FAT32 в 4 GiB на файл: Отдельные файлы на разделе FAT32 ESP должны быть строго меньше `4 GiB - 1` (`4,294,967,295` байт), а более крупные модели бесшовно обходят это ограничение через мультишардовые файлы GGUF (`-00001-of-0000N.gguf`).
