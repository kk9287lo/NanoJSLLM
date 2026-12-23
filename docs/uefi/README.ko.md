# NanoJSLLM-UEFI (Zero-OS 자가 적응형 베어메탈 AI 컴퓨터)

언어: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | 한국어 | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0(`uefi/`)은 독립 실행형 `#![no_std]` `#![no_main]` 외부 크레이트 제로 순수 Rust UEFI PE32+ 애플리케이션(`BOOTX64.EFI`, Linux `x86_64-unknown-uefi` `700 KB` / Windows PE32+ `901 KB`, `Subsystem=10 EFI_APPLICATION`, OS DLL 임포트 0개)으로, 어떤 x86_64 UEFI PC나 VM이든 Linux 0, Windows 0, libc 0, Chrome 0, Node.js 0 환경에서 즉시 로컬 AI 컴퓨터로 전환합니다. `21`종 베어메탈 `#![no_std]` 양자화 dtype(`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` 및 AVX2/F16C + 스칼라 경계 강화·`d == 0.0` NaN 안전 커널을 갖춘 신규 `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, `FQ4_G256` dtype 44), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE 사전 토크나이징(`\p{N}{1,3}` 3자리 숫자 분할, `ignore_merges`, `<0xXX>` 바이트 폴백) + Muse-Glimmer ATEM 채팅 포매팅 + SWA/레이어별 RoPE(`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` 타일드 Q8xQ8 배치 GEMM 프리필, FAT32 4 GiB 제한을 우회하는 멀티 샤드 GGUF(`-00001-of-0000N.gguf`) 로딩, Ring-0 문법 FSM(`Ring0ToolGrammar`) 기반 `/agent` 다단계 ReAct 루프, 외부 CJK 글꼴 지연 로딩(`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 배치 연산 및 다중 벤더 범용 베어메탈 PCIe GPU 지원(NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple 및 모든 PCIe `0x03`/`0x12` GPU/가속기)과 통합 베어메탈 키보드(`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), 마우스/터치스크린(`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB(`EFI_USB_IO_PROTOCOL` 실시간 열거 + 부팅 후 USB 핫플러그 재스캔), 오디오 및 GFX 드라이버를 제공합니다.

## 빠른 시작: 3가지 부팅 방법

### 1. USB 플래시 드라이브로 실제 x86_64 PC 부팅

요구 사항: UEFI 펌웨어(UEFI 2.x 이상)가 탑재된 64비트 x86_64 PC, BIOS/UEFI 설정에서 보안 부팅(Secure Boot) 비활성화.

방법 A — 간단한 FAT32 파일 복사(가장 쉬우며 기존 FAT32 USB 메모리에서 바로 사용 가능):
1. USB 플래시 드라이브를 `FAT32`로 포맷합니다.
2. 사전 빌드된 EFI 바이너리를 다음 정확한 경로에 복사합니다:
   `\EFI\BOOT\BOOTX64.EFI` (`dist/uefi/EFI/BOOT/BOOTX64.EFI`에서 복사).
3. USB 드라이브 루트에 `\models\` 폴더를 만들고 원하는 `.gguf`(단일 파일 또는 FAT32 4 GiB 제한을 우회하는 멀티 샤드 `-00001-of-0000N.gguf`) 또는 `.photon` 모델 파일을 넣습니다.
4. 선택 사항: 기본 설정을 지정하려면 `\EFI\nanojsllm\config.ini`를 복사하거나 편집하고, 외부 CJK 글꼴 지연 로딩을 위해 `\EFI\nanojsllm\font.bin`을 배치할 수 있습니다.
5. PC를 재부팅하고 UEFI 부팅 메뉴(`F12` / `F8` / `Esc` / `Del`)를 열어 USB 드라이브를 선택합니다.

방법 B — 원시 디스크 이미지 직접 기록(`dist/uefi/nanojsllm-uefi.img`):
- Windows: Rufus(DD 이미지 모드) 또는 balenaEtcher를 사용하여 `dist/uefi/nanojsllm-uefi.img`를 USB 메모리에 직접 기록합니다.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- 주의: 원시 기록은 대상 USB 드라이브의 데이터를 완전히 삭제합니다. 대상 장치 경로를 반드시 다시 확인하세요.

### 2. QEMU + OVMF 가상 머신 (Windows / Linux / macOS)

AVX2+FMA+F16C 및 SMP가 활성화된 실제 OVMF UEFI 펌웨어에서 검증된 `34.04 MB` 사전 빌드 GPT+FAT32 ESP 이미지(`dist/uefi/nanojsllm-uefi.img`)를 부팅합니다:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# 헤드리스 / 시리얼 전용 모드 (GUI 창 불필요)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker 한 줄 명령어 실시간 UEFI 테스트 (호스트 설정 불필요)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## 사용자 모델 빌드 및 번들링 (100% Zero-Node 순수 Rust)

`nanojsllm-shell --build-uefi`를 사용하면 `x86_64-unknown-uefi`용 `BOOTX64.EFI`(`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+)를 컴파일하고, PE32+ 헤더(OS 임포트 0개, 유효한 `.reloc`)를 검증한 뒤, 검증된 `34.04 MB` Protective MBR + 기본/백업 GPT + FAT32 ESP 이미지(`nanojsllm-uefi.img`)를 생성하며 CRC32, FAT1==FAT2, LFN 및 SHA-256 다이제스트를 스트리밍 검증합니다:

```bash
# 1. UEFI Rust 타깃을 최초 1회 설치 (rustup 필요)
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + 부팅 가능한 GPT/FAT32 ESP 이미지 빌드 (model/js-nano.q4_0.gguf가 있으면 기본 번들링)
./nanojsllm-shell --build-uefi

# 3. 특정 사용자 GGUF / PHOTON 모델을 dist/uefi/nanojsllm-uefi.img에 번들링
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. BOOTX64.EFI를 다시 컴파일하지 않고 ESP 이미지만 재패킹 (1초 미만)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Win32 GUI 앱 내부에서는 주소 표시줄에 다음만 입력하면 됩니다:
#    nano://uefi
```

`13`개 베어메탈 `#![no_std]` UEFI 유닛 테스트 스위트(Windows 및 Linux `rustc 1.100.1` 환경 `RUSTFLAGS="-D warnings"` 기준 경고 `0`건)를 실행합니다. 수학 연산, `21`종 양자화 dtype(`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale` 및 AVX2/F16C + 스칼라 경계 강화·`d == 0.0` NaN 안전 커널이 적용된 `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, `FQ4_G256` dtype 44), `M=8` 타일드 Q8xQ8 배치 GEMM 프리필, 2행 마이크로커널, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE 정합성, Intel Gen9-Xe Ring-0 배치 연산 및 자가 적응형 DeviceHub/GFX/Audio 드라이버, NVRAM/RAMFS, 실제 GGUF 추론, 그리고 3계층 Golden Logits 정합성(`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`)을 검증합니다:

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## 대화형 Ring-0 콘솔 및 슬래시 명령어

부팅 후 NanoJSLLM-UEFI는 자동으로 Ring-0 AVX2+FMA+F16C(`CR0`/`CR4`/`XCR0`)를 활성화하고, SMP 코어(`EFI_MP_SERVICES_PROTOCOL`)를 초기화하며, PCIe/GOP/Audio/Pointer 하드웨어를 탐색하고, `\EFI\nanojsllm\config.ini` 및 UEFI NVRAM을 로드하며, `\EFI\nanojsllm\ramfs.pak`을 복원한 뒤 `\models\`에서 첫 번째 모델(또는 저장된 `default_model`)을 자동으로 불러옵니다.

`nano-uefi> ` 프롬프트에 바로 메시지를 입력해 대화하거나 내장 Ring-0 명령어를 사용하세요:

| 명령어 | 설명 |
| --- | --- |
| `/help` | 모든 Ring-0 명령어 표시 |
| `/sys` | CPU, Ring-0 AVX2/FMA/F16C 상태, SMP 코어, RAM, GOP, 오디오 및 설정 출처 표시 |
| `/devices` (또는 `/pci`) | 전체 PCIe 트리(모든 GPU 벤더/아키텍처, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) 및 포인터 열거 |
| `/gpu` / `/gpu status` | 감지된 모든 GPU, PCIe 세대/레인 폭, 6-BAR ACPI 크기, ReBAR, GOP 예약 영역, 검증된 VRAM 풀 및 DMA 통계 검사 |
| `/gpu auto\|vram\|off` | 범용 GPU 모드 전환(`auto`: EFI Compute / VRAM+SIMD, `vram`: 실시간 물리 GPU VRAM 버스트-DMA 스트리밍, `off`: CPU) |
| `/gpu bench` | 실시간 물리 GPU VRAM PCIe DMA 읽기/쓰기 대역폭 + 타일드 Batch-4 GEMM 벤치마크 실행 |
| `/usb` / `/usb status` | `EFI_USB_IO_PROTOCOL`로 연결된 모든 USB 장치 열거(`VID:PID`, USB 1.1/2.0/3.x, HID 키보드/마우스/태블릿, 대용량 저장소, 허브, 오디오) |
| `/usb rescan` | 모든 PCIe USB 호스트 컨트롤러(`xHCI`/`EHCI`/`OHCI`/`UHCI`)를 재연결하고 재부팅 없이 새로 연결된 FAT32 USB 드라이브 및 HID 장치를 핫마운트 |
| `/input` / `/input status` | 키보드(`InputEx`/수정자 키/LED/기록/Tab), 마우스/터치(`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX 및 PS/2 `i8042` 상태 검사 |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ring-0 `i8042`(`0x60`/`0x64`) PS/2 스캔코드 세트 1 키보드 및 3/4바이트 Aux IntelliMouse 하드웨어 폴백 제어 |
| `/input serial auto\|on\|off` | 직접 Ring-0 COM1 UART(`0x3F8`) UTF-8 / ANSI VT100 입력 제어 |
| `/input leds C N S` | `SimpleTextInputEx::SetState`를 통해 물리 키보드 CapsLock / NumLock / ScrollLock LED(`0` 또는 `1`) 설정 |
| `/time` | 하드웨어 실시간 시계(`UEFI RuntimeServices::GetTime`) 읽기 |
| `/gfx` / `/gfx modes` | 사용 가능한 모든 UEFI GOP 디스플레이 해상도 및 픽셀 포맷 나열 |
| `/gfx mode N` | 화면 해상도를 GOP 모드 `#N`으로 실시간 전환 |
| `/gfx theme obsidian\|warm\|amber\|next` | UI 테마 실시간 전환(또는 HUD 도구 모음에서 `[Theme]` 클릭) |
| `/gfx scale 1\|2` | 1x / 2x HiDPI 비트맵 글꼴 및 HUD 스케일링 전환 |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Intel HDA MMIO / PIT PC 스피커 베어메탈 오디오 제어 |
| `/models` / `/models rescan` | UEFI FAT32 볼륨 전반에서 발견된 모든 `.gguf` 및 `.photon` 모델 나열(또는 핫플러그 재스캔) |
| `/load N` | 모델 `#N`을 베어메탈 RAM으로 로드(실패 허용 `BareSession::try_new` 사용) |
| `/kv f32\|q8` | KV 캐시 정밀도 전환(`f32` 또는 8비트 `q8`) |
| `/temp F` / `/max N` | 샘플링 온도(`0.0` = 그리디) 및 최대 생성 토큰 수 설정 |
| `/smp on\|off` | `EFI_MP_SERVICES_PROTOCOL`을 통한 멀티코어 SMP 추론 켜기/끄기 |
| `/reset` | 대화 KV 캐시 초기화 |
| `/bench` | 베어메탈 SIMD/메모리 마이크로벤치마크 실행 |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | 인메모리 RAMFS 파일 관리(`/save` 시 영구 저장) |
| `/eval EXPR` / `/run F` | Ring-0 마이크로 VM에서 NanoScript 표현식 또는 RAMFS 스크립트 실행 |
| `/agent <goal>` | Ring-0 문법 FSM(`Ring0ToolGrammar`, 최대 6단계, 영구 KV, 즉시 `]` 중단)과 `[TOOL:...]` 하드웨어/RAMFS 동작을 포함한 자율형 다단계 ReAct 베어메탈 LLM 루프 실행 |
| `/config` | 활성 설정 출력(`INI` 형식 및 출처) |
| `/save` | 설정을 ESP `\EFI\nanojsllm\config.ini`와 UEFI NVRAM 모두에 저장하고 RAMFS를 `\EFI\nanojsllm\ramfs.pak`에 저장 |
| `/reload` | ESP / NVRAM에서 설정 다시 불러오기(`gfx_mode`, 테마, 스케일, 오디오 및 KV 양자화 적용) |
| `/factory-reset` | ESP 설정 및 UEFI NVRAM을 지우고 하드웨어 적응 기본값 다시 적용 |
| `/hotload <path.efi>` | 재부팅 없이 다른 `.efi` 바이너리를 직접 체인로드 |
| `/mascot` (또는 `/bird` / `/logo`) | 내장 `32x32` 48색 무할당 파랑새 픽셀아트 마스코트 스플래시 카드 표시(좌측 상단 HUD 아이콘 클릭 지원) |
| `/clear` / `/reboot` / `/shutdown` | 화면 지우기, 웜 재부팅 또는 `ResetSystem`을 통한 ACPI 전원 끄기 |

## 영구 설정 (`\EFI\nanojsllm\config.ini` 및 UEFI NVRAM)

`/save`를 실행하면 FAT32 ESP의 사람이 직접 편집할 수 있는 `\EFI\nanojsllm\config.ini`와 UEFI SPI Flash NVRAM의 CRC32 검증 바이너리 레코드(`GUID_NANOJSLLM_CONFIG`) 양쪽에 모두 기록됩니다. 부팅 전에 다른 OS에서 `\EFI\nanojsllm\config.ini`를 미리 편집할 수도 있습니다:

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

## 참고 사항 및 문제 해결

- 보안 부팅(Secure Boot): 서명되지 않은 사용자 지정 `BOOTX64.EFI` 바이너리는 UEFI 설정에서 Secure Boot를 비활성화해야 합니다(또는 자체 MOK / db 키로 직접 서명).
- 이중 출력: GOP 프레임버퍼가 있는 머신에서는 화면(HUD RAM/KV 막대 포함)과 COM1 시리얼(`0x3F8`, 115200 8N1)에 동시에 출력되어 헤드리스 디버깅을 지원합니다.
- 대형 모델 및 RAM: 머신이나 VM에 모델 파일과 KV 캐시를 담을 충분한 RAM이 있는지 확인하세요. 모델의 KV 할당이 실패하면 로드하기 전에 `/kv q8`로 전환하세요.
- FAT32 4 GiB 파일 제한: FAT32 ESP의 개별 파일 크기는 반드시 `4 GiB - 1`(`4,294,967,295`바이트) 미만이어야 하지만, 4 GiB를 초과하는 대형 모델은 멀티 샤드 GGUF 파일(`-00001-of-0000N.gguf`)을 통해 FAT32 제한을 자연스럽게 우회하여 지원합니다.
