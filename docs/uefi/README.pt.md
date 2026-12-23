# NanoJSLLM-UEFI (Computador de IA Bare-Metal Autoadaptável sem Sistema Operacional)

Idiomas: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | Português | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI v2.0.0 (`uefi/`) é uma aplicação UEFI PE32+ autônoma em Rust puro `#![no_std]` `#![no_main]` com zero crates (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importações de DLL de sistema operacional) que transforma qualquer PC ou VM x86_64 com UEFI em um computador de IA local instantâneo — com zero Linux, zero Windows, zero libc, zero Chrome e zero Node.js. Conta com paridade de quantização expandida para `21` dtypes bare-metal `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, além dos novos `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 e `FQ4_G256` dtype 44 com kernels AVX2/F16C + escalares protegidos contra limites e seguros contra NaN para `d == 0.0`), pré-tokenização BPE `#![no_std]` para `"llama4"`/`"joyai-llm"`/`"llama3"` (divisões numéricas de 3 dígitos `\p{N}{1,3}`, `ignore_merges`, fallback de bytes `<0xXX>`) + formatação de chat Muse-Glimmer ATEM + RoPE SWA/por camada (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), prefill GEMM em lote Q8xQ8 em blocos `M=8`, carregamento GGUF multi-shard (`-00001-of-0000N.gguf`) contornando o limite de 4 GiB do FAT32, loop ReAct multipasso `/agent` com FSM de gramática Ring-0 (`Ring0ToolGrammar`), carregamento preguiçoso de fonte CJK externa (`\EFI\nanojsllm\font.bin`), computação em lote Ring-0 Intel Gen9-Xe e suporte universal multifabricante a GPUs PCIe bare-metal (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple e qualquer GPU/acelerador PCIe `0x03`/`0x12`), além de drivers bare-metal unificados para Teclado (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Mouse/Tela sensível ao toque (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), USB (enumeração ao vivo `EFI_USB_IO_PROTOCOL` + nova varredura hot-plug USB pós-boot), Áudio e GFX.

## Início rápido: 3 formas de inicializar

### 1. PC x86_64 real via pendrive USB

Requisitos: PC x86_64 de 64 bits com firmware UEFI (UEFI 2.x+), Secure Boot desativado nas configurações de BIOS/UEFI.

Opção A — Cópia simples de arquivos em FAT32 (mais fácil; funciona com qualquer pendrive USB FAT32 existente):
1. Formate um pendrive USB como `FAT32`.
2. Copie o binário EFI pré-compilado para o caminho exato:
   `\EFI\BOOT\BOOTX64.EFI` (de `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Crie uma pasta `\models\` na raiz do pendrive USB e coloque nela quaisquer arquivos de modelo `.gguf` (arquivo único ou multi-shard `-00001-of-0000N.gguf` contornando o limite de 4 GiB do FAT32) ou `.photon`.
4. Opcional: copie ou edite `\EFI\nanojsllm\config.ini` para configurações padrão, e coloque `\EFI\nanojsllm\font.bin` para carregamento preguiçoso de fonte CJK externa.
5. Reinicie o PC, abra o menu de boot UEFI (`F12` / `F8` / `Esc` / `Del`) e selecione seu pendrive USB.

Opção B — Imagem de disco bruta direta (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Grave `dist/uefi/nanojsllm-uefi.img` diretamente em um pendrive USB usando Rufus (modo Imagem DD) ou balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Aviso: A gravação bruta apaga completamente o pendrive USB de destino. Confira duas vezes o caminho do dispositivo de destino.

### 2. Máquina virtual QEMU + OVMF (Windows / Linux / macOS)

Inicialize a imagem ESP GPT+FAT32 pré-compilada e verificada de `34.04 MB` (`dist/uefi/nanojsllm-uefi.img`) em firmware UEFI OVMF real com AVX2+FMA+F16C e SMP ativados:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Modo headless / somente serial (sem necessidade de janela gráfica)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Teste UEFI ao vivo com um comando Docker (zero configuração no host)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Compilando e empacotando seus próprios modelos (100% Zero-Node Pure-Rust)

Use `nanojsllm-shell --build-uefi` para compilar `BOOTX64.EFI` (`700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+) para `x86_64-unknown-uefi`, verificar seus cabeçalhos PE32+ (0 importações de SO, `.reloc` válida), gerar a imagem verificada de `34.04 MB` Protective MBR + Primary/Backup GPT + FAT32 ESP (`nanojsllm-uefi.img`) e verificar em streaming CRC32, FAT1==FAT2, LFN e resumos SHA-256:

```bash
# 1. Instale o alvo Rust para UEFI uma única vez (requer rustup)
rustup target add x86_64-unknown-uefi

# 2. Compile BOOTX64.EFI + imagem ESP GPT/FAT32 inicializável (empacota model/js-nano.q4_0.gguf por padrão se presente)
./nanojsllm-shell --build-uefi

# 3. Empacote modelos GGUF / PHOTON específicos em dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Reempacote a imagem ESP sem recompilar BOOTX64.EFI (menos de 1 segundo)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Dentro do aplicativo Win32 GUI, basta digitar na barra de endereços:
#    nano://uefi
```

Execute a suíte de `13` testes unitários bare-metal UEFI `#![no_std]` (`0` avisos sob `RUSTFLAGS="-D warnings"` em Windows e Linux `rustc 1.100.1`), cobrindo matemática, `21` dtypes de quantização `#![no_std]` (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, e `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43, `FQ4_G256` dtype 44 com kernels AVX2/F16C + escalares protegidos contra limites e seguros contra NaN para `d == 0.0`), prefill GEMM em lote Q8xQ8 em blocos `M=8`, microkernels de 2 linhas, FlashAttention-2, paridade Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, computação em lote Ring-0 Intel Gen9-Xe, drivers autoadaptáveis DeviceHub/GFX/Audio, NVRAM/RAMFS, inferência GGUF real e paridade de 3 camadas de Golden Logits (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Console interativo Ring-0 e comandos slash

Após a inicialização, o NanoJSLLM-UEFI desbloqueia automaticamente Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`), inicializa os núcleos SMP (`EFI_MP_SERVICES_PROTOCOL`), detecta o hardware PCIe/GOP/Audio/Pointer, carrega `\EFI\nanojsllm\config.ini` + UEFI NVRAM, restaura `\EFI\nanojsllm\ramfs.pak` e carrega automaticamente o primeiro modelo (ou `default_model` salvo) de `\models\`.

Digite qualquer prompt diretamente em `nano-uefi> ` para conversar, ou utilize os comandos Ring-0 integrados:

| Comando | Descrição |
| --- | --- |
| `/help` | Mostra todos os comandos Ring-0 |
| `/sys` | Exibe CPU, status Ring-0 AVX2/FMA/F16C, núcleos SMP, RAM, GOP, Áudio e origem da configuração |
| `/devices` (ou `/pci`) | Enumera toda a árvore PCIe (todos os fabricantes/arquiteturas de GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) e Pointer |
| `/gpu` / `/gpu status` | Inspeciona todas as GPUs detectadas, geração/largura PCIe, tamanhos ACPI de 6 BARs, ReBAR, reserva GOP, pool VRAM verificado e estatísticas de DMA |
| `/gpu auto\|vram\|off` | Alterna o modo universal de GPU (`auto`: EFI Compute / VRAM+SIMD, `vram`: streaming burst-DMA ao vivo na VRAM física da GPU, `off`: CPU) |
| `/gpu bench` | Executa benchmark ao vivo de largura de banda de leitura/escrita DMA PCIe na VRAM física da GPU + GEMM em blocos Batch-4 |
| `/usb` / `/usb status` | Enumera todos os dispositivos USB conectados via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, teclado/mouse/tablet HID, armazenamento em massa, hub, áudio) |
| `/usb rescan` | Reconecta todos os controladores host USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) e monta a quente unidades USB FAT32 e dispositivos HID recém-conectados sem reiniciar |
| `/input` / `/input status` | Inspeciona o estado de Teclado (`InputEx`/Modificadores/LEDs/Histórico/Tab), Mouse/Toque (`SimplePointer` + `AbsolutePointer`), recepção COM1 VT100 e PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Controla o fallback de hardware Ring-0 `i8042` (`0x60`/`0x64`) para teclado PS/2 Scancode Set 1 e mouse Aux IntelliMouse de 3/4 bytes |
| `/input serial auto\|on\|off` | Controla a entrada direta Ring-0 via UART COM1 (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Define os LEDs físicos do teclado CapsLock / NumLock / ScrollLock (`0` ou `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Lê o relógio de tempo real de hardware (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Lista todas as resoluções de vídeo UEFI GOP e formatos de pixel disponíveis |
| `/gfx mode N` | Alterna a resolução de tela ao vivo para o modo GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Alterna o tema da interface ao vivo (ou clique em `[Theme]` na barra de ferramentas do HUD) |
| `/gfx scale 1\|2` | Alterna a escala HiDPI 1x / 2x da fonte bitmap e do HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Controla o áudio bare-metal Intel HDA MMIO / PIT PC Speaker |
| `/models` / `/models rescan` | Lista (ou faz nova varredura hot-plug) de todos os modelos `.gguf` e `.photon` descobertos nos volumes UEFI FAT32 |
| `/load N` | Carrega o modelo `#N` na RAM bare-metal (usa `BareSession::try_new` com tratamento de falhas) |
| `/kv f32\|q8` | Alterna a precisão do cache KV (`f32` ou `q8` de 8 bits) |
| `/temp F` / `/max N` | Define a temperatura de amostragem (`0.0` = greedy) e o máximo de tokens gerados |
| `/smp on\|off` | Ativa ou desativa a inferência SMP multi-core via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Limpa o cache KV da conversa |
| `/bench` | Executa o microbenchmark bare-metal de SIMD/memória |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Gerencia arquivos no RAMFS em memória (persistidos com `/save`) |
| `/eval EXPR` / `/run F` | Executa expressões NanoScript ou scripts RAMFS na micro-VM Ring-0 |
| `/agent <goal>` | Executa um loop autônomo ReAct multipasso de LLM bare-metal com FSM de gramática Ring-0 (`Ring0ToolGrammar`, até 6 passos, KV persistente, parada imediata em `]`) e ações de hardware/RAMFS `[TOOL:...]` |
| `/config` | Exibe a configuração ativa (formato `INI` e origem) |
| `/save` | Salva as configurações tanto em ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM quanto o RAMFS em `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Recarrega as configurações da ESP / NVRAM (aplica `gfx_mode`, tema, escala, áudio e quantização KV) |
| `/factory-reset` | Limpa a configuração da ESP + UEFI NVRAM e reaplica os padrões adaptados ao hardware |
| `/hotload <path.efi>` | Faz chainload direto de outro binário `.efi` sem reiniciar |
| `/mascot` (ou `/bird` / `/logo`) | Exibe o cartão splash integrado `32x32` de 48 cores com zero alocação do mascote pixel-art Pássaro Azul (também clicável no canto superior esquerdo do HUD) |
| `/clear` / `/reboot` / `/shutdown` | Limpa a tela, reinicializa a quente ou desliga via ACPI usando `ResetSystem` |

## Configuração persistente (`\EFI\nanojsllm\config.ini` e UEFI NVRAM)

Executar `/save` grava tanto o arquivo editável `\EFI\nanojsllm\config.ini` na ESP FAT32 quanto um registro binário verificado por CRC32 na NVRAM SPI Flash UEFI (`GUID_NANOJSLLM_CONFIG`). Você também pode pré-editar `\EFI\nanojsllm\config.ini` a partir de outro sistema operacional antes de inicializar:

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

## Notas e solução de problemas

- Secure Boot: Binários personalizados `BOOTX64.EFI` não assinados exigem que o Secure Boot esteja desativado nas configurações UEFI (ou assinados por você com sua própria chave MOK / db).
- Saída dupla: Em máquinas com framebuffer GOP, a saída é renderizada simultaneamente na tela (com barras HUD de RAM/KV) e na serial COM1 (`0x3F8`, 115200 8N1) para depuração headless.
- Modelos grandes e RAM: Certifique-se de que sua máquina ou VM tenha RAM suficiente para o arquivo do modelo mais o cache KV. Se um modelo falhar na alocação de KV, mude para `/kv q8` antes de carregar.
- Limite de 4 GiB por arquivo no FAT32: Arquivos individuais em uma ESP FAT32 devem ter estritamente menos de `4 GiB - 1` (`4,294,967,295` bytes); modelos maiores contornam esse limite de forma transparente por meio de arquivos GGUF multi-shard (`-00001-of-0000N.gguf`).
