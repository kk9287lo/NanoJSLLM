# NanoJSLLM-UEFI (Computadora de IA bare-metal autoadaptativa sin sistema operativo)

Idiomas: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | Español | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) es una aplicación UEFI PE32+ independiente en Rust puro sin crates externos, `#![no_std]` y `#![no_main]` (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importaciones de DLL del sistema operativo) que convierte cualquier PC o máquina virtual x86_64 UEFI en una computadora de IA local instantánea — con cero Linux, cero Windows, cero libc, cero Chrome y cero Node.js. Ofrece paridad de cuantización en `21` tipos de datos `#![no_std]` bare-metal (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, incorporando ahora `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 y `FQ4_G256` dtype 44 con núcleos AVX2/F16C y escalares reforzados contra desbordamiento y seguros frente a NaN cuando `d == 0.0`), pretokenización BPE `#![no_std]` para `"llama4"`/`"joyai-llm"`/`"llama3"` (divisiones numéricas de 3 dígitos `\p{N}{1,3}`, `ignore_merges`, respaldo de bytes `<0xXX>`) + formato de chat Muse-Glimmer ATEM + RoPE SWA/por capa (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), prellenado Batched GEMM Q8xQ8 en mosaico `M=8`, bucle ReAct multipaso `/agent` con FSM gramatical en Ring-0 (`Ring0ToolGrammar`), carga GGUF multifragmento (`-00001-of-0000N.gguf`) que supera el límite de 4 GiB de FAT32, carga diferida de fuente CJK externa (`\EFI\nanojsllm\font.bin`), cómputo por lotes Intel Gen9-Xe en Ring-0, controladores bare-metal universales multifabricante para GPU PCIe (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple y cualquier GPU/acelerador PCIe `0x03`/`0x12`), y controladores bare-metal unificados de HID/USB/PS2/Audio/GFX para Teclado (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Ratón/Pantalla táctil (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) y USB (enumeración en vivo con `EFI_USB_IO_PROTOCOL` + reescaneo hot-plug USB tras el arranque).

## Inicio rápido: 3 formas de arrancar

### 1. PC x86_64 real mediante memoria USB

Requisitos: PC x86_64 de 64 bits con firmware UEFI (UEFI 2.x+), Secure Boot desactivado en la configuración de BIOS/UEFI.

Opción A — Copia simple de archivos FAT32 (la más fácil; funciona con cualquier memoria USB FAT32 existente):
1. Formatea una memoria USB en `FAT32`.
2. Copia el binario EFI precompilado en la ruta exacta:
   `\EFI\BOOT\BOOTX64.EFI` (desde `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Crea una carpeta `\models\` en la raíz de la unidad USB y coloca dentro cualquier archivo de modelo `.gguf` (archivo único o multifragmento `-00001-of-0000N.gguf` para superar el límite de 4 GiB de FAT32) o `.photon`.
4. Opcional: copia o edita `\EFI\nanojsllm\config.ini` para establecer la configuración predeterminada, y coloca una fuente CJK externa en `\EFI\nanojsllm\font.bin` para su carga diferida.
5. Reinicia tu PC, abre el menú de arranque UEFI (`F12` / `F8` / `Esc` / `Del`) y selecciona tu unidad USB.

Opción B — Escritura directa de imagen de disco sin procesar (`dist/uefi/nanojsllm-uefi.img`, imagen GPT+FAT32 ESP verificada de `34.04 MB`):
- Windows: escribe `dist/uefi/nanojsllm-uefi.img` directamente en una memoria USB usando Rufus (modo imagen DD) o balenaEtcher.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Advertencia: la escritura directa borra por completo la unidad USB de destino. Verifica dos veces la ruta del dispositivo de destino.

### 2. Máquina virtual QEMU + OVMF (Windows / Linux / macOS)

Arranca la imagen ESP GPT+FAT32 precompilada (`dist/uefi/nanojsllm-uefi.img`) sobre firmware UEFI OVMF real con AVX2+FMA+F16C y SMP habilitados:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Modo sin cabeza / solo puerto serie (no requiere ventana GUI)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Prueba UEFI en vivo con un solo comando en Docker (cero configuración en el host)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Compilar y empaquetar tus propios modelos (100% Rust puro sin Node)

Usa `nanojsllm-shell --build-uefi` para compilar `BOOTX64.EFI` para `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), verificar sus encabezados PE32+ (0 importaciones del SO, `.reloc` válido), generar una imagen ESP verificada con MBR protector + GPT primario/respaldo + FAT32 (`nanojsllm-uefi.img`, `34.04 MB`), y verificar en streaming CRC32, FAT1==FAT2, LFN y resúmenes SHA-256:

```bash
# 1. Instala el destino Rust para UEFI una sola vez (requiere rustup)
rustup target add x86_64-unknown-uefi

# 2. Compila BOOTX64.EFI + imagen ESP GPT/FAT32 arrancable (por defecto empaqueta model/js-nano.q4_0.gguf si existe)
./nanojsllm-shell --build-uefi

# 3. Empaqueta modelos GGUF / PHOTON personalizados en dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Reempaqueta la imagen ESP sin recompilar BOOTX64.EFI (en menos de 1 segundo)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Dentro de la aplicación GUI Win32, simplemente escribe en la barra de direcciones:
#    nano://uefi
```

Ejecuta la suite verificada de pruebas unitarias `#![no_std]` (`13` pruebas unitarias UEFI bare-metal, `0` advertencias bajo `RUSTFLAGS="-D warnings"` en Windows y Linux con `rustc 1.100.1`): matemáticas, paridad de cuantización para `21` dtypes (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 y `FQ4_G256` dtype 44 con núcleos AVX2/F16C y escalares reforzados en límites y seguros frente a NaN cuando `d == 0.0`), prellenado Batched GEMM Q8xQ8 en mosaico `M=8`, micronúcleos de 2 filas, FlashAttention-2, paridad Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, controladores autoadaptativos DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + cómputo por lotes Intel Gen9-Xe en Ring-0, NVRAM/RAMFS, inferencia GGUF real y paridad Golden Logits de 3 capas (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Consola interactiva Ring-0 y comandos con barra inclinada

Tras arrancar, NanoJSLLM-UEFI desbloquea automáticamente AVX2+FMA+F16C en Ring-0 (`CR0`/`CR4`/`XCR0`), inicializa los núcleos SMP (`EFI_MP_SERVICES_PROTOCOL`), sondea el hardware PCIe/GOP/Audio/Pointer, carga `\EFI\nanojsllm\config.ini` + UEFI NVRAM, restaura `\EFI\nanojsllm\ramfs.pak` y carga automáticamente el primer modelo (o el `default_model` guardado) desde `\models\`.

Escribe cualquier prompt directamente en `nano-uefi> ` para chatear, o usa los comandos Ring-0 integrados:

| Comando | Descripción |
| --- | --- |
| `/help` | Mostrar todos los comandos Ring-0 |
| `/sys` | Mostrar CPU, estado Ring-0 AVX2/FMA/F16C, núcleos SMP, RAM, GOP, audio y origen de configuración |
| `/devices` (o `/pci`) | Enumerar el árbol PCIe completo (todos los fabricantes/arquitecturas de GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) y puntero |
| `/gpu` / `/gpu status` | Inspeccionar todas las GPU detectadas, generación/ancho PCIe, tamaños ACPI de 6 BAR, ReBAR, reserva GOP, pool VRAM verificado y estadísticas DMA |
| `/gpu auto\|vram\|off` | Cambiar modo GPU universal (`auto`: EFI Compute / VRAM+SIMD, `vram`: transmisión burst-DMA en vivo sobre VRAM física de GPU, `off`: CPU) |
| `/gpu bench` | Ejecutar benchmark en vivo de ancho de banda DMA PCIe de lectura/escritura en VRAM física de GPU + GEMM en mosaico Batch-4 |
| `/usb` / `/usb status` | Enumerar todos los dispositivos USB conectados mediante `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, teclado/ratón/tableta HID, almacenamiento masivo, concentrador, audio) |
| `/usb rescan` | Reconectar todos los controladores host USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) y montar en caliente unidades USB FAT32 y dispositivos HID recién conectados sin reiniciar |
| `/input` / `/input status` | Inspeccionar estado de Teclado (`InputEx`/Modificadores/LEDs/Historial/Tab), Ratón/Táctil (`SimplePointer` + `AbsolutePointer`), recepción COM1 VT100 y PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Controlar el respaldo de hardware Ring-0 `i8042` (`0x60`/`0x64`) para teclado PS/2 Scancode Set 1 y ratón Aux IntelliMouse de 3/4 bytes |
| `/input serial auto\|on\|off` | Controlar la entrada directa Ring-0 por UART COM1 (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Ajustar los LEDs físicos del teclado CapsLock / NumLock / ScrollLock (`0` o `1`) mediante `SimpleTextInputEx::SetState` |
| `/time` | Leer el reloj en tiempo real por hardware (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Listar todas las resoluciones de pantalla y formatos de píxel UEFI GOP disponibles |
| `/gfx mode N` | Cambiar en vivo la resolución de pantalla al modo GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Cambiar el tema de la interfaz en vivo (o hacer clic en `[Theme]` en la barra HUD) |
| `/gfx scale 1\|2` | Alternar escala HiDPI 1x / 2x para fuente de mapa de bits y HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Controlar el audio bare-metal Intel HDA MMIO / altavoz PC PIT |
| `/models` / `/models rescan` | Listar (o reescanear en caliente) todos los modelos `.gguf` y `.photon` detectados en los volúmenes UEFI FAT32 |
| `/load N` | Cargar el modelo `#N` en la RAM bare-metal (usa `BareSession::try_new` con manejo de fallos) |
| `/kv f32\|q8` | Cambiar la precisión de la caché KV (`f32` o `q8` de 8 bits) |
| `/temp F` / `/max N` | Definir la temperatura de muestreo (`0.0` = voraz) y el máximo de tokens generados |
| `/smp on\|off` | Activar o desactivar la inferencia SMP multinúcleo mediante `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Limpiar la caché KV de la conversación |
| `/bench` | Ejecutar microbenchmark bare-metal de SIMD/memoria |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Gestionar archivos RAMFS en memoria (persistidos con `/save`) |
| `/eval EXPR` / `/run F` | Ejecutar expresiones NanoScript o scripts RAMFS en la micro-VM Ring-0 |
| `/agent <goal>` | Ejecutar el bucle ReAct LLM bare-metal autónomo multipaso con FSM gramatical en Ring-0 (`Ring0ToolGrammar`) y acciones de hardware/RAMFS `[TOOL:...]` |
| `/config` | Mostrar la configuración activa (formato `INI` y origen) |
| `/save` | Guardar ajustes tanto en ESP `\EFI\nanojsllm\config.ini` como en UEFI NVRAM y respaldar RAMFS en `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Recargar ajustes desde ESP / NVRAM (aplica `gfx_mode`, tema, escala, audio y cuantización KV) |
| `/factory-reset` | Borrar la configuración ESP + UEFI NVRAM y volver a aplicar los valores predeterminados adaptados al hardware |
| `/hotload <path.efi>` | Cargar en cadena otro binario `.efi` directamente sin reiniciar |
| `/mascot` (o `/bird` / `/logo`) | Mostrar la tarjeta integrada `32x32` de 48 colores y cero asignaciones con la mascota pixel-art del Pájaro Azul (también clicable en la esquina superior izquierda del HUD) |
| `/clear` / `/reboot` / `/shutdown` | Limpiar pantalla, reinicio en caliente o apagado ACPI mediante `ResetSystem` |

## Configuración persistente (`\EFI\nanojsllm\config.ini` y UEFI NVRAM)

Ejecutar `/save` escribe tanto el archivo editable `\EFI\nanojsllm\config.ini` en la partición ESP FAT32 como un registro binario verificado por CRC32 en la NVRAM SPI Flash de UEFI (`GUID_NANOJSLLM_CONFIG`). También puedes editar `\EFI\nanojsllm\config.ini` previamente desde otro sistema operativo antes de arrancar:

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

## Notas y solución de problemas

- Secure Boot: los binarios `BOOTX64.EFI` personalizados sin firmar requieren desactivar Secure Boot en la configuración UEFI (o autofirmarlos con tu propia clave MOK / db).
- Salida dual: en máquinas con framebuffer GOP, la salida se renderiza simultáneamente en pantalla (con barras HUD de RAM/KV) y en el puerto serie COM1 (`0x3F8`, 115200 8N1) para depuración sin monitor.
- Modelos grandes y RAM: asegúrate de que tu máquina o VM tenga suficiente RAM para el archivo del modelo más la caché KV. Si falla la asignación de KV para un modelo, cambia a `/kv q8` antes de cargarlo.
- Límite de archivo de 4 GiB en FAT32: cada archivo individual en una ESP FAT32 debe ser estrictamente menor de `4 GiB - 1` (`4,294,967,295` bytes); los modelos más grandes superan este límite sin problemas mediante archivos GGUF multifragmento (`-00001-of-0000N.gguf`).
