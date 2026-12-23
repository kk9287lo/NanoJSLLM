# NanoJSLLM-UEFI (Ordinateur d'IA bare-metal auto-adaptatif sans système d'exploitation)

Langues: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | Français | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) est une application UEFI PE32+ autonome en Rust pur sans crate externe, `#![no_std]` et `#![no_main]` (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 importation de DLL système), qui transforme tout PC ou machine virtuelle x86_64 UEFI en un ordinateur d'IA local instantané — sans Linux, sans Windows, sans libc, sans Chrome et sans Node.js. Elle offre la parité de quantification sur `21` types de données `#![no_std]` bare-metal (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, incluant désormais `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 et `FQ4_G256` dtype 44 avec noyaux AVX2/F16C et scalaires durcis aux bornes et protégés contre NaN pour `d == 0.0`), la pré-tokénisation BPE `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` (découpages numériques à 3 chiffres `\p{N}{1,3}`, `ignore_merges`, repli d'octets `<0xXX>`) + le formatage de discussion Muse-Glimmer ATEM + RoPE SWA/par couche (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), le pré-remplissage Batched GEMM Q8xQ8 en tuiles `M=8`, la boucle ReAct multi-étapes `/agent` avec automate grammatical Ring-0 (`Ring0ToolGrammar`), le chargement GGUF multi-shards (`-00001-of-0000N.gguf`) contournant la limite FAT32 de 4 GiB, le chargement paresseux d'une police CJK externe (`\EFI\nanojsllm\font.bin`), le calcul par lots Intel Gen9-Xe en Ring-0, des pilotes bare-metal universels multi-constructeurs pour GPU PCIe (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple et tout GPU/accélérateur PCIe `0x03`/`0x12`), ainsi que des pilotes bare-metal unifiés HID/USB/PS2/Audio/GFX pour le clavier (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), la souris/écran tactile (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) et l'USB (`EFI_USB_IO_PROTOCOL` énumération en direct + réanalyse à chaud USB après démarrage).

## Démarrage rapide : 3 façons de démarrer

### 1. PC x86_64 réel via clé USB

Prérequis : PC x86_64 64 bits équipé d'un micrologiciel UEFI (UEFI 2.x+), Secure Boot désactivé dans les paramètres BIOS/UEFI.

Option A — Copie simple de fichiers FAT32 (la plus simple ; fonctionne avec n'importe quelle clé USB FAT32 existante) :
1. Formatez une clé USB en `FAT32`.
2. Copiez le binaire EFI précompilé au chemin exact :
   `\EFI\BOOT\BOOTX64.EFI` (depuis `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Créez un dossier `\models\` à la racine de la clé USB et placez-y vos fichiers modèles `.gguf` (fichier unique ou multi-shards `-00001-of-0000N.gguf` pour les modèles > 4 GiB) ou `.photon`.
4. Optionnel : copiez ou modifiez `\EFI\nanojsllm\config.ini` pour définir les paramètres par défaut, et placez une police CJK externe dans `\EFI\nanojsllm\font.bin` pour le chargement paresseux des glyphes CJK.
5. Redémarrez votre PC, ouvrez le menu de démarrage UEFI (`F12` / `F8` / `Esc` / `Del`) et sélectionnez votre clé USB.

Option B — Écriture directe de l'image disque brute (`dist/uefi/nanojsllm-uefi.img`, image GPT+FAT32 ESP vérifiée de `34.04 MB`) :
- Windows : écrivez `dist/uefi/nanojsllm-uefi.img` directement sur une clé USB à l'aide de Rufus (mode Image DD) ou de balenaEtcher.
- Linux / macOS :
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Avertissement : l'écriture brute efface complètement la clé USB cible. Vérifiez soigneusement le chemin du périphérique cible.

### 2. Machine virtuelle QEMU + OVMF (Windows / Linux / macOS)

Démarrez l'image ESP GPT+FAT32 précompilée (`dist/uefi/nanojsllm-uefi.img`) sur un véritable micrologiciel UEFI OVMF avec AVX2+FMA+F16C et SMP activés :

```bash
# Linux (Debian / Ubuntu : sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Mode sans écran / port série uniquement (aucune fenêtre graphique requise)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Test UEFI en direct en une commande Docker (zéro configuration hôte)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Compiler et intégrer vos propres modèles (100% Pure-Rust sans Node)

Utilisez `nanojsllm-shell --build-uefi` pour compiler `BOOTX64.EFI` pour `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), vérifier ses en-têtes PE32+ (0 importation OS, `.reloc` valide), générer une image ESP vérifiée avec MBR protecteur + GPT principal/sauvegarde + FAT32 (`nanojsllm-uefi.img`, `34.04 MB`), et vérifier en streaming les sommes CRC32, FAT1==FAT2, LFN et SHA-256 :

```bash
# 1. Installez la cible Rust UEFI une seule fois (nécessite rustup)
rustup target add x86_64-unknown-uefi

# 2. Compilez BOOTX64.EFI + image ESP GPT/FAT32 amorçable (intègre model/js-nano.q4_0.gguf par défaut s'il est présent)
./nanojsllm-shell --build-uefi

# 3. Intégrez des modèles GGUF / PHOTON spécifiques dans dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Recréez l'image ESP sans recompiler BOOTX64.EFI (en moins d'une seconde)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Dans l'application GUI Win32, saisissez simplement dans la barre d'adresse :
#    nano://uefi
```

Exécutez la suite vérifiée de tests unitaires `#![no_std]` (`13` tests unitaires UEFI bare-metal, `0` avertissement sous `RUSTFLAGS="-D warnings"` sur Windows et Linux avec `rustc 1.100.1`) : calculs mathématiques, parité de quantification sur `21` dtypes (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 et `FQ4_G256` dtype 44 avec noyaux AVX2/F16C et scalaires durcis aux bornes et sûrs contre NaN lorsque `d == 0.0`), pré-remplissage Batched GEMM Q8xQ8 en tuiles `M=8`, micro-noyaux à 2 lignes, FlashAttention-2, parité Muse-Glimmer ATEM / BPE `"llama4"` / RoPE `freq_base_swa`, pilotes auto-adaptatifs DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 + calcul par lots Intel Gen9-Xe en Ring-0, NVRAM/RAMFS, inférence GGUF réelle et parité Golden Logits sur 3 couches (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`) :

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Console interactive Ring-0 et commandes slash

Après le démarrage, NanoJSLLM-UEFI déverrouille automatiquement AVX2+FMA+F16C en Ring-0 (`CR0`/`CR4`/`XCR0`), initialise les cœurs SMP (`EFI_MP_SERVICES_PROTOCOL`), détecte le matériel PCIe/GOP/Audio/Pointer, charge `\EFI\nanojsllm\config.ini` + UEFI NVRAM, restaure `\EFI\nanojsllm\ramfs.pak` et charge automatiquement le premier modèle (ou le `default_model` enregistré) depuis `\models\`.

Saisissez directement votre prompt à l'invite `nano-uefi> ` pour discuter, ou utilisez les commandes Ring-0 intégrées :

| Commande | Description |
| --- | --- |
| `/help` | Afficher toutes les commandes Ring-0 |
| `/sys` | Afficher le CPU, l'état Ring-0 AVX2/FMA/F16C, les cœurs SMP, la RAM, le GOP, l'audio et la source de configuration |
| `/devices` (ou `/pci`) | Énumérer l'arborescence PCIe complète (tous les constructeurs/architectures GPU, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) et le pointeur |
| `/gpu` / `/gpu status` | Inspecter tous les GPU détectés, génération/largeur PCIe, tailles ACPI des 6 BAR, ReBAR, réservation GOP, pool VRAM vérifié et statistiques DMA |
| `/gpu auto\|vram\|off` | Basculer le mode GPU universel (`auto` : EFI Compute / VRAM+SIMD, `vram` : streaming burst-DMA en direct sur VRAM GPU physique, `off` : CPU) |
| `/gpu bench` | Exécuter un benchmark en direct de bande passante lecture/écriture DMA PCIe sur VRAM GPU physique + GEMM en tuiles Batch-4 |
| `/usb` / `/usb status` | Énumérer tous les périphériques USB connectés via `EFI_USB_IO_PROTOCOL` (`VID:PID`, USB 1.1/2.0/3.x, clavier/souris/tablette HID, stockage de masse, hub, audio) |
| `/usb rescan` | Reconnecter tous les contrôleurs hôtes USB PCIe (`xHCI`/`EHCI`/`OHCI`/`UHCI`) et monter à chaud les clés USB FAT32 et périphériques HID nouvellement branchés sans redémarrer |
| `/input` / `/input status` | Inspecter l'état du clavier (`InputEx`/Modificateurs/LEDs/Historique/Tab), de la souris/tactile (`SimplePointer` + `AbsolutePointer`), de la réception COM1 VT100 et du PS/2 `i8042` |
| `/input ps2 auto\|direct\|off\|init-mouse` | Contrôler le repli matériel Ring-0 `i8042` (`0x60`/`0x64`) pour clavier PS/2 Scancode Set 1 et souris Aux IntelliMouse 3/4 octets |
| `/input serial auto\|on\|off` | Contrôler l'entrée directe Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 |
| `/input leds C N S` | Définir les voyants physiques CapsLock / NumLock / ScrollLock du clavier (`0` ou `1`) via `SimpleTextInputEx::SetState` |
| `/time` | Lire l'horloge temps réel matérielle (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Lister toutes les résolutions d'affichage et formats de pixels UEFI GOP disponibles |
| `/gfx mode N` | Basculer à chaud la résolution d'affichage vers le mode GOP `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Changer le thème de l'interface à chaud (ou cliquer sur `[Theme]` dans la barre HUD) |
| `/gfx scale 1\|2` | Basculer l'échelle HiDPI 1x / 2x de la police bitmap et du HUD |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Contrôler l'audio bare-metal Intel HDA MMIO / haut-parleur PC PIT |
| `/models` / `/models rescan` | Lister (ou réanalyser à chaud) tous les modèles `.gguf` et `.photon` détectés sur les volumes UEFI FAT32 |
| `/load N` | Charger le modèle `#N` en RAM bare-metal (utilise l'allocation faillible `BareSession::try_new`) |
| `/kv f32\|q8` | Changer la précision du cache KV (`f32` ou `q8` 8 bits) |
| `/temp F` / `/max N` | Définir la température d'échantillonnage (`0.0` = glouton) et le nombre maximal de jetons générés |
| `/smp on\|off` | Activer ou désactiver l'inférence SMP multicœur via `EFI_MP_SERVICES_PROTOCOL` |
| `/reset` | Effacer le cache KV de la conversation |
| `/bench` | Exécuter le microbenchmark bare-metal SIMD/mémoire |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Gérer les fichiers RAMFS en mémoire (persistés avec `/save`) |
| `/eval EXPR` / `/run F` | Exécuter des expressions NanoScript ou des scripts RAMFS dans la micro-VM Ring-0 |
| `/agent <goal>` | Exécuter la boucle ReAct LLM bare-metal autonome multi-étapes avec automate grammatical Ring-0 (`Ring0ToolGrammar`) et actions matérielles/RAMFS `[TOOL:...]` |
| `/config` | Afficher la configuration active (format `INI` et source) |
| `/save` | Enregistrer les paramètres dans l'ESP `\EFI\nanojsllm\config.ini` et dans la NVRAM UEFI, et sauvegarder le RAMFS dans `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Recharger les paramètres depuis l'ESP / NVRAM (applique `gfx_mode`, thème, échelle, audio et quantification KV) |
| `/factory-reset` | Effacer la configuration ESP + NVRAM UEFI et réappliquer les valeurs par défaut adaptées au matériel |
| `/hotload <path.efi>` | Chaîner directement un autre binaire `.efi` sans redémarrer |
| `/mascot` (ou `/bird` / `/logo`) | Afficher la carte d'accueil intégrée `32x32` en 48 couleurs sans allocation de la mascotte pixel-art Oiseau Bleu (également cliquable en haut à gauche du HUD) |
| `/clear` / `/reboot` / `/shutdown` | Effacer l'écran, redémarrage à chaud ou arrêt ACPI via `ResetSystem` |

## Configuration persistante (`\EFI\nanojsllm\config.ini` et UEFI NVRAM)

L'exécution de `/save` écrit à la fois le fichier modifiable `\EFI\nanojsllm\config.ini` sur l'ESP FAT32 et un enregistrement binaire vérifié par CRC32 dans la NVRAM SPI Flash UEFI (`GUID_NANOJSLLM_CONFIG`). Vous pouvez également pré-éditer `\EFI\nanojsllm\config.ini` depuis un autre système d'exploitation avant le démarrage :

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

## Remarques et dépannage

- Secure Boot : les binaires `BOOTX64.EFI` personnalisés non signés nécessitent la désactivation de Secure Boot dans les paramètres UEFI (ou une auto-signature avec votre propre clé MOK / db).
- Double sortie : sur les machines disposant d'un framebuffer GOP, la sortie est affichée simultanément à l'écran (avec barres HUD RAM/KV) et sur le port série COM1 (`0x3F8`, 115200 8N1) pour le débogage sans écran.
- Grands modèles et RAM : assurez-vous que votre machine ou VM dispose de suffisamment de RAM pour le fichier modèle ainsi que le cache KV. Si l'allocation KV échoue pour un modèle, passez à `/kv q8` avant le chargement.
- Limite de 4 GiB par fichier en FAT32 : chaque fichier individuel sur une ESP FAT32 doit être strictement inférieur à `4 GiB - 1` (`4,294,967,295` octets) ; les modèles plus volumineux contournent cette limite de manière transparente via des fichiers GGUF multi-shards (`-00001-of-0000N.gguf`).
