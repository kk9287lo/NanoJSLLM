# NanoJSLLM-UEFI (Itsemukautuva käyttöjärjestelmätön Bare-Metal-tekoälytietokone)

Kielet: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | Suomi | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) on itsenäinen `#![no_std]` `#![no_main]` riippuvuudeton Pure-Rust UEFI PE32+ -sovellus (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 käyttöjärjestelmän DLL-tuontia), joka muuttaa minkä tahansa x86_64 UEFI -tietokoneen tai virtuaalikoneen välittömäksi paikalliseksi tekoälytietokoneeksi — ilman Linuxia, ilman Windowsia, ilman libc:tä, ilman Chromea ja ilman Node.js:ää. Se tarjoaa kvantisointipariteetin `21` bare-metal `#![no_std]` -tietotyypille (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, mukaan lukien nyt `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 ja `FQ4_G256` dtype 44 rajatarkistetuilla ja `d == 0.0` NaN-turvallisilla AVX2/F16C- ja skalaariytimillä), `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE-esitokenisoinnin (`\p{N}{1,3}` 3-numeroiset jaot, `ignore_merges`, `<0xXX>`-tavuvaratila) + Muse-Glimmer ATEM -keskustelumuotoilun + SWA-/kerroskohtaisen RoPE:n (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` laatoitetun Q8xQ8 Batched GEMM -esitäytön, monivaiheisen ReAct `/agent` -silmukan Ring-0-kielioppi-FSM:llä (`Ring0ToolGrammar`), FAT32:n 4 GiB -rajan ohittavan moniosaisen GGUF-latauksen (`-00001-of-0000N.gguf`), ulkoisen CJK-fontin laiskan latauksen (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 -erälaskennan sekä universaalit bare-metal-ajurit monivalmistajien PCIe-näytönohjaimille (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple ja mikä tahansa PCIe `0x03`/`0x12` GPU/kiihdytin) sekä yhtenäiselle HID/USB/PS2/Audio/GFX-tuelle — näppäimistö (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), hiiri/kosketusnäyttö (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) ja USB (`EFI_USB_IO_PROTOCOL` reaaliaikainen luettelointi + käynnistyksen jälkeinen USB hot-plug -uudelleenskannaus).

## Pika-aloitus: 3 tapaa käynnistää

### 1. Oikea x86_64-tietokone USB-muistitikulta

Vaatimukset: 64-bittinen x86_64-tietokone UEFI-laiteohjelmistolla (UEFI 2.x+), Secure Boot poistettu käytöstä BIOS/UEFI-asetuksissa.

Vaihtoehto A — Yksinkertainen FAT32-tiedostokopiointi (helpoin; toimii millä tahansa olemassa olevalla FAT32 USB-tikulla):
1. Alusta USB-muistitikku `FAT32`-tiedostojärjestelmään.
2. Kopioi esikäännetty EFI-binääri tarkalleen polkuun:
   `\EFI\BOOT\BOOTX64.EFI` (tiedostosta `dist/uefi/EFI/BOOT/BOOTX64.EFI`).
3. Luo USB-aseman juureen kansio `\models\` ja aseta sinne haluamasi `.gguf`- (yksittäistiedosto tai moniosainen `-00001-of-0000N.gguf` yli 4 GiB malleille) tai `.photon`-mallitiedostot.
4. Valinnainen: kopioi tai muokkaa tiedostoa `\EFI\nanojsllm\config.ini` oletusasetuksia varten ja aseta ulkoinen CJK-fonttitiedosto polkuun `\EFI\nanojsllm\font.bin` laiskaa CJK-fonttilatausta varten.
5. Käynnistä tietokone uudelleen, avaa UEFI-käynnistysvalikko (`F12` / `F8` / `Esc` / `Del`) ja valitse USB-asemasi.

Vaihtoehto B — Suora raaka levykuva (`dist/uefi/nanojsllm-uefi.img`, varmennettu `34.04 MB` GPT+FAT32 ESP -levykuva):
- Windows: Kirjoita `dist/uefi/nanojsllm-uefi.img` suoraan USB-tikulle käyttämällä Rufusia (DD Image -tila) tai balenaEtcheriä.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Varoitus: Raaka kirjoitus tyhjentää kohde-USB-aseman kokonaan. Tarkista kohdelaitteen polku huolellisesti.

### 2. QEMU + OVMF -virtuaalikone (Windows / Linux / macOS)

Käynnistä esirakennettu GPT+FAT32 ESP -levykuva (`dist/uefi/nanojsllm-uefi.img`) oikealla OVMF UEFI -laiteohjelmistolla AVX2+FMA+F16C- ja SMP-tuella:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Näytötön / vain sarjaporttitila (graafista ikkunaa ei tarvita)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Yhden komennon live UEFI -testi Dockerilla (ei isäntäasennuksia)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Omien mallien kääntäminen ja paketointi (100% Zero-Node Pure-Rust)

Käytä komentoa `nanojsllm-shell --build-uefi` kääntääksesi `BOOTX64.EFI`:n kohteelle `x86_64-unknown-uefi` (`700 KB` Linux / `901 KB` Windows PE32+), varmentaaksesi sen PE32+-otsikot (0 käyttöjärjestelmätuontia, kelvollinen `.reloc`), luodaksesi varmennetun Protective MBR + Primary/Backup GPT + FAT32 ESP -levykuvan (`nanojsllm-uefi.img`, `34.04 MB`) ja varmentaaksesi suoratoistona CRC32-, FAT1==FAT2-, LFN- ja SHA-256-tarkistussummat:

```bash
# 1. Asenna UEFI Rust -käännöskohde kerran (vaatii rustupin)
rustup target add x86_64-unknown-uefi

# 2. Käännä BOOTX64.EFI + käynnistyvä GPT/FAT32 ESP -levykuva (sisällyttää oletuksena tiedoston model/js-nano.q4_0.gguf jos se on olemassa)
./nanojsllm-shell --build-uefi

# 3. Paketoi haluamasi GGUF- / PHOTON-mallit tiedostoon dist/uefi/nanojsllm-uefi.img
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. Pakkaa ESP-levykuva uudelleen ilman BOOTX64.EFI:n uudelleenkäännöstä (alle 1 sekunti)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Win32 GUI -sovelluksessa kirjoita yksinkertaisesti osoiteriville:
#    nano://uefi
```

Suorita varmennettu `#![no_std]`-yksikkötestisarja (`13` bare-metal UEFI -yksikkötestiä, `0` varoitusta asetuksella `RUSTFLAGS="-D warnings"` Windowsissa ja Linuxissa `rustc 1.100.1`:llä): matematiikka, `21` tietotyypin kvantisointipariteetti (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 ja `FQ4_G256` dtype 44 rajatarkistetuilla ja `d == 0.0` NaN-turvallisilla AVX2/F16C- sekä skalaariytimillä), `M=8` laatoitettu Q8xQ8 Batched GEMM -esitäyttö, 2-riviset mikroytimet, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE -pariteetti, itsemukautuvat DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2-ajurit + Intel Gen9-Xe Ring-0 -erälaskenta, NVRAM/RAMFS, aito GGUF-päättely sekä 3-kerroksinen Golden Logits -pariteetti (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Interaktiivinen Ring-0-konsoli ja kauttaviivakomennot

Käynnistyksen jälkeen NanoJSLLM-UEFI avaa automaattisesti Ring-0 AVX2+FMA+F16C -tuen (`CR0`/`CR4`/`XCR0`), alustaa SMP-ytimet (`EFI_MP_SERVICES_PROTOCOL`), tunnistaa PCIe/GOP/Audio/Pointer-laitteiston, lataa tiedoston `\EFI\nanojsllm\config.ini` + UEFI NVRAMin, palauttaa tiedoston `\EFI\nanojsllm\ramfs.pak` ja lataa automaattisesti ensimmäisen (tai tallennetun `default_model`) mallin kansiosta `\models\`.

Kirjoita mikä tahansa kehote suoraan `nano-uefi> `-kehotteeseen keskustellaksesi tai käytä sisäänrakennettuja Ring-0-komentoja:

| Komento | Kuvaus |
| --- | --- |
| `/help` | Näytä kaikki Ring-0-komennot |
| `/sys` | Näytä CPU, Ring-0 AVX2/FMA/F16C -tila, SMP-ytimet, RAM, GOP, Audio ja asetusten lähde |
| `/devices` (tai `/pci`) | Listaa koko PCIe-puu (kaikki GPU-valmistajat/-arkkitehtuurit, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) ja Pointer |
| `/gpu` / `/gpu status` | Tarkasta kaikki havaitut näytönohjaimet, PCIe Gen/leveys, 6-BAR ACPI -koot, ReBAR, GOP carve-out, varmennettu VRAM-varanto ja DMA-tilastot |
| `/gpu auto\|vram\|off` | Vaihda universaali GPU-tila (`auto`: EFI Compute / VRAM+SIMD, `vram`: reaaliaikainen fyysisen GPU:n VRAM burst-DMA-suoratoisto, `off`: CPU) |
| `/gpu bench` | Suorita reaaliaikainen fyysisen GPU:n VRAM PCIe DMA luku-/kirjoituskaistanleveyden + Tiled Batch-4 GEMM -suorituskykytesti |
| `/usb` / `/usb status` | Listaa kaikki liitetyt USB-laitteet `EFI_USB_IO_PROTOCOL`:n kautta (`VID:PID`, USB 1.1/2.0/3.x, HID-näppäimistö/hiiri/piirtopöytä, massamuisti, keskitin, ääni) |
| `/usb rescan` | Yhdistä uudelleen kaikki PCIe USB-isäntäohjaimet (`xHCI`/`EHCI`/`OHCI`/`UHCI`) ja liitä juuri kytketyt FAT32 USB-asemat ja HID-laitteet lennossa ilman uudelleenkäynnistystä |
| `/input` / `/input status` | Tarkasta näppäimistön (`InputEx`/Modifiers/LEDs/History/Tab), hiiren/kosketuksen (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX:n ja PS/2 `i8042`:n tila |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ohjaa Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 -näppäimistön ja 3/4-tavuisen Aux IntelliMouse -laitteistovarajärjestelmän toimintaa |
| `/input serial auto\|on\|off` | Ohjaa suoraa Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 -syötettä |
| `/input leds C N S` | Aseta fyysisen näppäimistön CapsLock / NumLock / ScrollLock -merkkivalot (`0` tai `1`) `SimpleTextInputEx::SetState`-kutsulla |
| `/time` | Lue laitteiston reaaliaikakello (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Listaa kaikki käytettävissä olevat UEFI GOP -näyttötarkkuudet ja pikselimuodot |
| `/gfx mode N` | Vaihda näytön tarkkuus lennossa GOP-tilaan `#N` |
| `/gfx theme obsidian\|warm\|amber\|next` | Vaihda käyttöliittymäteema lennossa (tai napsauta `[Theme]` HUD-työkalupalkissa) |
| `/gfx scale 1\|2` | Vaihda 1x / 2x HiDPI-bittikarttafontin ja HUD:n skaalaus |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Ohjaa Intel HDA MMIO / PIT PC Speaker bare-metal-ääntä |
| `/models` / `/models rescan` | Listaa (tai hot-plug-uudelleenskannaa) kaikki `.gguf`- ja `.photon`-mallit UEFI FAT32 -taltioilta |
| `/load N` | Lataa malli `#N` bare-metal RAM-muistiin (käyttää virheturvallista `BareSession::try_new`-kutsua) |
| `/kv f32\|q8` | Vaihda KV-välimuistin tarkkuus (`f32` tai 8-bittinen `q8`) |
| `/temp F` / `/max N` | Aseta otantalämpötila (`0.0` = ahne dekoodaus) ja generoitavien tokenien enimmäismäärä |
| `/smp on\|off` | Ota moniytiminen SMP-päättely käyttöön tai pois käytöstä (`EFI_MP_SERVICES_PROTOCOL`) |
| `/reset` | Tyhjennä keskustelun KV-välimuisti |
| `/bench` | Suorita bare-metal SIMD-/muistimikrovertailu |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Hallitse muistissa olevia RAMFS-tiedostoja (tallennetaan komennolla `/save`) |
| `/eval EXPR` / `/run F` | Suorita NanoScript-lausekkeita tai RAMFS-skriptejä Ring-0-mikrovirtuaalikoneessa |
| `/agent <goal>` | Suorita autonominen monivaiheinen bare-metal ReAct LLM -silmukka Ring-0-kielioppi-FSM:llä (`Ring0ToolGrammar`) ja `[TOOL:...]`-laitteisto-/RAMFS-toiminnoilla |
| `/config` | Tulosta aktiivinen konfiguraatio (`INI`-muoto ja lähde) |
| `/save` | Tallenna asetukset sekä ESP-tiedostoon `\EFI\nanojsllm\config.ini` + UEFI NVRAMiin että RAMFS tiedostoon `\EFI\nanojsllm\ramfs.pak` |
| `/reload` | Lataa asetukset uudelleen ESP:stä / NVRAMista (ottaa käyttöön `gfx_mode`:n, teeman, skaalauksen, äänen ja KV-kvantisoinnin) |
| `/factory-reset` | Tyhjennä ESP-asetukset + UEFI NVRAM ja palauta laitteistoon mukautetut oletusarvot |
| `/hotload <path.efi>` | Ketjulataa toinen `.efi`-binääri suoraan ilman uudelleenkäynnistystä |
| `/mascot` (tai `/bird` / `/logo`) | Näytä sisäänrakennettu varaukseton 32x32 48-värinen Sininen Lintu -pikselitaidemaskotin aloitusruutukortti (napsautettavissa myös HUD:n vasemmassa yläkulmassa) |
| `/clear` / `/reboot` / `/shutdown` | Tyhjennä näyttö, lämmin uudelleenkäynnistys tai ACPI-sammutus `ResetSystem`-kutsulla |

## Pysyvä konfiguraatio (`\EFI\nanojsllm\config.ini` ja UEFI NVRAM)

Komennon `/save` suorittaminen kirjoittaa sekä ihmisen muokattavan `\EFI\nanojsllm\config.ini`-tiedoston FAT32 ESP -osiolle että CRC32-varmennetun binääritietueen UEFI SPI Flash NVRAMiin (`GUID_NANOJSLLM_CONFIG`). Voit myös muokata tiedostoa `\EFI\nanojsllm\config.ini` etukäteen toisesta käyttöjärjestelmästä ennen käynnistystä:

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

## Huomautukset ja vianmääritys

- Secure Boot: Allekirjoittamattomat mukautetut `BOOTX64.EFI`-binäärit edellyttävät Secure Bootin poistamista käytöstä UEFI-asetuksissa (tai omaa allekirjoitusta MOK-/db-avaimella).
- Kaksoistulostus: Laitteissa, joissa on GOP-kuvapuskuri, tuloste piirtyy samanaikaisesti näytölle (HUD RAM/KV -palkkeineen) ja COM1-sarjaporttiin (`0x3F8`, 115200 8N1) näytötöntä virheenjäljitystä varten.
- Suuret mallit ja RAM: Varmista, että tietokoneessasi tai virtuaalikoneessasi on riittävästi RAM-muistia mallitiedostolle ja KV-välimuistille. Jos mallin KV-varaus epäonnistuu, vaihda tilaan `/kv q8` ennen lataamista.
- FAT32 4 GiB -tiedostokokoraja: Yksittäisten tiedostojen koon FAT32 ESP -osiolla on oltava ehdottomasti alle `4 GiB - 1` (`4,294,967,295` tavua); suuremmat mallit ohittavat rajan saumattomasti moniosaisten GGUF-tiedostojen (`-00001-of-0000N.gguf`) avulla.
