# NanoJSLLM-UEFI (İşletim Sistemsiz, Kendi Kendine Uyarlanan Bare-Metal Yapay Zeka Bilgisayarı)

Diller: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | Türkçe | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI (`uefi/`), herhangi bir x86_64 UEFI bilgisayarını veya sanal makinesini anında yerel bir yapay zeka bilgisayarına dönüştüren, bağımsız `#![no_std]` `#![no_main]` sıfır crate Pure-Rust UEFI PE32+ uygulamasıdır (`BOOTX64.EFI`, 748.0 KB, `Subsystem=10 EFI_APPLICATION`, 0 işletim sistemi DLL içe aktarımı) — sıfır Linux, sıfır Windows, sıfır libc, sıfır Chrome, sıfır Node.js, evrensel çok üreticili bare-metal PCIe GPU desteği (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple ve her türlü PCIe `0x03`/`0x12` GPU/hızlandırıcı) ve birleşik bare-metal Klavye (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), Fare/Dokunmatik Ekran (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse) ve USB (`EFI_USB_IO_PROTOCOL` canlı numaralandırma + önyükleme sonrası USB çalışırken tak-çıkar yeniden tarama) desteği sunar.

## Hızlı Başlangıç: Önyüklemenin 3 Yolu

### 1. USB Bellek ile Gerçek x86_64 PC

Gereksinimler: UEFI donanım yazılımlı (UEFI 2.x+) 64-bit x86_64 PC ve BIOS/UEFI ayarlarında Secure Boot'un devre dışı bırakılmış olması.

Seçenek A — Basit FAT32 Dosya Kopyalama (en kolay yöntem; mevcut herhangi bir FAT32 USB bellek ile çalışır):
1. Bir USB belleği `FAT32` olarak biçimlendirin.
2. Önceden derlenmiş EFI ikili dosyasını tam olarak şu yola kopyalayın:
   `\EFI\BOOT\BOOTX64.EFI` (`dist/uefi/EFI/BOOT/BOOTX64.EFI` konumundan).
3. USB sürücüsünün kök dizininde `\models\` klasörü oluşturun ve `.gguf` veya `.photon` model dosyalarını içine yerleştirin (FAT32 sınırı nedeniyle dosya başına en fazla 4 GiB - 1).
4. İsteğe bağlı: Varsayılan ayarlar için `\EFI\nanojsllm\config.ini` dosyasını kopyalayın veya düzenleyin.
5. Bilgisayarınızı yeniden başlatın, UEFI Önyükleme Menüsünü (`F12` / `F8` / `Esc` / `Del`) açın ve USB sürücünüzü seçin.

Seçenek B — Doğrudan Ham Disk İmajı (`dist/uefi/nanojsllm-uefi.img`):
- Windows: Rufus (DD Image modu) veya balenaEtcher kullanarak `dist/uefi/nanojsllm-uefi.img` dosyasını doğrudan bir USB belleğe yazın.
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- Uyarı: Ham yazma işlemi hedef USB sürücüsünü tamamen siler. Hedef aygıt yolunu iki kez kontrol edin.

### 2. QEMU + OVMF Sanal Makine (Windows / Linux / macOS)

Önceden derlenmiş GPT+FAT32 ESP imajını (`dist/uefi/nanojsllm-uefi.img`) AVX2+FMA+F16C ve SMP etkinleştirilmiş gerçek OVMF UEFI donanım yazılımında önyükleyin:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# Başsız / yalnızca seri port modu (GUI penceresi gerekmez)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker Tek Komutla Canlı UEFI Testi (Ana Makinede Kurulum Gerekmez)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## Kendi Modellerinizi Derleme ve Paketleme (%100 Zero-Node Pure-Rust)

`BOOTX64.EFI` dosyasını `x86_64-unknown-uefi` hedefi için derlemek, PE32+ başlıklarını doğrulamak (0 işletim sistemi içe aktarımı, geçerli `.reloc`), Protective MBR + Birincil/Yedek GPT + FAT32 ESP imajı oluşturmak ve CRC32, FAT1==FAT2, LFN ile SHA-256 özetlerini akış halinde doğrulamak için `nanojsllm-shell --build-uefi` kullanın:

```bash
# 1. UEFI Rust hedefini bir kez kurun (rustup gerektirir)
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + önyüklenebilir GPT/FAT32 ESP imajı oluşturun (varsayılan olarak mevcutsa model/js-nano.q4_0.gguf paketlenir)
./nanojsllm-shell --build-uefi

# 3. Belirli özel GGUF / PHOTON modellerini `dist/uefi/nanojsllm-uefi.img` içine paketleyin
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. BOOTX64.EFI'yi yeniden derlemeden ESP imajını yeniden paketleyin (1 saniyeden kısa sürede)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Win32 GUI uygulamasının içinde adres çubuğuna şunu yazmanız yeterlidir:
#    nano://uefi
```

`#![no_std]` birim test paketini çalıştırın (matematik, 17-dtype AVX2+FMA+F16C SIMD, 2 satırlı mikro çekirdekler, FlashAttention-2, kendi kendine uyarlanan DeviceHub/GFX/Audio sürücüleri, NVRAM/RAMFS ve gerçek GGUF çıkarımı):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## Etkileşimli Ring-0 Konsolu ve Eğik Çizgi Komutları

Önyüklemenin ardından NanoJSLLM-UEFI otomatik olarak Ring-0 AVX2+FMA+F16C kilidini (`CR0`/`CR4`/`XCR0`) açar, SMP çekirdeklerini (`EFI_MP_SERVICES_PROTOCOL`) başlatır, PCIe/GOP/Audio/Pointer donanımını tarar, `\EFI\nanojsllm\config.ini` + UEFI NVRAM ayarlarını yükler, `\EFI\nanojsllm\ramfs.pak` dosyasını geri yükler ve `\models\` altındaki ilk modeli (veya kayıtlı `default_model` modelini) otomatik olarak yükler.

Sohbet etmek için doğrudan `nano-uefi> ` istemine herhangi bir metin yazın veya yerleşik Ring-0 komutlarını kullanın:

| Komut | Açıklama |
| --- | --- |
| `/help` | Tüm Ring-0 komutlarını göster |
| `/sys` | CPU, Ring-0 AVX2/FMA/F16C durumu, SMP çekirdekleri, RAM, GOP, Ses ve yapılandırma kaynağını görüntüle |
| `/devices` (veya `/pci`) | Tüm PCIe ağacını (tüm GPU üreticileri/mimarileri, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) ve İşaretçiyi listele |
| `/gpu` / `/gpu status` | Algılanan tüm GPU'ları, PCIe Gen/genişliğini, 6-BAR ACPI boyutlarını, ReBAR'ı, GOP carve-out'u, doğrulanmış VRAM havuzunu ve DMA istatistiklerini incele |
| `/gpu auto\|vram\|off` | Evrensel GPU modunu değiştir (`auto`: EFI Compute / VRAM+SIMD, `vram`: canlı fiziksel GPU VRAM burst-DMA akışı, `off`: CPU) |
| `/gpu bench` | Canlı fiziksel GPU VRAM PCIe DMA okuma/yazma bant genişliği + Tiled Batch-4 GEMM kıyaslamasını çalıştır |
| `/usb` / `/usb status` | `EFI_USB_IO_PROTOCOL` üzerinden bağlı tüm USB aygıtlarını listele (`VID:PID`, USB 1.1/2.0/3.x, HID Klavye/Fare/Tablet, Yığın Depolama, Hub, Ses) |
| `/usb rescan` | Tüm PCIe USB ana denetleyicilerini (`xHCI`/`EHCI`/`OHCI`/`UHCI`) yeniden bağla ve yeniden başlatmadan yeni takılan FAT32 USB sürücüleri ile HID aygıtlarını çalışırken bağla |
| `/input` / `/input status` | Klavye (`InputEx`/Değiştiriciler/LED'ler/Geçmiş/Tab), Fare/Dokunmatik (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX ve PS/2 `i8042` durumunu incele |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 klavye ve 3/4 bayt Aux IntelliMouse donanım yedeklemesini kontrol et |
| `/input serial auto\|on\|off` | Doğrudan Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 girişini kontrol et |
| `/input leds C N S` | `SimpleTextInputEx::SetState` üzerinden fiziksel klavye CapsLock / NumLock / ScrollLock LED'lerini (`0` veya `1`) ayarla |
| `/time` | Donanımsal Gerçek Zamanlı Saati oku (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | Kullanılabilir tüm UEFI GOP ekran çözünürlüklerini ve piksel biçimlerini listele |
| `/gfx mode N` | Canlı ekran çözünürlüğünü GOP Modu `#N` olarak değiştir |
| `/gfx theme obsidian\|warm\|amber\|next` | Arayüz temasını canlı olarak değiştir (veya HUD araç çubuğundaki `[Theme]` düğmesine tıkla) |
| `/gfx scale 1\|2` | 1x / 2x HiDPI bitmap yazı tipi ve HUD ölçeklendirmesini değiştir |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Intel HDA MMIO / PIT PC Speaker bare-metal ses sistemini kontrol et |
| `/models` / `/models rescan` | UEFI FAT32 birimlerindeki tüm `.gguf` ve `.photon` modellerini listele (veya çalışırken tak-çıkar yeniden tara) |
| `/load N` | `#N` numaralı modeli bare-metal RAM'e yükle (hata güvenli `BareSession::try_new` kullanır) |
| `/kv f32\|q8` | KV-cache duyarlılığını değiştir (`f32` veya 8-bit `q8`) |
| `/temp F` / `/max N` | Örnekleme sıcaklığını (`0.0` = greedy) ve üretilecek maksimum token sayısını ayarla |
| `/smp on\|off` | `EFI_MP_SERVICES_PROTOCOL` üzerinden çok çekirdekli SMP çıkarımını aç/kapat |
| `/reset` | Sohbet KV önbelleğini temizle |
| `/bench` | Bare-metal SIMD/bellek mikro kıyaslamasını çalıştır |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | Bellek içi RAMFS dosyalarını yönet (`/save` ile kalıcı hale getirilir) |
| `/eval EXPR` / `/run F` | Ring-0 mikro sanal makinesinde NanoScript ifadelerini veya RAMFS betiklerini çalıştır |
| `/agent <goal>` | `[TOOL:...]` donanım/RAMFS eylemleriyle otonom bare-metal LLM döngüsünü çalıştır |
| `/config` | Etkin yapılandırmayı (`INI` biçimi ve kaynağı) yazdır |
| `/save` | Ayarları hem ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM üzerine kaydet hem de RAMFS'yi `\EFI\nanojsllm\ramfs.pak` konumuna yaz |
| `/reload` | Ayarları ESP / NVRAM'den yeniden yükle (`gfx_mode`, tema, ölçek, ses ve KV nicemlemesini uygular) |
| `/factory-reset` | ESP yapılandırmasını + UEFI NVRAM'i temizle ve donanıma uyarlanmış varsayılanları yeniden uygula |
| `/hotload <path.efi>` | Yeniden başlatmadan başka bir `.efi` ikili dosyasını doğrudan zincirleme yükle |
| `/clear` / `/reboot` / `/shutdown` | Ekranı temizle, sıcak yeniden başlat veya `ResetSystem` üzerinden ACPI kapatma uygula |

## Kalıcı Yapılandırma (`\EFI\nanojsllm\config.ini` ve UEFI NVRAM)

`/save` komutunu çalıştırmak, hem FAT32 ESP üzerinde elle düzenlenebilir `\EFI\nanojsllm\config.ini` dosyasını hem de UEFI SPI Flash NVRAM (`GUID_NANOJSLLM_CONFIG`) içinde CRC32 doğrulamalı bir ikili kaydı yazar. Ayrıca önyüklemeden önce başka bir işletim sisteminden `\EFI\nanojsllm\config.ini` dosyasını önceden düzenleyebilirsiniz:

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

## Notlar ve Sorun Giderme

- Secure Boot: İmzalanmamış özel `BOOTX64.EFI` ikili dosyaları, UEFI kurulumunda Secure Boot'un devre dışı bırakılmasını (veya kendi MOK / db anahtarınızla imzalanmasını) gerektirir.
- Çift Çıktı: GOP çerçeve arabelleğine sahip makinelerde çıktı, başsız hata ayıklama için aynı anda hem ekranda (HUD RAM/KV çubuklarıyla) hem de COM1 seri portunda (`0x3F8`, 115200 8N1) görüntülenir.
- Büyük Modeller ve RAM: Makinenizin veya sanal makinenizin model dosyası artı KV önbelleği için yeterli RAM'e sahip olduğundan emin olun. Bir model KV ayırma işleminde başarısız olursa, yüklemeden önce `/kv q8` moduna geçin.
- FAT32 4 GiB Dosya Sınırı: FAT32 ESP üzerindeki tekil dosyalar kesinlikle `4 GiB - 1` (`4,294,967,295` bayt) boyutunun altında olmalıdır.
