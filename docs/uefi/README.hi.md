# NanoJSLLM-UEFI (बिना OS वाला स्व-अनुकूलित बेयर-मेटल AI कंप्यूटर)

भाषाएँ: [English](../../uefi/README.md) | [日本語](README.ja.md) | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | हिन्दी | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0` (`uefi/`) एक स्टैंडअलोन `#![no_std]` `#![no_main]` ज़ीरो-क्रेट Pure-Rust UEFI PE32+ एप्लिकेशन (`BOOTX64.EFI`, `700 KB` Linux `x86_64-unknown-uefi` / `901 KB` Windows PE32+, `Subsystem=10 EFI_APPLICATION`, 0 OS DLL इम्पोर्ट) है, जो किसी भी x86_64 UEFI PC या VM को तुरंत लोकल AI कंप्यूटर में बदल देता है — बिना Linux, बिना Windows, बिना libc, बिना Chrome और बिना Node.js के। इसमें `21` बेयर-मेटल `#![no_std]` क्वांटाइज़ेशन डेटा प्रकारों (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4`, और अब `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 तथा `FQ4_G256` dtype 44 के साथ सीमा-सुरक्षित और `d == 0.0` NaN-सुरक्षित AVX2/F16C + स्केलर कर्नेल) की समतुल्यता, `#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE प्री-टोकनाइज़ेशन (`\p{N}{1,3}` 3-अंकीय विभाजन, `ignore_merges`, `<0xXX>` बाइट फ़ॉलबैक) + Muse-Glimmer ATEM चैट फ़ॉर्मेटिंग + SWA/प्रति-लेयर RoPE (`freq_base_swa`, `no_rope_layer_interval`, `embd_norm`, `attn_gate`, `post_norm_eps`), `M=8` टाइल्ड Q8xQ8 Batched GEMM प्रीफ़िल, Ring-0 व्याकरण FSM (`Ring0ToolGrammar`) वाला मल्टी-स्टेप ReAct `/agent` लूप, FAT32 की 4 GiB सीमा को पार करने वाला मल्टी-शार्ड GGUF (`-00001-of-0000N.gguf`), बाहरी CJK फ़ॉन्ट की लेज़ी लोडिंग (`\EFI\nanojsllm\font.bin`), Intel Gen9-Xe Ring-0 बैच कंप्यूट, सार्वभौमिक मल्टी-वेंडर बेयर-मेटल PCIe GPU ड्राइवर (NVIDIA, AMD, Intel, VirtIO-GPU, QEMU/Bochs, RedHat QXL, VMware SVGA, VirtualBox VMSVGA, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple, और कोई भी PCIe `0x03`/`0x12` GPU/एक्सेलरेटर), तथा एकीकृत बेयर-मेटल HID/USB/PS2/Audio/GFX ड्राइवर — कीबोर्ड (`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`), माउस/टचस्क्रीन (`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse), और USB (`EFI_USB_IO_PROTOCOL` लाइव एन्यूमरेशन + पोस्ट-बूट USB हॉट-प्लग रीस्कैन) शामिल हैं।

## त्वरित शुरुआत: बूट करने के 3 तरीके

### 1. USB फ़्लैश ड्राइव के माध्यम से वास्तविक x86_64 PC

आवश्यकताएँ: UEFI फ़र्मवेयर (UEFI 2.x+) वाला 64-बिट x86_64 PC, BIOS/UEFI सेटिंग्स में Secure Boot बंद (disabled) होना चाहिए।

विकल्प A — सरल FAT32 फ़ाइल कॉपी (सबसे आसान; किसी भी मौजूदा FAT32 USB स्टिक के साथ काम करता है):
1. एक USB फ़्लैश ड्राइव को `FAT32` के रूप में फ़ॉर्मेट करें।
2. प्रीबिल्ट EFI बाइनरी को ठीक इस पथ पर कॉपी करें:
   `\EFI\BOOT\BOOTX64.EFI` (`dist/uefi/EFI/BOOT/BOOTX64.EFI` से)।
3. USB ड्राइव के रूट में `\models\` फ़ोल्डर बनाएँ और उसमें कोई भी `.gguf` (एकल फ़ाइल या 4 GiB से बड़े मॉडल के लिए मल्टी-शार्ड `-00001-of-0000N.gguf`) या `.photon` मॉडल फ़ाइल रखें।
4. वैकल्पिक: डिफ़ॉल्ट सेटिंग्स के लिए `\EFI\nanojsllm\config.ini` कॉपी या संपादित करें, और लेज़ी लोडिंग द्वारा CJK फ़ॉन्ट प्रदर्शित करने के लिए `\EFI\nanojsllm\font.bin` रखें।
5. अपने PC को रीबूट करें, UEFI बूट मेन्यू (`F12` / `F8` / `Esc` / `Del`) खोलें और अपनी USB ड्राइव चुनें।

विकल्प B — डायरेक्ट रॉ डिस्क इमेज (`dist/uefi/nanojsllm-uefi.img`, `34.04 MB` सत्यापित GPT+FAT32 ESP इमेज):
- Windows: Rufus (DD Image मोड) या balenaEtcher का उपयोग करके `dist/uefi/nanojsllm-uefi.img` को सीधे USB स्टिक पर लिखें।
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- चेतावनी: रॉ राइटिंग लक्ष्य USB ड्राइव को पूरी तरह मिटा देती है। लक्ष्य डिवाइस पथ को दो बार अवश्य जाँच लें।

### 2. QEMU + OVMF वर्चुअल मशीन (Windows / Linux / macOS)

AVX2+FMA+F16C और SMP सक्षम वास्तविक OVMF UEFI फ़र्मवेयर पर प्रीबिल्ट GPT+FAT32 ESP इमेज (`dist/uefi/nanojsllm-uefi.img`) बूट करें:

```bash
# Linux (Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# हेडलेस / केवल-सीरियल मोड (किसी GUI विंडो की आवश्यकता नहीं)
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker वन-कमांड लाइव UEFI परीक्षण (शून्य होस्ट सेटअप)

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## अपने स्वयं के मॉडल बिल्ड और बंडल करना (100% Zero-Node Pure-Rust)

`x86_64-unknown-uefi` के लिए `BOOTX64.EFI` (`700 KB` Linux / `901 KB` Windows PE32+) कंपाइल करने, इसके PE32+ हेडर सत्यापित करने (0 OS इम्पोर्ट, वैध `.reloc`), सत्यापित Protective MBR + Primary/Backup GPT + FAT32 ESP इमेज (`nanojsllm-uefi.img`, `34.04 MB`) बनाने, तथा CRC32, FAT1==FAT2, LFN और SHA-256 डाइजेस्ट की स्ट्रीमिंग जाँच के लिए `nanojsllm-shell --build-uefi` का उपयोग करें:

```bash
# 1. UEFI Rust टारगेट एक बार इंस्टॉल करें (rustup आवश्यक है)
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + बूटेबल GPT/FAT32 ESP इमेज बिल्ड करें (उपस्थित होने पर डिफ़ॉल्ट रूप से model/js-nano.q4_0.gguf बंडल करता है)
./nanojsllm-shell --build-uefi

# 3. विशिष्ट कस्टम GGUF / PHOTON मॉडल को `dist/uefi/nanojsllm-uefi.img` में बंडल करें
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. BOOTX64.EFI को दोबारा कंपाइल किए बिना ESP इमेज को रीपैक करें (1 सेकंड से कम समय में)
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Win32 GUI ऐप के अंदर, बस एड्रेस बार में दर्ज करें:
#    nano://uefi
```

सत्यापित `#![no_std]` यूनिट टेस्ट सूट चलाएँ (`13` बेयर-मेटल UEFI यूनिट टेस्ट, Windows और Linux `rustc 1.100.1` पर `RUSTFLAGS="-D warnings"` के साथ `0` चेतावनियाँ): गणित, `21` क्वांटाइज़ेशन डेटा प्रकारों की समतुल्यता (`F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `NVFP4` `.scale`, `Q1_0` dtype 41, `Q2_0` dtype 42, `F8_E4M3` dtype 43 और `FQ4_G256` dtype 44 के साथ सीमा-सुरक्षित और `d == 0.0` NaN-सुरक्षित AVX2/F16C + स्केलर कर्नेल), `M=8` टाइल्ड Q8xQ8 Batched GEMM प्रीफ़िल, 2-रो माइक्रोकर्नेल, FlashAttention-2, Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE समतुल्यता, स्व-अनुकूलित DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 ड्राइवर + Intel Gen9-Xe Ring-0 बैच कंप्यूट, NVRAM/RAMFS, वास्तविक GGUF इन्फ़रेंस, और 3-लेयर Golden Logits समतुल्यता (`js_vs_uefi=4.53e-6`, `rust_vs_uefi=2.90e-6`):

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## इंटरैक्टिव Ring-0 कंसोल और स्लैश कमांड

बूट होने के बाद, NanoJSLLM-UEFI स्वचालित रूप से Ring-0 AVX2+FMA+F16C (`CR0`/`CR4`/`XCR0`) को अनलॉक करता है, SMP कोर (`EFI_MP_SERVICES_PROTOCOL`) को इनिशियलाइज़ करता है, PCIe/GOP/Audio/Pointer हार्डवेयर की जाँच करता है, `\EFI\nanojsllm\config.ini` + UEFI NVRAM लोड करता है, `\EFI\nanojsllm\ramfs.pak` को पुनर्स्थापित करता है, और `\models\` से पहला (या सहेजा गया `default_model`) मॉडल स्वतः लोड करता है।

चैट करने के लिए सीधे `nano-uefi> ` पर कोई भी प्रॉम्प्ट टाइप करें, या बिल्ट-इन Ring-0 कमांड का उपयोग करें:

| कमांड | विवरण |
| --- | --- |
| `/help` | सभी Ring-0 कमांड दिखाएँ |
| `/sys` | CPU, Ring-0 AVX2/FMA/F16C स्थिति, SMP कोर, RAM, GOP, ऑडियो और कॉन्फ़िग स्रोत प्रदर्शित करें |
| `/devices` (या `/pci`) | संपूर्ण PCIe ट्री (सभी GPU वेंडर/आर्किटेक्चर, NVMe, AHCI, HDA, USB, NIC/MAC, VirtIO) और Pointer सूचीबद्ध करें |
| `/gpu` / `/gpu status` | सभी पहचाने गए GPU, PCIe Gen/width, 6-BAR ACPI आकार, ReBAR, GOP कार्व-आउट, सत्यापित VRAM पूल और DMA आँकड़ों की जाँच करें |
| `/gpu auto\|vram\|off` | सार्वभौमिक GPU मोड बदलें (`auto`: EFI Compute / VRAM+SIMD, `vram`: लाइव भौतिक GPU VRAM बर्स्ट-DMA स्ट्रीमिंग, `off`: CPU) |
| `/gpu bench` | लाइव भौतिक GPU VRAM PCIe DMA रीड/राइट बैंडविड्थ + Tiled Batch-4 GEMM बेंचमार्क चलाएँ |
| `/usb` / `/usb status` | `EFI_USB_IO_PROTOCOL` के माध्यम से सभी कनेक्टेड USB डिवाइस (`VID:PID`, USB 1.1/2.0/3.x, HID कीबोर्ड/माउस/टैबलेट, मास स्टोरेज, हब, ऑडियो) सूचीबद्ध करें |
| `/usb rescan` | सभी PCIe USB होस्ट कंट्रोलर (`xHCI`/`EHCI`/`OHCI`/`UHCI`) को पुनः कनेक्ट करें और रीबूट किए बिना नए प्लग किए गए FAT32 USB ड्राइव व HID डिवाइस को हॉट-माउंट करें |
| `/input` / `/input status` | कीबोर्ड (`InputEx`/Modifiers/LEDs/History/Tab), माउस/टच (`SimplePointer` + `AbsolutePointer`), COM1 VT100 RX और PS/2 `i8042` स्थिति की जाँच करें |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ring-0 `i8042` (`0x60`/`0x64`) PS/2 Scancode Set 1 कीबोर्ड और 3/4-बाइट Aux IntelliMouse हार्डवेयर फ़ॉलबैक नियंत्रित करें |
| `/input serial auto\|on\|off` | डायरेक्ट Ring-0 COM1 UART (`0x3F8`) UTF-8 / ANSI VT100 इनपुट नियंत्रित करें |
| `/input leds C N S` | `SimpleTextInputEx::SetState` के माध्यम से भौतिक कीबोर्ड CapsLock / NumLock / ScrollLock LEDs (`0` या `1`) सेट करें |
| `/time` | हार्डवेयर रियल-टाइम क्लॉक पढ़ें (`UEFI RuntimeServices::GetTime`) |
| `/gfx` / `/gfx modes` | सभी उपलब्ध UEFI GOP डिस्प्ले रिज़ॉल्यूशन और पिक्सेल फ़ॉर्मेट सूचीबद्ध करें |
| `/gfx mode N` | लाइव डिस्प्ले रिज़ॉल्यूशन को GOP मोड `#N` पर स्विच करें |
| `/gfx theme obsidian\|warm\|amber\|next` | UI थीम को लाइव बदलें (या HUD टूलबार में `[Theme]` पर क्लिक करें) |
| `/gfx scale 1\|2` | 1x / 2x HiDPI बिटमैप फ़ॉन्ट और HUD स्केलिंग टॉगल करें |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Intel HDA MMIO / PIT PC Speaker बेयर-मेटल ऑडियो नियंत्रित करें |
| `/models` / `/models rescan` | UEFI FAT32 वॉल्यूम पर पाए गए सभी `.gguf` और `.photon` मॉडल सूचीबद्ध करें (या हॉट-प्लग रीस्कैन करें) |
| `/load N` | मॉडल `#N` को बेयर-मेटल RAM में लोड करें (फ़ॉलिबल `BareSession::try_new` का उपयोग करता है) |
| `/kv f32\|q8` | KV-कैश प्रिसिजन बदलें (`f32` या 8-बिट `q8`) |
| `/temp F` / `/max N` | सैंपलिंग तापमान (`0.0` = ग्रीडी) और अधिकतम जनरेट किए जाने वाले टोकन सेट करें |
| `/smp on\|off` | `EFI_MP_SERVICES_PROTOCOL` के माध्यम से मल्टी-कोर SMP इन्फ़रेंस चालू/बंद करें |
| `/reset` | वार्तालाप का KV कैश साफ़ करें |
| `/bench` | बेयर-मेटल SIMD/मेमोरी माइक्रोबेंचमार्क चलाएँ |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | इन-मेमोरी RAMFS फ़ाइलों को प्रबंधित करें (`/save` पर स्थायी रूप से सहेजी जाती हैं) |
| `/eval EXPR` / `/run F` | Ring-0 माइक्रो-VM में NanoScript एक्सप्रेशन या RAMFS स्क्रिप्ट चलाएँ |
| `/agent <goal>` | Ring-0 व्याकरण FSM (`Ring0ToolGrammar`) और `[TOOL:...]` हार्डवेयर/RAMFS क्रियाओं के साथ ऑटोनॉमस मल्टी-स्टेप बेयर-मेटल ReAct LLM लूप चलाएँ |
| `/config` | सक्रिय कॉन्फ़िगरेशन प्रिंट करें (`INI` फ़ॉर्मेट और स्रोत) |
| `/save` | सेटिंग्स को ESP `\EFI\nanojsllm\config.ini` + UEFI NVRAM दोनों में सहेजें और RAMFS को `\EFI\nanojsllm\ramfs.pak` में सहेजें |
| `/reload` | ESP / NVRAM से सेटिंग्स पुनः लोड करें (`gfx_mode`, थीम, स्केल, ऑडियो और KV क्वांटाइज़ेशन लागू करता है) |
| `/factory-reset` | ESP कॉन्फ़िग + UEFI NVRAM साफ़ करें और हार्डवेयर-अनुकूलित डिफ़ॉल्ट पुनः लागू करें |
| `/hotload <path.efi>` | रीबूट किए बिना सीधे किसी अन्य `.efi` बाइनरी को चेनलोड करें |
| `/mascot` (या `/bird` / `/logo`) | बिल्ट-इन `32x32` 48-रंग ज़ीरो-अलॉक ब्लू बर्ड पिक्सेल-आर्ट शुभंकर स्प्लैश कार्ड दिखाएँ (ऊपरी-बाएँ HUD में क्लिक भी किया जा सकता है) |
| `/clear` / `/reboot` / `/shutdown` | स्क्रीन साफ़ करें, वॉर्म रीबूट करें, या `ResetSystem` के माध्यम से ACPI पावर ऑफ़ करें |

## स्थायी कॉन्फ़िगरेशन (`\EFI\nanojsllm\config.ini` और UEFI NVRAM)

`/save` चलाने पर FAT32 ESP पर मानव-संपादन योग्य `\EFI\nanojsllm\config.ini` और UEFI SPI फ़्लैश NVRAM (`GUID_NANOJSLLM_CONFIG`) में CRC32-सत्यापित बाइनरी रिकॉर्ड दोनों लिखे जाते हैं। आप बूट करने से पहले किसी अन्य OS से `\EFI\nanojsllm\config.ini` को पहले से संपादित भी कर सकते हैं:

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

## नोट्स और समस्या निवारण

- Secure Boot: अहस्ताक्षरित कस्टम `BOOTX64.EFI` बाइनरी के लिए UEFI सेटअप में Secure Boot को बंद करना आवश्यक है (या अपनी स्वयं की MOK / db कुंजी से स्व-हस्ताक्षरित करें)।
- दोहरा आउटपुट: GOP फ़्रेमबफ़र वाली मशीनों पर आउटपुट एक साथ स्क्रीन पर (HUD RAM/KV बार के साथ) और हेडलेस डीबगिंग के लिए COM1 सीरियल (`0x3F8`, 115200 8N1) पर रेंडर होता है।
- बड़े मॉडल और RAM: सुनिश्चित करें कि आपकी मशीन या VM में मॉडल फ़ाइल और KV कैश दोनों के लिए पर्याप्त RAM उपलब्ध है। यदि किसी मॉडल का KV आवंटन विफल होता है, तो लोड करने से पहले `/kv q8` पर स्विच करें।
- FAT32 4 GiB फ़ाइल सीमा: FAT32 ESP पर अलग-अलग फ़ाइलें सख्ती से `4 GiB - 1` (`4,294,967,295` बाइट्स) से कम होनी चाहिए; बड़े मॉडल मल्टी-शार्ड GGUF फ़ाइलों (`-00001-of-0000N.gguf`) के माध्यम से इस सीमा को सहजता से पार करते हैं।
