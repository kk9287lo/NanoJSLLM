# NanoJSLLM-UEFI（Zero-OS 自己適応型ベアメタル AI コンピュータ）

言語: [English](../../uefi/README.md) | 日本語 | [简体中文](README.zh-CN.md) | [繁體中文](README.zh-TW.md) | [한국어](README.ko.md) | [Español](README.es.md) | [Français](README.fr.md) | [Deutsch](README.de.md) | [Italiano](README.it.md) | [Português](README.pt.md) | [Русский](README.ru.md) | [العربية](README.ar.md) | [हिन्दी](README.hi.md) | [Bahasa Indonesia](README.id.md) | [Tiếng Việt](README.vi.md) | [ไทย](README.th.md) | [Türkçe](README.tr.md) | [Nederlands](README.nl.md) | [Polski](README.pl.md) | [Українська](README.uk.md) | [Svenska](README.sv.md) | [Dansk](README.da.md) | [Suomi](README.fi.md) | [Norsk](README.nb.md) | [Čeština](README.cs.md) | [Ελληνικά](README.el.md) | [עברית](README.he.md) | [فارسی](README.fa.md) | [Română](README.ro.md) | [Magyar](README.hu.md)

NanoJSLLM-UEFI `v2.0.0`（`uefi/`）は、独立した `#![no_std]` `#![no_main]` 外部クレートゼロの純 Rust 製 UEFI PE32+ アプリケーション（`BOOTX64.EFI`、Linux `x86_64-unknown-uefi` 版 `700 KB` / Windows PE32+ 版 `901 KB`、`Subsystem=10 EFI_APPLICATION`、OS DLL インポート 0）です。あらゆる x86_64 UEFI PC または仮想マシンを、Linux ゼロ、Windows ゼロ、libc ゼロ、Chrome ゼロ、Node.js ゼロで即座にローカル AI コンピュータへと変えます。`21` 種類のベアメタル `#![no_std]` 量子化 dtype パリティ（`F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、汎用 `NVFP4` `.scale`/`.input_scale` に加え、新たに `Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43、`FQ4_G256` dtype 44 を AVX2/F16C および境界防御済み・`d == 0.0` NaN セーフのスカラーカーネルで実装）、`#![no_std]` `"llama4"`/`"joyai-llm"`/`"llama3"` BPE 事前トークン化（`\p{N}{1,3}` 3 桁数値分割、`ignore_merges`、`<0xXX>` バイトフォールバック）＋Muse-Glimmer ATEM チャットフォーマット＋SWA／レイヤ別 RoPE（`freq_base_swa`、`no_rope_layer_interval`、`embd_norm`、`attn_gate`、`post_norm_eps`）、`M=8` タイル化 Q8xQ8 Batched GEMM プリフィル、Ring-0 文法 FSM（`Ring0ToolGrammar`）を備えたマルチステップ ReAct `/agent` ループ、FAT32 の 4 GiB 制限を突破するマルチシャード GGUF（`-00001-of-0000N.gguf`）、外部 CJK フォントの遅延読み込み（`\EFI\nanojsllm\font.bin`）、Intel Gen9-Xe Ring-0 バッチ計算に加え、あらゆる GPU ベンダー（NVIDIA、AMD、Intel、VirtIO-GPU、QEMU/Bochs、RedHat QXL、VMware SVGA、VirtualBox VMSVGA、Hyper-V、ASPEED、Matrox、Moore Threads、Qualcomm、ARM、Apple、および任意の PCIe `0x03`/`0x12` GPU・アクセラレータ）に対応する汎用ベアメタル PCIe GPU/HID/USB/PS2/Audio/GFX ドライバとしてキーボード（`SimpleTextInputEx` + `SimpleTextInput` + COM1 VT100 + PS/2 `i8042`）・マウス＆タッチパネル（`SimplePointer` + `AbsolutePointer` + PS/2 IntelliMouse）・USB（`EFI_USB_IO_PROTOCOL` 全デバイス列挙＋起動後 USB ホットプラグ再認識）を統合内蔵しています。

## クイックスタート: 3 通りの起動方法

### 1. USB フラッシュドライブから x86_64 実機 PC で起動

要件: UEFI ファームウェア（UEFI 2.x 以上）搭載の 64 ビット x86_64 PC、BIOS/UEFI 設定でセキュアブートを無効化済みであること。

方法 A — シンプルな FAT32 ファイルコピー（最も簡単、既存の FAT32 USB メモリで使用可能）:
1. USB フラッシュドライブを `FAT32` でフォーマットします。
2. ビルド済み EFI バイナリを次の正確なパスにコピーします:
   `\EFI\BOOT\BOOTX64.EFI`（元ファイル: `dist/uefi/EFI/BOOT/BOOTX64.EFI`）。
3. USB ドライブのルートに `\models\` フォルダを作成し、任意の `.gguf`（単一ファイル、または 4 GiB 超モデル向けのマルチシャード `-00001-of-0000N.gguf`）または `.photon` モデルファイルを配置します。
4. 任意: デフォルト設定を指定する場合は `\EFI\nanojsllm\config.ini` をコピーまたは編集し、日本語／CJK 表示用の外部フォントを `\EFI\nanojsllm\font.bin` に配置して遅延読み込みを有効化できます。
5. PC を再起動し、UEFI ブートメニュー（`F12` / `F8` / `Esc` / `Del`）を開いて USB ドライブを選択します。

方法 B — ディスクイメージの直接書き込み（`dist/uefi/nanojsllm-uefi.img`、検証済み `34.04 MB` GPT+FAT32 ESP イメージ）:
- Windows: Rufus（DD イメージモード）または balenaEtcher を使用し、`dist/uefi/nanojsllm-uefi.img` を USB メモリへ直接書き込みます。
- Linux / macOS:
  ```bash
  sudo dd if=dist/uefi/nanojsllm-uefi.img of=/dev/sdX bs=4M status=progress conv=fsync
  ```
- 注意: 直接書き込みは対象 USB ドライブの内容を完全に消去します。書き込み先のデバイスパスを必ず再確認してください。

### 2. QEMU + OVMF 仮想マシン（Windows / Linux / macOS）

AVX2+FMA+F16C および SMP を有効にした実際の OVMF UEFI ファームウェア上で、ビルド済み GPT+FAT32 ESP イメージ（`dist/uefi/nanojsllm-uefi.img`）を起動します:

```bash
# Linux（Debian / Ubuntu: sudo apt install qemu-system-x86 ovmf）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img \
  -serial stdio

# ヘッドレス／シリアル専用モード（GUI ウィンドウ不要）
qemu-system-x86_64 \
  -machine q35 -cpu max -smp 2 -m 2048 -nographic \
  -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive format=raw,file=dist/uefi/nanojsllm-uefi.img
```

### 3. Docker ワンコマンド実機 UEFI テスト（ホスト環境構築不要）

```bash
docker run --rm -it -v "$(pwd)/dist/uefi:/uefi:ro" debian:bookworm-slim bash -c '
  apt-get update -qq && apt-get install -y -qq qemu-system-x86 ovmf >/dev/null &&
  cp /uefi/nanojsllm-uefi.img /tmp/disk.img &&
  qemu-system-x86_64 -machine q35 -cpu max -smp 2 -m 1024 -nographic \
    -drive if=pflash,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
    -drive format=raw,file=/tmp/disk.img
'
```

## 独自モデルのビルド＆バンドル（100% Zero-Node 純 Rust）

`nanojsllm-shell --build-uefi` を使用すると、`x86_64-unknown-uefi` 向けに `BOOTX64.EFI`（Linux `700 KB` / Windows PE32+ `901 KB`）をコンパイルし、PE32+ ヘッダ（OS インポート 0、有効な `.reloc`）を検証したうえで、検証済み Protective MBR + プライマリ／バックアップ GPT + FAT32 ESP イメージ（`nanojsllm-uefi.img`、`34.04 MB`）を生成し、CRC32・FAT1==FAT2・LFN・SHA-256 ダイジェストをストリーミング検証します:

```bash
# 1. UEFI 向け Rust ターゲットを初回のみインストール（rustup が必要）
rustup target add x86_64-unknown-uefi

# 2. BOOTX64.EFI + 起動可能な GPT/FAT32 ESP イメージをビルド（既定では model/js-nano.q4_0.gguf が存在すれば同梱）
./nanojsllm-shell --build-uefi

# 3. 任意のカスタム GGUF / PHOTON モデルを指定して dist/uefi/nanojsllm-uefi.img に同梱
./nanojsllm-shell --build-uefi path/to/my-model.gguf

# 4. BOOTX64.EFI を再コンパイルせず ESP イメージのみ再パック（1 秒未満）
./nanojsllm-shell --build-uefi --skip-compile path/to/my-model.gguf

# 5. Win32 GUI アプリ内からは、アドレスバーに以下を入力するだけです:
#    nano://uefi
```

検証済み `#![no_std]` ユニットテストスイート（ベアメタル UEFI ユニットテスト `13` 件、Windows および Linux の `rustc 1.100.1` で `RUSTFLAGS="-D warnings"` 警告 `0` 件）を実行します。数値演算、`21` dtype 量子化パリティ（`F32`、`F16`、`BF16`、`Q8_0`、`Q4_0`、`Q4_1`、`Q5_0`、`Q5_1`、`Q2_K`、`Q3_K`、`Q4_K`、`Q5_K`、`Q6_K`、`IQ4_NL`、`IQ4_XS`、`MXFP4`、`NVFP4` `.scale`、`Q1_0` dtype 41、`Q2_0` dtype 42、`F8_E4M3` dtype 43、`FQ4_G256` dtype 44 の境界防御済み・`d == 0.0` NaN セーフ AVX2/F16C + スカラーカーネル）、`M=8` タイル化 Q8xQ8 Batched GEMM プリフィル、2 行マイクロカーネル、FlashAttention-2、Muse-Glimmer ATEM / `"llama4"` BPE / `freq_base_swa` RoPE パリティ、自己適応型 DeviceHub/GFX/Audio/PCIe GPU/HID/USB/PS2 ドライバ＋Intel Gen9-Xe Ring-0 バッチ計算、NVRAM/RAMFS、実 GGUF 推論、および 3 層 Golden Logits パリティ（`js_vs_uefi=4.53e-6`、`rust_vs_uefi=2.90e-6`）を検証します:

```bash
cargo test --manifest-path uefi/Cargo.toml
```

## インタラクティブ Ring-0 コンソール＆スラッシュコマンド

起動後、NanoJSLLM-UEFI は自動的に Ring-0 の AVX2+FMA+F16C（`CR0`/`CR4`/`XCR0`）を解放し、SMP コア（`EFI_MP_SERVICES_PROTOCOL`）を初期化、PCIe/GOP/Audio/Pointer ハードウェアを探索し、`\EFI\nanojsllm\config.ini` と UEFI NVRAM を読み込み、`\EFI\nanojsllm\ramfs.pak` を復元したうえで、`\models\` 内の先頭モデル（または保存済みの `default_model`）を自動読み込みします。

`nano-uefi> ` プロンプトに直接メッセージを入力してチャットするか、組み込みの Ring-0 コマンドを使用します:

| コマンド | 説明 |
| --- | --- |
| `/help` | すべての Ring-0 コマンドを表示 |
| `/sys` | CPU、Ring-0 AVX2/FMA/F16C の状態、SMP コア、RAM、GOP、Audio、設定ソースを表示 |
| `/devices`（または `/pci`） | PCIe ツリー全体（全ベンダー GPU アーキテクチャ、NVMe、AHCI、HDA、USB、NIC/MAC、VirtIO）とポインタを列挙 |
| `/gpu` / `/gpu status` | 検出された全 GPU、PCIe Gen/レーン幅、6-BAR ACPI サイズ、ReBAR、GOP 除外領域、検証済み VRAM プール、DMA 統計を表示 |
| `/gpu auto\|vram\|off` | 汎用 GPU モードを切り替え（`auto`: EFI Compute / VRAM+SIMD、`vram`: 実 GPU VRAM バースト DMA ストリーミング、`off`: CPU） |
| `/gpu bench` | 実 GPU VRAM PCIe DMA 書込/読込帯域＋Tiled Batch-4 GEMM ベンチマークを実行 |
| `/usb` / `/usb status` | `EFI_USB_IO_PROTOCOL` で接続中の全 USB デバイス（`VID:PID`・USB 世代・HID キーボード/マウス/タブレット・USB メモリ・ハブ・Audio）を列挙 |
| `/usb rescan` | 全 PCIe USB ホストコントローラ（`xHCI`/`EHCI`/`OHCI`/`UHCI`）を再接続し、起動後に挿した FAT32 USB メモリや USB マウス/キーボードを再起動なしで認識 |
| `/input` / `/input status` | キーボード（`InputEx`/修飾キー/LED/履歴/Tab 補完）・マウス＆タッチ（`SimplePointer` + `AbsolutePointer`）・COM1 VT100・PS/2 `i8042` 状態を表示 |
| `/input ps2 auto\|direct\|off\|init-mouse` | Ring-0 `i8042`（`0x60`/`0x64`）PS/2 Scancode Set 1 キーボード＆3/4 バイト IntelliMouse 直接フォールバックを制御 |
| `/input serial auto\|on\|off` | Ring-0 COM1 UART（`0x3F8`）UTF-8 / ANSI VT100 直接受信を制御 |
| `/input leds C N S` | `SimpleTextInputEx::SetState` で物理キーボードの CapsLock / NumLock / ScrollLock LED（`0` または `1`）を制御 |
| `/time` | ハードウェアリアルタイムクロック（`UEFI RuntimeServices::GetTime`）を読み取り |
| `/gfx` / `/gfx modes` | 利用可能なすべての UEFI GOP 表示解像度とピクセル形式を一覧表示 |
| `/gfx mode N` | 表示解像度を GOP モード `#N` へライブ切り替え |
| `/gfx theme obsidian\|warm\|amber\|next` | UI テーマをライブ切り替え（HUD ツールバーの `[Theme]` クリックでも切替可） |
| `/gfx scale 1\|2` | 1x / 2x HiDPI ビットマップフォントと HUD スケーリングを切り替え |
| `/audio status\|test\|chime\|mute\|unmute\|vol 0..100` | Intel HDA MMIO / PIT PC スピーカーのベアメタル音声を制御 |
| `/models` / `/models rescan` | UEFI FAT32 ボリューム全体の `.gguf` / `.photon` モデル一覧表示（またはホットプラグ再スキャン） |
| `/load N` | モデル `#N` をベアメタル RAM へ読み込み（失敗許容の `BareSession::try_new` を使用） |
| `/kv f32\|q8` | KV キャッシュ精度を切り替え（`f32` または 8 ビット `q8`） |
| `/temp F` / `/max N` | サンプリング温度（`0.0` = 貪欲法）と最大生成トークン数を設定 |
| `/smp on\|off` | `EFI_MP_SERVICES_PROTOCOL` によるマルチコア SMP 推論を切り替え |
| `/reset` | 会話の KV キャッシュを消去 |
| `/bench` | ベアメタル SIMD / メモリマイクロベンチマークを実行 |
| `/ls` / `/cat F` / `/write F TXT` / `/rm F` | メモリ内 RAMFS ファイルを管理（`/save` で永続化） |
| `/eval EXPR` / `/run F` | Ring-0 マイクロ VM で NanoScript 式または RAMFS スクリプトを実行 |
| `/agent <goal>` | Ring-0 文法 FSM（`Ring0ToolGrammar`）と `[TOOL:...]` ハードウェア／RAMFS アクション付きの自律型マルチステップ ReAct ベアメタル LLM ループを実行 |
| `/config` | 有効な設定（`INI` 形式と読み込み元）を出力 |
| `/save` | 設定を ESP の `\EFI\nanojsllm\config.ini` と UEFI NVRAM の両方へ永続化し、RAMFS を `\EFI\nanojsllm\ramfs.pak` へ保存 |
| `/reload` | ESP / NVRAM から設定を再読み込み（`gfx_mode`、テーマ、スケール、オーディオ、KV 量子化を適用） |
| `/factory-reset` | ESP 設定と UEFI NVRAM を消去し、ハードウェア適応済みの既定値を再適用 |
| `/hotload <path.efi>` | 再起動せずに別の `.efi` バイナリを直接チェーンロード |
| `/mascot`（または `/bird` / `/logo`） | 内蔵 `32x32` 48色ゼロアロケーション青い鳥ドット絵マスコットのカードを表示（HUD 左上アイコンのクリックでも起動） |
| `/clear` / `/reboot` / `/shutdown` | 画面消去、ウォーム再起動、または `ResetSystem` による ACPI シャットダウン |

## 永続設定（`\EFI\nanojsllm\config.ini` および UEFI NVRAM）

`/save` を実行すると、FAT32 ESP 上の人間が編集可能な `\EFI\nanojsllm\config.ini` と、UEFI SPI Flash NVRAM 上の CRC32 検証済みバイナリレコード（`GUID_NANOJSLLM_CONFIG`）の両方へ書き込まれます。起動前に別の OS から `\EFI\nanojsllm\config.ini` を事前編集することも可能です:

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

## 注意事項とトラブルシューティング

- セキュアブート: 未署名のカスタム `BOOTX64.EFI` バイナリを起動するには、UEFI 設定でセキュアブートを無効化する必要があります（または独自の MOK / db キーで自己署名してください）。
- デュアル出力: GOP フレームバッファを備えたマシンでは、出力は画面（HUD の RAM/KV バー付き）と COM1 シリアル（`0x3F8`、115200 8N1）へ同時に描画されるため、ヘッドレスデバッグにも対応します。
- 大規模モデルと RAM: マシンまたは仮想マシンに、モデルファイルと KV キャッシュを収容できる十分な RAM があることを確認してください。モデルの KV 確保に失敗する場合は、読み込み前に `/kv q8` へ切り替えてください。
- FAT32 の 4 GiB ファイル制限: FAT32 ESP 上の個別ファイルは厳密に `4 GiB - 1`（`4,294,967,295` バイト）未満である必要がありますが、より大きなモデルもマルチシャード GGUF ファイル（`-00001-of-0000N.gguf`）によりシームレスに対応します。
