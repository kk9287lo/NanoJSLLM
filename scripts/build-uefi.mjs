#!/usr/bin/env node
/**
 * Zero-dependency Pure-Rust UEFI Bare-Metal Builder & GPT/FAT32 ESP Disk Image Generator.
 *
 * Produces:
 *   1. dist/uefi/EFI/BOOT/BOOTX64.EFI  (100% OS-less PE32+ EFI_APPLICATION, 0 DLL imports)
 *   2. dist/uefi/nanojsllm-uefi.img    (Bootable GPT + FAT32 EFI System Partition image
 *                                       containing \EFI\BOOT\BOOTX64.EFI, \EFI\nanojsllm\config.ini,
 *                                       \models\<model>, and \README.TXT)
 *
 * Usage:
 *   node scripts/build-uefi.mjs [--model path/to/model.gguf] [--out dist/uefi/nanojsllm-uefi.img] [--skip-compile]
 */

import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '..');
const UEFI_DIR = path.join(ROOT, 'uefi');
const DIST_UEFI = path.join(ROOT, 'dist', 'uefi');
const DEFAULT_EFI = path.join(DIST_UEFI, 'EFI', 'BOOT', 'BOOTX64.EFI');
const DEFAULT_IMG = path.join(DIST_UEFI, 'nanojsllm-uefi.img');
const DEFAULT_MODEL = path.join(ROOT, 'model', 'js-nano.q4_0.gguf');

// ── IEEE CRC32 for GPT headers & partition arrays ──
const CRC32_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  CRC32_TABLE[i] = c >>> 0;
}
function crc32(buf, start = 0, len = buf.length - start) {
  let c = 0xFFFFFFFF;
  for (let i = start; i < start + len; i++) {
    c = CRC32_TABLE[(c ^ buf[i]) & 0xFF] ^ (c >>> 8);
  }
  return (c ^ 0xFFFFFFFF) >>> 0;
}

function sha256Buf(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function sha256File(filePath) {
  const hash = crypto.createHash('sha256');
  const fd = fs.openSync(filePath, 'r');
  try {
    const chunk = Buffer.allocUnsafe(8 * 1024 * 1024);
    let pos = 0;
    while (true) {
      const n = fs.readSync(fd, chunk, 0, chunk.length, pos);
      if (n <= 0) break;
      hash.update(chunk.subarray(0, n));
      pos += n;
    }
  } finally {
    fs.closeSync(fd);
  }
  return hash.digest('hex');
}

function writeFullSync(fd, buf, offset) {
  let done = 0;
  while (done < buf.length) {
    const n = fs.writeSync(fd, buf, done, buf.length - done, offset + done);
    if (n <= 0) throw new Error(`Short write at offset ${offset + done}`);
    done += n;
  }
}

function readFullSync(fd, buf, offset, len = buf.length) {
  let done = 0;
  while (done < len) {
    const n = fs.readSync(fd, buf, done, len - done, offset + done);
    if (n <= 0) throw new Error(`Unexpected EOF reading offset ${offset + done}`);
    done += n;
  }
}

function resolveWinPeLinker(sysroot) {
  // Prefer lld-link on PATH; fall back to rustc's bundled rust-lld -flavor link
  try {
    execFileSync('lld-link', ['--version'], { stdio: 'ignore' });
    return { bin: 'lld-link', prefix: [] };
  } catch (_) {}
  const rustLld = path.join(sysroot, 'lib', 'rustlib', 'x86_64-pc-windows-gnu', 'bin', 'rust-lld.exe');
  if (fs.existsSync(rustLld)) {
    return { bin: rustLld, prefix: ['-flavor', 'link'] };
  }
  const rustLldMsvc = path.join(sysroot, 'lib', 'rustlib', 'x86_64-pc-windows-msvc', 'bin', 'rust-lld.exe');
  if (fs.existsSync(rustLldMsvc)) {
    return { bin: rustLldMsvc, prefix: ['-flavor', 'link'] };
  }
  throw new Error('Neither lld-link nor rust-lld was found. Install LLVM lld or add x86_64-unknown-uefi via rustup.');
}

// ── Step 1: Compile BOOTX64.EFI (works with OR without rustup x86_64-unknown-uefi!) ──
export function compileBootX64Efi(outEfiPath = DEFAULT_EFI) {
  fs.mkdirSync(path.dirname(outEfiPath), { recursive: true });
  const sysroot = execFileSync('rustc', ['--print', 'sysroot'], { encoding: 'utf8' }).trim();
  const uefiTargetDir = path.join(sysroot, 'lib', 'rustlib', 'x86_64-unknown-uefi');

  if (fs.existsSync(uefiTargetDir)) {
    execFileSync(
      'cargo',
      [
        'build',
        '--release',
        '--manifest-path',
        path.join(UEFI_DIR, 'Cargo.toml'),
        '--target',
        'x86_64-unknown-uefi',
        '--features',
        'uefi-entry',
      ],
      { stdio: 'inherit' }
    );
    const built = path.join(UEFI_DIR, 'target', 'x86_64-unknown-uefi', 'release', 'nanojsllm-uefi.efi');
    fs.copyFileSync(built, outEfiPath);
    return outEfiPath;
  }

  // Zero-rustup direct rustc + lld-link pipeline relies on Win64 COFF ABI (Windows x64 only!)
  if (process.platform !== 'win32' || process.arch !== 'x64') {
    throw new Error(
      `UEFI target x86_64-unknown-uefi is not installed in ${sysroot}. Run: rustup target add x86_64-unknown-uefi`
    );
  }

  const buildDir = path.join(UEFI_DIR, 'target', 'uefi-direct');
  fs.mkdirSync(buildDir, { recursive: true });
  const libRlib = path.join(buildDir, 'libnanojsllm_uefi.rlib');
  const mainLib = path.join(buildDir, 'libnanojsllm_uefi_main.a');

  execFileSync(
    'rustc',
    [
      '--edition', '2024',
      '--crate-name', 'nanojsllm_uefi',
      '--crate-type', 'rlib',
      '--cfg', 'feature="uefi-entry"',
      '-C', 'opt-level=3',
      '-C', 'panic=abort',
      '-C', 'relocation-model=pic',
      '-C', 'codegen-units=1',
      path.join(UEFI_DIR, 'src', 'lib.rs'),
      '-o', libRlib,
    ],
    { stdio: 'inherit' }
  );

  execFileSync(
    'rustc',
    [
      '--edition', '2024',
      '--crate-name', 'nanojsllm_uefi_bin',
      '--crate-type', 'staticlib',
      '--cfg', 'feature="uefi-entry"',
      '-C', 'opt-level=3',
      '-C', 'panic=abort',
      '-C', 'relocation-model=pic',
      '-C', 'codegen-units=1',
      '--extern', `nanojsllm_uefi=${libRlib}`,
      path.join(UEFI_DIR, 'src', 'main.rs'),
      '-o', mainLib,
    ],
    { stdio: 'inherit' }
  );

  const linker = resolveWinPeLinker(sysroot);
  execFileSync(
    linker.bin,
    [
      ...linker.prefix,
      '/subsystem:efi_application',
      '/entry:efi_main',
      '/nodefaultlib',
      '/machine:x64',
      '/opt:ref',
      '/opt:icf',
      `/out:${outEfiPath}`,
      mainLib,
    ],
    { stdio: 'inherit' }
  );
  return outEfiPath;
}

// ── Step 2: Strict PE32+ UEFI Application Binary Verifier ──
export function verifyPe32PlusEfi(efiPath) {
  const b = fs.readFileSync(efiPath);
  if (b.length < 512 || b[0] !== 0x4D || b[1] !== 0x5A) {
    throw new Error(`Invalid DOS MZ header in ${efiPath}`);
  }
  const peOff = b.readUInt32LE(0x3C);
  if (peOff + 24 > b.length || b.toString('ascii', peOff, peOff + 4) !== 'PE\0\0') {
    throw new Error(`Invalid PE signature at 0x${peOff.toString(16)}`);
  }
  const machine = b.readUInt16LE(peOff + 4);
  const numSections = b.readUInt16LE(peOff + 6);
  const optSize = b.readUInt16LE(peOff + 20);
  const characteristics = b.readUInt16LE(peOff + 22);
  const optOff = peOff + 24;
  if (optSize < 160 || optOff + optSize > b.length) {
    throw new Error(`Invalid PE32+ optional header size ${optSize}`);
  }
  const optMagic = b.readUInt16LE(optOff);
  const entryRva = b.readUInt32LE(optOff + 16);
  const subsystem = b.readUInt16LE(optOff + 68);
  const numDataDirs = b.readUInt32LE(optOff + 108);
  if (numDataDirs < 6) {
    throw new Error(`PE32+ NumberOfRvaAndSizes ${numDataDirs} < 6`);
  }
  const importRva = b.readUInt32LE(optOff + 112 + 8);
  const importSz = b.readUInt32LE(optOff + 112 + 12);
  const relocRva = b.readUInt32LE(optOff + 112 + 40);
  const relocSz = b.readUInt32LE(optOff + 112 + 44);

  if (machine !== 0x8664) throw new Error(`Expected AMD64 (0x8664), got 0x${machine.toString(16)}`);
  if (numSections === 0) throw new Error('PE32+ has 0 sections');
  if ((characteristics & 0x0001) !== 0) throw new Error('IMAGE_FILE_RELOCS_STRIPPED must not be set on UEFI binary');
  if (optMagic !== 0x020B) throw new Error(`Expected PE32+ (0x020B), got 0x${optMagic.toString(16)}`);
  if (subsystem !== 10) throw new Error(`Expected EFI_APPLICATION (10), got ${subsystem}`);
  if (entryRva === 0) throw new Error('EntryPoint RVA is 0');
  if (importRva !== 0 || importSz !== 0) {
    throw new Error(`UEFI binary must have 0 OS DLL imports, got RVA=${importRva} size=${importSz}`);
  }
  if (relocRva === 0 || relocSz === 0) {
    throw new Error('UEFI binary missing .reloc base relocation table');
  }
  return {
    size: b.length,
    sha256: sha256Buf(b),
    machine,
    optMagic,
    subsystem,
    numSections,
    entryRva,
    importSz,
    relocSz,
  };
}

// ── Step 3: Zero-Dependency Standards-Compliant GPT + FAT32 ESP Disk Image Builder ──

function makeShortName83(name, disambig = 1) {
  if (name.length === 0 || name.length > 255) {
    throw new Error(`Invalid FAT32 filename length (${name.length}): ${name}`);
  }
  const upper = name.toUpperCase();
  const dot = upper.lastIndexOf('.');
  let base = dot >= 0 ? upper.slice(0, dot) : upper;
  let ext = dot >= 0 ? upper.slice(dot + 1) : '';
  const clean = (s) => s.replace(/[^A-Z0-9$%'\-_@~`!(){}^#&]/g, '_');
  base = clean(base);
  ext = clean(ext).slice(0, 3);
  const needsLfn =
    base.length === 0 ||
    name !== upper ||
    base.length > 8 ||
    (dot >= 0 && upper.slice(dot + 1).length > 3) ||
    upper.indexOf('.') !== dot ||
    /[^A-Z0-9._-]/.test(upper);
  if (base.length === 0 || base.length > 8 || needsLfn) {
    const tag = `~${disambig}`;
    const stem = base.slice(0, Math.max(1, 8 - tag.length)) || 'FILE';
    base = (stem + tag).slice(0, 8);
  }
  const out = Buffer.alloc(11, 0x20);
  out.write(base.slice(0, 8), 0, 'ascii');
  out.write(ext.slice(0, 3), 8, 'ascii');
  return { short11: out, needsLfn };
}

function lfnChecksum(short11) {
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    sum = (((sum & 1) ? 0x80 : 0) + (sum >>> 1) + short11[i]) & 0xFF;
  }
  return sum;
}

function encodeDirEntry(name, attr, firstCluster, fileSize, disambig = 1) {
  const { short11, needsLfn } = makeShortName83(name, disambig);
  const chunks = [];
  if (needsLfn) {
    const chk = lfnChecksum(short11);
    const u16 = [];
    for (let i = 0; i < name.length; i++) u16.push(name.charCodeAt(i));
    if (u16.length % 13 !== 0) {
      u16.push(0x0000);
      while (u16.length % 13 !== 0) u16.push(0xFFFF);
    }
    const nEnt = Math.max(1, u16.length / 13);
    for (let seq = nEnt; seq >= 1; seq--) {
      const e = Buffer.alloc(32, 0);
      e[0] = seq | (seq === nEnt ? 0x40 : 0);
      e[11] = 0x0F; // ATTR_LONG_NAME
      e[12] = 0;
      e[13] = chk;
      const base = (seq - 1) * 13;
      const offsets = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
      for (let k = 0; k < 13; k++) {
        e.writeUInt16LE(u16[base + k] ?? 0xFFFF, offsets[k]);
      }
      chunks.push(e);
    }
  }
  const s = Buffer.alloc(32, 0);
  short11.copy(s, 0);
  s[11] = attr;
  s.writeUInt16LE((firstCluster >>> 16) & 0xFFFF, 20);
  s.writeUInt16LE(firstCluster & 0xFFFF, 26);
  s.writeUInt32LE(fileSize >>> 0, 28);
  chunks.push(s);
  return Buffer.concat(chunks);
}

function makeDotEntries(selfCluster, parentCluster) {
  const b = Buffer.alloc(64, 0);
  b.write('.          ', 0, 'ascii');
  b[11] = 0x10;
  b.writeUInt16LE((selfCluster >>> 16) & 0xFFFF, 20);
  b.writeUInt16LE(selfCluster & 0xFFFF, 26);
  b.write('..         ', 32, 'ascii');
  b[43] = 0x10;
  b.writeUInt16LE((parentCluster >>> 16) & 0xFFFF, 52);
  b.writeUInt16LE(parentCluster & 0xFFFF, 58);
  return b;
}

/**
 * Pack BOOTX64.EFI + optional model file(s) (streaming up to 4 GiB - 1 each!)
 * into a standards-compliant GPT + FAT32 ESP image.
 */
export function buildBootableEspImage({ efiPath = DEFAULT_EFI, modelPaths = [DEFAULT_MODEL], outImgPath = DEFAULT_IMG }) {
  const efiBytes = fs.readFileSync(efiPath);
  const models = [];
  const FAT32_MAX_FILE = 0xFFFFFFFE;
  for (const mp of modelPaths) {
    if (!mp) continue;
    if (!fs.existsSync(mp)) {
      throw new Error(`Model file not found: ${mp}`);
    }
    const st = fs.statSync(mp);
    if (st.size > FAT32_MAX_FILE) {
      throw new Error(
        `Model ${path.basename(mp)} (${(st.size / 1073741824).toFixed(2)} GB) exceeds FAT32 4 GiB single-file limit; use split GGUF shards.`
      );
    }
    models.push({
      name: path.basename(mp),
      path: mp,
      size: st.size,
      sha256: sha256File(mp),
    });
  }

  const readmeBytes = Buffer.from(
    [
      'NanoJSLLM-UEFI v2.0.0 - Self-Adapting Zero-OS Bare-Metal AI Computer',
      '====================================================================',
      'No Linux, No Windows, No Drivers, No External Dependencies.',
      '',
      'Files on this EFI System Partition:',
      '  \\EFI\\BOOT\\BOOTX64.EFI        Bootable x86_64 UEFI AI OS',
      '  \\EFI\\nanojsllm\\config.ini    Persistent auto-adapting settings (editable!)',
      ...models.map((m) => `  \\models\\${m.name}  (${(m.size / 1048576).toFixed(2)} MB)`),
      '',
      'How to boot:',
      '  1. Bare-metal PC: Write this image to a USB flash drive (or copy EFI/ and models/',
      '     folders to any FAT32 USB stick) and boot in UEFI mode (disable Secure Boot).',
      '  2. QEMU + OVMF:',
      '     qemu-system-x86_64 -m 4G -cpu host -smp 4 -bios OVMF.fd -drive format=raw,file=nanojsllm-uefi.img',
      '',
      'In-OS Commands: /help /sys /devices /gfx /audio /config /save /models /load /bench /agent /hotload /reboot',
      '',
    ].join('\r\n'),
    'ascii'
  );

  const defaultIniBytes = Buffer.from(
    [
      '# NanoJSLLM-UEFI v2.0.0 Persistent Configuration',
      '# Edit on any PC or run /save inside NanoJSLLM-UEFI.',
      `default_model=${models.length > 0 ? `models\\${models[0].name}` : ''}`,
      'kv_quant=f32',
      'ctx_limit=0',
      'max_tokens=128',
      'temp=0.000',
      'top_k=40',
      'top_p=0.900',
      'repeat_penalty=1.050',
      'gfx_mode=auto',
      'theme=obsidian',
      'ui_scale=0',
      'audio_mode=auto',
      'audio_volume=70',
      'boot_chime=1',
      'smp_enabled=1',
      'system_prompt=',
      '',
    ].join('\n'),
    'ascii'
  );

  const BPS = 512;
  const payloadBytes =
    efiBytes.length +
    readmeBytes.length +
    defaultIniBytes.length +
    models.reduce((a, m) => a + m.size, 0) +
    4 * 1024 * 1024;
  const SPC = payloadBytes <= 32 * 1024 * 1024 ? 1 : payloadBytes <= 256 * 1024 * 1024 ? 8 : 64;
  const CLUSTER_BYTES = BPS * SPC;

  // Estimate multi-cluster directory bytes up front so even 100+ long-named models fit seamlessly
  const estModelsDirBytes = 64 + models.reduce((a, m) => a + encodeDirEntry(m.name, 0x20, 0, m.size, 1).length, 0);
  const modelsDirClusters = Math.max(1, Math.ceil(estModelsDirBytes / CLUSTER_BYTES));
  const minDataClusters = 66560; // FAT32 requires >= 65,525 clusters
  const dataClusters = Math.max(
    minDataClusters,
    Math.ceil(payloadBytes / CLUSTER_BYTES) + modelsDirClusters + models.length + 512
  );

  const reservedSectors = 32;
  const numFats = 2;
  const fatSectors = Math.ceil(((dataClusters + 2) * 4) / BPS);
  const partSectors = reservedSectors + numFats * fatSectors + dataClusters * SPC;

  const partStartLba = 2048;
  const partEndLba = partStartLba + partSectors - 1;
  const totalSectors = partEndLba + 1 + 34;

  const fat = new Uint32Array(dataClusters + 2);
  fat[0] = 0x0FFFFFF8;
  fat[1] = 0x0FFFFFFF;
  let nextCluster = 2;

  const allocChain = (nClusters) => {
    if (nClusters === 0) return 0;
    if (nextCluster + nClusters > dataClusters + 2) {
      throw new Error(`FAT32 cluster pool exhausted (${nextCluster + nClusters} > ${dataClusters + 2})`);
    }
    const start = nextCluster;
    for (let i = 0; i < nClusters; i++) {
      fat[start + i] = i + 1 < nClusters ? start + i + 1 : 0x0FFFFFFF;
    }
    nextCluster += nClusters;
    return start;
  };

  // Allocate directory clusters (supporting multi-cluster modelsDir!)
  const cRoot = allocChain(1);
  const cEfi = allocChain(1);
  const cBoot = allocChain(1);
  const cNano = allocChain(1);
  const cModels = allocChain(modelsDirClusters);

  const memFilePlacements = [];
  const placeMemFile = (buf) => {
    if (buf.length === 0) return 0; // FAT32 spec: 0-byte file has firstCluster = 0
    const n = Math.ceil(buf.length / CLUSTER_BYTES);
    const c = allocChain(n);
    memFilePlacements.push({ cluster: c, buf });
    return c;
  };

  const cBootEfi = placeMemFile(efiBytes);
  const cDefaultIni = placeMemFile(defaultIniBytes);
  const cReadme = placeMemFile(readmeBytes);
  const placedModels = models.map((m, idx) => {
    const n = m.size === 0 ? 0 : Math.ceil(m.size / CLUSTER_BYTES);
    const cluster = allocChain(n);
    return { ...m, cluster, disambig: idx + 1 };
  });

  const rootDir = Buffer.concat([
    encodeDirEntry('EFI', 0x10, cEfi, 0),
    encodeDirEntry('models', 0x10, cModels, 0),
    encodeDirEntry('README.TXT', 0x20, cReadme, readmeBytes.length),
  ]);
  const efiDir = Buffer.concat([
    makeDotEntries(cEfi, 0),
    encodeDirEntry('BOOT', 0x10, cBoot, 0),
    encodeDirEntry('nanojsllm', 0x10, cNano, 0),
  ]);
  const bootDir = Buffer.concat([
    makeDotEntries(cBoot, cEfi),
    encodeDirEntry('BOOTX64.EFI', 0x20, cBootEfi, efiBytes.length),
  ]);
  const nanoDir = Buffer.concat([
    makeDotEntries(cNano, cEfi),
    encodeDirEntry('config.ini', 0x20, cDefaultIni, defaultIniBytes.length),
  ]);
  const modelsDir = Buffer.concat([
    makeDotEntries(cModels, 0),
    ...placedModels.map((m) => encodeDirEntry(m.name, 0x20, m.cluster, m.size, m.disambig)),
  ]);
  if (
    rootDir.length > CLUSTER_BYTES ||
    efiDir.length > CLUSTER_BYTES ||
    bootDir.length > CLUSTER_BYTES ||
    nanoDir.length > CLUSTER_BYTES ||
    modelsDir.length > modelsDirClusters * CLUSTER_BYTES
  ) {
    throw new Error('FAT32 directory overflowed allocated clusters');
  }

  fs.mkdirSync(path.dirname(outImgPath), { recursive: true });
  const fd = fs.openSync(outImgPath, 'w+');
  try {
    fs.ftruncateSync(fd, totalSectors * BPS);

    const writeLba = (lba, buf) => {
      writeFullSync(fd, buf, lba * BPS);
    };

    // 1. UEFI 2.10 §5.2.3 Compliant Protective MBR (LBA 0) with valid StartingCHS/EndingCHS
    const mbr = Buffer.alloc(512, 0);
    mbr[446 + 1] = 0x00; // StartingCHS Head
    mbr[446 + 2] = 0x02; // StartingCHS Sector 2 (LBA 1)
    mbr[446 + 3] = 0x00; // StartingCHS Cylinder
    mbr[446 + 4] = 0xEE; // GPT Protective Partition Type
    mbr[446 + 5] = 0xFF; // EndingCHS
    mbr[446 + 6] = 0xFF;
    mbr[446 + 7] = 0xFF;
    mbr.writeUInt32LE(1, 446 + 8);
    mbr.writeUInt32LE(Math.min(0xFFFFFFFF, totalSectors - 1), 446 + 12);
    mbr[510] = 0x55;
    mbr[511] = 0xAA;
    writeLba(0, mbr);

    // 2. Primary + Backup GPT Headers & Partition Arrays
    const partArr = Buffer.alloc(128 * 128, 0);
    const espTypeGuid = Buffer.from([
      0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E, 0xC9, 0x3B,
    ]);
    const partGuid = crypto.createHash('sha256').update('NANOJSLLM-UEFI-ESP-V2').digest().subarray(0, 16);
    espTypeGuid.copy(partArr, 0);
    partGuid.copy(partArr, 16);
    partArr.writeBigUInt64LE(BigInt(partStartLba), 32);
    partArr.writeBigUInt64LE(BigInt(partEndLba), 40);
    partArr.writeBigUInt64LE(0n, 48);
    Buffer.from('NanoJSLLM-UEFI\0', 'utf16le').copy(partArr, 56);
    const partArrCrc = crc32(partArr);

    const diskGuid = crypto.createHash('sha256').update('NANOJSLLM-UEFI-DISK-V2').digest().subarray(0, 16);
    const buildGptHdr = (myLba, altLba, entriesLba) => {
      const h = Buffer.alloc(512, 0);
      h.write('EFI PART', 0, 'ascii');
      h.writeUInt32LE(0x00010000, 8);
      h.writeUInt32LE(92, 12);
      h.writeBigUInt64LE(BigInt(myLba), 24);
      h.writeBigUInt64LE(BigInt(altLba), 32);
      h.writeBigUInt64LE(34n, 40);
      h.writeBigUInt64LE(BigInt(totalSectors - 34), 48);
      diskGuid.copy(h, 56);
      h.writeBigUInt64LE(BigInt(entriesLba), 72);
      h.writeUInt32LE(128, 80);
      h.writeUInt32LE(128, 84);
      h.writeUInt32LE(partArrCrc, 88);
      h.writeUInt32LE(crc32(h, 0, 92), 16);
      return h;
    };

    const backupEntriesLba = totalSectors - 33;
    const backupHdrLba = totalSectors - 1;
    writeLba(1, buildGptHdr(1, backupHdrLba, 2));
    writeLba(2, partArr);
    writeLba(backupEntriesLba, partArr);
    writeLba(backupHdrLba, buildGptHdr(backupHdrLba, 1, backupEntriesLba));

    // 3. FAT32 BPB + FSInfo + Backup Boot Sector (LBA+6) + Backup FSInfo (LBA+7)
    const bpb = Buffer.alloc(512, 0);
    bpb[0] = 0xEB; bpb[1] = 0x58; bpb[2] = 0x90;
    bpb.write('NANOUEFI', 3, 'ascii');
    bpb.writeUInt16LE(BPS, 11);
    bpb[13] = SPC;
    bpb.writeUInt16LE(reservedSectors, 14);
    bpb[16] = numFats;
    bpb[21] = 0xF8;
    bpb.writeUInt16LE(63, 24);
    bpb.writeUInt16LE(255, 26);
    bpb.writeUInt32LE(partStartLba, 28);
    bpb.writeUInt32LE(partSectors, 32);
    bpb.writeUInt32LE(fatSectors, 36);
    bpb.writeUInt32LE(cRoot, 44);
    bpb.writeUInt16LE(1, 48);
    bpb.writeUInt16LE(6, 50);
    bpb[64] = 0x80;
    bpb[66] = 0x29;
    bpb.writeUInt32LE(0x20261216, 67);
    bpb.write('NANOJSLLM  ', 71, 'ascii');
    bpb.write('FAT32   ', 82, 'ascii');
    bpb[510] = 0x55;
    bpb[511] = 0xAA;

    const fsinfo = Buffer.alloc(512, 0);
    fsinfo.writeUInt32LE(0x41615252, 0);
    fsinfo.writeUInt32LE(0x61417272, 484);
    fsinfo.writeUInt32LE(dataClusters - (nextCluster - 2), 488);
    fsinfo.writeUInt32LE(nextCluster, 492);
    fsinfo.writeUInt32LE(0xAA550000, 508);

    writeLba(partStartLba, bpb);
    writeLba(partStartLba + 1, fsinfo);
    writeLba(partStartLba + 6, bpb);
    writeLba(partStartLba + 7, fsinfo);

    // 4. Write FAT1 and FAT2
    const fatPadded = Buffer.alloc(fatSectors * BPS, 0);
    Buffer.from(fat.buffer, fat.byteOffset, Math.min(fat.byteLength, fatPadded.length)).copy(fatPadded, 0);
    writeLba(partStartLba + reservedSectors, fatPadded);
    writeLba(partStartLba + reservedSectors + fatSectors, fatPadded);

    // 5. Write Data Clusters (directories + memory files + streamed models up to 4 GiB)
    const dataStartLba = partStartLba + reservedSectors + numFats * fatSectors;
    const writeCluster = (c, buf) => {
      if (c === 0 || buf.length === 0) return;
      writeLba(dataStartLba + (c - 2) * SPC, buf);
    };
    writeCluster(cRoot, rootDir);
    writeCluster(cEfi, efiDir);
    writeCluster(cBoot, bootDir);
    writeCluster(cNano, nanoDir);
    writeCluster(cModels, modelsDir);
    for (const fp of memFilePlacements) {
      writeCluster(fp.cluster, fp.buf);
    }
    const streamChunk = Buffer.allocUnsafe(16 * 1024 * 1024);
    for (const pm of placedModels) {
      if (pm.cluster === 0 || pm.size === 0) continue;
      const srcFd = fs.openSync(pm.path, 'r');
      try {
        let off = 0;
        const dstBase = (dataStartLba + (pm.cluster - 2) * SPC) * BPS;
        while (off < pm.size) {
          const toRead = Math.min(streamChunk.length, pm.size - off);
          readFullSync(srcFd, streamChunk, off, toRead);
          writeFullSync(fd, streamChunk.subarray(0, toRead), dstBase + off);
          off += toRead;
        }
      } finally {
        fs.closeSync(srcFd);
      }
    }
  } finally {
    fs.closeSync(fd);
  }

  // 6. Complete Streaming Readback Verification (Primary+Backup GPT, FAT1==FAT2, FSInfo, LFN, SHA-256)
  verifyEspImage(outImgPath, sha256Buf(efiBytes), models);

  return {
    imgPath: outImgPath,
    imgSize: fs.statSync(outImgPath).size,
    efiSize: efiBytes.length,
    models: models.map((m) => ({ name: m.name, size: m.size })),
  };
}

export function verifyEspImage(imgPath, expectedEfiSha256, expectedModels) {
  const imgSize = fs.statSync(imgPath).size;
  const totalSectors = Math.floor(imgSize / 512);
  const fd = fs.openSync(imgPath, 'r');
  try {
    const readLba = (lba, count = 1) => {
      const b = Buffer.allocUnsafe(count * 512);
      readFullSync(fd, b, lba * 512, b.length);
      return b;
    };

    // Protective MBR + CHS fields
    const mbr = readLba(0);
    if (mbr[510] !== 0x55 || mbr[511] !== 0xAA || mbr[450] !== 0xEE || mbr[448] !== 0x02) {
      throw new Error('Invalid GPT Protective MBR');
    }

    // Verify both Primary GPT (LBA 1/2) and Backup GPT (LBA N-1 / N-33)
    const verifyGptAt = (hdrLba, entriesLba) => {
      const gpt = readLba(hdrLba);
      if (gpt.toString('ascii', 0, 8) !== 'EFI PART') {
        throw new Error(`Invalid GPT header signature at LBA ${hdrLba}`);
      }
      const hdrCrc = gpt.readUInt32LE(16);
      const copy = Buffer.from(gpt);
      copy.writeUInt32LE(0, 16);
      if (crc32(copy, 0, 92) !== hdrCrc) {
        throw new Error(`GPT header CRC32 mismatch at LBA ${hdrLba}`);
      }
      const partArr = readLba(entriesLba, 32);
      if (crc32(partArr) !== gpt.readUInt32LE(88)) {
        throw new Error(`GPT partition array CRC32 mismatch at LBA ${entriesLba}`);
      }
      return partArr;
    };
    const partArr = verifyGptAt(1, 2);
    verifyGptAt(totalSectors - 1, totalSectors - 33);

    const partStart = Number(partArr.readBigUInt64LE(32));
    const bpb = readLba(partStart);
    if (bpb.toString('ascii', 82, 90) !== 'FAT32   ' || bpb[510] !== 0x55 || bpb[511] !== 0xAA) {
      throw new Error('Invalid FAT32 BPB on ESP');
    }
    // Verify Backup BPB (LBA+6) & FSInfo (LBA+1 & Backup LBA+7)
    if (!bpb.equals(readLba(partStart + 6))) {
      throw new Error('Backup FAT32 BPB mismatch');
    }
    const fsi = readLba(partStart + 1);
    if (fsi.readUInt32LE(0) !== 0x41615252 || fsi.readUInt32LE(484) !== 0x61417272 || fsi.readUInt32LE(508) !== 0xAA550000) {
      throw new Error('Invalid FAT32 FSInfo signatures');
    }
    if (!fsi.equals(readLba(partStart + 7))) {
      throw new Error('Backup FAT32 FSInfo mismatch');
    }

    const res = bpb.readUInt16LE(14);
    const nfats = bpb[16];
    const fsec = bpb.readUInt32LE(36);
    const spc = bpb[13];
    const fatRaw = readLba(partStart + res, fsec);
    if (nfats >= 2) {
      const fat2 = readLba(partStart + res + fsec, fsec);
      if (!fatRaw.equals(fat2)) {
        throw new Error('FAT1 and FAT2 tables diverge');
      }
    }
    const dataLba = partStart + res + nfats * fsec;
    const maxCluster = Math.floor(fatRaw.length / 4);

    // Streaming SHA-256 verification across FAT cluster chain (handles up to 4 GiB with O(1) RAM!)
    const hashChain = (startCluster, size) => {
      const hash = crypto.createHash('sha256');
      if (size === 0) return hash.digest('hex');
      const tmp = Buffer.allocUnsafe(8 * 1024 * 1024);
      let outOff = 0;
      let c = startCluster;
      let visited = 0;
      while (c >= 2 && c < 0x0FFFFFF8 && outOff < size) {
        if (c >= maxCluster) throw new Error(`FAT cluster out of range: ${c}`);
        let runLen = 1;
        let cur = c;
        const maxRun = Math.max(1, Math.floor(tmp.length / (spc * 512)));
        while (outOff + runLen * spc * 512 < size && runLen < maxRun) {
          const nxt = fatRaw.readUInt32LE(cur * 4) & 0x0FFFFFFF;
          if (nxt !== cur + 1) break;
          cur = nxt;
          runLen++;
        }
        visited += runLen;
        if (visited > maxCluster) throw new Error('FAT cluster chain cycle detected');
        const byteCount = Math.min(size - outOff, runLen * spc * 512);
        readFullSync(fd, tmp, (dataLba + (c - 2) * spc) * 512, byteCount);
        hash.update(tmp.subarray(0, byteCount));
        outOff += byteCount;
        c = fatRaw.readUInt32LE(cur * 4) & 0x0FFFFFFF;
      }
      if (outOff !== size) {
        throw new Error(`FAT cluster chain ended early (${outOff} != ${size})`);
      }
      return hash.digest('hex');
    };

    // Multi-cluster chain-following directory parser with LFN checksum verification
    const parseDir = (dirCluster) => {
      const clusters = [];
      let c = dirCluster;
      let guard = 0;
      while (c >= 2 && c < 0x0FFFFFF8) {
        if (c >= maxCluster || ++guard > 1024) throw new Error('Directory FAT chain invalid/cyclic');
        clusters.push(readLba(dataLba + (c - 2) * spc, spc));
        c = fatRaw.readUInt32LE(c * 4) & 0x0FFFFFFF;
      }
      const blk = Buffer.concat(clusters);
      const out = [];
      let lfnParts = [];
      let lfnChk = -1;
      for (let off = 0; off < blk.length; off += 32) {
        if (blk[off] === 0x00) break;
        if (blk[off] === 0xE5) { lfnParts = []; lfnChk = -1; continue; }
        const attr = blk[off + 11];
        if (attr === 0x0F) {
          lfnChk = blk[off + 13];
          const offsets = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
          let s = '';
          for (const o of offsets) {
            const ch = blk.readUInt16LE(off + o);
            if (ch === 0x0000 || ch === 0xFFFF) break;
            s += String.fromCharCode(ch);
          }
          lfnParts.unshift(s);
          continue;
        }
        const short11 = blk.subarray(off, off + 11);
        const base = blk.toString('ascii', off, off + 8).trim();
        const ext = blk.toString('ascii', off + 8, off + 11).trim();
        const shortName = ext ? `${base}.${ext}` : base;
        if (lfnParts.length && lfnChk !== lfnChecksum(short11)) {
          throw new Error(`LFN checksum mismatch on directory entry ${shortName}`);
        }
        const name = lfnParts.length ? lfnParts.join('') : shortName;
        lfnParts = [];
        lfnChk = -1;
        const cluster = (blk.readUInt16LE(off + 20) << 16) | blk.readUInt16LE(off + 26);
        const size = blk.readUInt32LE(off + 28);
        out.push({ name, attr, cluster, size });
      }
      return out;
    };

    const rootEntries = parseDir(bpb.readUInt32LE(44));
    const efiDir = rootEntries.find((e) => e.name.toUpperCase() === 'EFI');
    if (!efiDir) throw new Error('Missing \\EFI directory on ESP');
    const efiSub = parseDir(efiDir.cluster);
    const bootDir = efiSub.find((e) => e.name.toUpperCase() === 'BOOT');
    if (!bootDir) throw new Error('Missing \\EFI\\BOOT directory on ESP');
    const nanoDir = efiSub.find((e) => e.name.toLowerCase() === 'nanojsllm');
    if (!nanoDir) throw new Error('Missing \\EFI\\nanojsllm directory on ESP');
    const cfgFile = parseDir(nanoDir.cluster).find((e) => e.name.toLowerCase() === 'config.ini');
    if (!cfgFile || cfgFile.size === 0) throw new Error('Missing \\EFI\\nanojsllm\\config.ini on ESP');
    const bootFile = parseDir(bootDir.cluster).find((e) => e.name.toUpperCase() === 'BOOTX64.EFI');
    if (!bootFile) throw new Error('Missing \\EFI\\BOOT\\BOOTX64.EFI on ESP');
    if (hashChain(bootFile.cluster, bootFile.size) !== expectedEfiSha256) {
      throw new Error('BOOTX64.EFI SHA-256 mismatch inside FAT32 ESP image');
    }

    if (expectedModels.length > 0) {
      const mDir = rootEntries.find((e) => e.name.toLowerCase() === 'models');
      if (!mDir) throw new Error('Missing \\models directory on ESP');
      const mEntries = parseDir(mDir.cluster);
      for (const em of expectedModels) {
        const found = mEntries.find((e) => e.name.toLowerCase() === em.name.toLowerCase());
        if (!found) throw new Error(`Missing \\models\\${em.name} on ESP`);
        if (hashChain(found.cluster, found.size) !== em.sha256) {
          throw new Error(`Model ${em.name} SHA-256 mismatch inside FAT32 ESP image`);
        }
      }
    }
  } finally {
    fs.closeSync(fd);
  }
}

// CLI execution (case-insensitive path comparison on Windows!)
const isMainCli =
  process.argv[1] &&
  (process.platform === 'win32'
    ? path.resolve(process.argv[1]).toLowerCase() === __filename.toLowerCase()
    : path.resolve(process.argv[1]) === __filename);

if (isMainCli) {
  const args = process.argv.slice(2);
  let explicitModel = null;
  let outImg = DEFAULT_IMG;
  let skipCompile = false;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--model') {
      if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error('Missing value for --model');
      explicitModel = path.resolve(args[++i]);
    } else if (args[i] === '--out') {
      if (!args[i + 1] || args[i + 1].startsWith('--')) throw new Error('Missing value for --out');
      outImg = path.resolve(args[++i]);
    } else if (args[i] === '--skip-compile') {
      skipCompile = true;
    }
  }
  if (explicitModel && !fs.existsSync(explicitModel)) {
    throw new Error(`Specified --model file not found: ${explicitModel}`);
  }
  const modelPaths = explicitModel
    ? [explicitModel]
    : fs.existsSync(DEFAULT_MODEL)
    ? [DEFAULT_MODEL]
    : [];

  if (!skipCompile) {
    console.log('[UEFI] Compiling zero-crate #![no_std] NanoJSLLM-UEFI (BOOTX64.EFI)...');
    compileBootX64Efi(DEFAULT_EFI);
  }
  const pe = verifyPe32PlusEfi(DEFAULT_EFI);
  console.log(
    `[UEFI] PE32+ Verified: ${DEFAULT_EFI} (${(pe.size / 1024).toFixed(1)} KB, machine=0x${pe.machine.toString(16)}, subsystem=${pe.subsystem} EFI_APP, imports=${pe.importSz}, relocs=${pe.relocSz} B, sha256=${pe.sha256.slice(0, 16)}...)`
  );

  const img = buildBootableEspImage({
    efiPath: DEFAULT_EFI,
    modelPaths,
    outImgPath: outImg,
  });
  console.log(
    `[UEFI] Bootable GPT+FAT32 ESP Verified: ${img.imgPath} (${(img.imgSize / 1048576).toFixed(2)} MB, BOOTX64.EFI + config.ini + ${img.models.length} model(s), Primary+Backup GPT + FAT1/2 + LFN + SHA256 OK)`
  );
}
