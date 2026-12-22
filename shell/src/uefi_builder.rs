//! 100% Pure-Rust Zero-Node, Zero-Crate UEFI Bare-Metal Builder & GPT/FAT32 ESP Disk Image Generator.
//!
//! Replaces `node scripts/build-uefi.mjs` completely with native compiled Rust:
//!   1. Compiles `uefi/` (`#![no_std]`) into `dist/uefi/EFI/BOOT/BOOTX64.EFI` via `cargo --target x86_64-unknown-uefi`
//!      (if installed) or direct `rustc` + `lld-link`/`rust-lld -flavor link` on Windows x64 (zero rustup required).
//!   2. Strictly verifies the PE32+ binary (`MZ`, `PE\0\0`, `0x8664`, `0x020B`, `Subsystem=10 EFI_APPLICATION`,
//!      `RELOCS_STRIPPED=0`, `Import Directory=0`, `.reloc` present).
//!   3. Generates a UEFI 2.10 standards-compliant Protective MBR + Primary & Backup GPT + FAT32 ESP disk image
//!      (`dist/uefi/nanojsllm-uefi.img`) with dynamic cluster sizing, multi-cluster directories, VFAT LFN,
//!      Backup BPB + Backup FSInfo, mirrored FAT1/FAT2, and 16 MiB streaming copy up to 4 GiB - 1 per model.
//!   4. Performs full streaming readback verification (Primary+Backup GPT CRC32, FAT1==FAT2, FSInfo, LFN checksum,
//!      and streaming SHA-256 of `BOOTX64.EFI` and every bundled model).

use crate::sha256::{file_sha256, hex_digest, to_hex, Sha256};
use std::collections::HashSet;
use std::ffi::OsString;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const BPS: u64 = 512;
const FAT32_MAX_FILE: u64 = 0xFFFF_FFFE;
const LFN_OFFSETS: [usize; 13] = [1, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];

#[derive(Debug, Clone)]
pub struct PeVerifyReport {
    pub size: usize,
    pub sha256: String,
    pub machine: u16,
    pub opt_magic: u16,
    pub subsystem: u16,
    pub num_sections: u16,
    pub entry_rva: u32,
    pub import_sz: u32,
    pub reloc_sz: u32,
}

#[derive(Debug, Clone)]
pub struct EspModelEntry {
    pub name: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone)]
pub struct EspBuildReport {
    pub img_path: PathBuf,
    pub img_size: u64,
    pub efi_size: usize,
    pub spc: u8,
    pub models: Vec<EspModelEntry>,
}

#[derive(Debug, Clone)]
pub struct UefiBuildOutcome {
    pub efi_path: PathBuf,
    pub img_path: PathBuf,
    pub pe: PeVerifyReport,
    pub esp: EspBuildReport,
}

/// IEEE 802.3 CRC32 (for GPT header & partition entry array checksums).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn write_u16_le(b: &mut [u8], off: usize, v: u16) {
    b[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

fn write_u32_le(b: &mut [u8], off: usize, v: u32) {
    b[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_u64_le(b: &mut [u8], off: usize, v: u64) {
    b[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

fn apply_no_window(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

fn run_checked(program: &Path, args: &[OsString], cwd: Option<&Path>) -> Result<String, String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    if let Some(d) = cwd {
        cmd.current_dir(d);
    }
    apply_no_window(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed to spawn {}: {}", program.display(), e))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        return Err(format!(
            "{} exited with {:?}:\n{}{}",
            program.display(),
            out.status.code(),
            stderr.trim(),
            if stdout.trim().is_empty() {
                String::new()
            } else {
                format!("\n{}", stdout.trim())
            }
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).to_string())
}

fn atomic_replace(tmp: &Path, dst: &Path) -> Result<(), String> {
    #[cfg(windows)]
    {
        if dst.exists() {
            let _ = fs::remove_file(dst);
        }
    }
    fs::rename(tmp, dst).map_err(|e| {
        let _ = fs::remove_file(tmp);
        format!("Failed replacing {} -> {}: {}", tmp.display(), dst.display(), e)
    })
}

fn resolve_win_pe_linker(sysroot: &Path) -> Result<(PathBuf, Vec<OsString>), String> {
    let mut probe = Command::new("lld-link");
    probe.arg("--version");
    apply_no_window(&mut probe);
    if probe.output().map(|o| o.status.success()).unwrap_or(false) {
        return Ok((PathBuf::from("lld-link"), Vec::new()));
    }
    for triple in ["x86_64-pc-windows-gnu", "x86_64-pc-windows-msvc"] {
        let p = sysroot
            .join("lib")
            .join("rustlib")
            .join(triple)
            .join("bin")
            .join("rust-lld.exe");
        if p.is_file() {
            return Ok((p, vec![OsString::from("-flavor"), OsString::from("link")]));
        }
    }
    Err(
        "Neither lld-link nor rust-lld was found. Install LLVM lld or add x86_64-unknown-uefi via rustup."
            .to_string(),
    )
}

/// Step 1: Compile `#![no_std]` `uefi/` into a standalone PE32+ `BOOTX64.EFI` (zero Node.js).
pub fn compile_bootx64_efi(repo_root: &Path, out_efi: &Path) -> Result<PathBuf, String> {
    let uefi_dir = repo_root.join("uefi");
    if !uefi_dir.join("Cargo.toml").is_file() {
        return Err(format!("UEFI crate not found at {}", uefi_dir.display()));
    }
    if let Some(parent) = out_efi.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {}", parent.display(), e))?;
    }

    let sysroot_str = run_checked(
        Path::new("rustc"),
        &[OsString::from("--print"), OsString::from("sysroot")],
        None,
    )?;
    let sysroot = PathBuf::from(sysroot_str.trim());
    let uefi_target_dir = sysroot.join("lib").join("rustlib").join("x86_64-unknown-uefi");
    let tmp_efi = out_efi.with_extension(format!("efi.tmp.{}", std::process::id()));

    if uefi_target_dir.is_dir() {
        let manifest = uefi_dir.join("Cargo.toml");
        let target_dir = uefi_dir.join("target");
        run_checked(
            Path::new("cargo"),
            &[
                OsString::from("build"),
                OsString::from("--release"),
                OsString::from("--manifest-path"),
                manifest.into_os_string(),
                OsString::from("--target-dir"),
                target_dir.clone().into_os_string(),
                OsString::from("--target"),
                OsString::from("x86_64-unknown-uefi"),
                OsString::from("--features"),
                OsString::from("uefi-entry"),
            ],
            None,
        )?;
        let built = target_dir
            .join("x86_64-unknown-uefi")
            .join("release")
            .join("nanojsllm-uefi.efi");
        fs::copy(&built, &tmp_efi).map_err(|e| {
            format!(
                "Failed copying {} -> {}: {}",
                built.display(),
                tmp_efi.display(),
                e
            )
        })?;
        verify_pe32plus_efi(&tmp_efi).inspect_err(|_| {
            let _ = fs::remove_file(&tmp_efi);
        })?;
        atomic_replace(&tmp_efi, out_efi)?;
        return Ok(out_efi.to_path_buf());
    }

    // Zero-rustup direct rustc + lld-link pipeline relies on Win64 COFF ABI (Windows x64 only!)
    if !(cfg!(target_os = "windows") && cfg!(target_arch = "x86_64")) {
        return Err(format!(
            "UEFI target x86_64-unknown-uefi is not installed in {}. Run: rustup target add x86_64-unknown-uefi",
            sysroot.display()
        ));
    }

    let build_dir = uefi_dir.join("target").join("uefi-direct");
    fs::create_dir_all(&build_dir)
        .map_err(|e| format!("Failed creating {}: {}", build_dir.display(), e))?;
    let lib_rlib = build_dir.join("libnanojsllm_uefi.rlib");
    let main_lib = build_dir.join("libnanojsllm_uefi_main.a");

    run_checked(
        Path::new("rustc"),
        &[
            OsString::from("--edition"),
            OsString::from("2024"),
            OsString::from("--crate-name"),
            OsString::from("nanojsllm_uefi"),
            OsString::from("--crate-type"),
            OsString::from("rlib"),
            OsString::from("--cfg"),
            OsString::from("feature=\"uefi-entry\""),
            OsString::from("-C"),
            OsString::from("opt-level=3"),
            OsString::from("-C"),
            OsString::from("panic=abort"),
            OsString::from("-C"),
            OsString::from("relocation-model=pic"),
            OsString::from("-C"),
            OsString::from("codegen-units=1"),
            uefi_dir.join("src").join("lib.rs").into_os_string(),
            OsString::from("-o"),
            lib_rlib.clone().into_os_string(),
        ],
        None,
    )?;

    let mut extern_arg = OsString::from("nanojsllm_uefi=");
    extern_arg.push(lib_rlib.as_os_str());
    run_checked(
        Path::new("rustc"),
        &[
            OsString::from("--edition"),
            OsString::from("2024"),
            OsString::from("--crate-name"),
            OsString::from("nanojsllm_uefi_bin"),
            OsString::from("--crate-type"),
            OsString::from("staticlib"),
            OsString::from("--cfg"),
            OsString::from("feature=\"uefi-entry\""),
            OsString::from("-C"),
            OsString::from("opt-level=3"),
            OsString::from("-C"),
            OsString::from("panic=abort"),
            OsString::from("-C"),
            OsString::from("relocation-model=pic"),
            OsString::from("-C"),
            OsString::from("codegen-units=1"),
            OsString::from("--extern"),
            extern_arg,
            uefi_dir.join("src").join("main.rs").into_os_string(),
            OsString::from("-o"),
            main_lib.clone().into_os_string(),
        ],
        None,
    )?;

    let (linker_bin, mut link_args) = resolve_win_pe_linker(&sysroot)?;
    let mut out_arg = OsString::from("/out:");
    out_arg.push(tmp_efi.as_os_str());
    link_args.extend([
        OsString::from("/subsystem:efi_application"),
        OsString::from("/entry:efi_main"),
        OsString::from("/nodefaultlib"),
        OsString::from("/machine:x64"),
        OsString::from("/opt:ref"),
        OsString::from("/opt:icf"),
        out_arg,
        main_lib.into_os_string(),
    ]);
    run_checked(&linker_bin, &link_args, None)?;
    verify_pe32plus_efi(&tmp_efi).inspect_err(|_| {
        let _ = fs::remove_file(&tmp_efi);
    })?;
    atomic_replace(&tmp_efi, out_efi)?;
    Ok(out_efi.to_path_buf())
}

/// Step 2: Strict PE32+ UEFI Application Binary Verifier.
pub fn verify_pe32plus_efi(efi_path: &Path) -> Result<PeVerifyReport, String> {
    let b = fs::read(efi_path)
        .map_err(|e| format!("Failed reading {}: {}", efi_path.display(), e))?;
    if b.len() < 512 || b[0] != 0x4D || b[1] != 0x5A {
        return Err(format!("Invalid DOS MZ header in {}", efi_path.display()));
    }
    let pe_off = read_u32_le(&b, 0x3C) as usize;
    let opt_off = pe_off
        .checked_add(24)
        .ok_or_else(|| "PE header offset overflow".to_string())?;
    if opt_off > b.len() || &b[pe_off..pe_off + 4] != b"PE\0\0" {
        return Err(format!("Invalid PE signature at 0x{:x}", pe_off));
    }
    let machine = read_u16_le(&b, pe_off + 4);
    let num_sections = read_u16_le(&b, pe_off + 6);
    let opt_size = read_u16_le(&b, pe_off + 20) as usize;
    let characteristics = read_u16_le(&b, pe_off + 22);
    let sec_table_off = opt_off
        .checked_add(opt_size)
        .ok_or_else(|| "PE32+ optional header overflow".to_string())?;
    if opt_size < 160 || sec_table_off > b.len() {
        return Err(format!("Invalid PE32+ optional header size {}", opt_size));
    }
    if machine != 0x8664 {
        return Err(format!("Expected AMD64 (0x8664), got 0x{:x}", machine));
    }
    if num_sections == 0 {
        return Err("PE32+ has 0 sections".to_string());
    }
    let sec_table_end = (num_sections as usize)
        .checked_mul(40)
        .and_then(|s| sec_table_off.checked_add(s))
        .ok_or_else(|| "PE32+ section table overflow".to_string())?;
    if sec_table_end > b.len() {
        return Err("Truncated PE32+ section header table".to_string());
    }
    if (characteristics & 0x0001) != 0 {
        return Err("IMAGE_FILE_RELOCS_STRIPPED must not be set on UEFI binary".to_string());
    }
    let opt_magic = read_u16_le(&b, opt_off);
    if opt_magic != 0x020B {
        return Err(format!("Expected PE32+ (0x020B), got 0x{:x}", opt_magic));
    }
    let entry_rva = read_u32_le(&b, opt_off + 16);
    let sec_align = read_u32_le(&b, opt_off + 32);
    let file_align = read_u32_le(&b, opt_off + 36);
    let size_of_image = read_u32_le(&b, opt_off + 56);
    let subsystem = read_u16_le(&b, opt_off + 68);
    let num_data_dirs = read_u32_le(&b, opt_off + 108);
    if file_align < 512 || !file_align.is_power_of_two() || !sec_align.is_power_of_two() || sec_align < file_align {
        return Err(format!(
            "Invalid PE32+ alignments (SectionAlignment={}, FileAlignment={})",
            sec_align, file_align
        ));
    }
    if num_data_dirs < 6 {
        return Err(format!("PE32+ NumberOfRvaAndSizes {} < 6", num_data_dirs));
    }
    let import_rva = read_u32_le(&b, opt_off + 112 + 8);
    let import_sz = read_u32_le(&b, opt_off + 112 + 12);
    let reloc_rva = read_u32_le(&b, opt_off + 112 + 40);
    let reloc_sz = read_u32_le(&b, opt_off + 112 + 44);

    if subsystem != 10 {
        return Err(format!("Expected EFI_APPLICATION (10), got {}", subsystem));
    }
    if entry_rva == 0 || entry_rva >= size_of_image {
        return Err(format!("Invalid EntryPoint RVA 0x{:x} (SizeOfImage=0x{:x})", entry_rva, size_of_image));
    }
    if import_rva != 0 || import_sz != 0 {
        return Err(format!(
            "UEFI binary must have 0 OS DLL imports, got RVA={} size={}",
            import_rva, import_sz
        ));
    }
    if reloc_rva == 0 || reloc_sz == 0 {
        return Err("UEFI binary missing .reloc base relocation table".to_string());
    }
    Ok(PeVerifyReport {
        size: b.len(),
        sha256: hex_digest(&b),
        machine,
        opt_magic,
        subsystem,
        num_sections,
        entry_rva,
        import_sz,
        reloc_sz,
    })
}

// ── Step 3: Standards-Compliant FAT32 8.3 + VFAT LFN Directory Encoding ──

fn is_valid_short_char(c: u8) -> bool {
    c.is_ascii_uppercase()
        || c.is_ascii_digit()
        || matches!(
            c,
            b'$' | b'%' | b'\'' | b'-' | b'_' | b'@' | b'~' | b'`' | b'!' | b'(' | b')' | b'{' | b'}' | b'^' | b'#' | b'&'
        )
}

fn clean_short(s: &str) -> String {
    s.bytes()
        .map(|b| if is_valid_short_char(b) { b as char } else { '_' })
        .collect()
}

fn validate_fat32_filename(name: &str) -> Result<(), String> {
    let utf16_len = name.encode_utf16().count();
    if utf16_len == 0 || utf16_len > 255 {
        return Err(format!("Invalid FAT32 filename length ({}): {}", utf16_len, name));
    }
    if name == "." || name == ".." || name.starts_with(' ') || name.ends_with(' ') || name.ends_with('.') {
        return Err(format!("Illegal FAT32 filename (dot/space boundary): {}", name));
    }
    for ch in name.chars() {
        if (ch as u32) < 0x20 || ch == '\u{FFFF}' || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            return Err(format!("Illegal FAT32 character in filename: {}", name));
        }
    }
    Ok(())
}

fn make_short_name_83(name: &str, disambig: usize) -> Result<([u8; 11], bool), String> {
    validate_fat32_filename(name)?;
    let upper = name.to_ascii_uppercase();
    let dot = upper.rfind('.');
    let (raw_base, raw_ext) = match dot {
        Some(pos) => (&upper[..pos], &upper[pos + 1..]),
        None => (upper.as_str(), ""),
    };
    let mut base = clean_short(raw_base);
    let ext_clean = clean_short(raw_ext);
    let ext: String = ext_clean.chars().take(3).collect();
    let has_other_dot = match dot {
        Some(pos) => upper.find('.') != Some(pos),
        None => false,
    };
    let has_special = upper
        .bytes()
        .any(|b| !(b.is_ascii_uppercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')));
    let needs_lfn = base.is_empty()
        || name != upper
        || base.len() > 8
        || (dot.is_some() && (raw_ext.is_empty() || raw_ext.len() > 3))
        || has_other_dot
        || has_special;
    if base.is_empty() || base.len() > 8 || needs_lfn || disambig > 1 {
        let tag = format!("~{}", disambig);
        if tag.len() >= 8 {
            return Err(format!("FAT32 8.3 disambiguation exhausted for {}", name));
        }
        let stem_len = 8 - tag.len();
        let stem: String = if base.is_empty() {
            "FILE".chars().take(stem_len).collect()
        } else {
            base.chars().take(stem_len).collect()
        };
        let combined = format!("{}{}", stem, tag);
        base = combined.chars().take(8).collect();
    }
    let mut out = [0x20u8; 11];
    for (i, b) in base.bytes().take(8).enumerate() {
        out[i] = b;
    }
    for (i, b) in ext.bytes().take(3).enumerate() {
        out[8 + i] = b;
    }
    Ok((out, needs_lfn))
}

fn lfn_checksum(short11: &[u8]) -> u8 {
    let mut sum = 0u8;
    for &b in short11.iter().take(11) {
        sum = ((sum & 1).wrapping_shl(7))
            .wrapping_add(sum >> 1)
            .wrapping_add(b);
    }
    sum
}

fn encode_dir_entry(
    name: &str,
    attr: u8,
    first_cluster: u32,
    file_size: u32,
    disambig: usize,
) -> Result<Vec<u8>, String> {
    let (short11, needs_lfn) = make_short_name_83(name, disambig)?;
    let mut out = Vec::new();
    if needs_lfn {
        let chk = lfn_checksum(&short11);
        let mut u16s: Vec<u16> = name.encode_utf16().collect();
        if u16s.len() % 13 != 0 {
            u16s.push(0x0000);
            while u16s.len() % 13 != 0 {
                u16s.push(0xFFFF);
            }
        }
        let n_ent = (u16s.len() / 13).max(1);
        for seq in (1..=n_ent).rev() {
            let mut e = [0u8; 32];
            e[0] = (seq as u8) | if seq == n_ent { 0x40 } else { 0 };
            e[11] = 0x0F; // ATTR_LONG_NAME
            e[12] = 0;
            e[13] = chk;
            let base = (seq - 1) * 13;
            for k in 0..13 {
                let ch = u16s.get(base + k).copied().unwrap_or(0xFFFF);
                write_u16_le(&mut e, LFN_OFFSETS[k], ch);
            }
            out.extend_from_slice(&e);
        }
    }
    let mut s = [0u8; 32];
    s[0..11].copy_from_slice(&short11);
    s[11] = attr;
    write_u16_le(&mut s, 20, ((first_cluster >> 16) & 0xFFFF) as u16);
    write_u16_le(&mut s, 26, (first_cluster & 0xFFFF) as u16);
    write_u32_le(&mut s, 28, file_size);
    out.extend_from_slice(&s);
    Ok(out)
}

fn make_dot_entries(self_cluster: u32, parent_cluster: u32) -> [u8; 64] {
    let mut b = [0u8; 64];
    b[0..11].copy_from_slice(b".          ");
    b[11] = 0x10;
    write_u16_le(&mut b, 20, ((self_cluster >> 16) & 0xFFFF) as u16);
    write_u16_le(&mut b, 26, (self_cluster & 0xFFFF) as u16);
    b[32..43].copy_from_slice(b"..         ");
    b[43] = 0x10;
    write_u16_le(&mut b, 52, ((parent_cluster >> 16) & 0xFFFF) as u16);
    write_u16_le(&mut b, 58, (parent_cluster & 0xFFFF) as u16);
    b
}

fn write_at(f: &mut File, offset: u64, data: &[u8]) -> Result<(), String> {
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek error at {}: {}", offset, e))?;
    f.write_all(data)
        .map_err(|e| format!("Write error at {}: {}", offset, e))
}

fn read_exact_at(f: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    f.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Seek error at {}: {}", offset, e))?;
    f.read_exact(buf)
        .map_err(|e| format!("Read error at {} ({} bytes): {}", offset, buf.len(), e))
}

/// Step 3: Build a bootable GPT + FAT32 ESP image (streaming up to 4 GiB - 1 per model)
/// and run complete streaming readback verification before returning.
pub fn build_bootable_esp_image(
    efi_path: &Path,
    model_paths: &[PathBuf],
    out_img: &Path,
) -> Result<EspBuildReport, String> {
    let efi_bytes = fs::read(efi_path)
        .map_err(|e| format!("Failed reading {}: {}", efi_path.display(), e))?;
    if (efi_bytes.len() as u64) > FAT32_MAX_FILE {
        return Err("BOOTX64.EFI exceeds FAT32 4 GiB limit".to_string());
    }
    let efi_sha = hex_digest(&efi_bytes);

    let mut models: Vec<(PathBuf, EspModelEntry)> = Vec::new();
    let mut seen_names: HashSet<String> = HashSet::new();
    for mp in model_paths {
        if !mp.is_file() {
            return Err(format!("Model file not found: {}", mp.display()));
        }
        let meta = fs::metadata(mp)
            .map_err(|e| format!("Failed stat {}: {}", mp.display(), e))?;
        let sz = meta.len();
        if sz > FAT32_MAX_FILE {
            return Err(format!(
                "Model {} ({:.2} GB) exceeds FAT32 4 GiB single-file limit; use split GGUF shards.",
                mp.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
                (sz as f64) / 1073741824.0
            ));
        }
        let name = mp
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("Invalid UTF-8 model filename: {}", mp.display()))?
            .to_string();
        validate_fat32_filename(&name)?;
        if !seen_names.insert(name.to_ascii_lowercase()) {
            return Err(format!(
                "Duplicate model filename on case-insensitive FAT32 ESP: {}",
                name
            ));
        }
        let sha = file_sha256(mp)
            .map_err(|e| format!("SHA-256 failed for {}: {}", mp.display(), e))?;
        models.push((
            mp.clone(),
            EspModelEntry {
                name,
                size: sz,
                sha256: sha,
            },
        ));
    }

    let mut readme = String::from(
        "NanoJSLLM-UEFI v2.0.0 - Self-Adapting Zero-OS Bare-Metal AI Computer\r\n\
         ====================================================================\r\n\
         No Linux, No Windows, No Node.js, No Drivers, No External Dependencies.\r\n\r\n\
         Files on this EFI System Partition:\r\n\
           \\EFI\\BOOT\\BOOTX64.EFI        Bootable x86_64 UEFI AI OS\r\n\
           \\EFI\\nanojsllm\\config.ini    Persistent auto-adapting settings (editable!)\r\n",
    );
    for (_, m) in &models {
        readme.push_str(&format!(
            "  \\models\\{}  ({:.2} MB)\r\n",
            m.name,
            (m.size as f64) / 1048576.0
        ));
    }
    readme.push_str(
        "\r\nHow to boot:\r\n\
           1. Bare-metal PC: Write this image to a USB flash drive (or copy EFI/ and models/\r\n\
              folders to any FAT32 USB stick) and boot in UEFI mode (disable Secure Boot).\r\n\
           2. QEMU + OVMF:\r\n\
              qemu-system-x86_64 -m 4G -cpu host -smp 4 -bios OVMF.fd -drive format=raw,file=nanojsllm-uefi.img\r\n\r\n\
         In-OS Commands: /help /sys /devices /gfx /audio /config /save /models /load /bench /agent /hotload /reboot\r\n",
    );
    let readme_bytes = readme.into_bytes();

    let default_model_line = if let Some((_, first)) = models.first() {
        format!("default_model=models\\{}\n", first.name)
    } else {
        "default_model=\n".to_string()
    };
    let default_ini = format!(
        "# NanoJSLLM-UEFI v2.0.0 Persistent Configuration\n\
         # Edit on any PC or run /save inside NanoJSLLM-UEFI.\n\
         {}\
         kv_quant=f32\n\
         ctx_limit=0\n\
         max_tokens=128\n\
         temp=0.000\n\
         top_k=40\n\
         top_p=0.900\n\
         repeat_penalty=1.050\n\
         gfx_mode=auto\n\
         theme=obsidian\n\
         ui_scale=0\n\
         audio_mode=auto\n\
         audio_volume=70\n\
         boot_chime=1\n\
         smp_enabled=1\n\
         system_prompt=\n",
        default_model_line
    );
    let default_ini_bytes = default_ini.into_bytes();

    let models_total_bytes: u64 = models.iter().map(|(_, m)| m.size).sum();
    let payload_bytes = efi_bytes.len() as u64
        + readme_bytes.len() as u64
        + default_ini_bytes.len() as u64
        + models_total_bytes
        + 4 * 1024 * 1024;
    let spc: u8 = if payload_bytes <= 32 * 1024 * 1024 {
        1
    } else if payload_bytes <= 256 * 1024 * 1024 {
        8
    } else {
        64
    };
    let cluster_bytes = BPS * (spc as u64);

    let mut est_models_dir_bytes = 64usize;
    for (idx, (_, m)) in models.iter().enumerate() {
        est_models_dir_bytes += encode_dir_entry(&m.name, 0x20, 0, m.size as u32, idx + 1)?.len();
    }
    let models_dir_clusters = ((est_models_dir_bytes as u64).div_ceil(cluster_bytes)).max(1);
    let min_data_clusters: u64 = 66560; // FAT32 requires >= 65,525 clusters
    let data_clusters = min_data_clusters
        .max(payload_bytes.div_ceil(cluster_bytes) + models_dir_clusters + models.len() as u64 + 512);

    let reserved_sectors: u64 = 32;
    let num_fats: u64 = 2;
    if data_clusters > 0x0FFF_FFF5 {
        return Err(format!("FAT32 cluster count {} exceeds 28-bit FAT32 limit", data_clusters));
    }
    let fat_sectors = ((data_clusters + 2) * 4).div_ceil(BPS);
    let part_sectors = reserved_sectors
        .checked_add(num_fats.saturating_mul(fat_sectors))
        .and_then(|v| v.checked_add(data_clusters.saturating_mul(spc as u64)))
        .ok_or_else(|| "FAT32 partition sector count overflow".to_string())?;
    if part_sectors > (u32::MAX as u64) || fat_sectors > (u32::MAX as u64) {
        return Err("FAT32 partition exceeds 32-bit BPB sector count limit".to_string());
    }

    let part_start_lba: u64 = 2048;
    let part_end_lba = part_start_lba + part_sectors - 1;
    let total_sectors = part_end_lba + 1 + 34;

    let mut fat = vec![0u32; (data_clusters + 2) as usize];
    fat[0] = 0x0FFF_FFF8;
    fat[1] = 0x0FFF_FFFF;
    let mut next_cluster: u32 = 2;

    let alloc_chain = |fat: &mut [u32], next_c: &mut u32, n: u32| -> Result<u32, String> {
        if n == 0 {
            return Ok(0);
        }
        let end = (*next_c as u64) + (n as u64);
        if end > (fat.len() as u64) {
            return Err(format!("FAT32 cluster pool exhausted ({} > {})", end, fat.len()));
        }
        let start = *next_c;
        for i in 0..n {
            fat[(start + i) as usize] = if i + 1 < n { start + i + 1 } else { 0x0FFF_FFFF };
        }
        *next_c = start + n;
        Ok(start)
    };

    let c_root = alloc_chain(&mut fat, &mut next_cluster, 1)?;
    let c_efi = alloc_chain(&mut fat, &mut next_cluster, 1)?;
    let c_boot = alloc_chain(&mut fat, &mut next_cluster, 1)?;
    let c_nano = alloc_chain(&mut fat, &mut next_cluster, 1)?;
    let c_models = alloc_chain(&mut fat, &mut next_cluster, models_dir_clusters as u32)?;

    let mut mem_placements: Vec<(u32, &[u8])> = Vec::new();

    let c_boot_efi = if efi_bytes.is_empty() {
        0
    } else {
        let c = alloc_chain(
            &mut fat,
            &mut next_cluster,
            (efi_bytes.len() as u64).div_ceil(cluster_bytes) as u32,
        )?;
        mem_placements.push((c, &efi_bytes));
        c
    };
    let c_default_ini = if default_ini_bytes.is_empty() {
        0
    } else {
        let c = alloc_chain(
            &mut fat,
            &mut next_cluster,
            (default_ini_bytes.len() as u64).div_ceil(cluster_bytes) as u32,
        )?;
        mem_placements.push((c, &default_ini_bytes));
        c
    };
    let c_readme = if readme_bytes.is_empty() {
        0
    } else {
        let c = alloc_chain(
            &mut fat,
            &mut next_cluster,
            (readme_bytes.len() as u64).div_ceil(cluster_bytes) as u32,
        )?;
        mem_placements.push((c, &readme_bytes));
        c
    };

    let mut placed_models: Vec<(PathBuf, EspModelEntry, u32, usize)> = Vec::new();
    for (idx, (path, m)) in models.into_iter().enumerate() {
        let n_cl = if m.size == 0 {
            0
        } else {
            m.size.div_ceil(cluster_bytes) as u32
        };
        let c = alloc_chain(&mut fat, &mut next_cluster, n_cl)?;
        placed_models.push((path, m, c, idx + 1));
    }

    let mut root_dir = Vec::new();
    root_dir.extend_from_slice(&encode_dir_entry("EFI", 0x10, c_efi, 0, 1)?);
    root_dir.extend_from_slice(&encode_dir_entry("models", 0x10, c_models, 0, 1)?);
    root_dir.extend_from_slice(&encode_dir_entry(
        "README.TXT",
        0x20,
        c_readme,
        readme_bytes.len() as u32,
        1,
    )?);

    let mut efi_dir = Vec::new();
    efi_dir.extend_from_slice(&make_dot_entries(c_efi, 0));
    efi_dir.extend_from_slice(&encode_dir_entry("BOOT", 0x10, c_boot, 0, 1)?);
    efi_dir.extend_from_slice(&encode_dir_entry("nanojsllm", 0x10, c_nano, 0, 1)?);

    let mut boot_dir = Vec::new();
    boot_dir.extend_from_slice(&make_dot_entries(c_boot, c_efi));
    boot_dir.extend_from_slice(&encode_dir_entry(
        "BOOTX64.EFI",
        0x20,
        c_boot_efi,
        efi_bytes.len() as u32,
        1,
    )?);

    let mut nano_dir = Vec::new();
    nano_dir.extend_from_slice(&make_dot_entries(c_nano, c_efi));
    nano_dir.extend_from_slice(&encode_dir_entry(
        "config.ini",
        0x20,
        c_default_ini,
        default_ini_bytes.len() as u32,
        1,
    )?);

    let mut models_dir = Vec::new();
    models_dir.extend_from_slice(&make_dot_entries(c_models, 0));
    let mut used_short: HashSet<[u8; 11]> = HashSet::new();
    for (_, m, cluster, disambig) in &placed_models {
        let mut d = *disambig;
        loop {
            let (s11, _) = make_short_name_83(&m.name, d)?;
            if used_short.insert(s11) {
                break;
            }
            d += 1;
        }
        models_dir.extend_from_slice(&encode_dir_entry(
            &m.name,
            0x20,
            *cluster,
            m.size as u32,
            d,
        )?);
    }

    if root_dir.len() as u64 > cluster_bytes
        || efi_dir.len() as u64 > cluster_bytes
        || boot_dir.len() as u64 > cluster_bytes
        || nano_dir.len() as u64 > cluster_bytes
        || models_dir.len() as u64 > models_dir_clusters * cluster_bytes
    {
        return Err("FAT32 directory overflowed allocated clusters".to_string());
    }

    if let Some(parent) = out_img.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating {}: {}", parent.display(), e))?;
    }

    let tmp_img = out_img.with_extension(format!("img.tmp.{}", std::process::id()));
    let build_res = (|| -> Result<(), String> {
        let mut f = OpenOptions::new()
            .create(true)
            .write(true)
            .read(true)
            .truncate(true)
            .open(&tmp_img)
            .map_err(|e| format!("Failed opening {}: {}", tmp_img.display(), e))?;
        f.set_len(total_sectors * BPS)
            .map_err(|e| format!("Failed resizing image: {}", e))?;

        // 1. UEFI 2.10 §5.2.3 Protective MBR (LBA 0)
        let mut mbr = [0u8; 512];
        mbr[446 + 1] = 0x00;
        mbr[446 + 2] = 0x02;
        mbr[446 + 3] = 0x00;
        mbr[446 + 4] = 0xEE;
        mbr[446 + 5] = 0xFF;
        mbr[446 + 6] = 0xFF;
        mbr[446 + 7] = 0xFF;
        write_u32_le(&mut mbr, 446 + 8, 1);
        write_u32_le(&mut mbr, 446 + 12, (total_sectors - 1).min(0xFFFF_FFFF) as u32);
        mbr[510] = 0x55;
        mbr[511] = 0xAA;
        write_at(&mut f, 0, &mbr)?;

        // 2. Primary + Backup GPT Headers & Partition Entry Arrays
        let mut part_arr = vec![0u8; 128 * 128];
        let esp_type_guid: [u8; 16] = [
            0x28, 0x73, 0x2A, 0xC1, 0x1F, 0xF8, 0xD2, 0x11, 0xBA, 0x4B, 0x00, 0xA0, 0xC9, 0x3E,
            0xC9, 0x3B,
        ];
        let mut s_part = Sha256::new();
        s_part.update(b"NANOJSLLM-UEFI-ESP-V2");
        let part_guid = s_part.finalize();
        part_arr[0..16].copy_from_slice(&esp_type_guid);
        part_arr[16..32].copy_from_slice(&part_guid[0..16]);
        write_u64_le(&mut part_arr, 32, part_start_lba);
        write_u64_le(&mut part_arr, 40, part_end_lba);
        write_u64_le(&mut part_arr, 48, 0);
        for (idx, u) in "NanoJSLLM-UEFI\0".encode_utf16().enumerate() {
            write_u16_le(&mut part_arr, 56 + idx * 2, u);
        }
        let part_arr_crc = crc32_ieee(&part_arr);

        let mut s_disk = Sha256::new();
        s_disk.update(b"NANOJSLLM-UEFI-DISK-V2");
        let disk_guid = s_disk.finalize();

        let build_gpt_hdr = |my_lba: u64, alt_lba: u64, entries_lba: u64| -> [u8; 512] {
            let mut h = [0u8; 512];
            h[0..8].copy_from_slice(b"EFI PART");
            write_u32_le(&mut h, 8, 0x0001_0000);
            write_u32_le(&mut h, 12, 92);
            write_u64_le(&mut h, 24, my_lba);
            write_u64_le(&mut h, 32, alt_lba);
            write_u64_le(&mut h, 40, 34);
            write_u64_le(&mut h, 48, total_sectors - 34);
            h[56..72].copy_from_slice(&disk_guid[0..16]);
            write_u64_le(&mut h, 72, entries_lba);
            write_u32_le(&mut h, 80, 128);
            write_u32_le(&mut h, 84, 128);
            write_u32_le(&mut h, 88, part_arr_crc);
            let h_crc = crc32_ieee(&h[0..92]);
            write_u32_le(&mut h, 16, h_crc);
            h
        };

        let backup_entries_lba = total_sectors - 33;
        let backup_hdr_lba = total_sectors - 1;
        write_at(&mut f, 1 * BPS, &build_gpt_hdr(1, backup_hdr_lba, 2))?;
        write_at(&mut f, 2 * BPS, &part_arr)?;
        write_at(&mut f, backup_entries_lba * BPS, &part_arr)?;
        write_at(
            &mut f,
            backup_hdr_lba * BPS,
            &build_gpt_hdr(backup_hdr_lba, 1, backup_entries_lba),
        )?;

        // 3. FAT32 BPB + FSInfo + Backup BPB (LBA+6) + Backup FSInfo (LBA+7)
        let mut bpb = [0u8; 512];
        bpb[0] = 0xEB;
        bpb[1] = 0x58;
        bpb[2] = 0x90;
        bpb[3..11].copy_from_slice(b"NANOUEFI");
        write_u16_le(&mut bpb, 11, BPS as u16);
        bpb[13] = spc;
        write_u16_le(&mut bpb, 14, reserved_sectors as u16);
        bpb[16] = num_fats as u8;
        bpb[21] = 0xF8;
        write_u16_le(&mut bpb, 24, 63);
        write_u16_le(&mut bpb, 26, 255);
        write_u32_le(&mut bpb, 28, part_start_lba as u32);
        write_u32_le(&mut bpb, 32, part_sectors as u32);
        write_u32_le(&mut bpb, 36, fat_sectors as u32);
        write_u32_le(&mut bpb, 44, c_root);
        write_u16_le(&mut bpb, 48, 1);
        write_u16_le(&mut bpb, 50, 6);
        bpb[64] = 0x80;
        bpb[66] = 0x29;
        write_u32_le(&mut bpb, 67, 0x2026_1217);
        bpb[71..82].copy_from_slice(b"NANOJSLLM  ");
        bpb[82..90].copy_from_slice(b"FAT32   ");
        bpb[510] = 0x55;
        bpb[511] = 0xAA;

        let mut fsinfo = [0u8; 512];
        write_u32_le(&mut fsinfo, 0, 0x4161_5252);
        write_u32_le(&mut fsinfo, 484, 0x6141_7272);
        write_u32_le(
            &mut fsinfo,
            488,
            (data_clusters as u32).saturating_sub(next_cluster - 2),
        );
        write_u32_le(&mut fsinfo, 492, next_cluster);
        write_u32_le(&mut fsinfo, 508, 0xAA55_0000);

        write_at(&mut f, part_start_lba * BPS, &bpb)?;
        write_at(&mut f, (part_start_lba + 1) * BPS, &fsinfo)?;
        write_at(&mut f, (part_start_lba + 6) * BPS, &bpb)?;
        write_at(&mut f, (part_start_lba + 7) * BPS, &fsinfo)?;

        // 4. Write FAT1 and FAT2
        let mut fat_raw = vec![0u8; (fat_sectors * BPS) as usize];
        for (i, &val) in fat.iter().enumerate() {
            if i * 4 + 4 <= fat_raw.len() {
                write_u32_le(&mut fat_raw, i * 4, val);
            }
        }
        write_at(&mut f, (part_start_lba + reserved_sectors) * BPS, &fat_raw)?;
        write_at(
            &mut f,
            (part_start_lba + reserved_sectors + fat_sectors) * BPS,
            &fat_raw,
        )?;

        // 5. Write Data Clusters (directories + memory files + 16 MiB streamed models)
        let data_start_lba = part_start_lba + reserved_sectors + num_fats * fat_sectors;
        let write_cluster = |f: &mut File, c: u32, buf: &[u8]| -> Result<(), String> {
            if c == 0 || buf.is_empty() {
                return Ok(());
            }
            let off = (data_start_lba + ((c - 2) as u64) * (spc as u64)) * BPS;
            write_at(f, off, buf)
        };
        write_cluster(&mut f, c_root, &root_dir)?;
        write_cluster(&mut f, c_efi, &efi_dir)?;
        write_cluster(&mut f, c_boot, &boot_dir)?;
        write_cluster(&mut f, c_nano, &nano_dir)?;
        write_cluster(&mut f, c_models, &models_dir)?;
        for &(c, buf) in &mem_placements {
            write_cluster(&mut f, c, buf)?;
        }

        let mut stream_buf = vec![0u8; 16 * 1024 * 1024];
        for (src_path, m, cluster, _) in &placed_models {
            if *cluster == 0 || m.size == 0 {
                continue;
            }
            let mut src = File::open(src_path)
                .map_err(|e| format!("Failed opening {}: {}", src_path.display(), e))?;
            let dst_base = (data_start_lba + ((*cluster - 2) as u64) * (spc as u64)) * BPS;
            f.seek(SeekFrom::Start(dst_base))
                .map_err(|e| format!("Seek error writing model {}: {}", m.name, e))?;
            let mut remaining = m.size;
            while remaining > 0 {
                let to_read = (stream_buf.len() as u64).min(remaining) as usize;
                src.read_exact(&mut stream_buf[..to_read])
                    .map_err(|e| format!("Read error on {}: {}", src_path.display(), e))?;
                f.write_all(&stream_buf[..to_read])
                    .map_err(|e| format!("Write error writing {}: {}", m.name, e))?;
                remaining -= to_read as u64;
            }
        }
        f.sync_all()
            .map_err(|e| format!("Sync error on {}: {}", tmp_img.display(), e))?;
        Ok(())
    })();
    if let Err(e) = build_res {
        let _ = fs::remove_file(&tmp_img);
        return Err(e);
    }

    let expected_models: Vec<EspModelEntry> = placed_models.into_iter().map(|(_, m, _, _)| m).collect();
    if let Err(e) = verify_esp_image(&tmp_img, &efi_sha, &expected_models) {
        let _ = fs::remove_file(&tmp_img);
        return Err(e);
    }
    atomic_replace(&tmp_img, out_img)?;

    let img_size = fs::metadata(out_img)
        .map_err(|e| format!("Stat failed on {}: {}", out_img.display(), e))?
        .len();
    Ok(EspBuildReport {
        img_path: out_img.to_path_buf(),
        img_size,
        efi_size: efi_bytes.len(),
        spc,
        models: expected_models,
    })
}

/// Step 4: Streaming Readback Verifier (Primary+Backup GPT CRC32, FAT1==FAT2, FSInfo, LFN, SHA-256).
pub fn verify_esp_image(
    img_path: &Path,
    expected_efi_sha256: &str,
    expected_models: &[EspModelEntry],
) -> Result<(), String> {
    let img_size = fs::metadata(img_path)
        .map_err(|e| format!("Stat failed {}: {}", img_path.display(), e))?
        .len();
    if img_size < 68 * BPS || img_size % BPS != 0 {
        return Err(format!("Invalid ESP image size: {}", img_size));
    }
    let total_sectors = img_size / BPS;
    let mut f = File::open(img_path)
        .map_err(|e| format!("Open failed {}: {}", img_path.display(), e))?;

    let read_lba = |f: &mut File, lba: u64, count: usize| -> Result<Vec<u8>, String> {
        let end_lba = lba
            .checked_add(count as u64)
            .ok_or_else(|| format!("LBA range overflow at {}", lba))?;
        if end_lba > total_sectors {
            return Err(format!("LBA read out of range ({}..{} > {})", lba, end_lba, total_sectors));
        }
        let byte_len = count
            .checked_mul(BPS as usize)
            .ok_or_else(|| "LBA read byte length overflow".to_string())?;
        let off = lba
            .checked_mul(BPS)
            .ok_or_else(|| "LBA byte offset overflow".to_string())?;
        let mut buf = vec![0u8; byte_len];
        read_exact_at(f, off, &mut buf)?;
        Ok(buf)
    };

    // 1. Protective MBR + CHS fields
    let mbr = read_lba(&mut f, 0, 1)?;
    if mbr[510] != 0x55 || mbr[511] != 0xAA || mbr[450] != 0xEE || mbr[448] != 0x02 {
        return Err("Invalid GPT Protective MBR".to_string());
    }

    // 2. Primary + Backup GPT Headers & Partition Arrays
    let verify_gpt_at = |f: &mut File, hdr_lba: u64, ent_lba: u64| -> Result<Vec<u8>, String> {
        let gpt = read_lba(f, hdr_lba, 1)?;
        if &gpt[0..8] != b"EFI PART" {
            return Err(format!("Invalid GPT header signature at LBA {}", hdr_lba));
        }
        if read_u32_le(&gpt, 12) != 92
            || read_u64_le(&gpt, 24) != hdr_lba
            || read_u64_le(&gpt, 72) != ent_lba
        {
            return Err(format!("Invalid GPT header metadata at LBA {}", hdr_lba));
        }
        let hdr_crc = read_u32_le(&gpt, 16);
        let mut copy = gpt.clone();
        write_u32_le(&mut copy, 16, 0);
        if crc32_ieee(&copy[0..92]) != hdr_crc {
            return Err(format!("GPT header CRC32 mismatch at LBA {}", hdr_lba));
        }
        let part_arr = read_lba(f, ent_lba, 32)?;
        if crc32_ieee(&part_arr) != read_u32_le(&gpt, 88) {
            return Err(format!("GPT partition array CRC32 mismatch at LBA {}", ent_lba));
        }
        Ok(part_arr)
    };
    let part_arr = verify_gpt_at(&mut f, 1, 2)?;
    let backup_part_arr = verify_gpt_at(&mut f, total_sectors - 1, total_sectors - 33)?;
    if part_arr != backup_part_arr {
        return Err("Primary and Backup GPT partition arrays diverge".to_string());
    }

    // 3. FAT32 BPB + Backup BPB + FSInfo + Backup FSInfo + FAT1==FAT2
    let part_start = read_u64_le(&part_arr, 32);
    let bpb = read_lba(&mut f, part_start, 1)?;
    if &bpb[82..90] != b"FAT32   "
        || bpb[510] != 0x55
        || bpb[511] != 0xAA
        || read_u16_le(&bpb, 11) != BPS as u16
    {
        return Err("Invalid FAT32 BPB on ESP".to_string());
    }
    let bpb_bk_lba = part_start
        .checked_add(6)
        .ok_or_else(|| "FAT32 backup BPB LBA overflow".to_string())?;
    if bpb != read_lba(&mut f, bpb_bk_lba, 1)? {
        return Err("Backup FAT32 BPB mismatch".to_string());
    }
    let fsi_lba = part_start
        .checked_add(1)
        .ok_or_else(|| "FAT32 FSInfo LBA overflow".to_string())?;
    let fsi = read_lba(&mut f, fsi_lba, 1)?;
    if read_u32_le(&fsi, 0) != 0x4161_5252
        || read_u32_le(&fsi, 484) != 0x6141_7272
        || read_u32_le(&fsi, 508) != 0xAA55_0000
    {
        return Err("Invalid FAT32 FSInfo signatures".to_string());
    }
    let fsi_bk_lba = part_start
        .checked_add(7)
        .ok_or_else(|| "FAT32 backup FSInfo LBA overflow".to_string())?;
    if fsi != read_lba(&mut f, fsi_bk_lba, 1)? {
        return Err("Backup FAT32 FSInfo mismatch".to_string());
    }

    let res = read_u16_le(&bpb, 14) as u64;
    let nfats = bpb[16] as u64;
    let fsec = read_u32_le(&bpb, 36) as u64;
    let spc = bpb[13] as u64;
    if spc == 0 || spc > 128 || !spc.is_power_of_two() || nfats == 0 || fsec == 0 {
        return Err(format!(
            "Invalid FAT32 geometry (spc={}, nfats={}, fsec={})",
            spc, nfats, fsec
        ));
    }
    let fat1_lba = part_start
        .checked_add(res)
        .ok_or_else(|| "FAT1 LBA overflow".to_string())?;
    let total_fat_secs = nfats
        .checked_mul(fsec)
        .ok_or_else(|| "FAT total sectors overflow".to_string())?;
    let data_lba = fat1_lba
        .checked_add(total_fat_secs)
        .ok_or_else(|| "FAT32 data_lba overflow".to_string())?;
    if data_lba > total_sectors {
        return Err("FAT32 tables exceed image bounds".to_string());
    }
    let fsec_usize = usize::try_from(fsec).map_err(|_| "FAT sector count overflow".to_string())?;
    let fat_raw = read_lba(&mut f, fat1_lba, fsec_usize)?;
    if nfats >= 2 {
        let fat2_lba = fat1_lba
            .checked_add(fsec)
            .ok_or_else(|| "FAT2 LBA overflow".to_string())?;
        let fat2 = read_lba(&mut f, fat2_lba, fsec_usize)?;
        if fat_raw != fat2 {
            return Err("FAT1 and FAT2 tables diverge".to_string());
        }
    }
    let max_cluster = (fat_raw.len() / 4) as u32;

    let hash_chain = |f: &mut File, start_cluster: u32, size: u64| -> Result<String, String> {
        let mut h = Sha256::new();
        if size == 0 {
            return Ok(to_hex(&h.finalize()));
        }
        let mut tmp = vec![0u8; 8 * 1024 * 1024];
        let mut out_off = 0u64;
        let mut c = start_cluster & 0x0FFF_FFFF;
        let mut visited = 0u32;
        let max_run = ((tmp.len() as u64) / (spc * BPS)).max(1) as u32;
        while c >= 2 && c < 0x0FFF_FFF8 && out_off < size {
            if c >= max_cluster {
                return Err(format!("FAT cluster out of range: {}", c));
            }
            let mut run_len = 1u32;
            let mut cur = c;
            while out_off + (run_len as u64) * spc * BPS < size && run_len < max_run {
                let nxt = read_u32_le(&fat_raw, (cur as usize) * 4) & 0x0FFF_FFFF;
                if nxt != cur + 1 || nxt >= max_cluster {
                    break;
                }
                cur = nxt;
                run_len += 1;
            }
            visited = visited.saturating_add(run_len);
            if visited > max_cluster {
                return Err("FAT cluster chain cycle detected".to_string());
            }
            let byte_count = (size - out_off).min((run_len as u64) * spc * BPS) as usize;
            let cl_lba = data_lba
                .checked_add(((c - 2) as u64).saturating_mul(spc))
                .ok_or_else(|| "Cluster LBA overflow".to_string())?;
            let off = cl_lba
                .checked_mul(BPS)
                .ok_or_else(|| "Cluster byte offset overflow".to_string())?;
            read_exact_at(f, off, &mut tmp[..byte_count])?;
            h.update(&tmp[..byte_count]);
            out_off += byte_count as u64;
            c = read_u32_le(&fat_raw, (cur as usize) * 4) & 0x0FFF_FFFF;
        }
        if out_off != size {
            return Err(format!("FAT cluster chain ended early ({} != {})", out_off, size));
        }
        Ok(to_hex(&h.finalize()))
    };

    #[derive(Debug)]
    struct DirEnt {
        name: String,
        cluster: u32,
        size: u64,
    }

    let parse_dir = |f: &mut File, dir_cluster: u32| -> Result<Vec<DirEnt>, String> {
        let mut blk = Vec::new();
        let mut c = dir_cluster & 0x0FFF_FFFF;
        let mut guard = 0usize;
        while c >= 2 && c < 0x0FFF_FFF8 {
            guard += 1;
            if c >= max_cluster || guard > 1024 {
                return Err("Directory FAT chain invalid/cyclic".to_string());
            }
            let cl_lba = data_lba
                .checked_add(((c - 2) as u64).saturating_mul(spc))
                .ok_or_else(|| "Directory cluster LBA overflow".to_string())?;
            blk.extend_from_slice(&read_lba(f, cl_lba, spc as usize)?);
            c = read_u32_le(&fat_raw, (c as usize) * 4) & 0x0FFF_FFFF;
        }
        let mut out = Vec::new();
        let mut lfn_chunks: Vec<Vec<u16>> = Vec::new();
        let mut lfn_chk: Option<u8> = None;
        let mut lfn_expected_seq: Option<u8> = None;
        let mut off = 0usize;
        while off + 32 <= blk.len() {
            if blk[off] == 0x00 {
                break;
            }
            if blk[off] == 0xE5 {
                lfn_chunks.clear();
                lfn_chk = None;
                lfn_expected_seq = None;
                off += 32;
                continue;
            }
            let attr = blk[off + 11];
            if attr == 0x0F {
                let ord = blk[off];
                let seq = ord & 0x1F;
                let is_last = (ord & 0x40) != 0;
                let chk = blk[off + 13];
                if seq == 0 {
                    return Err("Invalid LFN sequence number 0".to_string());
                }
                if is_last {
                    lfn_chunks.clear();
                    lfn_chk = Some(chk);
                } else if lfn_chk != Some(chk) || lfn_expected_seq != Some(seq) {
                    return Err("Corrupt LFN sequence or checksum across entries".to_string());
                }
                lfn_expected_seq = if seq > 1 { Some(seq - 1) } else { Some(0) };
                let mut u16s = Vec::with_capacity(13);
                for &o in &LFN_OFFSETS {
                    let ch = read_u16_le(&blk, off + o);
                    if ch == 0x0000 || ch == 0xFFFF {
                        break;
                    }
                    u16s.push(ch);
                }
                lfn_chunks.insert(0, u16s);
                off += 32;
                continue;
            }
            let short11 = &blk[off..off + 11];
            let base = String::from_utf8_lossy(&short11[0..8]).trim().to_string();
            let ext = String::from_utf8_lossy(&short11[8..11]).trim().to_string();
            let short_name = if ext.is_empty() {
                base
            } else {
                format!("{}.{}", base, ext)
            };
            if let Some(chk) = lfn_chk {
                if lfn_expected_seq != Some(0) || chk != lfn_checksum(short11) {
                    return Err(format!("LFN checksum/sequence mismatch on directory entry {}", short_name));
                }
            }
            let name = if lfn_chunks.is_empty() {
                short_name
            } else {
                let flat: Vec<u16> = lfn_chunks.iter().flat_map(|v| v.iter().copied()).collect();
                String::from_utf16_lossy(&flat)
            };
            lfn_chunks.clear();
            lfn_chk = None;
            lfn_expected_seq = None;
            let cluster = (((read_u16_le(&blk, off + 20) as u32) << 16)
                | (read_u16_le(&blk, off + 26) as u32))
                & 0x0FFF_FFFF;
            let size = read_u32_le(&blk, off + 28) as u64;
            out.push(DirEnt { name, cluster, size });
            off += 32;
        }
        Ok(out)
    };

    let root_entries = parse_dir(&mut f, read_u32_le(&bpb, 44) & 0x0FFF_FFFF)?;
    let efi_dir = root_entries
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case("EFI"))
        .ok_or_else(|| "Missing \\EFI directory on ESP".to_string())?;
    let efi_sub = parse_dir(&mut f, efi_dir.cluster)?;
    let boot_dir = efi_sub
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case("BOOT"))
        .ok_or_else(|| "Missing \\EFI\\BOOT directory on ESP".to_string())?;
    let nano_dir = efi_sub
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case("nanojsllm"))
        .ok_or_else(|| "Missing \\EFI\\nanojsllm directory on ESP".to_string())?;
    let nano_files = parse_dir(&mut f, nano_dir.cluster)?;
    let cfg_file = nano_files
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case("config.ini"))
        .ok_or_else(|| "Missing \\EFI\\nanojsllm\\config.ini on ESP".to_string())?;
    if cfg_file.size == 0 {
        return Err("Empty \\EFI\\nanojsllm\\config.ini on ESP".to_string());
    }
    let boot_files = parse_dir(&mut f, boot_dir.cluster)?;
    let boot_file = boot_files
        .iter()
        .find(|e| e.name.eq_ignore_ascii_case("BOOTX64.EFI"))
        .ok_or_else(|| "Missing \\EFI\\BOOT\\BOOTX64.EFI on ESP".to_string())?;
    if hash_chain(&mut f, boot_file.cluster, boot_file.size)? != expected_efi_sha256 {
        return Err("BOOTX64.EFI SHA-256 mismatch inside FAT32 ESP image".to_string());
    }

    if !expected_models.is_empty() {
        let m_dir = root_entries
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case("models"))
            .ok_or_else(|| "Missing \\models directory on ESP".to_string())?;
        let m_entries = parse_dir(&mut f, m_dir.cluster)?;
        for em in expected_models {
            let found = m_entries
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case(&em.name))
                .ok_or_else(|| format!("Missing \\models\\{} on ESP", em.name))?;
            if hash_chain(&mut f, found.cluster, found.size)? != em.sha256 {
                return Err(format!("Model {} SHA-256 mismatch inside FAT32 ESP image", em.name));
            }
        }
    }
    Ok(())
}

/// High-level one-call entry point: compile (unless skipped), verify PE32+, build & verify ESP image.
pub fn build_all(
    repo_root: &Path,
    model_paths: &[PathBuf],
    out_img: Option<&Path>,
    skip_compile: bool,
) -> Result<UefiBuildOutcome, String> {
    let dist_uefi = repo_root.join("dist").join("uefi");
    let efi_path = dist_uefi.join("EFI").join("BOOT").join("BOOTX64.EFI");
    let img_path = out_img
        .map(Path::to_path_buf)
        .unwrap_or_else(|| dist_uefi.join("nanojsllm-uefi.img"));

    if !skip_compile {
        compile_bootx64_efi(repo_root, &efi_path)?;
    }
    let pe = verify_pe32plus_efi(&efi_path)?;

    let resolved_models: Vec<PathBuf> = if !model_paths.is_empty() {
        model_paths.to_vec()
    } else {
        let def = repo_root.join("model").join("js-nano.q4_0.gguf");
        if def.is_file() {
            vec![def]
        } else {
            Vec::new()
        }
    };
    let esp = build_bootable_esp_image(&efi_path, &resolved_models, &img_path)?;
    Ok(UefiBuildOutcome {
        efi_path,
        img_path,
        pe,
        esp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_rust_crc32_pe_verifier_and_gpt_fat32_esp_roundtrip() {
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let efi = repo.join("dist").join("uefi").join("EFI").join("BOOT").join("BOOTX64.EFI");
        if !efi.is_file() {
            return;
        }
        let pe = verify_pe32plus_efi(&efi).expect("verify existing BOOTX64.EFI");
        assert_eq!(pe.machine, 0x8664);
        assert_eq!(pe.opt_magic, 0x020B);
        assert_eq!(pe.subsystem, 10);
        assert_eq!(pe.import_sz, 0);
        assert!(pe.reloc_sz > 0);

        let model = repo.join("model").join("js-nano.q4_0.gguf");
        let tmp_img = std::env::temp_dir().join(format!(
            "nanojsllm-uefi-test-{}.img",
            std::process::id()
        ));
        let models = if model.is_file() { vec![model] } else { vec![] };
        let rep = build_bootable_esp_image(&efi, &models, &tmp_img).expect("build & verify ESP");
        assert!(rep.img_size >= 33 * 1024 * 1024);
        let _ = fs::remove_file(&tmp_img);
    }

    #[test]
    fn uefi_builder_redteam_regression_checks() {
        // 1. FAT32 filename validation rejects illegal chars, trailing dot/space, newlines
        assert!(validate_fat32_filename("valid-model_1.gguf").is_ok());
        assert!(validate_fat32_filename("FOO.").is_err());
        assert!(validate_fat32_filename("FOO ").is_err());
        assert!(validate_fat32_filename("a\nb.gguf").is_err());
        assert!(validate_fat32_filename("bad:name.gguf").is_err());
        assert!(validate_fat32_filename("..").is_err());
        assert!(validate_fat32_filename("").is_err());

        // 2. Surrogate-pair LFN boundary (12 ASCII + 1 supplementary CJK Ext B char -> splits across 13 UTF-16 units)
        let repo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let efi = repo.join("dist").join("uefi").join("EFI").join("BOOT").join("BOOTX64.EFI");
        if !efi.is_file() {
            return;
        }
        let scratch = std::env::temp_dir().join(format!(
            "nanojsllm-uefi-reg-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&scratch);
        fs::create_dir_all(&scratch).unwrap();
        let sur_model = scratch.join("0123456789ab\u{20BB7}.gguf");
        fs::write(&sur_model, b"GGUF-SURROGATE-TEST-PAYLOAD").unwrap();
        let img = scratch.join("surrogate.img");
        let rep = build_bootable_esp_image(&efi, &[sur_model.clone()], &img)
            .expect("surrogate-pair LFN must roundtrip cleanly");
        assert_eq!(rep.models.len(), 1);

        // 3. Corrupt BPB_FATSz32 = 0xFFFF_FFFF in BOTH primary & backup BPB must fail cleanly without OOM/panic
        let mut f = OpenOptions::new().read(true).write(true).open(&img).unwrap();
        let part_start = 2048u64 * 512;
        write_at(&mut f, part_start + 36, &0xFFFF_FFFFu32.to_le_bytes()).unwrap();
        write_at(&mut f, part_start + 6 * 512 + 36, &0xFFFF_FFFFu32.to_le_bytes()).unwrap();
        drop(f);
        let efi_sha = file_sha256(&efi).unwrap();
        let err = verify_esp_image(&img, &efi_sha, &rep.models).unwrap_err();
        assert!(
            err.contains("exceed") || err.contains("out of image bounds") || err.contains("overflow"),
            "got: {}",
            err
        );

        // 4. Case-insensitive duplicate model filenames must be rejected
        let d1 = scratch.join("sub1");
        let d2 = scratch.join("sub2");
        fs::create_dir_all(&d1).unwrap();
        fs::create_dir_all(&d2).unwrap();
        let m1 = d1.join("DupModel.gguf");
        let m2 = d2.join("dupmodel.gguf");
        fs::write(&m1, b"A").unwrap();
        fs::write(&m2, b"B").unwrap();
        let dup_img = scratch.join("dup.img");
        assert!(build_bootable_esp_image(&efi, &[m1, m2], &dup_img).is_err());

        let _ = fs::remove_dir_all(&scratch);
    }
}
