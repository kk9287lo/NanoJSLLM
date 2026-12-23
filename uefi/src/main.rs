//! NanoJSLLM-UEFI (`BOOTX64.EFI`): Zero-OS, Zero-Linux, Zero-Crate Bare-Metal AI Computer.
//!
//! Includes self-adapting universal device drivers (PCIe GPU/NVMe/AHCI/USB/NIC/Pointer),
//! self-adapting multi-mode double-buffered GOP graphics driver (BGRX/RGBX/Bitmask/BltOnly),
//! self-adapting 3-tier bare-metal audio driver (Intel HDA MMIO + PIT PC Speaker + PCM synth),
//! dual-backend persistent storage (UEFI SPI NVRAM + FAT32 ESP `\EFI\nanojsllm\config.ini`
//! & `ramfs.pak`), 17-dtype AVX2+FMA+F16C SMP inference engine, and Ring-0 autonomous agent.

#![cfg_attr(feature = "uefi-entry", no_std)]
#![cfg_attr(feature = "uefi-entry", no_main)]

#[cfg(feature = "uefi-entry")]
extern crate alloc;

#[cfg(not(feature = "uefi-entry"))]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() >= 3 && args[0] == "--dump-logits" {
        let bytes = std::fs::read(&args[1]).unwrap_or_else(|e| {
            eprintln!("[UEFI DumpLogits Read Error] {}", e);
            std::process::exit(1);
        });
        let toks: Vec<u32> = args[2]
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect();
        let m = nanojsllm_uefi::engine::BareModel::from_bytes(bytes, 64).unwrap_or_else(|e| {
            eprintln!("[UEFI DumpLogits Parse Error] {}", e);
            std::process::exit(1);
        });
        let mut sess = nanojsllm_uefi::engine::BareSession::new(&m, nanojsllm_uefi::engine::KvQuant::F32);
        let pool = nanojsllm_uefi::hw::MpPool::single_core();
        let caps = nanojsllm_uefi::hw::detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        sess.prefill_batch_with_gpu(&m, &pool, None, &toks, true, use_avx2, caps.f16c);
        let vals: Vec<String> = sess.logits.iter().map(|v| format!("{:.7}", v)).collect();
        println!("{{\"runtime\":\"uefi\",\"logits\":[{}]}}", vals.join(","));
        return;
    }
    println!("NanoJSLLM-UEFI host stub. To build the real bare-metal BOOTX64.EFI image, run:");
    println!("  nanojsllm-shell --build-uefi   (or: npm run build:uefi)");
}

#[cfg(feature = "uefi-entry")]
mod uefi_app {
    use alloc::format;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;
    use core::ffi::c_void;
    use nanojsllm_uefi::audio::AudioDriver;
    use nanojsllm_uefi::config::{
        PersistentConfig, RAMFS_ESP_PATH, esp_read_file, esp_write_file, pack_ramfs, unpack_ramfs,
    };
    use nanojsllm_uefi::console::{BareConsole, HudAction, TextRole};
    use nanojsllm_uefi::crt_uefi::{allocator_stats, init_allocator};
    use nanojsllm_uefi::drivers::{DeviceClass, DeviceHub, PointerDriver, read_rtc_string};
    use nanojsllm_uefi::efi::{
        BootServices, EFI_BUFFER_TOO_SMALL, EFI_FILE_DIRECTORY, EFI_FILE_MODE_READ, FileInfoHeader,
        FileProtocol, GUID_FILE_INFO, GUID_LOADED_IMAGE_PROTOCOL,
        GUID_SIMPLE_FILE_SYSTEM_PROTOCOL, Handle, LOCATE_BY_PROTOCOL, LoadedImageProtocol,
        RESET_COLD, RESET_SHUTDOWN, SimpleFileSystemProtocol, Status, SystemTable, is_err,
        query_physical_ram_mb, str_to_utf16, utf16_to_string,
    };
    use nanojsllm_uefi::engine::{BareModel, BareSession, KvQuant, parse_shard_pattern_ext};
    use nanojsllm_uefi::gfx::{GfxDriver, ThemeId, choose_best_mode};
    use nanojsllm_uefi::gpu_bare::{BareGpuManager, GpuMode, collect_all_gop_framebuffers};
    use nanojsllm_uefi::grammar_bare::Ring0ToolGrammar;
    use nanojsllm_uefi::hw::{
        CpuCaps, MpPool, calibrate_tsc, detect_cpu, rdtsc, serial_init, tsc_ghz_x100, tsc_to_ms,
        unlock_ring0_simd,
    };
    use nanojsllm_uefi::input_bare::{EditOutcome, InputSubsystem, Ps2Mode, SerialRxMode};
    use nanojsllm_uefi::ring0_vm::{NanoScriptVm, RamFs, extract_ring0_tool};
    use nanojsllm_uefi::simd_bare::{PreparedAct, matvec_bare};

    /// Shared single-file & zero-duplication multi-shard GGUF (`-00001-of-0000N.gguf`, up to 8192 shards / 1TB+ RAM)
    /// loader used by both boot auto-load and `/load N`. Streams shards directly into ONE contiguous allocation!
    unsafe fn load_model_entry(
        bs: *mut BootServices,
        vol: *mut SimpleFileSystemProtocol,
        path: &str,
        eff_ctx: usize,
        con: &mut BareConsole,
    ) -> Result<BareModel, String> {
        if let Some((prefix, sep, _cur, tot, pad, ext)) = parse_shard_pattern_ext(path) {
            let mut shard_paths: Vec<String> = Vec::with_capacity(tot);
            let mut shard_sizes: Vec<usize> = Vec::with_capacity(tot);
            for si in 1..=tot {
                let spath = format!(
                    "{}{}{:0width$}-of-{:0width$}{}",
                    prefix,
                    sep,
                    si,
                    tot,
                    ext,
                    width = pad
                );
                let sz = unsafe { query_file_size(bs, vol, &spath) }
                    .map_err(|e| format!("Shard {}/{} stat failed: {}", si, tot, e))?;
                shard_paths.push(spath);
                shard_sizes.push(sz);
            }
            BareModel::from_shard_stream(
                &shard_sizes,
                |idx, dst| {
                    let spath = &shard_paths[idx];
                    con.writeln(
                        &format!("  Streaming shard {}/{}: {}", idx + 1, tot, spath),
                        TextRole::Muted,
                    );
                    unsafe { read_file_into(bs, vol, spath, dst) }
                        .map_err(|e| format!("Shard {}/{} read failed: {}", idx + 1, tot, e))
                },
                eff_ctx,
            )
        } else {
            let bytes = unsafe { read_large_file(bs, vol, path) }?;
            BareModel::from_bytes(bytes, eff_ctx)
        }
    }

    struct DiscoveredModel {
        vol_idx: usize,
        path: String,
        size: u64,
    }

    /// Resolve boot volume `EFI_SIMPLE_FILE_SYSTEM_PROTOCOL` from `image_handle` if available.
    unsafe fn resolve_boot_volume(
        bs: *mut BootServices,
        image_handle: Handle,
    ) -> Option<*mut SimpleFileSystemProtocol> {
        if bs.is_null() || image_handle.is_null() {
            return None;
        }
        let mut li_ptr: *mut c_void = core::ptr::null_mut();
        if is_err(unsafe {
            ((*bs).handle_protocol)(image_handle, &GUID_LOADED_IMAGE_PROTOCOL, &mut li_ptr)
        }) || li_ptr.is_null()
        {
            return None;
        }
        let li = unsafe { &*(li_ptr as *const LoadedImageProtocol) };
        if li.device_handle.is_null() {
            return None;
        }
        let mut sfs_ptr: *mut c_void = core::ptr::null_mut();
        if is_err(unsafe {
            ((*bs).handle_protocol)(li.device_handle, &GUID_SIMPLE_FILE_SYSTEM_PROTOCOL, &mut sfs_ptr)
        }) || sfs_ptr.is_null()
        {
            return None;
        }
        Some(sfs_ptr as *mut SimpleFileSystemProtocol)
    }

    /// Verify a cached `*mut SimpleFileSystemProtocol` is still installed on a live UEFI handle
    /// before dereferencing it (prevents Ring-0 UAF if a USB flash drive was unplugged live!).
    unsafe fn is_sfs_alive(
        bs: *mut BootServices,
        target: *mut SimpleFileSystemProtocol,
    ) -> bool {
        if bs.is_null() || target.is_null() {
            return false;
        }
        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let lst = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_SIMPLE_FILE_SYSTEM_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if is_err(lst) || handles.is_null() {
            if !handles.is_null() {
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }
            return false;
        }
        let mut alive = false;
        for i in 0..count {
            let h = unsafe { *handles.add(i) };
            let mut iface: *mut c_void = core::ptr::null_mut();
            if !is_err(unsafe {
                ((*bs).handle_protocol)(h, &GUID_SIMPLE_FILE_SYSTEM_PROTOCOL, &mut iface)
            }) && (iface as *mut SimpleFileSystemProtocol) == target
            {
                alive = true;
                break;
            }
        }
        let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
        alive
    }

    /// Scan all UEFI SimpleFileSystem volumes (`\`, `\models`, `\EFI\nanojsllm`) for `.gguf`/`.photon`.
    unsafe fn discover_models(
        bs: *mut BootServices,
    ) -> (Vec<*mut SimpleFileSystemProtocol>, Vec<DiscoveredModel>) {
        let mut vols = Vec::new();
        let mut models = Vec::new();
        if bs.is_null() {
            return (vols, models);
        }
        let mut count: usize = 0;
        let mut handles: *mut Handle = core::ptr::null_mut();
        let lst = unsafe {
            ((*bs).locate_handle_buffer)(
                LOCATE_BY_PROTOCOL,
                &GUID_SIMPLE_FILE_SYSTEM_PROTOCOL,
                core::ptr::null(),
                &mut count,
                &mut handles,
            )
        };
        if is_err(lst) || handles.is_null() {
            if !handles.is_null() {
                let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
            }
            return (vols, models);
        }

        for i in 0..count {
            let h = unsafe { *handles.add(i) };
            let mut iface: *mut c_void = core::ptr::null_mut();
            if is_err(unsafe {
                ((*bs).handle_protocol)(h, &GUID_SIMPLE_FILE_SYSTEM_PROTOCOL, &mut iface)
            }) || iface.is_null()
            {
                continue;
            }
            let sfs = iface as *mut SimpleFileSystemProtocol;
            let vol_idx = vols.len();
            vols.push(sfs);

            let mut root: *mut FileProtocol = core::ptr::null_mut();
            if is_err(unsafe { ((*sfs).open_volume)(sfs, &mut root) }) || root.is_null() {
                continue;
            }
            for dir in ["", "models", "EFI\\nanojsllm"] {
                unsafe { scan_dir(root, vol_idx, dir, &mut models) };
            }
            let _ = unsafe { ((*root).close)(root) };
        }
        let _ = unsafe { ((*bs).free_pool)(handles as *mut u8) };
        (vols, models)
    }

    unsafe fn scan_dir(
        root: *mut FileProtocol,
        vol_idx: usize,
        subdir: &str,
        out: &mut Vec<DiscoveredModel>,
    ) {
        let dir_handle = if subdir.is_empty() {
            root
        } else {
            let w = str_to_utf16(subdir);
            let mut sub: *mut FileProtocol = core::ptr::null_mut();
            if is_err(unsafe { ((*root).open)(root, &mut sub, w.as_ptr(), EFI_FILE_MODE_READ, 0) })
                || sub.is_null()
            {
                return;
            }
            // Verify subdir is actually a directory (not a regular file named "models")
            let mut ibuf = vec![0u8; 512];
            let mut isz = ibuf.len();
            let mut ist = unsafe { ((*sub).get_info)(sub, &GUID_FILE_INFO, &mut isz, ibuf.as_mut_ptr()) };
            if ist == EFI_BUFFER_TOO_SMALL && isz <= 65536 {
                ibuf.resize(isz, 0);
                ist = unsafe { ((*sub).get_info)(sub, &GUID_FILE_INFO, &mut isz, ibuf.as_mut_ptr()) };
            }
            if is_err(ist) || isz < core::mem::size_of::<FileInfoHeader>() {
                let _ = unsafe { ((*sub).close)(sub) };
                return;
            }
            let ihdr = unsafe { core::ptr::read_unaligned(ibuf.as_ptr() as *const FileInfoHeader) };
            if (ihdr.attribute & EFI_FILE_DIRECTORY) == 0 {
                let _ = unsafe { ((*sub).close)(sub) };
                return;
            }
            sub
        };
        let _ = unsafe { ((*dir_handle).set_position)(dir_handle, 0) };
        let mut buf = vec![0u8; 4096];
        loop {
            let mut sz = buf.len();
            let mut st = unsafe { ((*dir_handle).read)(dir_handle, &mut sz, buf.as_mut_ptr()) };
            if st == EFI_BUFFER_TOO_SMALL && sz <= 65536 {
                buf.resize(sz, 0);
                st = unsafe { ((*dir_handle).read)(dir_handle, &mut sz, buf.as_mut_ptr()) };
            }
            sz = sz.min(buf.len());
            if is_err(st) || sz == 0 || sz < core::mem::size_of::<FileInfoHeader>() {
                break;
            }
            let hdr = unsafe { core::ptr::read_unaligned(buf.as_ptr() as *const FileInfoHeader) };
            if (hdr.attribute & EFI_FILE_DIRECTORY) != 0 {
                continue;
            }
            let name_off = core::mem::size_of::<FileInfoHeader>();
            let name_u16_len = (sz.saturating_sub(name_off)) / 2;
            let mut u16s = Vec::with_capacity(name_u16_len);
            for k in 0..name_u16_len {
                let ch = u16::from_le_bytes([buf[name_off + k * 2], buf[name_off + k * 2 + 1]]);
                if ch == 0 {
                    break;
                }
                u16s.push(ch);
            }
            let fname = utf16_to_string(&u16s);
            let fl = fname.to_ascii_lowercase();
            if fl.ends_with(".gguf") || fl.ends_with(".photon") {
                let full_path = if subdir.is_empty() {
                    fname
                } else {
                    format!("{}\\{}", subdir, fname)
                };
                out.push(DiscoveredModel {
                    vol_idx,
                    path: full_path,
                    size: hdr.file_size,
                });
            }
        }
        if !subdir.is_empty() {
            let _ = unsafe { ((*dir_handle).close)(dir_handle) };
        }
    }

    unsafe fn open_esp_file_sized(
        bs: *mut BootServices,
        sfs: *mut SimpleFileSystemProtocol,
        path: &str,
    ) -> Result<(*mut FileProtocol, *mut FileProtocol, usize), String> {
        if !unsafe { is_sfs_alive(bs, sfs) } {
            return Err(String::from(
                "Target USB/ESP volume was disconnected (plug back in and run /usb rescan)",
            ));
        }
        let mut root: *mut FileProtocol = core::ptr::null_mut();
        if is_err(unsafe { ((*sfs).open_volume)(sfs, &mut root) }) || root.is_null() {
            return Err(String::from("Failed to open EFI volume"));
        }
        let wpath = str_to_utf16(path);
        let mut f: *mut FileProtocol = core::ptr::null_mut();
        if is_err(unsafe { ((*root).open)(root, &mut f, wpath.as_ptr(), EFI_FILE_MODE_READ, 0) })
            || f.is_null()
        {
            let _ = unsafe { ((*root).close)(root) };
            return Err(format!("File not found on ESP: {}", path));
        }
        let mut info_buf = vec![0u8; 512];
        let mut info_sz = info_buf.len();
        let mut ist = unsafe { ((*f).get_info)(f, &GUID_FILE_INFO, &mut info_sz, info_buf.as_mut_ptr()) };
        if ist == EFI_BUFFER_TOO_SMALL && info_sz <= 65536 {
            info_buf.resize(info_sz, 0);
            ist = unsafe { ((*f).get_info)(f, &GUID_FILE_INFO, &mut info_sz, info_buf.as_mut_ptr()) };
        }
        if is_err(ist) || info_sz < core::mem::size_of::<FileInfoHeader>() {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(String::from("Failed to query EFI_FILE_INFO"));
        }
        let hdr = unsafe { core::ptr::read_unaligned(info_buf.as_ptr() as *const FileInfoHeader) };
        if (hdr.attribute & EFI_FILE_DIRECTORY) != 0 {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(format!("Target path on ESP is a directory: {}", path));
        }
        let file_size = usize::try_from(hdr.file_size)
            .map_err(|_| format!("File exceeds 64-bit usize address space: {}", path))?;
        Ok((root, f, file_size))
    }

    unsafe fn query_file_size(
        bs: *mut BootServices,
        sfs: *mut SimpleFileSystemProtocol,
        path: &str,
    ) -> Result<usize, String> {
        let (root, f, file_size) = unsafe { open_esp_file_sized(bs, sfs, path) }?;
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        Ok(file_size)
    }

    unsafe fn read_file_into(
        bs: *mut BootServices,
        sfs: *mut SimpleFileSystemProtocol,
        path: &str,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let (root, f, file_size) = unsafe { open_esp_file_sized(bs, sfs, path) }?;
        if file_size != dst.len() {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(format!(
                "Shard size changed on ESP for {} ({} vs {})",
                path,
                file_size,
                dst.len()
            ));
        }
        let mut got = 0usize;
        while got < file_size {
            let mut chunk = (file_size - got).min(16 * 1024 * 1024);
            let r = unsafe { ((*f).read)(f, &mut chunk, dst.as_mut_ptr().add(got)) };
            if is_err(r) || chunk == 0 {
                let _ = unsafe { ((*f).close)(f) };
                let _ = unsafe { ((*root).close)(root) };
                return Err(format!("Truncated or failed read of {} ({}/{})", path, got, file_size));
            }
            got += chunk;
        }
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        Ok(())
    }

    unsafe fn read_large_file(
        bs: *mut BootServices,
        sfs: *mut SimpleFileSystemProtocol,
        path: &str,
    ) -> Result<Vec<u8>, String> {
        let (root, f, file_size) = unsafe { open_esp_file_sized(bs, sfs, path) }?;
        let mut data = Vec::new();
        if data.try_reserve_exact(file_size).is_err() {
            let _ = unsafe { ((*f).close)(f) };
            let _ = unsafe { ((*root).close)(root) };
            return Err(format!("Insufficient physical RAM for {} ({} MB)", path, file_size / (1024 * 1024)));
        }
        data.resize(file_size, 0);
        let mut got = 0usize;
        while got < file_size {
            let mut chunk = (file_size - got).min(16 * 1024 * 1024);
            let r = unsafe { ((*f).read)(f, &mut chunk, data.as_mut_ptr().add(got)) };
            if is_err(r) || chunk == 0 {
                let _ = unsafe { ((*f).close)(f) };
                let _ = unsafe { ((*root).close)(root) };
                return Err(format!("Truncated or failed read of {} ({}/{})", path, got, file_size));
            }
            got += chunk;
        }
        let _ = unsafe { ((*f).close)(f) };
        let _ = unsafe { ((*root).close)(root) };
        Ok(data)
    }

    /// Extreme Unified Bare-Metal Keyboard (InputEx / SimpleInput / COM1-VT100 / PS2-i8042)
    /// + Multi-Handle Mouse & Touchscreen (SimplePointer + AbsolutePointer + PS2 IntelliMouse)
    /// interactive line editor with inline cursor movement, 64-entry history, Tab completion,
    /// mouse-wheel scrollback, and clickable HUD toolbar actions.
    unsafe fn read_line(
        st: *mut SystemTable,
        con: &mut BareConsole,
        input: &mut InputSubsystem,
        pointer: &mut PointerDriver,
        prompt: &str,
        model_count: usize,
        ramfs_files: &[String],
    ) -> String {
        input.editor.clear_reset();
        con.begin_edit_line(prompt);
        if st.is_null() {
            return String::new();
        }
        let con_in = unsafe { (*st).con_in };
        let bs = unsafe { (*st).boot_services };
        if bs.is_null() {
            return String::new();
        }
        if con_in.is_null()
            && !input.kbd.has_input_ex
            && !input.kbd.is_direct_serial_active()
            && !input.ps2.is_direct_active()
        {
            return String::new();
        }
        loop {
            if let Some(act) = unsafe { input.kbd.poll(&mut input.ps2) } {
                let is_fn_hotkey = matches!(act, nanojsllm_uefi::input_bare::KeyAction::FnKey(_));
                match input
                    .editor
                    .apply(act, &mut input.history, model_count, ramfs_files)
                {
                    EditOutcome::NoChange => {
                        if con.is_splash_active() {
                            con.scroll_by(0);
                        }
                    }
                    EditOutcome::AppendedEnd(_)
                    | EditOutcome::PoppedEnd
                    | EditOutcome::RedrawLine => {
                        con.render_edit_line(prompt, &input.editor.buf, input.editor.cursor);
                    }
                    EditOutcome::ClearAndRedraw => {
                        con.clear();
                        con.begin_edit_line(prompt);
                        if !input.editor.buf.is_empty() {
                            con.render_edit_line(prompt, &input.editor.buf, input.editor.cursor);
                        }
                    }
                    EditOutcome::ScrollHistory(delta) => {
                        con.scroll_by(delta);
                    }
                    EditOutcome::Submit(s) => {
                        con.commit_edit_line(prompt, &s, is_fn_hotkey);
                        return s;
                    }
                }
                continue;
            }

            // Poll unified multi-handle Mouse / Touchpad / Touchscreen / PS2 IntelliMouse
            if pointer.available || input.ps2.is_direct_active() {
                if let Some(pev) = unsafe { pointer.poll(&mut input.ps2) } {
                    if pev.wheel_dz != 0 {
                        con.scroll_by((pev.wheel_dz as isize) * 3);
                    }
                    if pev.left_click {
                        if let Some(action) = con.hit_test_hud(pev.x, pev.y) {
                            match action {
                                HudAction::SnapLiveBottom => {
                                    con.scroll_by(-10_000);
                                }
                                HudAction::CycleTheme => {
                                    input.editor.clear_reset();
                                    con.commit_edit_line(prompt, "/gfx theme next", true);
                                    return String::from("/gfx theme next");
                                }
                                other => {
                                    if let Some(cmd_s) = other.command_str() {
                                        input.editor.clear_reset();
                                        con.commit_edit_line(prompt, cmd_s, true);
                                        return String::from(cmd_s);
                                    }
                                }
                            }
                        }
                    }
                    if pev.right_click {
                        if con.scroll_offset > 0 || con.is_splash_active() {
                            con.scroll_by(-10_000);
                        } else if input.editor.buf.is_empty() {
                            if let Some(last) = input.history.last() {
                                input.editor.set_text(last);
                                con.render_edit_line(
                                    prompt,
                                    &input.editor.buf,
                                    input.editor.cursor,
                                );
                            }
                        } else {
                            input.editor.clear_reset();
                            con.render_edit_line(prompt, &input.editor.buf, input.editor.cursor);
                        }
                    }
                    con.draw_pointer(pev.x, pev.y);
                }
                let _ = unsafe { ((*bs).stall)(6_000) };
            } else if input.kbd.is_direct_serial_active() {
                let _ = unsafe { ((*bs).stall)(6_000) };
            } else {
                let (mut evs, nev) = unsafe { input.kbd.wait_events() };
                let mut idx = 0usize;
                if nev == 0
                    || is_err(unsafe { ((*bs).wait_for_event)(nev, evs.as_mut_ptr(), &mut idx) })
                {
                    let _ = unsafe { ((*bs).stall)(10_000) };
                }
            }
        }
    }

    fn format_sysinfo(
        caps: &CpuCaps,
        pool: &MpPool,
        ram_mb: u64,
        hub: &DeviceHub,
        input: &InputSubsystem,
        gpu_mgr: &BareGpuManager,
        audio: &AudioDriver,
        cfg: &PersistentConfig,
    ) -> String {
        let (live_b, peak_b) = allocator_stats();
        let ghz = tsc_ghz_x100();
        let ram_disp = if ram_mb >= 1_048_576 {
            format!("{} MB ({:.2} TB)", ram_mb, (ram_mb as f64) / 1_048_576.0)
        } else {
            format!("{} MB", ram_mb)
        };
        let vram_b = gpu_mgr.total_usable_vram_bytes();
        let vram_disp = if vram_b >= (1u64 << 40) {
            format!("{:.2} TB", (vram_b as f64) / 1_099_511_627_776.0)
        } else {
            format!("{:.1} MB", (vram_b as f64) / 1_048_576.0)
        };
        format!(
            "CPU: {} ({}) | SMP: {}/{} cores | TSC: {}.{:02} GHz\nSIMD Ring-0: AVX2={} FMA={} F16C={} AVX512={} (XCR0={})\nProfile: {} | Config: {} | RAM: {} (live={} MB, peak={} MB)\nDevices: GPU={} (verified_vram={}, {}) NVMe={} AHCI={} Audio={} USB-Host={} USB-Dev={} NIC={} Pointer={}\nInput: Kbd={} | PS/2={} | Pointer(Simple={}, Abs={})\nGPU Engine: {} | Audio: {}",
            caps.brand,
            caps.vendor,
            pool.enabled_cpus,
            pool.total_cpus,
            ghz / 100,
            ghz % 100,
            caps.avx2,
            caps.fma,
            caps.f16c,
            caps.avx512f,
            caps.ring0_avx_enabled,
            hub.profile.tier_label,
            cfg.source_label,
            ram_disp,
            live_b / (1024 * 1024),
            peak_b / (1024 * 1024),
            gpu_mgr.gpu_count().max(hub.count_class(DeviceClass::Gpu)),
            gpu_mgr.verified_gpu_count(),
            vram_disp,
            hub.count_class(DeviceClass::StorageNvme),
            hub.count_class(DeviceClass::StorageSata),
            hub.count_class(DeviceClass::AudioHda) + hub.count_class(DeviceClass::AudioAc97),
            hub.count_class(DeviceClass::UsbHost),
            input.usb.devices.len(),
            hub.count_class(DeviceClass::NetworkNic).max(hub.nics.len()),
            hub.pointer.summary_badge(),
            input.kbd.last_source.label(),
            if input.ps2.present { "i8042" } else { "legacy-free" },
            hub.pointer.simple_count,
            hub.pointer.abs_count,
            gpu_mgr.hud_badge(),
            audio.backend.label(),
        )
    }

    fn format_devices(hub: &DeviceHub, input: &InputSubsystem) -> String {
        let mut s = format!(
            "Self-Adapting Device Tree ({} PCIe endpoints, {} NICs, {} USB interfaces):\n",
            hub.devices.len(),
            hub.nics.len(),
            input.usb.devices.len()
        );
        for d in &hub.devices {
            s.push_str(&format!(
                "  {:02X}:{:02X}.{} [{}] {}\n",
                d.bus,
                d.dev,
                d.func,
                d.class.tag(),
                d.summary
            ));
        }
        for (i, n) in hub.nics.iter().enumerate() {
            s.push_str(&format!(
                "  SNP NIC #{}: MAC {:02X}:{:02X}:{:02X}:{:02X}:{:02X}:{:02X} | Link={} | MTU={}\n",
                i,
                n.mac[0], n.mac[1], n.mac[2], n.mac[3], n.mac[4], n.mac[5],
                if n.link_up { "UP" } else { "DOWN" },
                n.max_packet_size
            ));
        }
        for ud in &input.usb.devices {
            let pname = if ud.product.is_empty() {
                ud.manufacturer.clone()
            } else {
                format!("{} {}", ud.manufacturer, ud.product)
            };
            s.push_str(&format!(
                "  USB #{}: {:04X}:{:04X} [{}] ifc={} ep={} | {}\n",
                ud.index,
                ud.vid,
                ud.pid,
                ud.role.tag(),
                ud.ifc_num,
                ud.num_endpoints,
                pname
            ));
        }
        s.push_str(&format!(
            "  Input: Kbd={} (InputEx={}) | Pointer={} (Simple={}, Abs={}) | PS/2 i8042={}",
            input.kbd.last_source.label(),
            input.kbd.has_input_ex,
            if hub.pointer.available { "Active" } else { "None" },
            hub.pointer.simple_count,
            hub.pointer.abs_count,
            if input.ps2.present { "Present" } else { "Absent" }
        ));
        s
    }

    fn run_gemv_bench(pool: &MpPool, use_avx2: bool, use_f16c: bool) -> String {
        let rows = 1024usize;
        let cols = 1024usize;
        let w = vec![0x2Au8; rows * (cols / 32) * 18];
        let x = vec![0.25f32; cols];
        let mut out = vec![0.0f32; rows];
        let mut act = PreparedAct::new();
        let iters = 16;
        let t0 = rdtsc();
        for _ in 0..iters {
            matvec_bare(pool, 2, &w, rows, cols, &x, &mut out, &mut act, use_avx2, use_f16c);
        }
        let ms = tsc_to_ms(rdtsc().saturating_sub(t0)).max(0.01);
        let flops = (2.0 * (rows as f64) * (cols as f64) * (iters as f64)) / (ms * 1e6);
        format!(
            "Q4_0 {}x{} x{} iters ({} cores, avx2={}): {:.2} ms | {:.2} GFLOP/s",
            rows, cols, iters, pool.enabled_cpus, use_avx2, ms, flops
        )
    }

    #[unsafe(no_mangle)]
    pub extern "efiapi" fn efi_main(image_handle: Handle, system_table: *mut SystemTable) -> Status {
        if system_table.is_null() {
            return 1;
        }
        let bs = unsafe { (*system_table).boot_services };
        let rs = unsafe { (*system_table).runtime_services };
        let con_out = unsafe { (*system_table).con_out };

        // 1. Disable UEFI watchdog + init zero-libc physical page allocator
        if !bs.is_null() {
            let _ = unsafe { ((*bs).set_watchdog_timer)(0, 0, 0, core::ptr::null()) };
            init_allocator(bs);
        }

        // 2. Ring-0 Serial + CR0/CR4/XCR0 AVX2/FMA/F16C unlock + RDTSC + SMP + RAM
        serial_init();
        let mut caps = detect_cpu();
        unsafe { unlock_ring0_simd(&mut caps) };
        let _ = unsafe { calibrate_tsc(bs) };
        let ram_mb = unsafe { query_physical_ram_mb(bs) };
        let pool = unsafe { MpPool::init(bs) };
        let single_pool = MpPool::single_core();

        // 3. Discover ESP/USB volumes & self-adapting device tree BEFORE bringing up GFX/Audio
        let (mut vols, mut models) = unsafe { discover_models(bs) };
        let mut boot_vol =
            unsafe { resolve_boot_volume(bs, image_handle) }.or_else(|| vols.first().copied());
        let mut hub = unsafe { DeviceHub::discover(bs, &caps, &pool, ram_mb, 1920, 1080) };
        let mut input = unsafe { InputSubsystem::init(system_table) };

        // 4. Load persisted configuration (ESP config.ini -> UEFI NVRAM -> hardware auto-adapted)
        let mut cfg = PersistentConfig::from_adaptive_profile(&hub.profile);
        unsafe { cfg.load_from_uefi(boot_vol, rs) };

        // 5. Bring up self-adapting multi-mode double-buffered GOP Graphics Driver + Console
        let gfx = unsafe { GfxDriver::init(bs, cfg.gfx_mode) };
        if let Some(ref g) = gfx {
            hub.pointer.set_bounds(g.width, g.height);
            hub.profile = DeviceHub::compute_adaptive_profile(
                &hub.devices,
                &caps,
                &pool,
                ram_mb,
                g.width,
                hub.pointer.available,
            );
        }
        let eff_scale = cfg.effective_ui_scale(&hub.profile);
        let gop_fb = gfx.as_ref().and_then(|g| g.active_framebuffer_range());
        let mut con = BareConsole::new(gfx, con_out, cfg.theme, eff_scale);
        con.present_mascot_splash("Zero-OS Bare-Metal AI Computer - Booting Ring-0 Drivers...");

        // 5a. Lazily load optional external RLE 16x16 CJK bitmap font (`\EFI\nanojsllm\font.bin`)
        let mut cjk_glyphs = 0usize;
        if let Some(vol) = boot_vol {
            if let Ok(font_bytes) = unsafe { esp_read_file(vol, "\\EFI\\nanojsllm\\font.bin") } {
                cjk_glyphs = con.load_cjk_font(&font_bytes);
            }
        }

        // 5b. Bring up Universal Multi-Vendor Bare-Metal GPU Accelerator (all PCIe 0x03/0x12 GPUs)
        let mut gpu_mgr = unsafe { BareGpuManager::discover(bs, gop_fb, cfg.gpu_mode) };

        // 6. Bring up self-adapting 3-tier Bare-Metal Audio Driver (Intel HDA + PIT PC Speaker)
        let mut audio = unsafe { AudioDriver::init(&hub, bs, &cfg.audio_mode, cfg.audio_volume) };
        if cfg.boot_chime {
            audio.play_boot_chime();
        }
        if con.gfx.is_some() && !bs.is_null() {
            let _ = unsafe { ((*bs).stall)(220_000) };
        }

        // 7. Restore RAMFS snapshot from ESP if present
        let mut ramfs = RamFs::new();
        let mut restored_ramfs = 0usize;
        if let Some(vol) = boot_vol {
            if let Ok(pak) = unsafe { esp_read_file(vol, RAMFS_ESP_PATH) } {
                if let Ok(n) = unpack_ramfs(&pak, &mut ramfs) {
                    restored_ramfs = n;
                }
            }
        }

        let use_avx2 = hub.profile.use_avx2;
        let use_f16c = hub.profile.use_f16c;
        let mut last_tps = 0.0f64;

        let refresh_hud = |con: &mut BareConsole,
                           cfg: &PersistentConfig,
                           gpu_mgr: &BareGpuManager,
                           audio: &AudioDriver,
                           model_label: &str,
                           kv_pos: usize,
                           kv_ctx: usize,
                           tps: f64| {
            let (live_b, _) = allocator_stats();
            let ram_pct = if ram_mb > 0 {
                (((live_b as u64) / (1024 * 1024)) * 100 / ram_mb).min(100) as usize
            } else {
                0
            };
            let kv_pct = if kv_ctx > 0 { (kv_pos * 100 / kv_ctx).min(100) } else { 0 };
            let res = con
                .gfx
                .as_ref()
                .map(|g| format!("{}x{}@{}", g.width, g.height, g.modes.iter().find(|m| m.index == g.active_mode).map(|m| m.format_name()).unwrap_or("GOP")))
                .unwrap_or_else(|| String::from("TEXT"));
            let title = format!(
                "NanoJSLLM-UEFI v2.0.0 | {} | {} | {}c AVX2:{} | {}",
                res,
                gpu_mgr.hud_badge(),
                if cfg.smp_enabled { pool.enabled_cpus } else { 1 },
                if use_avx2 { "ON" } else { "OFF" },
                if audio.muted { "MUTE" } else { "AUDIO" }
            );
            let status = format!(
                "Model: {} | KV:{:?} ({}/{}) | Last:{:.1} tok/s | Cfg:{} | /help",
                model_label, cfg.kv_quant, kv_pos, kv_ctx, tps, cfg.source_label
            );
            con.set_hud(&title, &status, ram_pct, kv_pct);
        };

        refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, "(booting...)", 0, 2048, last_tps);
        if con.gfx.is_none() {
            con.writeln("     .---.    ", TextRole::Accent);
            con.writeln("    ( o>o )   NanoJSLLM-UEFI Blue Bird Mascot", TextRole::Ok);
            con.writeln("    /)___(\\   ", TextRole::Accent);
        }
        con.writeln("======================================================================", TextRole::Accent);
        con.writeln("  NanoJSLLM-UEFI v2.0.0 - Self-Adapting Zero-OS Bare-Metal AI Computer", TextRole::Accent);
        con.writeln("  0 Linux | 0 Windows | 0 libc | 0 Chrome | Universal Multi-Vendor GPU", TextRole::Ok);
        con.writeln("======================================================================", TextRole::Accent);
        con.writeln(
            &format!(
                "RTC: {} | Boot RAMFS files restored: {} | CJK glyphs: {}",
                unsafe { read_rtc_string(rs) },
                restored_ramfs,
                cjk_glyphs
            ),
            TextRole::Muted,
        );
        con.writeln(&format_sysinfo(&caps, &pool, ram_mb, &hub, &input, &gpu_mgr, &audio, &cfg), TextRole::Normal);

        // 8. Auto-load preferred saved model (or first discovered model)
        con.writeln(
            &format!("\nDiscovered {} model(s) across {} UEFI volume(s):", models.len(), vols.len()),
            TextRole::Accent,
        );
        for (i, m) in models.iter().enumerate() {
            con.writeln(
                &format!("  [{}] vol{}:\\{} ({:.2} MB)", i, m.vol_idx, m.path, (m.size as f64) / 1_048_576.0),
                TextRole::Normal,
            );
        }

        let norm_path = |p: &str| -> String {
            p.replace('/', "\\").trim_start_matches('\\').to_ascii_lowercase()
        };
        let want_model = norm_path(&cfg.default_model);
        let pick_idx = if !want_model.is_empty() {
            models
                .iter()
                .position(|m| norm_path(&m.path) == want_model)
                .or(if models.is_empty() { None } else { Some(0) })
        } else if models.is_empty() {
            None
        } else {
            Some(0)
        };

        let mut loaded: Option<(BareModel, BareSession, String)> = None;
        if let Some(idx) = pick_idx {
            let dm = &models[idx];
            let eff_ctx = cfg.effective_ctx(&hub.profile);
            con.writeln(&format!("\nAuto-loading [{}] {} (ctx={}) ...", idx, dm.path, eff_ctx), TextRole::Warn);
            let t0 = rdtsc();
            match unsafe { load_model_entry(bs, vols[dm.vol_idx], &dm.path, eff_ctx, &mut con) } {
                Ok(m) => {
                        let ms = tsc_to_ms(rdtsc().saturating_sub(t0));
                        con.writeln(
                            &format!(
                                "Loaded '{}' ({}, L={} D={} H={}/{} V={} ctx={}) in {:.1} ms",
                                m.name, m.arch, m.n_layers, m.dim, m.heads, m.kv_heads, m.vocab, m.ctx_limit, ms
                            ),
                            TextRole::Ok,
                        );
                        match BareSession::try_new(&m, cfg.kv_quant) {
                            Ok(sess) => {
                                m.stage_into_gpu(&mut gpu_mgr);
                                if gpu_mgr.staged_tensor_count() > 0 {
                                    con.writeln(
                                        &format!(
                                            "GPU Staged: {} tensors ({:.2} MB) across {} ({})",
                                            gpu_mgr.staged_tensor_count(),
                                            (gpu_mgr.total_used_vram_bytes() as f64) / 1_048_576.0,
                                            gpu_mgr.hud_badge(),
                                            cfg.gpu_mode.name()
                                        ),
                                        TextRole::Ok,
                                    );
                                }
                                refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, &m.name, 0, sess.ctx, last_tps);
                                loaded = Some((m, sess, dm.path.clone()));
                            }
                            Err(e) => {
                                audio.play_error_beep();
                                con.writeln(&format!("KV cache allocation failed: {} (try /kv q8)", e), TextRole::Err);
                                refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, "(oom kv)", 0, 0, 0.0);
                            }
                        }
                    }
                    Err(e) => {
                        audio.play_error_beep();
                        con.writeln(&format!("Model load error: {}", e), TextRole::Err);
                        refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, "(load error)", 0, 0, 0.0);
                    }
                }
        } else {
            con.writeln("No .gguf/.photon models found. Place models in \\models\\ on your FAT32 USB.", TextRole::Warn);
            refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, "(no model)", 0, 0, 0.0);
        }

        let mut vm = NanoScriptVm::new();
        con.writeln("\nReady. Chat directly or type /help for Device/GFX/Audio/Config/Ring-0 commands.", TextRole::Ok);

        // 9. Interactive Bare-Metal OS Loop
        let hud_sync = |con: &mut BareConsole,
                        cfg: &PersistentConfig,
                        gpu_mgr: &BareGpuManager,
                        audio: &AudioDriver,
                        loaded: &Option<(BareModel, BareSession, String)>,
                        tps: f64| {
            if let Some((ref m, ref sess, _)) = *loaded {
                refresh_hud(con, cfg, gpu_mgr, audio, &m.name, sess.pos, sess.ctx, tps);
            } else {
                refresh_hud(con, cfg, gpu_mgr, audio, "(no model)", 0, 0, tps);
            }
        };

        loop {
            let ramfs_names: Vec<String> = ramfs.list().into_iter().map(|(n, _)| n).collect();
            let line = unsafe {
                read_line(
                    system_table,
                    &mut con,
                    &mut input,
                    &mut hub.pointer,
                    "nano-uefi> ",
                    models.len(),
                    &ramfs_names,
                )
            };
            let cmd = line.trim();
            if cmd.is_empty() {
                continue;
            }

            if cmd == "/help" {
                con.writeln("NanoJSLLM-UEFI Ring-0 Commands (Up/Down=History, Left/Right=Edit, Tab=Complete, Wheel/PgUp=Scroll):", TextRole::Accent);
                con.writeln("  /sys | /devices | /time     CPU/SIMD/RAM telemetry, full PCIe/NIC/USB/Input tree, RTC", TextRole::Normal);
                con.writeln("  /gpu [status|auto|vram|off|bench]  Universal Multi-Vendor Bare-Metal GPU & VRAM DMA", TextRole::Normal);
                con.writeln("  /usb [status|tree|rescan]   EFI_USB_IO live device tree & post-boot USB hot-plug rescan", TextRole::Normal);
                con.writeln("  /input [status|ps2 auto|direct|off|init-mouse|serial auto|on|off|leds C N S]  Kbd/Mouse/Touch/PS2", TextRole::Normal);
                con.writeln("  /gfx [modes|mode N|theme obsidian|warm|amber|next|scale 1|2]  Self-adapting display control", TextRole::Normal);
                con.writeln("  /audio [status|test|chime|mute|unmute|vol 0..100]             HDA + PIT audio control", TextRole::Normal);
                con.writeln("  /config | /save | /reload | /factory-reset                    Persist settings + RAMFS (ESP+NVRAM)", TextRole::Normal);
                con.writeln("  /models [rescan] | /load N | /kv f32|q8 | /temp F | /max N | /smp on|off | /reset", TextRole::Normal);
                con.writeln("  /bench | /ls | /cat F | /write F TXT | /rm F | /eval EXPR | /run F", TextRole::Normal);
                con.writeln("  /agent <goal>               Autonomous bare-metal LLM + Ring-0 hardware tools", TextRole::Normal);
                con.writeln("  /mascot | /hotload <path.efi> | /clear | /reboot | /shutdown", TextRole::Normal);
                continue;
            }
            if cmd == "/mascot" || cmd == "/bird" || cmd == "/logo" {
                con.writeln("  ( o>o )  NanoJSLLM Blue Bird Ring-0 Pixel Mascot (32x32 48-color zero-alloc)", TextRole::Accent);
                if con.gfx.is_none() {
                    con.writeln("  /)___(\\  Zero-OS Bare-Metal AI Computer", TextRole::Ok);
                }
                con.present_mascot_splash("Blue Bird Ring-0 Pixel Mascot  (type or click to continue)");
                audio.play_done_chime();
                continue;
            }
            if cmd == "/usb" || cmd.starts_with("/usb ") || cmd == "/models rescan" {
                let arg = if cmd == "/models rescan" {
                    "rescan"
                } else {
                    cmd.strip_prefix("/usb").unwrap_or("").trim()
                };
                if arg.is_empty() || arg.eq_ignore_ascii_case("status") || arg.eq_ignore_ascii_case("tree") {
                    con.writeln(
                        &input.usb.status_report(hub.count_class(DeviceClass::UsbHost)),
                        TextRole::Normal,
                    );
                } else if arg.eq_ignore_ascii_case("rescan") {
                    let (reconn, prev_u, new_u) = unsafe { input.usb.hotplug_rescan(bs) };
                    unsafe { input.kbd.rescan(system_table) };
                    input.ps2.uefi_conin_present = input.kbd.has_uefi_conin();
                    unsafe { hub.pointer.rescan_handles(bs) };
                    if let Some(ref g) = con.gfx {
                        hub.pointer.set_bounds(g.width, g.height);
                    }
                    let (new_vols, new_models) = unsafe { discover_models(bs) };
                    vols = new_vols;
                    models = new_models;
                    boot_vol = unsafe { resolve_boot_volume(bs, image_handle) }
                        .filter(|p| vols.contains(p))
                        .or_else(|| boot_vol.filter(|p| vols.contains(p)))
                        .or_else(|| vols.first().copied());
                    con.writeln(
                        &format!(
                            "USB Hot-Plug Rescan complete: reconnected {} USB host controller(s) | USB devices: {} -> {} | Pointer(Simple={}, Abs={}) | Volumes={} | Models={}",
                            reconn,
                            prev_u,
                            new_u,
                            hub.pointer.simple_count,
                            hub.pointer.abs_count,
                            vols.len(),
                            models.len()
                        ),
                        TextRole::Ok,
                    );
                    for (i, m) in models.iter().enumerate() {
                        con.writeln(
                            &format!(
                                "  [{}] vol{}:\\{} ({:.2} MB)",
                                i,
                                m.vol_idx,
                                m.path,
                                (m.size as f64) / 1_048_576.0
                            ),
                            TextRole::Normal,
                        );
                    }
                } else {
                    con.writeln("Usage: /usb [status | tree | rescan]", TextRole::Warn);
                }
                continue;
            }
            if cmd == "/input" || cmd.starts_with("/input ") {
                let arg = cmd.strip_prefix("/input").unwrap_or("").trim();
                if arg.is_empty() || arg.eq_ignore_ascii_case("status") {
                    con.writeln(
                        &input.status_report(&hub.pointer, hub.count_class(DeviceClass::UsbHost)),
                        TextRole::Normal,
                    );
                } else if let Some(ps_arg) = arg.strip_prefix("ps2 ") {
                    let p = ps_arg.trim();
                    if p.eq_ignore_ascii_case("auto") {
                        input.ps2.mode = Ps2Mode::Auto;
                        con.writeln("PS/2 i8042 mode = auto (cooperative with UEFI ConIn/SimplePointer).", TextRole::Ok);
                    } else if p.eq_ignore_ascii_case("direct") {
                        if input.ps2.present {
                            input.ps2.mode = Ps2Mode::Direct;
                            con.writeln("PS/2 i8042 mode = direct Ring-0 port 0x60/0x64 polling enabled.", TextRole::Ok);
                        } else {
                            con.writeln("No i8042 PS/2 controller detected on port 0x64 (0xFF legacy-free system).", TextRole::Warn);
                        }
                    } else if p.eq_ignore_ascii_case("off") {
                        input.ps2.mode = Ps2Mode::Off;
                        con.writeln("PS/2 i8042 direct port polling disabled.", TextRole::Ok);
                    } else if p.eq_ignore_ascii_case("init-mouse") {
                        match unsafe { input.ps2.init_direct_aux_mouse() } {
                            Ok(msg) => {
                                hub.pointer.available = true;
                                con.writeln(msg, TextRole::Ok);
                            }
                            Err(e) => con.writeln(e, TextRole::Err),
                        }
                    } else {
                        con.writeln("Usage: /input ps2 [auto | direct | off | init-mouse]", TextRole::Warn);
                    }
                } else if let Some(ser_arg) = arg.strip_prefix("serial ") {
                    let s = ser_arg.trim();
                    if s.eq_ignore_ascii_case("auto") {
                        input.kbd.serial_mode = SerialRxMode::Auto;
                        con.writeln("COM1 UART RX mode = auto.", TextRole::Ok);
                    } else if s.eq_ignore_ascii_case("on") {
                        input.kbd.serial_mode = SerialRxMode::On;
                        con.writeln("COM1 UART RX (0x3F8 UTF-8/VT100) forced ON.", TextRole::Ok);
                    } else if s.eq_ignore_ascii_case("off") {
                        input.kbd.serial_mode = SerialRxMode::Off;
                        con.writeln("COM1 UART RX forced OFF.", TextRole::Ok);
                    } else {
                        con.writeln("Usage: /input serial [auto | on | off]", TextRole::Warn);
                    }
                } else if let Some(led_arg) = arg.strip_prefix("leds ") {
                    let mut it = led_arg.split_whitespace();
                    let caps = it.next().map(|s| s == "1" || s.eq_ignore_ascii_case("on")).unwrap_or(false);
                    let num = it.next().map(|s| s == "1" || s.eq_ignore_ascii_case("on")).unwrap_or(false);
                    let scrl = it.next().map(|s| s == "1" || s.eq_ignore_ascii_case("on")).unwrap_or(false);
                    if unsafe { input.kbd.set_leds(caps, num, scrl) } {
                        con.writeln(
                            &format!("Keyboard LEDs updated: Caps={} Num={} Scroll={}", caps, num, scrl),
                            TextRole::Ok,
                        );
                    } else {
                        con.writeln("EFI_SIMPLE_TEXT_INPUT_EX_PROTOCOL SetState unavailable on this firmware.", TextRole::Warn);
                    }
                } else {
                    con.writeln("Usage: /input [status | ps2 auto|direct|off|init-mouse | serial auto|on|off | leds C N S]", TextRole::Warn);
                }
                continue;
            }
            if cmd == "/gpu" || cmd.starts_with("/gpu ") {
                let arg = cmd.strip_prefix("/gpu").unwrap_or("").trim();
                if arg.is_empty() || arg.eq_ignore_ascii_case("status") {
                    con.writeln(&gpu_mgr.status_report(), TextRole::Normal);
                } else if arg.eq_ignore_ascii_case("bench") {
                    let p = if cfg.smp_enabled { &pool } else { &single_pool };
                    con.writeln(&gpu_mgr.run_benchmark(p, use_avx2, use_f16c), TextRole::Ok);
                } else if let Some(next_mode) = GpuMode::try_from_name(arg) {
                    cfg.gpu_mode = next_mode;
                    gpu_mgr.mode = next_mode;
                    if next_mode == GpuMode::Off {
                        gpu_mgr.evict_all();
                    } else if let Some((ref m, _, _)) = loaded {
                        // Avoid redundant PCIe re-upload when toggling Auto <-> Vram on an already-staged model
                        if gpu_mgr.staged_tensor_count() == 0 || gpu_mgr.staged_model_name != m.name {
                            m.stage_into_gpu(&mut gpu_mgr);
                        }
                    }
                    hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                    con.writeln(
                        &format!(
                            "GPU mode = '{}' ({} | staged {} tensors, {:.2} MB; run /save to persist).",
                            cfg.gpu_mode.name(),
                            gpu_mgr.hud_badge(),
                            gpu_mgr.staged_tensor_count(),
                            (gpu_mgr.total_used_vram_bytes() as f64) / 1_048_576.0
                        ),
                        TextRole::Ok,
                    );
                } else {
                    con.writeln("Usage: /gpu [status | auto | vram | off | bench]", TextRole::Warn);
                }
                continue;
            }
            if cmd == "/clear" {
                con.clear();
                continue;
            }
            if cmd == "/time" {
                con.writeln(&format!("Hardware RTC: {}", unsafe { read_rtc_string(rs) }), TextRole::Ok);
                continue;
            }
            if cmd == "/sys" {
                con.writeln(&format_sysinfo(&caps, &pool, ram_mb, &hub, &input, &gpu_mgr, &audio, &cfg), TextRole::Normal);
                continue;
            }
            if cmd == "/devices" || cmd == "/pci" {
                con.writeln(&format_devices(&hub, &input), TextRole::Normal);
                continue;
            }
            if cmd == "/config" {
                con.writeln(&format!("[Config Source: {}]\n{}", cfg.source_label, cfg.serialize_ini()), TextRole::Normal);
                continue;
            }
            if cmd == "/save" {
                if let Some((_, _, ref mpath)) = loaded {
                    cfg.default_model = mpath.clone();
                }
                let live_boot_vol = boot_vol.filter(|&v| unsafe { is_sfs_alive(bs, v) });
                let (esp_ok, nvram_ok) = unsafe { cfg.save_to_uefi(live_boot_vol, rs) };
                let mut ramfs_ok = false;
                if let Some(vol) = live_boot_vol {
                    let pak = pack_ramfs(&ramfs);
                    ramfs_ok = unsafe { esp_write_file(vol, RAMFS_ESP_PATH, &pak) }.is_ok();
                }
                con.writeln(
                    &format!(
                        "Saved settings: ESP config.ini={} | UEFI NVRAM={} | RAMFS snapshot={}",
                        if esp_ok { "OK" } else { "SKIP" },
                        if nvram_ok { "OK" } else { "SKIP" },
                        if ramfs_ok { "OK" } else { "SKIP" }
                    ),
                    if esp_ok || nvram_ok { TextRole::Ok } else { TextRole::Warn },
                );
                cfg.source_label = match (esp_ok, nvram_ok) {
                    (true, true) => String::from("ESP+NVRAM"),
                    (true, false) => String::from("ESP"),
                    (false, true) => String::from("UEFI-NVRAM"),
                    (false, false) => cfg.source_label.clone(),
                };
                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                audio.play_done_chime();
                continue;
            }
            if cmd == "/reload" {
                let prev_kv = cfg.kv_quant;
                let live_boot_vol = boot_vol.filter(|&v| unsafe { is_sfs_alive(bs, v) });
                cfg = PersistentConfig::from_adaptive_profile(&hub.profile);
                unsafe { cfg.load_from_uefi(live_boot_vol, rs) };
                let target_mode = cfg.gfx_mode.or_else(|| {
                    con.gfx
                        .as_ref()
                        .and_then(|g| choose_best_mode(&g.modes, g.active_mode))
                });
                let mut did_evict = false;
                if let Some(m_idx) = target_mode {
                    let will_change = con.gfx.as_ref().map(|g| g.active_mode != m_idx).unwrap_or(false);
                    if will_change {
                        gpu_mgr.evict_all();
                        did_evict = true;
                        let gop_changed = con.gfx.as_mut().map(|g| unsafe { g.set_mode(m_idx) }).unwrap_or(false);
                        if gop_changed {
                            if let Some(ref g) = con.gfx {
                                hub.pointer.set_bounds(g.width, g.height);
                                hub.profile = DeviceHub::compute_adaptive_profile(
                                    &hub.devices,
                                    &caps,
                                    &pool,
                                    ram_mb,
                                    g.width,
                                    hub.pointer.available,
                                );
                            }
                            con.recalc_layout();
                        }
                    }
                }
                gpu_mgr.mode = cfg.gpu_mode;
                if did_evict {
                    let prim_fb = con.gfx.as_ref().and_then(|g| g.active_framebuffer_range());
                    let all_fbs = unsafe { collect_all_gop_framebuffers(bs, prim_fb) };
                    gpu_mgr.on_gop_list_changed(&all_fbs);
                }
                if cfg.gpu_mode == GpuMode::Off {
                    gpu_mgr.evict_all();
                } else if let Some((ref m, _, _)) = loaded {
                    if gpu_mgr.staged_tensor_count() == 0 || gpu_mgr.staged_model_name != m.name {
                        m.stage_into_gpu(&mut gpu_mgr);
                    }
                }
                con.set_theme(cfg.theme);
                con.set_scale(cfg.effective_ui_scale(&hub.profile));
                audio.set_volume(cfg.audio_volume);
                audio.set_muted(cfg.audio_mode.eq_ignore_ascii_case("off"));
                if cfg.kv_quant != prev_kv {
                    if let Some((ref m, ref mut sess, _)) = loaded {
                        match BareSession::try_new(m, cfg.kv_quant) {
                            Ok(new_s) => *sess = new_s,
                            Err(e) => {
                                cfg.kv_quant = prev_kv;
                                con.writeln(&format!("KV re-alloc failed (kept {:?}): {}", prev_kv, e), TextRole::Err);
                            }
                        }
                    }
                }
                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                con.writeln(&format!("Reloaded configuration from {}", cfg.source_label), TextRole::Ok);
                continue;
            }
            if cmd == "/factory-reset" {
                let prev_kv = cfg.kv_quant;
                let live_boot_vol = boot_vol.filter(|&v| unsafe { is_sfs_alive(bs, v) });
                unsafe { PersistentConfig::clear_uefi(live_boot_vol, rs) };
                let best_m = con
                    .gfx
                    .as_ref()
                    .and_then(|g| choose_best_mode(&g.modes, g.active_mode));
                let mut did_evict = false;
                if let Some(m_idx) = best_m {
                    if con.gfx.as_ref().map(|g| g.active_mode != m_idx).unwrap_or(false) {
                        gpu_mgr.evict_all();
                        did_evict = true;
                        if con.gfx.as_mut().map(|g| unsafe { g.set_mode(m_idx) }).unwrap_or(false) {
                            if let Some(ref g) = con.gfx {
                                hub.pointer.set_bounds(g.width, g.height);
                                hub.profile = DeviceHub::compute_adaptive_profile(
                                    &hub.devices,
                                    &caps,
                                    &pool,
                                    ram_mb,
                                    g.width,
                                    hub.pointer.available,
                                );
                            }
                            con.recalc_layout();
                        }
                    }
                }
                cfg = PersistentConfig::from_adaptive_profile(&hub.profile);
                gpu_mgr.mode = cfg.gpu_mode;
                if did_evict {
                    let prim_fb = con.gfx.as_ref().and_then(|g| g.active_framebuffer_range());
                    let all_fbs = unsafe { collect_all_gop_framebuffers(bs, prim_fb) };
                    gpu_mgr.on_gop_list_changed(&all_fbs);
                }
                if let Some((ref m, _, _)) = loaded {
                    if gpu_mgr.staged_tensor_count() == 0 || gpu_mgr.staged_model_name != m.name {
                        m.stage_into_gpu(&mut gpu_mgr);
                    }
                }
                con.set_theme(cfg.theme);
                con.set_scale(cfg.effective_ui_scale(&hub.profile));
                audio.set_volume(cfg.audio_volume);
                audio.set_muted(false);
                if cfg.kv_quant != prev_kv {
                    if let Some((ref m, ref mut sess, _)) = loaded {
                        if let Ok(new_s) = BareSession::try_new(m, cfg.kv_quant) {
                            *sess = new_s;
                        }
                    }
                }
                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                con.writeln("Factory reset complete (ESP config + NVRAM cleared; auto-adapted defaults active).", TextRole::Ok);
                continue;
            }
            if cmd == "/gfx" || cmd.starts_with("/gfx ") {
                let arg = cmd.strip_prefix("/gfx").unwrap_or("").trim();
                if arg.is_empty() || arg == "modes" {
                    let gfx_report = con.gfx.as_ref().map(|g| {
                        let hdr = format!(
                            "Active GOP Mode #{}: {}x{} stride={} fmt={} | Theme={} | Scale={}x",
                            g.active_mode,
                            g.width,
                            g.height,
                            g.stride,
                            g.modes
                                .iter()
                                .find(|m| m.index == g.active_mode)
                                .map(|m| m.format_name())
                                .unwrap_or("GOP"),
                            con.theme.name(),
                            con.scale
                        );
                        let list: Vec<String> = g
                            .modes
                            .iter()
                            .map(|m| {
                                let mark = if m.index == g.active_mode { "*" } else { " " };
                                format!(
                                    "  {} Mode {:2}: {}x{} ({})",
                                    mark,
                                    m.index,
                                    m.width,
                                    m.height,
                                    m.format_name()
                                )
                            })
                            .collect();
                        (hdr, list)
                    });
                    if let Some((hdr, list)) = gfx_report {
                        con.writeln(&hdr, TextRole::Accent);
                        for line in list {
                            con.writeln(&line, TextRole::Normal);
                        }
                    } else {
                        con.writeln("Running in UEFI SimpleTextOutput mode (no GOP framebuffer).", TextRole::Warn);
                    }
                } else if let Some(ms) = arg.strip_prefix("mode ") {
                    if let Ok(idx) = ms.trim().parse::<u32>() {
                        // Evict staged GPU VRAM tensors BEFORE resizing GOP framebuffer, then re-carve all GOPs & re-stage!
                        gpu_mgr.evict_all();
                        let ok = con.gfx.as_mut().map(|g| unsafe { g.set_mode(idx) }).unwrap_or(false);
                        let prim_fb = con.gfx.as_ref().and_then(|g| g.active_framebuffer_range());
                        let all_fbs = unsafe { collect_all_gop_framebuffers(bs, prim_fb) };
                        gpu_mgr.on_gop_list_changed(&all_fbs);
                        if let Some((ref m, _, _)) = loaded {
                            m.stage_into_gpu(&mut gpu_mgr);
                        }
                        if ok {
                            cfg.gfx_mode = Some(idx);
                            if let Some(ref g) = con.gfx {
                                hub.pointer.set_bounds(g.width, g.height);
                                hub.profile = DeviceHub::compute_adaptive_profile(
                                    &hub.devices,
                                    &caps,
                                    &pool,
                                    ram_mb,
                                    g.width,
                                    hub.pointer.available,
                                );
                            }
                            con.recalc_layout();
                            con.full_redraw();
                            hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                            con.writeln(&format!("Switched live to GOP Mode #{} (run /save to persist).", idx), TextRole::Ok);
                        } else {
                            hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                            con.writeln("Failed to switch GOP mode.", TextRole::Err);
                        }
                    }
                } else if let Some(ts) = arg.strip_prefix("theme ") {
                    let t_arg = ts.trim();
                    cfg.theme = if t_arg.eq_ignore_ascii_case("next") {
                        match con.theme {
                            ThemeId::Obsidian => ThemeId::WarmStone,
                            ThemeId::WarmStone => ThemeId::Amber,
                            ThemeId::Amber => ThemeId::Obsidian,
                        }
                    } else {
                        ThemeId::from_name(t_arg)
                    };
                    con.set_theme(cfg.theme);
                    con.writeln(&format!("Theme set to '{}' (run /save to persist).", cfg.theme.name()), TextRole::Ok);
                } else if let Some(sc) = arg.strip_prefix("scale ") {
                    if let Ok(v) = sc.trim().parse::<usize>() {
                        cfg.ui_scale = v.clamp(1, 2);
                        con.set_scale(cfg.ui_scale);
                        con.writeln(&format!("UI scale set to {}x (run /save to persist).", cfg.ui_scale), TextRole::Ok);
                    }
                }
                continue;
            }
            if cmd == "/audio" || cmd.starts_with("/audio ") {
                let arg = cmd.strip_prefix("/audio").unwrap_or("").trim();
                if arg.is_empty() || arg == "status" {
                    con.writeln(&audio.status_report(), TextRole::Normal);
                } else if arg == "test" || arg == "chime" {
                    con.writeln("Playing bare-metal audio chime...", TextRole::Ok);
                    audio.play_boot_chime();
                } else if arg == "mute" {
                    audio.set_muted(true);
                    cfg.audio_mode = String::from("off");
                    hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                    con.writeln("Audio muted (run /save to persist).", TextRole::Ok);
                } else if arg == "unmute" {
                    audio.set_muted(false);
                    cfg.audio_mode = String::from("auto");
                    hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                    con.writeln("Audio unmuted (run /save to persist).", TextRole::Ok);
                    audio.play_done_chime();
                } else if let Some(vs) = arg.strip_prefix("vol ") {
                    if let Ok(v) = vs.trim().parse::<u8>() {
                        cfg.audio_volume = v.min(100);
                        audio.set_volume(cfg.audio_volume);
                        hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                        con.writeln(&format!("Audio volume = {}%", cfg.audio_volume), TextRole::Ok);
                    }
                } else if let Some(bs_arg) = arg.strip_prefix("beep ") {
                    let mut it = bs_arg.split_whitespace();
                    let hz = it.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(880);
                    let ms = it.next().and_then(|s| s.parse::<u32>().ok()).unwrap_or(100);
                    audio.play_tone(hz, ms.min(2000));
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/smp ") {
                cfg.smp_enabled = matches!(arg.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true");
                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                con.writeln(&format!("Bare-metal SMP = {}", if cfg.smp_enabled { "ON" } else { "OFF" }), TextRole::Ok);
                continue;
            }
            if cmd == "/bench" {
                let p = if cfg.smp_enabled { &pool } else { &single_pool };
                con.writeln(&run_gemv_bench(p, use_avx2, use_f16c), TextRole::Ok);
                continue;
            }
            if cmd == "/models" {
                for (i, m) in models.iter().enumerate() {
                    con.writeln(
                        &format!("  [{}] vol{}:\\{} ({:.2} MB)", i, m.vol_idx, m.path, (m.size as f64) / 1_048_576.0),
                        TextRole::Normal,
                    );
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/load ") {
                if let Ok(idx) = arg.trim().parse::<usize>() {
                    if let Some(dm) = models.get(idx) {
                        let eff_ctx = cfg.effective_ctx(&hub.profile);
                        con.writeln(&format!("Loading [{}] {} ...", idx, dm.path), TextRole::Warn);
                        gpu_mgr.evict_all();
                        loaded = None;
                        let t0 = rdtsc();
                        let load_res = unsafe { load_model_entry(bs, vols[dm.vol_idx], &dm.path, eff_ctx, &mut con) };
                        match load_res {
                            Ok(m) => {
                                let ms = tsc_to_ms(rdtsc().saturating_sub(t0));
                                con.writeln(&format!("Loaded '{}' in {:.1} ms", m.name, ms), TextRole::Ok);
                                match BareSession::try_new(&m, cfg.kv_quant) {
                                    Ok(sess) => {
                                        m.stage_into_gpu(&mut gpu_mgr);
                                        if gpu_mgr.staged_tensor_count() > 0 {
                                            con.writeln(
                                                &format!(
                                                    "GPU Staged: {} tensors ({:.2} MB) -> {}",
                                                    gpu_mgr.staged_tensor_count(),
                                                    (gpu_mgr.total_used_vram_bytes() as f64) / 1_048_576.0,
                                                    gpu_mgr.hud_badge()
                                                ),
                                                TextRole::Ok,
                                            );
                                        }
                                        refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, &m.name, 0, sess.ctx, last_tps);
                                        loaded = Some((m, sess, dm.path.clone()));
                                        audio.play_done_chime();
                                    }
                                    Err(e) => {
                                        audio.play_error_beep();
                                        hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                                        con.writeln(&format!("KV allocation error: {}", e), TextRole::Err);
                                    }
                                }
                            }
                            Err(e) => {
                                audio.play_error_beep();
                                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                                con.writeln(&format!("Load error: {}", e), TextRole::Err);
                            }
                        }
                    } else {
                        con.writeln("Model index out of range.", TextRole::Err);
                    }
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/kv ") {
                let prev_kv = cfg.kv_quant;
                let next_kv = if arg.trim().eq_ignore_ascii_case("q8") {
                    KvQuant::Q8
                } else if arg.trim().eq_ignore_ascii_case("f32") {
                    KvQuant::F32
                } else {
                    con.writeln("Usage: /kv f32 | /kv q8", TextRole::Warn);
                    continue;
                };
                if let Some((ref m, ref mut sess, _)) = loaded {
                    match BareSession::try_new(m, next_kv) {
                        Ok(new_s) => {
                            cfg.kv_quant = next_kv;
                            *sess = new_s;
                        }
                        Err(e) => {
                            cfg.kv_quant = prev_kv;
                            con.writeln(&format!("KV allocation failed (kept {:?}): {}", prev_kv, e), TextRole::Err);
                            continue;
                        }
                    }
                } else {
                    cfg.kv_quant = next_kv;
                }
                hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                con.writeln(&format!("KV cache = {:?} (run /save to persist)", cfg.kv_quant), TextRole::Ok);
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/max ") {
                if let Ok(n) = arg.trim().parse::<usize>() {
                    cfg.max_tokens = n.clamp(1, 4096);
                    con.writeln(&format!("max_tokens = {}", cfg.max_tokens), TextRole::Ok);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/temp ") {
                if let Ok(t) = arg.trim().parse::<f32>() {
                    if t.is_finite() {
                        cfg.temp = t.clamp(0.0, 2.0);
                        con.writeln(&format!("temperature = {:.2}", cfg.temp), TextRole::Ok);
                    } else {
                        con.writeln("Invalid temperature (must be finite).", TextRole::Err);
                    }
                }
                continue;
            }
            if cmd == "/reset" {
                if let Some((ref m, ref mut sess, _)) = loaded {
                    sess.reset();
                    refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, &m.name, 0, sess.ctx, last_tps);
                    con.writeln("KV cache cleared.", TextRole::Ok);
                }
                continue;
            }
            if cmd == "/ls" {
                for (name, sz) in ramfs.list() {
                    con.writeln(&format!("  /ram/{} ({} B)", name, sz), TextRole::Normal);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/cat ") {
                if let Some(data) = ramfs.read(arg.trim()) {
                    con.writeln(&String::from_utf8_lossy(data), TextRole::Normal);
                } else {
                    con.writeln("Not found in RAMFS.", TextRole::Err);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/write ") {
                let trimmed = arg.trim_start();
                if let Some(sp) = trimmed.find(' ') {
                    let fname = trimmed[..sp].trim().trim_start_matches('/');
                    if !fname.is_empty() {
                        ramfs.write(fname, trimmed[sp + 1..].as_bytes());
                        con.writeln("Written to RAMFS (run /save to persist snapshot to ESP).", TextRole::Ok);
                    } else {
                        con.writeln("Usage: /write <filename> <text>", TextRole::Err);
                    }
                } else {
                    con.writeln("Usage: /write <filename> <text>", TextRole::Err);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/rm ") {
                if ramfs.remove(arg.trim()) {
                    con.writeln("Removed from RAMFS.", TextRole::Ok);
                } else {
                    con.writeln("Not found.", TextRole::Err);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/eval ") {
                match vm.eval_script(arg) {
                    Ok(res) => con.writeln(&format!("=> {}", res), TextRole::Ok),
                    Err(e) => con.writeln(&format!("VM Error: {}", e), TextRole::Err),
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/run ") {
                if let Some(data) = ramfs.read(arg.trim()) {
                    let code = String::from_utf8_lossy(data).into_owned();
                    match vm.eval_script(&code) {
                        Ok(res) => con.writeln(&res, TextRole::Ok),
                        Err(e) => con.writeln(&format!("VM Error: {}", e), TextRole::Err),
                    }
                } else {
                    con.writeln("Script not found in RAMFS.", TextRole::Err);
                }
                continue;
            }
            if let Some(arg) = cmd.strip_prefix("/hotload ") {
                let path = arg.trim();
                if bs.is_null() {
                    con.writeln("BootServices unavailable for /hotload.", TextRole::Err);
                    continue;
                }
                let Some(vol) = boot_vol.filter(|&v| unsafe { is_sfs_alive(bs, v) }) else {
                    con.writeln("No connected boot ESP volume available for /hotload (run /usb rescan).", TextRole::Err);
                    continue;
                };
                match unsafe { read_large_file(bs, vol, path) } {
                    Ok(buf) => {
                        let mut child: Handle = core::ptr::null_mut();
                        let st = unsafe {
                            ((*bs).load_image)(
                                false,
                                image_handle,
                                core::ptr::null(),
                                buf.as_ptr() as *const c_void,
                                buf.len(),
                                &mut child,
                            )
                        };
                        if !is_err(st) && !child.is_null() {
                            con.writeln(&format!("Hot-reloading {} at Ring-0...", path), TextRole::Ok);
                            // Evict VRAM before handing control to child EFI image (which may switch GOP modes)
                            gpu_mgr.evict_all();
                            let prev_fb = con.gfx.as_ref().and_then(|g| g.active_framebuffer_range());
                            let mut exit_sz = 0usize;
                            let mut exit_data: *mut u16 = core::ptr::null_mut();
                            let sst = unsafe { ((*bs).start_image)(child, &mut exit_sz, &mut exit_data) };
                            if !exit_data.is_null() {
                                let _ = unsafe { ((*bs).free_pool)(exit_data as *mut u8) };
                            }
                            if is_err(sst) {
                                // Detach any compute protocol BEFORE unloading failed driver image to prevent dangling fn ptrs
                                unsafe { gpu_mgr.attach_compute_protocol(core::ptr::null_mut()) };
                                let _ = unsafe { ((*bs).unload_image)(child) };
                                let _ = unsafe { gpu_mgr.probe_compute_protocol(bs) };
                            } else {
                                // Per UEFI 2.10 §7.4, EFI_APPLICATION images auto-unload on StartImage return;
                                // only probe new compute protocols if `child` remains resident as a loaded EFI_DRIVER!
                                let mut li_chk: *mut c_void = core::ptr::null_mut();
                                let still_resident = !is_err(unsafe {
                                    ((*bs).handle_protocol)(
                                        child,
                                        &GUID_LOADED_IMAGE_PROTOCOL,
                                        &mut li_chk,
                                    )
                                }) && !li_chk.is_null();
                                if still_resident && unsafe { gpu_mgr.probe_compute_protocol(bs) } {
                                    con.writeln(
                                        &format!(
                                            "Attached hotloaded EFI GPU compute driver: {}",
                                            gpu_mgr.compute_proto_name
                                        ),
                                        TextRole::Ok,
                                    );
                                }
                            }
                            // Re-sync GOP display & re-carve GPU VRAM apertures in case child changed video mode
                            if let Some(ref mut g) = con.gfx {
                                let _ = unsafe { g.resync_from_firmware() };
                                hub.pointer.set_bounds(g.width, g.height);
                            }
                            con.recalc_layout();
                            let cur_fb = con.gfx.as_ref().and_then(|g| g.active_framebuffer_range());
                            if cur_fb != prev_fb {
                                let all_fbs = unsafe { collect_all_gop_framebuffers(bs, cur_fb) };
                                gpu_mgr.on_gop_list_changed(&all_fbs);
                            }
                            if gpu_mgr.mode != GpuMode::Off {
                                if let Some((ref m, _, _)) = loaded {
                                    m.stage_into_gpu(&mut gpu_mgr);
                                }
                            }
                            con.full_redraw();
                            hud_sync(&mut con, &cfg, &gpu_mgr, &audio, &loaded, last_tps);
                            if is_err(sst) {
                                con.writeln(&format!("Child EFI returned error (0x{:X})", sst), TextRole::Err);
                            } else {
                                con.writeln("Returned cleanly from child EFI image.", TextRole::Ok);
                            }
                        } else {
                            con.writeln(&format!("EFI LoadImage failed (0x{:X})", st), TextRole::Err);
                        }
                    }
                    Err(e) => con.writeln(&e, TextRole::Err),
                }
                continue;
            }
            if cmd == "/reboot" && !rs.is_null() {
                unsafe { ((*rs).reset_system)(RESET_COLD, 0, 0, core::ptr::null()) };
            }
            if cmd == "/shutdown" && !rs.is_null() {
                unsafe { ((*rs).reset_system)(RESET_SHUTDOWN, 0, 0, core::ptr::null()) };
            }

            // Chat or Multi-Step Autonomous Ring-0 ReAct Agent Mode (with FSM Grammar + Persistent KV)
            if cmd == "/agent" {
                con.writeln("Usage: /agent <goal>  (autonomous multi-step Ring-0 ReAct agent)", TextRole::Warn);
                continue;
            }
            let (is_agent, user_prompt) = if let Some(goal) = cmd.strip_prefix("/agent ") {
                let g = goal.trim();
                if g.is_empty() {
                    con.writeln("Usage: /agent <goal>", TextRole::Warn);
                    continue;
                }
                (true, g)
            } else if cmd.starts_with('/') {
                con.writeln("Unknown or incomplete slash command. Type /help for commands.", TextRole::Warn);
                continue;
            } else {
                (false, cmd)
            };

            let Some((ref m, ref mut sess, _)) = loaded else {
                con.writeln("No model loaded. Use /models and /load <idx>.", TextRole::Warn);
                continue;
            };

            let sys_prompt = if is_agent {
                "You are NanoJSLLM-UEFI running directly on bare-metal hardware with NO OS. You may call [TOOL:sysinfo], [TOOL:devices], [TOOL:gpu], [TOOL:usb], [TOOL:input], [TOOL:audio], [TOOL:time], [TOOL:bench], [TOOL:ls], [TOOL:eval <expr>] directly at Ring-0. After receiving [TOOL_RESULT], reason and answer concisely."
            } else {
                cfg.system_prompt.as_str()
            };
            // Preserve multi-turn KV cache across chat turns (auto-reset only for fresh /agent goals or >85% full KV)
            if is_agent || sess.pos * 100 >= sess.ctx.saturating_mul(85) {
                sess.reset();
            }
            let agent_grammar = if is_agent {
                Some(Ring0ToolGrammar::from_vocab_checked(
                    m.vocab,
                    |id| m.tok.decode_token_bytes(id),
                    |id| m.tok.is_special(id),
                ))
            } else {
                None
            };
            let gen_cfg = cfg.to_gen_config();
            let active_pool = if cfg.smp_enabled { &pool } else { &single_pool };
            let max_react_steps = if is_agent { 6usize } else { 1usize };
            let mut next_turn_text = if sess.pos == 0 {
                m.tok.format_chat(sys_prompt, user_prompt)
            } else {
                format!("\nUser: {}\nAssistant:", user_prompt)
            };
            let mut add_bos = sess.pos == 0;

            for react_step in 0..max_react_steps {
                let mut ptoks = m.tok.encode(&next_turn_text, add_bos);
                if sess.pos > 0 && sess.pos.saturating_add(ptoks.len()).saturating_add(16) > sess.ctx {
                    if !is_agent {
                        sess.reset();
                        next_turn_text = m.tok.format_chat(sys_prompt, user_prompt);
                        ptoks = m.tok.encode(&next_turn_text, true);
                    } else {
                        con.writeln("[ReAct] KV context budget reached before tool feedback; stopping loop.", TextRole::Warn);
                        break;
                    }
                }
                add_bos = false;
                let mut mask_closure = |logits: &mut [f32], generated: &str| {
                    if let Some(ref g) = agent_grammar {
                        let _ = g.apply_mask(logits, generated);
                    }
                };
                let t0 = rdtsc();
                let mut streamed_step = String::new();
                // Keep TPL at TPL_APPLICATION so StartupAllAPs, GOP.Blt, and USB keyboard Esc/Ctrl+C abort stay responsive.
                // In /agent mode, halt immediately upon closing `]` of `[TOOL:...]` so the model cannot hallucinate fake [TOOL_RESULT]s!
                let (reply, ngen) = sess.generate_with_gpu_masked(
                    m,
                    active_pool,
                    Some(&mut gpu_mgr),
                    &ptoks,
                    &gen_cfg,
                    use_avx2,
                    use_f16c,
                    if agent_grammar.is_some() { Some(&mut mask_closure) } else { None },
                    |piece| {
                        con.write_role(piece, TextRole::Normal);
                        if is_agent {
                            streamed_step.push_str(piece);
                            if extract_ring0_tool(&streamed_step).is_some() {
                                return false;
                            }
                        }
                        !unsafe { input.kbd.poll_abort(&mut input.ps2) }
                    },
                );
                let elapsed_ms = tsc_to_ms(rdtsc().saturating_sub(t0)).max(0.01);
                last_tps = (ngen as f64) / (elapsed_ms / 1000.0);
                con.writeln(
                    &format!(
                        "\n[{} tok in {:.1} ms | {:.2} tok/s | {}]",
                        ngen,
                        elapsed_ms,
                        last_tps,
                        gpu_mgr.hud_badge()
                    ),
                    TextRole::Muted,
                );
                refresh_hud(&mut con, &cfg, &gpu_mgr, &audio, &m.name, sess.pos, sess.ctx, last_tps);

                if !is_agent {
                    break;
                }
                let Some((tname, targ)) = extract_ring0_tool(&reply) else {
                    break;
                };
                con.writeln(
                    &format!("[Ring-0 ReAct {}/{}] {} {}", react_step + 1, max_react_steps, tname, targ),
                    TextRole::Accent,
                );
                let tool_out = match tname.as_str() {
                    "sysinfo" => format_sysinfo(&caps, &pool, ram_mb, &hub, &input, &gpu_mgr, &audio, &cfg),
                    "devices" | "pci" => format_devices(&hub, &input),
                    "gpu" => gpu_mgr.status_report(),
                    "usb" => input.usb.status_report(hub.count_class(DeviceClass::UsbHost)),
                    "input" => input.status_report(&hub.pointer, hub.count_class(DeviceClass::UsbHost)),
                    "audio" => audio.status_report(),
                    "time" => unsafe { read_rtc_string(rs) },
                    "bench" => gpu_mgr.run_benchmark(active_pool, use_avx2, use_f16c),
                    "ls" => ramfs
                        .list()
                        .iter()
                        .map(|(k, v)| format!("/ram/{} ({} B)", k, v))
                        .collect::<Vec<_>>()
                        .join("\n"),
                    "eval" => vm.eval_script(&targ).unwrap_or_else(|e| format!("ERR: {}", e)),
                    _ => format!("Unknown Ring-0 tool '{}'", tname),
                };
                con.writeln(&tool_out, TextRole::Ok);
                if sess.pos + 64 >= sess.ctx {
                    con.writeln("[ReAct] KV context limit reached; stopping loop.", TextRole::Warn);
                    break;
                }
                // Feed Ring-0 tool result back into the SAME BareSession KV cache for incremental ReAct reasoning!
                let clipped: String = tool_out.chars().take(512).collect();
                next_turn_text = format!(
                    "\n[TOOL_RESULT name={}]\n{}\n[/TOOL_RESULT]\nAnswer the user concisely based on the tool result:\n",
                    tname, clipped
                );
            }
            audio.play_done_chime();
        }
    }
}
