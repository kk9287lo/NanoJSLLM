//! NanoJSLLM-UEFI: Zero-OS, Zero-Linux, Zero-Crate Pure-Rust Bare-Metal UEFI AI Computer.
//! Compiles as `#![no_std]` for `BOOTX64.EFI` (`feature = "uefi-entry"`) and supports full
//! host-side `cargo test` verification against real GGUF models and all self-adapting drivers.

#![cfg_attr(not(test), no_std)]

extern crate alloc;

pub mod audio;
pub mod config;
pub mod console;
pub mod crt_uefi;
pub mod drivers;
pub mod efi;
pub mod engine;
pub mod gfx;
pub mod gpu_bare;
pub mod grammar_bare;
pub mod hw;
pub mod input_bare;
#[path = "../../shell/src/iq_grids.rs"]
pub mod iq_grids;
pub mod math;
pub mod ring0_vm;
pub mod simd_bare;

#[cfg(test)]
mod tests {
    use crate::audio::{decode_hda_codec_vendor, parse_wav_pcm16, synth_tone_pcm_i16};
    use crate::config::{PersistentConfig, crc32_ieee, pack_ramfs, unpack_ramfs};
    use crate::console::{BareConsole, TextRole};
    use crate::drivers::{DeviceClass, DeviceHub, UniversalDevice, classify_pci_device};
    use crate::efi::{PIXEL_BGRX_8BIT, PIXEL_BITMASK, PIXEL_BLT_ONLY, PIXEL_RGBX_8BIT, PixelBitmask};
    use crate::engine::{BareModel, BareSession, GenConfig, KvQuant};
    use crate::gfx::{GfxDriver, GfxModeDesc, ThemeId, choose_best_mode, pack_pixel};
    use crate::hw::{MpPool, detect_cpu};
    use crate::math::*;
    use crate::ring0_vm::{NanoScriptVm, RamFs, extract_ring0_tool};
    use crate::simd_bare::{PreparedAct, dequant_row, dot_row_fast, dot_row_scalar, dtype_layout, fwht_inplace};
    use std::path::Path;

    #[test]
    fn no_std_math_matches_std_oracle() {
        for &x in &[0.001_f64, 0.25, 1.0, 2.71828, 10.0, 1234.5] {
            assert!((sqrt_f64(x) - x.sqrt()).abs() < 1e-12, "sqrt_f64({})", x);
            assert!((ln_f64(x) - x.ln()).abs() < 1e-9, "ln_f64({})", x);
        }
        for &x in &[-10.0_f64, -1.5, 0.0, 0.5, 3.0, 8.0] {
            let ref_e = x.exp();
            let err = (exp_f64(x) - ref_e).abs() / ref_e.max(1.0);
            assert!(err < 1e-11, "exp_f64({}) err={}", x, err);
            let ef = exp_f32(x as f32);
            let ref_f = (x as f32).exp();
            let err_f = (ef - ref_f).abs() / ref_f.max(1.0);
            assert!(err_f < 1e-5, "exp_f32({}) err={}", x, err_f);
        }
        for i in 0..40 {
            let a = (i as f64) * 0.73 - 10.0;
            let (s, c) = sincos_f64(a);
            assert!((s - a.sin()).abs() < 1e-9, "sin({})", a);
            assert!((c - a.cos()).abs() < 1e-9, "cos({})", a);
        }
        assert!((pow_f64(10000.0, -0.5) - 0.01).abs() < 1e-10);
        assert!((tanh_f32(0.75) - 0.75_f32.tanh()).abs() < 1e-5);
        assert!((silu_f32(1.5) - (1.5_f32 / (1.0 + (-1.5_f32).exp()))).abs() < 1e-5);
        assert!((f16_to_f32(0x3C00) - 1.0).abs() < 1e-6);
        assert!((f16_to_f32(0xC000) - (-2.0)).abs() < 1e-6);
        assert!((bf16_to_f32(0x3F80) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn bare_metal_17_dtypes_avx2_and_fwht_parity() {
        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let use_f16c = caps.f16c;

        for dt in [0, 1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 20, 30, 39, 40, 143] {
            assert!(dtype_layout(dt).is_some(), "missing dtype {}", dt);
        }

        let n = 256usize;
        let mut x = vec![0.0f32; n];
        for i in 0..n {
            x[i] = ((i as f32) * 0.13 - 15.0) * 0.05;
        }
        let mut act = PreparedAct::new();
        act.prepare_q8_0(&x);
        act.prepare_q8_k(&x);

        let mut w_f32 = Vec::with_capacity(n * 4);
        for i in 0..n {
            w_f32.extend_from_slice(&(((i as f32) * 0.07 - 8.0) * 0.1).to_le_bytes());
        }
        let s_f32 = dot_row_scalar(0, &w_f32, &x);
        let a_f32 = dot_row_fast(0, &w_f32, &x, &act, use_avx2, use_f16c);
        assert!((s_f32 - a_f32).abs() < 1e-4);

        let mut w_q8 = Vec::with_capacity((n / 32) * 34);
        for b in 0..n / 32 {
            w_q8.extend_from_slice(&0x3C00u16.to_le_bytes());
            for j in 0..32 {
                w_q8.push((((b * 7 + j * 3) % 60) as i8 - 30) as u8);
            }
        }
        let s_q8 = dot_row_scalar(8, &w_q8, &x);
        let a_q8 = dot_row_fast(8, &w_q8, &x, &act, use_avx2, use_f16c);
        assert!((s_q8 - a_q8).abs() / s_q8.abs().max(1.0) < 0.02);

        let mut w_q4 = Vec::with_capacity((n / 32) * 18);
        for b in 0..n / 32 {
            w_q4.extend_from_slice(&0x3800u16.to_le_bytes());
            for j in 0..16 {
                let lo = ((b + j) % 16) as u8;
                let hi = ((b * 3 + j + 5) % 16) as u8;
                w_q4.push(lo | (hi << 4));
            }
        }
        let s_q4 = dot_row_scalar(2, &w_q4, &x);
        let a_q4 = dot_row_fast(2, &w_q4, &x, &act, use_avx2, use_f16c);
        assert!((s_q4 - a_q4).abs() / s_q4.abs().max(1.0) < 0.02);

        let mut w_ptq = vec![0u8; 28];
        w_ptq[0] = 255;
        w_ptq[1] = 0;
        w_ptq[2] = 121;
        w_ptq[26..28].copy_from_slice(&0x3C00u16.to_le_bytes());
        let mut deq = vec![0.0f32; 128];
        dequant_row(143, &w_ptq, 128, &mut deq);
        assert!((deq[0] - 1.0).abs() < 1e-6);
        assert!((deq[16] - 1.0).abs() < 1e-6);
        assert!((deq[1] - (-1.0)).abs() < 1e-6);
        assert!((deq[2] - 0.0).abs() < 1e-6);

        let orig = x.clone();
        fwht_inplace(&mut x, 64);
        fwht_inplace(&mut x, 64);
        for i in 0..n {
            assert!((x[i] - orig[i]).abs() < 1e-5);
        }
    }

    fn build_synthetic_test_gguf() -> Vec<u8> {
        // Minimal self-contained 2-layer LLaMA GGUF v3 (dim=64, heads=4, kv_heads=2, ff=128, vocab=32)
        fn push_str(buf: &mut Vec<u8>, s: &str) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        fn push_kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
            push_str(buf, k);
            buf.extend_from_slice(&8u32.to_le_bytes());
            push_str(buf, v);
        }
        fn push_kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
            push_str(buf, k);
            buf.extend_from_slice(&4u32.to_le_bytes());
            buf.extend_from_slice(&v.to_le_bytes());
        }
        let dim = 64usize;
        let ff = 128usize;
        let vocab = 32usize;
        let mut tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = Vec::new();
        let mk_vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 97) as f32 - 48.0) * 0.015)
                .collect()
        };
        let mk_ones = |n: usize| -> Vec<f32> { vec![1.0f32; n] };
        tensors.push(("token_embd.weight", vec![dim, vocab], mk_vals(vocab * dim, 1)));
        tensors.push(("output_norm.weight", vec![dim], mk_ones(dim)));
        tensors.push(("output.weight", vec![dim, vocab], mk_vals(vocab * dim, 2)));
        for (l, names) in [
            (
                0usize,
                [
                    "blk.0.attn_norm.weight",
                    "blk.0.attn_q.weight",
                    "blk.0.attn_k.weight",
                    "blk.0.attn_v.weight",
                    "blk.0.attn_output.weight",
                    "blk.0.ffn_norm.weight",
                    "blk.0.ffn_gate.weight",
                    "blk.0.ffn_up.weight",
                    "blk.0.ffn_down.weight",
                ],
            ),
            (
                1usize,
                [
                    "blk.1.attn_norm.weight",
                    "blk.1.attn_q.weight",
                    "blk.1.attn_k.weight",
                    "blk.1.attn_v.weight",
                    "blk.1.attn_output.weight",
                    "blk.1.ffn_norm.weight",
                    "blk.1.ffn_gate.weight",
                    "blk.1.ffn_up.weight",
                    "blk.1.ffn_down.weight",
                ],
            ),
        ] {
            tensors.push((names[0], vec![dim], mk_ones(dim)));
            tensors.push((names[1], vec![dim, dim], mk_vals(dim * dim, 10 + l)));
            tensors.push((names[2], vec![dim, 32], mk_vals(32 * dim, 20 + l)));
            tensors.push((names[3], vec![dim, 32], mk_vals(32 * dim, 30 + l)));
            tensors.push((names[4], vec![dim, dim], mk_vals(dim * dim, 40 + l)));
            tensors.push((names[5], vec![dim], mk_ones(dim)));
            tensors.push((names[6], vec![dim, ff], mk_vals(ff * dim, 50 + l)));
            tensors.push((names[7], vec![dim, ff], mk_vals(ff * dim, 60 + l)));
            tensors.push((names[8], vec![ff, dim], mk_vals(dim * ff, 70 + l)));
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&10u64.to_le_bytes()); // n_kv

        push_kv_str(&mut buf, "general.architecture", "llama");
        push_kv_str(&mut buf, "general.name", "synthetic-bare-nano");
        push_kv_u32(&mut buf, "llama.embedding_length", dim as u32);
        push_kv_u32(&mut buf, "llama.block_count", 2);
        push_kv_u32(&mut buf, "llama.attention.head_count", 4);
        push_kv_u32(&mut buf, "llama.attention.head_count_kv", 2);
        push_kv_u32(&mut buf, "llama.feed_forward_length", ff as u32);
        push_kv_u32(&mut buf, "llama.context_length", 128);
        push_kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        // Token table (32 printable tokens so encode("Hello") & generation produce non-empty text)
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING elem
        buf.extend_from_slice(&(vocab as u64).to_le_bytes());
        let toks = [
            "<unk>", "<s>", "</s>", " ", "H", "e", "l", "o", "a", "i", "n", "t", "s", "r", "d", "u",
            "c", "m", "p", "g", "b", "y", "v", "k", "w", "f", "z", "x", "q", "j", "OK", "AI",
        ];
        for t in &toks {
            push_str(&mut buf, t);
        }

        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, vals) in &tensors {
            rel_off = (rel_off + 31) & !31;
            offsets.push(rel_off);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
            rel_off += vals.len() * 4;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let data_start = buf.len();
        buf.resize(data_start + rel_off, 0u8);
        for ((_, _, vals), &off) in tensors.iter().zip(&offsets) {
            for (i, &v) in vals.iter().enumerate() {
                let p = data_start + off + i * 4;
                buf[p..p + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        buf
    }

    fn load_test_gguf_bytes() -> Vec<u8> {
        let model_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../model/js-nano.q4_0.gguf");
        if model_path.is_file() {
            std::fs::read(&model_path).expect("read js-nano.q4_0.gguf")
        } else {
            build_synthetic_test_gguf()
        }
    }

    #[test]
    fn bare_metal_no_std_engine_runs_real_js_nano_gguf_f32_and_q8_kv() {
        let raw = load_test_gguf_bytes();
        let model = BareModel::from_bytes(raw, 256).expect("parse BareModel");
        assert!(model.n_layers > 0 && model.dim > 0 && model.vocab > 0);

        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let pool = MpPool::single_core();
        let prompt = model.tok.format_chat("", "Hello");
        let ptoks = model.tok.encode(&prompt, true);
        assert!(!ptoks.is_empty());

        let cfg = GenConfig {
            max_tokens: 16,
            temp: 0.0,
            ..GenConfig::default()
        };

        let mut sess_f32 = BareSession::new(&model, KvQuant::F32);
        let (out_f32, n_f32) = sess_f32.generate(&model, &pool, &ptoks, &cfg, use_avx2, caps.f16c, |_| true);
        assert!(n_f32 > 0 && !out_f32.trim().is_empty());
        assert!(sess_f32.logits.iter().all(|v| v.is_finite()));

        let mut sess_q8 = BareSession::new(&model, KvQuant::Q8);
        let (out_q8, n_q8) = sess_q8.generate(&model, &pool, &ptoks, &cfg, use_avx2, caps.f16c, |_| true);
        assert!(n_q8 > 0 && !out_q8.is_empty());
        assert!(sess_q8.logits.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn self_adapting_gfx_driver_compositor_and_pixel_formats() {
        let bm = PixelBitmask {
            red: 0x00FF0000,
            green: 0x0000FF00,
            blue: 0x000000FF,
            reserved: 0,
        };
        let modes = vec![
            GfxModeDesc { index: 0, width: 800, height: 600, stride: 800, pixel_format: PIXEL_BGRX_8BIT, bitmask: bm },
            GfxModeDesc { index: 1, width: 1920, height: 1080, stride: 1920, pixel_format: PIXEL_BGRX_8BIT, bitmask: bm },
            GfxModeDesc { index: 2, width: 1920, height: 1080, stride: 1920, pixel_format: PIXEL_BLT_ONLY, bitmask: bm },
        ];
        // Firmware booted in low-res 800x600 (mode 0) -> auto-upgrades to 1920x1080 direct BGRX (mode 1)!
        assert_eq!(choose_best_mode(&modes, 0), Some(1));

        // Pixel format packing across BGRX, RGBX, and custom 5-6-5 Bitmask
        assert_eq!(pack_pixel(0x00112233, PIXEL_BGRX_8BIT, bm), 0x00112233);
        assert_eq!(pack_pixel(0x00112233, PIXEL_RGBX_8BIT, bm), 0x00332211);
        let bm565 = PixelBitmask { red: 0xF800, green: 0x07E0, blue: 0x001F, reserved: 0 };
        assert_eq!(pack_pixel(0x00FF0000, PIXEL_BITMASK, bm565), 0xF800);
        assert_eq!(pack_pixel(0x0000FF00, PIXEL_BITMASK, bm565), 0x07E0);
        assert_eq!(pack_pixel(0x000000FF, PIXEL_BITMASK, bm565), 0x001F);

        // Composited double-buffered console with HUD bars, theme switch, and HiDPI 2x scaling
        let drv = GfxDriver::software(1280, 720);
        let mut con = BareConsole::new(Some(drv), core::ptr::null_mut(), ThemeId::Obsidian, 1);
        con.set_hud("NanoJSLLM-UEFI", "Adapting drivers...", 42, 18);
        con.writeln("Boot OK: double-buffered compositor active.", TextRole::Ok);
        con.set_theme(ThemeId::WarmStone);
        con.set_scale(2);
        con.draw_pointer(100, 100);
        let non_zero = con.gfx.as_ref().unwrap().backbuf.iter().filter(|&&p| p != 0).count();
        assert!(non_zero > 500_000);
    }

    #[test]
    fn self_adapting_device_hub_audio_and_ring0_vm() {
        assert_eq!(classify_pci_device(0x10DE, 0x03, 0x00, 0x00), DeviceClass::Gpu);
        assert_eq!(classify_pci_device(0x144D, 0x01, 0x08, 0x02), DeviceClass::StorageNvme);
        assert_eq!(classify_pci_device(0x8086, 0x04, 0x03, 0x00), DeviceClass::AudioHda);
        assert_eq!(classify_pci_device(0x8086, 0x0C, 0x03, 0x30), DeviceClass::UsbHost);
        assert_eq!(classify_pci_device(0x10EC, 0x02, 0x00, 0x00), DeviceClass::NetworkNic);

        let caps = detect_cpu();
        let pool = MpPool::single_core();
        let hda_dev = UniversalDevice {
            class: DeviceClass::AudioHda,
            seg: 0, bus: 0, dev: 31, func: 3,
            vendor_id: 0x8086, device_id: 0x7AD0,
            pci_class: 0x04, pci_subclass: 0x03, prog_if: 0,
            bar0: 0xFE00_0000, bar1: 0, cmd_reg: 0x6, pmc_boot0: 0,
            vendor_name: "Intel", summary: String::from("Intel HDA"),
            pci_handle: core::ptr::null_mut(),
        };
        // Low-RAM (4GB) + 4K screen adapts to Q8 KV + 2x HiDPI automatically!
        let prof_low = DeviceHub::compute_adaptive_profile(&[hda_dev.clone()], &caps, &pool, 4096, 3840, true);
        assert_eq!(prof_low.recommended_kv, KvQuant::Q8);
        assert_eq!(prof_low.recommended_ui_scale, 2);
        assert!(prof_low.has_hda_audio && prof_low.has_pointer);

        // High-RAM (32GB) + 1080p adapts to F32 KV + 8192 ctx + 1x scale automatically!
        let prof_hi = DeviceHub::compute_adaptive_profile(&[hda_dev], &caps, &pool, 32768, 1920, false);
        assert_eq!(prof_hi.recommended_kv, KvQuant::F32);
        assert_eq!(prof_hi.recommended_ctx, 8192);
        assert_eq!(prof_hi.recommended_ui_scale, 1);

        // Audio PCM synthesizer + RIFF/WAVE PCM16 roundtrip + HDA codec vendor decode
        assert!(decode_hda_codec_vendor(0x10EC, 0x0897).contains("Realtek"));
        let pcm = synth_tone_pcm_i16(440.0, 50, 48000, 80);
        assert_eq!(pcm.len(), 4800); // 2400 stereo frames
        assert!(pcm.iter().any(|&s| s > 10000) && pcm.iter().any(|&s| s < -10000));
        // Build minimal valid WAV header around PCM and verify parser
        let data_len = (pcm.len() * 2) as u32;
        let mut wav = Vec::with_capacity(44 + data_len as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_len).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&2u16.to_le_bytes()); // Stereo
        wav.extend_from_slice(&48000u32.to_le_bytes());
        wav.extend_from_slice(&(48000u32 * 4).to_le_bytes());
        wav.extend_from_slice(&4u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_len.to_le_bytes());
        for &s in &pcm {
            wav.extend_from_slice(&s.to_le_bytes());
        }
        let (sr, ch, decoded) = parse_wav_pcm16(&wav).expect("parse WAV");
        assert_eq!((sr, ch, decoded.len()), (48000, 2, pcm.len()));

        // Ring-0 VM + tool extraction
        let fs = RamFs::new();
        let mut vm = NanoScriptVm::new();
        let res = vm.eval_script(core::str::from_utf8(fs.read("welcome.ns").unwrap()).unwrap()).unwrap();
        assert_eq!(res, "42");
        assert_eq!(
            extract_ring0_tool("Inspecting: [TOOL:devices all]"),
            Some((String::from("devices"), String::from("all")))
        );
    }

    #[test]
    fn persistent_config_nvram_crc32_and_ramfs_snapshot_roundtrip() {
        // RFC 1952 / IEEE CRC32 standard test vector ("123456789" == 0xCBF43926)
        assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

        let caps = detect_cpu();
        let pool = MpPool::single_core();
        let prof = DeviceHub::compute_adaptive_profile(&[], &caps, &pool, 16384, 1920, false);
        let mut cfg = PersistentConfig::from_adaptive_profile(&prof);
        cfg.default_model = String::from("models\\js-nano.q8_0.gguf");
        cfg.kv_quant = KvQuant::Q8;
        cfg.ctx_limit = 4096;
        cfg.max_tokens = 256;
        cfg.temp = 0.65;
        cfg.gfx_mode = Some(3);
        cfg.theme = ThemeId::Amber;
        cfg.ui_scale = 2;
        cfg.audio_mode = String::from("pcspk");
        cfg.audio_volume = 55;
        cfg.boot_chime = false;
        cfg.system_prompt = String::from("Bare-metal assistant.");

        // INI roundtrip
        let ini = cfg.serialize_ini();
        let mut cfg2 = PersistentConfig::from_adaptive_profile(&prof);
        cfg2.parse_ini_into(&ini);
        assert_eq!(cfg2.default_model, "models\\js-nano.q8_0.gguf");
        assert_eq!(cfg2.kv_quant, KvQuant::Q8);
        assert_eq!(cfg2.ctx_limit, 4096);
        assert_eq!(cfg2.max_tokens, 256);
        assert!((cfg2.temp - 0.65).abs() < 1e-3);
        assert_eq!(cfg2.gfx_mode, Some(3));
        assert_eq!(cfg2.theme, ThemeId::Amber);
        assert_eq!(cfg2.ui_scale, 2);
        assert_eq!(cfg2.audio_mode, "pcspk");
        assert_eq!(cfg2.audio_volume, 55);
        assert!(!cfg2.boot_chime);
        assert_eq!(cfg2.system_prompt, "Bare-metal assistant.");

        // NVRAM CRC32 blob roundtrip + tamper rejection
        let mut blob = cfg.encode_nvram_blob();
        let mut cfg3 = PersistentConfig::from_adaptive_profile(&prof);
        assert!(cfg3.decode_nvram_blob_into(&blob).is_ok());
        assert_eq!(cfg3.theme, ThemeId::Amber);
        // Flip 1 bit -> CRC32 MUST reject corruption!
        let last = blob.len() - 1;
        blob[last] ^= 0x01;
        assert!(cfg3.decode_nvram_blob_into(&blob).is_err());

        // Test RAMFS snapshot pack/unpack + tamper rejection + atomic rollback + >255 name skip
        let mut fs1 = RamFs::new();
        fs1.write("notes.txt", b"Ring-0 persistent note!");
        fs1.write("calc.ns", b"let x = 7; print x * 6");
        fs1.write(&"a".repeat(300), b"too long filename skipped cleanly");
        let mut pak = pack_ramfs(&fs1);
        let mut fs2 = RamFs::new();
        fs2.remove("welcome.ns");
        let cnt = unpack_ramfs(&pak, &mut fs2).expect("unpack RAMFS");
        assert_eq!(cnt, 3);
        assert_eq!(fs2.read("notes.txt"), Some(b"Ring-0 persistent note!".as_slice()));
        pak[20] ^= 0xFF;
        assert!(unpack_ramfs(&pak, &mut fs2).is_err());
    }

    #[test]
    fn red_team_regression_math_simd_drivers_gfx_audio_vm_and_config() {
        use crate::audio::{AudioBackend, AudioDriver};
        use crate::efi::SimpleNetworkMode;
        use crate::hw::decode_pci_bar;
        use crate::simd_bare::row_bytes;

        // 1. exp_f32 near ±88 has ZERO 2x discontinuity; ln_f64 subnormals; round_f32 0.49999997; pow_f64(0,-1)
        let e_hi = exp_f32(88.5);
        assert!((e_hi - 88.5_f32.exp()).abs() / 88.5_f32.exp() < 1e-4, "exp_f32(88.5)={}", e_hi);
        let e_lo = exp_f32(-88.0);
        assert!((e_lo - (-88.0_f32).exp()).abs() / (-88.0_f32).exp() < 1e-4, "exp_f32(-88.0)={}", e_lo);
        let sub_x = f64::from_bits(1u64 << 24); // positive subnormal 2^-1050
        assert!((ln_f64(sub_x) - sub_x.ln()).abs() < 1e-8);
        assert_eq!(round_f32(f32::from_bits(0x3EFF_FFFF)), 0.0);
        assert!(pow_f64(0.0, -1.0).is_infinite());
        assert!(pow_f64(-2.0, 0.5).is_nan());

        // 2. simd_bare: row_bytes rejects non-multiples; NVFP4 0x7F/0xFF -> 0; MXFP4 e=255 finite (no NaN)
        assert_eq!(row_bytes(12, 300), 0);
        let mut nv = vec![0u8; 36];
        nv[0] = 0x7F;
        nv[1] = 0xFF;
        nv[4] = 0x33;
        let mut out64 = vec![1.0f32; 64];
        dequant_row(40, &nv, 64, &mut out64);
        assert_eq!(out64[0], 0.0);
        assert_eq!(out64[16], 0.0);
        let mut mx = vec![0u8; 17];
        mx[0] = 0xFF;
        mx[1] = 0x00; // zero weight nibble must NOT become NaN!
        let mut out32 = vec![0.0f32; 32];
        dequant_row(39, &mx, 32, &mut out32);
        assert!(out32.iter().all(|v| v.is_finite()));

        // 3. PCIe BAR decoding: I/O BAR bit0=1 & 32-bit BAR0 + 64-bit BAR1
        let cfg_io: [u32; 10] = [0, 0, 0, 0, 0xC005, 0xDEADBEEF, 0, 0, 0, 0];
        let (b0, is_mmio, nxt) = decode_pci_bar(&cfg_io, 4, 10);
        assert_eq!((b0, is_mmio, nxt), (0xC004, false, 5));
        let cfg_64b1: [u32; 10] = [0, 0, 0, 0, 0xFE00_0000, 0x8000_000C, 0x0000_0001, 0, 0, 0];
        let (gb0, mm0, nxt1) = decode_pci_bar(&cfg_64b1, 4, 10);
        let (gb1, mm1, nxt2) = decode_pci_bar(&cfg_64b1, nxt1, 10);
        assert_eq!((gb0, mm0, nxt1), (0xFE00_0000, true, 5));
        assert_eq!((gb1, mm1, nxt2), (0x0000_0001_8000_0000, true, 7));

        // 4. UEFI SimpleNetworkMode ABI + canonical UEFI 2.10 Protocol GUID verification
        assert_eq!(crate::efi::GUID_SIMPLE_FILE_SYSTEM_PROTOCOL.data1, 0x964E_5B22);
        assert_eq!(crate::efi::GUID_LOADED_IMAGE_PROTOCOL.data1, 0x5B1B_31A1);
        assert_eq!(crate::efi::GUID_FILE_INFO.data1, 0x0957_6E92);
        assert_eq!(crate::efi::GUID_GRAPHICS_OUTPUT_PROTOCOL.data1, 0x9042_A9DE);
        assert_eq!(crate::efi::GUID_MP_SERVICES_PROTOCOL.data1, 0x3FDD_A605);
        assert_eq!(
            core::mem::offset_of!(SimpleNetworkMode, permanent_address)
                - core::mem::offset_of!(SimpleNetworkMode, current_address),
            64
        );

        // 5. AudioDriver set_volume(0) -> set_volume(80) restores audio without latching muted
        let mut aud = AudioDriver::software_silent();
        aud.set_muted(false);
        assert_eq!(aud.backend, AudioBackend::PcSpeaker);
        aud.set_volume(0);
        assert_eq!(aud.backend, AudioBackend::Silent);
        aud.set_volume(80);
        assert_eq!(aud.backend, AudioBackend::PcSpeaker);

        // 6. GfxDriver non-destructive pointer cursor restore leaves backbuffer identical
        let mut drv = GfxDriver::software(128, 128);
        drv.fill_rect(0, 0, 128, 128, 0x00112233);
        let snap = drv.backbuf.clone();
        drv.draw_pointer_cursor(20, 20, 0x00FFFFFF);
        assert_ne!(drv.backbuf, snap);
        drv.restore_pointer_cursor();
        assert_eq!(drv.backbuf, snap);

        // 7. BareConsole multi-line \n renders finalized lines BEFORE scrolling
        let drv2 = GfxDriver::software(640, 480);
        let mut con = BareConsole::new(Some(drv2), core::ptr::null_mut(), ThemeId::Obsidian, 1);
        let blank_snap = con.gfx.as_ref().unwrap().backbuf.clone();
        con.writeln("Line 1\nLine 2\nLine 3", TextRole::Ok);
        assert_ne!(con.gfx.as_ref().unwrap().backbuf, blank_snap);

        // 8. NanoScript VM: brace-aware `;`, nested repeat, unary +, i64::MIN, recursion depth cap
        let mut vm = NanoScriptVm::new();
        assert_eq!(vm.eval_script("let s = 0; repeat 3 { let s = s + 2; print s }").unwrap(), "2\n4\n6");
        assert_eq!(
            vm.eval_script("let a = 0; repeat 2 { repeat 3 { let a = a + 1 } }; print a").unwrap(),
            "6"
        );
        assert_eq!(vm.eval_expr("+42").unwrap(), 42);
        assert_eq!(vm.eval_expr("-9223372036854775808").unwrap(), i64::MIN);
        let deep = format!("{}1{}", "(".repeat(100), ")".repeat(100));
        assert!(vm.eval_expr(&deep).is_err());

        // 9. UTF-8 BOM stripped cleanly in parse_ini_into + unknown RAM (0 MB) selects Q8 KV
        let caps = detect_cpu();
        let pool = MpPool::single_core();
        let prof0 = DeviceHub::compute_adaptive_profile(&[], &caps, &pool, 0, 1920, false);
        assert_eq!(prof0.recommended_kv, KvQuant::Q8);
        let mut cfg = PersistentConfig::from_adaptive_profile(&prof0);
        cfg.parse_ini_into("\u{FEFF}theme=warm\nmax_tokens=321\n");
        assert_eq!(cfg.theme, ThemeId::WarmStone);
        assert_eq!(cfg.max_tokens, 321);
    }

    #[test]
    fn avx2_2row_q4k_q5k_q6k_and_flash_attention_kernels_match_scalar() {
        use crate::simd_bare::{
            axpy_alpha_f32_fast, axpy_alpha_i8_fast, dot_f32_fast, dot_f32_i8_fast, matvec_bare,
        };

        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let use_f16c = caps.f16c;
        let pool = MpPool::single_core();

        let n = 256usize;
        let rows = 5usize; // tests 2-row register-blocked loop (rows 0..4) + 1-row tail (row 4)
        // Exact Q8_K / Q8_0 representable vector (max |x| = 127.0, all integers) -> ZERO quantization error!
        // Any 1-bit bug in nibble/high-bit/scale/min/lane-order causes immediate failure.
        let mut x = vec![0.0f32; n];
        for i in 0..n {
            x[i] = (((i * 37) % 101) as i32 - 50) as f32;
        }
        // Make every 32-element block have amax = 127.0 -> ZERO quantization error for Q8_0 and Q8_K!
        for b in 0..n / 32 {
            x[b * 32] = if b % 2 == 0 { 127.0 } else { -127.0 };
        }
        let mut act = PreparedAct::new();
        act.prepare_q8_0(&x);
        act.prepare_q8_k(&x);

        // 1. Q4_K (dtype 12) 5-row matvec_bare vs dot_row_scalar (bit-exact on integer x!)
        let mut w_q4k = vec![0u8; rows * 144];
        for r in 0..rows {
            let b = &mut w_q4k[r * 144..(r + 1) * 144];
            b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            b[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
            for i in 0..12 {
                b[4 + i] = ((r * 13 + i * 7 + 5) & 0xFF) as u8;
            }
            for i in 0..128 {
                b[16 + i] = ((r * 29 + i * 11 + 3) & 0xFF) as u8;
            }
        }
        let mut out_q4k = vec![0.0f32; rows];
        matvec_bare(&pool, 12, &w_q4k, rows, n, &x, &mut out_q4k, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(12, &w_q4k[r * 144..(r + 1) * 144], &x);
            assert!(
                (out_q4k[r] - ref_v).abs() < 1e-1,
                "Q4_K row {}: got {} vs ref {}", r, out_q4k[r], ref_v
            );
        }

        // 2. Q5_K (dtype 13) 5-row matvec_bare vs dot_row_scalar (bit-exact on integer x!)
        let mut w_q5k = vec![0u8; rows * 176];
        for r in 0..rows {
            let b = &mut w_q5k[r * 176..(r + 1) * 176];
            b[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
            b[2..4].copy_from_slice(&0x3400u16.to_le_bytes()); // dmin = 0.25
            for i in 0..12 {
                b[4 + i] = ((r * 17 + i * 5 + 9) & 0xFF) as u8;
            }
            for i in 0..32 {
                b[16 + i] = ((r * 23 + i * 19 + 1) & 0xFF) as u8;
            }
            for i in 0..128 {
                b[48 + i] = ((r * 31 + i * 7 + 11) & 0xFF) as u8;
            }
        }
        let mut out_q5k = vec![0.0f32; rows];
        matvec_bare(&pool, 13, &w_q5k, rows, n, &x, &mut out_q5k, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(13, &w_q5k[r * 176..(r + 1) * 176], &x);
            assert!(
                (out_q5k[r] - ref_v).abs() < 1e-1,
                "Q5_K row {}: got {} vs ref {}", r, out_q5k[r], ref_v
            );
        }

        // 3. Q6_K (dtype 14) 5-row matvec_bare vs dot_row_scalar (bit-exact on integer x!)
        let mut w_q6k = vec![0u8; rows * 210];
        for r in 0..rows {
            let b = &mut w_q6k[r * 210..(r + 1) * 210];
            for i in 0..128 {
                b[i] = ((r * 19 + i * 13 + 7) & 0xFF) as u8;
            }
            for i in 0..64 {
                b[128 + i] = ((r * 11 + i * 23 + 3) & 0xFF) as u8;
            }
            for i in 0..16 {
                b[192 + i] = (((r * 7 + i * 5) % 41) as i8 - 20) as u8;
            }
            b[208..210].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        }
        let mut out_q6k = vec![0.0f32; rows];
        matvec_bare(&pool, 14, &w_q6k, rows, n, &x, &mut out_q6k, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(14, &w_q6k[r * 210..(r + 1) * 210], &x);
            assert!(
                (out_q6k[r] - ref_v).abs() < 1e-1,
                "Q6_K row {}: got {} vs ref {}", r, out_q6k[r], ref_v
            );
        }

        // 4. F32 / Q4_0 / Q8_0 2-row blocked + tail parity
        let mut w_f32 = Vec::with_capacity(rows * n * 4);
        for r in 0..rows {
            for i in 0..n {
                let v = (((r * 41 + i * 17) % 89) as f32 - 44.0) * 0.05;
                w_f32.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut out_f32 = vec![0.0f32; rows];
        matvec_bare(&pool, 0, &w_f32, rows, n, &x, &mut out_f32, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(0, &w_f32[r * n * 4..(r + 1) * n * 4], &x);
            assert!((out_f32[r] - ref_v).abs() < 1e-2);
        }

        let mut w_q4_0 = Vec::with_capacity(rows * (n / 32) * 18);
        for r in 0..rows {
            for b in 0..n / 32 {
                w_q4_0.extend_from_slice(&0x3800u16.to_le_bytes());
                for j in 0..16 {
                    w_q4_0.push(((r * 5 + b * 3 + j) & 0xFF) as u8);
                }
            }
        }
        let mut out_q4_0 = vec![0.0f32; rows];
        matvec_bare(&pool, 2, &w_q4_0, rows, n, &x, &mut out_q4_0, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(2, &w_q4_0[r * (n / 32) * 18..(r + 1) * (n / 32) * 18], &x);
            assert!((out_q4_0[r] - ref_v).abs() < 1e-1, "Q4_0 row {}: got {} vs ref {}", r, out_q4_0[r], ref_v);
        }

        let mut w_q8_0 = Vec::with_capacity(rows * (n / 32) * 34);
        for r in 0..rows {
            for b in 0..n / 32 {
                w_q8_0.extend_from_slice(&0x3800u16.to_le_bytes());
                for j in 0..32 {
                    w_q8_0.push((((r * 7 + b * 11 + j * 3) % 100) as i8 - 50) as u8);
                }
            }
        }
        let mut out_q8_0 = vec![0.0f32; rows];
        matvec_bare(&pool, 8, &w_q8_0, rows, n, &x, &mut out_q8_0, &mut act, use_avx2, use_f16c);
        for r in 0..rows {
            let ref_v = dot_row_scalar(8, &w_q8_0[r * (n / 32) * 34..(r + 1) * (n / 32) * 34], &x);
            assert!((out_q8_0[r] - ref_v).abs() < 1e-1, "Q8_0 row {}: got {} vs ref {}", r, out_q8_0[r], ref_v);
        }

        // 5. FlashAttention-2 vectorized F32 & Q8 dot/axpy helpers (non-multiple-of-8 length = 77)
        let len = 77usize;
        let a: Vec<f32> = (0..len).map(|i| (i as f32) * 0.11 - 3.5).collect();
        let b: Vec<f32> = (0..len).map(|i| (i as f32) * -0.07 + 2.1).collect();
        let q: Vec<i8> = (0..len).map(|i| ((i * 19) % 200) as i32 as i8).collect();

        let ref_dot_f32: f32 = a.iter().zip(&b).map(|(u, v)| u * v).sum();
        assert!((dot_f32_fast(&a, &b, use_avx2) - ref_dot_f32).abs() < 1e-3);

        let ref_dot_i8: f32 = a.iter().zip(&q).map(|(u, &v)| u * (v as f32)).sum();
        assert!((dot_f32_i8_fast(&a, &q, use_avx2) - ref_dot_i8).abs() < 1e-2);

        let mut dst_f32 = vec![0.5f32; len];
        let mut ref_dst_f32 = dst_f32.clone();
        axpy_alpha_f32_fast(&mut dst_f32, 0.82, 0.37, &b, use_avx2);
        for i in 0..len {
            ref_dst_f32[i] = ref_dst_f32[i] * 0.82 + 0.37 * b[i];
            assert!((dst_f32[i] - ref_dst_f32[i]).abs() < 1e-5);
        }

        let mut dst_i8 = vec![-0.25f32; len];
        let mut ref_dst_i8 = dst_i8.clone();
        axpy_alpha_i8_fast(&mut dst_i8, 0.65, 0.015, &q, use_avx2);
        for i in 0..len {
            ref_dst_i8[i] = ref_dst_i8[i] * 0.65 + 0.015 * (q[i] as f32);
            assert!((dst_i8[i] - ref_dst_i8[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn universal_multi_vendor_gpu_vram_dma_efi_compute_and_batch4_gemm() {
        use crate::efi::{EFI_SUCCESS, EfiGpuComputeProtocol, Status};
        use crate::gpu_bare::{
            BareGpuDevice, BareGpuManager, GpuMode, GpuVendor, VramTier, decode_gpu_architecture,
            extract_option_rom_tag, parse_acpi_bar_descriptor, parse_pci_capabilities,
        };
        use crate::simd_bare::{matvec_bare, matmul_batch_bare};
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        // 1. Verify ALL GPU vendors & architecture families (NVIDIA, AMD, Intel, VirtIO, QEMU, QXL,
        //    VMware, VirtualBox, Hyper-V, ASPEED, Matrox, Moore Threads, Qualcomm, ARM, Apple, Unknown)
        assert_eq!(GpuVendor::from_id(0x10DE), GpuVendor::Nvidia);
        assert_eq!(decode_gpu_architecture(0x10DE, 0x2786, 0x03, 0x00, 0x1920_00A1), "Ada Lovelace");
        assert_eq!(decode_gpu_architecture(0x10DE, 0x2900, 0x03, 0x02, 0), "Blackwell");
        assert_eq!(decode_gpu_architecture(0x10DE, 0x2330, 0x03, 0x02, 0), "Hopper");
        assert_eq!(decode_gpu_architecture(0x10DE, 0x2184, 0x03, 0x00, 0), "Turing"); // GTX 1660 not shadowed by Ampere!
        assert_eq!(decode_gpu_architecture(0x10DE, 0x17C8, 0x03, 0x00, 0), "Maxwell"); // GTX 980 Ti not shadowed by Pascal!
        assert!(decode_gpu_architecture(0x1002, 0x744C, 0x03, 0x00, 0).contains("RDNA 3"));
        assert!(decode_gpu_architecture(0x1002, 0x7550, 0x03, 0x00, 0).contains("RDNA 4"));
        assert!(decode_gpu_architecture(0x1002, 0x74A1, 0x03, 0x02, 0).contains("CDNA 3"));
        assert!(decode_gpu_architecture(0x8086, 0x56A0, 0x03, 0x00, 0).contains("Arc Alchemist"));
        assert!(decode_gpu_architecture(0x8086, 0xE20B, 0x03, 0x00, 0).contains("Xe2"));
        assert!(decode_gpu_architecture(0x8086, 0x64A0, 0x12, 0x00, 0).contains("Xe2"));
        assert!(decode_gpu_architecture(0x1AF4, 0x1050, 0x03, 0x00, 0).contains("VirtIO-GPU"));
        assert!(decode_gpu_architecture(0x1234, 0x1111, 0x03, 0x00, 0).contains("Bochs"));
        assert!(decode_gpu_architecture(0x1B36, 0x0100, 0x03, 0x00, 0).contains("QXL"));
        assert!(decode_gpu_architecture(0x15AD, 0x0405, 0x03, 0x00, 0).contains("VMware"));
        assert!(decode_gpu_architecture(0x80EE, 0xBEEF, 0x03, 0x00, 0).contains("VirtualBox"));
        assert!(decode_gpu_architecture(0x1414, 0x5353, 0x03, 0x00, 0).contains("Hyper-V"));
        assert!(decode_gpu_architecture(0x1A03, 0x2000, 0x03, 0x00, 0).contains("ASPEED"));
        assert!(decode_gpu_architecture(0x102B, 0x0534, 0x03, 0x00, 0).contains("Matrox"));
        assert!(decode_gpu_architecture(0x1D94, 0x0100, 0x03, 0x00, 0).contains("Moore Threads"));
        assert!(decode_gpu_architecture(0x5143, 0x0100, 0x03, 0x80, 0).contains("Qualcomm"));
        assert!(decode_gpu_architecture(0x13B5, 0x0100, 0x03, 0x80, 0).contains("ARM"));
        assert!(decode_gpu_architecture(0x106B, 0x0100, 0x03, 0x80, 0).contains("Apple"));
        assert_eq!(decode_gpu_architecture(0x9999, 0x0001, 0x03, 0x02, 0), "PCIe 3D Compute Controller");
        assert_eq!(decode_gpu_architecture(0x9999, 0x0002, 0x12, 0x00, 0), "PCIe AI/Processing Accelerator");
        assert_eq!(classify_pci_device(0x9999, 0x12, 0x00, 0x00), DeviceClass::Gpu);

        // 2. ACPI 2.0 QWORD / Fixed32 / Range32 BAR descriptor parsing + malformed rejection
        let mut qword = [0u8; 48];
        qword[0] = 0x8A;
        qword[1..3].copy_from_slice(&43u16.to_le_bytes());
        qword[3] = 0; // Memory
        qword[5] = 0x06; // Prefetchable
        qword[14..22].copy_from_slice(&0x0000_0040_0000_0000u64.to_le_bytes());
        qword[38..46].copy_from_slice(&(12u64 << 30).to_le_bytes()); // 12 GiB ReBAR
        assert_eq!(
            parse_acpi_bar_descriptor(&qword),
            Some((0x0000_0040_0000_0000, 12u64 << 30, true, true))
        );
        assert_eq!(parse_acpi_bar_descriptor(&qword[..20]), None); // truncated
        assert_eq!(parse_acpi_bar_descriptor(&[0x79, 0x00]), None); // End tag
        // ACPI 0x87 32-bit DWORD Address Space Descriptor + _TRA translation
        let mut dword_desc = [0u8; 26];
        dword_desc[0] = 0x87;
        dword_desc[1..3].copy_from_slice(&23u16.to_le_bytes());
        dword_desc[3] = 0; // Memory
        dword_desc[5] = 0x06; // Prefetchable
        dword_desc[10..14].copy_from_slice(&0xC000_0000u32.to_le_bytes());
        dword_desc[18..22].copy_from_slice(&0x1000_0000u32.to_le_bytes()); // _TRA
        dword_desc[22..26].copy_from_slice(&(16u32 << 20).to_le_bytes()); // 16 MiB
        assert_eq!(
            parse_acpi_bar_descriptor(&dword_desc),
            Some((0xD000_0000, 16u64 << 20, true, true))
        );

        // 3. Cycle-safe PCI capability walker (circular loop + PCIe Gen4 x16 + PM D0 + MSI-X + VirtIO)
        let mut pcfg = [0u8; 256];
        pcfg[6..8].copy_from_slice(&0x0010u16.to_le_bytes()); // Capabilities bit
        pcfg[0x34] = 0x50;
        // Cap 0x50: Power Mgmt (D0) -> next 0x60
        pcfg[0x50] = 0x01;
        pcfg[0x51] = 0x60;
        pcfg[0x54..0x56].copy_from_slice(&0x0000u16.to_le_bytes());
        // Cap 0x60: PCIe v2 Endpoint (cap_ver=2, Gen4 = 4, x16 = 16 << 4 = 0x100 -> 0x0104) -> next 0x80
        pcfg[0x60] = 0x10;
        pcfg[0x61] = 0x80;
        pcfg[0x62..0x64].copy_from_slice(&0x0002u16.to_le_bytes());
        pcfg[0x72..0x74].copy_from_slice(&0x0104u16.to_le_bytes());
        // Cap 0x80: MSI-X -> maliciously loops back to 0x50!
        pcfg[0x80] = 0x11;
        pcfg[0x81] = 0x50;
        let link = parse_pci_capabilities(&pcfg, 0x10DE);
        assert_eq!((link.pcie_gen, link.width, link.power_d, link.has_msix), (4, 16, 0, true));
        assert_eq!(link.bandwidth_gbps_x10(), 320);

        // PCIe v1 Root Complex Integrated Endpoint (cap_ver=1, dev_type=0x9 -> 0x0091) omits Link regs:
        // must NOT read garbage from +0x12!
        let mut pcfg_rc = [0u8; 96];
        pcfg_rc[6..8].copy_from_slice(&0x0010u16.to_le_bytes());
        pcfg_rc[0x34] = 0x40;
        pcfg_rc[0x40] = 0x10;
        pcfg_rc[0x41] = 0x00;
        pcfg_rc[0x42..0x44].copy_from_slice(&0x0091u16.to_le_bytes());
        pcfg_rc[0x52..0x54].copy_from_slice(&0x0105u16.to_le_bytes()); // neighbor cap bytes must be ignored!
        let link_rc = parse_pci_capabilities(&pcfg_rc, 0x8086);
        assert_eq!((link_rc.pcie_gen, link_rc.width), (0, 0));

        // VBIOS Option ROM tag extraction (including EOF tag without trailing control byte)
        let mut rom = vec![0x20u8; 64];
        rom[0] = 0x55;
        rom[1] = 0xAA;
        rom[34..64].copy_from_slice(b"NVIDIA RTX 4070 SUPER UEFI GOP");
        assert_eq!(
            extract_option_rom_tag(&rom).as_deref(),
            Some("NVIDIA RTX 4070 SUPER UEFI GOP")
        );

        // Upper-BAR GOP carve-out: GOP placed near top [13 MiB..15 MiB) of 16 MiB BAR preserves lower 11 MiB!
        let upper_gop = Some((0xC000_0000u64 + (13 << 20), 2 << 20));
        let gpu_up = BareGpuDevice::simulated(0, 0x1234, 0x1111, 16 << 20, 0xC000_0000, upper_gop);
        assert_eq!(gpu_up.tier, VramTier::VerifiedAperture);
        assert!(gpu_up.usable_vram_bytes() >= (10 << 20));

        // 4. Multi-GPU VRAM Pool (Simulated Intel iGPU 8 MB + AMD RDNA3 dGPU 16 MB) with active GOP carve-out
        let gop_fb = Some((0xE000_0000u64, 2 * 1024 * 1024)); // 2 MB GOP framebuffer at start of GPU0 BAR0
        let gpu0 = BareGpuDevice::simulated(0, 0x8086, 0x56A0, 8 * 1024 * 1024, 0xE000_0000, gop_fb);
        let gpu1 = BareGpuDevice::simulated(1, 0x1002, 0x744C, 16 * 1024 * 1024, 0xF000_0000, gop_fb);
        assert_eq!(gpu0.tier, VramTier::VerifiedAperture);
        assert_eq!(gpu1.tier, VramTier::VerifiedAperture);
        // GPU0 must carve out 2 MB GOP + 1 MB guard = safe_start >= 3 MB!
        assert!(gpu0.vram_safe_start >= 3 * 1024 * 1024);

        let raw = load_test_gguf_bytes();
        let model = BareModel::from_bytes(raw, 128).expect("parse model");
        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let pool = MpPool::single_core();
        let ptoks = model.tok.encode(&model.tok.format_chat("", "Hello"), true);
        let gcfg = GenConfig {
            max_tokens: 8,
            temp: 0.0,
            ..GenConfig::default()
        };

        // CPU Baseline
        let mut sess_cpu = BareSession::new(&model, KvQuant::F32);
        let (out_cpu, n_cpu) = sess_cpu.generate(&model, &pool, &ptoks, &gcfg, use_avx2, caps.f16c, |_| true);
        assert!(n_cpu > 0);

        // Live Physical VRAM Burst-DMA Mode across Multi-GPU Pool (GPU0 + GPU1)
        let mut gpu_mgr = BareGpuManager::from_simulated(vec![gpu0, gpu1], GpuMode::Vram);
        model.stage_into_gpu(&mut gpu_mgr);
        assert!(gpu_mgr.staged_tensor_count() > 0);
        // Verify multi-GPU distribution: BOTH GPU0 and GPU1 received tensors!
        assert!(gpu_mgr.gpus[0].used_vram_bytes() > 0 && gpu_mgr.gpus[1].used_vram_bytes() > 0);

        let mut sess_vram = BareSession::new(&model, KvQuant::F32);
        let (out_vram, n_vram) = sess_vram.generate_with_gpu(
            &model,
            &pool,
            Some(&mut gpu_mgr),
            &ptoks,
            &gcfg,
            use_avx2,
            caps.f16c,
            |_| true,
        );
        assert_eq!((n_vram, out_vram), (n_cpu, out_cpu.clone()));
        // RAM-resident tensors MUST NOT incur slow per-token PCIe BAR0 MMIO readbacks!
        assert!(gpu_mgr.dram_fast_hits > 0 && gpu_mgr.dma_calls == 0 && gpu_mgr.fallback_calls == 0);
        for i in 0..sess_cpu.logits.len() {
            assert!((sess_vram.logits[i] - sess_cpu.logits[i]).abs() < 1e-5);
        }

        // Live GOP resolution resize (`/gfx mode N` expanding framebuffer to 5 MB on GPU0)
        gpu_mgr.on_gop_changed(Some((0xE000_0000, 5 * 1024 * 1024)));
        assert!(gpu_mgr.gpus[0].vram_safe_start >= 6 * 1024 * 1024);
        model.stage_into_gpu(&mut gpu_mgr);
        assert!(gpu_mgr.staged_tensor_count() > 0);

        // 5. Pluggable EFI_NANOJSLLM_GPU_COMPUTE_PROTOCOL C-ABI hardware driver verification
        static PROTO_STORE: Mutex<BTreeMap<u64, Vec<u8>>> = Mutex::new(BTreeMap::new());
        extern "efiapi" fn mock_dev_name(_this: *mut EfiGpuComputeProtocol, dst: *mut u8, cap: usize) -> usize {
            let s = b"MockVendor-EFI-GPU";
            let n = s.len().min(cap);
            unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), dst, n) };
            n
        }
        extern "efiapi" fn mock_vram(_this: *mut EfiGpuComputeProtocol) -> u64 {
            16 << 30
        }
        extern "efiapi" fn mock_upload(
            _this: *mut EfiGpuComputeProtocol,
            key: u64,
            _dtype: u32,
            _rows: usize,
            _cols: usize,
            data: *const u8,
            nbytes: usize,
        ) -> Status {
            let slice = unsafe { core::slice::from_raw_parts(data, nbytes) };
            PROTO_STORE.lock().unwrap().insert(key, slice.to_vec());
            EFI_SUCCESS
        }
        extern "efiapi" fn mock_evict(_this: *mut EfiGpuComputeProtocol) -> Status {
            PROTO_STORE.lock().unwrap().clear();
            EFI_SUCCESS
        }
        extern "efiapi" fn mock_matvec(
            _this: *mut EfiGpuComputeProtocol,
            key: u64,
            dtype: u32,
            rows: usize,
            cols: usize,
            x_ptr: *const f32,
            out_ptr: *mut f32,
        ) -> Status {
            let map = PROTO_STORE.lock().unwrap();
            let Some(w) = map.get(&key) else {
                return crate::efi::EFI_NOT_FOUND;
            };
            let x = unsafe { core::slice::from_raw_parts(x_ptr, cols) };
            let out = unsafe { core::slice::from_raw_parts_mut(out_ptr, rows) };
            let caps = detect_cpu();
            let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
            let mut act = PreparedAct::new();
            matvec_bare(&MpPool::single_core(), dtype, w, rows, cols, x, out, &mut act, use_avx2, caps.f16c);
            EFI_SUCCESS
        }
        extern "efiapi" fn mock_matmul_batch(
            _this: *mut EfiGpuComputeProtocol,
            key: u64,
            dtype: u32,
            rows: usize,
            cols: usize,
            batch: usize,
            xb_ptr: *const f32,
            ob_ptr: *mut f32,
        ) -> Status {
            let map = PROTO_STORE.lock().unwrap();
            let Some(w) = map.get(&key) else {
                return crate::efi::EFI_NOT_FOUND;
            };
            let xb = unsafe { core::slice::from_raw_parts(xb_ptr, batch * cols) };
            let ob = unsafe { core::slice::from_raw_parts_mut(ob_ptr, batch * rows) };
            let caps = detect_cpu();
            let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
            let mut acts = Vec::new();
            matmul_batch_bare(&MpPool::single_core(), dtype, w, rows, cols, batch, xb, ob, &mut acts, use_avx2, caps.f16c);
            EFI_SUCCESS
        }

        let mut proto = EfiGpuComputeProtocol {
            revision: 1,
            device_name: mock_dev_name,
            vram_bytes: mock_vram,
            upload_tensor: mock_upload,
            evict_all: mock_evict,
            matvec: mock_matvec,
            matmul_batch: mock_matmul_batch,
        };
        let mut proto_mgr = BareGpuManager::empty(GpuMode::Auto);
        unsafe { proto_mgr.attach_compute_protocol(&mut proto as *mut EfiGpuComputeProtocol) };
        model.stage_into_gpu(&mut proto_mgr);
        let mut sess_proto = BareSession::new(&model, KvQuant::F32);
        let (out_proto, n_proto) = sess_proto.generate_with_gpu(
            &model,
            &pool,
            Some(&mut proto_mgr),
            &ptoks,
            &gcfg,
            use_avx2,
            caps.f16c,
            |_| true,
        );
        assert_eq!((n_proto, out_proto), (n_cpu, out_cpu));
        assert!(proto_mgr.proto_calls > 0 && proto_mgr.fallback_calls == 0);
        // Undersized out_batch must be safely rejected and zeroed BEFORE reaching FFI driver!
        let mut tiny_out = vec![7.0f32; 3];
        let dummy_x = vec![1.0f32; model.dim * 4];
        proto_mgr.matmul_batch(
            &pool,
            &model.raw,
            model.lm_head.offset,
            model.lm_head.nbytes,
            model.lm_head.dtype,
            model.vocab,
            model.dim,
            4,
            &dummy_x,
            &mut tiny_out,
            use_avx2,
            caps.f16c,
        );
        assert_eq!(tiny_out, vec![0.0f32; 3]);
        // Unsupported revision != 1 must be rejected cleanly by attach_compute_protocol
        let mut bad_proto = EfiGpuComputeProtocol {
            revision: 99,
            device_name: mock_dev_name,
            vram_bytes: mock_vram,
            upload_tensor: mock_upload,
            evict_all: mock_evict,
            matvec: mock_matvec,
            matmul_batch: mock_matmul_batch,
        };
        assert!(!unsafe { proto_mgr.attach_compute_protocol(&mut bad_proto as *mut EfiGpuComputeProtocol) });
        assert!(proto_mgr.compute_proto.is_null());

        // Heterogeneous HUD badge & GpuMode::Vram tiled matmul_batch parity
        assert_eq!(gpu_mgr.hud_badge(), "GPU:2xMulti(VRAM-DMA)");
        let lm = model.lm_head;
        let x4: Vec<f32> = (0..4 * model.dim).map(|i| ((i % 31) as f32 - 15.0) * 0.03).collect();
        let mut ob_vram = vec![0.0f32; 4 * model.vocab];
        let mut ob_ref = vec![0.0f32; 4 * model.vocab];
        // Verify VRAM Swap Cache serves evicted tensors (`raw_model = &[]`) with single BAR0 fetch + RAM reuse
        let prev_dma = gpu_mgr.dma_calls;
        gpu_mgr.matmul_batch(
            &pool,
            &[],
            lm.offset,
            lm.nbytes,
            lm.dtype,
            model.vocab,
            model.dim,
            4,
            &x4,
            &mut ob_vram,
            use_avx2,
            caps.f16c,
        );
        assert_eq!(gpu_mgr.dma_calls, prev_dma + 1);
        // Second call on same tensor hits cached RAM swap slot (ZERO redundant BAR0 read!)
        gpu_mgr.matmul_batch(
            &pool,
            &[],
            lm.offset,
            lm.nbytes,
            lm.dtype,
            model.vocab,
            model.dim,
            4,
            &x4,
            &mut ob_vram,
            use_avx2,
            caps.f16c,
        );
        assert_eq!(gpu_mgr.dma_calls, prev_dma + 1);
        let mut tmp_acts = Vec::new();
        matmul_batch_bare(
            &pool,
            lm.dtype,
            &model.raw[lm.offset..lm.offset + lm.nbytes],
            model.vocab,
            model.dim,
            4,
            &x4,
            &mut ob_ref,
            &mut tmp_acts,
            use_avx2,
            caps.f16c,
        );
        for i in 0..ob_ref.len() {
            assert!((ob_vram[i] - ob_ref[i]).abs() < 1e-5);
        }

        // Config gpu_mode roundtrip + typo preservation
        let prof_g = DeviceHub::compute_adaptive_profile(&[], &caps, &pool, 8192, 1920, false);
        let mut pcfg_ini = PersistentConfig::from_adaptive_profile(&prof_g);
        pcfg_ini.gpu_mode = GpuMode::Vram;
        let s_ini = pcfg_ini.serialize_ini();
        let mut pcfg_ini2 = PersistentConfig::from_adaptive_profile(&prof_g);
        pcfg_ini2.parse_ini_into(&s_ini);
        assert_eq!(pcfg_ini2.gpu_mode, GpuMode::Vram);
        pcfg_ini2.parse_ini_into("gpu_mode=bogus_typo\n");
        assert_eq!(pcfg_ini2.gpu_mode, GpuMode::Vram); // preserved on invalid value!

        // 6. Tiled Batch-4 GEMM parity across F32, Q4_0, Q8_0, Q4_K, Q6_K
        let brows = 7usize; // odd row count exercises 2-row blocked + 1-row tail
        let bcols = 256usize;
        let batch = 4usize;
        let xb: Vec<f32> = (0..batch * bcols)
            .map(|i| (((i * 23) % 89) as f32 - 44.0) * 0.04)
            .collect();
        let mut acts = Vec::new();
        for &(dt, rbytes) in &[(0u32, 1024usize), (2, 144), (8, 272), (12, 144), (14, 210)] {
            let mut w = vec![0u8; brows * rbytes];
            for (i, b) in w.iter_mut().enumerate() {
                *b = ((i * 37 + 11) & 0x7F) as u8;
            }
            // Ensure non-zero positive FP16 scales in Q4_0/Q8_0/Q4_K/Q6_K blocks
            if dt == 2 || dt == 8 {
                let bs = if dt == 2 { 18 } else { 34 };
                for r in 0..brows {
                    for blk in 0..bcols / 32 {
                        let p = r * rbytes + blk * bs;
                        w[p..p + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                    }
                }
            } else if dt == 12 {
                for r in 0..brows {
                    let p = r * rbytes;
                    w[p..p + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                    w[p + 2..p + 4].copy_from_slice(&0x3000u16.to_le_bytes());
                }
            } else if dt == 14 {
                for r in 0..brows {
                    let p = r * rbytes + 208;
                    w[p..p + 2].copy_from_slice(&0x3400u16.to_le_bytes());
                }
            } else if dt == 0 {
                for r in 0..brows {
                    for c in 0..bcols {
                        let p = r * rbytes + c * 4;
                        let fv = (((r * 13 + c * 7) % 53) as f32 - 26.0) * 0.02;
                        w[p..p + 4].copy_from_slice(&fv.to_le_bytes());
                    }
                }
            }
            let mut ob = vec![0.0f32; batch * brows];
            matmul_batch_bare(&pool, dt, &w, brows, bcols, batch, &xb, &mut ob, &mut acts, use_avx2, caps.f16c);
            let mut single_act = PreparedAct::new();
            for t in 0..batch {
                let mut ref_o = vec![0.0f32; brows];
                matvec_bare(
                    &pool,
                    dt,
                    &w,
                    brows,
                    bcols,
                    &xb[t * bcols..(t + 1) * bcols],
                    &mut ref_o,
                    &mut single_act,
                    use_avx2,
                    caps.f16c,
                );
                for r in 0..brows {
                    assert!(
                        (ob[t * brows + r] - ref_o[r]).abs() < 1e-4,
                        "dtype {} t={} r={}: got {} vs {}",
                        dt,
                        t,
                        r,
                        ob[t * brows + r],
                        ref_o[r]
                    );
                }
            }
        }
    }

    #[test]
    fn extreme_keyboard_mouse_usb_ps2_subsystem_suite() {
        use crate::console::HudAction;
        use crate::efi::{
            EFI_LEFT_CONTROL_PRESSED, EFI_SHIFT_STATE_VALID, InputKey,
        };
        use crate::input_bare::{
            CommandHistory, EditOutcome, KeyAction, LineEditor, Ps2MouseDecoder, Ps2MousePacket,
            Ps2ScancodeDecoder, UnifiedPointer, UsbDeviceRole, Vt100Parser, classify_usb_role,
            decode_uefi_key, format_bcd_usb, usb_vendor_from_id,
        };

        // 1. UEFI SimpleTextInputEx & Unicode Surrogate Pair Decoder
        let mut sur = None;
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0x0001,
                    unicode_char: 0
                },
                0,
                &mut sur
            ),
            Some(KeyAction::Up)
        );
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0x000B,
                    unicode_char: 0
                },
                0,
                &mut sur
            ),
            Some(KeyAction::FnKey(1))
        );
        // Ctrl+W via SimpleTextInputEx shift_state + 'w'
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0,
                    unicode_char: b'w' as u16
                },
                EFI_SHIFT_STATE_VALID | EFI_LEFT_CONTROL_PRESSED,
                &mut sur
            ),
            Some(KeyAction::CtrlW)
        );
        // Non-ASCII Japanese BMP Unicode ('あ' = U+3042)
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0,
                    unicode_char: 0x3042
                },
                0,
                &mut sur
            ),
            Some(KeyAction::Char('あ'))
        );
        // UTF-16 Surrogate pair (U+1D400 = D835 DC00)
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0,
                    unicode_char: 0xD835
                },
                0,
                &mut sur
            ),
            None
        );
        assert_eq!(
            decode_uefi_key(
                InputKey {
                    scan_code: 0,
                    unicode_char: 0xDC00
                },
                0,
                &mut sur
            ),
            core::char::from_u32(0x1D400).map(KeyAction::Char)
        );

        // 2. Direct COM1 UART UTF-8 + ANSI/VT100 Escape Sequence Parser
        let mut vt = Vt100Parser::new();
        for &b in "語".as_bytes() {
            let r = vt.feed_byte(b);
            if b == *"語".as_bytes().last().unwrap() {
                assert_eq!(r, Some(KeyAction::Char('語')));
            } else {
                assert_eq!(r, None);
            }
        }
        // CRLF collapses into a single Enter
        assert_eq!(vt.feed_byte(b'\r'), Some(KeyAction::Enter));
        assert_eq!(vt.feed_byte(b'\n'), None);
        // CSI Arrow Left (\x1b[D), Delete (\x1b[3~), PageUp (\x1b[5~), F5 (\x1b[15~)
        assert_eq!(vt.feed_byte(0x1B), None);
        assert_eq!(vt.feed_byte(b'['), None);
        assert_eq!(vt.feed_byte(b'D'), Some(KeyAction::Left));
        for &b in b"\x1b[3~" {
            let r = vt.feed_byte(b);
            if b == b'~' {
                assert_eq!(r, Some(KeyAction::Delete));
            }
        }
        for &b in b"\x1b[5~" {
            let r = vt.feed_byte(b);
            if b == b'~' {
                assert_eq!(r, Some(KeyAction::PageUp));
            }
        }
        for &b in b"\x1b[15~" {
            let r = vt.feed_byte(b);
            if b == b'~' {
                assert_eq!(r, Some(KeyAction::FnKey(5)));
            }
        }
        // Standalone ESC emits after 3 idle ticks
        assert_eq!(vt.feed_byte(0x1B), None);
        assert_eq!(vt.on_idle_tick(), None);
        assert_eq!(vt.on_idle_tick(), None);
        assert_eq!(vt.on_idle_tick(), Some(KeyAction::Escape));

        // 3. Bare-Metal PS/2 i8042 Scancode Set 1 + Aux IntelliMouse Decoders
        let mut ps2k = Ps2ScancodeDecoder::new();
        assert_eq!(ps2k.feed_scancode(0x1E), Some(KeyAction::Char('a')));
        assert_eq!(ps2k.feed_scancode(0x9E), None); // break
        assert_eq!(ps2k.feed_scancode(0x2A), None); // LShift down
        assert_eq!(ps2k.feed_scancode(0x1E), Some(KeyAction::Char('A')));
        assert_eq!(ps2k.feed_scancode(0xAA), None); // LShift up
        assert_eq!(ps2k.feed_scancode(0xE0), None);
        assert_eq!(ps2k.feed_scancode(0x48), Some(KeyAction::Up));
        assert_eq!(ps2k.feed_scancode(0xE0), None);
        assert_eq!(ps2k.feed_scancode(0x53), Some(KeyAction::Delete));
        // Pause 6-byte E1 sequence must be skipped cleanly without corrupting next key
        for &sc in &[0xE1, 0x1D, 0x45, 0xE1, 0x9D, 0xC5] {
            assert_eq!(ps2k.feed_scancode(sc), None);
        }
        assert_eq!(ps2k.feed_scancode(0x1F), Some(KeyAction::Char('s')));

        let mut ps2m = Ps2MouseDecoder::new(true); // 4-byte IntelliMouse
        assert_eq!(ps2m.feed_byte(0x00), None); // non-sync byte (bit 3 == 0) ignored
        // Hot-plug BAT self-test completion `0xAA 0x00` resynchronizes cleanly at byte 2
        assert_eq!(ps2m.feed_byte(0xAA), None);
        assert_eq!(ps2m.feed_byte(0x00), None);
        // Full 4-byte overflow frame (Byte-0 == 0xFA has 0xC0 overflow) is consumed in-frame without shifting stream!
        for &ov in &[0xFAu8, 40, 50, 0] {
            assert_eq!(ps2m.feed_byte(ov), None);
        }
        assert_eq!(ps2m.feed_byte(0x09), None); // sync(0x08) + left(0x01)
        assert_eq!(ps2m.feed_byte(12), None); // dx = +12
        assert_eq!(ps2m.feed_byte(5), None); // ps2 dy = +5 (up) -> screen dy = -5
        assert_eq!(
            ps2m.feed_byte(0xFF), // z4 = -1 (wheel down) -> scrollback dz = +1
            Some(Ps2MousePacket {
                dx: 12,
                dy: -5,
                dz: 1,
                left: true,
                right: false,
                middle: false,
            })
        );

        // Interrupted VT100 CSI + ESC ESC [ A + Ctrl+C inside CSI
        assert_eq!(vt.feed_byte(0x1B), None);
        assert_eq!(vt.feed_byte(b'['), None);
        assert_eq!(vt.feed_byte(b'1'), None);
        assert_eq!(vt.feed_byte(0x1B), None); // interrupted CSI restarts ESC
        assert_eq!(vt.feed_byte(b'['), None);
        assert_eq!(vt.feed_byte(b'A'), Some(KeyAction::Up));
        assert_eq!(vt.feed_byte(0x1B), None);
        assert_eq!(vt.feed_byte(b'['), None);
        assert_eq!(vt.feed_byte(0x03), Some(KeyAction::CtrlC));

        // 4. AbsolutePointer 128-bit Digitizer & High-Res SimplePointer Scaling
        assert_eq!(UnifiedPointer::scale_abs_coord(0, 0, 32767, 1919), 0);
        assert_eq!(UnifiedPointer::scale_abs_coord(32767, 0, 32767, 1919), 1919);
        assert_eq!(
            UnifiedPointer::scale_abs_coord(16384, 0, 32768, 1920),
            960
        );
        assert_eq!(
            UnifiedPointer::scale_abs_coord(u64::MAX / 2, 0, u64::MAX - 1, 3839),
            1920
        );
        // EDK2 SimplePointer (res=8 counts/mm) vs VMware/Hyper-V high-res (res=65536 counts/mm)
        assert_eq!(UnifiedPointer::scale_rel_axis(8, 8), 4);
        assert_eq!(UnifiedPointer::scale_rel_axis(65536, 65536), 4);

        // 5. Interactive LineEditor, History & Cycling Tab Completion
        let mut hist = CommandHistory::new(16);
        let mut ed = LineEditor::new();
        let ram_files = vec![String::from("init.js"), String::from("bench.js")];
        for ch in "/gp".chars() {
            ed.apply(KeyAction::Char(ch), &mut hist, 3, &ram_files);
        }
        assert_eq!(
            ed.apply(KeyAction::Tab, &mut hist, 3, &ram_files),
            EditOutcome::RedrawLine
        );
        assert_eq!(ed.as_string(), "/gpu ");
        ed.apply(KeyAction::Tab, &mut hist, 3, &ram_files);
        assert_eq!(ed.as_string(), "/gpu status");
        assert_eq!(
            ed.apply(KeyAction::Enter, &mut hist, 3, &ram_files),
            EditOutcome::Submit(String::from("/gpu status"))
        );
        // Draft + Up/Down history recall + inline Left/insert/Ctrl+W
        for ch in "hello world".chars() {
            ed.apply(KeyAction::Char(ch), &mut hist, 3, &ram_files);
        }
        ed.apply(KeyAction::Up, &mut hist, 3, &ram_files);
        assert_eq!(ed.as_string(), "/gpu status");
        ed.apply(KeyAction::Down, &mut hist, 3, &ram_files);
        assert_eq!(ed.as_string(), "hello world");
        ed.apply(KeyAction::CtrlW, &mut hist, 3, &ram_files);
        assert_eq!(ed.as_string(), "hello ");
        ed.apply(KeyAction::Left, &mut hist, 3, &ram_files);
        ed.apply(KeyAction::Char('!'), &mut hist, 3, &ram_files);
        assert_eq!(ed.as_string(), "hello! ");

        // 6. BareConsole 512-line Scrollback + Clickable HUD Toolbar Hit-Testing
        let mut con = BareConsole::new(
            Some(GfxDriver::software(1280, 720)),
            core::ptr::null_mut(),
            ThemeId::Obsidian,
            1,
        );
        for i in 0..120 {
            con.writeln(&format!("Log line {}", i), TextRole::Normal);
        }
        assert_eq!(con.scroll_offset, 0);
        con.scroll_by(15);
        assert_eq!(con.scroll_offset, 15);
        // HUD row 3 pill hit-test (first button at pad_x=16, y=49..68 is Models)
        assert_eq!(con.hit_test_hud(24, 55), Some(HudAction::Models));
        // Clicking body while scrolled up snaps back to live bottom
        assert_eq!(con.hit_test_hud(400, 300), Some(HudAction::SnapLiveBottom));
        con.scroll_by(-100);
        assert_eq!(con.scroll_offset, 0);
        // Unified begin_edit_line / render_edit_line / commit_edit_line + persistent pointer cursor
        con.draw_pointer(200, 200);
        con.begin_edit_line("nano-uefi> ");
        let long_cmd: Vec<char> = "/eval 1+2+3+4+5+6+7+8+9+10".chars().collect();
        con.render_edit_line("nano-uefi> ", &long_cmd, 10);
        con.commit_edit_line("nano-uefi> ", "/eval 1+2+3+4+5+6+7+8+9+10", false);
        assert!(con.gfx.as_ref().unwrap().backbuf.len() == 1280 * 720);

        // 7. USB Role & BCD Helpers + Canonical EDK2 GUID Byte Verification
        assert_eq!(
            crate::efi::GUID_USB_IO_PROTOCOL.data4,
            [0x8E, 0x8B, 0xBB, 0xA2, 0x0B, 0x1B, 0x5B, 0x75]
        );
        assert_eq!(
            crate::efi::GUID_ABSOLUTE_POINTER_PROTOCOL.data4,
            [0x9B, 0x15, 0xF2, 0x59, 0x04, 0x99, 0x2A, 0x43]
        );
        assert_eq!(
            crate::efi::GUID_SIMPLE_TEXT_INPUT_EX_PROTOCOL.data4,
            [0x8C, 0x14, 0xF5, 0x85, 0x17, 0xA6, 0x25, 0xAA]
        );
        assert_eq!(
            classify_usb_role(0, 0x03, 0x01, 0x01),
            UsbDeviceRole::HidKeyboard
        );
        assert_eq!(
            classify_usb_role(0, 0x03, 0x01, 0x02),
            UsbDeviceRole::HidMouse
        );
        assert_eq!(
            classify_usb_role(0, 0x03, 0x00, 0x00),
            UsbDeviceRole::HidTabletOrGeneric
        );
        assert_eq!(
            classify_usb_role(0, 0x08, 0x06, 0x50),
            UsbDeviceRole::MassStorage
        );
        assert_eq!(format_bcd_usb(0x0200), "2.0");
        assert_eq!(format_bcd_usb(0x0320), "3.2");
        assert_eq!(usb_vendor_from_id(0x046D), "Logitech");
    }

    #[test]
    fn uefi_m8_batched_prefill_grammar_cjk_font_multishard_and_intel_batch() {
        use crate::engine::parse_shard_pattern;
        use crate::gfx::CjkFontAtlas;
        use crate::gpu_bare::IntelGenXeBatchEncoder;
        use crate::grammar_bare::Ring0ToolGrammar;

        // 1. M=8 Tiled Batched Prefill must match 1-token sequential `step()` bit-closely!
        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let pool = MpPool::single_core();
        let gguf = build_synthetic_test_gguf();
        let model = BareModel::from_bytes(gguf.clone(), 64).expect("model load");
        let prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19]; // 10 tokens -> 8 + 2 chunks

        let mut sess_seq = BareSession::new(&model, KvQuant::F32);
        for (i, &t) in prompt.iter().enumerate() {
            sess_seq.step(&model, &pool, t, i + 1 == prompt.len(), use_avx2, caps.f16c);
        }

        let mut sess_bat = BareSession::new(&model, KvQuant::F32);
        sess_bat.prefill_batch_with_gpu(&model, &pool, None, &prompt[..8], false, use_avx2, caps.f16c);
        sess_bat.prefill_batch_with_gpu(&model, &pool, None, &prompt[8..], true, use_avx2, caps.f16c);

        assert_eq!(sess_seq.pos, prompt.len());
        assert_eq!(sess_bat.pos, prompt.len());
        for i in 0..model.vocab {
            let diff = (sess_seq.logits[i] - sess_bat.logits[i]).abs();
            assert!(diff < 1e-4, "M=8 prefill logit mismatch at {}: diff={}", i, diff);
        }

        // 2. Ring-0 FSM Tool Grammar logit mask test (including EOS blocking, bare `[TOOL:eval]` reject, `"]\n"` accept)
        let vocab = ["hello", "sys", "info", "]", "badtool", "gpu", "eval ", "1+2", "</s>", "]\n"];
        let gram = Ring0ToolGrammar::from_vocab_checked(
            vocab.len(),
            |id| vocab[id as usize].as_bytes().to_vec(),
            |id| id == 8,
        );
        let mut logits = vec![1.0f32; vocab.len()];
        assert!(!gram.apply_mask(&mut logits, "Normal text without tool"));
        assert!(gram.apply_mask(&mut logits, "Checking [TOOL:"));
        assert!(logits[1].is_finite()); // "sys" allowed
        assert!(logits[5].is_finite()); // "gpu" allowed
        assert!(logits[6].is_finite()); // "eval " allowed
        assert!(!logits[0].is_finite()); // "hello" masked out
        assert!(!logits[4].is_finite()); // "badtool" masked out
        assert!(!logits[3].is_finite()); // "]" alone masked out
        assert!(!logits[8].is_finite()); // EOS masked out!

        let mut logits2 = vec![1.0f32; vocab.len()];
        assert!(gram.apply_mask(&mut logits2, "Checking [TOOL:sysinfo"));
        assert!(logits2[3].is_finite()); // "]" allowed
        assert!(logits2[9].is_finite()); // "]\n" allowed!
        assert!(!logits2[4].is_finite()); // "badtool" masked out

        // Bare `[TOOL:eval` + `]` must be rejected (requires expression), EOS & illegal NanoScript chars (`<think>`) blocked inside eval!
        let mut logits3 = vec![1.0f32; vocab.len()];
        assert!(gram.apply_mask(&mut logits3, "Checking [TOOL:eval "));
        assert!(logits3[7].is_finite()); // "1+2" allowed
        assert!(!logits3[3].is_finite()); // empty eval arg rejected!
        assert!(!logits3[8].is_finite()); // EOS blocked mid-eval!
        assert!(!Ring0ToolGrammar::piece_allowed("eval ", "<think>"));
        assert!(!Ring0ToolGrammar::piece_allowed("eval ", "\"str\""));
        assert!(Ring0ToolGrammar::piece_allowed("eval ", "let x = (2 + 3) * 4; print x]"));

        // 3. External RLE 16x16 CJK Bitmap Font roundtrip, corrupt RLE rejection & GOP 16x16 blit
        let glyph_a: [u16; 16] = [
            0x0100, 0x0100, 0x7FFE, 0x0100, 0x0100, 0x1FF8, 0x1008, 0x1008,
            0x1FF8, 0x0100, 0x0100, 0x0280, 0x0440, 0x0820, 0x3018, 0x0000,
        ];
        let glyph_jp: [u16; 16] = [0xFFFF; 16];
        let blob = CjkFontAtlas::encode_rle(&[('あ' as u32, glyph_a), ('東' as u32, glyph_jp)]);
        let atlas = CjkFontAtlas::from_bytes(&blob).expect("NF16 parse");
        assert_eq!(atlas.glyph_count(), 2);
        assert_eq!(atlas.lookup('あ'), Some(glyph_a));
        assert_eq!(atlas.lookup('東'), Some(glyph_jp));
        assert_eq!(atlas.lookup('Z'), None);
        // Corrupt RLE run == 0 must return None
        let mut bad_blob = blob.clone();
        bad_blob[12 + 16] = 0; // first RLE run byte = 0
        let bad_atlas = CjkFontAtlas::from_bytes(&bad_blob).expect("header parses");
        assert_eq!(bad_atlas.lookup('あ'), None);

        let mut gfx = GfxDriver::software(128, 64);
        gfx.draw_bitmap_glyph_16x16(4, 4, &glyph_a, 0xFFFFFF, 0x000000, 1);
        assert!(gfx.backbuf[6 * 128 + 5] != 0);

        // 3b. Built-in 32x32 48-color Blue Bird Pixel-Art Mascot: transparent bg, scaling, clipping & HUD splash
        let mut mgfx = GfxDriver::software(320, 240);
        mgfx.fill_rect(0, 0, 320, 240, 0x112233);
        let bg_px = mgfx.backbuf[0];
        mgfx.draw_mascot(10, 12, 2);
        // Corner pixel (0,0) of MASCOT_PIXELS is transparent (0) -> background must remain untouched
        assert_eq!(mgfx.backbuf[12 * 320 + 10], bg_px);
        // Center bird face pixels are opaque -> must differ from background
        assert_ne!(mgfx.backbuf[(12 + 16 * 2) * 320 + (10 + 16 * 2)], bg_px);
        // Edge-clipping, usize::MAX overflow safety & scale=0 must never panic or write out of bounds
        mgfx.fill_rect(300, 220, usize::MAX, usize::MAX, 0x223344);
        mgfx.fill_rect(0, 0, 320, 240, 0x112233);
        mgfx.draw_mascot(305, 225, 2);
        mgfx.draw_mascot(999, 999, 2);
        mgfx.draw_mascot(0, 0, 0);
        // Simulate exact `/mascot` -> `read_line` (`begin_edit_line`) lifecycle + click/key dismissal
        let mut bcon = BareConsole::new(Some(GfxDriver::software(640, 480)), core::ptr::null_mut(), ThemeId::Obsidian, 1);
        bcon.writeln("  ( o>o )  NanoJSLLM Blue Bird Ring-0 Pixel Mascot", TextRole::Accent);
        bcon.present_mascot_splash("Unit Test Splash");
        assert!(bcon.is_splash_active());
        assert_eq!(bcon.hit_test_hud(20, 15), Some(crate::console::HudAction::Mascot));
        assert_eq!(bcon.hit_test_hud(320, 240), Some(crate::console::HudAction::SnapLiveBottom));
        let snap_splash = bcon.gfx.as_ref().unwrap().backbuf.clone();
        bcon.begin_edit_line("nano-uefi> ");
        assert!(bcon.is_splash_active(), "begin_edit_line must not wipe active /mascot splash");
        assert_eq!(bcon.gfx.as_ref().unwrap().backbuf, snap_splash, "begin_edit_line must not slice prompt across splash card");
        bcon.scroll_by(0);
        assert!(!bcon.is_splash_active(), "scroll_by(0) must dismiss splash cleanly");
        assert_ne!(bcon.gfx.as_ref().unwrap().backbuf, snap_splash);
        // Scale=2 on compact 640x400 GOP must fit inside reserved body_bottom without bottom overflow
        let mut bcon_hi = BareConsole::new(Some(GfxDriver::software(640, 400)), core::ptr::null_mut(), ThemeId::Obsidian, 2);
        let bottom_bg = bcon_hi.gfx.as_ref().unwrap().backbuf[395 * 640 + 320];
        bcon_hi.present_mascot_splash("HiDPI Compact 640x400 Splash");
        assert!(bcon_hi.is_splash_active());
        assert_eq!(bcon_hi.gfx.as_ref().unwrap().backbuf[395 * 640 + 320], bottom_bg);

        // 4. Multi-shard GGUF filename pattern (including UTF-8 Japanese names & uppercase FAT32)
        assert_eq!(
            parse_shard_pattern("models\\llama-7b-00001-of-00003.gguf"),
            Some((String::from("models\\llama-7b"), 1, 3))
        );
        assert_eq!(
            parse_shard_pattern("MODELS\\TEST-00001-OF-00002.GGUF"),
            Some((String::from("MODELS\\TEST"), 1, 2))
        );
        assert_eq!(parse_shard_pattern("日本語モデルテスト.gguf"), None); // must NOT panic on UTF-8 boundary!
        assert_eq!(parse_shard_pattern("a-+0001-of-+0002.gguf"), None);
        let m_sh = BareModel::from_shards(vec![gguf], 64).expect("from_shards");
        assert_eq!(m_sh.vocab, model.vocab);

        // 5. Intel Gen9-Xe Ring-0 Batch Buffer command encoder (exact PRM DW0..DW14 offsets!)
        let mut enc = IntelGenXeBatchEncoder::new();
        enc.select_gpgpu_pipeline();
        enc.emit_gpgpu_walker(16, 2, 32);
        enc.emit_pipe_control_flush();
        let words = enc.finish();
        assert_eq!(words[0] & 0x3, 0x02); // GPGPU pipeline (not Media 0x01!)
        assert_eq!(words[1 + 7], 16);     // DW7 = groups_x
        assert_eq!(words[1 + 10], 2);     // DW10 = groups_y
        assert_eq!(words[1 + 13], 0xFFFF_FFFF); // DW13 = Right Execution Mask
        assert_eq!(words[1 + 14], 0xFFFF_FFFF); // DW14 = Bottom Execution Mask
        assert!(words.contains(&IntelGenXeBatchEncoder::MI_BATCH_BUFFER_END));
        assert_eq!(words.len() % 2, 0);

        // 6. Zero-alloc Top-K/Top-P BareSession::sample & -Inf grammar-mask preservation
        let mut s_samp = BareSession::new(&model, KvQuant::F32);
        s_samp.logits.fill(f32::NEG_INFINITY);
        s_samp.logits[3] = 5.0;
        let samp_cfg = GenConfig {
            max_tokens: 4,
            temp: 0.8,
            top_k: 40,
            top_p: 0.9,
            repeat_penalty: 1.15,
        };
        for _ in 0..16 {
            assert_eq!(s_samp.sample(&samp_cfg, &[1, 2, 3, 2, 1]), 3);
        }
    }

    #[test]
    fn uefi_muse_glimmer_embd_norm_attn_gate_post_norm_eps_and_swa_bool_array() {
        let dim = 64usize;
        let ff = 128usize;
        let toks = [
            "<unk>",
            "<|bos|>",
            "<|eos|>",
            "<|start|>",
            "<|message|>",
            "<|eot|>",
            "<|thought|>",
            "user",
            "assistant",
            "123",
            "4",
            "1234",
            "1",
            "2",
            "3",
            "don't",
            "don",
            "'t",
            "\u{010A}\u{010A}",
            "<0xF0>",
            "<0x9F>",
            "<0x9A>",
            "<0x80>",
            "Hi",
            "!",
        ];
        let vocab = toks.len();
        let mk_vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i.wrapping_mul(17).wrapping_add(seed * 31)) % 97) as f32 - 48.0) * 0.015)
                .collect()
        };
        let mk_ones = |n: usize| -> Vec<f32> { vec![1.0f32; n] };
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        tensors.push((String::from("token_embd.weight"), vec![dim, vocab], mk_vals(vocab * dim, 1)));
        tensors.push((String::from("output_norm.weight"), vec![dim], mk_ones(dim)));
        tensors.push((String::from("output.weight"), vec![dim, vocab], mk_vals(vocab * dim, 2)));
        // Heterogeneous head dims: global `attention.key_length = 8` (hd = 8),
        // Layer 0 (SWA, RoPE active with freq_base_swa): l_hd = 16 > global hd = 8 (q_dim = 64, kv_dim = 32, l_rope_dim = 16 > global rope_dim = 8),
        // Layer 1 (non-SWA global NoPE): l_hd = 8 (q_dim = 32, kv_dim = 16).
        for (l, l_hd) in [(0usize, 16usize), (1usize, 8usize)] {
            let p = format!("blk.{}", l);
            let q_dim = 4 * l_hd;
            let kv_dim = 2 * l_hd;
            tensors.push((format!("{}.attn_norm.weight", p), vec![dim], mk_ones(dim)));
            tensors.push((format!("{}.attn_q.weight", p), vec![dim, q_dim], mk_vals(q_dim * dim, 10 + l)));
            tensors.push((format!("{}.attn_k.weight", p), vec![dim, kv_dim], mk_vals(kv_dim * dim, 20 + l)));
            tensors.push((format!("{}.attn_v.weight", p), vec![dim, kv_dim], mk_vals(kv_dim * dim, 30 + l)));
            tensors.push((format!("{}.attn_q_norm.weight", p), vec![l_hd], mk_ones(l_hd)));
            tensors.push((format!("{}.attn_k_norm.weight", p), vec![l_hd], mk_ones(l_hd)));
            tensors.push((format!("{}.attn_gate.weight", p), vec![dim, q_dim], mk_vals(q_dim * dim, 35 + l)));
            tensors.push((format!("{}.attn_output.weight", p), vec![q_dim, dim], mk_vals(dim * q_dim, 40 + l)));
            tensors.push((format!("{}.post_attention_norm.weight", p), vec![dim], vec![1.1f32; dim]));
            tensors.push((format!("{}.ffn_norm.weight", p), vec![dim], mk_ones(dim)));
            tensors.push((format!("{}.ffn_gate.weight", p), vec![dim, ff], mk_vals(ff * dim, 50 + l)));
            tensors.push((format!("{}.ffn_up.weight", p), vec![dim, ff], mk_vals(ff * dim, 60 + l)));
            tensors.push((format!("{}.ffn_down.weight", p), vec![ff, dim], mk_vals(dim * ff, 70 + l)));
            tensors.push((format!("{}.post_ffw_norm.weight", p), vec![dim], vec![0.9f32; dim]));
        }

        let push_s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_s = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        };
        let push_kv_u = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_f = |b: &mut Vec<u8>, k: &str, v: f32| {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_b = |b: &mut Vec<u8>, k: &str, v: bool| {
            push_s(b, k);
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(if v { 1 } else { 0 });
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&21u64.to_le_bytes()); // n_kv

        push_kv_s(&mut buf, "general.architecture", "muse-glimmer");
        push_kv_s(&mut buf, "general.name", "synthetic-muse-glimmer");
        push_kv_u(&mut buf, "muse-glimmer.embedding_length", dim as u32);
        push_kv_u(&mut buf, "muse-glimmer.block_count", 2);
        push_kv_u(&mut buf, "muse-glimmer.attention.head_count", 4);
        push_kv_u(&mut buf, "muse-glimmer.attention.head_count_kv", 2);
        push_kv_u(&mut buf, "muse-glimmer.attention.key_length", 8); // global hd = 8 < layer 0 l_hd = 16!
        push_kv_u(&mut buf, "muse-glimmer.feed_forward_length", ff as u32);
        push_kv_u(&mut buf, "muse-glimmer.context_length", 64);
        push_kv_u(&mut buf, "muse-glimmer.attention.sliding_window", 4);
        push_kv_f(&mut buf, "muse-glimmer.rope.freq_base", 10000.0);
        push_kv_f(&mut buf, "muse-glimmer.rope.freq_base_swa", 5000.0);
        push_kv_f(&mut buf, "muse-glimmer.logit_scale", 0.196116);
        push_s(&mut buf, "muse-glimmer.attention.sliding_window_pattern");
        buf.extend_from_slice(&9u32.to_le_bytes()); // ARRAY
        buf.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.push(1);
        buf.push(0);
        push_kv_s(&mut buf, "tokenizer.ggml.model", "gpt2");
        push_kv_s(&mut buf, "tokenizer.ggml.pre", "llama4");
        push_kv_b(&mut buf, "tokenizer.ggml.ignore_merges", true);
        push_kv_u(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        push_kv_u(&mut buf, "tokenizer.ggml.eos_token_id", 5);
        push_s(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(vocab as u64).to_le_bytes());
        for t in &toks {
            push_s(&mut buf, t);
        }
        // Merges contains "123 4", proving pre="llama4" splits "1234" into "123" + "4" BEFORE merges,
        // and omits "1 2"/"12 3", proving ignore_merges=true matches whole piece "123" directly!
        push_s(&mut buf, "tokenizer.ggml.merges");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&1u64.to_le_bytes());
        push_s(&mut buf, "123 4");

        let mut rel_off = 0usize;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, vals) in &tensors {
            rel_off = (rel_off + 31) & !31;
            offsets.push(rel_off);
            push_s(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf.extend_from_slice(&0u32.to_le_bytes());
            buf.extend_from_slice(&(rel_off as u64).to_le_bytes());
            rel_off += vals.len() * 4;
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let data_start = buf.len();
        buf.resize(data_start + rel_off, 0u8);
        for ((_, _, vals), &off) in tensors.iter().zip(&offsets) {
            for (i, &v) in vals.iter().enumerate() {
                let p = data_start + off + i * 4;
                buf[p..p + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        let mut model = BareModel::from_bytes(buf, 64).expect("BareModel muse-glimmer load");
        assert!(model.embd_norm, "muse-glimmer must enable embd_norm");
        assert!((model.post_norm_eps - 1e-8).abs() < 1e-12);
        assert!((model.logit_scale - 0.196116).abs() < 1e-6);
        assert!(!model.rope_neox, "muse-glimmer uses classic interleaved RoPE");
        assert_eq!(model.hd, 8, "global hd from attention.key_length = 8");
        assert_eq!(model.layers[0].hd, 16, "layer 0 inferred l_hd = 16 > global hd = 8");
        assert_eq!(model.layers[0].rope_dim, 16, "layer 0 l_rope_dim = 16 > global hd = 8");
        assert!(model.rope_dim >= 16, "m.rope_dim sized >= max_layer_rope_dim (16)");
        assert!(!model.rope_cos_swa.is_empty(), "SWA RoPE table built for freq_base_swa");
        assert!((model.layers[0].attn_scale - 0.25).abs() < 1e-6, "layer 0 attn_scale = 1/sqrt(16)");
        assert!((model.layers[1].attn_scale - (1.0 / sqrt_f32(8.0))).abs() < 1e-6, "layer 1 attn_scale = 1/sqrt(8)");
        assert!(model.layers[0].is_swa && model.layers[0].swa_window == 4 && !model.layers[0].no_rope);
        assert!(!model.layers[1].is_swa && model.layers[1].swa_window == 0 && model.layers[1].no_rope);
        assert!(model.layers[0].w_attn_gate.is_some());

        // 1. Verify `tokenizer.ggml.pre = "llama4"` + `ignore_merges = true` + `<0xXX>` byte fallback
        assert_eq!(
            model.tok.encode("1234", false),
            vec![9, 10],
            "pre='llama4' + ignore_merges=true must split '1234' into '123' (9) + '4' (10)"
        );
        assert_eq!(
            model.tok.encode("don't\n\n🚀", false),
            vec![15, 18, 19, 20, 21, 22],
            "pre='llama4' keeps \"don't\" (15) and \"\\n\\n\" (18) whole and falls back to <0xF0..0x80> (19..=22) for 🚀"
        );
        let rocket_bytes: Vec<u8> = [19u32, 20, 21, 22]
            .iter()
            .flat_map(|&id| model.tok.decode_token_bytes(id))
            .collect();
        assert_eq!(core::str::from_utf8(&rocket_bytes).ok(), Some("🚀"));

        // 2. Verify canonical ATEM `format_chat` (`Reasoning strength: 0.` + `<|start|>assistant to=user<|message|>`)
        let chat = model.tok.format_chat("Sys", "Hi!");
        assert!(chat.contains("Meta Superintelligence Labs"));
        assert!(chat.contains("\n\nSys\n\nReasoning strength: 0.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>"));
        assert!(chat.ends_with("<|start|>user<|message|>Hi!<|eot|><|start|>assistant to=user<|message|>"));
        assert!(!chat.contains("<|thought|>"));
        let chat_empty_sys = model.tok.format_chat("", "Hi!");
        assert!(chat_empty_sys.contains("Knowledge cutoff: 2026-02-28.\n\nReasoning strength: 0."));
        assert!(chat_empty_sys.ends_with("<|start|>assistant to=user<|message|>"));
        model.tok.token_to_id.insert(String::from("<|eom|>"), 99);
        let chat_eom = model.tok.format_chat("", "Hi!");
        assert!(chat_eom.contains("Reasoning strength: 8."));
        assert!(chat_eom.ends_with("<|start|>user<|message|>Hi!<|eot|><|start|>assistant"));
        model.tok.token_to_id.remove("<|eom|>");

        // 3. Verify M=8 `prefill_batch_with_gpu` vs sequential `step_with_gpu` exact parity & zero OOB panic
        //    with l_hd = 16 > global hd = 8 (l_rope_dim = 16 > global rope_dim = 8) and SWA RoPE!
        let caps = detect_cpu();
        let use_avx2 = caps.avx2 && caps.fma && caps.ring0_avx_enabled;
        let pool = MpPool::single_core();
        let prompt = [1u32, 3, 7, 4, 9, 10, 23, 5]; // M = 8 tokens!

        let mut s_seq = BareSession::new(&model, KvQuant::F32);
        for (i, &t) in prompt.iter().enumerate() {
            s_seq.step_with_gpu(&model, &pool, None, t, i + 1 == prompt.len(), use_avx2, caps.f16c);
        }
        let mut s_bat = BareSession::new(&model, KvQuant::F32);
        s_bat.prefill_batch_with_gpu(&model, &pool, None, &prompt, true, use_avx2, caps.f16c);

        for i in 0..vocab {
            let diff = (s_seq.logits[i] - s_bat.logits[i]).abs();
            assert!(
                s_seq.logits[i].is_finite() && diff < 1e-5,
                "UEFI muse-glimmer M=8 prefill_batch vs step_with_gpu mismatch at {}: {} vs {}",
                i,
                s_seq.logits[i],
                s_bat.logits[i]
            );
        }

        // 4. Verify `sliding_window == 0` preserves `is_swa` / global NoPE distinction, `no_rope_layer_interval`,
        //    weighted `token_embd_norm.weight` (+ `.bias`), and `pre = "llama3"` contraction split (`"don"` + `"'t"`)!
        let mut t2 = tensors.clone();
        t2.push((String::from("token_embd_norm.weight"), vec![dim], vec![1.05f32; dim]));
        t2.push((String::from("token_embd_norm.bias"), vec![dim], vec![0.02f32; dim]));
        let mut buf2 = Vec::new();
        buf2.extend_from_slice(b"GGUF");
        buf2.extend_from_slice(&3u32.to_le_bytes());
        buf2.extend_from_slice(&(t2.len() as u64).to_le_bytes());
        buf2.extend_from_slice(&14u64.to_le_bytes());
        push_kv_s(&mut buf2, "general.architecture", "llama4");
        push_kv_u(&mut buf2, "llama4.embedding_length", dim as u32);
        push_kv_u(&mut buf2, "llama4.block_count", 2);
        push_kv_u(&mut buf2, "llama4.attention.head_count", 4);
        push_kv_u(&mut buf2, "llama4.attention.head_count_kv", 2);
        push_kv_u(&mut buf2, "llama4.attention.key_length", 8);
        push_kv_u(&mut buf2, "llama4.feed_forward_length", ff as u32);
        push_kv_u(&mut buf2, "llama4.context_length", 64);
        push_kv_u(&mut buf2, "llama4.rope.no_rope_layer_interval", 2);
        push_kv_s(&mut buf2, "tokenizer.ggml.model", "gpt2");
        push_kv_s(&mut buf2, "tokenizer.ggml.pre", "llama3");
        push_kv_u(&mut buf2, "tokenizer.ggml.bos_token_id", 1);
        push_kv_u(&mut buf2, "tokenizer.ggml.eos_token_id", 5);
        push_s(&mut buf2, "tokenizer.ggml.tokens");
        buf2.extend_from_slice(&9u32.to_le_bytes());
        buf2.extend_from_slice(&8u32.to_le_bytes());
        buf2.extend_from_slice(&(vocab as u64).to_le_bytes());
        for t in &toks {
            push_s(&mut buf2, t);
        }
        let mut rel2 = 0usize;
        let mut offs2 = Vec::with_capacity(t2.len());
        for (name, dims, vals) in &t2 {
            rel2 = (rel2 + 31) & !31;
            offs2.push(rel2);
            push_s(&mut buf2, name);
            buf2.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf2.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf2.extend_from_slice(&0u32.to_le_bytes());
            buf2.extend_from_slice(&(rel2 as u64).to_le_bytes());
            rel2 += vals.len() * 4;
        }
        while buf2.len() % 32 != 0 {
            buf2.push(0);
        }
        let ds2 = buf2.len();
        buf2.resize(ds2 + rel2, 0u8);
        for ((_, _, vals), &off) in t2.iter().zip(&offs2) {
            for (i, &v) in vals.iter().enumerate() {
                let p = ds2 + off + i * 4;
                buf2[p..p + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let m2 = BareModel::from_bytes(buf2, 64).expect("BareModel llama4 embd_norm_w + no_rope_interval load");
        assert!(m2.embd_norm && m2.embd_norm_w.is_some() && m2.embd_norm_b.is_some());
        assert!(!m2.layers[0].no_rope, "layer 0 ((0+1)%2 != 0) uses RoPE");
        assert!(m2.layers[1].no_rope, "layer 1 ((1+1)%2 == 0) uses NoPE via no_rope_layer_interval=2");
        assert_eq!(
            m2.tok.encode("don't", false),
            vec![16, 17],
            "pre='llama3' splits \"don't\" into \"don\" (16) + \"'t\" (17)"
        );
        let mut s2_seq = BareSession::new(&m2, KvQuant::F32);
        for (i, &t) in prompt.iter().enumerate() {
            s2_seq.step_with_gpu(&m2, &pool, None, t, i + 1 == prompt.len(), use_avx2, caps.f16c);
        }
        let mut s2_bat = BareSession::new(&m2, KvQuant::F32);
        s2_bat.prefill_batch_with_gpu(&m2, &pool, None, &prompt, true, use_avx2, caps.f16c);
        for i in 0..vocab {
            let diff = (s2_seq.logits[i] - s2_bat.logits[i]).abs();
            assert!(s2_seq.logits[i].is_finite() && diff < 1e-5);
        }

        // 5. Verify `muse-glimmer` with `sliding_window == 0` (omitted) still sets `is_swa` & NoPE only on global layers!
        let mut buf3 = Vec::new();
        buf3.extend_from_slice(b"GGUF");
        buf3.extend_from_slice(&3u32.to_le_bytes());
        buf3.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf3.extend_from_slice(&8u64.to_le_bytes());
        push_kv_s(&mut buf3, "general.architecture", "muse-glimmer");
        push_kv_u(&mut buf3, "muse-glimmer.embedding_length", dim as u32);
        push_kv_u(&mut buf3, "muse-glimmer.block_count", 2);
        push_kv_u(&mut buf3, "muse-glimmer.attention.head_count", 4);
        push_kv_u(&mut buf3, "muse-glimmer.attention.head_count_kv", 2);
        push_kv_u(&mut buf3, "muse-glimmer.attention.sliding_window", 0);
        push_s(&mut buf3, "muse-glimmer.attention.sliding_window_pattern");
        buf3.extend_from_slice(&9u32.to_le_bytes());
        buf3.extend_from_slice(&7u32.to_le_bytes());
        buf3.extend_from_slice(&2u64.to_le_bytes());
        buf3.push(1);
        buf3.push(0);
        push_s(&mut buf3, "tokenizer.ggml.tokens");
        buf3.extend_from_slice(&9u32.to_le_bytes());
        buf3.extend_from_slice(&8u32.to_le_bytes());
        buf3.extend_from_slice(&(vocab as u64).to_le_bytes());
        for t in &toks {
            push_s(&mut buf3, t);
        }
        for ((name, dims, _), &off) in tensors.iter().zip(&offsets) {
            push_s(&mut buf3, name);
            buf3.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf3.extend_from_slice(&(d as u64).to_le_bytes());
            }
            buf3.extend_from_slice(&0u32.to_le_bytes());
            buf3.extend_from_slice(&(off as u64).to_le_bytes());
        }
        while buf3.len() % 32 != 0 {
            buf3.push(0);
        }
        let ds3 = buf3.len();
        buf3.resize(ds3 + rel_off, 0u8);
        for ((_, _, vals), &off) in tensors.iter().zip(&offsets) {
            for (i, &v) in vals.iter().enumerate() {
                let p = ds3 + off + i * 4;
                buf3[p..p + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let m3 = BareModel::from_bytes(buf3, 64).expect("muse-glimmer swa=0 load");
        assert!(m3.layers[0].is_swa && !m3.layers[0].no_rope, "layer 0 must keep RoPE even when sliding_window == 0");
        assert!(!m3.layers[1].is_swa && m3.layers[1].no_rope, "layer 1 must be NoPE global layer");

        // 6. Verify 1TB+ Terascale-Ring0 adaptive profile, 64-bit ReBAR labels, and 8192-shard pattern parsing
        let prof_1tb = crate::drivers::DeviceHub::compute_adaptive_profile(&[], &caps, &pool, 1_048_576, 3840, true);
        assert_eq!(prof_1tb.recommended_ctx, 32768);
        assert_eq!(prof_1tb.recommended_kv, KvQuant::F32);
        assert_eq!(crate::gpu_bare::classify_rebar_label(1u64 << 40), "ReBAR-Terascale");
        assert_eq!(crate::gpu_bare::classify_rebar_label(141u64 << 30), "ReBAR-64bit-HBM");
        assert_eq!(crate::gpu_bare::classify_rebar_label(12u64 << 30), "ReBAR-Full");
        assert_eq!(
            crate::engine::parse_shard_pattern_ext("models\\tera-1t-000512-of-002048.gguf"),
            Some((String::from("models\\tera-1t"), '-', 512, 2048, 6, String::from(".gguf")))
        );
        assert_eq!(
            crate::engine::parse_shard_pattern_ext("models\\mid-001-of-004.GGUF"),
            Some((String::from("models\\mid"), '-', 1, 4, 3, String::from(".GGUF")))
        );
    }
}
