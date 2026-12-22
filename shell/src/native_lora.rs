//! Zero-Crate Pure-Rust Runtime Multi-LoRA Engine (GGUF v3 LoRA + PEFT Safetensors).
//!
//! Supports non-mutating hot-stacking of multiple LoRA adapters onto any `NativeSession`
//! (both CPU AVX2/NEON and hybrid CUDA paths) with zero per-token heap allocations.

use crate::simd;
use crate::simd_q8;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum LoraProj {
    Q = 0,
    K = 1,
    V = 2,
    O = 3,
    Gate = 4,
    Up = 5,
    Down = 6,
    LmHead = 7,
}

#[derive(Clone, Debug)]
pub struct LoraModule {
    pub layer: i32,
    pub proj: LoraProj,
    pub rank: usize,
    pub rows: usize,
    pub cols: usize,
    pub scale: f32,
    /// `[rank, cols]` row-major
    pub a: Vec<f32>,
    /// `[rows, rank]` row-major
    pub b: Vec<f32>,
    /// `[rank, rows]` transposed for SIMD `axpy_f32` scatter
    pub b_t: Vec<f32>,
    /// Optional DoRA magnitude vector `[rows]`
    pub magnitude: Option<Vec<f32>>,
}

#[derive(Clone, Debug)]
pub struct LoraAdapter {
    pub name: String,
    pub rank: usize,
    pub alpha: f32,
    pub rslora: bool,
    pub is_dora: bool,
    pub modules: Vec<LoraModule>,
    by_key: HashMap<(i32, u8), Vec<usize>>,
}

impl LoraAdapter {
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("lora read failed: {}", e))?;
        let name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("lora")
            .to_string();
        // Check sibling adapter_config.json for PEFT Safetensors adapters
        let cfg_json = path
            .parent()
            .map(|p| p.join("adapter_config.json"))
            .and_then(|cp| std::fs::read_to_string(cp).ok());
        Self::load_from_bytes(&bytes, &name, cfg_json.as_deref())
    }

    pub fn load_from_bytes(bytes: &[u8], fallback_name: &str, cfg_json: Option<&str>) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err("lora buffer too small".to_string());
        }
        if &bytes[0..4] == b"GGUF" {
            Self::parse_gguf_lora(bytes, fallback_name)
        } else {
            Self::parse_safetensors_lora(bytes, fallback_name, cfg_json)
        }
    }

    fn finalize(name: String, alpha: f32, rslora: bool, is_dora: bool, mut modules: Vec<LoraModule>) -> Result<Self, String> {
        if modules.is_empty() {
            return Err("no supported LoRA A/B tensor pairs found in adapter".to_string());
        }
        modules.sort_by(|a, b| (a.layer, a.proj as u8, a.rows, a.cols).cmp(&(b.layer, b.proj as u8, b.rows, b.cols)));
        let rank = modules[0].rank;
        let has_dora = is_dora || modules.iter().any(|m| m.magnitude.is_some());
        let mut by_key: HashMap<(i32, u8), Vec<usize>> = HashMap::new();
        for (idx, m) in modules.iter().enumerate() {
            by_key.entry((m.layer, m.proj as u8)).or_default().push(idx);
        }
        Ok(Self {
            name,
            rank,
            alpha,
            rslora,
            is_dora: has_dora,
            modules,
            by_key,
        })
    }

    /// Deterministic 64-bit FNV-1a fingerprint of adapter structure + weights (for KV cache isolation).
    pub fn fingerprint_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= b as u64;
                *h = h.wrapping_mul(0x100000001b3);
            }
        };
        mix(&mut h, self.name.as_bytes());
        mix(&mut h, &self.alpha.to_bits().to_le_bytes());
        mix(&mut h, &[self.rslora as u8, self.is_dora as u8]);
        mix(&mut h, &(self.modules.len() as u64).to_le_bytes());
        for m in &self.modules {
            mix(&mut h, &m.layer.to_le_bytes());
            mix(&mut h, &[m.proj as u8]);
            mix(&mut h, &(m.rank as u64).to_le_bytes());
            mix(&mut h, &(m.rows as u64).to_le_bytes());
            mix(&mut h, &(m.cols as u64).to_le_bytes());
            mix(&mut h, &m.scale.to_bits().to_le_bytes());
            for &v in m.a.iter().step_by((m.a.len() / 64).max(1)) {
                mix(&mut h, &v.to_bits().to_le_bytes());
            }
            for &v in m.b.iter().step_by((m.b.len() / 64).max(1)) {
                mix(&mut h, &v.to_bits().to_le_bytes());
            }
            if let Some(ref mag) = m.magnitude {
                mix(&mut h, &(mag.len() as u64).to_le_bytes());
                for &v in mag.iter().step_by((mag.len() / 64).max(1)) {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
            }
        }
        h
    }

    /// Parse standard llama.cpp GGUF v2/v3 LoRA adapter (`general.type == "adapter"`).
    fn parse_gguf_lora(bytes: &[u8], fallback_name: &str) -> Result<Self, String> {
        let mut off = 4usize;
        let rd_u32 = |o: &mut usize| -> Result<u32, String> {
            let end = o.checked_add(4).ok_or_else(|| "gguf lora u32 overflow".to_string())?;
            if end > bytes.len() {
                return Err("gguf lora truncated u32".into());
            }
            let v = u32::from_le_bytes([bytes[*o], bytes[*o + 1], bytes[*o + 2], bytes[*o + 3]]);
            *o = end;
            Ok(v)
        };
        let rd_u64 = |o: &mut usize| -> Result<u64, String> {
            let end = o.checked_add(8).ok_or_else(|| "gguf lora u64 overflow".to_string())?;
            if end > bytes.len() {
                return Err("gguf lora truncated u64".into());
            }
            let v = u64::from_le_bytes([
                bytes[*o], bytes[*o + 1], bytes[*o + 2], bytes[*o + 3],
                bytes[*o + 4], bytes[*o + 5], bytes[*o + 6], bytes[*o + 7],
            ]);
            *o = end;
            Ok(v)
        };
        let rd_usize = |o: &mut usize| -> Result<usize, String> {
            usize::try_from(rd_u64(o)?).map_err(|_| "gguf lora usize overflow".to_string())
        };
        let rd_str = |o: &mut usize| -> Result<String, String> {
            let n = rd_usize(o)?;
            let end = o.checked_add(n).ok_or_else(|| "gguf lora str overflow".to_string())?;
            if n > 1_048_576 || end > bytes.len() {
                return Err("gguf lora bad string len".into());
            }
            let s = String::from_utf8_lossy(&bytes[*o..end]).into_owned();
            *o = end;
            Ok(s)
        };
        let rd_num_f32 = |o: &mut usize, ty: u32| -> Result<Option<f32>, String> {
            let v = match ty {
                0 => {
                    if *o >= bytes.len() { return Err("gguf lora u8 eof".into()); }
                    let r = bytes[*o] as f32; *o += 1; r
                }
                1 => {
                    if *o >= bytes.len() { return Err("gguf lora i8 eof".into()); }
                    let r = (bytes[*o] as i8) as f32; *o += 1; r
                }
                2 => {
                    let end = o.checked_add(2).ok_or_else(|| "gguf lora u16 overflow".to_string())?;
                    if end > bytes.len() { return Err("gguf lora u16 eof".into()); }
                    let r = u16::from_le_bytes([bytes[*o], bytes[*o + 1]]) as f32; *o = end; r
                }
                3 => {
                    let end = o.checked_add(2).ok_or_else(|| "gguf lora i16 overflow".to_string())?;
                    if end > bytes.len() { return Err("gguf lora i16 eof".into()); }
                    let r = i16::from_le_bytes([bytes[*o], bytes[*o + 1]]) as f32; *o = end; r
                }
                4 => rd_u32(o)? as f32,
                5 => (rd_u32(o)? as i32) as f32,
                6 => f32::from_bits(rd_u32(o)?),
                10 => rd_u64(o)? as f32,
                11 => (rd_u64(o)? as i64) as f32,
                12 => f64::from_bits(rd_u64(o)?) as f32,
                _ => return Ok(None),
            };
            Ok(Some(v))
        };

        let ver = rd_u32(&mut off)?;
        if ver != 2 && ver != 3 {
            return Err(format!("unsupported gguf lora version {}", ver));
        }
        let n_tensors = rd_usize(&mut off)?;
        let n_kv = rd_usize(&mut off)?;
        if n_tensors > 131_072 || n_kv > 65_536 {
            return Err("gguf lora header limits exceeded".into());
        }

        let mut name = fallback_name.to_string();
        let mut alpha: f32 = 0.0;
        let mut rslora = false;
        let mut is_dora = false;
        let mut alignment: usize = 32;

        fn skip_val(bytes: &[u8], o: &mut usize, ty: u32, depth: usize) -> Result<(), String> {
            if depth > 4 {
                return Err("gguf lora nested array too deep".into());
            }
            let sz: usize = match ty {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4 | 5 | 6 => 4,
                10 | 11 | 12 => 8,
                8 => {
                    let end_len = o.checked_add(8).ok_or_else(|| "gguf lora str len overflow".to_string())?;
                    if end_len > bytes.len() {
                        return Err("gguf lora str eof".into());
                    }
                    let n_u64 = u64::from_le_bytes([
                        bytes[*o], bytes[*o + 1], bytes[*o + 2], bytes[*o + 3],
                        bytes[*o + 4], bytes[*o + 5], bytes[*o + 6], bytes[*o + 7],
                    ]);
                    *o = end_len;
                    let n = usize::try_from(n_u64).map_err(|_| "gguf lora str usize overflow".to_string())?;
                    let end_body = o.checked_add(n).ok_or_else(|| "gguf lora str body overflow".to_string())?;
                    if end_body > bytes.len() {
                        return Err("gguf lora str body eof".into());
                    }
                    *o = end_body;
                    return Ok(());
                }
                9 => {
                    let end_hdr = o.checked_add(12).ok_or_else(|| "gguf lora arr hdr overflow".to_string())?;
                    if end_hdr > bytes.len() {
                        return Err("gguf lora arr eof".into());
                    }
                    let et = u32::from_le_bytes([bytes[*o], bytes[*o + 1], bytes[*o + 2], bytes[*o + 3]]);
                    let cnt_u64 = u64::from_le_bytes([
                        bytes[*o + 4], bytes[*o + 5], bytes[*o + 6], bytes[*o + 7],
                        bytes[*o + 8], bytes[*o + 9], bytes[*o + 10], bytes[*o + 11],
                    ]);
                    *o = end_hdr;
                    let cnt = usize::try_from(cnt_u64).map_err(|_| "gguf lora arr cnt overflow".to_string())?;
                    if cnt > 4_194_304 {
                        return Err("gguf lora array too large".into());
                    }
                    for _ in 0..cnt {
                        skip_val(bytes, o, et, depth + 1)?;
                    }
                    return Ok(());
                }
                _ => return Err(format!("unknown gguf kv type {}", ty)),
            };
            let end = o.checked_add(sz).ok_or_else(|| "gguf lora scalar overflow".to_string())?;
            if end > bytes.len() {
                return Err("gguf lora scalar eof".into());
            }
            *o = end;
            Ok(())
        }

        for _ in 0..n_kv {
            let key = rd_str(&mut off)?;
            let ty = rd_u32(&mut off)?;
            match (key.as_str(), ty) {
                ("general.name", 8) => name = rd_str(&mut off)?,
                ("adapter.lora.alpha", _) => {
                    if let Some(v) = rd_num_f32(&mut off, ty)? {
                        if v.is_finite() && v > 0.0 {
                            alpha = v;
                        }
                    } else {
                        skip_val(bytes, &mut off, ty, 0)?;
                    }
                }
                ("adapter.lora.rslora", 7) => {
                    if off >= bytes.len() {
                        return Err("gguf lora bool eof".into());
                    }
                    rslora = bytes[off] != 0;
                    off += 1;
                }
                ("adapter.lora.dora", 7) | ("adapter.dora", 7) => {
                    if off >= bytes.len() {
                        return Err("gguf lora bool eof".into());
                    }
                    is_dora = bytes[off] != 0;
                    off += 1;
                }
                ("general.alignment", 4) => {
                    let al = rd_u32(&mut off)? as usize;
                    if al > 0 && al <= 4096 && al.is_power_of_two() {
                        alignment = al;
                    }
                }
                _ => skip_val(bytes, &mut off, ty, 0)?,
            }
        }

        struct TInfo {
            name: String,
            dims: Vec<usize>, // row-major [rows, cols]
            dtype: u32,
            rel_off: usize,
        }
        let mut tlist = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let tname = rd_str(&mut off)?;
            let nd = rd_u32(&mut off)? as usize;
            if nd == 0 || nd > 8 {
                return Err("gguf lora bad ndims".into());
            }
            let mut ne = Vec::with_capacity(nd);
            for _ in 0..nd {
                ne.push(rd_usize(&mut off)?);
            }
            ne.reverse(); // GGUF ne[0]=cols -> row-major [rows, cols]
            let dtype = rd_u32(&mut off)?;
            let rel_off = rd_usize(&mut off)?;
            tlist.push(TInfo {
                name: tname,
                dims: ne,
                dtype,
                rel_off,
            });
        }
        let data_base = off
            .checked_add(alignment - 1)
            .ok_or_else(|| "gguf lora align overflow".to_string())?
            / alignment
            * alignment;

        let mut pairs: HashMap<String, (Option<usize>, Option<usize>, Option<usize>)> = HashMap::new();
        for (i, t) in tlist.iter().enumerate() {
            if let Some(stem) = t.name.strip_suffix(".lora_a") {
                pairs.entry(stem.to_string()).or_default().0 = Some(i);
            } else if let Some(stem) = t.name.strip_suffix(".lora_b") {
                pairs.entry(stem.to_string()).or_default().1 = Some(i);
            } else if let Some(stem) = t
                .name
                .strip_suffix(".lora_magnitude_vector")
                .or_else(|| t.name.strip_suffix(".dora_scale"))
            {
                pairs.entry(stem.to_string()).or_default().2 = Some(i);
            }
        }

        let mut modules = Vec::new();
        for (stem, (ia, ib, im)) in pairs {
            let (Some(ia), Some(ib)) = (ia, ib) else { continue };
            let Some((layer, proj)) = map_lora_target(&stem) else { continue };
            let ta = &tlist[ia];
            let tb = &tlist[ib];
            if ta.dims.len() != 2 || tb.dims.len() != 2 {
                continue;
            }
            let off_a = data_base
                .checked_add(ta.rel_off)
                .ok_or_else(|| "gguf lora offset overflow".to_string())?;
            let off_b = data_base
                .checked_add(tb.rel_off)
                .ok_or_else(|| "gguf lora offset overflow".to_string())?;
            let a_raw = decode_2d_gguf(bytes, off_a, ta.dtype, ta.dims[0], ta.dims[1])?;
            let b_raw = decode_2d_gguf(bytes, off_b, tb.dtype, tb.dims[0], tb.dims[1])?;
            let (rank, rows, cols, a, b) = orient_ab(ta.dims[0], ta.dims[1], tb.dims[0], tb.dims[1], a_raw, b_raw)?;
            let b_t = transpose_2d(&b, rows, rank);
            let magnitude = if let Some(im_idx) = im {
                let tm = &tlist[im_idx];
                let n_m: usize = tm.dims.iter().copied().try_fold(1usize, |acc, v| acc.checked_mul(v)).unwrap_or(0);
                if n_m == rows {
                    let off_m = data_base
                        .checked_add(tm.rel_off)
                        .ok_or_else(|| "gguf lora mag offset overflow".to_string())?;
                    Some(decode_2d_gguf(bytes, off_m, tm.dtype, 1, rows)?)
                } else {
                    None
                }
            } else {
                None
            };
            let eff_alpha = if alpha.is_finite() && alpha > 0.0 { alpha } else { (rank * 2) as f32 };
            let scale = if rslora {
                eff_alpha / (rank as f32).sqrt()
            } else {
                eff_alpha / (rank as f32)
            };
            modules.push(LoraModule {
                layer,
                proj,
                rank,
                rows,
                cols,
                scale,
                a,
                b,
                b_t,
                magnitude,
            });
        }
        let eff_alpha = if alpha.is_finite() && alpha > 0.0 {
            alpha
        } else {
            modules.first().map(|m| (m.rank * 2) as f32).unwrap_or(16.0)
        };
        Self::finalize(name, eff_alpha, rslora, is_dora, modules)
    }

    /// Parse HuggingFace PEFT `.safetensors` adapter (+ optional `adapter_config.json`).
    fn parse_safetensors_lora(bytes: &[u8], fallback_name: &str, cfg_json: Option<&str>) -> Result<Self, String> {
        let hdr_len_u64 = u64::from_le_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ]);
        let hdr_len = usize::try_from(hdr_len_u64).map_err(|_| "invalid safetensors lora header length".to_string())?;
        let data_base = 8usize
            .checked_add(hdr_len)
            .ok_or_else(|| "invalid safetensors lora header length".to_string())?;
        if hdr_len == 0 || hdr_len > 64 * 1024 * 1024 || data_base > bytes.len() {
            return Err("invalid safetensors lora header length".into());
        }
        let hdr_str = std::str::from_utf8(&bytes[8..data_base])
            .map_err(|_| "safetensors header utf8 error".to_string())?;

        let mut name = fallback_name.to_string();
        let mut alpha: f32 = 0.0;
        let mut rslora = false;
        let mut is_dora = false;
        let mut alpha_pattern: Vec<(String, f32)> = Vec::new();

        // Parse optional adapter_config.json first
        if let Some(cfg) = cfg_json {
            if let Some(a) = extract_json_f32(cfg, "lora_alpha") {
                if a.is_finite() && a > 0.0 {
                    alpha = a;
                }
            }
            if let Some(rs) = extract_json_bool(cfg, "use_rslora") {
                rslora = rs;
            }
            if let Some(dr) = extract_json_bool(cfg, "use_dora") {
                is_dora = dr;
            }
            alpha_pattern = extract_json_f32_map(cfg, "alpha_pattern");
            alpha_pattern.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        }
        // Fallback to __metadata__ inside safetensors header
        if !(alpha.is_finite() && alpha > 0.0) {
            if let Some(a) = extract_json_f32(hdr_str, "lora_alpha") {
                if a.is_finite() && a > 0.0 {
                    alpha = a;
                }
            }
        }
        if !rslora {
            if let Some(rs) = extract_json_bool(hdr_str, "use_rslora") {
                rslora = rs;
            }
        }
        if !is_dora {
            if let Some(dr) = extract_json_bool(hdr_str, "use_dora") {
                is_dora = dr;
            }
        }
        if let Some(n) = extract_json_string(hdr_str, "lora_name") {
            if !n.is_empty() {
                name = n;
            }
        }

        let entries = parse_safetensors_header_entries(hdr_str)?;
        let mut pairs: HashMap<String, (Option<usize>, Option<usize>, Option<usize>)> = HashMap::new();
        for (i, e) in entries.iter().enumerate() {
            if let Some(stem) = strip_peft_lora_a(&e.name) {
                pairs.entry(stem).or_default().0 = Some(i);
            } else if let Some(stem) = strip_peft_lora_b(&e.name) {
                pairs.entry(stem).or_default().1 = Some(i);
            } else if let Some(stem) = strip_peft_dora_mag(&e.name) {
                pairs.entry(stem).or_default().2 = Some(i);
            }
        }

        let mut modules = Vec::new();
        for (stem, (ia, ib, im)) in pairs {
            let (Some(ia), Some(ib)) = (ia, ib) else { continue };
            let Some((layer, proj)) = map_lora_target(&stem) else { continue };
            let ta = &entries[ia];
            let tb = &entries[ib];
            if ta.shape.len() != 2 || tb.shape.len() != 2 {
                continue;
            }
            let na = ta.shape[0].checked_mul(ta.shape[1]).ok_or_else(|| "safetensors shape overflow".to_string())?;
            let nb = tb.shape[0].checked_mul(tb.shape[1]).ok_or_else(|| "safetensors shape overflow".to_string())?;
            let a0 = data_base.checked_add(ta.off0).ok_or_else(|| "safetensors offset overflow".to_string())?;
            let a1 = data_base.checked_add(ta.off1).ok_or_else(|| "safetensors offset overflow".to_string())?;
            let b0 = data_base.checked_add(tb.off0).ok_or_else(|| "safetensors offset overflow".to_string())?;
            let b1 = data_base.checked_add(tb.off1).ok_or_else(|| "safetensors offset overflow".to_string())?;
            let a_raw = decode_st_f32(bytes, a0, a1, &ta.dtype, na)?;
            let b_raw = decode_st_f32(bytes, b0, b1, &tb.dtype, nb)?;
            let (rank, rows, cols, a, b) = orient_ab(ta.dims0(), ta.dims1(), tb.dims0(), tb.dims1(), a_raw, b_raw)?;
            let b_t = transpose_2d(&b, rows, rank);
            let magnitude = if let Some(im_idx) = im {
                let tm = &entries[im_idx];
                let nm = tm.shape.iter().copied().try_fold(1usize, |acc, v| acc.checked_mul(v)).unwrap_or(0);
                if nm == rows {
                    let m0 = data_base.checked_add(tm.off0).ok_or_else(|| "safetensors mag offset overflow".to_string())?;
                    let m1 = data_base.checked_add(tm.off1).ok_or_else(|| "safetensors mag offset overflow".to_string())?;
                    Some(decode_st_f32(bytes, m0, m1, &tm.dtype, nm)?)
                } else {
                    None
                }
            } else {
                None
            };
            let pat_alpha = alpha_pattern
                .iter()
                .find(|(k, v)| v.is_finite() && *v > 0.0 && (stem.ends_with(k.as_str()) || stem.contains(k.as_str())))
                .map(|(_, v)| *v);
            let eff_alpha = pat_alpha
                .or_else(|| if alpha.is_finite() && alpha > 0.0 { Some(alpha) } else { None })
                .unwrap_or((rank * 2) as f32);
            let scale = if rslora {
                eff_alpha / (rank as f32).sqrt()
            } else {
                eff_alpha / (rank as f32)
            };
            modules.push(LoraModule {
                layer,
                proj,
                rank,
                rows,
                cols,
                scale,
                a,
                b,
                b_t,
                magnitude,
            });
        }
        let eff_alpha = if alpha.is_finite() && alpha > 0.0 {
            alpha
        } else {
            modules.first().map(|m| (m.rank * 2) as f32).unwrap_or(16.0)
        };
        Self::finalize(name, eff_alpha, rslora, is_dora, modules)
    }

    #[inline]
    pub fn has_target(&self, layer: i32, proj: LoraProj) -> bool {
        self.by_key.contains_key(&(layer, proj as u8))
    }
}

/// Apply all stacked LoRA adapters for `(layer, proj)` across `n_tok` tokens in-place:
/// `out[t, r] += sum_a (strength_a * scale_a) * (B_a[r] . (A_a @ x[t]))`.
#[inline]
pub fn apply_lora_stack(
    loras: &[(Arc<LoraAdapter>, f32)],
    layer: i32,
    proj: LoraProj,
    x_flat: &[f32],
    n_tok: usize,
    out_flat: &mut [f32],
    tmp_r: &mut Vec<f32>,
) {
    apply_lora_stack_with_dora(loras, None, layer, proj, x_flat, n_tok, out_flat, tmp_r);
}

/// Apply all stacked LoRA (and optional precomputed DoRA ratio) adapters for `(layer, proj)`
/// across `n_tok` tokens in-place using AVX2/NEON `dot_f32` + `axpy_f32` (parallelized when `rows >= 8192`).
#[inline]
pub fn apply_lora_stack_with_dora(
    loras: &[(Arc<LoraAdapter>, f32)],
    dora_ratios: Option<&HashMap<(i32, u8), Vec<f32>>>,
    layer: i32,
    proj: LoraProj,
    x_flat: &[f32],
    n_tok: usize,
    out_flat: &mut [f32],
    tmp_r: &mut Vec<f32>,
) {
    if loras.is_empty() || n_tok == 0 {
        return;
    }
    let key = (layer, proj as u8);
    let mut applied = false;
    let mut applied_rows = 0usize;
    for (ad, strength) in loras {
        if !strength.is_finite() || *strength == 0.0 {
            continue;
        }
        let Some(indices) = ad.by_key.get(&key) else { continue };
        for &mi in indices {
            let m = &ad.modules[mi];
            let r = m.rank;
            let rows = m.rows;
            let cols = m.cols;
            if n_tok.checked_mul(cols) != Some(x_flat.len()) || n_tok.checked_mul(rows) != Some(out_flat.len()) {
                continue;
            }
            if tmp_r.len() < r {
                tmp_r.resize(r, 0.0);
            }
            let sc = m.scale * *strength;
            for t in 0..n_tok {
                let xt = &x_flat[t * cols..(t + 1) * cols];
                let ot = &mut out_flat[t * rows..(t + 1) * rows];
                for k in 0..r {
                    tmp_r[k] = simd::dot_f32(&m.a[k * cols..(k + 1) * cols], xt) * sc;
                }
                let tr = &tmp_r[..r];
                if rows >= 8192 {
                    let ot_ptr = ot.as_mut_ptr() as usize;
                    let bt_ptr = m.b_t.as_ptr() as usize;
                    simd::parallel_rows(rows, |r0, r1| {
                        let chunk_len = r1 - r0;
                        let dst = unsafe { std::slice::from_raw_parts_mut((ot_ptr as *mut f32).add(r0), chunk_len) };
                        for k in 0..r {
                            let w = tr[k];
                            if w == 0.0 {
                                continue;
                            }
                            let src = unsafe {
                                std::slice::from_raw_parts((bt_ptr as *const f32).add(k * rows + r0), chunk_len)
                            };
                            simd::axpy_f32(dst, src, w);
                        }
                    });
                } else {
                    for k in 0..r {
                        let w = tr[k];
                        if w != 0.0 {
                            simd::axpy_f32(ot, &m.b_t[k * rows..(k + 1) * rows], w);
                        }
                    }
                }
            }
            applied = true;
            applied_rows = rows;
        }
    }
    if applied {
        if let Some(map) = dora_ratios {
            if let Some(ratio) = map.get(&key) {
                if ratio.len() == applied_rows && n_tok.checked_mul(applied_rows) == Some(out_flat.len()) {
                    for t in 0..n_tok {
                        let ot = &mut out_flat[t * applied_rows..(t + 1) * applied_rows];
                        for row in 0..applied_rows {
                            ot[row] *= ratio[row];
                        }
                    }
                }
            }
        }
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let ro = r * cols;
        for c in 0..cols {
            dst[c * rows + r] = src[ro + c];
        }
    }
    dst
}

fn orient_ab(
    ar: usize,
    ac: usize,
    br: usize,
    bc: usize,
    a_raw: Vec<f32>,
    b_raw: Vec<f32>,
) -> Result<(usize, usize, usize, Vec<f32>, Vec<f32>), String> {
    if ar == 0 || ac == 0 || br == 0 || bc == 0 {
        return Err(format!("zero dimension in LoRA A [{},{}] / B [{},{}]", ar, ac, br, bc));
    }
    if bc == ar && (ac != br || ar <= ac) {
        return Ok((ar, br, ac, a_raw, b_raw));
    }
    if ac == br {
        // Transposed convention: A=[cols, rank], B=[rank, rows] -> transpose to A=[rank, cols], B=[rows, rank]
        let rank = ac;
        let cols = ar;
        let rows = bc;
        let at = transpose_2d(&a_raw, cols, rank);
        let bt = transpose_2d(&b_raw, rank, rows);
        return Ok((rank, rows, cols, at, bt));
    }
    Err(format!("incompatible LoRA A [{},{}] / B [{},{}] shapes", ar, ac, br, bc))
}

fn decode_2d_gguf(bytes: &[u8], off: usize, dtype: u32, rows: usize, cols: usize) -> Result<Vec<f32>, String> {
    let rb = simd_q8::row_byte_size(dtype, cols)
        .ok_or_else(|| format!("unsupported gguf lora dtype {}", dtype))?;
    let total_b = rows.checked_mul(rb).ok_or_else(|| "lora size overflow".to_string())?;
    let end = off.checked_add(total_b).ok_or_else(|| "lora offset overflow".to_string())?;
    if end > bytes.len() {
        return Err("gguf lora tensor out of bounds".into());
    }
    let total_el = rows.checked_mul(cols).ok_or_else(|| "lora element overflow".to_string())?;
    let slice = &bytes[off..end];
    let mut out = vec![0.0f32; total_el];
    for r in 0..rows {
        simd_q8::dequant_row_ext(dtype, slice, r, cols, &mut out[r * cols..(r + 1) * cols]);
    }
    Ok(out)
}

#[inline]
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let man = b & 0x07;
    if exp == 15 && man == 7 {
        return 0.0; // E4M3FN NaN -> safe zero
    }
    if exp == 0 {
        return sign * (man as f32) * (2.0f32).powi(-9);
    }
    sign * (1.0 + (man as f32) * 0.125) * (2.0f32).powi((exp as i32) - 7)
}

#[inline]
fn fp8_e5m2_to_f32(b: u8) -> f32 {
    let h = (b as u16) << 8;
    let v = simd::f16_fast(h);
    if v.is_finite() { v } else { 0.0 }
}

fn decode_st_f32(bytes: &[u8], o0: usize, o1: usize, dtype: &str, n: usize) -> Result<Vec<f32>, String> {
    if o0 > o1 || o1 > bytes.len() {
        return Err("safetensors lora offset out of bounds".into());
    }
    let raw = &bytes[o0..o1];
    let mut out = vec![0.0f32; n];
    match dtype {
        "F32" => {
            if n.checked_mul(4).map_or(true, |b| raw.len() < b) {
                return Err("safetensors F32 short".into());
            }
            for i in 0..n {
                let p = i * 4;
                out[i] = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
            }
        }
        "F16" => {
            if n.checked_mul(2).map_or(true, |b| raw.len() < b) {
                return Err("safetensors F16 short".into());
            }
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]);
                out[i] = simd::f16_fast(h);
            }
        }
        "BF16" => {
            if n.checked_mul(2).map_or(true, |b| raw.len() < b) {
                return Err("safetensors BF16 short".into());
            }
            for i in 0..n {
                let h = u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]) as u32;
                out[i] = f32::from_bits(h << 16);
            }
        }
        "F8_E4M3" => {
            if raw.len() < n {
                return Err("safetensors F8_E4M3 short".into());
            }
            for i in 0..n {
                out[i] = fp8_e4m3_to_f32(raw[i]);
            }
        }
        "F8_E5M2" => {
            if raw.len() < n {
                return Err("safetensors F8_E5M2 short".into());
            }
            for i in 0..n {
                out[i] = fp8_e5m2_to_f32(raw[i]);
            }
        }
        _ => return Err(format!("unsupported safetensors lora dtype {}", dtype)),
    }
    Ok(out)
}

fn strip_peft_named_suffix(name: &str, tag: &str) -> Option<String> {
    if let Some(idx) = name.rfind(tag) {
        let after = &name[idx + tag.len()..];
        if after == ".weight" || after.is_empty() {
            return Some(name[..idx].to_string());
        }
        // Named PEFT adapter: `.lora_A.<adapter_name>.weight` or `.lora_magnitude_vector.<adapter_name>`
        if let Some(rest) = after.strip_prefix('.') {
            if rest.ends_with(".weight") {
                let mid = &rest[..rest.len() - 7];
                if !mid.is_empty() && !mid.contains('.') {
                    return Some(name[..idx].to_string());
                }
            } else if !rest.is_empty() && !rest.contains('.') {
                return Some(name[..idx].to_string());
            }
        }
    }
    None
}

fn strip_peft_lora_a(name: &str) -> Option<String> {
    strip_peft_named_suffix(name, ".lora_A")
        .or_else(|| name.strip_suffix(".lora_a").map(|s| s.to_string()))
}

fn strip_peft_lora_b(name: &str) -> Option<String> {
    strip_peft_named_suffix(name, ".lora_B")
        .or_else(|| name.strip_suffix(".lora_b").map(|s| s.to_string()))
}

fn strip_peft_dora_mag(name: &str) -> Option<String> {
    strip_peft_named_suffix(name, ".lora_magnitude_vector")
        .or_else(|| name.strip_suffix(".dora_scale").map(|s| s.to_string()))
        .or_else(|| name.strip_suffix(".lora_m").map(|s| s.to_string()))
}

/// Map GGUF (`blk.N.attn_q.weight`, `output.weight`) OR PEFT (`base_model.model.model.layers.N.self_attn.q_proj`)
/// tensor stems into `(layer_idx, LoraProj)`.
pub fn map_lora_target(stem: &str) -> Option<(i32, LoraProj)> {
    let mut s = stem;
    loop {
        let mut changed = false;
        for pfx in ["base_model.model.", "language_model.", "model.", "transformer."] {
            if let Some(rest) = s.strip_prefix(pfx) {
                s = rest;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    if let Some(rest) = s.strip_suffix(".weight") {
        s = rest;
    }
    if s == "output" || s == "lm_head" {
        return Some((-1, LoraProj::LmHead));
    }
    let rest = s
        .strip_prefix("blk.")
        .or_else(|| s.strip_prefix("layers."))
        .or_else(|| s.strip_prefix("h."))
        .or_else(|| s.strip_prefix("blocks."))?;
    let dot = rest.find('.')?;
    let layer_u: u32 = rest[..dot].parse().ok()?;
    let layer = i32::try_from(layer_u).ok()?;
    let tail = &rest[dot + 1..];
    let proj = match tail {
        "attn_q" | "self_attn.q_proj" | "attention.wq" | "attn.q_proj" | "q_proj" => LoraProj::Q,
        "attn_k" | "self_attn.k_proj" | "attention.wk" | "attn.k_proj" | "k_proj" => LoraProj::K,
        "attn_v" | "self_attn.v_proj" | "attention.wv" | "attn.v_proj" | "v_proj" => LoraProj::V,
        "attn_output" | "self_attn.o_proj" | "attention.wo" | "attn.o_proj" | "o_proj" | "attn.c_proj" => LoraProj::O,
        "ffn_gate" | "mlp.gate_proj" | "feed_forward.w1" | "gate_proj" => LoraProj::Gate,
        "ffn_up" | "mlp.up_proj" | "feed_forward.w3" | "up_proj" | "mlp.c_fc" => LoraProj::Up,
        "ffn_down" | "mlp.down_proj" | "feed_forward.w2" | "down_proj" | "mlp.c_proj" => LoraProj::Down,
        _ => return None,
    };
    Some((layer, proj))
}

struct StEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    off0: usize,
    off1: usize,
}

impl StEntry {
    fn dims0(&self) -> usize {
        self.shape[0]
    }
    fn dims1(&self) -> usize {
        self.shape[1]
    }
}

fn parse_safetensors_header_entries(hdr: &str) -> Result<Vec<StEntry>, String> {
    let b = hdr.as_bytes();
    let mut i = 0usize;
    let skip_ws = |p: &mut usize| {
        while *p < b.len() && matches!(b[*p], b' ' | b'\n' | b'\r' | b'\t') {
            *p += 1;
        }
    };
    let read_str = |p: &mut usize| -> Result<String, String> {
        skip_ws(p);
        if *p >= b.len() || b[*p] != b'"' {
            return Err("st json expected quote".into());
        }
        *p += 1;
        let mut out = String::new();
        while *p < b.len() {
            let c = b[*p];
            if c == b'"' {
                *p += 1;
                return Ok(out);
            }
            if c == b'\\' {
                *p += 1;
                if *p >= b.len() {
                    return Err("st json unterminated escape".into());
                }
                let esc = b[*p];
                *p += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'u' => {
                        if *p + 4 > b.len() {
                            return Err("st json bad \\u escape".into());
                        }
                        let hex = &hdr[*p..*p + 4];
                        let cp = u32::from_str_radix(hex, 16).map_err(|_| "st json bad hex".to_string())?;
                        *p += 4;
                        if let Some(ch) = char::from_u32(cp) {
                            out.push(ch);
                        }
                    }
                    _ => out.push(esc as char),
                }
            } else {
                let start = *p;
                while *p < b.len() && b[*p] != b'"' && b[*p] != b'\\' {
                    *p += 1;
                }
                out.push_str(&hdr[start..*p]);
            }
        }
        Err("st json unterminated string".into())
    };
    let read_usize = |p: &mut usize| -> Result<usize, String> {
        skip_ws(p);
        let start = *p;
        while *p < b.len() && b[*p].is_ascii_digit() {
            *p += 1;
        }
        if *p == start {
            return Err("st json expected int".into());
        }
        hdr[start..*p].parse::<usize>().map_err(|_| "st json bad int".into())
    };
    let skip_json_val = |p: &mut usize| -> Result<(), String> {
        skip_ws(p);
        if *p >= b.len() {
            return Err("st json eof".into());
        }
        match b[*p] {
            b'"' => {
                let _ = read_str(p)?;
                Ok(())
            }
            b'{' | b'[' => {
                let mut depth = 0i32;
                let mut in_str = false;
                let mut esc = false;
                while *p < b.len() {
                    let c = b[*p];
                    *p += 1;
                    if in_str {
                        if esc {
                            esc = false;
                        } else if c == b'\\' {
                            esc = true;
                        } else if c == b'"' {
                            in_str = false;
                        }
                    } else if c == b'"' {
                        in_str = true;
                    } else if c == b'{' || c == b'[' {
                        depth += 1;
                    } else if c == b'}' || c == b']' {
                        depth -= 1;
                        if depth == 0 {
                            return Ok(());
                        }
                    }
                }
                Err("st json unclosed container".into())
            }
            _ => {
                while *p < b.len() && !matches!(b[*p], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t') {
                    *p += 1;
                }
                Ok(())
            }
        }
    };

    skip_ws(&mut i);
    if i >= b.len() || b[i] != b'{' {
        return Err("st header not json object".into());
    }
    i += 1;
    let mut entries = Vec::new();
    loop {
        skip_ws(&mut i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        let key = read_str(&mut i)?;
        skip_ws(&mut i);
        if i >= b.len() || b[i] != b':' {
            return Err("st header expected ':'".into());
        }
        i += 1;
        if key == "__metadata__" {
            skip_json_val(&mut i)?;
        } else {
            skip_ws(&mut i);
            if i >= b.len() || b[i] != b'{' {
                return Err("st tensor entry expected '{'".into());
            }
            i += 1;
            let mut dtype = String::new();
            let mut shape = Vec::new();
            let mut off0 = 0usize;
            let mut off1 = 0usize;
            loop {
                skip_ws(&mut i);
                if i >= b.len() || b[i] == b'}' {
                    if i < b.len() {
                        i += 1;
                    }
                    break;
                }
                let fk = read_str(&mut i)?;
                skip_ws(&mut i);
                if i >= b.len() || b[i] != b':' {
                    return Err("st field expected ':'".into());
                }
                i += 1;
                match fk.as_str() {
                    "dtype" => dtype = read_str(&mut i)?,
                    "shape" => {
                        skip_ws(&mut i);
                        if i >= b.len() || b[i] != b'[' {
                            return Err("st shape expected '['".into());
                        }
                        i += 1;
                        loop {
                            skip_ws(&mut i);
                            if i >= b.len() || b[i] == b']' {
                                if i < b.len() {
                                    i += 1;
                                }
                                break;
                            }
                            shape.push(read_usize(&mut i)?);
                            skip_ws(&mut i);
                            if i < b.len() && b[i] == b',' {
                                i += 1;
                            }
                        }
                    }
                    "data_offsets" => {
                        skip_ws(&mut i);
                        if i >= b.len() || b[i] != b'[' {
                            return Err("st offsets expected '['".into());
                        }
                        i += 1;
                        off0 = read_usize(&mut i)?;
                        skip_ws(&mut i);
                        if i < b.len() && b[i] == b',' {
                            i += 1;
                        }
                        off1 = read_usize(&mut i)?;
                        skip_ws(&mut i);
                        if i < b.len() && b[i] == b']' {
                            i += 1;
                        }
                    }
                    _ => skip_json_val(&mut i)?,
                }
                skip_ws(&mut i);
                if i < b.len() && b[i] == b',' {
                    i += 1;
                }
            }
            entries.push(StEntry {
                name: key,
                dtype,
                shape,
                off0,
                off1,
            });
        }
        skip_ws(&mut i);
        if i < b.len() && b[i] == b',' {
            i += 1;
        }
    }
    Ok(entries)
}

fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let rest = json[pos + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let rest = rest.trim_start_matches('"');
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f32>().ok()
}

fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let rest = json[pos + pat.len()..].trim_start().strip_prefix(':')?.trim_start().trim_start_matches('"');
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn extract_json_string(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{}\"", key);
    let pos = json.find(&pat)?;
    let rest = json[pos + pat.len()..].trim_start().strip_prefix(':')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = rest.chars();
    while let Some(ch) = chars.next() {
        if ch == '"' {
            return Some(out);
        }
        if ch == '\\' {
            match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                other => out.push(other),
            }
        } else {
            out.push(ch);
        }
    }
    None
}

fn extract_json_f32_map(json: &str, key: &str) -> Vec<(String, f32)> {
    let mut out = Vec::new();
    let pat = format!("\"{}\"", key);
    let Some(pos) = json.find(&pat) else { return out };
    let rest = json[pos + pat.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':') else { return out };
    let rest = rest.trim_start();
    let Some(mut cur) = rest.strip_prefix('{') else { return out };
    loop {
        cur = cur.trim_start();
        if cur.is_empty() || cur.starts_with('}') {
            break;
        }
        if let Some(r) = cur.strip_prefix(',') {
            cur = r.trim_start();
            continue;
        }
        let Some(r) = cur.strip_prefix('"') else { break };
        let Some(end_k) = r.find('"') else { break };
        let k = r[..end_k].to_string();
        cur = r[end_k + 1..].trim_start();
        let Some(r2) = cur.strip_prefix(':') else { break };
        cur = r2.trim_start().trim_start_matches('"');
        let end_v = cur
            .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
            .unwrap_or(cur.len());
        if let Ok(v) = cur[..end_v].parse::<f32>() {
            if v.is_finite() && v > 0.0 {
                out.push((k, v));
            }
        }
        cur = &cur[end_v..];
        if let Some(r3) = cur.strip_prefix('"') {
            cur = r3;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_test_peft_safetensors(layer: usize, rows: usize, cols: usize, rank: usize, alpha: f32, a: &[f32], b: &[f32]) -> Vec<u8> {
        let ab = a.len() * 4;
        let bb = b.len() * 4;
        let hdr = format!(
            "{{\"__metadata__\":{{\"lora_alpha\":\"{}\",\"lora_name\":\"unit-peft\"}},\"base_model.model.model.layers.{}.mlp.down_proj.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[0,{}]}},\"base_model.model.model.layers.{}.mlp.down_proj.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}} }}",
            alpha, layer, rank, cols, ab, layer, rows, rank, ab, ab + bb
        );
        let hb = hdr.as_bytes();
        let mut out = Vec::with_capacity(8 + hb.len() + ab + bb);
        out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        out.extend_from_slice(hb);
        for &v in a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn build_test_gguf_lora(layer: usize, rows: usize, cols: usize, rank: usize, alpha: f32, a: &[f32], b: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        out.extend_from_slice(&2u64.to_le_bytes()); // 2 kvs
        let push_str = |buf: &mut Vec<u8>, s: &str| {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s.as_bytes());
        };
        push_str(&mut out, "general.name");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "unit-gguf");
        push_str(&mut out, "adapter.lora.alpha");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&alpha.to_bits().to_le_bytes());

        let na = format!("blk.{}.attn_q.weight.lora_a", layer);
        let nb = format!("blk.{}.attn_q.weight.lora_b", layer);
        let ab_pad = ((a.len() * 4 + 31) / 32) * 32;
        push_str(&mut out, &na);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(cols as u64).to_le_bytes());
        out.extend_from_slice(&(rank as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());

        push_str(&mut out, &nb);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(rank as u64).to_le_bytes());
        out.extend_from_slice(&(rows as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(ab_pad as u64).to_le_bytes());

        while out.len() % 32 != 0 {
            out.push(0);
        }
        let d0 = out.len();
        for &v in a {
            out.extend_from_slice(&v.to_le_bytes());
        }
        while out.len() - d0 < ab_pad {
            out.push(0);
        }
        for &v in b {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn native_lora_parses_peft_safetensors_and_gguf_and_matches_dense_oracle() {
        let rows = 8usize;
        let cols = 16usize;
        let rank = 2usize;
        let a: Vec<f32> = (0..rank * cols).map(|i| ((i as f32) * 0.13).sin() * 0.5).collect();
        let b: Vec<f32> = (0..rows * rank).map(|i| ((i as f32) * 0.19).cos() * 0.4).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.07).sin()).collect();

        // 1. PEFT Safetensors with adapter_config.json (use_rslora = true)
        let st_bytes = build_test_peft_safetensors(3, rows, cols, rank, 4.0, &a, &b);
        let ad_st = Arc::new(
            LoraAdapter::load_from_bytes(&st_bytes, "st", Some(r#"{"lora_alpha": 4.0, "use_rslora": true}"#))
                .expect("peft st parse"),
        );
        assert_eq!(ad_st.name, "unit-peft");
        assert!(ad_st.rslora);
        assert!(ad_st.has_target(3, LoraProj::Down));

        let mut out = vec![1.0f32; rows];
        let mut tmp = Vec::new();
        apply_lora_stack(&[(Arc::clone(&ad_st), 0.75)], 3, LoraProj::Down, &x, 1, &mut out, &mut tmp);
        let sc = (4.0 / (rank as f32).sqrt()) * 0.75;
        for r in 0..rows {
            let mut ref_v = 1.0f32;
            for k in 0..rank {
                let mut ax = 0.0f32;
                for c in 0..cols {
                    ax += a[k * cols + c] * x[c];
                }
                ref_v += sc * b[r * rank + k] * ax;
            }
            assert!((out[r] - ref_v).abs() < 1e-5, "peft row {} got={} ref={}", r, out[r], ref_v);
        }

        // 2. GGUF v3 LoRA
        let gg_bytes = build_test_gguf_lora(1, rows, cols, rank, 6.0, &a, &b);
        let ad_gg = Arc::new(LoraAdapter::load_from_bytes(&gg_bytes, "gg", None).expect("gguf lora parse"));
        assert_eq!(ad_gg.name, "unit-gguf");
        assert!(ad_gg.has_target(1, LoraProj::Q));
        let mut out2 = vec![0.0f32; rows];
        apply_lora_stack(&[(Arc::clone(&ad_gg), 1.0)], 1, LoraProj::Q, &x, 1, &mut out2, &mut tmp);
        let sc2 = 6.0 / (rank as f32);
        for r in 0..rows {
            let mut ref_v = 0.0f32;
            for k in 0..rank {
                let mut ax = 0.0f32;
                for c in 0..cols {
                    ax += a[k * cols + c] * x[c];
                }
                ref_v += sc2 * b[r * rank + k] * ax;
            }
            assert!((out2[r] - ref_v).abs() < 1e-5, "gguf row {} got={} ref={}", r, out2[r], ref_v);
        }
    }

    #[test]
    fn native_session_runtime_lora_e2e_and_clean_restore() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !p.exists() {
            return;
        }
        let model = crate::native_llm::NativeModel::load_gguf(&p).expect("load js-nano");
        let ids = model.format_prompt("Hello");
        let mut sp = crate::native_spec::SampleParams::default();
        sp.temperature = 0.0;

        // 1. Baseline logits without LoRA
        let mut sess = crate::native_llm::NativeSession::new(&model, crate::native_spec::KvQuant::F32);
        let (_t0, l0, _) = model.generate_with_session(&mut sess, &ids, 4, &sp, |_| true);

        // 2. Build a synthetic non-zero GGUF LoRA targeting blk.0.attn_q
        let qd = model.heads * model.hd;
        let d = model.dim;
        let rank = 2usize;
        let a: Vec<f32> = (0..rank * d).map(|i| ((i as f32) * 0.11).sin() * 0.25).collect();
        let b: Vec<f32> = (0..qd * rank).map(|i| ((i as f32) * 0.17).cos() * 0.25).collect();
        let gg = build_test_gguf_lora(0, qd, d, rank, 4.0, &a, &b);
        let ad = Arc::new(LoraAdapter::load_from_bytes(&gg, "e2e-lora", None).expect("parse gguf lora"));

        // 3. Attach LoRA -> logits must shift cleanly and deterministically
        sess.attach_lora(Arc::clone(&ad), 1.0);
        let (_t1, l1, _) = model.generate_with_session(&mut sess, &ids, 4, &sp, |_| true);
        let max_diff: f32 = l0
            .iter()
            .zip(l1.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff > 1e-3, "expected runtime LoRA to change logits, got max_diff={}", max_diff);

        // 4. Clear LoRA -> logits must match baseline identically!
        sess.clear_loras();
        let (_t2, l2, _) = model.generate_with_session(&mut sess, &ids, 4, &sp, |_| true);
        let restore_diff: f32 = l0
            .iter()
            .zip(l2.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(restore_diff < 1e-5, "expected exact baseline restoration after clear_loras, got {}", restore_diff);
    }

    #[test]
    fn native_lora_dora_fp8_scale_detach_and_kv_signature() {
        // 1. FP8 E4M3 / E5M2 decoders
        let e4m3_one = fp8_e4m3_to_f32(0x38); // exp=7 (bias 7 -> 2^0), mant=0 -> 1.0
        assert!((e4m3_one - 1.0).abs() < 1e-6, "e4m3 0x38 must be 1.0, got {}", e4m3_one);
        assert_eq!(fp8_e4m3_to_f32(0x7F), 0.0, "e4m3 NaN must sanitize to 0.0");
        let e5m2_one = fp8_e5m2_to_f32(0x3C); // exp=15 (bias 15 -> 2^0), mant=0 -> 1.0
        assert!((e5m2_one - 1.0).abs() < 1e-6, "e5m2 0x3C must be 1.0, got {}", e5m2_one);

        // 2. Square-matrix orient_ab orientation (both [r, D] and [D, r] for A/B)
        let d = 8usize;
        let rank = 2usize;
        let a_data: Vec<f32> = (0..rank * d).map(|i| ((i as f32) * 0.1).sin()).collect();
        let b_data: Vec<f32> = (0..d * rank).map(|i| ((i as f32) * 0.2).cos()).collect();
        let (r_out, rows, cols, _, _) = orient_ab(rank, d, d, rank, a_data.clone(), b_data.clone()).expect("standard square");
        assert_eq!((rows, cols, r_out), (d, d, rank));
        let (r_out2, rows2, cols2, _, _) = orient_ab(d, rank, rank, d, a_data.clone(), b_data.clone()).expect("transposed square");
        assert_eq!((rows2, cols2, r_out2), (d, d, rank));

        // 3. DoRA PEFT Safetensors with lora_magnitude_vector.default.weight + ratio rescaling
        let mut raw = Vec::<u8>::new();
        let a_off0 = 0usize;
        for &v in &a_data { raw.extend_from_slice(&v.to_le_bytes()); }
        let a_off1 = raw.len();
        let b_off0 = raw.len();
        for &v in &b_data { raw.extend_from_slice(&v.to_le_bytes()); }
        let b_off1 = raw.len();
        let mag_off0 = raw.len();
        let mag_vec = vec![2.0f32; d];
        for &v in &mag_vec { raw.extend_from_slice(&v.to_le_bytes()); }
        let mag_off1 = raw.len();
        let hdr = format!(
            "{{\"base_model.model.model.layers.0.self_attn.q_proj.lora_A.default.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}},\
\"base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}},\
\"base_model.model.model.layers.0.self_attn.q_proj.lora_magnitude_vector.default.weight\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}}}",
            rank, d, a_off0, a_off1, d, rank, b_off0, b_off1, d, mag_off0, mag_off1
        );
        let mut st_buf = Vec::new();
        st_buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st_buf.extend_from_slice(hdr.as_bytes());
        st_buf.extend_from_slice(&raw);
        let ad = Arc::new(LoraAdapter::load_from_bytes(&st_buf, "dora-unit", Some(r#"{"lora_alpha": 4.0, "use_dora": true}"#)).expect("parse dora st"));
        assert!(ad.is_dora, "DoRA flag must be set");
        assert!(ad.modules[0].magnitude.as_ref().map(|m| m.len() == d).unwrap_or(false));

        // Verify ratio rescaling multiplies output cleanly
        let x = vec![1.0f32; d];
        let mut out_no_ratio = vec![1.0f32; d];
        let mut out_with_ratio = vec![1.0f32; d];
        let mut tmp = Vec::new();
        apply_lora_stack_with_dora(&[(Arc::clone(&ad), 1.0)], None, 0, LoraProj::Q, &x, 1, &mut out_no_ratio, &mut tmp);
        let mut ratio_map = HashMap::new();
        ratio_map.insert((0i32, LoraProj::Q as u8), vec![1.5f32; d]);
        apply_lora_stack_with_dora(&[(Arc::clone(&ad), 1.0)], Some(&ratio_map), 0, LoraProj::Q, &x, 1, &mut out_with_ratio, &mut tmp);
        for i in 0..d {
            assert!((out_with_ratio[i] - out_no_ratio[i] * 1.5).abs() < 1e-5);
        }

        // 4. NativeSession set_lora_scale / detach_lora / list_loras / lora_signature_u64
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if p.exists() {
            let model = crate::native_llm::NativeModel::load_gguf(&p).expect("load js-nano");
            let mut sess = crate::native_llm::NativeSession::new(&model, crate::native_spec::KvQuant::F32);
            let sig0 = sess.lora_signature_u64();
            assert_eq!(sig0, 0);
            let qd = model.heads * model.hd;
            let md = model.dim;
            let gg = build_test_gguf_lora(0, qd, md, 2, 4.0, &vec![0.1f32; 2 * md], &vec![0.1f32; qd * 2]);
            let ad2 = Arc::new(LoraAdapter::load_from_bytes(&gg, "sig-lora", None).unwrap());
            sess.attach_lora(ad2, 1.0);
            let sig1 = sess.lora_signature_u64();
            assert_ne!(sig1, sig0, "attaching LoRA must change KV signature");
            assert_eq!(sess.list_loras().len(), 1);
            assert!(sess.set_lora_scale("unit-gguf", 0.5));
            let sig2 = sess.lora_signature_u64();
            assert_ne!(sig2, sig1, "changing LoRA scale must change KV signature");
            assert!(sess.detach_lora("unit-gguf"));
            assert_eq!(sess.lora_signature_u64(), 0);
            assert_eq!(sess.list_loras().len(), 0);
        }
    }
}
