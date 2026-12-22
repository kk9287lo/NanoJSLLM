//! Pure-Rust Real Speculative Decoding:
//! 1. Standalone Small Draft GGUF Model (`NativeDrafter::Standalone`) with lossless batched verification & KV rollback
//! 2. Gemma-4 `nextn` Multi-Token Prediction (`MtpDrafter` — loads real `mtp-gemma-4-12B-it.gguf`!)
//! 3. `DFlash` Non-Causal Block-Diffusion Drafter (`DFlashDrafter` — loads real `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf`,
//!    injects target multi-layer hidden features into KV cache, and proposes `block_size - 1` tokens in 1 parallel diffusion pass!)
//!
//! Zero external Cargo crates.

use crate::cuda_gpu::{self, CudaRuntime};
use crate::native_llm::{NativeModel, NativeSession, NativeStats, QMat};
use crate::native_spec::{sample_next, KvCache, KvQuant, SampleParams};
use crate::nvme::MappedFile;
use crate::simd;
use crate::simd_q8;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

type CuDevicePtr = u64;

const MAX_MTP_TENSORS: usize = 131_072;
const MAX_MTP_KV: usize = 65_536;
const MAX_MTP_ARR: usize = 4_194_304;
const MAX_MTP_VEC_ELEMS: usize = 64_000_000;

/// Gemma-4 `nextn` Multi-Token Prediction (MTP) Drafter (e.g. `mtp-gemma-4-12B-it.gguf`).
pub struct MtpDrafter {
    pub arch: String,
    pub layers: usize,
    pub hidden_dim: usize,
    pub target_dim: usize,
    pub eps: f32,
    mmap: Arc<MappedFile>,
    pre_proj: QMat,  // [hidden_dim, 2 * target_dim]
    post_proj: QMat, // [target_dim, hidden_dim]
    enorm: Option<Vec<f32>>,
    hnorm: Option<Vec<f32>>,
    out_norm: Option<Vec<f32>>,
}

impl MtpDrafter {
    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(MappedFile::open(path).map_err(|e| format!("MTP mmap failed: {}", e))?);
        let data = mmap.as_slice();
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            return Err("MTP file is not a valid GGUF".to_string());
        }
        let mut p = 4usize;
        let ru32 = |p: &mut usize| -> Result<u32, String> {
            let end = p.checked_add(4).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
            *p = end;
            Ok(v)
        };
        let ru64 = |p: &mut usize| -> Result<u64, String> {
            let end = p.checked_add(8).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u64::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3], data[*p+4], data[*p+5], data[*p+6], data[*p+7]]);
            *p = end;
            Ok(v)
        };
        let rstr = |p: &mut usize| -> Result<String, String> {
            let n = usize::try_from(ru64(p)?).map_err(|_| "str len overflow".to_string())?;
            let end = p.checked_add(n).ok_or_else(|| "EOF str".to_string())?;
            if end > data.len() { return Err("EOF str".into()); }
            let s = String::from_utf8_lossy(&data[*p..end]).to_string();
            *p = end;
            Ok(s)
        };
        fn skip_val(data: &[u8], p: &mut usize, ty: u32, depth: usize) -> Result<(), String> {
            if depth > 4 {
                return Err("MTP GGUF metadata nesting too deep".into());
            }
            match ty {
                0 | 1 | 7 => *p = p.checked_add(1).ok_or("EOF skip")?,
                2 | 3 => *p = p.checked_add(2).ok_or("EOF skip")?,
                4 | 5 | 6 => *p = p.checked_add(4).ok_or("EOF skip")?,
                10 | 11 | 12 => *p = p.checked_add(8).ok_or("EOF skip")?,
                8 => {
                    let h_end = p.checked_add(8).ok_or("EOF")?;
                    if h_end > data.len() { return Err("EOF".into()); }
                    let n = usize::try_from(u64::from_le_bytes([
                        data[*p], data[*p+1], data[*p+2], data[*p+3],
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                    ])).map_err(|_| "EOF str")?;
                    *p = h_end.checked_add(n).ok_or("EOF str")?;
                }
                9 => {
                    let h_end = p.checked_add(12).ok_or("EOF")?;
                    if h_end > data.len() { return Err("EOF".into()); }
                    let et = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
                    let cnt = usize::try_from(u64::from_le_bytes([
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                        data[*p+8], data[*p+9], data[*p+10], data[*p+11],
                    ])).map_err(|_| "array len overflow")?;
                    if cnt > MAX_MTP_ARR {
                        return Err("MTP GGUF array exceeds limit".into());
                    }
                    *p = h_end;
                    for _ in 0..cnt { skip_val(data, p, et, depth + 1)?; }
                }
                _ => return Err("unknown gguf meta ty".into()),
            }
            if *p > data.len() { return Err("EOF skip".into()); }
            Ok(())
        }
        let _ver = ru32(&mut p)?;
        let n_tensors = usize::try_from(ru64(&mut p)?).map_err(|_| "n_tensors overflow".to_string())?;
        let n_kv = usize::try_from(ru64(&mut p)?).map_err(|_| "n_kv overflow".to_string())?;
        if n_tensors > MAX_MTP_TENSORS || n_kv > MAX_MTP_KV {
            return Err("MTP GGUF header counts exceed safety limits".to_string());
        }
        let mut arch = "nextn".to_string();
        let mut align = 32usize;
        let mut layers = 0usize;
        let mut eps = 1e-6f32;
        for _ in 0..n_kv {
            let k = rstr(&mut p)?;
            let ty = ru32(&mut p)?;
            if k == "general.architecture" && ty == 8 {
                arch = rstr(&mut p)?;
            } else if k == "general.alignment" && ty == 4 {
                align = ru32(&mut p)? as usize;
            } else if k.ends_with(".block_count") && ty == 4 {
                layers = ru32(&mut p)? as usize;
            } else if k.ends_with(".layer_norm_rms_epsilon") && ty == 6 {
                let v = f32::from_bits(ru32(&mut p)?);
                if v.is_finite() && v > 0.0 {
                    eps = v;
                }
            } else {
                skip_val(data, &mut p, ty, 0)?;
            }
        }
        if align == 0 || !align.is_power_of_two() || align > 4096 {
            return Err(format!("Invalid MTP GGUF alignment {}", align));
        }
        let mut tmap = HashMap::<String, ([usize; 4], usize, u32, usize)>::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let name = rstr(&mut p)?;
            let nd = ru32(&mut p)? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("Invalid MTP tensor rank {} on {}", nd, name));
            }
            let mut dims = [1usize; 4];
            for d in 0..nd {
                let dv = usize::try_from(ru64(&mut p)?).map_err(|_| "dim overflow".to_string())?;
                dims[d] = dv;
            }
            let dt = ru32(&mut p)?;
            let off = usize::try_from(ru64(&mut p)?).map_err(|_| "tensor off overflow".to_string())?;
            tmap.insert(name, (dims, nd, dt, off));
        }
        let data_base = p
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| "MTP data_base overflow".to_string())?;
        let bind = |tname: &str| -> Result<QMat, String> {
            let &(dims, nd, dt, rel) = tmap.get(tname).ok_or_else(|| format!("missing MTP tensor {}", tname))?;
            let cols = dims[0];
            let rows = if nd >= 2 { dims[1] } else { 1 };
            if rows == 0 || cols == 0 {
                return Err(format!("zero dim on MTP tensor {}", tname));
            }
            let rb = simd_q8::row_byte_size(dt, cols).ok_or_else(|| format!("unsupported MTP dtype {}", dt))?;
            let nbytes = rows.checked_mul(rb).ok_or("MTP size overflow")?;
            let off = data_base.checked_add(rel).ok_or("MTP off overflow")?;
            let end = off.checked_add(nbytes).ok_or("MTP end overflow")?;
            if end > data.len() {
                return Err(format!("MTP tensor {} OOB", tname));
            }
            Ok(QMat {
                dtype: dt,
                rows,
                cols,
                shard: 0,
                off,
                nbytes,
                hadamard_folded: false,
            })
        };
        let read_vec = |tname: &str| -> Option<Vec<f32>> {
            let m = bind(tname).ok()?;
            let n = m.rows.checked_mul(m.cols)?;
            if n > MAX_MTP_VEC_ELEMS {
                return None;
            }
            let mut out = vec![0.0f32; n];
            simd_q8::dequant_row_ext(m.dtype, m.slice(data), 0, out.len(), &mut out);
            Some(out)
        };
        let pre_proj = bind("nextn.pre_projection.weight")
            .or_else(|_| bind("nextn.eh_proj.weight"))
            .or_else(|_| bind("fc.weight"))?;
        let post_proj = bind("nextn.post_projection.weight")
            .or_else(|_| bind("nextn.out_proj.weight"))
            .unwrap_or(pre_proj);
        let hidden_dim = pre_proj.rows;
        let target_dim = post_proj.rows;
        let enorm = read_vec("nextn.enorm.weight");
        let hnorm = read_vec("nextn.hnorm.weight");
        let out_norm = read_vec("output_norm.weight").or_else(|| read_vec("nextn.shared_head_norm.weight"));
        Ok(Self {
            arch,
            layers,
            hidden_dim,
            target_dim,
            eps,
            mmap,
            pre_proj,
            post_proj,
            enorm,
            hnorm,
            out_norm,
        })
    }

    /// Project `(token_emb[target_dim], hidden_state[target_dim])` -> predicted next-token hidden `[target_dim]`.
    pub fn propose_hidden(&self, tok_emb: &[f32], target_hidden: &[f32]) -> Vec<f32> {
        let data = self.mmap.as_slice();
        let td = self.target_dim;
        let mut e_buf = vec![0.0f32; td];
        let mut h_buf = vec![0.0f32; td];
        let ne = td.min(tok_emb.len());
        let nh = td.min(target_hidden.len());
        e_buf[..ne].copy_from_slice(&tok_emb[..ne]);
        h_buf[..nh].copy_from_slice(&target_hidden[..nh]);
        if let Some(ref en) = self.enorm {
            if en.len() >= td { simd::rms_norm_inplace_f32(&mut e_buf, &en[..td], self.eps); }
        }
        if let Some(ref hn) = self.hnorm {
            if hn.len() >= td { simd::rms_norm_inplace_f32(&mut h_buf, &hn[..td], self.eps); }
        }
        let mut cat = Vec::with_capacity(self.pre_proj.cols);
        cat.extend_from_slice(&e_buf);
        cat.extend_from_slice(&h_buf);
        cat.resize(self.pre_proj.cols, 0.0);

        let mut mid = vec![0.0f32; self.hidden_dim];
        simd_q8::matvec_quant_q8_into(
            self.pre_proj.dtype,
            self.pre_proj.slice(data),
            &cat,
            self.pre_proj.rows,
            self.pre_proj.cols,
            &mut mid,
        );
        if let Some(ref on) = self.out_norm {
            let mlen = mid.len();
            if on.len() >= mlen {
                simd::rms_norm_inplace_f32(&mut mid, &on[..mlen], self.eps);
            }
        }
        let mut out = vec![0.0f32; td];
        if self.post_proj.cols == mid.len() && self.post_proj.rows == td {
            simd_q8::matvec_quant_q8_into(
                self.post_proj.dtype,
                self.post_proj.slice(data),
                &mid,
                self.post_proj.rows,
                self.post_proj.cols,
                &mut out,
            );
        } else {
            let n = out.len().min(mid.len());
            out[..n].copy_from_slice(&mid[..n]);
        }
        out
    }
}

struct DFlashLayer {
    attn_norm: Vec<f32>,
    wq: QMat,
    wk: QMat,
    wv: Option<QMat>,
    wo: QMat,
    wq_b: Option<Vec<f32>>,
    wk_b: Option<Vec<f32>>,
    wv_b: Option<Vec<f32>>,
    wo_b: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    attn_post_norm: Option<Vec<f32>>,
    ffn_norm: Vec<f32>,
    wg: QMat,
    wu: QMat,
    wd: QMat,
    ffn_post_norm: Option<Vec<f32>>,
    out_scale: f32,
    is_swa: bool,
}

struct DFlashCudaLayer {
    d_wq: CuDevicePtr,
    d_wk: CuDevicePtr,
    d_wv: CuDevicePtr,
    d_wo: CuDevicePtr,
    d_wg: CuDevicePtr,
    d_wu: CuDevicePtr,
    d_wd: CuDevicePtr,
}

struct DFlashCudaWeights {
    rt: Arc<CudaRuntime>,
    d_fc: CuDevicePtr,
    layers: Vec<DFlashCudaLayer>,
    owned: Vec<CuDevicePtr>,
}

impl Drop for DFlashCudaWeights {
    fn drop(&mut self) {
        for ptr in self.owned.drain(..) {
            if ptr != 0 {
                self.rt.free_dev_ptr(ptr);
            }
        }
    }
}

/// Non-Causal Block-Diffusion Speculative Drafter (`general.architecture == "dflash"`,
/// e.g. `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf`).
pub struct DFlashDrafter {
    pub name: String,
    pub layers_cnt: usize,
    pub dim: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub ctx: usize,
    pub swa_win: usize,
    pub eps: f32,
    pub emb_scale: f32,
    pub attn_scale: f32,
    pub block_size: usize,
    pub mask_token_id: usize,
    pub target_layers: Vec<usize>,
    pub use_gelu: bool,
    mmap: Arc<MappedFile>,
    fc: QMat,
    fc_norm: Option<Vec<f32>>,
    enc_out_norm: Vec<f32>,
    tok_norm: Option<Vec<f32>>,
    out_norm: Vec<f32>,
    own_emb: Option<QMat>,
    own_head: Option<QMat>,
    layers: Vec<DFlashLayer>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    cuda_w: OnceLock<Option<DFlashCudaWeights>>,
}

pub struct DFlashSession {
    pub pos: usize,
    pub kv: KvCache,
    inp_g: Vec<f32>,
    fc_in: Vec<f32>,
    inp_l: Vec<f32>,
    norm_b: Vec<f32>,
    q_b: Vec<f32>,
    k_b: Vec<f32>,
    v_b: Vec<f32>,
    attn_b: Vec<f32>,
    proj_b: Vec<f32>,
    g_b: Vec<f32>,
    u_b: Vec<f32>,
    head_in: Vec<f32>,
    logits_b: Vec<f32>,
}

impl DFlashSession {
    pub fn new(d: &DFlashDrafter, kv_quant: KvQuant, max_ctx: usize) -> Self {
        let eff_ctx = max_ctx.min(d.ctx).max(64);
        let kvd = d.kv_heads * d.hd;
        let qd = d.heads * d.hd;
        let bs = d.block_size.max(2);
        let tap_w = d.target_layers.len() * d.dim;
        Self {
            pos: 0,
            kv: KvCache::new(kv_quant, d.layers_cnt, eff_ctx, d.kv_heads, d.hd),
            inp_g: vec![0.0f32; 64 * d.dim],
            fc_in: vec![0.0f32; 64 * tap_w],
            inp_l: vec![0.0f32; bs * d.dim],
            norm_b: vec![0.0f32; bs * d.dim],
            q_b: vec![0.0f32; bs * qd],
            k_b: vec![0.0f32; bs * kvd],
            v_b: vec![0.0f32; bs * kvd],
            attn_b: vec![0.0f32; bs * qd],
            proj_b: vec![0.0f32; bs * d.dim],
            g_b: vec![0.0f32; bs * d.ff],
            u_b: vec![0.0f32; bs * d.ff],
            head_in: vec![0.0f32; bs * d.dim],
            logits_b: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
}

impl DFlashDrafter {
    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(MappedFile::open(path).map_err(|e| format!("DFlash mmap failed: {}", e))?);
        let data = mmap.as_slice();
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            return Err("DFlash file is not a valid GGUF".to_string());
        }
        let mut p = 4usize;
        let ru32 = |p: &mut usize| -> Result<u32, String> {
            let end = p.checked_add(4).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
            *p = end;
            Ok(v)
        };
        let ru64 = |p: &mut usize| -> Result<u64, String> {
            let end = p.checked_add(8).ok_or_else(|| "EOF".to_string())?;
            if end > data.len() { return Err("EOF".into()); }
            let v = u64::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3], data[*p+4], data[*p+5], data[*p+6], data[*p+7]]);
            *p = end;
            Ok(v)
        };
        let rstr = |p: &mut usize| -> Result<String, String> {
            let n = usize::try_from(ru64(p)?).map_err(|_| "str len overflow".to_string())?;
            let end = p.checked_add(n).ok_or_else(|| "EOF str".to_string())?;
            if end > data.len() { return Err("EOF str".into()); }
            let s = String::from_utf8_lossy(&data[*p..end]).to_string();
            *p = end;
            Ok(s)
        };
        fn skip_v(data: &[u8], p: &mut usize, ty: u32, depth: usize) -> Result<(), String> {
            if depth > 4 { return Err("GGUF nesting too deep".into()); }
            match ty {
                0 | 1 | 7 => *p = p.checked_add(1).ok_or("EOF")?,
                2 | 3 => *p = p.checked_add(2).ok_or("EOF")?,
                4 | 5 | 6 => *p = p.checked_add(4).ok_or("EOF")?,
                10 | 11 | 12 => *p = p.checked_add(8).ok_or("EOF")?,
                8 => {
                    let h = p.checked_add(8).ok_or("EOF")?;
                    if h > data.len() { return Err("EOF".into()); }
                    let n = usize::try_from(u64::from_le_bytes([
                        data[*p], data[*p+1], data[*p+2], data[*p+3],
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                    ])).map_err(|_| "EOF str")?;
                    *p = h.checked_add(n).ok_or("EOF str")?;
                }
                9 => {
                    let h = p.checked_add(12).ok_or("EOF")?;
                    if h > data.len() { return Err("EOF".into()); }
                    let et = u32::from_le_bytes([data[*p], data[*p+1], data[*p+2], data[*p+3]]);
                    let cnt = usize::try_from(u64::from_le_bytes([
                        data[*p+4], data[*p+5], data[*p+6], data[*p+7],
                        data[*p+8], data[*p+9], data[*p+10], data[*p+11],
                    ])).map_err(|_| "arr overflow")?;
                    if cnt > MAX_MTP_ARR { return Err("GGUF arr too large".into()); }
                    *p = h;
                    for _ in 0..cnt { skip_v(data, p, et, depth + 1)?; }
                }
                _ => return Err("unknown gguf meta ty".into()),
            }
            if *p > data.len() { return Err("EOF".into()); }
            Ok(())
        }
        let read_usize_scalar = |p: &mut usize, ty: u32| -> Result<Option<usize>, String> {
            match ty {
                4 => Ok(Some(ru32(p)? as usize)),
                5 => {
                    let v = ru32(p)? as i32;
                    Ok(if v >= 0 { Some(v as usize) } else { None })
                }
                10 => Ok(usize::try_from(ru64(p)?).ok()),
                11 => {
                    let v = ru64(p)? as i64;
                    Ok(if v >= 0 { usize::try_from(v as u64).ok() } else { None })
                }
                _ => {
                    skip_v(data, p, ty, 0)?;
                    Ok(None)
                }
            }
        };
        let read_f32_scalar = |p: &mut usize, ty: u32| -> Result<Option<f32>, String> {
            match ty {
                6 => Ok(Some(f32::from_bits(ru32(p)?))),
                12 => Ok(Some(f64::from_bits(ru64(p)?) as f32)),
                _ => {
                    skip_v(data, p, ty, 0)?;
                    Ok(None)
                }
            }
        };

        let _ver = ru32(&mut p)?;
        let n_tensors = usize::try_from(ru64(&mut p)?).map_err(|_| "n_tensors overflow".to_string())?;
        let n_kv = usize::try_from(ru64(&mut p)?).map_err(|_| "n_kv overflow".to_string())?;
        if n_tensors > MAX_MTP_TENSORS || n_kv > MAX_MTP_KV {
            return Err("DFlash GGUF header counts exceed limits".to_string());
        }

        let mut arch = String::new();
        let mut name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("dflash")
            .to_string();
        let mut align = 32usize;
        let mut layers_cnt = 0usize;
        let mut dim = 0usize;
        let mut ff = 0usize;
        let mut heads = 0usize;
        let mut kv_heads = 0usize;
        let mut hd = 0usize;
        let mut rope_dim = 0usize;
        let mut rope_base = 10_000.0f64;
        let mut ctx = 16384usize;
        let mut swa_win = 0usize;
        let mut swa_pattern: Vec<bool> = Vec::new();
        let mut eps = 1e-6f32;
        let mut emb_scale = 0.0f32;
        let mut attn_scale = 0.0f32;
        let mut block_size = 8usize;
        let mut mask_token_id = 4usize;
        let mut target_layers: Vec<usize> = Vec::new();
        let mut use_gelu = false;

        for _ in 0..n_kv {
            let k = rstr(&mut p)?;
            let ty = ru32(&mut p)?;
            if k == "general.architecture" && ty == 8 {
                arch = rstr(&mut p)?;
            } else if k == "general.name" && ty == 8 {
                name = rstr(&mut p)?;
            } else if k == "general.alignment" {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    align = v;
                }
            } else if k.ends_with(".block_count") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    layers_cnt = v;
                }
            } else if k.ends_with(".embedding_length") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    dim = v;
                }
            } else if k.ends_with(".feed_forward_length") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    ff = v;
                }
            } else if k.ends_with(".context_length") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    ctx = v.clamp(64, 16384);
                }
            } else if k.ends_with(".attention.head_count") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    heads = v;
                }
            } else if k.ends_with(".attention.head_count_kv") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    kv_heads = v;
                }
            } else if k.ends_with(".attention.key_length") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    hd = v;
                }
            } else if k.ends_with(".attention.sliding_window") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    swa_win = v;
                }
            } else if k.ends_with(".attention.sliding_window_pattern") && ty == 9 {
                let et = ru32(&mut p)?;
                let cnt = usize::try_from(ru64(&mut p)?).map_err(|_| "arr overflow")?;
                if cnt > 4096 { return Err("swa pattern too large".into()); }
                for _ in 0..cnt {
                    match et {
                        0 | 1 | 7 => {
                            if p >= data.len() { return Err("EOF".into()); }
                            swa_pattern.push(data[p] != 0);
                            p += 1;
                        }
                        4 | 5 => swa_pattern.push(ru32(&mut p)? != 0),
                        _ => skip_v(data, &mut p, et, 1)?,
                    }
                }
            } else if k.ends_with(".layer_norm_rms_epsilon") {
                if let Some(v) = read_f32_scalar(&mut p, ty)? {
                    if v.is_finite() && v > 0.0 {
                        eps = v;
                    }
                }
            } else if k.ends_with(".embedding_scale") {
                if let Some(v) = read_f32_scalar(&mut p, ty)? {
                    if v.is_finite() && v > 0.0 {
                        emb_scale = v;
                    }
                }
            } else if k.ends_with(".attention.scale") {
                if let Some(v) = read_f32_scalar(&mut p, ty)? {
                    if v.is_finite() && v > 0.0 {
                        attn_scale = v;
                    }
                }
            } else if k.ends_with(".rope.dimension_count") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    rope_dim = v;
                }
            } else if k.ends_with(".rope.freq_base") {
                if let Some(v) = read_f32_scalar(&mut p, ty)? {
                    if v.is_finite() && v > 0.0 {
                        rope_base = v as f64;
                    }
                }
            } else if k.ends_with(".block_size") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    block_size = v.clamp(2, 32);
                }
            } else if k.ends_with("mask_token_id") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    mask_token_id = v;
                }
            } else if k.ends_with(".hidden_act") && ty == 8 {
                let s = rstr(&mut p)?;
                if s.contains("gelu") {
                    use_gelu = true;
                }
            } else if k.ends_with(".target_layers") && ty == 9 {
                let et = ru32(&mut p)?;
                let cnt = usize::try_from(ru64(&mut p)?).map_err(|_| "arr overflow")?;
                if cnt > 1024 { return Err("target_layers too large".into()); }
                for _ in 0..cnt {
                    match et {
                        4 => target_layers.push(ru32(&mut p)? as usize),
                        5 => {
                            let v = ru32(&mut p)? as i32;
                            if v < 0 { return Err("negative target_layer".into()); }
                            target_layers.push(v as usize);
                        }
                        10 => target_layers.push(usize::try_from(ru64(&mut p)?).map_err(|_| "layer overflow")?),
                        11 => {
                            let v = ru64(&mut p)? as i64;
                            if v < 0 { return Err("negative target_layer".into()); }
                            target_layers.push(v as usize);
                        }
                        _ => skip_v(data, &mut p, et, 1)?,
                    }
                }
            } else {
                skip_v(data, &mut p, ty, 0)?;
            }
        }

        if arch != "dflash" {
            return Err(format!("not a dflash GGUF (arch={})", arch));
        }
        if layers_cnt == 0 || dim == 0 || heads == 0 || target_layers.is_empty() {
            return Err("DFlash missing required metadata (layers/dim/heads/target_layers)".to_string());
        }
        if kv_heads == 0 {
            kv_heads = heads;
        }
        if hd == 0 {
            hd = dim / heads;
        }
        if rope_dim == 0 || rope_dim > hd {
            rope_dim = hd;
        }
        if emb_scale <= 0.0 {
            emb_scale = 1.0;
        }
        if attn_scale <= 0.0 {
            attn_scale = 1.0f32 / (hd as f32).sqrt();
        }
        if align == 0 || !align.is_power_of_two() || align > 4096 {
            return Err(format!("Invalid DFlash alignment {}", align));
        }

        let mut tmap = HashMap::<String, ([usize; 4], usize, u32, usize)>::with_capacity(n_tensors.min(4096));
        for _ in 0..n_tensors {
            let tname = rstr(&mut p)?;
            let nd = ru32(&mut p)? as usize;
            if nd == 0 || nd > 4 {
                return Err(format!("Invalid DFlash tensor rank {} on {}", nd, tname));
            }
            let mut dims = [1usize; 4];
            for d_i in 0..nd {
                dims[d_i] = usize::try_from(ru64(&mut p)?).map_err(|_| "dim overflow".to_string())?;
            }
            let dt = ru32(&mut p)?;
            let off = usize::try_from(ru64(&mut p)?).map_err(|_| "off overflow".to_string())?;
            tmap.insert(tname, (dims, nd, dt, off));
        }
        let data_base = p
            .checked_add(align - 1)
            .map(|v| v & !(align - 1))
            .ok_or_else(|| "DFlash data_base overflow".to_string())?;

        let bind = |tname: &str| -> Result<QMat, String> {
            let &(dims, nd, dt, rel) = tmap.get(tname).ok_or_else(|| format!("missing DFlash tensor {}", tname))?;
            let cols = dims[0];
            let rows = if nd >= 2 { dims[1] * dims[2] * dims[3] } else { 1 };
            if rows == 0 || cols == 0 {
                return Err(format!("zero dim on DFlash tensor {}", tname));
            }
            let rb = simd_q8::row_byte_size(dt, cols).ok_or_else(|| format!("unsupported DFlash dtype {}", dt))?;
            let nbytes = rows.checked_mul(rb).ok_or("DFlash size overflow")?;
            let off = data_base.checked_add(rel).ok_or("DFlash off overflow")?;
            let end = off.checked_add(nbytes).ok_or("DFlash end overflow")?;
            if end > data.len() {
                return Err(format!("DFlash tensor {} OOB", tname));
            }
            Ok(QMat {
                dtype: dt,
                rows,
                cols,
                shard: 0,
                off,
                nbytes,
                hadamard_folded: false,
            })
        };
        let read_vec = |tname: &str| -> Option<Vec<f32>> {
            let m = bind(tname).ok()?;
            let n = m.rows.checked_mul(m.cols)?;
            if n > MAX_MTP_VEC_ELEMS {
                return None;
            }
            let mut out = vec![0.0f32; n];
            let raw = m.slice(data);
            let rb = simd_q8::row_byte_size(m.dtype, m.cols)?;
            for r in 0..m.rows {
                simd_q8::dequant_row_ext(
                    m.dtype,
                    &raw[r * rb..(r + 1) * rb],
                    0,
                    m.cols,
                    &mut out[r * m.cols..(r + 1) * m.cols],
                );
            }
            Some(out)
        };

        let fc = bind("fc.weight")?;
        if fc.cols != target_layers.len() * dim || fc.rows != dim {
            return Err(format!(
                "DFlash fc.weight shape [{} -> {}] mismatches {}*{}",
                fc.cols,
                fc.rows,
                target_layers.len(),
                dim
            ));
        }
        let fc_norm = read_vec("fc_norm.weight");
        let enc_out_norm = read_vec("enc.output_norm.weight")
            .ok_or_else(|| "missing DFlash enc.output_norm.weight".to_string())?;
        let tok_norm = read_vec("token_embd_norm.weight");
        let out_norm = read_vec("output_norm.weight")
            .ok_or_else(|| "missing DFlash output_norm.weight".to_string())?;
        let own_emb = bind("token_embd.weight").ok();
        let own_head = bind("output.weight").ok();

        let mut layers = Vec::with_capacity(layers_cnt);
        for l in 0..layers_cnt {
            let attn_norm = read_vec(&format!("blk.{}.attn_norm.weight", l))
                .ok_or_else(|| format!("missing blk.{}.attn_norm.weight", l))?;
            let wq = bind(&format!("blk.{}.attn_q.weight", l))?;
            let wk = bind(&format!("blk.{}.attn_k.weight", l))?;
            let wv = bind(&format!("blk.{}.attn_v.weight", l)).ok();
            let wo = bind(&format!("blk.{}.attn_output.weight", l))?;
            let wq_b = read_vec(&format!("blk.{}.attn_q.bias", l));
            let wk_b = read_vec(&format!("blk.{}.attn_k.bias", l));
            let wv_b = read_vec(&format!("blk.{}.attn_v.bias", l));
            let wo_b = read_vec(&format!("blk.{}.attn_output.bias", l));
            let q_norm = read_vec(&format!("blk.{}.attn_q_norm.weight", l));
            let k_norm = read_vec(&format!("blk.{}.attn_k_norm.weight", l));
            let attn_post_norm = read_vec(&format!("blk.{}.post_attention_norm.weight", l));
            let ffn_norm = read_vec(&format!("blk.{}.ffn_norm.weight", l))
                .ok_or_else(|| format!("missing blk.{}.ffn_norm.weight", l))?;
            let wg = bind(&format!("blk.{}.ffn_gate.weight", l))?;
            let wu = bind(&format!("blk.{}.ffn_up.weight", l))?;
            let wd = bind(&format!("blk.{}.ffn_down.weight", l))?;
            if ff == 0 {
                ff = wg.rows;
            }
            let ffn_post_norm = read_vec(&format!("blk.{}.post_ffw_norm.weight", l));
            let out_scale = read_vec(&format!("blk.{}.layer_output_scale.weight", l))
                .and_then(|v| v.first().copied())
                .unwrap_or(1.0);
            let is_swa = swa_win > 0 && swa_pattern.get(l).copied().unwrap_or(true);
            layers.push(DFlashLayer {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                wq_b,
                wk_b,
                wv_b,
                wo_b,
                q_norm,
                k_norm,
                attn_post_norm,
                ffn_norm,
                wg,
                wu,
                wd,
                ffn_post_norm,
                out_scale,
                is_swa,
            });
        }

        let half = rope_dim / 2;
        let mut cos = vec![0.0f32; ctx * half];
        let mut sin = vec![0.0f32; ctx * half];
        let mut inv_freqs = vec![0.0f64; half];
        for i in 0..half {
            inv_freqs[i] = 1.0f64 / rope_base.powf((2 * i) as f64 / (rope_dim as f64));
        }
        for pos in 0..ctx {
            let pf = pos as f64;
            let ro = pos * half;
            for i in 0..half {
                let ang = pf * inv_freqs[i];
                cos[ro + i] = ang.cos() as f32;
                sin[ro + i] = ang.sin() as f32;
            }
        }

        Ok(Self {
            name,
            layers_cnt,
            dim,
            ff,
            heads,
            kv_heads,
            hd,
            rope_dim,
            rope_base,
            ctx,
            swa_win,
            eps,
            emb_scale,
            attn_scale,
            block_size,
            mask_token_id,
            target_layers,
            use_gelu,
            mmap,
            fc,
            fc_norm,
            enc_out_norm,
            tok_norm,
            out_norm,
            own_emb,
            own_head,
            layers,
            cos,
            sin,
            cuda_w: OnceLock::new(),
        })
    }

    /// Pin DFlash's compact Q8_0 matrices (~380 MB) in VRAM when safe headroom exists.
    pub fn enable_cuda(&self) -> bool {
        self.cuda_w
            .get_or_init(|| {
                let rt = cuda_gpu::get_cuda()?;
                let gpu_dt = |dt: u32| {
                    matches!(
                        dt,
                        0 | 1 | 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 20 | 23 | 30 | 34 | 35 | 39 | 40
                    )
                };
                if !gpu_dt(self.fc.dtype) {
                    return None;
                }
                let mut total_b = self.fc.nbytes;
                for ly in &self.layers {
                    for m in [&ly.wq, &ly.wk, &ly.wo, &ly.wg, &ly.wu, &ly.wd] {
                        if !gpu_dt(m.dtype) {
                            return None;
                        }
                        total_b = total_b.saturating_add(m.nbytes);
                    }
                    if let Some(ref wv) = ly.wv {
                        if !gpu_dt(wv.dtype) {
                            return None;
                        }
                        total_b = total_b.saturating_add(wv.nbytes);
                    }
                }
                if total_b.saturating_add(384 * 1_048_576) > rt.free_vram_bytes() {
                    return None;
                }
                let data = self.mmap.as_slice();
                let mut owned: Vec<CuDevicePtr> = Vec::with_capacity(1 + self.layers.len() * 7);
                let mut up = |m: &QMat| -> Option<CuDevicePtr> {
                    let p = rt.upload_bytes(m.slice(data)).ok()?;
                    owned.push(p);
                    Some(p)
                };
                let d_fc = up(&self.fc)?;
                let mut clayers = Vec::with_capacity(self.layers.len());
                for ly in &self.layers {
                    let d_wq = up(&ly.wq)?;
                    let d_wk = up(&ly.wk)?;
                    let d_wv = if let Some(ref wv) = ly.wv { up(wv)? } else { 0 };
                    let d_wo = up(&ly.wo)?;
                    let d_wg = up(&ly.wg)?;
                    let d_wu = up(&ly.wu)?;
                    let d_wd = up(&ly.wd)?;
                    clayers.push(DFlashCudaLayer {
                        d_wq,
                        d_wk,
                        d_wv,
                        d_wo,
                        d_wg,
                        d_wu,
                        d_wd,
                    });
                }
                rt.flush_uploads();
                Some(DFlashCudaWeights {
                    rt,
                    d_fc,
                    layers: clayers,
                    owned,
                })
            })
            .is_some()
    }

    #[inline]
    fn matmul_batch(&self, m: &QMat, d_ptr: CuDevicePtr, x: &[f32], n_tok: usize, out: &mut [f32]) {
        if d_ptr != 0 {
            if let Some(Some(ref cw)) = self.cuda_w.get() {
                if cw.rt.matmul_resident(m.dtype, d_ptr, x, n_tok, m.rows, m.cols, out) {
                    return;
                }
            }
        }
        let raw = m.slice(self.mmap.as_slice());
        if n_tok == 1 {
            simd_q8::matvec_quant_q8_into(m.dtype, raw, &x[..m.cols], m.rows, m.cols, &mut out[..m.rows]);
        } else {
            simd_q8::matmul_quant_batch_into(m.dtype, raw, x, n_tok, m.rows, m.cols, out);
        }
    }

    #[inline]
    fn apply_neox_rope(&self, vec: &mut [f32], n_heads: usize, pos: usize) {
        let half = self.rope_dim / 2;
        if half == 0 {
            return;
        }
        let ro = (pos % self.ctx) * half;
        let cos = &self.cos[ro..ro + half];
        let sin = &self.sin[ro..ro + half];
        for h in 0..n_heads {
            let base = h * self.hd;
            for i in 0..half {
                let a = vec[base + i];
                let b = vec[base + i + half];
                vec[base + i] = a * cos[i] - b * sin[i];
                vec[base + i + half] = a * sin[i] + b * cos[i];
            }
        }
    }

    #[inline]
    fn rms_per_head(vec: &mut [f32], n_heads: usize, hd: usize, w_opt: Option<&[f32]>, eps: f32) {
        if let Some(w) = w_opt {
            let full = w.len() >= n_heads * hd;
            for h in 0..n_heads {
                let sl = &mut vec[h * hd..(h + 1) * hd];
                let wh = if full { &w[h * hd..(h + 1) * hd] } else { &w[..hd] };
                simd::rms_norm_inplace_f32(sl, wh, eps);
            }
        } else {
            for h in 0..n_heads {
                let sl = &mut vec[h * hd..(h + 1) * hd];
                let mut ss = 0.0f32;
                for &v in sl.iter() {
                    ss += v * v;
                }
                let inv = 1.0f32 / (ss / (hd as f32) + eps).sqrt();
                for v in sl.iter_mut() {
                    *v *= inv;
                }
            }
        }
    }

    /// Mode 1 (`build_inject` in `ref_dflash.cpp`): fuse `n_tok` committed target multi-layer features
    /// `[n_tok * target_layers.len() * dim]` through `fc -> enc.output_norm` and project+store `(K, V)` directly
    /// into every DFlash layer's KV cache at `[start_pos .. start_pos + n_tok)`!
    pub fn inject_kv(&self, sess: &mut DFlashSession, feats: &[f32], start_pos: usize, n_tok: usize) {
        if n_tok == 0 || start_pos + n_tok > sess.kv.ctx {
            return;
        }
        let d = self.dim;
        let ntaps = self.target_layers.len();
        let tap_w = ntaps * d;
        if feats.len() < n_tok * tap_w {
            return;
        }
        if sess.inp_g.len() < n_tok * d {
            sess.inp_g.resize(n_tok * d, 0.0);
        }
        let d_fc = self.cuda_w.get().and_then(|o| o.as_ref()).map_or(0, |c| c.d_fc);
        if let Some(ref fcn) = self.fc_norm {
            if sess.fc_in.len() < n_tok * tap_w {
                sess.fc_in.resize(n_tok * tap_w, 0.0);
            }
            sess.fc_in[..n_tok * tap_w].copy_from_slice(&feats[..n_tok * tap_w]);
            for t in 0..n_tok {
                for ti in 0..ntaps {
                    let sl = &mut sess.fc_in[(t * ntaps + ti) * d..(t * ntaps + ti + 1) * d];
                    let nw = if fcn.len() >= ntaps * d {
                        &fcn[ti * d..(ti + 1) * d]
                    } else {
                        &fcn[..d]
                    };
                    simd::rms_norm_inplace_f32(sl, nw, self.eps);
                }
            }
            self.matmul_batch(&self.fc, d_fc, &sess.fc_in[..n_tok * tap_w], n_tok, &mut sess.inp_g[..n_tok * d]);
        } else {
            self.matmul_batch(&self.fc, d_fc, &feats[..n_tok * tap_w], n_tok, &mut sess.inp_g[..n_tok * d]);
        }
        for t in 0..n_tok {
            simd::rms_norm_inplace_f32(
                &mut sess.inp_g[t * d..(t + 1) * d],
                &self.enc_out_norm[..d],
                self.eps,
            );
        }

        let kvd = self.kv_heads * self.hd;
        if sess.k_b.len() < n_tok * kvd {
            sess.k_b.resize(n_tok * kvd, 0.0);
        }
        if sess.v_b.len() < n_tok * kvd {
            sess.v_b.resize(n_tok * kvd, 0.0);
        }

        for (il, ly) in self.layers.iter().enumerate() {
            let (d_wk, d_wv) = self
                .cuda_w
                .get()
                .and_then(|o| o.as_ref())
                .map_or((0, 0), |c| (c.layers[il].d_wk, c.layers[il].d_wv));
            self.matmul_batch(&ly.wk, d_wk, &sess.inp_g[..n_tok * d], n_tok, &mut sess.k_b[..n_tok * kvd]);
            if let Some(ref b) = ly.wk_b {
                for t in 0..n_tok {
                    simd::add_inplace_f32(&mut sess.k_b[t * kvd..(t + 1) * kvd], b);
                }
            }
            if let Some(ref wv) = ly.wv {
                self.matmul_batch(wv, d_wv, &sess.inp_g[..n_tok * d], n_tok, &mut sess.v_b[..n_tok * kvd]);
                if let Some(ref b) = ly.wv_b {
                    for t in 0..n_tok {
                        simd::add_inplace_f32(&mut sess.v_b[t * kvd..(t + 1) * kvd], b);
                    }
                }
            } else {
                sess.v_b[..n_tok * kvd].copy_from_slice(&sess.k_b[..n_tok * kvd]);
            }
            for t in 0..n_tok {
                let kt = &mut sess.k_b[t * kvd..(t + 1) * kvd];
                let vt = &mut sess.v_b[t * kvd..(t + 1) * kvd];
                if let Some(ref kn) = ly.k_norm {
                    Self::rms_per_head(kt, self.kv_heads, self.hd, Some(kn), self.eps);
                }
                if ly.wv.is_none() {
                    Self::rms_per_head(vt, self.kv_heads, self.hd, None, self.eps);
                }
                self.apply_neox_rope(kt, self.kv_heads, start_pos + t);
                sess.kv.store(il, start_pos + t, kt, vt);
            }
        }
        sess.pos = start_pos + n_tok;
    }

    /// Mode 2 (`build_layers` + `build_logits` in `ref_dflash.cpp`): parallel non-causal block-diffusion forward pass
    /// over `[anchor_tok @ anchor_pos, MASK @ anchor_pos+1 .. MASK @ anchor_pos+k_cur]`, sampling `logits[:, 1:, :]`!
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block(
        &self,
        target: &NativeModel,
        sess: &mut DFlashSession,
        anchor_tok: usize,
        anchor_pos: usize,
        k_cur: usize,
        reply_hist: &[usize],
        sample: &SampleParams,
        step_counter: u64,
        proposed_out: &mut Vec<usize>,
    ) {
        proposed_out.clear();
        let k = k_cur.min(self.block_size.saturating_sub(1));
        if k == 0 || anchor_pos + 1 + k > sess.kv.ctx {
            return;
        }
        let b_len = 1 + k;
        let d = self.dim;
        let qd = self.heads * self.hd;
        let kvd = self.kv_heads * self.hd;
        let gqa = (self.heads / self.kv_heads).max(1);

        let mut blk_toks = [0usize; 32];
        blk_toks[0] = anchor_tok;
        for slot in &mut blk_toks[1..b_len] {
            *slot = self.mask_token_id;
        }

        // 1. Token lookup (shared from target `tok_embd` when DFlash ships without its own `token_embd.weight`)
        if let Some(ref emb) = self.own_emb {
            let raw = emb.slice(self.mmap.as_slice());
            for (bi, &tid) in blk_toks[..b_len].iter().enumerate() {
                let dst = &mut sess.inp_l[bi * d..(bi + 1) * d];
                simd_q8::dequant_row_ext(emb.dtype, raw, tid.min(emb.rows - 1), d, dst);
            }
            if let Some(ref tn) = self.tok_norm {
                for bi in 0..b_len {
                    simd::rms_norm_inplace_f32(&mut sess.inp_l[bi * d..(bi + 1) * d], &tn[..d], self.eps);
                }
            }
            if (self.emb_scale - 1.0).abs() > 1e-6 {
                for v in &mut sess.inp_l[..b_len * d] {
                    *v *= self.emb_scale;
                }
            }
        } else if let Some(ref tn) = self.tok_norm {
            target.dequant_raw_tokens_into(&blk_toks[..b_len], 1.0, &mut sess.inp_l[..b_len * d]);
            for bi in 0..b_len {
                simd::rms_norm_inplace_f32(&mut sess.inp_l[bi * d..(bi + 1) * d], &tn[..d], self.eps);
            }
            if (self.emb_scale - 1.0).abs() > 1e-6 {
                for v in &mut sess.inp_l[..b_len * d] {
                    *v *= self.emb_scale;
                }
            }
        } else {
            target.dequant_raw_tokens_into(&blk_toks[..b_len], self.emb_scale, &mut sess.inp_l[..b_len * d]);
        }

        // 2. 5-Layer Non-Causal Block-Diffusion Transformer
        let total_kv_end = anchor_pos + b_len;
        for (il, ly) in self.layers.iter().enumerate() {
            let cw_l = self.cuda_w.get().and_then(|o| o.as_ref()).map(|c| &c.layers[il]);
            for bi in 0..b_len {
                simd::rms_norm_f32(
                    &mut sess.norm_b[bi * d..(bi + 1) * d],
                    &sess.inp_l[bi * d..(bi + 1) * d],
                    &ly.attn_norm[..d],
                    self.eps,
                );
            }
            self.matmul_batch(
                &ly.wq,
                cw_l.map_or(0, |c| c.d_wq),
                &sess.norm_b[..b_len * d],
                b_len,
                &mut sess.q_b[..b_len * qd],
            );
            if let Some(ref b) = ly.wq_b {
                for bi in 0..b_len {
                    simd::add_inplace_f32(&mut sess.q_b[bi * qd..(bi + 1) * qd], b);
                }
            }
            self.matmul_batch(
                &ly.wk,
                cw_l.map_or(0, |c| c.d_wk),
                &sess.norm_b[..b_len * d],
                b_len,
                &mut sess.k_b[..b_len * kvd],
            );
            if let Some(ref b) = ly.wk_b {
                for bi in 0..b_len {
                    simd::add_inplace_f32(&mut sess.k_b[bi * kvd..(bi + 1) * kvd], b);
                }
            }
            if let Some(ref wv) = ly.wv {
                self.matmul_batch(
                    wv,
                    cw_l.map_or(0, |c| c.d_wv),
                    &sess.norm_b[..b_len * d],
                    b_len,
                    &mut sess.v_b[..b_len * kvd],
                );
                if let Some(ref b) = ly.wv_b {
                    for bi in 0..b_len {
                        simd::add_inplace_f32(&mut sess.v_b[bi * kvd..(bi + 1) * kvd], b);
                    }
                }
            } else {
                sess.v_b[..b_len * kvd].copy_from_slice(&sess.k_b[..b_len * kvd]);
            }

            // Per-head QK-norm + NeoX RoPE + write noise-block K/V into temporary tail slots `[anchor_pos .. anchor_pos + b_len)`
            for bi in 0..b_len {
                let pos = anchor_pos + bi;
                let qt = &mut sess.q_b[bi * qd..(bi + 1) * qd];
                let kt = &mut sess.k_b[bi * kvd..(bi + 1) * kvd];
                let vt = &mut sess.v_b[bi * kvd..(bi + 1) * kvd];
                if let Some(ref qn) = ly.q_norm {
                    Self::rms_per_head(qt, self.heads, self.hd, Some(qn), self.eps);
                }
                if let Some(ref kn) = ly.k_norm {
                    Self::rms_per_head(kt, self.kv_heads, self.hd, Some(kn), self.eps);
                }
                if ly.wv.is_none() {
                    Self::rms_per_head(vt, self.kv_heads, self.hd, None, self.eps);
                }
                self.apply_neox_rope(qt, self.heads, pos);
                self.apply_neox_rope(kt, self.kv_heads, pos);
                sess.kv.store(il, pos, kt, vt);
            }

            // Non-causal (`causal = false`) bidirectional block attention over `[0..total_kv_end)` (with optional SWA `swa_win`!)
            let swa = if ly.is_swa { self.swa_win } else { 0 };
            for bi in 0..b_len {
                let qt = &sess.q_b[bi * qd..(bi + 1) * qd];
                let at = &mut sess.attn_b[bi * qd..(bi + 1) * qd];
                for hi in 0..self.heads {
                    let kh = hi / gqa;
                    let qb = hi * self.hd;
                    sess.kv.flash_gqa_head_ext(
                        il,
                        total_kv_end,
                        kh,
                        &qt[qb..qb + self.hd],
                        self.attn_scale,
                        swa,
                        0.0,
                        &mut at[qb..qb + self.hd],
                    );
                }
            }

            self.matmul_batch(
                &ly.wo,
                cw_l.map_or(0, |c| c.d_wo),
                &sess.attn_b[..b_len * qd],
                b_len,
                &mut sess.proj_b[..b_len * d],
            );
            if let Some(ref b) = ly.wo_b {
                for bi in 0..b_len {
                    simd::add_inplace_f32(&mut sess.proj_b[bi * d..(bi + 1) * d], b);
                }
            }
            if let Some(ref apn) = ly.attn_post_norm {
                for bi in 0..b_len {
                    simd::rms_norm_inplace_f32(&mut sess.proj_b[bi * d..(bi + 1) * d], &apn[..d], self.eps);
                }
            }
            simd::add_inplace_f32(&mut sess.inp_l[..b_len * d], &sess.proj_b[..b_len * d]);

            // FFN sublayer
            for bi in 0..b_len {
                simd::rms_norm_f32(
                    &mut sess.norm_b[bi * d..(bi + 1) * d],
                    &sess.inp_l[bi * d..(bi + 1) * d],
                    &ly.ffn_norm[..d],
                    self.eps,
                );
            }
            self.matmul_batch(
                &ly.wg,
                cw_l.map_or(0, |c| c.d_wg),
                &sess.norm_b[..b_len * d],
                b_len,
                &mut sess.g_b[..b_len * self.ff],
            );
            self.matmul_batch(
                &ly.wu,
                cw_l.map_or(0, |c| c.d_wu),
                &sess.norm_b[..b_len * d],
                b_len,
                &mut sess.u_b[..b_len * self.ff],
            );
            if self.use_gelu {
                simd::gelu_mul_inplace(&mut sess.g_b[..b_len * self.ff], &sess.u_b[..b_len * self.ff]);
            } else {
                simd::silu_mul_inplace(&mut sess.g_b[..b_len * self.ff], &sess.u_b[..b_len * self.ff]);
            }
            self.matmul_batch(
                &ly.wd,
                cw_l.map_or(0, |c| c.d_wd),
                &sess.g_b[..b_len * self.ff],
                b_len,
                &mut sess.proj_b[..b_len * d],
            );
            if let Some(ref fpn) = ly.ffn_post_norm {
                for bi in 0..b_len {
                    simd::rms_norm_inplace_f32(&mut sess.proj_b[bi * d..(bi + 1) * d], &fpn[..d], self.eps);
                }
            }
            simd::add_inplace_f32(&mut sess.inp_l[..b_len * d], &sess.proj_b[..b_len * d]);
            if (ly.out_scale - 1.0).abs() > 1e-6 {
                for v in &mut sess.inp_l[..b_len * d] {
                    *v *= ly.out_scale;
                }
            }
        }

        // 3. Output RMSNorm on MASK slots `1..b_len` (`logits[:, 1:, :]`, skipping anchor slot 0!)
        for slot in 0..k {
            let src = &sess.inp_l[(slot + 1) * d..(slot + 2) * d];
            let dst = &mut sess.head_in[slot * d..(slot + 1) * d];
            simd::rms_norm_f32(dst, src, &self.out_norm[..d], self.eps);
        }

        // 4. Batched LM-Head projection (reusing Target's VRAM-pinned `d_head` when available!)
        let vocab = target.vocab;
        if sess.logits_b.len() < k * vocab {
            sess.logits_b.resize(k * vocab, 0.0);
        }
        if let Some(ref oh) = self.own_head {
            let raw = oh.slice(self.mmap.as_slice());
            simd_q8::matmul_quant_batch_into(
                oh.dtype,
                raw,
                &sess.head_in[..k * d],
                k,
                oh.rows.min(vocab),
                d,
                &mut sess.logits_b[..k * oh.rows.min(vocab)],
            );
        } else {
            let mut head_done = false;
            let (th, th_shard) = target.lm_head_qmat();
            if !th.hadamard_folded {
                if let Some(cc) = target.cuda() {
                    if let Some(d_head) = cc.get_key(th.cache_key()) {
                        if cc.rt.matmul_resident(
                            th.dtype,
                            d_head,
                            &sess.head_in[..k * d],
                            k,
                            vocab,
                            d,
                            &mut sess.logits_b[..k * vocab],
                        ) {
                            head_done = true;
                        }
                    }
                }
            }
            if !head_done {
                let raw = th.slice(th_shard);
                simd_q8::matmul_quant_batch_into(
                    th.dtype,
                    raw,
                    &sess.head_in[..k * d],
                    k,
                    vocab,
                    d,
                    &mut sess.logits_b[..k * vocab],
                );
            }
        }

        // Apply target's logit_scale / logit_softcap / suppress_ids when sampling non-greedily
        let apply_transforms = sample.temperature > 0.0
            || (sample.repeat_penalty - 1.0).abs() > 1e-4
            || !target.suppress_ids.is_empty();
        if apply_transforms {
            if (target.logit_scale - 1.0).abs() > 1e-6 {
                let ls = target.logit_scale;
                for v in &mut sess.logits_b[..k * vocab] {
                    *v *= ls;
                }
            }
            if target.logit_softcap > 0.0 {
                let cap = target.logit_softcap;
                let inv = 1.0 / cap;
                for v in &mut sess.logits_b[..k * vocab] {
                    *v = (*v * inv).tanh() * cap;
                }
            }
            if !target.suppress_ids.is_empty() {
                for slot in 0..k {
                    let row = &mut sess.logits_b[slot * vocab..(slot + 1) * vocab];
                    for &sid in &target.suppress_ids {
                        if sid < vocab {
                            row[sid] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        let mut hist_buf = Vec::with_capacity(reply_hist.len() + k);
        hist_buf.extend_from_slice(reply_hist);
        for slot in 0..k {
            let row = &sess.logits_b[slot * vocab..(slot + 1) * vocab];
            let d_tok = sample_next(row, &hist_buf, sample, step_counter + slot as u64);
            if d_tok >= vocab {
                break;
            }
            proposed_out.push(d_tok);
            hist_buf.push(d_tok);
            if target.stop_ids.contains(&d_tok) {
                break;
            }
        }
    }
}

/// Unified Speculative Drafter supporting Standalone Small GGUF Draft Models, Gemma-4 MTP, and DFlash Block-Diffusion.
pub enum NativeDrafter {
    Standalone {
        model: Arc<NativeModel>,
        session: NativeSession,
        draft_k: usize,
    },
    Mtp(MtpDrafter),
    DFlash {
        drafter: Arc<DFlashDrafter>,
        session: DFlashSession,
    },
}

impl NativeDrafter {
    pub fn load_standalone(path: &Path, kv_quant: KvQuant, draft_k: usize) -> Result<Self, String> {
        let model = Arc::new(NativeModel::load_gguf(path)?);
        let session = NativeSession::new(&model, kv_quant);
        Ok(Self::Standalone {
            model,
            session,
            draft_k: draft_k.clamp(1, 16),
        })
    }

    pub fn load_auto(path: &Path, kv_quant: KvQuant, draft_k: usize) -> Result<Self, String> {
        let resolved = crate::nvme::resolve_gguf_shard_paths(path)
            .ok()
            .and_then(|mut v| if v.len() == 1 { v.pop() } else { None })
            .unwrap_or_else(|| path.to_path_buf());
        if let Ok(df) = DFlashDrafter::load_gguf(&resolved) {
            let sess = DFlashSession::new(&df, kv_quant, df.ctx);
            return Ok(Self::DFlash {
                drafter: Arc::new(df),
                session: sess,
            });
        }
        if let Ok(mtp) = MtpDrafter::load_gguf(&resolved) {
            if mtp.arch.contains("nextn") || mtp.arch.contains("mtp") {
                return Ok(Self::Mtp(mtp));
            }
        }
        Self::load_standalone(&resolved, kv_quant, draft_k)
    }

    pub fn reset(&mut self) {
        match self {
            Self::Standalone { session, .. } => session.reset(),
            Self::DFlash { session, .. } => session.reset(),
            Self::Mtp(_) => {}
        }
    }
}

fn drain_valid_utf8_draft(pending: &mut Vec<u8>) -> String {
    let mut out = String::new();
    while !pending.is_empty() {
        match std::str::from_utf8(pending) {
            Ok(s) => {
                out.push_str(s);
                pending.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(&String::from_utf8_lossy(&pending[..valid]));
                    pending.drain(..valid);
                }
                if let Some(bad_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    pending.drain(..bad_len);
                } else {
                    // Incomplete multi-byte UTF-8 tail: keep buffered for next token
                    break;
                }
            }
        }
    }
    out
}

/// Lossless Speculative Decoding with a Standalone Draft GGUF Model:
/// 1. Draft model proposes `K` candidate tokens fast.
/// 2. Target model evaluates `[last_tok, d_0, ..., d_{K-1}]` in ONE batched `forward_chunk` call!
/// 3. Exact token-by-token verification guarantees 100% lossless output identical to target greedy decoding
///    while rolling back both target and draft KV positions cleanly on the first mismatch!
pub fn generate_with_standalone_draft(
    target: &NativeModel,
    target_sess: &mut NativeSession,
    draft: &NativeModel,
    draft_sess: &mut NativeSession,
    prompt_ids: &[usize],
    max_tokens: usize,
    draft_k: usize,
    sample: &SampleParams,
    mut on_piece: impl FnMut(&str) -> bool,
) -> (String, NativeStats) {
    // Guard: lossless standalone speculation requires compatible vocabularies, non-recurrent/non-inkling2
    // models, no attached LoRAs, and greedy temperature == 0.0 (otherwise fall back transparently to target).
    if target.vocab == 0
        || target.vocab != draft.vocab
        || !target.supports_standalone_spec_draft()
        || !draft.supports_standalone_spec_draft()
        || !target_sess.loras.is_empty()
        || sample.temperature > 0.0
    {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }

    let t_pf0 = Instant::now();
    target_sess.reset();
    draft_sess.reset();
    let max_pos = target.ctx.min(draft.ctx);
    if max_pos < 2 || prompt_ids.is_empty() || max_tokens == 0 {
        return (
            String::new(),
            NativeStats {
                prompt_tokens: 0,
                cached_prefix_tokens: 0,
                gen_tokens: 0,
                spec_proposed: 0,
                spec_accepted: 0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                tok_per_sec: 0.0,
                ctx_used: 0,
                ctx_max: max_pos,
                kv_quant: target_sess.kv.quant.as_str(),
                cs_head_skip_pct: 0.0,
                avg_active_experts: 0.0,
            },
        );
    }
    let pf_ids = if prompt_ids.len() >= max_pos {
        &prompt_ids[prompt_ids.len() - (max_pos - 1)..]
    } else {
        prompt_ids
    };

    let mut target_logits = vec![0.0f32; target.vocab];
    let mut draft_logits = vec![0.0f32; draft.vocab];
    target.forward_chunk(&mut target_sess.kv, pf_ids, 0, false, &mut target_logits);
    target_sess.pos = pf_ids.len();
    target_sess.cached_ids.extend_from_slice(pf_ids);
    draft.forward_chunk(&mut draft_sess.kv, pf_ids, 0, false, &mut draft_logits);
    draft_sess.pos = pf_ids.len();
    draft_sess.cached_ids.extend_from_slice(pf_ids);
    let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

    let t_dec0 = Instant::now();
    let mut out_text = String::new();
    let mut pending_utf8 = Vec::<u8>::with_capacity(16);
    let mut reply_ids = Vec::<usize>::with_capacity(max_tokens.min(4096));
    let mut gen_tokens = 0usize;
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;
    let mut step_counter = 0u64;
    let k_step = draft_k.clamp(1, 16);

    // Pre-allocate batched target verification logits buffer once outside the decode loop
    let max_verify_len = 1 + k_step;
    let Some(all_l_cap) = max_verify_len.checked_mul(target.vocab) else {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    };
    let mut all_l = vec![0.0f32; all_l_cap];
    let mut draft_hist = Vec::<usize>::with_capacity(max_tokens.min(4096) + k_step);

    let max_stop_len = sample.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);

    let emit_tok = |tid: usize,
                    out_text: &mut String,
                    pending_utf8: &mut Vec<u8>,
                    reply_ids: &mut Vec<usize>,
                    gen_tokens: &mut usize,
                    on_piece: &mut dyn FnMut(&str) -> bool| -> bool {
        reply_ids.push(tid);
        *gen_tokens += 1;
        pending_utf8.extend_from_slice(&target.decode_token_bytes(tid));
        let piece = drain_valid_utf8_draft(pending_utf8);
        if !piece.is_empty() {
            let prev_len = out_text.len();
            out_text.push_str(&piece);
            if max_stop_len > 0 {
                let scan_from = prev_len.saturating_sub(max_stop_len);
                let tail = &out_text[out_text.floor_char_boundary_compat(scan_from)..];
                if sample.stop_strings.iter().any(|s| !s.is_empty() && tail.contains(s.as_str())) {
                    return false;
                }
            }
            if !on_piece(&piece) {
                return false;
            }
        }
        true
    };

    while gen_tokens < max_tokens && target_sess.pos + 1 < max_pos {
        let next_id = sample_next(&target_logits, &reply_ids, sample, step_counter);
        step_counter += 1;
        if target.stop_ids.contains(&next_id) {
            break;
        }
        if !emit_tok(
            next_id,
            &mut out_text,
            &mut pending_utf8,
            &mut reply_ids,
            &mut gen_tokens,
            &mut on_piece,
        ) {
            break;
        }
        if gen_tokens >= max_tokens || target_sess.pos + 2 >= max_pos {
            break;
        }

        // 1. Propose up to `k_step` draft tokens on the fast draft model (with repeat_penalty history parity)
        let rem = (max_tokens - gen_tokens).min(max_pos.saturating_sub(target_sess.pos + 2));
        let k_cur = k_step.min(rem);
        let mut proposed = Vec::with_capacity(k_cur);
        draft_hist.clear();
        draft_hist.extend_from_slice(&reply_ids);
        let mut d_in = next_id;
        let draft_base = target_sess.pos;
        for di in 0..k_cur {
            draft.forward_chunk(&mut draft_sess.kv, &[d_in], draft_base + di, false, &mut draft_logits);
            let d_tok = sample_next(&draft_logits, &draft_hist, sample, step_counter + di as u64);
            if d_tok >= target.vocab {
                break;
            }
            proposed.push(d_tok);
            draft_hist.push(d_tok);
            d_in = d_tok;
            if target.stop_ids.contains(&d_tok) || draft.stop_ids.contains(&d_tok) {
                break;
            }
        }
        spec_proposed += proposed.len();

        // 2. Verify `[next_id, proposed...]` in ONE batched target forward pass
        let mut verify_in = Vec::with_capacity(1 + proposed.len());
        verify_in.push(next_id);
        verify_in.extend_from_slice(&proposed);
        let vlen = verify_in.len();
        let all_l_slice = &mut all_l[..vlen * target.vocab];
        let base_pos = target_sess.pos;
        target.forward_chunk(&mut target_sess.kv, &verify_in, base_pos, true, all_l_slice);

        let mut accepted = 0usize;
        let mut stopped = false;
        for (i, &cand) in proposed.iter().enumerate() {
            let row = &all_l_slice[i * target.vocab..(i + 1) * target.vocab];
            let target_tok = sample_next(row, &reply_ids, sample, step_counter);
            if target_tok == cand {
                if target.stop_ids.contains(&target_tok) {
                    stopped = true;
                    break;
                }
                accepted += 1;
                spec_accepted += 1;
                step_counter += 1;
                if !emit_tok(
                    target_tok,
                    &mut out_text,
                    &mut pending_utf8,
                    &mut reply_ids,
                    &mut gen_tokens,
                    &mut on_piece,
                ) || gen_tokens >= max_tokens
                {
                    stopped = true;
                    break;
                }
            } else {
                break;
            }
        }
        // If ALL proposed tokens were accepted, draft_sess.kv still lacks `proposed[accepted - 1]`
        // at slot `base_pos + accepted`; write it now to prevent a permanent KV cache hole!
        if !stopped && accepted > 0 && accepted == proposed.len() && base_pos + accepted < max_pos {
            draft.forward_chunk(
                &mut draft_sess.kv,
                &[proposed[accepted - 1]],
                base_pos + accepted,
                false,
                &mut draft_logits,
            );
        }
        // Sync target & draft KV cursors and cached_ids to exact accepted boundary
        target_sess.pos = base_pos + 1 + accepted;
        draft_sess.pos = target_sess.pos;
        target_sess.cached_ids.push(next_id);
        target_sess.cached_ids.extend_from_slice(&proposed[..accepted]);
        draft_sess.cached_ids.push(next_id);
        draft_sess.cached_ids.extend_from_slice(&proposed[..accepted]);
        target_logits.copy_from_slice(&all_l_slice[accepted * target.vocab..(accepted + 1) * target.vocab]);
        if stopped {
            break;
        }
    }

    if !pending_utf8.is_empty() {
        let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
        if !tail.is_empty() {
            out_text.push_str(&tail);
            let _ = on_piece(&tail);
        }
    }

    let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    let tok_per_sec = if decode_ms > 0.0 && gen_tokens > 0 {
        (gen_tokens as f64) * 1000.0 / decode_ms
    } else {
        0.0
    };
    (
        out_text,
        NativeStats {
            prompt_tokens: pf_ids.len(),
            cached_prefix_tokens: 0,
            gen_tokens,
            spec_proposed,
            spec_accepted,
            prefill_ms,
            decode_ms,
            tok_per_sec,
            ctx_used: target_sess.pos,
            ctx_max: max_pos,
            kv_quant: target_sess.kv.quant.as_str(),
            cs_head_skip_pct: 0.0,
            avg_active_experts: 0.0,
        },
    )
}

/// Lossless Block-Diffusion Speculative Decoding with a `DFlash` Drafter (`dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0`):
/// 1. Prefills `target` while tapping `dflash.target_layers` (`[6, 12, 18, 24, 36]`) and injects `[0..N)` into DFlash KV.
/// 2. Each step, DFlash runs ONE parallel non-causal block-diffusion pass over `[anchor_tok, MASK x 7]` to propose up to 7 tokens!
/// 3. Target verifies `[anchor_tok, d_0..d_{k-1}]` in ONE Zero-Sync GPU-Resident `forward_chunk_with_taps` call (`AllLogits` + `tap_out`),
///    guaranteeing 100% lossless output identical to target greedy decoding while injecting the `1 + accepted` committed taps!
pub fn generate_with_dflash_draft(
    target: &NativeModel,
    target_sess: &mut NativeSession,
    dflash: &DFlashDrafter,
    df_sess: &mut DFlashSession,
    prompt_ids: &[usize],
    max_tokens: usize,
    sample: &SampleParams,
    mut on_piece: impl FnMut(&str) -> bool,
) -> (String, NativeStats) {
    if target.vocab == 0
        || target.dim != dflash.dim
        || dflash.target_layers.iter().any(|&l| l >= target.layers)
        || !target.supports_standalone_spec_draft()
        || !target_sess.loras.is_empty()
        || sample.temperature > 0.0
    {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }

    let t_pf0 = Instant::now();
    target_sess.reset();
    df_sess.reset();
    let max_pos = target.ctx.min(df_sess.kv.ctx);
    if max_pos < dflash.block_size + 2 || prompt_ids.is_empty() || max_tokens == 0 {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }
    let pf_ids = if prompt_ids.len() + dflash.block_size >= max_pos {
        &prompt_ids[prompt_ids.len() - (max_pos - dflash.block_size - 1)..]
    } else {
        prompt_ids
    };

    let tap_stride = dflash.target_layers.len() * target.dim;
    let mut target_logits = vec![0.0f32; target.vocab];
    let pf_chunk = 64usize;
    let mut tap_pf = vec![0.0f32; pf_ids.len().min(pf_chunk) * tap_stride];
    let mut off = 0usize;
    while off < pf_ids.len() {
        let c = (pf_ids.len() - off).min(pf_chunk);
        target.forward_chunk_with_taps(
            target_sess,
            &pf_ids[off..off + c],
            off,
            false,
            &dflash.target_layers,
            &mut tap_pf[..c * tap_stride],
            &mut target_logits,
        );
        dflash.inject_kv(df_sess, &tap_pf[..c * tap_stride], off, c);
        off += c;
    }
    target_sess.pos = pf_ids.len();
    target_sess.cached_ids.extend_from_slice(pf_ids);
    let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

    let t_dec0 = Instant::now();
    let mut out_text = String::new();
    let mut pending_utf8 = Vec::<u8>::with_capacity(16);
    let mut reply_ids = Vec::<usize>::with_capacity(max_tokens.min(4096));
    let mut gen_tokens = 0usize;
    let mut spec_proposed = 0usize;
    let mut spec_accepted = 0usize;
    let mut step_counter = 0u64;
    let k_max = dflash.block_size.saturating_sub(1).max(1);
    let max_vlen = 1 + k_max;
    let mut all_l = vec![0.0f32; max_vlen * target.vocab];
    let mut tap_verify = vec![0.0f32; max_vlen * tap_stride];
    let mut proposed = Vec::<usize>::with_capacity(k_max);
    let mut verify_in = Vec::<usize>::with_capacity(max_vlen);
    let max_stop_len = sample.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);

    let emit_tok = |tid: usize,
                    out_text: &mut String,
                    pending_utf8: &mut Vec<u8>,
                    reply_ids: &mut Vec<usize>,
                    gen_tokens: &mut usize,
                    on_piece: &mut dyn FnMut(&str) -> bool| -> bool {
        reply_ids.push(tid);
        *gen_tokens += 1;
        pending_utf8.extend_from_slice(&target.decode_token_bytes(tid));
        let piece = drain_valid_utf8_draft(pending_utf8);
        if !piece.is_empty() {
            let prev_len = out_text.len();
            out_text.push_str(&piece);
            if max_stop_len > 0 {
                let scan_from = prev_len.saturating_sub(max_stop_len);
                let tail = &out_text[out_text.floor_char_boundary_compat(scan_from)..];
                if sample.stop_strings.iter().any(|s| !s.is_empty() && tail.contains(s.as_str())) {
                    return false;
                }
            }
            if !on_piece(&piece) {
                return false;
            }
        }
        true
    };

    while gen_tokens < max_tokens && target_sess.pos + 1 < max_pos {
        let next_id = sample_next(&target_logits, &reply_ids, sample, step_counter);
        step_counter += 1;
        if target.stop_ids.contains(&next_id) {
            break;
        }
        if !emit_tok(
            next_id,
            &mut out_text,
            &mut pending_utf8,
            &mut reply_ids,
            &mut gen_tokens,
            &mut on_piece,
        ) {
            break;
        }
        if gen_tokens >= max_tokens || target_sess.pos + 2 >= max_pos {
            break;
        }

        let base_pos = target_sess.pos;
        let rem = (max_tokens - gen_tokens).min(max_pos.saturating_sub(base_pos + 2));
        let k_cur = k_max.min(rem);
        dflash.propose_block(
            target,
            df_sess,
            next_id,
            base_pos,
            k_cur,
            &reply_ids,
            sample,
            step_counter,
            &mut proposed,
        );
        spec_proposed += proposed.len();

        verify_in.clear();
        verify_in.push(next_id);
        verify_in.extend_from_slice(&proposed);
        let vlen = verify_in.len();
        target.forward_chunk_with_taps(
            target_sess,
            &verify_in,
            base_pos,
            true,
            &dflash.target_layers,
            &mut tap_verify[..vlen * tap_stride],
            &mut all_l[..vlen * target.vocab],
        );

        let mut accepted = 0usize;
        let mut stopped = false;
        for (i, &cand) in proposed.iter().enumerate() {
            let row = &all_l[i * target.vocab..(i + 1) * target.vocab];
            let target_tok = sample_next(row, &reply_ids, sample, step_counter);
            if target_tok == cand {
                if target.stop_ids.contains(&target_tok) {
                    stopped = true;
                    break;
                }
                accepted += 1;
                spec_accepted += 1;
                step_counter += 1;
                if !emit_tok(
                    target_tok,
                    &mut out_text,
                    &mut pending_utf8,
                    &mut reply_ids,
                    &mut gen_tokens,
                    &mut on_piece,
                ) || gen_tokens >= max_tokens
                {
                    stopped = true;
                    break;
                }
            } else {
                break;
            }
        }

        let committed = 1 + accepted;
        dflash.inject_kv(df_sess, &tap_verify[..committed * tap_stride], base_pos, committed);
        target_sess.pos = base_pos + committed;
        if target_sess.gpu_kv.is_some() {
            target_sess.gpu_kv_synced_pos = target_sess.pos;
        }
        target_sess.cached_ids.push(next_id);
        target_sess.cached_ids.extend_from_slice(&proposed[..accepted]);
        target_logits.copy_from_slice(&all_l[accepted * target.vocab..(accepted + 1) * target.vocab]);
        if stopped {
            break;
        }
    }

    if !pending_utf8.is_empty() {
        let tail = String::from_utf8_lossy(&pending_utf8).into_owned();
        if !tail.is_empty() {
            out_text.push_str(&tail);
            let _ = on_piece(&tail);
        }
    }

    let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
    let tok_per_sec = if decode_ms > 0.0 && gen_tokens > 0 {
        (gen_tokens as f64) * 1000.0 / decode_ms
    } else {
        0.0
    };
    (
        out_text,
        NativeStats {
            prompt_tokens: pf_ids.len(),
            cached_prefix_tokens: 0,
            gen_tokens,
            spec_proposed,
            spec_accepted,
            prefill_ms,
            decode_ms,
            tok_per_sec,
            ctx_used: target_sess.pos,
            ctx_max: max_pos,
            kv_quant: target_sess.kv.quant.as_str(),
            cs_head_skip_pct: 0.0,
            avg_active_experts: 0.0,
        },
    )
}

trait FloorCharBoundaryCompat {
    fn floor_char_boundary_compat(&self, idx: usize) -> usize;
}

impl FloorCharBoundaryCompat for str {
    fn floor_char_boundary_compat(&self, idx: usize) -> usize {
        let mut i = idx.min(self.len());
        while i > 0 && !self.is_char_boundary(i) {
            i -= 1;
        }
        i
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn standalone_speculative_decode_matches_exact_greedy_js_nano() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let target = Arc::new(NativeModel::load_gguf(&path).expect("load target"));
        let draft = Arc::clone(&target);
        let prompt_ids = target.format_prompt("Windowsで開いているポートを確認したい");
        let sample = SampleParams::default();

        let mut base_sess = NativeSession::new(&target, KvQuant::F32);
        let (base_txt, _, _) = target.generate_with_session(&mut base_sess, &prompt_ids, 16, &sample, |_| true);

        let mut t_sess = NativeSession::new(&target, KvQuant::F32);
        let mut d_sess = NativeSession::new(&draft, KvQuant::F32);
        let (spec_txt, st) = generate_with_standalone_draft(
            &target,
            &mut t_sess,
            &draft,
            &mut d_sess,
            &prompt_ids,
            16,
            4,
            &sample,
            |_| true,
        );
        assert_eq!(spec_txt, base_txt, "Speculative decode must match exact greedy baseline");
        assert!(st.spec_proposed > 0 && st.spec_accepted == st.spec_proposed, "Self-draft must achieve 100% acceptance");
    }

    #[test]
    fn mtp_drafter_loads_real_gemma4_mtp_gguf() {
        let mtp_path = PathBuf::from(r"c:\Users\K.K\Downloads\models\huggingface\hub\models--google--gemma4--12b\mtp-gemma-4-12B-it.gguf");
        if !mtp_path.exists() {
            return;
        }
        let mtp = MtpDrafter::load_gguf(&mtp_path).expect("load real Gemma-4 MTP GGUF");
        assert_eq!(mtp.target_dim, 3840);
        assert_eq!(mtp.hidden_dim, 1024);
        let tok_e = vec![0.1f32; mtp.target_dim];
        let hid = vec![-0.05f32; mtp.target_dim];
        let out = mtp.propose_hidden(&tok_e, &hid);
        assert_eq!(out.len(), mtp.target_dim);
        assert!(out.iter().all(|v| v.is_finite()));
        // Short input slices must never panic copy_from_slice
        let short_out = mtp.propose_hidden(&[0.5f32; 4], &[0.2f32; 4]);
        assert_eq!(short_out.len(), mtp.target_dim);
        assert!(short_out.iter().all(|v| v.is_finite()));
    }
}
