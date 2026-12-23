//! Pure-Rust + NVIDIA CUDA Native Engine for Inkling-2 / Inkling-2-Loop
//! (`inkling2_loop`: 24 physical layers, 3x looped core = 48 virtual slots, AttnRes, ShortConv,
//! RelBias + Sink SWA/Full Attention, Sigmoid + exp_probs_b + SiTU NVFP4/Q8_0 MoE, PHOTON v1).
//!
//! Zero external Cargo crates. Loop-multiplicity-aware CUDA VRAM pinning keeps 100% of Attention,
//! LM-Head, and all 12 looped core MoE layers (36/48 virtual slots = 75%+ of compute) GPU-resident!

use crate::cuda_gpu::{self, CudaModelCache};
use crate::native_llm::{MetaVal, QMat};
use crate::native_lora::{self, LoraAdapter, LoraProj};
use crate::nvme::MappedShardSet;
use crate::simd;
use crate::simd_q8;
use std::collections::HashMap;
use std::sync::Arc;

pub struct InkLoopWeights {
    pub msg_q: Vec<f32>,
    pub down: [QMat; 4],
    pub gain: [QMat; 4],
    pub forget: [QMat; 4],
    // L3-resident Q8_0 mirrors of F32 controller weights (113 MB F32 -> 30 MB Q8_0: 3.76x less DRAM traffic!)
    pub down_q8: [Option<Vec<u8>>; 4],
    pub gain_q8: [Option<Vec<u8>>; 4],
    pub forget_q8: [Option<Vec<u8>>; 4],
}

pub struct InkLayer {
    pub swa: bool,
    pub n1: Option<Vec<f32>>,
    pub q_inp_n: Option<Vec<f32>>,
    pub k_inp_n: Option<Vec<f32>>,
    pub v_inp_n: Option<Vec<f32>>,
    pub n2: Vec<f32>,

    pub wq: QMat,
    pub wk: QMat,
    pub wv: QMat,
    pub wgate: Option<QMat>,
    pub wo: QMat,
    pub wrel: QMat,
    pub wsink: QMat,
    pub wk_conv_proj: Option<QMat>,
    pub wv_conv_proj: Option<QMat>,

    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    pub q_clip: Option<Vec<f32>>,
    pub rel_bias: Option<Vec<f32>>,
    pub rel_clip: Option<Vec<f32>>,
    pub attn_res_q: Option<Vec<f32>>,
    pub ffn_res_q: Vec<f32>,

    pub loop_w: Option<InkLoopWeights>,

    pub router: QMat,
    pub router_f16: Option<Vec<u8>>,
    pub exp_probs_b: Option<Vec<f32>>,
    pub gate_up_exps: QMat,
    pub exp_gu_stride: usize,
    pub gu_scales: Option<Vec<f32>>,
    pub down_exps: QMat,
    pub exp_d_stride: usize,
    pub d_scales: Option<Vec<f32>>,
    pub n_exp: usize,
    pub exp_ff: usize,
}

pub struct Inkling2Model {
    pub n_phys: usize,
    pub n_passes: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_slots: usize,
    pub dim: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub vocab: usize,
    pub vocab_unpad: usize,
    pub ctx: usize,
    pub eps: f32,
    pub n_conv: usize,
    pub swa_win: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub block_size: usize,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_scale_floor: f32,
    pub log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub exp_scale: f32,
    pub logit_softcap: f32,
    pub top_k: usize,

    pub tok_norm: Option<Vec<f32>>,
    pub out_res_query: Option<Vec<f32>>,
    pub out_norm: Vec<f32>,
    pub emb: QMat,
    pub out_head: QMat,
    pub layers: Vec<InkLayer>,
    pub mmap: Arc<MappedShardSet>,
}

struct ConvSlot {
    k: Vec<f32>,
    v: Vec<f32>,
    ap: Vec<f32>,
    fp: Vec<f32>,
}

struct KvSlot {
    cap: usize,
    h_kv: usize,
    hd: usize,
    is_swa: bool,
    // Head-major layout [h_kv, cap, hd]: 512 B stride/tok (eliminates 4096 B L1 cache-set aliasing
    // and streams sequentially in L1 for GQA multi-head reuse!)
    k: Vec<f32>,
    v: Vec<f32>,
}

impl KvSlot {
    fn new(cap: usize, h_kv: usize, hd: usize, is_swa: bool) -> Self {
        let total = h_kv * cap * hd;
        Self {
            cap,
            h_kv,
            hd,
            is_swa,
            k: vec![0.0f32; total],
            v: vec![0.0f32; total],
        }
    }

    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
    }

    #[inline]
    fn write(&mut self, pos: usize, k_src: &[f32], v_src: &[f32]) {
        let slot_pos = if self.is_swa { pos % self.cap } else { pos };
        if slot_pos < self.cap {
            let hd = self.hd;
            let cap_hd = self.cap * hd;
            let tok_off = slot_pos * hd;
            for kh in 0..self.h_kv {
                let dst_o = kh * cap_hd + tok_off;
                let src_o = kh * hd;
                self.k[dst_o..dst_o + hd].copy_from_slice(&k_src[src_o..src_o + hd]);
                self.v[dst_o..dst_o + hd].copy_from_slice(&v_src[src_o..src_o + hd]);
            }
        }
    }
}

pub struct Inkling2Session {
    pub pos: usize,
    kv_slots: Vec<KvSlot>,
    conv_slots: Vec<ConvSlot>,

    // Pre-allocated zero-alloc scratch buffers
    x: Vec<f32>,
    cur: Vec<f32>,
    inp_sa: Vec<f32>,
    ffn_inp: Vec<f32>,
    ffn_out: Vec<f32>,
    in_q: Vec<f32>,
    in_k: Vec<f32>,
    in_v: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ag: Vec<f32>,
    a: Vec<f32>,
    r: Vec<f32>,
    sinks: Vec<f32>,
    dyn_k: Vec<f32>,
    dyn_v: Vec<f32>,
    ctrl_in: Vec<f32>,
    ctrl_lo: Vec<f32>,
    ctrl_gain: Vec<f32>,
    ctrl_forget: Vec<f32>,
    ctrl_in3: [Vec<f32>; 3],
    ctrl_lo3: [Vec<f32>; 3],
    ctrl_gain3: [Vec<f32>; 3],
    ctrl_forget3: [Vec<f32>; 3],
    prelude: Vec<f32>,
    bank_out: Vec<f32>,
    norm_cur: Vec<f32>,
    tmp_d: Vec<f32>,
    h: Vec<f32>,
    router_out: Vec<f32>,
    block_pool: Vec<Vec<f32>>,
    bank_pool: Vec<Vec<f32>>,
    msg: [Vec<f32>; 4],
    moe_mid_slab: Vec<f32>,
    moe_e_outs: Vec<f32>,
    lora_tmp: Vec<f32>,
    // Optional Betelgeuse INK2LAT2 Joint KV Latent + CISA Sparse Decode attachment (None by default: zero overhead!)
    latent_basis: Option<Arc<Ink2LatentBasis>>,
    latent_caches: Vec<Option<Ink2LatentCache>>,
    cisa_indices: Vec<Option<CisaSparseIndex>>,
    // Optional NANO_INK_PROFILE=1 stage timers (microseconds)
    prof_on: bool,
    prof_steps: usize,
    prof_toks: usize,
    prof_qkv_us: u64,
    prof_attn_us: u64,
    prof_at_kv_us: u64,
    prof_at_gate_us: u64,
    prof_wo_us: u64,
    prof_ctrl_us: u64,
    prof_gmoe_us: u64,
    prof_cmoe_us: u64,
    prof_head_us: u64,
    prof_qkv_fb: usize,
}

impl Inkling2Session {
    pub fn new(m: &Inkling2Model) -> Self {
        let mut kv_slots = Vec::with_capacity(m.n_slots);
        let mut conv_slots = Vec::with_capacity(m.n_slots);
        let c_lag = m.n_conv.saturating_sub(1).max(1);
        for slot in 0..m.n_slots {
            let ip = m.phys_layer_for_slot(slot);
            let is_swa = m.layers[ip].swa && m.swa_win > 0;
            let cap = if is_swa {
                m.swa_win.min(m.ctx)
            } else {
                m.ctx
            };
            kv_slots.push(KvSlot::new(cap, m.kv_heads, m.hd, is_swa));
            conv_slots.push(ConvSlot {
                k: vec![0.0f32; m.kv_dim * c_lag],
                v: vec![0.0f32; m.kv_dim * c_lag],
                ap: vec![0.0f32; m.dim * c_lag],
                fp: vec![0.0f32; m.dim * c_lag],
            });
        }
        let max_blocks = (m.n_slots / m.block_size.max(1)) + 8;
        let max_exp_ff = m.layers.iter().map(|l| l.exp_ff).max().unwrap_or(1152);
        let max_n_exp = m.layers.iter().map(|l| l.n_exp).max().unwrap_or(128);
        let max_k = m.top_k.max(8);
        let gate_rank = m
            .layers
            .iter()
            .filter_map(|l| {
                l.loop_w
                    .as_ref()
                    .map(|lw| lw.down.iter().map(|d| d.rows).max().unwrap_or(0))
            })
            .max()
            .unwrap_or(64)
            .max(1);
        Self {
            pos: 0,
            kv_slots,
            conv_slots,
            x: vec![0.0f32; m.dim],
            cur: vec![0.0f32; m.dim],
            inp_sa: vec![0.0f32; m.dim],
            ffn_inp: vec![0.0f32; m.dim],
            ffn_out: vec![0.0f32; m.dim],
            in_q: vec![0.0f32; m.dim],
            in_k: vec![0.0f32; m.dim],
            in_v: vec![0.0f32; m.dim],
            q: vec![0.0f32; m.q_dim],
            k: vec![0.0f32; m.kv_dim],
            v: vec![0.0f32; m.kv_dim],
            ag: vec![0.0f32; m.q_dim],
            a: vec![0.0f32; m.q_dim],
            r: vec![0.0f32; m.heads * m.n_rel],
            sinks: vec![0.0f32; m.heads],
            dyn_k: vec![0.0f32; m.kv_heads * m.n_conv],
            dyn_v: vec![0.0f32; m.kv_heads * m.n_conv],
            ctrl_in: vec![0.0f32; m.dim * 2],
            ctrl_lo: vec![0.0f32; gate_rank],
            ctrl_gain: vec![0.0f32; m.dim],
            ctrl_forget: vec![0.0f32; m.dim],
            ctrl_in3: [
                vec![0.0f32; m.dim * 2],
                vec![0.0f32; m.dim * 2],
                vec![0.0f32; m.dim * 2],
            ],
            ctrl_lo3: [
                vec![0.0f32; gate_rank],
                vec![0.0f32; gate_rank],
                vec![0.0f32; gate_rank],
            ],
            ctrl_gain3: [
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
            ],
            ctrl_forget3: [
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
            ],
            prelude: vec![0.0f32; m.dim],
            bank_out: vec![0.0f32; m.dim],
            norm_cur: vec![0.0f32; m.dim],
            tmp_d: vec![0.0f32; m.dim],
            h: vec![0.0f32; m.dim],
            router_out: vec![0.0f32; max_n_exp],
            block_pool: (0..max_blocks).map(|_| vec![0.0f32; m.dim]).collect(),
            bank_pool: (0..max_blocks).map(|_| vec![0.0f32; m.dim]).collect(),
            msg: [
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
                vec![0.0f32; m.dim],
            ],
            moe_mid_slab: vec![0.0f32; max_k * max_exp_ff],
            moe_e_outs: vec![0.0f32; max_k * m.dim],
            lora_tmp: Vec::new(),
            latent_basis: None,
            latent_caches: (0..m.n_slots).map(|_| None).collect(),
            cisa_indices: (0..m.n_slots).map(|_| None).collect(),
            prof_on: std::env::var("NANO_INK_PROFILE").map(|v| v == "1").unwrap_or(false),
            prof_steps: 0,
            prof_toks: 0,
            prof_qkv_us: 0,
            prof_attn_us: 0,
            prof_at_kv_us: 0,
            prof_at_gate_us: 0,
            prof_wo_us: 0,
            prof_ctrl_us: 0,
            prof_gmoe_us: 0,
            prof_cmoe_us: 0,
            prof_head_us: 0,
            prof_qkv_fb: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for s in &mut self.kv_slots {
            s.reset();
        }
        for c in &mut self.conv_slots {
            c.k.fill(0.0);
            c.v.fill(0.0);
            c.ap.fill(0.0);
            c.fp.fill(0.0);
        }
        for lc in self.latent_caches.iter_mut().flatten() {
            lc.reset();
        }
        for ci in self.cisa_indices.iter_mut().flatten() {
            ci.reset();
        }
    }

    /// Attach an `INK2LAT2` training-free joint KV latent basis (and optional CISA sparse index
    /// when `cisa_win > 0`) to the masked global visits of this session. Unmasked visits stay dense.
    #[allow(dead_code)]
    pub fn attach_latent_basis(
        &mut self,
        m: &Inkling2Model,
        basis: Arc<Ink2LatentBasis>,
        fmt: LatentFmt,
        cisa_win: usize,
        cisa_topk: usize,
    ) -> Result<(), String> {
        if basis.kvd != m.kv_dim {
            return Err(format!(
                "ink2lat2: basis kvd={} mismatches model kv_dim={}",
                basis.kvd, m.kv_dim
            ));
        }
        if self.pos > 0 {
            return Err(format!(
                "ink2lat2: cannot attach latent basis while session pos={} > 0 (call reset() first)",
                self.pos
            ));
        }
        self.latent_caches.clear();
        self.cisa_indices.clear();
        self.latent_caches.resize_with(m.n_slots, || None);
        self.cisa_indices.resize_with(m.n_slots, || None);
        for slot in 0..m.n_slots {
            if let Some(vi) = basis.compressed_visit_index_for_slot(slot) {
                let rank = basis.visits[vi].rank;
                self.latent_caches[slot] = Some(Ink2LatentCache::new(
                    m.ctx,
                    rank,
                    m.heads,
                    m.kv_heads,
                    m.hd,
                    fmt,
                ));
                if cisa_win > 0 {
                    self.cisa_indices[slot] =
                        Some(CisaSparseIndex::new(m.ctx, rank, cisa_win, cisa_topk));
                }
            }
        }
        self.latent_basis = Some(basis);
        Ok(())
    }

    /// Detach any active `INK2LAT2` latent basis, restoring 100% native dense KV attention.
    #[allow(dead_code)]
    pub fn detach_latent_basis(&mut self) {
        self.latent_basis = None;
        for lc in &mut self.latent_caches {
            *lc = None;
        }
        for ci in &mut self.cisa_indices {
            *ci = None;
        }
    }
}

fn meta_usize(meta: &HashMap<String, MetaVal>, keys: &[&str], def: usize) -> usize {
    for k in keys {
        if let Some(v) = meta.get(*k) {
            if let Some(u) = v.as_usize() {
                return u;
            }
        }
    }
    def
}

fn meta_f32(meta: &HashMap<String, MetaVal>, keys: &[&str], def: f32) -> f32 {
    for k in keys {
        if let Some(v) = meta.get(*k) {
            if let Some(f) = v.as_f32() {
                return f;
            }
        }
    }
    def
}

fn read_f32_vec(data: &[u8], qm: &QMat) -> Result<Vec<f32>, String> {
    let raw = qm.slice(data);
    let n = qm.rows.saturating_mul(qm.cols);
    match qm.dtype {
        0 => {
            if raw.len() < n * 4 {
                return Err("f32 tensor truncated".to_string());
            }
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                out[i] = f32::from_le_bytes([raw[i * 4], raw[i * 4 + 1], raw[i * 4 + 2], raw[i * 4 + 3]]);
            }
            Ok(out)
        }
        1 => {
            if raw.len() < n * 2 {
                return Err("f16 tensor truncated".to_string());
            }
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                out[i] = simd::f16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
            }
            Ok(out)
        }
        30 => {
            if raw.len() < n * 2 {
                return Err("bf16 tensor truncated".to_string());
            }
            let mut out = vec![0.0f32; n];
            for i in 0..n {
                let bits = (u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]) as u32) << 16;
                out[i] = f32::from_bits(bits);
            }
            Ok(out)
        }
        other => Err(format!("unsupported 1D/F32 tensor dtype {}", other)),
    }
}

fn to_qmat_2d(
    tmap: &HashMap<String, (Vec<usize>, u32, usize, usize)>,
    name: &str,
    data_len: usize,
) -> Result<QMat, String> {
    let &(ref dims, dtype, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing Inkling2 tensor {}", name))?;
    if off.checked_add(nbytes).map(|e| e > data_len).unwrap_or(true) {
        return Err(format!("tensor {} out of bounds", name));
    }
    let (rows, cols) = if dims.len() >= 2 {
        (dims[1], dims[0])
    } else if dims.len() == 1 {
        (1, dims[0])
    } else {
        return Err(format!("empty dims on {}", name));
    };
    Ok(QMat {
        dtype,
        rows,
        cols,
        off,
        nbytes,
        shard: 0,
        hadamard_folded: false,
    })
}

fn to_qmat_opt(
    tmap: &HashMap<String, (Vec<usize>, u32, usize, usize)>,
    name: &str,
    data_len: usize,
) -> Option<QMat> {
    to_qmat_2d(tmap, name, data_len).ok()
}

fn read_f32_opt(
    data: &[u8],
    tmap: &HashMap<String, (Vec<usize>, u32, usize, usize)>,
    name: &str,
) -> Option<Vec<f32>> {
    let &(ref dims, dtype, off, nbytes) = tmap.get(name)?;
    let total: usize = dims.iter().copied().product();
    let qm = QMat {
        dtype,
        rows: 1,
        cols: total,
        off,
        nbytes,
        shard: 0,
        hadamard_folded: false,
    };
    read_f32_vec(data, &qm).ok()
}

fn to_qmat_3d_moe(
    tmap: &HashMap<String, (Vec<usize>, u32, usize, usize)>,
    name: &str,
    data_len: usize,
) -> Result<(QMat, usize, usize, usize), String> {
    let &(ref dims, dtype, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing Inkling2 MoE tensor {}", name))?;
    if dims.len() != 3 || off.checked_add(nbytes).map(|e| e > data_len).unwrap_or(true) {
        return Err(format!("invalid 3D MoE tensor {}", name));
    }
    let cols = dims[0];
    let rows = dims[1];
    let n_exp = dims[2];
    let rb = simd_q8::row_byte_size(dtype, cols)
        .ok_or_else(|| format!("unsupported MoE dtype {} on {}", dtype, name))?;
    let stride = rows
        .checked_mul(rb)
        .ok_or_else(|| format!("MoE stride overflow on {}", name))?;
    if stride.checked_mul(n_exp).map(|need| need > nbytes).unwrap_or(true) {
        return Err(format!("MoE tensor {} truncated", name));
    }
    Ok((
        QMat {
            dtype,
            rows,
            cols,
            off,
            nbytes,
            shard: 0,
            hadamard_folded: false,
        },
        n_exp,
        rows,
        stride,
    ))
}

impl Inkling2Model {
    pub fn load_from_parsed(
        arch: &str,
        meta: &HashMap<String, MetaVal>,
        tmap: &HashMap<String, (Vec<usize>, u32, usize, usize)>,
        mmap: Arc<MappedShardSet>,
    ) -> Result<Self, String> {
        let data = mmap.as_slice();
        let pfx = format!("{}.", arch);
        let mk = |suf: &str| format!("{}{}", pfx, suf);

        let emb = to_qmat_2d(tmap, "token_embd.weight", data.len())?;
        let out_head = to_qmat_2d(tmap, "output.weight", data.len()).unwrap_or(emb.clone());
        let vocab = emb.rows;
        let dim = emb.cols;
        let vocab_unpad = meta_usize(meta, &[&mk("vocab_size_unpadded")], vocab).min(vocab);
        let n_phys = meta_usize(meta, &[&mk("block_count")], 24);
        if n_phys == 0 {
            return Err("inkling2: block_count must be > 0".into());
        }
        let n_passes = meta_usize(meta, &[&mk("loop.count"), &mk("num_loops")], 1).max(1);
        let core_start = meta_usize(meta, &[&mk("loop.start"), &mk("loop.core_start")], n_phys);
        let core_end = meta_usize(meta, &[&mk("loop.end"), &mk("loop.core_end")], n_phys);
        if core_start > core_end || core_end > n_phys {
            return Err(format!(
                "inkling2: invalid loop range core_start={} core_end={} n_phys={}",
                core_start, core_end, n_phys
            ));
        }
        let n_slots = if n_passes >= 2 && core_end > core_start {
            n_phys + (n_passes - 1) * (core_end - core_start)
        } else {
            n_phys
        };

        let hd = meta_usize(meta, &[&mk("attention.key_length")], 128);
        if hd == 0 {
            return Err("inkling2: attention.key_length must be > 0".into());
        }
        let q0 = to_qmat_2d(tmap, "blk.0.attn_q.weight", data.len())?;
        let k0 = to_qmat_2d(tmap, "blk.0.attn_k.weight", data.len())?;
        let q_dim = q0.rows;
        let kv_dim = k0.rows;
        let heads = q_dim / hd;
        let kv_heads = kv_dim / hd;
        if heads == 0 || kv_heads == 0 || q_dim % hd != 0 || kv_dim % hd != 0 || heads % kv_heads != 0 {
            return Err(format!(
                "inkling2: invalid head geometry q_dim={} kv_dim={} hd={}",
                q_dim, kv_dim, hd
            ));
        }

        let ctx_raw = meta_usize(meta, &[&mk("context_length")], 8192);
        let ctx = ctx_raw.min(8192).max(512);
        let eps = meta_f32(meta, &[&mk("attention.layer_norm_rms_epsilon")], 1e-6);
        let n_conv = meta_usize(meta, &[&mk("shortconv.l_cache")], 4).max(1);
        let swa_win = meta_usize(meta, &[&mk("attention.sliding_window")], 1024);
        let n_rel = meta_usize(meta, &[&mk("attention.relative_length")], 16);
        let rel_extent = meta_usize(meta, &[&mk("attention.relative_extent")], 1024);
        let block_size = meta_usize(meta, &[&mk("attn_res.block_size")], 6).max(1);
        let qk_clip = meta_f32(meta, &[&mk("attention.qk_clip")], 22.627417);
        let rel_clip = meta_f32(meta, &[&mk("attention.relative_clip")], 8.0);
        let log_scale_floor = meta_f32(meta, &[&mk("attention.log_scale_floor")], 8192.0);
        let log_scale_alpha = meta_f32(meta, &[&mk("attention.log_scale_alpha")], 0.1);
        let situ_beta = meta_f32(meta, &[&mk("activation.situ_beta")], 4.0);
        let situ_linear_beta = meta_f32(meta, &[&mk("activation.situ_linear_beta")], 25.0);
        let exp_scale = meta_f32(meta, &[&mk("expert_weights_scale")], 8.0);
        let logit_softcap = meta_f32(meta, &[&mk("final_logit_softcapping")], 30.0);
        let top_k = meta_usize(meta, &[&mk("expert_used_count")], 8).max(1);

        let tok_norm = read_f32_opt(data, tmap, "token_embd_norm.weight");
        let out_res_query = read_f32_opt(data, tmap, "output_res_query.weight");
        let out_norm = read_f32_opt(data, tmap, "output_norm.weight")
            .ok_or_else(|| "missing output_norm.weight".to_string())?;

        let mut layers = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let p = format!("blk.{}.", i);
            let q_inp_n = read_f32_opt(data, tmap, &format!("{}attn_q_inp_norm.weight", p));
            let k_inp_n = read_f32_opt(data, tmap, &format!("{}attn_k_inp_norm.weight", p));
            let v_inp_n = read_f32_opt(data, tmap, &format!("{}attn_v_inp_norm.weight", p));
            let n1 = read_f32_opt(data, tmap, &format!("{}attn_norm.weight", p));
            let swa = q_inp_n.is_none() && n1.is_some();
            let n2 = read_f32_opt(data, tmap, &format!("{}ffn_norm.weight", p))
                .ok_or_else(|| format!("missing {}ffn_norm.weight", p))?;

            let wq = to_qmat_2d(tmap, &format!("{}attn_q.weight", p), data.len())?;
            let wk = to_qmat_2d(tmap, &format!("{}attn_k.weight", p), data.len())?;
            let wv = to_qmat_2d(tmap, &format!("{}attn_v.weight", p), data.len())?;
            let wgate = to_qmat_opt(tmap, &format!("{}attn_gate.weight", p), data.len());
            let wo = to_qmat_2d(tmap, &format!("{}attn_output.weight", p), data.len())?;
            let wrel = to_qmat_2d(tmap, &format!("{}attn_rel.weight", p), data.len())?;
            let wsink = to_qmat_2d(tmap, &format!("{}attn_sink_proj.weight", p), data.len())?;
            let wk_conv_proj = to_qmat_opt(tmap, &format!("{}attn_k_conv_proj.weight", p), data.len());
            let wv_conv_proj = to_qmat_opt(tmap, &format!("{}attn_v_conv_proj.weight", p), data.len());

            let k_conv = read_f32_opt(data, tmap, &format!("{}attn_k_conv.weight", p))
                .ok_or_else(|| format!("missing {}attn_k_conv.weight", p))?;
            let v_conv = read_f32_opt(data, tmap, &format!("{}attn_v_conv.weight", p))
                .ok_or_else(|| format!("missing {}attn_v_conv.weight", p))?;
            let attn_post_conv = read_f32_opt(data, tmap, &format!("{}attn_post_conv.weight", p))
                .ok_or_else(|| format!("missing {}attn_post_conv.weight", p))?;
            let ffn_post_conv = read_f32_opt(data, tmap, &format!("{}ffn_post_conv.weight", p))
                .ok_or_else(|| format!("missing {}ffn_post_conv.weight", p))?;
            let q_clip = read_f32_opt(data, tmap, &format!("{}attn_q_clip.weight", p));
            let rel_bias = read_f32_opt(data, tmap, &format!("{}attn_rel_bias.weight", p));
            let rel_clip = read_f32_opt(data, tmap, &format!("{}attn_rel_clip.weight", p));
            let attn_res_q = if i > 0 {
                read_f32_opt(data, tmap, &format!("{}attn_res_query.weight", p))
            } else {
                None
            };
            let ffn_res_q = read_f32_opt(data, tmap, &format!("{}ffn_res_query.weight", p))
                .ok_or_else(|| format!("missing {}ffn_res_query.weight", p))?;

            let loop_w = if n_passes >= 2 && i >= core_start && i < core_end {
                let msg_q = read_f32_opt(data, tmap, &format!("{}loop_msg_query.weight", p))
                    .ok_or_else(|| format!("missing {}loop_msg_query.weight", p))?;
                let prefs = if tmap.contains_key(&format!("{}loop_q_ctrl_down.weight", p)) {
                    ["loop_q_ctrl_", "loop_k_ctrl_", "loop_v_ctrl_", "loop_ffn_ctrl_"]
                } else {
                    ["loop_attn_", "loop_k_", "loop_v_", "loop_mlp_"]
                };
                let down = [
                    to_qmat_2d(tmap, &format!("{}{}down.weight", p, prefs[0]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}down.weight", p, prefs[1]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}down.weight", p, prefs[2]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}down.weight", p, prefs[3]), data.len())?,
                ];
                let gain = [
                    to_qmat_2d(tmap, &format!("{}{}gain.weight", p, prefs[0]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}gain.weight", p, prefs[1]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}gain.weight", p, prefs[2]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}gain.weight", p, prefs[3]), data.len())?,
                ];
                let forget = [
                    to_qmat_2d(tmap, &format!("{}{}forget.weight", p, prefs[0]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}forget.weight", p, prefs[1]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}forget.weight", p, prefs[2]), data.len())?,
                    to_qmat_2d(tmap, &format!("{}{}forget.weight", p, prefs[3]), data.len())?,
                ];
                let down_q8 = [
                    quantize_f32_qmat_to_q8_0(data, &down[0]),
                    quantize_f32_qmat_to_q8_0(data, &down[1]),
                    quantize_f32_qmat_to_q8_0(data, &down[2]),
                    quantize_f32_qmat_to_q8_0(data, &down[3]),
                ];
                let gain_q8 = [
                    quantize_f32_qmat_to_q8_0(data, &gain[0]),
                    quantize_f32_qmat_to_q8_0(data, &gain[1]),
                    quantize_f32_qmat_to_q8_0(data, &gain[2]),
                    quantize_f32_qmat_to_q8_0(data, &gain[3]),
                ];
                let forget_q8 = [
                    quantize_f32_qmat_to_q8_0(data, &forget[0]),
                    quantize_f32_qmat_to_q8_0(data, &forget[1]),
                    quantize_f32_qmat_to_q8_0(data, &forget[2]),
                    quantize_f32_qmat_to_q8_0(data, &forget[3]),
                ];
                Some(InkLoopWeights {
                    msg_q,
                    down,
                    gain,
                    forget,
                    down_q8,
                    gain_q8,
                    forget_q8,
                })
            } else {
                None
            };

            let router = to_qmat_2d(tmap, &format!("{}ffn_gate_inp.weight", p), data.len())?;
            let router_f16 = convert_f32_qmat_to_f16(data, &router);
            let exp_probs_b = read_f32_opt(data, tmap, &format!("{}exp_probs_b.bias", p));
            let (gate_up_exps, n_exp, gu_rows, exp_gu_stride) =
                to_qmat_3d_moe(tmap, &format!("{}ffn_gate_up_exps.weight", p), data.len())?;
            let (down_exps, n_exp_d, _, exp_d_stride) =
                to_qmat_3d_moe(tmap, &format!("{}ffn_down_exps.weight", p), data.len())?;
            if n_exp != n_exp_d || gu_rows % 2 != 0 {
                return Err(format!("MoE shape mismatch on blk.{}", i));
            }
            let exp_ff = gu_rows / 2;
            let gu_scales = read_f32_opt(data, tmap, &format!("{}ffn_gate_up_exps.scale", p));
            let d_scales = read_f32_opt(data, tmap, &format!("{}ffn_down_exps.scale", p));

            layers.push(InkLayer {
                swa,
                n1,
                q_inp_n,
                k_inp_n,
                v_inp_n,
                n2,
                wq,
                wk,
                wv,
                wgate,
                wo,
                wrel,
                wsink,
                wk_conv_proj,
                wv_conv_proj,
                k_conv,
                v_conv,
                attn_post_conv,
                ffn_post_conv,
                q_clip,
                rel_bias,
                rel_clip,
                attn_res_q,
                ffn_res_q,
                loop_w,
                router,
                router_f16,
                exp_probs_b,
                gate_up_exps,
                exp_gu_stride,
                gu_scales,
                down_exps,
                exp_d_stride,
                d_scales,
                n_exp,
                exp_ff,
            });
        }

        Ok(Self {
            n_phys,
            n_passes,
            core_start,
            core_end,
            n_slots,
            dim,
            heads,
            kv_heads,
            hd,
            q_dim,
            kv_dim,
            vocab,
            vocab_unpad,
            ctx,
            eps,
            n_conv,
            swa_win,
            n_rel,
            rel_extent,
            block_size,
            qk_clip,
            rel_clip,
            log_scale_floor,
            log_scale_alpha,
            situ_beta,
            situ_linear_beta,
            exp_scale,
            logit_softcap,
            top_k,
            tok_norm,
            out_res_query,
            out_norm,
            emb,
            out_head,
            layers,
            mmap,
        })
    }

    #[inline]
    pub fn phys_layer_for_slot(&self, slot: usize) -> usize {
        if slot < self.n_phys {
            slot
        } else {
            let span = (self.core_end.saturating_sub(self.core_start)).max(1);
            self.core_start + ((slot - self.n_phys) % span)
        }
    }

    /// Loop-multiplicity-aware CUDA VRAM pinning:
    ///   Tier 1 (~1.27 GB): LM-Head (`output.weight`) + all 24 layers' Q/K/V/Gate/O Attention weights.
    ///   Tier 2 (priority = 3x-looped core layers `L6..L17` FIRST -> 75% of all MoE compute!):
    ///          pins all 12 core NVFP4 MoE layers (6.56 GB) + as many non-looped layers as fit in VRAM!
    pub fn pin_cuda(&self, cache: &mut CudaModelCache) -> (usize, usize) {
        let data = self.mmap.as_slice();
        let pin = |c: &mut CudaModelCache, m: &QMat| -> bool {
            if !cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols) {
                return false;
            }
            c.try_pin(m.off, m.slice(data))
        };

        // Tier 1 (~1.29 GB): LM-Head + Attention projections + tiny wrel/wsink/conv_proj (fuses into 1 GPU QKV batch!)
        // Keep router & loop_w on CPU to avoid 144 extra WDDM stream syncs/tok AND free 145 MB VRAM for +1 MoE layer!
        pin(cache, &self.out_head);
        for ly in &self.layers {
            pin(cache, &ly.wq);
            pin(cache, &ly.wk);
            pin(cache, &ly.wv);
            if let Some(ref wg) = ly.wgate {
                pin(cache, wg);
            }
            pin(cache, &ly.wo);
            pin(cache, &ly.wrel);
            pin(cache, &ly.wsink);
            if let Some(ref kc) = ly.wk_conv_proj {
                pin(cache, kc);
            }
            if let Some(ref vc) = ly.wv_conv_proj {
                pin(cache, vc);
            }
        }

        // Tier 2: Sort physical MoE layers by (visit_weight DESC, bytes ASC, idx ASC)
        // so 3x-looped core layers `core_start..core_end` ALWAYS win VRAM over 1x layers!
        // On Windows WDDM, leave 1024 MB safety headroom below the 80% VRAM budget (~3.5 GB below physical VRAM)
        // so desktop DWM + CUDA scratch never trigger 16 GB/s PCIe shared-VRAM eviction!
        #[cfg(windows)]
        let safe_limit = cache.budget_bytes.saturating_sub(1024 * 1_048_576);
        #[cfg(not(windows))]
        let safe_limit = cache.budget_bytes;

        let mut order: Vec<(usize, usize, usize)> = Vec::with_capacity(self.n_phys);
        for (li, ly) in self.layers.iter().enumerate() {
            let dt_ok = ((ly.gate_up_exps.dtype == 40 && ly.down_exps.dtype == 40)
                || (ly.gate_up_exps.dtype == 8 && ly.down_exps.dtype == 8))
                && cuda_gpu::dtype_cols_gpu_supported(ly.gate_up_exps.dtype, ly.gate_up_exps.cols)
                && cuda_gpu::dtype_cols_gpu_supported(ly.down_exps.dtype, ly.down_exps.cols);
            if !dt_ok {
                continue;
            }
            let visit = if self.n_passes >= 2 && li >= self.core_start && li < self.core_end {
                self.n_passes
            } else {
                1
            };
            let need = ly.gate_up_exps.nbytes.saturating_add(ly.down_exps.nbytes);
            order.push((li, visit, need));
        }
        order.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.0.cmp(&b.0)));

        let mut gpu_moe_phys = 0usize;
        let mut gpu_moe_slots = 0usize;
        for (li, visit, need) in order {
            if cache.used_bytes.saturating_add(need) <= safe_limit {
                let ly = &self.layers[li];
                let ok_gu = pin(cache, &ly.gate_up_exps);
                let ok_d = ok_gu && pin(cache, &ly.down_exps);
                if ok_d {
                    gpu_moe_phys += 1;
                    gpu_moe_slots += visit;
                } else if ok_gu {
                    cache.unpin(ly.gate_up_exps.off, ly.gate_up_exps.nbytes);
                }
            }
        }
        cache.rt.flush_uploads();
        (gpu_moe_phys, gpu_moe_slots)
    }

    #[inline]
    fn matvec_cpu(&self, mat: &QMat, x: &[f32], out: &mut [f32]) {
        let raw = mat.slice(self.mmap.as_slice());
        // Small projections (loop_ctrl <= 300K, wsink, conv_proj, router <= 300K) run 50x faster
        // single-threaded AVX2 without waking 13 sleeping thread-pool workers (~1 ms/barrier on Windows)!
        if mat.rows.saturating_mul(mat.cols) <= 400_000 {
            let act = simd_q8::prepare_act(mat.dtype, &x[..mat.cols]);
            let caps = simd::cpu_caps();
            simd_q8::matvec_prepared_serial(
                mat.dtype,
                raw,
                &act,
                mat.rows,
                mat.cols,
                &mut out[..mat.rows],
                caps.avx2_fma && caps.f16c,
            );
        } else {
            simd_q8::matvec_quant_q8_into(mat.dtype, raw, &x[..mat.cols], mat.rows, mat.cols, &mut out[..mat.rows]);
        }
    }

    #[inline]
    fn matvec_best(&self, cuda: Option<&CudaModelCache>, mat: &QMat, x: &[f32], out: &mut [f32]) {
        if let Some(cc) = cuda {
            if let Some(d_w) = cc.get(mat.off) {
                if cc.rt.matmul_resident(mat.dtype, d_w, &x[..mat.cols], 1, mat.rows, mat.cols, &mut out[..mat.rows]) {
                    return;
                }
            }
        }
        self.matvec_cpu(mat, x, out);
    }

    /// Execute one token forward pass (exact parity with `stepInkling2Async` in `src/engine.js`).
    /// When `want_logits == false` (intermediate prefill tokens), skips LM-head completely.
    /// Returns `Some(best_id)` when GPU argmax handled greedy decode directly!
    pub fn forward_one(
        &self,
        sess: &mut Inkling2Session,
        cuda: Option<&CudaModelCache>,
        loras: &[(Arc<LoraAdapter>, f32)],
        tok_id: usize,
        want_logits: bool,
        greedy_argmax: bool,
        logits_out: &mut [f32],
    ) -> Option<usize> {
        let d = self.dim;
        let h_cnt = self.heads;
        let h_kv = self.kv_heads;
        let hd = self.hd;
        let q_dim = self.q_dim;
        let kv_dim = self.kv_dim;
        let pos = sess.pos;
        let data = self.mmap.as_slice();

        // 1. Token embedding lookup + optional emb_norm
        let tid = tok_id.min(self.vocab.saturating_sub(1));
        simd_q8::dequant_row_ext(self.emb.dtype, self.emb.slice(data), tid, d, &mut sess.x[..d]);
        if let Some(ref tn) = self.tok_norm {
            simd::rms_norm_f32(&mut sess.cur[..d], &sess.x[..d], tn, self.eps);
        } else {
            sess.cur[..d].copy_from_slice(&sess.x[..d]);
        }

        let ratio = ((pos + 1) as f32 / self.log_scale_floor).max(1.0);
        let tau = 1.0 + self.log_scale_alpha * ratio.ln();
        let mut n_blocks = 0usize;

        // Helper closure-free layer execution via method
        let core_start = if self.n_passes >= 2 { self.core_start } else { self.n_phys };
        let core_end = if self.n_passes >= 2 { self.core_end } else { self.n_phys };

        for ip in 0..core_start {
            self.run_layer(sess, cuda, loras, ip, ip, false, pos, tau, &mut n_blocks);
        }
        if self.n_passes >= 2 && core_end > core_start {
            sess.prelude[..d].copy_from_slice(&sess.cur[..d]);
            let prelude_blocks = n_blocks;
            let mut n_bank = 0usize;
            for pass in 0..self.n_passes {
                if pass > 0 {
                    n_bank = 0;
                    for m in (prelude_blocks + 1)..n_blocks {
                        sess.bank_pool[n_bank][..d].copy_from_slice(&sess.block_pool[m][..d]);
                        n_bank += 1;
                    }
                    sess.bank_out[..d].copy_from_slice(&sess.cur[..d]);
                    sess.cur[..d].copy_from_slice(&sess.prelude[..d]);
                    n_blocks = prelude_blocks;
                }
                for ip in core_start..core_end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        self.n_phys + (pass - 1) * (core_end - core_start) + (ip - core_start)
                    };
                    if pass == 0 {
                        self.run_layer(sess, cuda, loras, slot, ip, false, pos, tau, &mut n_blocks);
                    } else {
                        if let Some(ref lw) = self.layers[ip].loop_w {
                            ink_mix_4(
                                &sess.bank_pool,
                                n_bank,
                                &sess.bank_out,
                                &lw.msg_q,
                                d,
                                &mut sess.norm_cur,
                                &mut sess.msg,
                            );
                        }
                        self.run_layer(sess, cuda, loras, slot, ip, true, pos, tau, &mut n_blocks);
                    }
                }
            }
            for ip in core_end..self.n_phys {
                self.run_layer(sess, cuda, loras, ip, ip, false, pos, tau, &mut n_blocks);
            }
        }

        sess.pos = pos + 1;
        if sess.prof_on {
            sess.prof_steps += 1;
        }
        if !want_logits {
            return None;
        }

        // Final AttnRes + output_norm
        if let Some(ref orq) = self.out_res_query {
            ink_mix_1(
                &sess.block_pool,
                n_blocks,
                &sess.cur,
                orq,
                d,
                &mut sess.norm_cur,
                &mut sess.tmp_d,
            );
            simd::rms_norm_f32(&mut sess.h[..d], &sess.tmp_d[..d], &self.out_norm, self.eps);
        } else {
            simd::rms_norm_f32(&mut sess.h[..d], &sess.cur[..d], &self.out_norm, self.eps);
        }

        let v_unpad = self.vocab_unpad;
        let t_hd0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        let has_lm_lora = loras.iter().any(|(a, s)| *s != 0.0 && a.has_target(-1, LoraProj::LmHead));
        // Fast exact GPU argmax (tanh softcap is strictly monotonic, so argmax(x) == argmax(softcap(x))!)
        if greedy_argmax && !has_lm_lora {
            if let Some(cc) = cuda {
                if let Some(d_head) = cc.get(self.out_head.off) {
                    if let Some((best_id, _)) = cc.rt.head_argmax_resident(
                        self.out_head.dtype,
                        d_head,
                        &sess.h[..d],
                        v_unpad,
                        d,
                    ) {
                        if let Some(t0) = t_hd0 {
                            sess.prof_head_us += t0.elapsed().as_micros() as u64;
                            sess.prof_toks += 1;
                            if sess.prof_toks % 16 == 0 {
                                let ns = sess.prof_steps.max(1) as f64 * 1000.0;
                                let nh = sess.prof_toks.max(1) as f64 * 1000.0;
                                eprintln!(
                                    "[INK PROF avg/step over {} steps ({} dec)] qkv={:.1}ms(fb={}) attn={:.1}ms(kv={:.1},gt={:.1}) wo={:.1}ms ctrl={:.1}ms gpu_moe={:.1}ms cpu_moe={:.1}ms head={:.1}ms",
                                    sess.prof_steps,
                                    sess.prof_toks,
                                    sess.prof_qkv_us as f64 / ns,
                                    sess.prof_qkv_fb,
                                    sess.prof_attn_us as f64 / ns,
                                    sess.prof_at_kv_us as f64 / ns,
                                    sess.prof_at_gate_us as f64 / ns,
                                    sess.prof_wo_us as f64 / ns,
                                    sess.prof_ctrl_us as f64 / ns,
                                    sess.prof_gmoe_us as f64 / ns,
                                    sess.prof_cmoe_us as f64 / ns,
                                    sess.prof_head_us as f64 / nh,
                                );
                            }
                        }
                        return Some(best_id);
                    }
                }
            }
        }

        self.matvec_best(cuda, &self.out_head, &sess.h[..d], &mut logits_out[..self.vocab]);
        if has_lm_lora {
            native_lora::apply_lora_stack(loras, -1, LoraProj::LmHead, &sess.h[..d], 1, &mut logits_out[..self.vocab], &mut sess.lora_tmp);
        }
        if self.logit_softcap > 0.0 {
            let cap = self.logit_softcap;
            let inv = 1.0 / cap;
            for v in &mut logits_out[..v_unpad] {
                if v.is_finite() {
                    *v = (*v * inv).tanh() * cap;
                }
            }
        }
        for v in &mut logits_out[v_unpad..self.vocab] {
            *v = -1e30;
        }
        let _ = (h_cnt, h_kv, hd, q_dim, kv_dim);
        None
    }

    fn run_layer(
        &self,
        sess: &mut Inkling2Session,
        cuda: Option<&CudaModelCache>,
        loras: &[(Arc<LoraAdapter>, f32)],
        slot: usize,
        ip: usize,
        has_msg: bool,
        pos: usize,
        tau: f32,
        n_blocks: &mut usize,
    ) {
        let ly = &self.layers[ip];
        let d = self.dim;
        let h_cnt = self.heads;
        let h_kv = self.kv_heads;
        let hd = self.hd;
        let q_dim = self.q_dim;
        let kv_dim = self.kv_dim;
        let is_swa = ly.swa;

        sess.inp_sa[..d].copy_from_slice(&sess.cur[..d]);
        if let Some(ref arq) = ly.attn_res_q {
            if is_swa {
                ink_mix_1(
                    &sess.block_pool,
                    *n_blocks,
                    &sess.cur,
                    arq,
                    d,
                    &mut sess.norm_cur,
                    &mut sess.in_q,
                );
                sess.in_k[..d].copy_from_slice(&sess.in_q[..d]);
                sess.in_v[..d].copy_from_slice(&sess.in_q[..d]);
            } else {
                ink_mix_3(
                    &sess.block_pool,
                    *n_blocks,
                    &sess.cur,
                    arq,
                    d,
                    &mut sess.norm_cur,
                    &mut sess.in_q,
                    &mut sess.in_k,
                    &mut sess.in_v,
                );
            }
        } else {
            sess.in_q[..d].copy_from_slice(&sess.cur[..d]);
            sess.in_k[..d].copy_from_slice(&sess.cur[..d]);
            sess.in_v[..d].copy_from_slice(&sess.cur[..d]);
        }

        let t_ct0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        if has_msg {
            if let Some(ref lw) = ly.loop_w {
                self.ctrl_apply_qkv(
                    cuda,
                    lw,
                    &sess.msg,
                    &mut sess.in_q,
                    &mut sess.in_k,
                    &mut sess.in_v,
                    &mut sess.ctrl_in3,
                    &mut sess.ctrl_lo3,
                    &mut sess.ctrl_gain3,
                    &mut sess.ctrl_forget3,
                );
            }
        }
        if let Some(t0) = t_ct0 {
            sess.prof_ctrl_us += t0.elapsed().as_micros() as u64;
        }

        if is_swa && has_msg {
            let n1 = ly.n1.as_ref().unwrap();
            simd::rms_norm_inplace_f32(&mut sess.in_q[..d], n1, self.eps);
            simd::rms_norm_inplace_f32(&mut sess.in_k[..d], n1, self.eps);
            simd::rms_norm_inplace_f32(&mut sess.in_v[..d], n1, self.eps);
        } else if is_swa {
            let n1 = ly.n1.as_ref().unwrap();
            simd::rms_norm_inplace_f32(&mut sess.in_q[..d], n1, self.eps);
            sess.in_k[..d].copy_from_slice(&sess.in_q[..d]);
            sess.in_v[..d].copy_from_slice(&sess.in_q[..d]);
        } else {
            if let Some(ref nq) = ly.q_inp_n {
                simd::rms_norm_inplace_f32(&mut sess.in_q[..d], nq, self.eps);
            }
            if let Some(ref nk) = ly.k_inp_n {
                simd::rms_norm_inplace_f32(&mut sess.in_k[..d], nk, self.eps);
            }
            if let Some(ref nv) = ly.v_inp_n {
                simd::rms_norm_inplace_f32(&mut sess.in_v[..d], nv, self.eps);
            }
        }

        // Batched GPU Q + K + V + AttnGate + Rel + Sink (+ DynConv) in ONE single CUDA submit + sync!
        let t_qkv0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        let mut qkv_done = false;
        let mut gate_done = false;
        let mut rel_done = false;
        let mut sink_done = false;
        let mut dyn_done = false;
        let r_dim = h_cnt * self.n_rel;
        let has_dyn = !is_swa && ly.wk_conv_proj.is_some() && ly.wv_conv_proj.is_some();
        let dyn_dim = h_kv * self.n_conv;
        if let Some(cc) = cuda {
            if let (Some(dq), Some(dk), Some(dv)) = (cc.get(ly.wq.off), cc.get(ly.wk.off), cc.get(ly.wv.off)) {
                let dgate = ly.wgate.as_ref().and_then(|wg| cc.get(wg.off).map(|p| (wg, p)));
                let drel = cc.get(ly.wrel.off);
                let dsink = cc.get(ly.wsink.off);
                let dkcp = if has_dyn { ly.wk_conv_proj.as_ref().and_then(|m| cc.get(m.off).map(|p| (m, p))) } else { None };
                let dvcp = if has_dyn { ly.wv_conv_proj.as_ref().and_then(|m| cc.get(m.off).map(|p| (m, p))) } else { None };
                if is_swa && !has_msg {
                    if let (Some((wg, dg)), Some(dr), Some(ds)) = (dgate, drel, dsink) {
                        let mut projs: [(u32, u64, usize, &mut [f32]); 6] = [
                            (ly.wq.dtype, dq, q_dim, &mut sess.q[..q_dim]),
                            (ly.wk.dtype, dk, kv_dim, &mut sess.k[..kv_dim]),
                            (ly.wv.dtype, dv, kv_dim, &mut sess.v[..kv_dim]),
                            (wg.dtype, dg, q_dim, &mut sess.ag[..q_dim]),
                            (ly.wrel.dtype, dr, r_dim, &mut sess.r[..r_dim]),
                            (ly.wsink.dtype, ds, h_cnt, &mut sess.sinks[..h_cnt]),
                        ];
                        if cc.rt.matvec_multi_resident(&sess.in_q[..d], d, &mut projs) {
                            qkv_done = true;
                            gate_done = true;
                            rel_done = true;
                            sink_done = true;
                        }
                    } else if let Some((wg, dg)) = dgate {
                        let mut projs: [(u32, u64, usize, &mut [f32]); 4] = [
                            (ly.wq.dtype, dq, q_dim, &mut sess.q[..q_dim]),
                            (ly.wk.dtype, dk, kv_dim, &mut sess.k[..kv_dim]),
                            (ly.wv.dtype, dv, kv_dim, &mut sess.v[..kv_dim]),
                            (wg.dtype, dg, q_dim, &mut sess.ag[..q_dim]),
                        ];
                        if cc.rt.matvec_multi_resident(&sess.in_q[..d], d, &mut projs) {
                            qkv_done = true;
                            gate_done = true;
                        }
                    }
                } else if let (Some((wg, dg)), Some(dr), Some(ds), Some((kcm, dkc)), Some((vcm, dvc))) = (dgate, drel, dsink, dkcp, dvcp) {
                    let mut projs: [(&[f32], u32, u64, usize, &mut [f32]); 8] = [
                        (&sess.in_q[..d], ly.wq.dtype, dq, q_dim, &mut sess.q[..q_dim]),
                        (&sess.in_k[..d], ly.wk.dtype, dk, kv_dim, &mut sess.k[..kv_dim]),
                        (&sess.in_v[..d], ly.wv.dtype, dv, kv_dim, &mut sess.v[..kv_dim]),
                        (&sess.in_q[..d], wg.dtype, dg, q_dim, &mut sess.ag[..q_dim]),
                        (&sess.in_q[..d], ly.wrel.dtype, dr, r_dim, &mut sess.r[..r_dim]),
                        (&sess.in_q[..d], ly.wsink.dtype, ds, h_cnt, &mut sess.sinks[..h_cnt]),
                        (&sess.in_k[..d], kcm.dtype, dkc, dyn_dim, &mut sess.dyn_k[..dyn_dim]),
                        (&sess.in_v[..d], vcm.dtype, dvc, dyn_dim, &mut sess.dyn_v[..dyn_dim]),
                    ];
                    if cc.rt.matvec_multi_x_resident(d, &mut projs) {
                        qkv_done = true;
                        gate_done = true;
                        rel_done = true;
                        sink_done = true;
                        dyn_done = true;
                    }
                } else if let (Some((wg, dg)), Some(dr), Some(ds)) = (dgate, drel, dsink) {
                    let mut projs: [(&[f32], u32, u64, usize, &mut [f32]); 6] = [
                        (&sess.in_q[..d], ly.wq.dtype, dq, q_dim, &mut sess.q[..q_dim]),
                        (&sess.in_k[..d], ly.wk.dtype, dk, kv_dim, &mut sess.k[..kv_dim]),
                        (&sess.in_v[..d], ly.wv.dtype, dv, kv_dim, &mut sess.v[..kv_dim]),
                        (&sess.in_q[..d], wg.dtype, dg, q_dim, &mut sess.ag[..q_dim]),
                        (&sess.in_q[..d], ly.wrel.dtype, dr, r_dim, &mut sess.r[..r_dim]),
                        (&sess.in_q[..d], ly.wsink.dtype, ds, h_cnt, &mut sess.sinks[..h_cnt]),
                    ];
                    if cc.rt.matvec_multi_x_resident(d, &mut projs) {
                        qkv_done = true;
                        gate_done = true;
                        rel_done = true;
                        sink_done = true;
                    }
                } else if let Some((wg, dg)) = dgate {
                    let mut projs: [(&[f32], u32, u64, usize, &mut [f32]); 4] = [
                        (&sess.in_q[..d], ly.wq.dtype, dq, q_dim, &mut sess.q[..q_dim]),
                        (&sess.in_k[..d], ly.wk.dtype, dk, kv_dim, &mut sess.k[..kv_dim]),
                        (&sess.in_v[..d], ly.wv.dtype, dv, kv_dim, &mut sess.v[..kv_dim]),
                        (&sess.in_q[..d], wg.dtype, dg, q_dim, &mut sess.ag[..q_dim]),
                    ];
                    if cc.rt.matvec_multi_x_resident(d, &mut projs) {
                        qkv_done = true;
                        gate_done = true;
                    }
                }
            }
        }
        if !qkv_done {
            sess.prof_qkv_fb += 1;
            self.matvec_best(cuda, &ly.wq, &sess.in_q[..d], &mut sess.q[..q_dim]);
            self.matvec_best(cuda, &ly.wk, &sess.in_k[..d], &mut sess.k[..kv_dim]);
            self.matvec_best(cuda, &ly.wv, &sess.in_v[..d], &mut sess.v[..kv_dim]);
        }
        if !loras.is_empty() {
            native_lora::apply_lora_stack(loras, ip as i32, LoraProj::Q, &sess.in_q[..d], 1, &mut sess.q[..q_dim], &mut sess.lora_tmp);
            native_lora::apply_lora_stack(loras, ip as i32, LoraProj::K, &sess.in_k[..d], 1, &mut sess.k[..kv_dim], &mut sess.lora_tmp);
            native_lora::apply_lora_stack(loras, ip as i32, LoraProj::V, &sess.in_v[..d], 1, &mut sess.v[..kv_dim], &mut sess.lora_tmp);
        }
        if let Some(t0) = t_qkv0 {
            sess.prof_qkv_us += t0.elapsed().as_micros() as u64;
        }
        let t_at0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };

        // Dynamic conv projections for Full-Attn layers (already GPU-fused above when pinned!)
        if has_dyn && !dyn_done {
            self.matvec_cpu(ly.wk_conv_proj.as_ref().unwrap(), &sess.in_k[..d], &mut sess.dyn_k);
            self.matvec_cpu(ly.wv_conv_proj.as_ref().unwrap(), &sess.in_v[..d], &mut sess.dyn_v);
        }

        let cs = &mut sess.conv_slots[slot];
        ink_convolve(
            &mut sess.k[..kv_dim],
            &ly.k_conv,
            if has_dyn { Some(&sess.dyn_k) } else { None },
            &mut cs.k,
            kv_dim,
            self.n_conv,
            h_kv,
        );
        ink_convolve(
            &mut sess.v[..kv_dim],
            &ly.v_conv,
            if has_dyn { Some(&sess.dyn_v) } else { None },
            &mut cs.v,
            kv_dim,
            self.n_conv,
            h_kv,
        );

        if !rel_done {
            self.matvec_cpu(&ly.wrel, &sess.in_q[..d], &mut sess.r);
        }
        ink_clip(&mut sess.q[..q_dim], ly.q_clip.as_deref(), h_cnt, hd, self.qk_clip);
        ink_clip(&mut sess.k[..kv_dim], None, h_kv, hd, self.qk_clip);
        rms_head_no_weight(&mut sess.v[..kv_dim], h_kv, hd, self.eps);
        ink_clip(&mut sess.r, ly.rel_clip.as_deref(), h_cnt, self.n_rel, self.rel_clip);
        if !is_swa && tau != 1.0 {
            for v in &mut sess.q[..q_dim] {
                *v *= tau;
            }
            for v in &mut sess.r[..h_cnt * self.n_rel] {
                *v *= tau;
            }
        }
        if !sink_done {
            self.matvec_cpu(&ly.wsink, &sess.in_q[..d], &mut sess.sinks);
        }

        // Write head-major KV (or compressed INK2LAT2 latent + CISA) & run GQA-fused RelBias+Sink Attention
        let t_kv0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        let n_extent = if is_swa { self.swa_win } else { self.rel_extent };
        let used_latent = if let Some(ref lb) = sess.latent_basis {
            if let Some(vi) = lb.compressed_visit_index_for_slot(slot) {
                if let Some(ref mut lcache) = sess.latent_caches[slot] {
                    let visit_basis = &lb.visits[vi];
                    let lat_row =
                        lcache.push_kv_latent(visit_basis, pos, &sess.k[..kv_dim], &sess.v[..kv_dim]);
                    if let Some(ref mut cisa) = sess.cisa_indices[slot] {
                        cisa.update_chunk_means(lat_row, pos);
                        cisa.attend_cisa_sparse(
                            lcache,
                            visit_basis,
                            pos,
                            &sess.q[..q_dim],
                            &sess.r,
                            &sess.sinks,
                            ly.rel_bias.as_deref(),
                            self.n_rel,
                            n_extent,
                            &mut sess.a[..q_dim],
                        );
                    } else {
                        lcache.attend_latent_gqa(
                            visit_basis,
                            pos,
                            &sess.q[..q_dim],
                            &sess.r,
                            &sess.sinks,
                            ly.rel_bias.as_deref(),
                            self.n_rel,
                            n_extent,
                            &mut sess.a[..q_dim],
                        );
                    }
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if !used_latent {
            let kv_slot = &mut sess.kv_slots[slot];
            kv_slot.write(pos, &sess.k[..kv_dim], &sess.v[..kv_dim]);
            ink_attn_parallel(
                kv_slot,
                pos,
                h_cnt,
                h_kv,
                hd,
                &sess.q[..q_dim],
                &sess.r,
                &sess.sinks,
                ly.rel_bias.as_deref(),
                self.n_rel,
                n_extent,
                if is_swa { self.swa_win } else { 0 },
                &mut sess.a[..q_dim],
            );
        }
        if let Some(t0) = t_kv0 {
            sess.prof_at_kv_us += t0.elapsed().as_micros() as u64;
        }

        let t_gt0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        if let Some(ref wg) = ly.wgate {
            if !gate_done {
                self.matvec_best(cuda, wg, &sess.in_q[..d], &mut sess.ag[..q_dim]);
            }
            ink_sigmoid_mul_inplace(&mut sess.a[..q_dim], &sess.ag[..q_dim]);
        }
        if let Some(t0) = t_gt0 {
            sess.prof_at_gate_us += t0.elapsed().as_micros() as u64;
        }

        // Attention output projection + post-conv + residual/block pool
        if let Some(t0) = t_at0 {
            sess.prof_attn_us += t0.elapsed().as_micros() as u64;
        }
        let t_wo0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        self.matvec_best(cuda, &ly.wo, &sess.a[..q_dim], &mut sess.cur[..d]);
        if !loras.is_empty() {
            native_lora::apply_lora_stack(loras, ip as i32, LoraProj::O, &sess.a[..q_dim], 1, &mut sess.cur[..d], &mut sess.lora_tmp);
        }
        if let Some(t0) = t_wo0 {
            sess.prof_wo_us += t0.elapsed().as_micros() as u64;
        }
        ink_convolve(&mut sess.cur[..d], &ly.attn_post_conv, None, &mut sess.conv_slots[slot].ap, d, self.n_conv, 0);

        if ip % self.block_size == 0 {
            ink_rms_no_w(&sess.inp_sa[..d], &mut sess.block_pool[*n_blocks][..d], 1e-6);
            *n_blocks += 1;
        } else {
            simd::add_inplace_f32(&mut sess.cur[..d], &sess.inp_sa[..d]);
        }

        // FFN AttnRes + optional loop controller + RMSNorm
        sess.ffn_inp[..d].copy_from_slice(&sess.cur[..d]);
        ink_mix_1(
            &sess.block_pool,
            *n_blocks,
            &sess.ffn_inp,
            &ly.ffn_res_q,
            d,
            &mut sess.norm_cur,
            &mut sess.cur,
        );
        let t_ct1 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        if has_msg {
            if let Some(ref lw) = ly.loop_w {
                self.ctrl_apply_1(
                    cuda,
                    lw,
                    3,
                    &sess.msg[3],
                    &mut sess.cur,
                    &mut sess.ctrl_in,
                    &mut sess.ctrl_lo,
                    &mut sess.ctrl_gain,
                    &mut sess.ctrl_forget,
                );
            }
        }
        if let Some(t0) = t_ct1 {
            sess.prof_ctrl_us += t0.elapsed().as_micros() as u64;
        }
        simd::rms_norm_f32(&mut sess.h[..d], &sess.cur[..d], &ly.n2, self.eps);

        // Sigmoid + exp_probs_b + exp_scale Top-K MoE Routing (L3-resident F16 AVX2+F16C, zero sync!)
        let n_exp = ly.n_exp;
        let k_cnt = self.top_k.min(n_exp).min(32);
        if let Some(ref rf16) = ly.router_f16 {
            let act = simd_q8::QuantAct::F32(&sess.h[..d]);
            let caps = simd::cpu_caps();
            simd_q8::matvec_prepared_serial(1, rf16, &act, n_exp, d, &mut sess.router_out[..n_exp], caps.avx2_fma && caps.f16c);
        } else {
            self.matvec_cpu(&ly.router, &sess.h[..d], &mut sess.router_out[..n_exp]);
        }

        let mut top_ids = [0u32; 32];
        let mut top_sel = [f32::NEG_INFINITY; 32];
        let mut top_prob = [0.0f32; 32];
        let mut filled = 0usize;
        let epb = ly.exp_probs_b.as_deref();
        for e in 0..n_exp {
            let p = 1.0f32 / (1.0f32 + (-sess.router_out[e]).exp());
            let s = if let Some(b) = epb { p + b[e] } else { p };
            if filled < k_cnt {
                let mut j = filled;
                filled += 1;
                while j > 0 && top_sel[j - 1] < s {
                    top_sel[j] = top_sel[j - 1];
                    top_ids[j] = top_ids[j - 1];
                    top_prob[j] = top_prob[j - 1];
                    j -= 1;
                }
                top_sel[j] = s;
                top_ids[j] = e as u32;
                top_prob[j] = p;
            } else if s > top_sel[k_cnt - 1] {
                let mut j = k_cnt - 1;
                while j > 0 && top_sel[j - 1] < s {
                    top_sel[j] = top_sel[j - 1];
                    top_ids[j] = top_ids[j - 1];
                    top_prob[j] = top_prob[j - 1];
                    j -= 1;
                }
                top_sel[j] = s;
                top_ids[j] = e as u32;
                top_prob[j] = p;
            }
        }
        let mut w_sum = 0.0f32;
        for k in 0..filled {
            w_sum += top_prob[k];
        }
        let w_mul = self.exp_scale / (w_sum + 1e-20);
        let mut wts = [0.0f32; 32];
        let mut g_sc = [1.0f32; 32];
        let mut d_sc = [1.0f32; 32];
        for k in 0..filled {
            wts[k] = top_prob[k] * w_mul;
            let eid = top_ids[k] as usize;
            if let Some(ref gs) = ly.gu_scales {
                g_sc[k] = gs[eid];
            }
            if let Some(ref ds) = ly.d_scales {
                d_sc[k] = ds[eid];
            }
        }

        // MoE Execution: 3-Kernel Fused GPU NVFP4/Q8_0 SiTU Burst OR 14T AVX2 CPU!
        let t_m0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        let mut moe_done = false;
        if let Some(cc) = cuda {
            if let (Some(d_wgu), Some(d_wd)) = (cc.get(ly.gate_up_exps.off), cc.get(ly.down_exps.off)) {
                if cc.rt.moe_situ_burst_resident(
                    &sess.h[..d],
                    d,
                    ly.exp_ff,
                    ly.gate_up_exps.dtype,
                    d_wgu,
                    ly.exp_gu_stride,
                    d_wd,
                    ly.exp_d_stride,
                    &top_ids[..filled],
                    &wts[..filled],
                    &g_sc[..filled],
                    &d_sc[..filled],
                    self.situ_beta,
                    self.situ_linear_beta,
                    &mut sess.ffn_out[..d],
                ) {
                    moe_done = true;
                    if let Some(t0) = t_m0 {
                        sess.prof_gmoe_us += t0.elapsed().as_micros() as u64;
                    }
                }
            }
        }
        if !moe_done {
            self.run_moe_cpu(
                ly,
                pos,
                &sess.h[..d],
                &top_ids[..filled],
                &wts[..filled],
                &g_sc[..filled],
                &d_sc[..filled],
                &mut sess.moe_mid_slab,
                &mut sess.moe_e_outs,
                &mut sess.ffn_out[..d],
            );
            if let Some(t0) = t_m0 {
                sess.prof_cmoe_us += t0.elapsed().as_micros() as u64;
            }
        }

        ink_convolve(&mut sess.ffn_out[..d], &ly.ffn_post_conv, None, &mut sess.conv_slots[slot].fp, d, self.n_conv, 0);
        for i in 0..d {
            sess.cur[i] = sess.ffn_inp[i] + sess.ffn_out[i];
        }
    }

    fn ctrl_apply_qkv(
        &self,
        _cuda: Option<&CudaModelCache>,
        lw: &InkLoopWeights,
        msg: &[Vec<f32>; 4],
        in_q: &mut [f32],
        in_k: &mut [f32],
        in_v: &mut [f32],
        ctrl_in3: &mut [Vec<f32>; 3],
        ctrl_lo3: &mut [Vec<f32>; 3],
        ctrl_gain3: &mut [Vec<f32>; 3],
        ctrl_forget3: &mut [Vec<f32>; 3],
    ) {
        let d = self.dim;
        let rank = lw.down[0].rows;
        let caps = simd::cpu_caps();
        let avx2 = caps.avx2_fma && caps.f16c;
        for (c, cur_v) in [in_q, in_k, in_v].into_iter().enumerate() {
            ink_rms_no_w(&cur_v[..d], &mut ctrl_in3[c][..d], 1e-6);
            ink_rms_no_w(&msg[c][..d], &mut ctrl_in3[c][d..2 * d], 1e-6);
            if let Some(ref dq8) = lw.down_q8[c] {
                let act = simd_q8::prepare_act(8, &ctrl_in3[c][..2 * d]);
                simd_q8::matvec_prepared_serial(8, dq8, &act, rank, 2 * d, &mut ctrl_lo3[c][..rank], avx2);
            } else {
                self.matvec_cpu(&lw.down[c], &ctrl_in3[c][..2 * d], &mut ctrl_lo3[c][..rank]);
            }
            if let (Some(ref gq8), Some(ref fq8)) = (&lw.gain_q8[c], &lw.forget_q8[c]) {
                let act_lo = simd_q8::prepare_act(8, &ctrl_lo3[c][..rank]);
                simd_q8::matvec_prepared_serial(8, gq8, &act_lo, d, rank, &mut ctrl_gain3[c][..d], avx2);
                simd_q8::matvec_prepared_serial(8, fq8, &act_lo, d, rank, &mut ctrl_forget3[c][..d], avx2);
            } else {
                self.matvec_cpu(&lw.gain[c], &ctrl_lo3[c][..rank], &mut ctrl_gain3[c][..d]);
                self.matvec_cpu(&lw.forget[c], &ctrl_lo3[c][..rank], &mut ctrl_forget3[c][..d]);
            }
            ink_ctrl_tanh_blend(&mut cur_v[..d], &msg[c][..d], &ctrl_gain3[c][..d], &ctrl_forget3[c][..d]);
        }
    }

    fn ctrl_apply_1(
        &self,
        _cuda: Option<&CudaModelCache>,
        lw: &InkLoopWeights,
        c: usize,
        msg_vec: &[f32],
        cur_vec: &mut [f32],
        ctrl_in: &mut [f32],
        ctrl_lo: &mut [f32],
        ctrl_gain: &mut [f32],
        ctrl_forget: &mut [f32],
    ) {
        let d = self.dim;
        let rank = lw.down[c].rows;
        let caps = simd::cpu_caps();
        let avx2 = caps.avx2_fma && caps.f16c;
        ink_rms_no_w(&cur_vec[..d], &mut ctrl_in[..d], 1e-6);
        ink_rms_no_w(&msg_vec[..d], &mut ctrl_in[d..2 * d], 1e-6);
        if let Some(ref dq8) = lw.down_q8[c] {
            let act = simd_q8::prepare_act(8, &ctrl_in[..2 * d]);
            simd_q8::matvec_prepared_serial(8, dq8, &act, rank, 2 * d, &mut ctrl_lo[..rank], avx2);
        } else {
            self.matvec_cpu(&lw.down[c], &ctrl_in[..2 * d], &mut ctrl_lo[..rank]);
        }
        if let (Some(ref gq8), Some(ref fq8)) = (&lw.gain_q8[c], &lw.forget_q8[c]) {
            let act_lo = simd_q8::prepare_act(8, &ctrl_lo[..rank]);
            simd_q8::matvec_prepared_serial(8, gq8, &act_lo, d, rank, &mut ctrl_gain[..d], avx2);
            simd_q8::matvec_prepared_serial(8, fq8, &act_lo, d, rank, &mut ctrl_forget[..d], avx2);
        } else {
            self.matvec_cpu(&lw.gain[c], &ctrl_lo[..rank], &mut ctrl_gain[..d]);
            self.matvec_cpu(&lw.forget[c], &ctrl_lo[..rank], &mut ctrl_forget[..d]);
        }
        ink_ctrl_tanh_blend(&mut cur_vec[..d], &msg_vec[..d], &ctrl_gain[..d], &ctrl_forget[..d]);
    }

    fn run_moe_cpu(
        &self,
        ly: &InkLayer,
        pos: usize,
        h: &[f32],
        top_ids: &[u32],
        wts: &[f32],
        g_sc: &[f32],
        d_sc: &[f32],
        mid_slab: &mut [f32],
        e_outs: &mut [f32],
        out: &mut [f32],
    ) {
        let k_cnt = top_ids.len();
        let d = self.dim;
        let ff = ly.exp_ff;
        let data = self.mmap.as_slice();
        let caps = simd::cpu_caps();
        let avx2 = caps.avx2_fma && caps.f16c;

        // Prefetch down_exps pages only on initial cold positions (avoids 11 Windows syscalls/tok on warm RAM)
        if pos < 2 {
            let mut pref = [(0usize, 0usize); 16];
            let np = k_cnt.min(16);
            for k in 0..np {
                let eid = top_ids[k] as usize;
                pref[k] = (ly.down_exps.off + eid * ly.exp_d_stride, ly.exp_d_stride);
            }
            self.mmap.prefetch_ranges(&pref[..np]);
        }

        // FUSED 14-thread Gate+Up (2-row AVX2 activation reuse!) + Parallel AVX2 SiTU activation directly into mid_slab!
        let act_in = simd_q8::prepare_act(ly.gate_up_exps.dtype, &h[..d]);
        let gu_rb = simd_q8::row_byte_size(ly.gate_up_exps.dtype, d).unwrap_or(0);
        let mid_ptr = mid_slab.as_mut_ptr() as usize;
        let beta = self.situ_beta;
        let inv_beta = if beta > 0.0 { 1.0 / beta } else { 0.0 };
        let lb = self.situ_linear_beta;
        let inv_lb = if lb > 0.0 { 1.0 / lb } else { 0.0 };
        let total_ff = k_cnt * ff;
        simd::parallel_rows(total_ff, |g0, g1| {
            let mut gv_buf = [0.0f32; 64];
            let mut uv_buf = [0.0f32; 64];
            let mut cur = g0;
            while cur < g1 {
                let ki = cur / ff;
                let j0 = cur % ff;
                let j1 = (j0 + (g1 - cur)).min(ff);
                let eid = top_ids[ki] as usize;
                let base = ly.gate_up_exps.off + eid * ly.exp_gu_stride;
                let raw = &data[base..base + ly.exp_gu_stride];
                let sc = g_sc[ki];
                let mut jb = j0;
                while jb < j1 {
                    let n = (j1 - jb).min(64);
                    for k in 0..n {
                        let j = jb + k;
                        let g_row = &raw[j * gu_rb..(j + 1) * gu_rb];
                        let u_row = &raw[(ff + j) * gu_rb..(ff + j + 1) * gu_rb];
                        let (gr, ur) = simd_q8::dot_pair_prepared(ly.gate_up_exps.dtype, g_row, u_row, &act_in, d, avx2);
                        gv_buf[k] = gr * sc;
                        uv_buf[k] = ur * sc;
                    }
                    let dst_sl = unsafe { std::slice::from_raw_parts_mut((mid_ptr as *mut f32).add(ki * ff + jb), n) };
                    ink_situ_vec(&gv_buf[..n], &uv_buf[..n], beta, inv_beta, lb, inv_lb, dst_sl);
                    jb += n;
                }
                cur += j1 - j0;
            }
        });

        let mid_acts: Vec<simd_q8::QuantAct<'_>> = (0..k_cnt)
            .map(|ki| simd_q8::prepare_act(ly.down_exps.dtype, &mid_slab[ki * ff..(ki + 1) * ff]))
            .collect();
        let d_rb = simd_q8::row_byte_size(ly.down_exps.dtype, ff).unwrap_or(0);
        let e_ptr = e_outs.as_mut_ptr() as usize;
        let total_d = k_cnt * d;
        simd::parallel_rows(total_d, |g0, g1| {
            let mut cur = g0;
            while cur < g1 {
                let ki = cur / d;
                let r0 = cur % d;
                let r1 = (r0 + (g1 - cur)).min(d);
                let eid = top_ids[ki] as usize;
                let raw = &data[ly.down_exps.off + eid * ly.exp_d_stride
                    ..ly.down_exps.off + (eid + 1) * ly.exp_d_stride];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((e_ptr as *mut f32).add(ki * d + r0), r1 - r0)
                };
                simd_q8::matvec_prepared_serial(
                    ly.down_exps.dtype,
                    &raw[r0 * d_rb..r1 * d_rb],
                    &mid_acts[ki],
                    r1 - r0,
                    ff,
                    dst,
                    avx2,
                );
                cur += r1 - r0;
            }
        });

        out[..d].fill(0.0);
        for ki in 0..k_cnt {
            simd::axpy_f32(&mut out[..d], &e_outs[ki * d..(ki + 1) * d], wts[ki] * d_sc[ki]);
        }
    }
}

/// Quantize an F32 `QMat` (`cols % 32 == 0`) to compact 34B/32-el Q8_0 in RAM (3.76x smaller -> L3-resident!).
fn quantize_f32_qmat_to_q8_0(data: &[u8], m: &QMat) -> Option<Vec<u8>> {
    if m.dtype != 0 || m.cols == 0 || m.cols % 32 != 0 || m.rows == 0 {
        return None;
    }
    let raw = m.slice(data);
    let nb = m.cols / 32;
    let rb = nb * 34;
    let mut out = vec![0u8; m.rows * rb];
    let out_ptr = out.as_mut_ptr() as usize;
    let cols = m.cols;
    simd::parallel_rows(m.rows, |r0, r1| {
        for r in r0..r1 {
            let src_b = r * cols * 4;
            let dst_b = r * rb;
            for b in 0..nb {
                let mut vals = [0.0f32; 32];
                let mut amax = 0.0f32;
                let off = src_b + b * 128;
                for j in 0..32 {
                    let p = off + j * 4;
                    let v = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
                    vals[j] = v;
                    let a = v.abs();
                    if a > amax {
                        amax = a;
                    }
                }
                let valid = amax > 1e-30 && amax.is_finite();
                let d = if valid { amax / 127.0 } else { 0.0 };
                let id = if valid { 127.0 / amax } else { 0.0 };
                let d16 = simd::f32_to_f16(d).to_le_bytes();
                unsafe {
                    let dp = (out_ptr as *mut u8).add(dst_b + b * 34);
                    *dp = d16[0];
                    *dp.add(1) = d16[1];
                    for j in 0..32 {
                        let q = (vals[j] * id).round().clamp(-127.0, 127.0) as i32 as i8;
                        *dp.add(2 + j) = q as u8;
                    }
                }
            }
        }
    });
    Some(out)
}

/// Convert an F32 `QMat` to compact F16 in RAM (2x smaller, <1e-4 precision, AVX2+F16C hardware decode!).
fn convert_f32_qmat_to_f16(data: &[u8], m: &QMat) -> Option<Vec<u8>> {
    if m.dtype != 0 || m.cols == 0 || m.rows == 0 {
        return None;
    }
    let raw = m.slice(data);
    let n = m.rows * m.cols;
    let mut out = vec![0u8; n * 2];
    for i in 0..n {
        let p = i * 4;
        let v = f32::from_le_bytes([raw[p], raw[p + 1], raw[p + 2], raw[p + 3]]);
        let h = simd::f32_to_f16(v).to_le_bytes();
        out[i * 2] = h[0];
        out[i * 2 + 1] = h[1];
    }
    Some(out)
}

#[inline]
fn ink_rms_no_w(src: &[f32], dst: &mut [f32], eps: f32) {
    let n = src.len();
    let s = simd::dot_f32(src, src);
    let r = 1.0 / (s / (n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = src[i] * r;
    }
}

fn ink_mix_core(
    blocks: &[Vec<f32>],
    n_blocks: usize,
    _cur: &[f32],
    query: &[f32],
    q_idx: usize,
    d: usize,
    norm_cur: &[f32],
    out: &mut [f32],
) {
    let m = n_blocks + 1;
    let inv_sqrt_d = 1.0 / (d as f32).sqrt();
    let q_slice = &query[q_idx * d..(q_idx + 1) * d];
    let mut sc_stack = [0.0f32; 64];
    let mut sc_heap: Vec<f32> = if m > 64 { vec![0.0f32; m] } else { Vec::new() };
    let sc: &mut [f32] = if m > 64 { &mut sc_heap[..m] } else { &mut sc_stack[..m] };
    let mut mx = f32::NEG_INFINITY;
    for k in 0..m {
        let nm = if k < n_blocks { &blocks[k][..d] } else { &norm_cur[..d] };
        let v = simd::dot_f32(nm, q_slice) * inv_sqrt_d;
        sc[k] = v;
        if v > mx {
            mx = v;
        }
    }
    let mut z = 0.0f32;
    for k in 0..m {
        let e = (sc[k] - mx).exp();
        sc[k] = e;
        z += e;
    }
    let inv_z = if z > 0.0 { 1.0 / z } else { 1.0 };
    out[..d].fill(0.0);
    for k in 0..m {
        let w = sc[k] * inv_z;
        let nm = if k < n_blocks { &blocks[k][..d] } else { &norm_cur[..d] };
        simd::axpy_f32(&mut out[..d], nm, w);
    }
}

fn ink_mix_1(
    blocks: &[Vec<f32>],
    n_blocks: usize,
    cur: &[f32],
    query: &[f32],
    d: usize,
    norm_cur: &mut [f32],
    out0: &mut [f32],
) {
    ink_rms_no_w(&cur[..d], &mut norm_cur[..d], 1e-6);
    ink_mix_core(blocks, n_blocks, cur, query, 0, d, norm_cur, out0);
}

fn ink_mix_3(
    blocks: &[Vec<f32>],
    n_blocks: usize,
    cur: &[f32],
    query: &[f32],
    d: usize,
    norm_cur: &mut [f32],
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
) {
    ink_rms_no_w(&cur[..d], &mut norm_cur[..d], 1e-6);
    ink_mix_core(blocks, n_blocks, cur, query, 0, d, norm_cur, out0);
    ink_mix_core(blocks, n_blocks, cur, query, 1, d, norm_cur, out1);
    ink_mix_core(blocks, n_blocks, cur, query, 2, d, norm_cur, out2);
}

fn ink_mix_4(
    blocks: &[Vec<f32>],
    n_blocks: usize,
    cur: &[f32],
    query: &[f32],
    d: usize,
    norm_cur: &mut [f32],
    outs: &mut [Vec<f32>; 4],
) {
    ink_rms_no_w(&cur[..d], &mut norm_cur[..d], 1e-6);
    for q in 0..4 {
        ink_mix_core(blocks, n_blocks, cur, query, q, d, norm_cur, &mut outs[q]);
    }
}

fn ink_convolve(
    cur: &mut [f32],
    weight: &[f32],
    dynamic: Option<&[f32]>,
    hist: &mut [f32],
    n_ch: usize,
    n_conv: usize,
    n_heads: usize,
) {
    let c_lag = n_conv.saturating_sub(1);
    let scale = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let hd = if dynamic.is_some() && n_heads > 0 { n_ch / n_heads } else { 0 };
    for ch in 0..n_ch {
        let x_cur = cur[ch];
        let hb = ch * c_lag;
        let wb = ch * n_conv;
        let mut s = x_cur * weight[wb + c_lag];
        for k in 0..c_lag {
            s += hist[hb + k] * weight[wb + k];
        }
        if let Some(dyn_w) = dynamic {
            let db = (ch / hd) * n_conv;
            s += x_cur * dyn_w[db];
            for lag in 1..n_conv {
                s += hist[hb + c_lag - lag] * dyn_w[db + lag];
            }
        }
        for k in 0..c_lag.saturating_sub(1) {
            hist[hb + k] = hist[hb + k + 1];
        }
        if c_lag > 0 {
            hist[hb + c_lag - 1] = x_cur;
        }
        cur[ch] = (x_cur + s) * scale;
    }
}

fn ink_clip(vec: &mut [f32], scale: Option<&[f32]>, n_h: usize, dim: usize, thresh: f32) {
    for h in 0..n_h {
        let b = h * dim;
        let sl = &mut vec[b..b + dim];
        if let Some(sc) = scale {
            for j in 0..dim {
                sl[j] *= sc[b + j];
            }
        }
        let nrm = simd::dot_f32(sl, sl).sqrt();
        if nrm > thresh {
            let s = thresh / nrm;
            for v in sl {
                *v *= s;
            }
        }
    }
}

fn rms_head_no_weight(vec: &mut [f32], n_h: usize, hd: usize, eps: f32) {
    for h in 0..n_h {
        let b = h * hd;
        let sl = &mut vec[b..b + hd];
        let s = simd::dot_f32(sl, sl);
        let r = 1.0 / (s / (hd as f32) + eps).sqrt();
        for v in sl {
            *v *= r;
        }
    }
}

fn ink_attn_parallel(
    kv: &KvSlot,
    pos: usize,
    h_cnt: usize,
    h_kv: usize,
    hd: usize,
    q: &[f32],
    r: &[f32],
    sinks: &[f32],
    rel_bias: Option<&[f32]>,
    n_rel: usize,
    n_extent: usize,
    swa_win: usize,
    a_out: &mut [f32],
) {
    let g_ratio = (h_cnt / h_kv.max(1)).max(1);
    let sc1 = 1.0 / (hd as f32).sqrt();
    let t0 = if swa_win > 0 && pos >= swa_win {
        pos - swa_win + 1
    } else {
        0
    };
    let len = pos - t0 + 1;
    let a_ptr = a_out.as_mut_ptr() as usize;
    let cap_hd = kv.cap * hd;

    // GQA-fused head-major KV loop: streams each KV head contiguously (512 B stride, ZERO 4KB aliasing)
    // and reuses every K[kh, t] / V[kh, t] across all `g_ratio` query heads in L1 cache!
    let run_kv_heads = |kh0: usize, kh1: usize| {
        let mut sc_stack = [0.0f32; 8 * 512];
        let mut sc_heap: Vec<f32> = if len > 512 || g_ratio > 8 {
            vec![0.0f32; g_ratio * len]
        } else {
            Vec::new()
        };
        let sc_all: &mut [f32] = if !sc_heap.is_empty() {
            &mut sc_heap[..g_ratio * len]
        } else {
            &mut sc_stack[..g_ratio * len]
        };
        let mut mx_stack = [0.0f32; 16];
        let mut inv_z_stack = [0.0f32; 16];
        let mut mx_heap: Vec<f32> = if g_ratio > 16 { vec![0.0f32; g_ratio] } else { Vec::new() };
        let mut inv_z_heap: Vec<f32> = if g_ratio > 16 { vec![0.0f32; g_ratio] } else { Vec::new() };
        let mx: &mut [f32] = if g_ratio > 16 { &mut mx_heap[..g_ratio] } else { &mut mx_stack[..g_ratio] };
        let inv_z: &mut [f32] = if g_ratio > 16 { &mut inv_z_heap[..g_ratio] } else { &mut inv_z_stack[..g_ratio] };

        for kh in kh0..kh1 {
            let k_base = kh * cap_hd;
            let h_start = kh * g_ratio;
            for g in 0..g_ratio {
                mx[g] = sinks[h_start + g];
            }
            for idx in 0..len {
                let t = t0 + idx;
                let slot_t = if kv.is_swa { t % kv.cap } else { t };
                let ko = k_base + slot_t * hd;
                let k_sl = &kv.k[ko..ko + hd];
                let dist = pos - t;
                let rel_sl = if dist < n_extent {
                    rel_bias.map(|rb| &rb[dist * n_rel..dist * n_rel + n_rel])
                } else {
                    None
                };
                for g in 0..g_ratio {
                    let hh = h_start + g;
                    let q_sl = &q[hh * hd..(hh + 1) * hd];
                    let mut d = simd::dot_f32(q_sl, k_sl) * sc1;
                    if let Some(rbs) = rel_sl {
                        let r_sl = &r[hh * n_rel..(hh + 1) * n_rel];
                        let mut rd = 0.0f32;
                        for j in 0..n_rel {
                            rd += rbs[j] * r_sl[j];
                        }
                        d += rd;
                    }
                    sc_all[g * len + idx] = d;
                    if d > mx[g] {
                        mx[g] = d;
                    }
                }
            }
            for g in 0..g_ratio {
                let hh = h_start + g;
                let m = mx[g];
                let s_sl = &mut sc_all[g * len..(g + 1) * len];
                let z = (sinks[hh] - m).exp() + ink_exp_sub_sum_inplace(s_sl, m);
                inv_z[g] = 1.0 / z;
                let a_sl = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(hh * hd), hd) };
                a_sl.fill(0.0);
            }
            for idx in 0..len {
                let t = t0 + idx;
                let slot_t = if kv.is_swa { t % kv.cap } else { t };
                let vo = k_base + slot_t * hd;
                let v_sl = &kv.v[vo..vo + hd];
                for g in 0..g_ratio {
                    let hh = h_start + g;
                    let w = sc_all[g * len + idx] * inv_z[g];
                    let a_sl = unsafe { std::slice::from_raw_parts_mut((a_ptr as *mut f32).add(hh * hd), hd) };
                    simd::axpy_f32(a_sl, v_sl, w);
                }
            }
        }
    };

    if len < 512 {
        run_kv_heads(0, h_kv);
    } else {
        simd::parallel_rows(h_kv, run_kv_heads);
    }
}

// ============================================================================
// 1-ULP AVX2+FMA Vectorized exp / sigmoid / tanh / SiTU (30x faster than scalar msvcrt!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn exp_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let x_clamped = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(88.3762626647949)), _mm256_set1_ps(-87.3365447505531));
    let log2e = _mm256_set1_ps(1.4426950408889634);
    let kf = _mm256_round_ps(_mm256_mul_ps(x_clamped, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // Cody-Waite split of ln(2) -> |r| <= 0.3466
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693145751953125), x_clamped);
    let r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(1.428606765330187e-6), r);
    // Degree-6 Horner polynomial (max rel error ~1.2e-7, full IEEE-754 f32 precision)
    let mut p = _mm256_set1_ps(1.38888889e-3);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.33333333e-3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.16666667e-2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.66666667e-1));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0));
    let ki = _mm256_cvtps_epi32(kf);
    let pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    _mm256_mul_ps(p, pow2k)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn tanh_ps_avx2(x: std::arch::x86_64::__m256) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_set1_ps(-0.0);
    let sign = _mm256_and_ps(x, sign_mask);
    let ax = _mm256_andnot_ps(sign_mask, x);
    let e = exp_ps_avx2(_mm256_mul_ps(ax, _mm256_set1_ps(-2.0)));
    let one = _mm256_set1_ps(1.0);
    let t = _mm256_div_ps(_mm256_sub_ps(one, e), _mm256_add_ps(one, e));
    _mm256_or_ps(t, sign)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ink_sigmoid_mul_inplace_avx2(a: &mut [f32], ag: &[f32]) {
    use std::arch::x86_64::*;
    let n = a.len().min(ag.len());
    let ap = a.as_mut_ptr();
    let gp = ag.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let neg0 = _mm256_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let va = _mm256_loadu_ps(ap.add(i));
        let vg = _mm256_loadu_ps(gp.add(i));
        let e = exp_ps_avx2(_mm256_xor_ps(vg, neg0));
        let res = _mm256_div_ps(va, _mm256_add_ps(one, e));
        _mm256_storeu_ps(ap.add(i), res);
        i += 8;
    }
    while i < n {
        *ap.add(i) /= 1.0 + (-*gp.add(i)).exp();
        i += 1;
    }
}

#[inline]
fn ink_sigmoid_mul_inplace(a: &mut [f32], ag: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && a.len() >= 8 {
        unsafe { ink_sigmoid_mul_inplace_avx2(a, ag); }
        return;
    }
    let n = a.len().min(ag.len());
    for i in 0..n {
        a[i] /= 1.0 + (-ag[i]).exp();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ink_ctrl_tanh_blend_avx2(cur: &mut [f32], msg: &[f32], gain: &[f32], forget: &[f32]) {
    use std::arch::x86_64::*;
    let n = cur.len().min(msg.len()).min(gain.len()).min(forget.len());
    let cp = cur.as_mut_ptr();
    let mp = msg.as_ptr();
    let gp = gain.as_ptr();
    let fp = forget.as_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let vc = _mm256_loadu_ps(cp.add(i));
        let vm = _mm256_loadu_ps(mp.add(i));
        let tg = tanh_ps_avx2(_mm256_loadu_ps(gp.add(i)));
        let tf = tanh_ps_avx2(_mm256_loadu_ps(fp.add(i)));
        let out = _mm256_fmadd_ps(tg, vm, _mm256_fnmadd_ps(tf, vc, vc));
        _mm256_storeu_ps(cp.add(i), out);
        i += 8;
    }
    while i < n {
        let g = (*gp.add(i)).tanh();
        let f = (*fp.add(i)).tanh();
        let c = *cp.add(i);
        *cp.add(i) = c - f * c + g * *mp.add(i);
        i += 1;
    }
}

#[inline]
fn ink_ctrl_tanh_blend(cur: &mut [f32], msg: &[f32], gain: &[f32], forget: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && cur.len() >= 8 {
        unsafe { ink_ctrl_tanh_blend_avx2(cur, msg, gain, forget); }
        return;
    }
    let n = cur.len().min(msg.len()).min(gain.len()).min(forget.len());
    for i in 0..n {
        let g = gain[i].tanh();
        let f = forget[i].tanh();
        cur[i] = cur[i] - f * cur[i] + g * msg[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ink_situ_vec_avx2(gv: &[f32], uv: &[f32], beta: f32, inv_beta: f32, lb: f32, inv_lb: f32, out: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = gv.len().min(uv.len()).min(out.len());
    let gp = gv.as_ptr();
    let up = uv.as_ptr();
    let op = out.as_mut_ptr();
    let vb = _mm256_set1_ps(beta);
    let vib = _mm256_set1_ps(inv_beta);
    let vlb = _mm256_set1_ps(lb);
    let vilb = _mm256_set1_ps(inv_lb);
    let one = _mm256_set1_ps(1.0);
    let neg0 = _mm256_set1_ps(-0.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let vg = _mm256_loadu_ps(gp.add(i));
        let vu = _mm256_loadu_ps(up.add(i));
        let tg = tanh_ps_avx2(_mm256_mul_ps(vg, vib));
        let sg = _mm256_add_ps(one, exp_ps_avx2(_mm256_xor_ps(vg, neg0)));
        let act = _mm256_div_ps(_mm256_mul_ps(vb, tg), sg);
        let u_act = if lb > 0.0 {
            _mm256_mul_ps(vlb, tanh_ps_avx2(_mm256_mul_ps(vu, vilb)))
        } else {
            vu
        };
        _mm256_storeu_ps(op.add(i), _mm256_mul_ps(act, u_act));
        i += 8;
    }
    while i < n {
        let g = *gp.add(i);
        let u = *up.add(i);
        let act = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
        let u_act = if lb > 0.0 { lb * (u * inv_lb).tanh() } else { u };
        *op.add(i) = act * u_act;
        i += 1;
    }
}

#[inline]
fn ink_situ_vec(gv: &[f32], uv: &[f32], beta: f32, inv_beta: f32, lb: f32, inv_lb: f32, out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && gv.len() >= 8 {
        unsafe { ink_situ_vec_avx2(gv, uv, beta, inv_beta, lb, inv_lb, out); }
        return;
    }
    let n = gv.len().min(uv.len()).min(out.len());
    for i in 0..n {
        let g = gv[i];
        let u = uv[i];
        let act = beta * (g * inv_beta).tanh() / (1.0 + (-g).exp());
        let u_act = if lb > 0.0 { lb * (u * inv_lb).tanh() } else { u };
        out[i] = act * u_act;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn ink_exp_sub_sum_inplace_avx2(s: &mut [f32], mx: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = s.len();
    let sp = s.as_mut_ptr();
    let vm = _mm256_set1_ps(mx);
    let mut acc = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let v = _mm256_sub_ps(_mm256_loadu_ps(sp.add(i)), vm);
        let e = exp_ps_avx2(v);
        _mm256_storeu_ps(sp.add(i), e);
        acc = _mm256_add_ps(acc, e);
        i += 8;
    }
    let hi = _mm256_extractf128_ps(acc, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(acc), hi);
    let shuf = _mm_movehdup_ps(s128);
    let s2 = _mm_add_ps(s128, shuf);
    let mut z = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
    while i < n {
        let e = (*sp.add(i) - mx).exp();
        *sp.add(i) = e;
        z += e;
        i += 1;
    }
    z
}

#[inline]
fn ink_exp_sub_sum_inplace(s: &mut [f32], mx: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && s.len() >= 8 {
        return unsafe { ink_exp_sub_sum_inplace_avx2(s, mx) };
    }
    let mut z = 0.0f32;
    for v in s.iter_mut() {
        let e = (*v - mx).exp();
        *v = e;
        z += e;
    }
    z
}

// ============================================================================
// Betelgeuse Upgrades:
//   1. INK2LAT2 Training-Free Joint KV Latent Attention (F32 / FP8 E4M3 / INT8)
//   2. CISA 64-Token Sub-Block Hierarchical Sparse Decode (Exact LSE Rerank & Logit Reuse)
//   3. Ink2RoutingConveyor (I2O2 INT8 ResMLP + Online Prelude->Coda EMA + 64-bit Route Grouping)
// ============================================================================

/// Magic header for Betelgeuse `INK2LAT2` training-free joint KV latent basis files (`"INK2LAT2"`).
#[allow(dead_code)]
pub const INK2LAT2_MAGIC: u64 = 0x3254414C324B4E49u64;

/// The 8 global full-attention virtual visits in Inkling-2-Loop (`{5, 11, 17, 29, 35, 41, 47, 23}`).
#[allow(dead_code)]
pub const INK2_GLOBAL_VISITS: [usize; 8] = [5, 11, 17, 29, 35, 41, 47, 23];

/// Default visit compression bitmask (`0x3f`): compresses the first 6 global visits and leaves
/// sensitive late visits 47 & 23 native dense for 5/5 262K needle retrieval.
#[allow(dead_code)]
pub const INK2_DEFAULT_VISIT_MASK: u8 = 0x3f;

/// Group size for per-group FP8 E4M3 / INT8 latent vector quantization.
pub const LATENT_GROUP_SIZE: usize = 64;

/// CISA coarse chunk size in tokens.
pub const CISA_BLK: usize = 64;

/// CISA sub-block size in tokens (`CISA_BLK / CISA_SUB == 4` sub-block means per chunk).
pub const CISA_SUB: usize = 16;

/// Number of sub-blocks per CISA chunk.
pub const CISA_SUBS_PER_BLK: usize = CISA_BLK / CISA_SUB;

/// Default local dense window for CISA sparse decode.
#[allow(dead_code)]
pub const CISA_DEFAULT_WIN: usize = 1024;

/// Default number of top older chunks selected by CISA (in addition to anchor chunk `0`).
#[allow(dead_code)]
pub const CISA_DEFAULT_TOPK: usize = 32;

/// Magic header for optional `I2O2` INT8 ResMLP expert-routing sidecar predictors (`"I2O2"`).
#[allow(dead_code)]
pub const I2O2_MAGIC: u32 = 0x324F3249u32;

/// Maximum routes (`T * K <= 256`, e.g. `T = 32` at `K = 8`) packed into a 256-bit multi-token verify batch.
#[allow(dead_code)]
pub const MAX_VERIFY_ROUTES: usize = 256;

const INK2LAT2_MAX_FILE_BYTES: u64 = 512 * 1024 * 1024;
const I2O2_MAX_FILE_BYTES: u64 = 256 * 1024 * 1024;

/// Storage precision for `Ink2LatentCache`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LatentFmt {
    F32,
    Fp8E4M3,
    Int8,
}

/// Branchless OCP FP8 E4M3fn -> FP16 bit unpack (`val_f16 * 256.0 == val_fp8` for all 254 finite bytes,
/// both normal and subnormal!).
#[allow(dead_code)]
#[inline(always)]
pub const fn fp8_e4m3_to_f16_x256_bits(b: u8) -> u16 {
    (((b & 0x80) as u16) << 8) | (((b & 0x7f) as u16) << 7)
}

/// Fast IEEE-754 F32 -> OCP FP8 E4M3fn encoder (round-to-nearest-even, clamped to `[-448.0, 448.0]`,
/// never emits NaN codes `0x7f`/`0xff`).
#[allow(dead_code)]
#[inline]
pub fn f32_to_fp8_e4m3(v: f32) -> u8 {
    if !v.is_finite() || v == 0.0 {
        return 0;
    }
    let clamped = v.clamp(-448.0, 448.0);
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    if exp < -6 {
        // Subnormal E4M3fn: representable steps are k * 2^-9 for k in 0..=7 (k==8 -> 2^-6 normal 0x08)
        let k = (f32::from_bits(abs_bits) * 512.0).round_ties_even() as u32;
        if k >= 8 {
            return sign | 0x08;
        }
        return sign | (k as u8);
    }
    let mut e4 = (exp + 7) as u32;
    let mant = abs_bits & 0x007f_ffff;
    let mut m3 = mant >> 20;
    let rem = mant & 0x000f_ffff;
    if rem > 0x0008_0000 || (rem == 0x0008_0000 && (m3 & 1) != 0) {
        m3 += 1;
        if m3 == 8 {
            m3 = 0;
            e4 += 1;
        }
    }
    if e4 > 15 || (e4 == 15 && m3 > 6) {
        return sign | 0x7e; // 448.0 max finite E4M3fn
    }
    sign | ((e4 as u8) << 3) | (m3 as u8)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let s128 = _mm_add_ps(_mm256_castps256_ps128(v), hi);
    let shuf = _mm_movehdup_ps(s128);
    let s2 = _mm_add_ps(s128, shuf);
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn dot_fp8_g64_avx2(q: &[f32], data: &[u8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_groups = scales.len();
    let qp = q.as_ptr();
    let dp = data.as_ptr();
    let mask80 = _mm_set1_epi16(0x0080);
    let mask7f = _mm_set1_epi16(0x007f);
    let mut total = 0.0f32;
    for g in 0..n_groups {
        let base = g * LATENT_GROUP_SIZE;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < LATENT_GROUP_SIZE {
            let r0 = _mm_loadl_epi64(dp.add(base + i) as *const __m128i);
            let u0 = _mm_cvtepu8_epi16(r0);
            let h0 = _mm_or_si128(
                _mm_slli_epi16(_mm_and_si128(u0, mask80), 8),
                _mm_slli_epi16(_mm_and_si128(u0, mask7f), 7),
            );
            let f0 = _mm256_cvtph_ps(h0);
            let q0 = _mm256_loadu_ps(qp.add(base + i));
            acc0 = _mm256_fmadd_ps(f0, q0, acc0);

            let r1 = _mm_loadl_epi64(dp.add(base + i + 8) as *const __m128i);
            let u1 = _mm_cvtepu8_epi16(r1);
            let h1 = _mm_or_si128(
                _mm_slli_epi16(_mm_and_si128(u1, mask80), 8),
                _mm_slli_epi16(_mm_and_si128(u1, mask7f), 7),
            );
            let f1 = _mm256_cvtph_ps(h1);
            let q1 = _mm256_loadu_ps(qp.add(base + i + 8));
            acc1 = _mm256_fmadd_ps(f1, q1, acc1);
            i += 16;
        }
        let g_sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
        total += g_sum * (*scales.get_unchecked(g) * 256.0);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma", enable = "f16c")]
unsafe fn axpy_fp8_g64_avx2(dst: &mut [f32], data: &[u8], scales: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n_groups = scales.len();
    let dstp = dst.as_mut_ptr();
    let dp = data.as_ptr();
    let mask80 = _mm_set1_epi16(0x0080);
    let mask7f = _mm_set1_epi16(0x007f);
    for g in 0..n_groups {
        let eff = *scales.get_unchecked(g) * (w * 256.0);
        if eff == 0.0 {
            continue;
        }
        let vw = _mm256_set1_ps(eff);
        let base = g * LATENT_GROUP_SIZE;
        let mut i = 0usize;
        while i < LATENT_GROUP_SIZE {
            let r0 = _mm_loadl_epi64(dp.add(base + i) as *const __m128i);
            let u0 = _mm_cvtepu8_epi16(r0);
            let h0 = _mm_or_si128(
                _mm_slli_epi16(_mm_and_si128(u0, mask80), 8),
                _mm_slli_epi16(_mm_and_si128(u0, mask7f), 7),
            );
            let f0 = _mm256_cvtph_ps(h0);
            let d0 = _mm256_loadu_ps(dstp.add(base + i));
            _mm256_storeu_ps(dstp.add(base + i), _mm256_fmadd_ps(f0, vw, d0));

            let r1 = _mm_loadl_epi64(dp.add(base + i + 8) as *const __m128i);
            let u1 = _mm_cvtepu8_epi16(r1);
            let h1 = _mm_or_si128(
                _mm_slli_epi16(_mm_and_si128(u1, mask80), 8),
                _mm_slli_epi16(_mm_and_si128(u1, mask7f), 7),
            );
            let f1 = _mm256_cvtph_ps(h1);
            let d1 = _mm256_loadu_ps(dstp.add(base + i + 8));
            _mm256_storeu_ps(dstp.add(base + i + 8), _mm256_fmadd_ps(f1, vw, d1));
            i += 16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn dot_i8_g64_avx2(q: &[f32], data: &[u8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_groups = scales.len();
    let qp = q.as_ptr();
    let dp = data.as_ptr();
    let mut total = 0.0f32;
    for g in 0..n_groups {
        let base = g * LATENT_GROUP_SIZE;
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i < LATENT_GROUP_SIZE {
            let r0 = _mm_loadl_epi64(dp.add(base + i) as *const __m128i);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0));
            let q0 = _mm256_loadu_ps(qp.add(base + i));
            acc0 = _mm256_fmadd_ps(f0, q0, acc0);

            let r1 = _mm_loadl_epi64(dp.add(base + i + 8) as *const __m128i);
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1));
            let q1 = _mm256_loadu_ps(qp.add(base + i + 8));
            acc1 = _mm256_fmadd_ps(f1, q1, acc1);
            i += 16;
        }
        let s = _mm256_add_ps(acc0, acc1);
        let hi = _mm256_extractf128_ps(s, 1);
        let s128 = _mm_add_ps(_mm256_castps256_ps128(s), hi);
        let shuf = _mm_movehdup_ps(s128);
        let s2 = _mm_add_ps(s128, shuf);
        let g_sum = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(shuf, s2)));
        total += g_sum * *scales.get_unchecked(g);
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn axpy_i8_g64_avx2(dst: &mut [f32], data: &[u8], scales: &[f32], w: f32) {
    use std::arch::x86_64::*;
    let n_groups = scales.len();
    let dstp = dst.as_mut_ptr();
    let dp = data.as_ptr();
    for g in 0..n_groups {
        let eff = *scales.get_unchecked(g) * w;
        if eff == 0.0 {
            continue;
        }
        let vw = _mm256_set1_ps(eff);
        let base = g * LATENT_GROUP_SIZE;
        let mut i = 0usize;
        while i < LATENT_GROUP_SIZE {
            let r0 = _mm_loadl_epi64(dp.add(base + i) as *const __m128i);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r0));
            let d0 = _mm256_loadu_ps(dstp.add(base + i));
            _mm256_storeu_ps(dstp.add(base + i), _mm256_fmadd_ps(f0, vw, d0));

            let r1 = _mm_loadl_epi64(dp.add(base + i + 8) as *const __m128i);
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(r1));
            let d1 = _mm256_loadu_ps(dstp.add(base + i + 8));
            _mm256_storeu_ps(dstp.add(base + i + 8), _mm256_fmadd_ps(f1, vw, d1));
            i += 16;
        }
    }
}

#[inline]
fn dot_fp8_g64(q: &[f32], data: &[u8], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && simd::cpu_caps().f16c && !scales.is_empty() {
        return unsafe { dot_fp8_g64_avx2(q, data, scales) };
    }
    let mut total = 0.0f32;
    for (g, &sc) in scales.iter().enumerate() {
        let base = g * LATENT_GROUP_SIZE;
        let mut acc = 0.0f32;
        for i in 0..LATENT_GROUP_SIZE {
            let v = simd_q8::F8_E4M3_LUT[data[base + i] as usize];
            acc += v * q[base + i];
        }
        total += acc * sc;
    }
    total
}

#[inline]
fn axpy_fp8_g64(dst: &mut [f32], data: &[u8], scales: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && simd::cpu_caps().f16c && !scales.is_empty() {
        unsafe { axpy_fp8_g64_avx2(dst, data, scales, w) };
        return;
    }
    for (g, &sc) in scales.iter().enumerate() {
        let eff = sc * w;
        if eff == 0.0 {
            continue;
        }
        let base = g * LATENT_GROUP_SIZE;
        for i in 0..LATENT_GROUP_SIZE {
            let v = simd_q8::F8_E4M3_LUT[data[base + i] as usize];
            dst[base + i] += v * eff;
        }
    }
}

#[inline]
fn dot_i8_g64(q: &[f32], data: &[u8], scales: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && !scales.is_empty() {
        return unsafe { dot_i8_g64_avx2(q, data, scales) };
    }
    let mut total = 0.0f32;
    for (g, &sc) in scales.iter().enumerate() {
        let base = g * LATENT_GROUP_SIZE;
        let mut acc = 0.0f32;
        for i in 0..LATENT_GROUP_SIZE {
            acc += (data[base + i] as i8 as f32) * q[base + i];
        }
        total += acc * sc;
    }
    total
}

#[inline]
fn axpy_i8_g64(dst: &mut [f32], data: &[u8], scales: &[f32], w: f32) {
    #[cfg(target_arch = "x86_64")]
    if simd::cpu_caps().avx2_fma && !scales.is_empty() {
        unsafe { axpy_i8_g64_avx2(dst, data, scales, w) };
        return;
    }
    for (g, &sc) in scales.iter().enumerate() {
        let eff = sc * w;
        if eff == 0.0 {
            continue;
        }
        let base = g * LATENT_GROUP_SIZE;
        for i in 0..LATENT_GROUP_SIZE {
            dst[base + i] += (data[base + i] as i8 as f32) * eff;
        }
    }
}

#[inline]
fn rel_bias_dot(r_h: &[f32], rel_bias: Option<&[f32]>, dist: usize, n_rel: usize, n_extent: usize) -> f32 {
    if let Some(rb) = rel_bias {
        if n_rel > 0 && dist < n_extent {
            let rbs = &rb[dist * n_rel..dist * n_rel + n_rel];
            let mut acc = 0.0f32;
            for j in 0..n_rel {
                acc += rbs[j] * r_h[j];
            }
            return acc;
        }
    }
    0.0
}

/// Per-visit joint KV latent basis (`mu = [mu_k ; mu_v]`, `P[rank, 2*kvd]`, `Rk[kvd, rank]`, `Rv[kvd, rank]`).
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Ink2LatentVisitBasis {
    pub rank: usize,
    pub kvd: usize,
    pub mu_k: Vec<f32>,
    pub mu_v: Vec<f32>,
    pub p: Vec<f32>,
    pub rk: Vec<f32>,
    pub rv: Vec<f32>,
}

#[allow(dead_code)]
impl Ink2LatentVisitBasis {
    /// Construct a per-visit basis from raw `mu[2*kvd]`, `P[rank, 2*kvd]`, `R[2*kvd, rank]`.
    pub fn from_raw(kvd: usize, rank: usize, mu: &[f32], p: &[f32], r: &[f32]) -> Result<Self, String> {
        let dim = kvd.checked_mul(2).ok_or_else(|| "ink2lat2: kvd overflow".to_string())?;
        if kvd == 0 || rank == 0 || rank % LATENT_GROUP_SIZE != 0 {
            return Err(format!(
                "ink2lat2: invalid kvd={} rank={} (rank must be a positive multiple of 64)",
                kvd, rank
            ));
        }
        let pr_len = rank
            .checked_mul(dim)
            .ok_or_else(|| "ink2lat2: rank*dim overflow".to_string())?;
        let rk_len = kvd
            .checked_mul(rank)
            .ok_or_else(|| "ink2lat2: kvd*rank overflow".to_string())?;
        if mu.len() != dim || p.len() != pr_len || r.len() != pr_len {
            return Err("ink2lat2: basis tensor shape mismatch".to_string());
        }
        if !mu.iter().all(|x| x.is_finite())
            || !p.iter().all(|x| x.is_finite())
            || !r.iter().all(|x| x.is_finite())
        {
            return Err("ink2lat2: basis contains non-finite entries".to_string());
        }
        Ok(Self {
            rank,
            kvd,
            mu_k: mu[..kvd].to_vec(),
            mu_v: mu[kvd..dim].to_vec(),
            p: p.to_vec(),
            rk: r[..rk_len].to_vec(),
            rv: r[rk_len..pr_len].to_vec(),
        })
    }

    /// Construct an exact lossless identity basis (`rank = 2 * kvd`, must be a multiple of 64).
    pub fn identity(kvd: usize) -> Result<Self, String> {
        let dim = kvd.checked_mul(2).ok_or_else(|| "ink2lat2: kvd overflow".to_string())?;
        if dim == 0 || dim % LATENT_GROUP_SIZE != 0 {
            return Err(format!(
                "ink2lat2: identity basis requires 2*kvd ({}) to be a positive multiple of 64",
                dim
            ));
        }
        let mut eye = vec![0.0f32; dim * dim];
        for i in 0..dim {
            eye[i * dim + i] = 1.0;
        }
        let mu = vec![0.0f32; dim];
        Self::from_raw(kvd, dim, &mu, &eye, &eye)
    }

    /// Absorb query head `q_h[hd]` for KV head `g` into latent space:
    /// `q_tilde = Rk_g^T * q_h / sqrt(hd)` and return `(q_h . mu_k_g) / sqrt(hd)` for exact sink shift.
    #[inline]
    pub fn absorb_query(&self, g: usize, hd: usize, q_h: &[f32], q_tilde_out: &mut [f32]) -> f32 {
        let rank = self.rank;
        let inv_sqrt_hd = 1.0 / (hd as f32).sqrt();
        let row_base = g * hd;
        q_tilde_out[..rank].fill(0.0);
        for d in 0..hd {
            let qv = q_h[d] * inv_sqrt_hd;
            if qv != 0.0 {
                let rk_row = &self.rk[(row_base + d) * rank..(row_base + d + 1) * rank];
                simd::axpy_f32(&mut q_tilde_out[..rank], rk_row, qv);
            }
        }
        simd::dot_f32(&q_h[..hd], &self.mu_k[row_base..row_base + hd]) * inv_sqrt_hd
    }

    /// Reconstruct attention output head `y_h[hd]` ONCE from normalized latent vector `c_avg = c_acc / Z`
    /// with exact non-sink probability mass `mu_v` restoration:
    /// `y_h = Rv_g * c_avg + non_sink_mass * mu_v_g`.
    #[inline]
    pub fn reconstruct_v_head(
        &self,
        g: usize,
        hd: usize,
        c_avg: &[f32],
        non_sink_mass: f32,
        y_out: &mut [f32],
    ) {
        let rank = self.rank;
        let row_base = g * hd;
        for d in 0..hd {
            let rv_row = &self.rv[(row_base + d) * rank..(row_base + d + 1) * rank];
            y_out[d] = simd::dot_f32(rv_row, &c_avg[..rank]) + non_sink_mass * self.mu_v[row_base + d];
        }
    }
}

/// Collection of per-visit `INK2LAT2` training-free joint KV latent bases with selective visit masking.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct Ink2LatentBasis {
    pub dim: usize,
    pub kvd: usize,
    pub visit_mask: u8,
    pub global_visits: Vec<usize>,
    pub visits: Vec<Ink2LatentVisitBasis>,
}

#[allow(dead_code)]
impl Ink2LatentBasis {
    /// Load an `INK2LAT2` binary basis file from disk.
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let meta = std::fs::metadata(p)
            .map_err(|e| format!("ink2lat2: failed to stat {:?}: {}", p, e))?;
        if meta.len() > INK2LAT2_MAX_FILE_BYTES {
            return Err(format!(
                "ink2lat2: file {:?} too large ({} bytes > {} limit)",
                p,
                meta.len(),
                INK2LAT2_MAX_FILE_BYTES
            ));
        }
        let bytes = std::fs::read(p)
            .map_err(|e| format!("ink2lat2: failed to read {:?}: {}", p, e))?;
        Self::from_bytes(&bytes)
    }

    /// Parse an `INK2LAT2` binary buffer:
    /// `magic: u64`, `nv: i32`, `dim: i32`, `ranks: [i32; nv]`,
    /// followed for each visit by FP32 `mu[dim]`, `P[rank, dim]`, `R[dim, rank]`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 16 {
            return Err("ink2lat2: buffer truncated before header".to_string());
        }
        let magic = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
        if magic != INK2LAT2_MAGIC {
            return Err(format!(
                "ink2lat2: bad magic 0x{:016x} (expected 0x{:016x})",
                magic, INK2LAT2_MAGIC
            ));
        }
        let nv_i32 = i32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let dim_i32 = i32::from_le_bytes(bytes[12..16].try_into().unwrap());
        if nv_i32 <= 0 || nv_i32 > 64 {
            return Err(format!("ink2lat2: invalid nv={}", nv_i32));
        }
        if dim_i32 <= 0 || dim_i32 % 2 != 0 {
            return Err(format!("ink2lat2: invalid dim={}", dim_i32));
        }
        let nv = nv_i32 as usize;
        let dim = dim_i32 as usize;
        let kvd = dim / 2;
        let mut off = 16usize;
        let ranks_end = off
            .checked_add(nv * 4)
            .ok_or_else(|| "ink2lat2: ranks overflow".to_string())?;
        if bytes.len() < ranks_end {
            return Err("ink2lat2: buffer truncated in ranks table".to_string());
        }
        let mut ranks = Vec::with_capacity(nv);
        for _ in 0..nv {
            let r_i32 = i32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
            off += 4;
            if r_i32 <= 0 || (r_i32 as usize) % LATENT_GROUP_SIZE != 0 {
                return Err(format!(
                    "ink2lat2: invalid rank={} (must be a positive multiple of 64)",
                    r_i32
                ));
            }
            ranks.push(r_i32 as usize);
        }

        let read_f32_slice = |buf: &[u8], cursor: &mut usize, count: usize| -> Result<Vec<f32>, String> {
            let nbytes = count
                .checked_mul(4)
                .ok_or_else(|| "ink2lat2: tensor byte length overflow".to_string())?;
            let end = cursor
                .checked_add(nbytes)
                .ok_or_else(|| "ink2lat2: tensor offset overflow".to_string())?;
            if buf.len() < end {
                return Err("ink2lat2: buffer truncated inside visit tensor".to_string());
            }
            let mut out = vec![0.0f32; count];
            let sl = &buf[*cursor..end];
            for i in 0..count {
                let p = i * 4;
                out[i] = f32::from_le_bytes([sl[p], sl[p + 1], sl[p + 2], sl[p + 3]]);
            }
            *cursor = end;
            Ok(out)
        };

        let mut visits = Vec::with_capacity(nv);
        for &rank in &ranks {
            let mu = read_f32_slice(bytes, &mut off, dim)?;
            let p_cnt = rank
                .checked_mul(dim)
                .ok_or_else(|| "ink2lat2: P size overflow".to_string())?;
            let p = read_f32_slice(bytes, &mut off, p_cnt)?;
            let r = read_f32_slice(bytes, &mut off, p_cnt)?;
            visits.push(Ink2LatentVisitBasis::from_raw(kvd, rank, &mu, &p, &r)?);
        }
        if off != bytes.len() {
            return Err(format!(
                "ink2lat2: trailing bytes after visits (parsed {} of {} bytes)",
                off,
                bytes.len()
            ));
        }

        let global_visits = if nv == INK2_GLOBAL_VISITS.len() {
            INK2_GLOBAL_VISITS.to_vec()
        } else {
            (0..nv).collect()
        };
        Ok(Self {
            dim,
            kvd,
            visit_mask: INK2_DEFAULT_VISIT_MASK,
            global_visits,
            visits,
        })
    }

    /// Serialize this basis into the canonical `INK2LAT2` binary representation.
    pub fn to_bytes(&self) -> Vec<u8> {
        let nv = self.visits.len();
        let mut total_f32 = 0usize;
        for v in &self.visits {
            total_f32 += self.dim + 2 * v.rank * self.dim;
        }
        let mut out = Vec::with_capacity(16 + nv * 4 + total_f32 * 4);
        out.extend_from_slice(&INK2LAT2_MAGIC.to_le_bytes());
        out.extend_from_slice(&(nv as i32).to_le_bytes());
        out.extend_from_slice(&(self.dim as i32).to_le_bytes());
        for v in &self.visits {
            out.extend_from_slice(&(v.rank as i32).to_le_bytes());
        }
        for v in &self.visits {
            for &x in &v.mu_k {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.mu_v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.p {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.rk {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in &v.rv {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        out
    }

    /// Construct an `Ink2LatentBasis` in-memory for tests or training-free calibration.
    /// When `visits` is empty, constructs 8 exact identity visits (`rank = 2 * kvd`).
    pub fn from_identity_or_basis(
        kvd: usize,
        visits: Vec<Ink2LatentVisitBasis>,
        visit_mask: u8,
    ) -> Result<Self, String> {
        let dim = kvd.checked_mul(2).ok_or_else(|| "ink2lat2: kvd overflow".to_string())?;
        if kvd == 0 {
            return Err("ink2lat2: kvd must be > 0".to_string());
        }
        let visits = if visits.is_empty() {
            let id = Ink2LatentVisitBasis::identity(kvd)?;
            vec![id; INK2_GLOBAL_VISITS.len()]
        } else {
            for v in &visits {
                if v.kvd != kvd || v.rank == 0 || v.rank % LATENT_GROUP_SIZE != 0 {
                    return Err("ink2lat2: visit basis shape mismatch".to_string());
                }
            }
            visits
        };
        let global_visits = if visits.len() == INK2_GLOBAL_VISITS.len() {
            INK2_GLOBAL_VISITS.to_vec()
        } else {
            (0..visits.len()).collect()
        };
        Ok(Self {
            dim,
            kvd,
            visit_mask,
            global_visits,
            visits,
        })
    }

    /// Returns `true` if global visit index `v` is enabled for latent compression under `visit_mask`.
    #[inline]
    pub fn is_visit_compressed(&self, visit_idx: usize) -> bool {
        visit_idx < self.visits.len() && visit_idx < 8 && ((self.visit_mask >> visit_idx) & 1) != 0
    }

    /// Maps a virtual layer `slot` to its compressed visit index if that slot is a global visit
    /// enabled by `visit_mask`. Unmasked visits (e.g., 47 & 23 under `0x3f`) return `None`.
    #[inline]
    pub fn compressed_visit_index_for_slot(&self, slot: usize) -> Option<usize> {
        for (vi, &gv) in self.global_visits.iter().enumerate() {
            if gv == slot {
                return if self.is_visit_compressed(vi) {
                    Some(vi)
                } else {
                    None
                };
            }
        }
        None
    }
}

/// Contiguous pre-reserved joint KV latent ring cache with zero hot-path allocations.
#[allow(dead_code)]
pub struct Ink2LatentCache {
    pub cap: usize,
    pub rank: usize,
    pub h_cnt: usize,
    pub h_kv: usize,
    pub hd: usize,
    pub kvd: usize,
    pub fmt: LatentFmt,
    pub len: usize,
    n_groups: usize,
    data_f32: Vec<f32>,
    data_u8: Vec<u8>,
    scales: Vec<f32>,
    // Pre-allocated zero-alloc scratch buffers
    xc_scratch: Vec<f32>,
    c_scratch: Vec<f32>,
    q_tilde_scratch: Vec<f32>,
    c_acc_scratch: Vec<f32>,
    m_scratch: Vec<f32>,
    z_ns_scratch: Vec<f32>,
    sink_tilde_scratch: Vec<f32>,
}

#[allow(dead_code)]
impl Ink2LatentCache {
    pub fn new(cap: usize, rank: usize, h_cnt: usize, h_kv: usize, hd: usize, fmt: LatentFmt) -> Self {
        assert!(cap > 0, "Ink2LatentCache: cap must be > 0");
        assert!(
            rank > 0 && rank % LATENT_GROUP_SIZE == 0,
            "Ink2LatentCache: rank must be a positive multiple of 64"
        );
        assert!(
            h_kv > 0 && h_cnt >= h_kv && h_cnt % h_kv == 0 && hd > 0,
            "Ink2LatentCache: invalid head geometry"
        );
        let kvd = h_kv * hd;
        let g_ratio = h_cnt / h_kv;
        let n_groups = rank / LATENT_GROUP_SIZE;
        let (data_f32, data_u8, scales) = match fmt {
            LatentFmt::F32 => (vec![0.0f32; cap * rank], Vec::new(), Vec::new()),
            LatentFmt::Fp8E4M3 | LatentFmt::Int8 => (
                Vec::new(),
                vec![0u8; cap * rank],
                vec![0.0f32; cap * n_groups],
            ),
        };
        Self {
            cap,
            rank,
            h_cnt,
            h_kv,
            hd,
            kvd,
            fmt,
            len: 0,
            n_groups,
            data_f32,
            data_u8,
            scales,
            xc_scratch: vec![0.0f32; 2 * kvd],
            c_scratch: vec![0.0f32; rank],
            q_tilde_scratch: vec![0.0f32; g_ratio * rank],
            c_acc_scratch: vec![0.0f32; g_ratio * rank],
            m_scratch: vec![0.0f32; g_ratio],
            z_ns_scratch: vec![0.0f32; g_ratio],
            sink_tilde_scratch: vec![0.0f32; g_ratio],
        }
    }

    pub fn reset(&mut self) {
        self.len = 0;
        self.data_f32.fill(0.0);
        self.data_u8.fill(0);
        self.scales.fill(0.0);
    }

    /// Exact write path: centers joint `[k - mu_k ; v - mu_v]`, projects `c = P * x_c` into
    /// pre-allocated scratch (zero allocation), quantizes into the contiguous latent ring, and
    /// returns the FP32 latent vector `&[f32]` (ready for `CisaSparseIndex::update_chunk_means`).
    pub fn push_kv_latent(
        &mut self,
        basis: &Ink2LatentVisitBasis,
        pos: usize,
        k: &[f32],
        v: &[f32],
    ) -> &[f32] {
        let kvd = self.kvd;
        let dim = 2 * kvd;
        let rank = self.rank;
        debug_assert_eq!(basis.kvd, kvd);
        debug_assert_eq!(basis.rank, rank);
        debug_assert!(k.len() >= kvd && v.len() >= kvd);

        for i in 0..kvd {
            self.xc_scratch[i] = k[i] - basis.mu_k[i];
            self.xc_scratch[kvd + i] = v[i] - basis.mu_v[i];
        }
        let xc = &self.xc_scratch[..dim];
        for r in 0..rank {
            let p_row = &basis.p[r * dim..(r + 1) * dim];
            self.c_scratch[r] = simd::dot_f32(p_row, xc);
        }

        let slot = pos % self.cap;
        match self.fmt {
            LatentFmt::F32 => {
                let dst = &mut self.data_f32[slot * rank..(slot + 1) * rank];
                dst.copy_from_slice(&self.c_scratch[..rank]);
            }
            LatentFmt::Fp8E4M3 => {
                let dst = &mut self.data_u8[slot * rank..(slot + 1) * rank];
                let sc_dst = &mut self.scales[slot * self.n_groups..(slot + 1) * self.n_groups];
                for g in 0..self.n_groups {
                    let base = g * LATENT_GROUP_SIZE;
                    let src = &self.c_scratch[base..base + LATENT_GROUP_SIZE];
                    let mut amax = 0.0f32;
                    for &val in src {
                        let a = val.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let valid = amax > 1e-30 && amax.is_finite();
                    let sc = if valid { amax / 448.0 } else { 0.0 };
                    let inv = if valid { 448.0 / amax } else { 0.0 };
                    sc_dst[g] = sc;
                    for i in 0..LATENT_GROUP_SIZE {
                        dst[base + i] = f32_to_fp8_e4m3(src[i] * inv);
                    }
                }
            }
            LatentFmt::Int8 => {
                let dst = &mut self.data_u8[slot * rank..(slot + 1) * rank];
                let sc_dst = &mut self.scales[slot * self.n_groups..(slot + 1) * self.n_groups];
                for g in 0..self.n_groups {
                    let base = g * LATENT_GROUP_SIZE;
                    let src = &self.c_scratch[base..base + LATENT_GROUP_SIZE];
                    let mut amax = 0.0f32;
                    for &val in src {
                        let a = val.abs();
                        if a > amax {
                            amax = a;
                        }
                    }
                    let valid = amax > 1e-30 && amax.is_finite();
                    let sc = if valid { amax / 127.0 } else { 0.0 };
                    let inv = if valid { 127.0 / amax } else { 0.0 };
                    sc_dst[g] = sc;
                    for i in 0..LATENT_GROUP_SIZE {
                        let q = (src[i] * inv).round().clamp(-127.0, 127.0) as i32 as i8;
                        dst[base + i] = q as u8;
                    }
                }
            }
        }
        self.len = self.len.max(pos + 1).min(self.cap);
        &self.c_scratch[..rank]
    }

    /// Dequantize a single stored latent row `pos` into FP32 `out[..self.rank]` (zero alloc).
    pub fn read_token_f32(&self, pos: usize, out: &mut [f32]) {
        let rank = self.rank;
        if out.len() < rank {
            return;
        }
        let slot = pos % self.cap;
        let off = slot * rank;
        match self.fmt {
            LatentFmt::F32 => out[..rank].copy_from_slice(&self.data_f32[off..off + rank]),
            LatentFmt::Fp8E4M3 => {
                let s_off = slot * self.n_groups;
                for g in 0..self.n_groups {
                    let sc = self.scales[s_off + g];
                    let base = g * LATENT_GROUP_SIZE;
                    for i in 0..LATENT_GROUP_SIZE {
                        out[base + i] = simd_q8::F8_E4M3_LUT[self.data_u8[off + base + i] as usize] * sc;
                    }
                }
            }
            LatentFmt::Int8 => {
                let s_off = slot * self.n_groups;
                for g in 0..self.n_groups {
                    let sc = self.scales[s_off + g];
                    let base = g * LATENT_GROUP_SIZE;
                    for i in 0..LATENT_GROUP_SIZE {
                        out[base + i] = (self.data_u8[off + base + i] as i8 as f32) * sc;
                    }
                }
            }
        }
    }

    /// Dot product of absorbed query `q_tilde[rank]` with stored latent token `pos` (zero alloc).
    #[inline]
    pub fn dot_token(&self, q_tilde: &[f32], pos: usize) -> f32 {
        let slot = pos % self.cap;
        let off = slot * self.rank;
        match self.fmt {
            LatentFmt::F32 => simd::dot_f32(&q_tilde[..self.rank], &self.data_f32[off..off + self.rank]),
            LatentFmt::Fp8E4M3 => {
                let s_off = slot * self.n_groups;
                dot_fp8_g64(
                    &q_tilde[..self.rank],
                    &self.data_u8[off..off + self.rank],
                    &self.scales[s_off..s_off + self.n_groups],
                )
            }
            LatentFmt::Int8 => {
                let s_off = slot * self.n_groups;
                dot_i8_g64(
                    &q_tilde[..self.rank],
                    &self.data_u8[off..off + self.rank],
                    &self.scales[s_off..s_off + self.n_groups],
                )
            }
        }
    }

    /// Weighted accumulation `dst[..rank] += weight * c_pos` (zero alloc).
    #[inline]
    pub fn axpy_token(&self, dst: &mut [f32], pos: usize, weight: f32) {
        if weight == 0.0 {
            return;
        }
        let slot = pos % self.cap;
        let off = slot * self.rank;
        match self.fmt {
            LatentFmt::F32 => simd::axpy_f32(&mut dst[..self.rank], &self.data_f32[off..off + self.rank], weight),
            LatentFmt::Fp8E4M3 => {
                let s_off = slot * self.n_groups;
                axpy_fp8_g64(
                    &mut dst[..self.rank],
                    &self.data_u8[off..off + self.rank],
                    &self.scales[s_off..s_off + self.n_groups],
                    weight,
                );
            }
            LatentFmt::Int8 => {
                let s_off = slot * self.n_groups;
                axpy_i8_g64(
                    &mut dst[..self.rank],
                    &self.data_u8[off..off + self.rank],
                    &self.scales[s_off..s_off + self.n_groups],
                    weight,
                );
            }
        }
    }

    /// Exact GQA latent read path with query `Rk` absorption, exact centered-key sink shift,
    /// online-softmax latent V-accumulation (zero per-token `Rv` reconstruction), and single final
    /// `Rv` reconstruction with exact non-sink probability mass `mu_v` restoration (zero alloc).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_latent_gqa(
        &mut self,
        basis: &Ink2LatentVisitBasis,
        pos: usize,
        q: &[f32],
        r: &[f32],
        sinks: &[f32],
        rel_bias: Option<&[f32]>,
        n_rel: usize,
        n_extent: usize,
        out: &mut [f32],
    ) {
        let rank = self.rank;
        let hd = self.hd;
        let g_ratio = self.h_cnt / self.h_kv;
        let t0 = (pos + 1).saturating_sub(self.cap);

        for g in 0..self.h_kv {
            let h_start = g * g_ratio;
            for j in 0..g_ratio {
                let hh = h_start + j;
                let q_h = &q[hh * hd..(hh + 1) * hd];
                let qt = &mut self.q_tilde_scratch[j * rank..(j + 1) * rank];
                let mu_k_dot = basis.absorb_query(g, hd, q_h, qt);
                let s_sink_tilde = sinks[hh] - mu_k_dot;
                self.sink_tilde_scratch[j] = s_sink_tilde;
                self.m_scratch[j] = s_sink_tilde;
                self.z_ns_scratch[j] = 0.0;
                self.c_acc_scratch[j * rank..(j + 1) * rank].fill(0.0);
            }

            // Stream each latent token ONCE across all `g_ratio` query heads sharing KV head `g`
            for t in t0..=pos {
                let dist = pos - t;
                let slot = t % self.cap;
                let off = slot * rank;
                let s_off = slot * self.n_groups;
                for j in 0..g_ratio {
                    let hh = h_start + j;
                    let qt = &self.q_tilde_scratch[j * rank..(j + 1) * rank];
                    let mut score = match self.fmt {
                        LatentFmt::F32 => simd::dot_f32(qt, &self.data_f32[off..off + rank]),
                        LatentFmt::Fp8E4M3 => dot_fp8_g64(
                            qt,
                            &self.data_u8[off..off + rank],
                            &self.scales[s_off..s_off + self.n_groups],
                        ),
                        LatentFmt::Int8 => dot_i8_g64(
                            qt,
                            &self.data_u8[off..off + rank],
                            &self.scales[s_off..s_off + self.n_groups],
                        ),
                    };
                    if rel_bias.is_some() && n_rel > 0 && dist < n_extent {
                        score += rel_bias_dot(
                            &r[hh * n_rel..(hh + 1) * n_rel],
                            rel_bias,
                            dist,
                            n_rel,
                            n_extent,
                        );
                    }
                    let c_acc = &mut self.c_acc_scratch[j * rank..(j + 1) * rank];
                    let m = self.m_scratch[j];
                    let w = if score > m {
                        let alpha = (m - score).exp();
                        self.z_ns_scratch[j] = self.z_ns_scratch[j] * alpha + 1.0;
                        for v in c_acc.iter_mut() {
                            *v *= alpha;
                        }
                        self.m_scratch[j] = score;
                        1.0f32
                    } else {
                        let ew = (score - m).exp();
                        self.z_ns_scratch[j] += ew;
                        ew
                    };
                    match self.fmt {
                        LatentFmt::F32 => simd::axpy_f32(c_acc, &self.data_f32[off..off + rank], w),
                        LatentFmt::Fp8E4M3 => axpy_fp8_g64(
                            c_acc,
                            &self.data_u8[off..off + rank],
                            &self.scales[s_off..s_off + self.n_groups],
                            w,
                        ),
                        LatentFmt::Int8 => axpy_i8_g64(
                            c_acc,
                            &self.data_u8[off..off + rank],
                            &self.scales[s_off..s_off + self.n_groups],
                            w,
                        ),
                    }
                }
            }

            // Reconstruct output ONCE per head with exact non-sink probability mass `mu_v` restoration
            for j in 0..g_ratio {
                let hh = h_start + j;
                let m = self.m_scratch[j];
                let w_sink = (self.sink_tilde_scratch[j] - m).exp();
                let z_ns = self.z_ns_scratch[j];
                let z = w_sink + z_ns;
                let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
                let non_sink_mass = z_ns * inv_z;
                let c_acc = &mut self.c_acc_scratch[j * rank..(j + 1) * rank];
                for v in c_acc.iter_mut() {
                    *v *= inv_z;
                }
                basis.reconstruct_v_head(
                    g,
                    hd,
                    c_acc,
                    non_sink_mass,
                    &mut out[hh * hd..(hh + 1) * hd],
                );
            }
        }
    }
}

// ============================================================================
// 2. CISA: Hierarchical 64-Token Sub-Block Sparse Attention (Exact LSE Rerank & Logit Reuse)
// ============================================================================

/// Hierarchical 64-token chunk / 16-token sub-block sparse attention index over `Ink2LatentCache`
/// with exact LSE attention-mass reranking and cached exact logit reuse (zero hot-path allocations).
#[allow(dead_code)]
pub struct CisaSparseIndex {
    pub rank: usize,
    pub max_chunks: usize,
    pub win: usize,
    pub topk: usize,
    indexed_len: usize,
    sub_means: Vec<f32>,
    sub_counts: Vec<u16>,
    // Pre-allocated zero-alloc scratch buffers
    q_tilde: Vec<f32>,
    c_acc: Vec<f32>,
    coarse_scores: Vec<(f32, usize)>,
    shortlist: Vec<usize>,
    shortlist_lse: Vec<(f32, usize, usize)>,
    exact_logits: Vec<f32>,
    winners: Vec<(usize, usize)>,
    last_selected_chunks: Vec<usize>,
    last_dot_evals: usize,
}

#[allow(dead_code)]
impl CisaSparseIndex {
    pub fn new(max_tokens: usize, rank: usize, win: usize, topk: usize) -> Self {
        assert!(rank > 0 && rank % LATENT_GROUP_SIZE == 0, "CisaSparseIndex: rank must be a multiple of 64");
        let max_chunks = max_tokens.div_ceil(CISA_BLK).max(1);
        let max_shortlist = (2 * topk).saturating_add(2);
        let max_winners = topk.saturating_add(2);
        Self {
            rank,
            max_chunks,
            win,
            topk,
            indexed_len: 0,
            sub_means: vec![0.0f32; max_chunks * CISA_SUBS_PER_BLK * rank],
            sub_counts: vec![0u16; max_chunks * CISA_SUBS_PER_BLK],
            q_tilde: vec![0.0f32; rank],
            c_acc: vec![0.0f32; rank],
            coarse_scores: Vec::with_capacity(max_chunks),
            shortlist: Vec::with_capacity(max_shortlist),
            shortlist_lse: Vec::with_capacity(max_shortlist),
            exact_logits: vec![0.0f32; max_shortlist * CISA_BLK],
            winners: Vec::with_capacity(max_winners),
            last_selected_chunks: Vec::with_capacity(max_winners),
            last_dot_evals: 0,
        }
    }

    pub fn reset(&mut self) {
        self.indexed_len = 0;
        self.sub_means.fill(0.0);
        self.sub_counts.fill(0);
        self.last_selected_chunks.clear();
        self.last_dot_evals = 0;
    }

    /// Truncate the CISA sub-block index back to `new_len` tokens (e.g. after speculative rollback),
    /// clearing stale tail sub-blocks and recomputing any partial tail sub-block from `cache` (zero alloc).
    pub fn truncate(&mut self, new_len: usize, cache: &Ink2LatentCache) {
        let total_subs = self.sub_counts.len();
        let rank = self.rank;
        let keep_subs = new_len / CISA_SUB;
        let rem = new_len % CISA_SUB;
        for s in keep_subs..total_subs {
            if self.sub_counts[s] != 0 {
                self.sub_counts[s] = 0;
                let off = s * rank;
                self.sub_means[off..off + rank].fill(0.0);
            }
        }
        if rem > 0 && keep_subs < total_subs && cache.rank == rank {
            let off = keep_subs * rank;
            let mean = &mut self.sub_means[off..off + rank];
            mean.fill(0.0);
            let t_base = keep_subs * CISA_SUB;
            for k in 0..rem {
                cache.read_token_f32(t_base + k, &mut self.c_acc[..rank]);
                for r in 0..rank {
                    mean[r] += self.c_acc[r];
                }
            }
            let inv_rem = 1.0 / (rem as f32);
            for r in 0..rank {
                mean[r] *= inv_rem;
            }
            self.sub_counts[keep_subs] = rem as u16;
        }
        self.indexed_len = new_len;
        self.last_selected_chunks.clear();
    }

    /// Incrementally updates the 16-token sub-block latent mean for token position `pos` (zero alloc).
    #[inline]
    pub fn update_chunk_means(&mut self, latent_row: &[f32], pos: usize) {
        let sub_idx = pos / CISA_SUB;
        let total_subs = self.sub_counts.len();
        if sub_idx >= total_subs {
            return;
        }
        let rank = self.rank;
        if pos < self.indexed_len {
            let old_end = self.indexed_len.div_ceil(CISA_SUB).min(total_subs);
            for s in (sub_idx + 1)..old_end {
                if self.sub_counts[s] != 0 {
                    self.sub_counts[s] = 0;
                    let s_off = s * rank;
                    self.sub_means[s_off..s_off + rank].fill(0.0);
                }
            }
        }
        let off = sub_idx * rank;
        let mean = &mut self.sub_means[off..off + rank];
        let in_sub = pos % CISA_SUB;
        let prev_n = if in_sub == 0 || (pos < self.indexed_len && (self.sub_counts[sub_idx] as usize) > in_sub) {
            0
        } else {
            self.sub_counts[sub_idx]
        };
        if prev_n == 0 {
            mean.copy_from_slice(&latent_row[..rank]);
            self.sub_counts[sub_idx] = 1;
        } else {
            let new_n = prev_n.saturating_add(1);
            let alpha = 1.0 / (new_n as f32);
            for r in 0..rank {
                mean[r] += (latent_row[r] - mean[r]) * alpha;
            }
            self.sub_counts[sub_idx] = new_n;
        }
        self.indexed_len = pos + 1;
    }

    /// Returns the winning chunk IDs selected during the most recent head in `attend_cisa_sparse`.
    #[inline]
    pub fn last_selected_chunks(&self) -> &[usize] {
        &self.last_selected_chunks
    }

    /// Returns the exact number of `dot_token` evaluations performed for the most recent head.
    #[inline]
    pub fn last_dot_evals(&self) -> usize {
        self.last_dot_evals
    }

    /// Two-stage CISA sparse latent decode:
    /// 1. Coarse sub-block scoring (`max` over 4 sub-block means + midpoint relative bias) -> `2 * topk` shortlist (+ anchor chunk `0`).
    /// 2. Exact LSE attention-mass reranking over shortlist, caching `exact_logits` in pre-allocated scratch -> top `topk` winners (+ chunk `0`).
    /// 3. Online softmax + latent V-accumulation **reusing cached `exact_logits`** (never recomputing `q_tilde . c_t`!)
    ///    plus full local dense window, followed by single `Rv` reconstruction with exact non-sink `mu_v` restoration.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_cisa_sparse(
        &mut self,
        cache: &Ink2LatentCache,
        basis: &Ink2LatentVisitBasis,
        pos: usize,
        q: &[f32],
        r: &[f32],
        sinks: &[f32],
        rel_bias: Option<&[f32]>,
        n_rel: usize,
        n_extent: usize,
        out: &mut [f32],
    ) {
        let rank = self.rank;
        let hd = cache.hd;
        let h_cnt = cache.h_cnt;
        let h_kv = cache.h_kv;
        let g_ratio = h_cnt / h_kv;
        let t_min = (pos + 1).saturating_sub(cache.cap);
        let min_chunk = t_min.div_ceil(CISA_BLK);
        let local_start = (pos + 1).saturating_sub(self.win).max(t_min);
        let n_old_chunks = (local_start / CISA_BLK).min(self.max_chunks);
        let old_end = (n_old_chunks * CISA_BLK).max(t_min);
        let has_anchor0 = min_chunk == 0 && n_old_chunks > 0;

        for h in 0..h_cnt {
            let g = h / g_ratio;
            let q_h = &q[h * hd..(h + 1) * hd];
            let r_h = if rel_bias.is_some() && n_rel > 0 {
                &r[h * n_rel..(h + 1) * n_rel]
            } else {
                &[]
            };
            let mu_k_dot = basis.absorb_query(g, hd, q_h, &mut self.q_tilde[..rank]);
            let s_sink_tilde = sinks[h] - mu_k_dot;
            let mut dot_evals = 0usize;

            self.winners.clear();
            self.last_selected_chunks.clear();

            if n_old_chunks > min_chunk {
                // Stage 1: Coarse sub-block scoring over older valid chunks (skipping overwritten chunks < min_chunk)
                let cand_start = if has_anchor0 { 1 } else { min_chunk };
                self.coarse_scores.clear();
                for b in cand_start..n_old_chunks {
                    let mut best_sub = f32::NEG_INFINITY;
                    for s in 0..CISA_SUBS_PER_BLK {
                        let sub_idx = b * CISA_SUBS_PER_BLK + s;
                        if self.sub_counts[sub_idx] > 0 {
                            let mean = &self.sub_means[sub_idx * rank..(sub_idx + 1) * rank];
                            let sc = simd::dot_f32(&self.q_tilde[..rank], mean);
                            if sc.is_finite() && sc > best_sub {
                                best_sub = sc;
                            }
                        }
                    }
                    let mid_t = b * CISA_BLK + CISA_BLK / 2;
                    let mid_dist = pos.saturating_sub(mid_t);
                    let rb = rel_bias_dot(r_h, rel_bias, mid_dist, n_rel, n_extent);
                    let raw_coarse = best_sub + rb;
                    let coarse = if raw_coarse.is_finite() {
                        raw_coarse
                    } else {
                        f32::NEG_INFINITY
                    };
                    self.coarse_scores.push((coarse, b));
                }

                let m_short = (2 * self.topk).min(self.coarse_scores.len());
                if m_short > 0 && m_short < self.coarse_scores.len() {
                    self.coarse_scores.select_nth_unstable_by(m_short - 1, |a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                }

                self.shortlist.clear();
                // Anchor chunk 0 is at shortlist slot 0 ONLY when not overwritten by ring wraparound
                if has_anchor0 {
                    self.shortlist.push(0);
                }
                for &(_, chunk_id) in self.coarse_scores.iter().take(m_short) {
                    self.shortlist.push(chunk_id);
                }

                let need_logits = self.shortlist.len().saturating_mul(CISA_BLK);
                if self.exact_logits.len() < need_logits {
                    self.exact_logits.resize(need_logits, 0.0);
                }

                // Stage 2: Exact LSE attention-mass reranking + caching exact_logits
                self.shortlist_lse.clear();
                for (slot_idx, &chunk_id) in self.shortlist.iter().enumerate() {
                    let t_start = chunk_id * CISA_BLK;
                    let logit_base = slot_idx * CISA_BLK;
                    let mut m_b = f32::NEG_INFINITY;
                    for k in 0..CISA_BLK {
                        let t = t_start + k;
                        let mut ell = cache.dot_token(&self.q_tilde[..rank], t);
                        dot_evals += 1;
                        let dist = pos - t;
                        ell += rel_bias_dot(r_h, rel_bias, dist, n_rel, n_extent);
                        let ell = if ell.is_finite() { ell } else { f32::NEG_INFINITY };
                        self.exact_logits[logit_base + k] = ell;
                        if ell > m_b {
                            m_b = ell;
                        }
                    }
                    if !(has_anchor0 && chunk_id == 0) {
                        let lse = if m_b.is_finite() {
                            let mut sum_exp = 0.0f32;
                            for k in 0..CISA_BLK {
                                let e = self.exact_logits[logit_base + k];
                                if e.is_finite() {
                                    sum_exp += (e - m_b).exp();
                                }
                            }
                            let raw_lse = if sum_exp > 0.0 && sum_exp.is_finite() {
                                m_b + sum_exp.ln()
                            } else {
                                f32::NEG_INFINITY
                            };
                            if raw_lse.is_finite() {
                                raw_lse
                            } else {
                                f32::NEG_INFINITY
                            }
                        } else {
                            f32::NEG_INFINITY
                        };
                        self.shortlist_lse.push((lse, chunk_id, slot_idx));
                    }
                }

                let k_win = self.topk.min(self.shortlist_lse.len());
                if k_win > 0 && k_win < self.shortlist_lse.len() {
                    self.shortlist_lse.select_nth_unstable_by(k_win - 1, |a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                    });
                }

                // Anchor chunk 0 (if still live in ring) + top-k exact-LSE winners
                if has_anchor0 {
                    self.winners.push((0, 0));
                    self.last_selected_chunks.push(0);
                }
                for &(_, chunk_id, slot_idx) in self.shortlist_lse.iter().take(k_win) {
                    self.winners.push((chunk_id, slot_idx));
                    self.last_selected_chunks.push(chunk_id);
                }
            }

            // Stage 3: Online softmax + latent V-accumulation REUSING cached exact_logits
            let mut m = s_sink_tilde;
            let mut z_ns = 0.0f32;
            self.c_acc[..rank].fill(0.0);

            for &(chunk_id, slot_idx) in &self.winners {
                let t_start = chunk_id * CISA_BLK;
                let logit_base = slot_idx * CISA_BLK;
                for k in 0..CISA_BLK {
                    let ell = self.exact_logits[logit_base + k];
                    if !ell.is_finite() {
                        continue;
                    }
                    let w = if ell > m {
                        let alpha = (m - ell).exp();
                        z_ns = z_ns * alpha + 1.0;
                        for v in &mut self.c_acc[..rank] {
                            *v *= alpha;
                        }
                        m = ell;
                        1.0f32
                    } else {
                        let ew = (ell - m).exp();
                        z_ns += ew;
                        ew
                    };
                    cache.axpy_token(&mut self.c_acc[..rank], t_start + k, w);
                }
            }

            // Local dense window [old_end ..= pos]
            for t in old_end..=pos {
                let mut ell = cache.dot_token(&self.q_tilde[..rank], t);
                dot_evals += 1;
                ell += rel_bias_dot(r_h, rel_bias, pos - t, n_rel, n_extent);
                if !ell.is_finite() {
                    continue;
                }
                let w = if ell > m {
                    let alpha = (m - ell).exp();
                    z_ns = z_ns * alpha + 1.0;
                    for v in &mut self.c_acc[..rank] {
                        *v *= alpha;
                    }
                    m = ell;
                    1.0f32
                } else {
                    let ew = (ell - m).exp();
                    z_ns += ew;
                    ew
                };
                cache.axpy_token(&mut self.c_acc[..rank], t, w);
            }

            // Final single Rv reconstruction with exact non-sink probability mass mu_v restoration
            let w_sink = (s_sink_tilde - m).exp();
            let z = w_sink + z_ns;
            let inv_z = if z > 0.0 { 1.0 / z } else { 0.0 };
            let non_sink_mass = z_ns * inv_z;
            for v in &mut self.c_acc[..rank] {
                *v *= inv_z;
            }
            basis.reconstruct_v_head(
                g,
                hd,
                &self.c_acc[..rank],
                non_sink_mass,
                &mut out[h * hd..(h + 1) * hd],
            );
            self.last_dot_evals = dot_evals;
        }
    }
}

// ============================================================================
// 3. Ink2RoutingConveyor: I2O2 INT8 ResMLP + Online Prelude->Coda EMA + 64-Bit Route Grouping
// ============================================================================

/// Optional `I2O2` (`0x324F3249u32`) INT8 ResMLP sidecar expert-routing predictor.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct I2O2Predictor {
    pub version: u32,
    pub in_dim: usize,
    pub hidden_dim: usize,
    pub n_target_layers: usize,
    pub n_experts: usize,
    pub target_layers: Vec<usize>,
    w1: Vec<i8>,
    s1: Vec<f32>,
    b1: Vec<f32>,
    w_res: Vec<i8>,
    s_res: Vec<f32>,
    b_res: Vec<f32>,
    w_out: Vec<i8>,
    s_out: Vec<f32>,
    b_out: Vec<f32>,
}

#[allow(dead_code)]
impl I2O2Predictor {
    /// Load and validate an `I2O2` INT8 ResMLP sidecar binary from disk.
    pub fn load_file(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let meta = std::fs::metadata(p)
            .map_err(|e| format!("i2o2: failed to stat {:?}: {}", p, e))?;
        if meta.len() > I2O2_MAX_FILE_BYTES {
            return Err(format!(
                "i2o2: file {:?} too large ({} bytes > {} limit)",
                p,
                meta.len(),
                I2O2_MAX_FILE_BYTES
            ));
        }
        let bytes = std::fs::read(p)
            .map_err(|e| format!("i2o2: failed to read {:?}: {}", p, e))?;
        Self::from_bytes(&bytes)
    }

    /// Construct an `I2O2Predictor` from quantized weights (for tests or offline builders).
    #[allow(clippy::too_many_arguments)]
    pub fn from_quantized_parts(
        in_dim: usize,
        hidden_dim: usize,
        target_layers: Vec<usize>,
        n_experts: usize,
        w1: Vec<i8>,
        s1: Vec<f32>,
        b1: Vec<f32>,
        w_res: Vec<i8>,
        s_res: Vec<f32>,
        b_res: Vec<f32>,
        w_out: Vec<i8>,
        s_out: Vec<f32>,
        b_out: Vec<f32>,
    ) -> Result<Self, String> {
        let n_target_layers = target_layers.len();
        let out_rows = n_target_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "i2o2: out_rows overflow".to_string())?;
        if in_dim == 0 || hidden_dim == 0 || out_rows == 0 {
            return Err("i2o2: dimensions must be > 0".to_string());
        }
        let w1_n = hidden_dim
            .checked_mul(in_dim)
            .ok_or_else(|| "i2o2: w1 size overflow".to_string())?;
        let wres_n = hidden_dim
            .checked_mul(hidden_dim)
            .ok_or_else(|| "i2o2: w_res size overflow".to_string())?;
        let wout_n = out_rows
            .checked_mul(hidden_dim)
            .ok_or_else(|| "i2o2: w_out size overflow".to_string())?;
        if w1.len() != w1_n
            || s1.len() != hidden_dim
            || b1.len() != hidden_dim
            || w_res.len() != wres_n
            || s_res.len() != hidden_dim
            || b_res.len() != hidden_dim
            || w_out.len() != wout_n
            || s_out.len() != out_rows
            || b_out.len() != out_rows
        {
            return Err("i2o2: weight/scale/bias shape mismatch".to_string());
        }
        Ok(Self {
            version: 2,
            in_dim,
            hidden_dim,
            n_target_layers,
            n_experts,
            target_layers,
            w1,
            s1,
            b1,
            w_res,
            s_res,
            b_res,
            w_out,
            s_out,
            b_out,
        })
    }

    /// Parse and strictly validate an `I2O2` INT8 ResMLP sidecar binary buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 24 {
            return Err("i2o2: buffer truncated before header".to_string());
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        if magic != I2O2_MAGIC {
            return Err(format!(
                "i2o2: bad magic 0x{:08x} (expected 0x{:08x})",
                magic, I2O2_MAGIC
            ));
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if version == 0 || version > 2 {
            return Err(format!("i2o2: unsupported version {}", version));
        }
        let in_dim = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let hidden_dim = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
        let n_target_layers = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let n_experts = u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize;
        if in_dim == 0 || hidden_dim == 0 || n_target_layers == 0 || n_experts == 0 {
            return Err("i2o2: zero dimension in header".to_string());
        }
        let out_rows = n_target_layers
            .checked_mul(n_experts)
            .ok_or_else(|| "i2o2: out_rows overflow".to_string())?;
        let mut off = 24usize;

        let read_u32s = |buf: &[u8], cur: &mut usize, n: usize| -> Result<Vec<usize>, String> {
            let nb = n.checked_mul(4).ok_or_else(|| "i2o2: size overflow".to_string())?;
            let end = cur.checked_add(nb).ok_or_else(|| "i2o2: offset overflow".to_string())?;
            if buf.len() < end {
                return Err("i2o2: truncated u32 table".to_string());
            }
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let p = *cur + i * 4;
                v.push(u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]) as usize);
            }
            *cur = end;
            Ok(v)
        };
        let read_i8s = |buf: &[u8], cur: &mut usize, n: usize| -> Result<Vec<i8>, String> {
            let end = cur.checked_add(n).ok_or_else(|| "i2o2: offset overflow".to_string())?;
            if buf.len() < end {
                return Err("i2o2: truncated i8 weights".to_string());
            }
            let mut v = Vec::with_capacity(n);
            for &b in &buf[*cur..end] {
                v.push(b as i8);
            }
            *cur = end;
            Ok(v)
        };
        let read_f32s = |buf: &[u8], cur: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let nb = n.checked_mul(4).ok_or_else(|| "i2o2: size overflow".to_string())?;
            let end = cur.checked_add(nb).ok_or_else(|| "i2o2: offset overflow".to_string())?;
            if buf.len() < end {
                return Err("i2o2: truncated f32 vector".to_string());
            }
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let p = *cur + i * 4;
                v.push(f32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]));
            }
            *cur = end;
            Ok(v)
        };

        let target_layers = read_u32s(bytes, &mut off, n_target_layers)?;
        let w1_n = hidden_dim
            .checked_mul(in_dim)
            .ok_or_else(|| "i2o2: w1 overflow".to_string())?;
        let wres_n = hidden_dim
            .checked_mul(hidden_dim)
            .ok_or_else(|| "i2o2: w_res overflow".to_string())?;
        let wout_n = out_rows
            .checked_mul(hidden_dim)
            .ok_or_else(|| "i2o2: w_out overflow".to_string())?;

        let w1 = read_i8s(bytes, &mut off, w1_n)?;
        let s1 = read_f32s(bytes, &mut off, hidden_dim)?;
        let b1 = read_f32s(bytes, &mut off, hidden_dim)?;
        let w_res = read_i8s(bytes, &mut off, wres_n)?;
        let s_res = read_f32s(bytes, &mut off, hidden_dim)?;
        let b_res = read_f32s(bytes, &mut off, hidden_dim)?;
        let w_out = read_i8s(bytes, &mut off, wout_n)?;
        let s_out = read_f32s(bytes, &mut off, out_rows)?;
        let b_out = read_f32s(bytes, &mut off, out_rows)?;
        if off != bytes.len() {
            return Err(format!(
                "i2o2: trailing bytes after weights (parsed {} of {} bytes)",
                off,
                bytes.len()
            ));
        }

        Ok(Self {
            version,
            in_dim,
            hidden_dim,
            n_target_layers,
            n_experts,
            target_layers,
            w1,
            s1,
            b1,
            w_res,
            s_res,
            b_res,
            w_out,
            s_out,
            b_out,
        })
    }

    /// Serialize this predictor into canonical `I2O2` binary bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&I2O2_MAGIC.to_le_bytes());
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.hidden_dim as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_target_layers as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_experts as u32).to_le_bytes());
        for &l in &self.target_layers {
            out.extend_from_slice(&(l as u32).to_le_bytes());
        }
        let push_i8 = |dst: &mut Vec<u8>, src: &[i8]| {
            dst.extend(src.iter().map(|&x| x as u8));
        };
        let push_f32 = |dst: &mut Vec<u8>, src: &[f32]| {
            for &x in src {
                dst.extend_from_slice(&x.to_le_bytes());
            }
        };
        push_i8(&mut out, &self.w1);
        push_f32(&mut out, &self.s1);
        push_f32(&mut out, &self.b1);
        push_i8(&mut out, &self.w_res);
        push_f32(&mut out, &self.s_res);
        push_f32(&mut out, &self.b_res);
        push_i8(&mut out, &self.w_out);
        push_f32(&mut out, &self.s_out);
        push_f32(&mut out, &self.b_out);
        out
    }

    /// Zero-allocation INT8 ResMLP forward pass predicting `[n_target_layers * n_experts]` probabilities.
    pub fn predict_token(
        &self,
        h_in: &[f32],
        scratch_h1: &mut [f32],
        scratch_h2: &mut [f32],
        probs_out: &mut [f32],
    ) {
        let d = self.in_dim;
        let h = self.hidden_dim;
        let out_rows = self.n_target_layers.saturating_mul(self.n_experts);
        if h_in.len() < d
            || scratch_h1.len() < h
            || scratch_h2.len() < h
            || probs_out.len() < out_rows
        {
            return;
        }
        for r in 0..h {
            let row = &self.w1[r * d..(r + 1) * d];
            let mut acc = 0.0f32;
            for j in 0..d {
                acc += (row[j] as f32) * h_in[j];
            }
            let z = acc * self.s1[r] + self.b1[r];
            scratch_h1[r] = z / (1.0 + (-z).exp()); // SiLU
        }
        for r in 0..h {
            let row = &self.w_res[r * h..(r + 1) * h];
            let mut acc = 0.0f32;
            for j in 0..h {
                acc += (row[j] as f32) * scratch_h1[j];
            }
            let z = acc * self.s_res[r] + self.b_res[r];
            let res_act = z / (1.0 + (-z).exp());
            scratch_h2[r] = scratch_h1[r] + res_act;
        }
        for r in 0..out_rows {
            let row = &self.w_out[r * h..(r + 1) * h];
            let mut acc = 0.0f32;
            for j in 0..h {
                acc += (row[j] as f32) * scratch_h2[j];
            }
            let logit = acc * self.s_out[r] + self.b_out[r];
            probs_out[r] = 1.0 / (1.0 + (-logit).exp());
        }
    }
}

/// Scheduled asynchronous expert prefetch job emitted by `Ink2RoutingConveyor`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefetchExpertJob {
    pub layer_id: usize,
    pub target_idx: usize,
    pub expert_id: usize,
    pub p_any: f32,
    pub evict_bonus: f32,
    pub bytes: usize,
}

impl Default for PrefetchExpertJob {
    fn default() -> Self {
        Self {
            layer_id: 0,
            target_idx: 0,
            expert_id: 0,
            p_any: 0.0,
            evict_bonus: 0.0,
            bytes: 0,
        }
    }
}

/// Dual `I2O2` INT8 ResMLP + Zero-Config Online Prelude->Coda EMA expert routing conveyor
/// with union batch probability scoring, resident filtering, byte-budgeted + per-layer-capped
/// selection sorted by earliest layer deadline, and eviction bonus computation (zero hot-path alloc).
#[allow(dead_code)]
pub struct Ink2RoutingConveyor {
    predictor: Option<I2O2Predictor>,
    pub target_layers: Vec<usize>,
    pub n_experts: usize,
    pub n_prelude_keys: usize,
    pub max_batch_tokens: usize,
    coact_ema: Vec<f32>,
    ema_updates: u64,
    // Pre-allocated zero-alloc scratch buffers
    pred_h1: Vec<f32>,
    pred_h2: Vec<f32>,
    token_probs_scratch: Vec<f32>,
    p_any: Vec<f32>,
    p_sum: Vec<f32>,
    evict_bonus: Vec<f32>,
    candidates: Vec<PrefetchExpertJob>,
    layer_counts: Vec<usize>,
}

#[allow(dead_code)]
impl Ink2RoutingConveyor {
    pub fn new(
        target_layers: Vec<usize>,
        n_experts: usize,
        n_prelude_keys: usize,
        max_batch_tokens: usize,
    ) -> Self {
        let n_l = target_layers.len().max(1);
        let n_e = n_experts.max(1);
        let n_pk = n_prelude_keys.max(1);
        let max_t = max_batch_tokens.max(1);
        let le = n_l * n_e;
        Self {
            predictor: None,
            target_layers,
            n_experts: n_e,
            n_prelude_keys: n_pk,
            max_batch_tokens: max_t,
            coact_ema: vec![0.0f32; n_pk * le],
            ema_updates: 0,
            pred_h1: Vec::new(),
            pred_h2: Vec::new(),
            token_probs_scratch: vec![0.0f32; max_t * le],
            p_any: vec![0.0f32; le],
            p_sum: vec![0.0f32; le],
            evict_bonus: vec![0.0f32; le],
            candidates: Vec::with_capacity(le),
            layer_counts: vec![0usize; n_l],
        }
    }

    /// Attach a validated `I2O2` INT8 ResMLP sidecar predictor, resizing scratch once at load time.
    pub fn attach_i2o2(&mut self, pred: I2O2Predictor) -> Result<(), String> {
        if pred.n_experts != self.n_experts || pred.n_target_layers != self.target_layers.len() {
            return Err(format!(
                "i2o2: shape mismatch (pred L={} E={} vs conveyor L={} E={})",
                pred.n_target_layers,
                pred.n_experts,
                self.target_layers.len(),
                self.n_experts
            ));
        }
        self.pred_h1.resize(pred.hidden_dim, 0.0);
        self.pred_h2.resize(pred.hidden_dim, 0.0);
        self.predictor = Some(pred);
        Ok(())
    }

    /// Load and attach an `I2O2` sidecar predictor from disk.
    pub fn load_i2o2_file(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        let pred = I2O2Predictor::load_file(path)?;
        self.attach_i2o2(pred)
    }

    #[inline]
    pub fn has_i2o2(&self) -> bool {
        self.predictor.is_some()
    }

    /// Zero-config online Prelude->Coda EMA co-activation update (`ema = 0.70 * ema + 0.30 * hit`, zero alloc).
    pub fn observe_prelude_coda(
        &mut self,
        prelude_experts: &[usize],
        target_idx: usize,
        coda_experts: &[usize],
    ) {
        let n_l = self.target_layers.len();
        if target_idx >= n_l {
            return;
        }
        let n_e = self.n_experts;
        // Fast stack bitmask for up to 256 experts with direct linear fallback beyond 256
        let mut hit_bits = [0u64; 4];
        for &ce in coda_experts {
            if ce < 256 {
                hit_bits[ce >> 6] |= 1u64 << (ce & 63);
            }
        }
        let le = n_l * n_e;
        let l_off = target_idx * n_e;
        for &pe in prelude_experts {
            if pe >= self.n_prelude_keys {
                continue;
            }
            let base = pe * le + l_off;
            for e in 0..n_e {
                let is_hit = if e < 256 {
                    ((hit_bits[e >> 6] >> (e & 63)) & 1) != 0
                } else {
                    coda_experts.contains(&e)
                };
                let hit = if is_hit { 1.0f32 } else { 0.0f32 };
                let cell = &mut self.coact_ema[base + e];
                *cell = 0.70 * *cell + 0.30 * hit;
            }
        }
        self.ema_updates = self.ema_updates.saturating_add(1);
    }

    /// Query the current online EMA co-activation probability for `(prelude_key, target_idx, expert_id)`.
    #[inline]
    pub fn coactivation_prob(&self, prelude_key: usize, target_idx: usize, expert_id: usize) -> f32 {
        let n_l = self.target_layers.len();
        if prelude_key >= self.n_prelude_keys || target_idx >= n_l || expert_id >= self.n_experts {
            return 0.0;
        }
        self.coact_ema[prelude_key * (n_l * self.n_experts) + target_idx * self.n_experts + expert_id]
    }

    /// Predict per-`(target_idx, expert_id)` activation probabilities for one token (zero alloc).
    /// Uses the attached `I2O2` INT8 ResMLP when present and `h_in` is provided; otherwise uses
    /// the zero-config online Prelude->Coda EMA co-activation predictor via noisy-OR union.
    pub fn predict_token_probs(
        &mut self,
        h_in: Option<&[f32]>,
        prelude_experts: &[usize],
        probs_out: &mut [f32],
    ) {
        let n_l = self.target_layers.len();
        let n_e = self.n_experts;
        let le = n_l * n_e;
        if probs_out.len() < le {
            return;
        }
        if let (Some(ref pred), Some(h)) = (&self.predictor, h_in) {
            if h.len() >= pred.in_dim {
                pred.predict_token(h, &mut self.pred_h1, &mut self.pred_h2, &mut probs_out[..le]);
                return;
            }
        }
        // Online Prelude->Coda EMA noisy-OR union: p(l,e) = 1 - prod_{pe} (1 - ema[pe, l, e])
        for idx in 0..le {
            let mut prod_not = 1.0f32;
            for &pe in prelude_experts {
                if pe < self.n_prelude_keys {
                    let raw_p = self.coact_ema[pe * le + idx];
                    let p = if raw_p.is_finite() { raw_p.clamp(0.0, 1.0) } else { 0.0 };
                    prod_not *= 1.0 - p;
                }
            }
            probs_out[idx] = 1.0 - prod_not;
        }
    }

    /// Compute union batch probabilities `p_any(l, e) = 1 - prod_t (1 - p_{t,l,e})`,
    /// eviction bonus `evict_bonus = 2.0 * min(2.0, max(p_any, 0.5 * sum_t p_t))`,
    /// filter out resident experts via `resident_bitmap`, select within `byte_budget` & `max_per_layer`,
    /// and sort emitted prefetch jobs by **earliest layer deadline (`layer_id` ascending)** (zero alloc).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_prefetch_from_probs(
        &mut self,
        token_probs: &[f32],
        n_tokens: usize,
        resident_bitmap: &[u64],
        resident_words_per_layer: usize,
        expert_bytes: usize,
        byte_budget: usize,
        max_per_layer: usize,
        min_prob: f32,
        out_jobs: &mut [PrefetchExpertJob],
    ) -> usize {
        let n_l = self.target_layers.len();
        let n_e = self.n_experts;
        let le = n_l * n_e;
        if n_tokens == 0 || le == 0 || token_probs.len() < n_tokens * le {
            return 0;
        }

        self.candidates.clear();
        for l in 0..n_l {
            let layer_id = self.target_layers[l];
            for e in 0..n_e {
                let idx = l * n_e + e;
                let mut prod_not = 1.0f32;
                let mut sum_p = 0.0f32;
                for t in 0..n_tokens {
                    let raw_p = token_probs[t * le + idx];
                    let p = if raw_p.is_finite() { raw_p.clamp(0.0, 1.0) } else { 0.0 };
                    prod_not *= 1.0 - p;
                    sum_p += p;
                }
                let p_any = 1.0 - prod_not;
                let evict_bonus = 2.0 * p_any.max(0.5 * sum_p).min(2.0);
                self.p_any[idx] = p_any;
                self.p_sum[idx] = sum_p;
                self.evict_bonus[idx] = evict_bonus;

                let is_resident = if resident_words_per_layer > 0 {
                    let word_idx = l * resident_words_per_layer + (e >> 6);
                    word_idx < resident_bitmap.len()
                        && ((resident_bitmap[word_idx] >> (e & 63)) & 1) != 0
                } else {
                    false
                };
                if !is_resident && p_any >= min_prob {
                    self.candidates.push(PrefetchExpertJob {
                        layer_id,
                        target_idx: l,
                        expert_id: e,
                        p_any,
                        evict_bonus,
                        bytes: expert_bytes,
                    });
                }
            }
        }

        // Prioritize highest union probability first when filling byte budget & per-layer caps
        self.candidates.sort_unstable_by(|a, b| {
            b.p_any
                .total_cmp(&a.p_any)
                .then_with(|| a.layer_id.cmp(&b.layer_id))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });

        self.layer_counts.fill(0);
        let mut used_bytes = 0usize;
        let mut n_sel = 0usize;
        for &job in &self.candidates {
            if n_sel >= out_jobs.len() {
                break;
            }
            if max_per_layer > 0 && self.layer_counts[job.target_idx] >= max_per_layer {
                continue;
            }
            if used_bytes.saturating_add(job.bytes) > byte_budget {
                continue;
            }
            out_jobs[n_sel] = job;
            n_sel += 1;
            used_bytes += job.bytes;
            self.layer_counts[job.target_idx] += 1;
        }

        // Schedule DMA/NVMe prefetches in earliest-layer-deadline order (`layer_id` ascending)!
        out_jobs[..n_sel].sort_unstable_by(|a, b| {
            a.layer_id
                .cmp(&b.layer_id)
                .then_with(|| b.p_any.total_cmp(&a.p_any))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });
        n_sel
    }

    /// End-to-end batch prediction + prefetch planning using internal scratch (zero alloc).
    #[allow(clippy::too_many_arguments)]
    pub fn plan_prefetch_batch(
        &mut self,
        token_h: Option<&[&[f32]]>,
        token_prelude_experts: &[&[usize]],
        resident_bitmap: &[u64],
        resident_words_per_layer: usize,
        expert_bytes: usize,
        byte_budget: usize,
        max_per_layer: usize,
        min_prob: f32,
        out_jobs: &mut [PrefetchExpertJob],
    ) -> usize {
        let n_l = self.target_layers.len();
        let le = n_l * self.n_experts;
        let raw_n = if self.predictor.is_some() {
            token_h.map(|hs| hs.len()).unwrap_or(token_prelude_experts.len())
        } else {
            token_prelude_experts.len()
        };
        let n_tokens = raw_n.min(self.max_batch_tokens);
        if n_tokens == 0 || le == 0 {
            return 0;
        }
        // Predict each token directly into pre-allocated `token_probs_scratch`
        for t in 0..n_tokens {
            let h_opt = token_h.and_then(|hs| hs.get(t).copied());
            let base = t * le;
            if let (Some(ref pred), Some(h)) = (&self.predictor, h_opt) {
                if h.len() >= pred.in_dim {
                    pred.predict_token(
                        h,
                        &mut self.pred_h1,
                        &mut self.pred_h2,
                        &mut self.token_probs_scratch[base..base + le],
                    );
                    continue;
                }
            }
            let pre: &[usize] = token_prelude_experts.get(t).copied().unwrap_or(&[]);
            for idx in 0..le {
                let mut prod_not = 1.0f32;
                for &pe in pre {
                    if pe < self.n_prelude_keys {
                        let raw_p = self.coact_ema[pe * le + idx];
                        let p = if raw_p.is_finite() { raw_p.clamp(0.0, 1.0) } else { 0.0 };
                        prod_not *= 1.0 - p;
                    }
                }
                self.token_probs_scratch[base + idx] = 1.0 - prod_not;
            }
        }
        // Temporarily swap scratch out to satisfy borrow checker with zero allocation
        let scratch = std::mem::take(&mut self.token_probs_scratch);
        let n_sel = self.plan_prefetch_from_probs(
            &scratch,
            n_tokens,
            resident_bitmap,
            resident_words_per_layer,
            expert_bytes,
            byte_budget,
            max_per_layer,
            min_prob,
            out_jobs,
        );
        self.token_probs_scratch = scratch;
        n_sel
    }

    #[inline]
    pub fn last_p_any(&self, target_idx: usize, expert_id: usize) -> f32 {
        self.p_any[target_idx * self.n_experts + expert_id]
    }

    #[inline]
    pub fn last_evict_bonus(&self, target_idx: usize, expert_id: usize) -> f32 {
        self.evict_bonus[target_idx * self.n_experts + expert_id]
    }
}

/// Single `(token_idx, expert_id, weight)` route entry for multi-token verify batch grouping.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyRoute {
    pub token_idx: u16,
    pub expert_id: u16,
    pub weight: f32,
}

/// Compact zero-allocation multi-token group for a single MoE expert so its weights are loaded ONCE
/// across all tokens routing to it.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug)]
pub struct VerifyExpertGroup {
    pub expert_id: u16,
    pub is_resident: bool,
    pub count: u16,
    pub token_indices: [u16; MAX_VERIFY_ROUTES],
    pub weights: [f32; MAX_VERIFY_ROUTES],
}

impl Default for VerifyExpertGroup {
    fn default() -> Self {
        Self {
            expert_id: 0,
            is_resident: false,
            count: 0,
            token_indices: [0u16; MAX_VERIFY_ROUTES],
            weights: [0.0f32; MAX_VERIFY_ROUTES],
        }
    }
}

#[allow(dead_code)]
impl VerifyExpertGroup {
    #[inline]
    pub fn tokens(&self) -> &[u16] {
        &self.token_indices[..self.count as usize]
    }

    #[inline]
    pub fn weights(&self) -> &[f32] {
        &self.weights[..self.count as usize]
    }
}

/// Counts of resident-hit vs cold-miss expert groups emitted by `group_verify_expert_routes`.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyGroupSplit {
    pub resident_count: usize,
    pub cold_count: usize,
    pub total_groups: usize,
    pub processed_routes: usize,
    pub truncated: bool,
}

/// 256-bit bitmask multi-token expert grouping (zero heap allocation):
/// given up to `T * K <= 256` `(token_idx, expert_id, weight)` routes, builds per-expert `[u64; 4]`
/// bitmasks, splits resident hits (`out_groups[0..resident_count]`) vs cold misses
/// (`out_groups[resident_count..total_groups]`), and pops routes via `trailing_zeros()`.
#[allow(dead_code)]
pub fn group_verify_expert_routes(
    routes: &[VerifyRoute],
    resident_bitmap: &[u64],
    out_groups: &mut [VerifyExpertGroup],
) -> VerifyGroupSplit {
    let n = routes.len().min(MAX_VERIFY_ROUTES);
    if n == 0 || out_groups.is_empty() {
        return VerifyGroupSplit {
            resident_count: 0,
            cold_count: 0,
            total_groups: 0,
            processed_routes: 0,
            truncated: !routes.is_empty(),
        };
    }

    let mut uniq_experts = [0u16; MAX_VERIFY_ROUTES];
    let mut expert_masks = [[0u64; 4]; MAX_VERIFY_ROUTES];
    let mut n_uniq = 0usize;

    // O(1) stack-resident direct-mapped lookup for expert IDs < 256, linear fallback for >= 256
    let mut fast_seen = [0u64; 4];
    let mut fast_slot = [0u16; 256];

    for (r, route) in routes.iter().enumerate().take(n) {
        let eid = route.expert_id;
        let slot = if (eid as usize) < 256 {
            let e = eid as usize;
            let w = e >> 6;
            let b = 1u64 << (e & 63);
            if (fast_seen[w] & b) != 0 {
                fast_slot[e] as usize
            } else {
                let s = n_uniq;
                uniq_experts[s] = eid;
                expert_masks[s] = [0u64; 4];
                fast_seen[w] |= b;
                fast_slot[e] = s as u16;
                n_uniq += 1;
                s
            }
        } else {
            let mut found = None;
            for (s, &ue) in uniq_experts.iter().enumerate().take(n_uniq) {
                if ue == eid {
                    found = Some(s);
                    break;
                }
            }
            match found {
                Some(s) => s,
                None => {
                    let s = n_uniq;
                    uniq_experts[s] = eid;
                    expert_masks[s] = [0u64; 4];
                    n_uniq += 1;
                    s
                }
            }
        };
        expert_masks[slot][r >> 6] |= 1u64 << (r & 63);
    }

    let is_res = |eid: u16| -> bool {
        let e = eid as usize;
        let w = e >> 6;
        w < resident_bitmap.len() && ((resident_bitmap[w] >> (e & 63)) & 1) != 0
    };

    let mut out_idx = 0usize;
    let mut resident_count = 0usize;
    let mut cold_count = 0usize;
    let mut processed_routes = 0usize;

    for pass in 0..2 {
        let want_resident = pass == 0;
        for u in 0..n_uniq {
            if out_idx >= out_groups.len() {
                break;
            }
            let eid = uniq_experts[u];
            let res = is_res(eid);
            if res != want_resident {
                continue;
            }
            let grp = &mut out_groups[out_idx];
            grp.expert_id = eid;
            grp.is_resident = res;
            grp.count = 0;

            for word_i in 0..4 {
                let mut mask = expert_masks[u][word_i];
                let base_r = word_i * 64;
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let r = base_r + bit;
                    let c = grp.count as usize;
                    grp.token_indices[c] = routes[r].token_idx;
                    grp.weights[c] = routes[r].weight;
                    grp.count += 1;
                }
            }
            processed_routes += grp.count as usize;
            out_idx += 1;
            if want_resident {
                resident_count += 1;
            } else {
                cold_count += 1;
            }
        }
    }

    VerifyGroupSplit {
        resident_count,
        cold_count,
        total_groups: resident_count + cold_count,
        processed_routes,
        truncated: processed_routes < routes.len(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64 PRNG for zero-dependency tests.
    fn next_f32(state: &mut u64) -> f32 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        let u = ((x >> 40) as f32) / ((1u32 << 24) as f32);
        u * 2.0 - 1.0
    }

    /// Build a non-trivial full-rank orthonormal matrix `Q` of size `dim x dim` (dim power of 2)
    /// via normalized Walsh-Hadamard + random sign flips so `P = Q` and `R = Q^T` satisfies `R * P = I`
    /// while mixing K and V channels non-trivially (catches any transpose / offset bug!).
    fn make_orthonormal_basis(
        kvd: usize,
        mu_k: Vec<f32>,
        mu_v: Vec<f32>,
        seed: u64,
    ) -> Ink2LatentVisitBasis {
        let dim = 2 * kvd;
        assert!(dim.is_power_of_two() && dim % LATENT_GROUP_SIZE == 0);
        let mut rng = seed;
        let mut signs_l = vec![1.0f32; dim];
        let mut signs_r = vec![1.0f32; dim];
        for i in 0..dim {
            signs_l[i] = if next_f32(&mut rng) >= 0.0 { 1.0 } else { -1.0 };
            signs_r[i] = if next_f32(&mut rng) >= 0.0 { 1.0 } else { -1.0 };
        }
        let inv_sqrt = 1.0 / (dim as f32).sqrt();
        let mut p = vec![0.0f32; dim * dim];
        let mut r = vec![0.0f32; dim * dim];
        for row in 0..dim {
            for col in 0..dim {
                let parity = ((row & col).count_ones() & 1) as i32;
                let h = if parity == 0 { 1.0 } else { -1.0 };
                let val = h * inv_sqrt * signs_l[row] * signs_r[col];
                p[row * dim + col] = val;
                r[col * dim + row] = val; // R = P^T (non-symmetric because signs_l != signs_r)
            }
        }
        let mut mu = Vec::with_capacity(dim);
        mu.extend_from_slice(&mu_k);
        mu.extend_from_slice(&mu_v);
        Ink2LatentVisitBasis::from_raw(kvd, dim, &mu, &p, &r).unwrap()
    }

    #[test]
    fn fp8_e4m3_branchless_f16_unpack_is_bit_exact() {
        for b in 0u8..=255u8 {
            if (b & 0x7f) == 0x7f {
                continue; // NaN codes are never emitted by f32_to_fp8_e4m3
            }
            let ref_v = simd_q8::fp8_e4m3_to_f32(b);
            let h16 = fp8_e4m3_to_f16_x256_bits(b);
            let fast_v = simd::f16_to_f32(h16) * 256.0;
            assert_eq!(
                ref_v.to_bits(),
                fast_v.to_bits(),
                "mismatch at fp8 byte 0x{:02x}: ref={} fast={}",
                b,
                ref_v,
                fast_v
            );
            // Round-trip encode/decode on exact representable values
            if ref_v != 0.0 {
                let re_enc = f32_to_fp8_e4m3(ref_v);
                assert_eq!(re_enc, b, "round-trip failed for 0x{:02x} ({})", b, ref_v);
            }
        }
    }

    #[test]
    fn ink2lat2_binary_roundtrip_and_visit_mask() {
        let kvd = 32;
        let id = Ink2LatentVisitBasis::identity(kvd).unwrap();
        let basis = Ink2LatentBasis::from_identity_or_basis(kvd, vec![id; 8], INK2_DEFAULT_VISIT_MASK).unwrap();
        let bytes = basis.to_bytes();
        let parsed = Ink2LatentBasis::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.dim, 64);
        assert_eq!(parsed.kvd, 32);
        assert_eq!(parsed.visits.len(), 8);
        assert_eq!(parsed.visit_mask, 0x3f);
        // First 6 global visits compressed, late visits 47 & 23 remain native dense
        for &slot in &[5usize, 11, 17, 29, 35, 41] {
            assert!(parsed.compressed_visit_index_for_slot(slot).is_some());
        }
        assert!(parsed.compressed_visit_index_for_slot(47).is_none());
        assert!(parsed.compressed_visit_index_for_slot(23).is_none());
        assert!(parsed.compressed_visit_index_for_slot(0).is_none());

        // File round-trip test using PID-unique temp file
        let tmp_path = std::env::temp_dir().join(format!(
            "nanojsllm_test_ink2lat2_{}.bin",
            std::process::id()
        ));
        std::fs::write(&tmp_path, &bytes).unwrap();
        let from_file = Ink2LatentBasis::load_file(&tmp_path).unwrap();
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(from_file.visits.len(), 8);
        assert_eq!(from_file.visits[0].rank, 64);
    }

    #[test]
    fn ink2_latent_gqa_matches_dense_fp32_with_mu_and_sink() {
        let h_kv = 2usize;
        let h_cnt = 4usize; // GQA 2x
        let hd = 32usize;
        let kvd = h_kv * hd; // 64 -> dim = 128, rank = 128
        let seq_len = 48usize;
        let n_rel = 4usize;
        let n_extent = 64usize;
        let mut rng = 0x5EED_1234_ABCD_9876u64;

        // Non-zero mu_k and mu_v to rigorously test exact sink shift & non-sink mu_v restoration
        let mu_k: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 1.5).collect();
        let mu_v: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 2.0).collect();
        let visit_basis = make_orthonormal_basis(kvd, mu_k, mu_v, 0xCAFE_BABE_0001);

        let mut dense_kv = KvSlot::new(seq_len, h_kv, hd, false);
        let mut lat_f32 = Ink2LatentCache::new(seq_len, 2 * kvd, h_cnt, h_kv, hd, LatentFmt::F32);
        let mut lat_fp8 = Ink2LatentCache::new(seq_len, 2 * kvd, h_cnt, h_kv, hd, LatentFmt::Fp8E4M3);
        let mut lat_i8 = Ink2LatentCache::new(seq_len, 2 * kvd, h_cnt, h_kv, hd, LatentFmt::Int8);

        for t in 0..seq_len {
            let k: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 1.2).collect();
            let v: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 1.2).collect();
            dense_kv.write(t, &k, &v);
            let _ = lat_f32.push_kv_latent(&visit_basis, t, &k, &v);
            let _ = lat_fp8.push_kv_latent(&visit_basis, t, &k, &v);
            let _ = lat_i8.push_kv_latent(&visit_basis, t, &k, &v);
        }

        let q: Vec<f32> = (0..h_cnt * hd).map(|_| next_f32(&mut rng) * 1.5).collect();
        let r: Vec<f32> = (0..h_cnt * n_rel).map(|_| next_f32(&mut rng) * 0.5).collect();
        let rel_bias: Vec<f32> = (0..n_extent * n_rel).map(|_| next_f32(&mut rng) * 0.4).collect();
        // Mix positive (strong sink mass) and negative (weak sink mass) sinks!
        let sinks = vec![3.5f32, -2.0f32, 1.25f32, 5.0f32];

        let mut out_dense = vec![0.0f32; h_cnt * hd];
        let mut out_f32 = vec![0.0f32; h_cnt * hd];
        let mut out_fp8 = vec![0.0f32; h_cnt * hd];
        let mut out_i8 = vec![0.0f32; h_cnt * hd];

        let pos = seq_len - 1;
        ink_attn_parallel(
            &dense_kv,
            pos,
            h_cnt,
            h_kv,
            hd,
            &q,
            &r,
            &sinks,
            Some(&rel_bias),
            n_rel,
            n_extent,
            0,
            &mut out_dense,
        );
        lat_f32.attend_latent_gqa(
            &visit_basis,
            pos,
            &q,
            &r,
            &sinks,
            Some(&rel_bias),
            n_rel,
            n_extent,
            &mut out_f32,
        );
        lat_fp8.attend_latent_gqa(
            &visit_basis,
            pos,
            &q,
            &r,
            &sinks,
            Some(&rel_bias),
            n_rel,
            n_extent,
            &mut out_fp8,
        );
        lat_i8.attend_latent_gqa(
            &visit_basis,
            pos,
            &q,
            &r,
            &sinks,
            Some(&rel_bias),
            n_rel,
            n_extent,
            &mut out_i8,
        );

        let max_diff_f32 = out_dense
            .iter()
            .zip(out_f32.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_fp8 = out_dense
            .iter()
            .zip(out_fp8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_diff_i8 = out_dense
            .iter()
            .zip(out_i8.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);

        assert!(
            max_diff_f32 < 1e-4,
            "F32 latent GQA max abs diff too large: {}",
            max_diff_f32
        );
        assert!(
            max_diff_fp8 < 5e-2,
            "FP8 E4M3 latent GQA max abs diff too large: {}",
            max_diff_fp8
        );
        assert!(
            max_diff_i8 < 2e-2,
            "INT8 latent GQA max abs diff too large: {}",
            max_diff_i8
        );
    }

    #[test]
    fn cisa_exact_lse_rerank_and_logit_reuse_retrieves_planted_needle() {
        let h_kv = 1usize;
        let h_cnt = 2usize;
        let hd = 32usize;
        let kvd = h_kv * hd; // 32 -> dim = 64, rank = 64
        let total_tokens = 384usize; // 6 chunks of 64 tokens
        let win = 64usize; // chunk 5 is local dense window; chunks 0..5 are older (0=anchor, 1..5=candidates)
        let topk = 1usize; // shortlist = 2*1 + anchor(0) = 3 chunks; winners = anchor(0) + top-1 = 2 chunks
        let needle_chunk = 3usize;
        let needle_pos = needle_chunk * CISA_BLK + 27; // inside sub-block 1 of chunk 3

        let mut rng = 0xD00D_F00D_1357_2468u64;
        let mu_k: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 0.4).collect();
        let mu_v: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 0.4).collect();
        let visit_basis = make_orthonormal_basis(kvd, mu_k, mu_v, 0x9988_7766_5544);

        let mut cache = Ink2LatentCache::new(total_tokens, 2 * kvd, h_cnt, h_kv, hd, LatentFmt::Fp8E4M3);
        let mut cisa = CisaSparseIndex::new(total_tokens, 2 * kvd, win, topk);

        let needle_k: Vec<f32> = (0..kvd).map(|i| if i % 2 == 0 { 3.5 } else { -3.5 }).collect();
        let needle_v: Vec<f32> = (0..kvd).map(|i| (i as f32) * 0.25 - 4.0).collect();
        // Decoy chunk 2: every token in sub-block 0 has moderate alignment (0.18 * needle_k),
        // giving a HIGHER coarse sub-block mean than chunk 3's single needle (1/16 = 0.0625 * needle_k),
        // so chunk 2 ranks #1 coarsely while chunk 3 ranks #2 into the 2*topk=2 shortlist —
        // then EXACT LSE rerank MUST flip them and select chunk 3!
        let decoy_chunk = 2usize;
        let decoy_k: Vec<f32> = needle_k.iter().map(|&x| x * 0.18).collect();
        let decoy_v: Vec<f32> = (0..kvd).map(|i| -0.5 + (i as f32) * 0.01).collect();

        for t in 0..total_tokens {
            let (k, v) = if t == needle_pos {
                (needle_k.clone(), needle_v.clone())
            } else if t >= decoy_chunk * CISA_BLK && t < decoy_chunk * CISA_BLK + CISA_SUB {
                (decoy_k.clone(), decoy_v.clone())
            } else {
                // Background tokens with small random keys/values
                let k: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 0.12).collect();
                let v: Vec<f32> = (0..kvd).map(|_| next_f32(&mut rng) * 0.25).collect();
                (k, v)
            };
            let lat_row = cache.push_kv_latent(&visit_basis, t, &k, &v);
            cisa.update_chunk_means(lat_row, t);
        }

        // Query aligned with planted needle_k
        let mut q = vec![0.0f32; h_cnt * hd];
        for h in 0..h_cnt {
            q[h * hd..(h + 1) * hd].copy_from_slice(&needle_k);
        }
        let sinks = vec![-2.0f32; h_cnt];
        let pos = total_tokens - 1;

        let mut out_full = vec![0.0f32; h_cnt * hd];
        let mut out_cisa = vec![0.0f32; h_cnt * hd];
        cache.attend_latent_gqa(&visit_basis, pos, &q, &[], &sinks, None, 0, 0, &mut out_full);
        cisa.attend_cisa_sparse(&cache, &visit_basis, pos, &q, &[], &sinks, None, 0, 0, &mut out_cisa);

        // Verify planted needle chunk 3 was retrieved alongside anchor chunk 0
        assert!(
            cisa.last_selected_chunks().contains(&0),
            "anchor chunk 0 must always be selected"
        );
        assert!(
            cisa.last_selected_chunks().contains(&needle_chunk),
            "planted needle chunk {} must be selected, got {:?}",
            needle_chunk,
            cisa.last_selected_chunks()
        );

        // Verify cached exact logit reuse: dot_token evals == shortlist_chunks * 64 + local_win
        // (ZERO recomputation for winning chunks!)
        let expected_dots = (1 + 2 * topk) * CISA_BLK + win;
        assert_eq!(
            cisa.last_dot_evals(),
            expected_dots,
            "expected {} dot evals (shortlist + local window, zero winner recompute), got {}",
            expected_dots,
            cisa.last_dot_evals()
        );

        // High accuracy vs full latent scan
        let max_diff = out_full
            .iter()
            .zip(out_cisa.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-3,
            "CISA output diverged from full latent scan on needle task: max_diff={}",
            max_diff
        );
    }

    #[test]
    fn routing_conveyor_i2o2_ema_budget_deadline_evict_and_bitmask_grouping() {
        // 1. I2O2 INT8 ResMLP binary serialization & forward validation
        let target_layers = vec![12usize, 6, 18]; // intentionally unsorted to test earliest-deadline sort!
        let n_l = target_layers.len();
        let n_e = 8usize;
        let in_dim = 4usize;
        let hidden_dim = 4usize;
        let out_rows = n_l * n_e;
        let pred = I2O2Predictor::from_quantized_parts(
            in_dim,
            hidden_dim,
            target_layers.clone(),
            n_e,
            vec![1i8; hidden_dim * in_dim],
            vec![0.25f32; hidden_dim],
            vec![0.1f32; hidden_dim],
            vec![1i8; hidden_dim * hidden_dim],
            vec![0.1f32; hidden_dim],
            vec![0.0f32; hidden_dim],
            vec![1i8; out_rows * hidden_dim],
            vec![0.1f32; out_rows],
            vec![0.0f32; out_rows],
        )
        .unwrap();
        let bytes = pred.to_bytes();
        let parsed = I2O2Predictor::from_bytes(&bytes).unwrap();
        assert_eq!(parsed.n_target_layers, n_l);
        assert_eq!(parsed.n_experts, n_e);

        // 2. Online Prelude->Coda EMA co-activation (ema = 0.70 * ema + 0.30 * hit)
        let mut conv = Ink2RoutingConveyor::new(target_layers.clone(), n_e, n_e, 4);
        assert!(!conv.has_i2o2());
        conv.observe_prelude_coda(&[2], 1, &[5]); // hit -> 0.30
        assert!((conv.coactivation_prob(2, 1, 5) - 0.30).abs() < 1e-6);
        conv.observe_prelude_coda(&[2], 1, &[5]); // hit -> 0.70*0.30 + 0.30 = 0.51
        assert!((conv.coactivation_prob(2, 1, 5) - 0.51).abs() < 1e-6);
        conv.observe_prelude_coda(&[2], 1, &[3]); // miss for 5 -> 0.70*0.51 = 0.357
        assert!((conv.coactivation_prob(2, 1, 5) - 0.357).abs() < 1e-6);

        // 3. Union batch probability, resident filtering, byte budget, per-layer cap,
        //    earliest-deadline sorting, and eviction bonus
        let n_tokens = 3usize;
        let mut probs = vec![0.0f32; n_tokens * n_l * n_e];
        let set_p = |buf: &mut [f32], t: usize, l: usize, e: usize, val: f32| {
            buf[t * (n_l * n_e) + l * n_e + e] = val;
        };
        // (target_idx=0, layer_id=12, e=1): p = [0.5, 0.5, 0.5] -> p_any = 1 - 0.125 = 0.875, sum = 1.5
        set_p(&mut probs, 0, 0, 1, 0.5);
        set_p(&mut probs, 1, 0, 1, 0.5);
        set_p(&mut probs, 2, 0, 1, 0.5);
        // (target_idx=1, layer_id=6, e=2): p = [0.8, 0.9, 0.9] -> p_any = 0.998, sum = 2.6 -> 0.5*sum = 1.3 -> bonus = 2.6
        set_p(&mut probs, 0, 1, 2, 0.8);
        set_p(&mut probs, 1, 1, 2, 0.9);
        set_p(&mut probs, 2, 1, 2, 0.9);
        // (target_idx=1, layer_id=6, e=3): p = [0.7, 0.0, 0.0] -> p_any = 0.7 (should be blocked by max_per_layer=1!)
        set_p(&mut probs, 0, 1, 3, 0.7);
        // (target_idx=2, layer_id=18, e=4): p = [0.95, 0.95, 0.95] -> resident! MUST be filtered out of prefetch
        set_p(&mut probs, 0, 2, 4, 0.95);
        set_p(&mut probs, 1, 2, 4, 0.95);
        set_p(&mut probs, 2, 2, 4, 0.95);
        // (target_idx=2, layer_id=18, e=6): p = [0.6, 0.0, 0.0] -> p_any = 0.6 (dropped by byte_budget = 2 * 1024!)
        set_p(&mut probs, 0, 2, 6, 0.6);

        // Resident bitmap: 1 u64 per target layer; mark (target_idx=2, e=4) resident
        let resident_bitmap = [0u64, 0u64, 1u64 << 4];
        let mut jobs = [PrefetchExpertJob::default(); 8];
        let n_jobs = conv.plan_prefetch_from_probs(
            &probs,
            n_tokens,
            &resident_bitmap,
            1,
            1024,
            2048, // budget fits at most 2 experts
            1,    // max 1 per layer
            0.1,
            &mut jobs,
        );
        assert_eq!(n_jobs, 2);
        // Earliest deadline first: layer 6 MUST precede layer 12!
        assert_eq!(jobs[0].layer_id, 6);
        assert_eq!(jobs[0].expert_id, 2);
        assert!((jobs[0].p_any - 0.998).abs() < 1e-5);
        assert!((jobs[0].evict_bonus - 2.6).abs() < 1e-5);
        assert_eq!(jobs[1].layer_id, 12);
        assert_eq!(jobs[1].expert_id, 1);
        assert!((jobs[1].p_any - 0.875).abs() < 1e-5);
        assert!((jobs[1].evict_bonus - (2.0 * 0.875)).abs() < 1e-5);
        // Resident expert (target_idx=2, e=4) still gets its eviction bonus (2 * min(2, 0.5*2.85) = 2.85)
        assert!((conv.last_evict_bonus(2, 4) - 2.85).abs() < 1e-5);

        // Attach I2O2 and verify batch prediction executes cleanly with zero panics
        conv.attach_i2o2(parsed).unwrap();
        assert!(conv.has_i2o2());
        let h0 = [0.5f32, -0.25, 0.75, 1.0];
        let hs: [&[f32]; 1] = [&h0];
        let pres: [&[usize]; 1] = [&[2usize]];
        let n_i2o2_jobs = conv.plan_prefetch_batch(
            Some(&hs),
            &pres,
            &resident_bitmap,
            1,
            1024,
            4096,
            2,
            0.1,
            &mut jobs,
        );
        assert!(n_i2o2_jobs > 0);
        for w in jobs[..n_i2o2_jobs].windows(2) {
            assert!(w[0].layer_id <= w[1].layer_id, "jobs must be sorted by earliest layer deadline");
        }

        // 4. 64-Bit Bitmask Multi-Token Expert Grouping (`group_verify_expert_routes`)
        // 4 tokens x 2 experts = 8 routes with overlapping experts across tokens
        let routes = [
            VerifyRoute { token_idx: 0, expert_id: 7, weight: 0.6 },
            VerifyRoute { token_idx: 0, expert_id: 3, weight: 0.4 },
            VerifyRoute { token_idx: 1, expert_id: 3, weight: 0.5 },
            VerifyRoute { token_idx: 1, expert_id: 70, weight: 0.5 },
            VerifyRoute { token_idx: 2, expert_id: 7, weight: 0.8 },
            VerifyRoute { token_idx: 2, expert_id: 70, weight: 0.2 },
            VerifyRoute { token_idx: 3, expert_id: 3, weight: 0.9 },
            VerifyRoute { token_idx: 3, expert_id: 300, weight: 0.1 }, // tests >= 256 fallback
        ];
        // Mark experts 3 and 70 resident; experts 7 and 300 are cold misses
        let res_bm = [1u64 << 3, 1u64 << (70 - 64)];
        let mut groups = [VerifyExpertGroup::default(); 8];
        let split = group_verify_expert_routes(&routes, &res_bm, &mut groups);
        assert_eq!(split.resident_count, 2);
        assert_eq!(split.cold_count, 2);
        assert_eq!(split.total_groups, 4);

        // Resident hits come first (experts 3 and 70)
        for g in &groups[..split.resident_count] {
            assert!(g.is_resident);
            if g.expert_id == 3 {
                assert_eq!(g.tokens(), &[0, 1, 3]);
                assert_eq!(g.weights(), &[0.4, 0.5, 0.9]);
            } else if g.expert_id == 70 {
                assert_eq!(g.tokens(), &[1, 2]);
                assert_eq!(g.weights(), &[0.5, 0.2]);
            } else {
                panic!("unexpected resident expert {}", g.expert_id);
            }
        }
        // Cold misses follow (experts 7 and 300)
        for g in &groups[split.resident_count..split.total_groups] {
            assert!(!g.is_resident);
            if g.expert_id == 7 {
                assert_eq!(g.tokens(), &[0, 2]);
                assert_eq!(g.weights(), &[0.6, 0.8]);
            } else if g.expert_id == 300 {
                assert_eq!(g.tokens(), &[3]);
                assert_eq!(g.weights(), &[0.1]);
            } else {
                panic!("unexpected cold expert {}", g.expert_id);
            }
        }
    }

    #[test]
    fn red_team_ink_regressions() {
        // INK-2: Subnormal FP8 E4M3fn exact round-to-nearest-even (RNE)
        assert_eq!(f32_to_fp8_e4m3(0.5 / 512.0), 0x00, "0.5 ulp ties to even 0");
        assert_eq!(f32_to_fp8_e4m3(1.5 / 512.0), 0x02, "1.5 ulp ties to even 2");
        assert_eq!(f32_to_fp8_e4m3(2.5 / 512.0), 0x02, "2.5 ulp ties to even 2");
        assert_eq!(f32_to_fp8_e4m3(7.5 / 512.0), 0x08, "7.5 ulp ties to even 8 (min normal)");

        // INK-3: Reject non-finite basis entries and trailing bytes in INK2LAT2
        let kvd = 32usize;
        let id = Ink2LatentVisitBasis::identity(kvd).unwrap();
        let mut bad_mu = vec![0.0f32; 2 * kvd];
        bad_mu[0] = f32::NAN;
        assert!(Ink2LatentVisitBasis::from_raw(kvd, 2 * kvd, &bad_mu, &id.p, &vec![0.0f32; 4 * kvd * kvd]).is_err());
        let basis = Ink2LatentBasis::from_identity_or_basis(kvd, vec![id; 1], 0x01).unwrap();
        let mut trailing = basis.to_bytes();
        trailing.push(0xAA);
        assert!(Ink2LatentBasis::from_bytes(&trailing).is_err(), "INK-3: trailing bytes must fail");

        // INK-4 & INK-5: CISA truncate, ring wraparound skips overwritten chunk 0, dynamic topk growth
        let h_kv = 1usize;
        let h_cnt = 1usize;
        let hd = 32usize;
        let cap = 256usize; // 4 chunks of 64
        let rank = 2 * kvd; // 64
        let visit_basis = Ink2LatentVisitBasis::identity(kvd).unwrap();
        let mut cache = Ink2LatentCache::new(cap, rank, h_cnt, h_kv, hd, LatentFmt::F32);
        let mut cisa = CisaSparseIndex::new(512, rank, 64, 1);
        for t in 0..320usize {
            let k = vec![(t as f32) * 0.01; kvd];
            let v = vec![1.0f32; kvd];
            let lat = cache.push_kv_latent(&visit_basis, t, &k, &v);
            cisa.update_chunk_means(lat, t);
        }
        // Grow topk dynamically beyond initial capacity to verify exact_logits resize guard
        cisa.topk = 4;
        let q = vec![1.0f32; hd];
        let sinks = vec![0.0f32; h_cnt];
        let mut out = vec![0.0f32; hd];
        cisa.attend_cisa_sparse(&cache, &visit_basis, 319, &q, &[], &sinks, None, 0, 0, &mut out);
        assert!(
            !cisa.last_selected_chunks().contains(&0),
            "INK-5: overwritten chunk 0 must be skipped after ring wraparound, got {:?}",
            cisa.last_selected_chunks()
        );
        assert!(out.iter().all(|v| v.is_finite()));
        // Test CISA truncate recomputing partial tail sub-block
        cisa.truncate(70, &cache);
        assert_eq!(cisa.sub_counts[4], 6, "INK-4: partial tail sub-block count must be 70 % 16 = 6");
        assert_eq!(cisa.sub_counts[5], 0, "INK-4: stale sub-blocks beyond new_len must be cleared");

        // INK-6 & INK-7: I2O2 trailing bytes & RoutingConveyor I2O2 batch with empty prelude slice + NaN guard
        let pred = I2O2Predictor::from_quantized_parts(
            2, 2, vec![4], 2,
            vec![1; 4], vec![0.5; 2], vec![0.0; 2],
            vec![1; 4], vec![0.5; 2], vec![0.0; 2],
            vec![1; 4], vec![0.5; 2], vec![0.0; 2],
        ).unwrap();
        let mut pbytes = pred.to_bytes();
        pbytes.push(0);
        assert!(I2O2Predictor::from_bytes(&pbytes).is_err(), "INK-6: trailing bytes must fail");
        let mut conv = Ink2RoutingConveyor::new(vec![4], 2, 2, 4);
        conv.attach_i2o2(pred).unwrap();
        let h0 = [1.0f32, 1.0];
        let h1 = [0.5f32, 0.5];
        let hs: [&[f32]; 2] = [&h0, &h1];
        let mut jobs = [PrefetchExpertJob::default(); 4];
        let nj = conv.plan_prefetch_batch(Some(&hs), &[], &[0u64], 1, 64, 256, 2, 0.0, &mut jobs);
        assert!(nj > 0, "INK-7: plan_prefetch_batch must derive n_tokens from token_h when predictor attached");
        let mut tiny_out = [0.0f32; 1];
        conv.predict_token_probs(Some(&h0), &[], &mut tiny_out); // must not panic
        let nan_probs = [f32::NAN, 0.8f32];
        let nj2 = conv.plan_prefetch_from_probs(&nan_probs, 1, &[0u64], 1, 64, 256, 2, 0.5, &mut jobs);
        assert_eq!(nj2, 1);
        assert_eq!(jobs[0].expert_id, 1);

        // INK-8: 256-route grouping (DFlash-2 T=16, K=8 -> 128 routes) + truncation telemetry
        let mut routes128 = Vec::with_capacity(128);
        for t in 0..16u16 {
            for k in 0..8u16 {
                routes128.push(VerifyRoute {
                    token_idx: t,
                    expert_id: (t + k) % 12,
                    weight: 0.125,
                });
            }
        }
        let mut groups = vec![VerifyExpertGroup::default(); 16];
        let split128 = group_verify_expert_routes(&routes128, &[0b10101u64], &mut groups);
        assert_eq!(split128.processed_routes, 128, "INK-8: must group all 128 routes without dropping");
        assert!(!split128.truncated);

        // Over-capacity (>256 routes) must report truncated=true cleanly
        let mut routes270 = Vec::with_capacity(270);
        for i in 0..270u16 {
            routes270.push(VerifyRoute { token_idx: i, expert_id: i % 4, weight: 0.25 });
        }
        let split270 = group_verify_expert_routes(&routes270, &[0u64], &mut groups);
        assert_eq!(split270.processed_routes, MAX_VERIFY_ROUTES);
        assert!(split270.truncated, "INK-8: >256 routes must report truncated=true");
    }
}
