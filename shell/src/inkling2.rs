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
            if !cuda_gpu::dtype_gpu_supported(m.dtype) && m.dtype != 40 {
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
            let dt_ok = (ly.gate_up_exps.dtype == 40 && ly.down_exps.dtype == 40)
                || (ly.gate_up_exps.dtype == 8 && ly.down_exps.dtype == 8);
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
                *v = (*v * inv).tanh() * cap;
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

        // Write head-major KV & run GQA-fused multi-head RelBias+Sink Attention
        let t_kv0 = if sess.prof_on { Some(std::time::Instant::now()) } else { None };
        let kv_slot = &mut sess.kv_slots[slot];
        kv_slot.write(pos, &sess.k[..kv_dim], &sess.v[..kv_dim]);
        let n_extent = if is_swa { self.swa_win } else { self.rel_extent };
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
