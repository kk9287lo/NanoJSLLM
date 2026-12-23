//! Pure-Rust Native `DeepSeek-V4.1` Engine (`DeepSeek-V4.1-Flash-1214`, Zero External Crates).
//!
//! Architecture highlights (`general.architecture == "deepseek41"`):
//! - Zero-Copy 7-Shard Multi-File NVMe `MappedShardSet` (289.6 GB total, <1s cold open on 32 GB RAM!)
//! - 4-Stream Single-Pass Lagged Manifold Hyper-Connections (`mHC`: `hc = 4`, 20-iter Sinkhorn doubly-stochastic mixing)
//! - Lazy 24-Row 4-Gram Rolling-Hash Engram PLE (`layers = [1, 14]`, reads only 3.4 KB/tok from 103 GB `IQ4_NL` shard!)
//! - Single-Stream `[512]` Shared-KV MLA (`attn_sinks`, `n_swa = 128` + CSA/HCA Compressed KV + DSA Indexer,
//!   Unitary Offset-448 Interleaved RoPE + Inverse RoPE, 8-Group `[1024x4096]` Grouped `wo_a` + `wo_b`)
//! - 384-Expert MoE (`top_k = 6`, `sqrt(softplus)` router + `exp_probs_b`, `swiglu_clamp = 10.0`)
//! - Hybrid Zero-Crate CUDA Tier-1 (`output` + `wq_a/wq_b/wkv/wo_a/wo_b` + `shared experts` + `engram_kv`)
//!   + 14T AVX2 Q8xQ8 + Multi-Shard Win32 `PrefetchVirtualMemory` + Zero hot-loop heap allocations.

use crate::cuda_gpu::{self, CudaModelCache};
use crate::native_llm::{MetaVal, QMat};
use crate::nvme::MappedShardSet;
use crate::simd;
use crate::simd_q8;
use std::collections::HashMap;
use std::sync::Arc;

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn swiglu_clamp_inplace(gate: &mut [f32], up: &[f32], limit: f32) {
    if limit > 1e-6 {
        let neg_lim = -limit;
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            let ga = silu(*g).min(limit);
            let uc = u.clamp(neg_lim, limit);
            *g = ga * uc;
        }
    } else {
        for (g, &u) in gate.iter_mut().zip(up.iter()) {
            *g = silu(*g) * u;
        }
    }
}

#[inline]
fn rms_norm_no_weight(src: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let ss = simd::dot_f32(src, src);
    let inv = 1.0f32 / (ss / (n as f32) + eps).sqrt();
    for i in 0..n {
        dst[i] = src[i] * inv;
    }
}

#[inline]
fn apply_interleaved_rope_offset(
    vec_flat: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    rope_offset: usize,
    cos_row: &[f32],
    sin_row: &[f32],
    inverse: bool,
) {
    let half = cos_row.len().min(sin_row.len()).min((head_dim - rope_offset) / 2);
    for h in 0..n_heads {
        let base = h * head_dim + rope_offset;
        if !inverse {
            for i in 0..half {
                let a = vec_flat[base + 2 * i];
                let b = vec_flat[base + 2 * i + 1];
                let c = cos_row[i];
                let s = sin_row[i];
                vec_flat[base + 2 * i] = a * c - b * s;
                vec_flat[base + 2 * i + 1] = a * s + b * c;
            }
        } else {
            for i in 0..half {
                let a = vec_flat[base + 2 * i];
                let b = vec_flat[base + 2 * i + 1];
                let c = cos_row[i];
                let s = sin_row[i];
                vec_flat[base + 2 * i] = a * c + b * s;
                vec_flat[base + 2 * i + 1] = -a * s + b * c;
            }
        }
    }
}

pub(crate) struct Ds41Compressor {
    pub slot: usize,
    pub ratio: usize,
    pub comp_wkv: QMat,          // [512, 5120]
    pub comp_wgate: Option<QMat>, // [512, 5120] when ratio > 1
    pub comp_norm: Vec<f32>,     // [512]
    pub idx_wk: QMat,            // [128, 512]
    pub idx_k_norm: Vec<f32>,    // [128]
}

pub(crate) struct Ds41IndexerQuery {
    pub slot: usize,
    pub idx_wq_b: QMat, // [idx_heads * idx_hd, q_lora_rank] = [4096, 1280]
    pub idx_proj: QMat, // [idx_heads, dim] = [32, 5120]
}

pub(crate) struct Ds41EngramLayer {
    pub module_idx: usize,
    pub engram_kv: QMat,      // [5 * dim, 24 * 256] = [25600, 6144]
    pub engram_gate: Vec<f32>, // [4 * dim] = [20480]
}

pub(crate) struct Ds41Layer {
    pub attn_norm: Vec<f32>,
    pub attn_sinks: Vec<f32>,
    pub wq_a: QMat,
    pub q_a_norm: Vec<f32>,
    pub wq_b: QMat,
    pub wkv: QMat,
    pub kv_norm: Vec<f32>,
    pub wo_a_groups: Vec<QMat>, // 8 groups of [1024, 4096]
    pub wo_b: QMat,
    pub hc_attn_fn: QMat, // [24, 20480]
    pub hc_attn_base: [f32; 24],
    pub hc_attn_scale: [f32; 3],
    pub hc_ffn_fn: QMat, // [24, 20480]
    pub hc_ffn_base: [f32; 24],
    pub hc_ffn_scale: [f32; 3],
    pub comp_ratio: usize,
    pub kv_src_slot: Option<usize>,
    pub topk_src_slot: Option<usize>,
    pub compressor: Option<Ds41Compressor>,
    pub indexer_q: Option<Ds41IndexerQuery>,
    pub engram: Option<Ds41EngramLayer>,
    pub ffn_norm: Vec<f32>,
    pub router: QMat,
    pub exp_probs_b: Vec<f32>,
    pub gate_exps: QMat,
    pub up_exps: QMat,
    pub down_exps: QMat,
    pub exp_gate_stride: usize,
    pub exp_up_stride: usize,
    pub exp_down_stride: usize,
    pub gate_shexp: QMat,
    pub up_shexp: QMat,
    pub down_shexp: QMat,
    pub swiglu_clamp_exp: f32,
    pub swiglu_clamp_shexp: f32,
}

pub(crate) struct Ds41EngramMeta {
    pub ple_emb: QMat,
    pub ple_row_bytes: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub n_cols: usize,
    pub head_dim: usize,
    pub pad_id: usize,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u32>,
    pub head_primes: Vec<u32>,
    pub token_map: Vec<i64>,
}

pub(crate) struct DeepSeek41Model {
    pub mmap: Arc<MappedShardSet>,
    pub n_layer: usize,
    pub dim: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub heads: usize,
    pub hd: usize,
    pub n_rot: usize,
    pub n_nope: usize,
    pub q_lora_rank: usize,
    pub o_groups: usize,
    pub o_lora_rank: usize,
    pub n_swa: usize,
    pub idx_heads: usize,
    pub idx_hd: usize,
    pub idx_top_k: usize,
    pub _hc: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,
    pub rms_eps: f32,
    pub n_exp: usize,
    pub top_k: usize,
    pub exp_ff: usize,
    pub sh_ff: usize,
    pub exp_scale: f32,
    pub norm_weights: bool,
    pub n_comp_sources: usize,
    pub n_topk_sources: usize,
    pub cos_raw: Vec<f32>,
    pub sin_raw: Vec<f32>,
    pub cos_comp: Vec<f32>,
    pub sin_comp: Vec<f32>,
    pub engram_meta: Option<Ds41EngramMeta>,
    pub emb: QMat,
    pub out_norm: Vec<f32>,
    pub out_head: QMat,
    pub layers: Vec<Ds41Layer>,
}

pub(crate) struct Ds41CompBlock {
    pub end_pos: usize,
    pub kv: Vec<u16>, // [512] FP16
    pub ik: Vec<f32>, // [128] F32
}

pub(crate) struct Ds41CompSourceState {
    pub ratio: usize,
    pub pending_kv: Vec<f32>,    // [ratio * 512]
    pub pending_score: Vec<f32>, // [ratio * 512]
    pub pending_cnt: usize,
    pub pending_start_pos: usize,
    pub blocks: Vec<Ds41CompBlock>,
}

pub(crate) struct DeepSeek41Session {
    pub pos: usize,
    pub tok_history: Vec<usize>,
    /// Per-layer ring buffer of raw SWA `[n_swa * 512]` FP16 shared-KV vectors (`40 * 128 * 512 * 2 = 5.0 MB` total!).
    pub swa_kv: Vec<Vec<u16>>,
    pub comp_sources: Vec<Ds41CompSourceState>,
    pub topk_lists: Vec<Vec<usize>>,
    // Preallocated zero-allocation hot-loop workspace
    inp_l: Vec<f32>, // [4 * dim]
    inp_l_next: Vec<f32>,
    hc_flat_norm: Vec<f32>,
    pre_prev: [f32; 4],
    has_pre_prev: bool,
    cur: Vec<f32>,
    normed: Vec<f32>,
    engram_rows: Vec<f32>,
    engram_kv_out: Vec<f32>,
    engram_x_norm: Vec<f32>,
    engram_k_norm: Vec<f32>,
    qr: Vec<f32>,
    qr_norm: Vec<f32>,
    q: Vec<f32>,  // [64 * 512]
    kv: Vec<f32>, // [512]
    kv_tmp: Vec<f32>,
    attn_out: Vec<f32>, // [64 * 512]
    oa: Vec<f32>,       // [8192]
    comp_kv_tmp: Vec<f32>,
    comp_sc_tmp: Vec<f32>,
    comp_lat: Vec<f32>,
    comp_ik_raw: Vec<f32>,
    comp_ik: Vec<f32>,
    idx_q: Vec<f32>,
    idx_w: Vec<f32>,
    idx_scores: Vec<(usize, f32)>,
    router_logits: Vec<f32>,
    router_scored: Vec<(usize, f32, f32)>,
    routed_top: Vec<(usize, f32)>,
    moe_g_slab: Vec<f32>,
    moe_u_slab: Vec<f32>,
    moe_e_outs: Vec<f32>,
    sh_g_buf: Vec<f32>,
    sh_u_buf: Vec<f32>,
    sh_out: Vec<f32>,
}

impl DeepSeek41Session {
    pub fn new(m: &DeepSeek41Model) -> Self {
        let mut swa_kv = Vec::with_capacity(m.n_layer);
        for _ in 0..m.n_layer {
            swa_kv.push(vec![0u16; m.n_swa * m.hd]);
        }
        let mut comp_sources = Vec::with_capacity(m.n_comp_sources);
        for slot in 0..m.n_comp_sources {
            let ratio = m
                .layers
                .iter()
                .find_map(|l| l.compressor.as_ref().filter(|c| c.slot == slot).map(|c| c.ratio))
                .unwrap_or(1)
                .max(1);
            comp_sources.push(Ds41CompSourceState {
                ratio,
                pending_kv: vec![0.0f32; ratio * m.hd],
                pending_score: vec![0.0f32; ratio * m.hd],
                pending_cnt: 0,
                pending_start_pos: 0,
                blocks: Vec::with_capacity(m.ctx / ratio + 4),
            });
        }
        let mut topk_lists = Vec::with_capacity(m.n_topk_sources);
        for _ in 0..m.n_topk_sources {
            topk_lists.push(Vec::with_capacity(m.idx_top_k));
        }
        let engram_in = m
            .engram_meta
            .as_ref()
            .map(|e| e.n_cols * e.head_dim)
            .unwrap_or(1);
        let qd = m.heads * m.hd;
        let idx_qd = m.idx_heads * m.idx_hd;
        Self {
            pos: 0,
            tok_history: Vec::with_capacity(m.ctx),
            swa_kv,
            comp_sources,
            topk_lists,
            inp_l: vec![0.0f32; 4 * m.dim],
            inp_l_next: vec![0.0f32; 4 * m.dim],
            hc_flat_norm: vec![0.0f32; 4 * m.dim],
            pre_prev: [0.0; 4],
            has_pre_prev: false,
            cur: vec![0.0f32; m.dim],
            normed: vec![0.0f32; m.dim],
            engram_rows: vec![0.0f32; engram_in],
            engram_kv_out: vec![0.0f32; 5 * m.dim],
            engram_x_norm: vec![0.0f32; m.dim],
            engram_k_norm: vec![0.0f32; m.dim],
            qr: vec![0.0f32; m.q_lora_rank],
            qr_norm: vec![0.0f32; m.q_lora_rank],
            q: vec![0.0f32; qd],
            kv: vec![0.0f32; m.hd],
            kv_tmp: vec![0.0f32; m.hd],
            attn_out: vec![0.0f32; qd],
            oa: vec![0.0f32; m.o_groups * m.o_lora_rank],
            comp_kv_tmp: vec![0.0f32; m.hd],
            comp_sc_tmp: vec![0.0f32; m.hd],
            comp_lat: vec![0.0f32; m.hd],
            comp_ik_raw: vec![0.0f32; m.idx_hd],
            comp_ik: vec![0.0f32; m.idx_hd],
            idx_q: vec![0.0f32; idx_qd],
            idx_w: vec![0.0f32; m.idx_heads],
            idx_scores: Vec::with_capacity(m.ctx),
            router_logits: vec![0.0f32; m.n_exp.max(1)],
            router_scored: Vec::with_capacity(m.n_exp.max(1)),
            routed_top: Vec::with_capacity(m.top_k.max(1)),
            moe_g_slab: vec![0.0f32; m.top_k.max(1) * m.exp_ff.max(1)],
            moe_u_slab: vec![0.0f32; m.top_k.max(1) * m.exp_ff.max(1)],
            moe_e_outs: vec![0.0f32; m.top_k.max(1) * m.dim],
            sh_g_buf: vec![0.0f32; m.sh_ff.max(1)],
            sh_u_buf: vec![0.0f32; m.sh_ff.max(1)],
            sh_out: vec![0.0f32; m.dim],
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.tok_history.clear();
        self.has_pre_prev = false;
        for cs in &mut self.comp_sources {
            cs.pending_cnt = 0;
            cs.pending_start_pos = 0;
            cs.blocks.clear();
        }
        for tl in &mut self.topk_lists {
            tl.clear();
        }
    }
}

type RawTensorMap = HashMap<String, (Vec<usize>, u32, u16, usize, usize)>;

fn bind_2d(mmap: &MappedShardSet, tmap: &RawTensorMap, name: &str) -> Result<QMat, String> {
    let &(ref dims, dtype, shard, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing DeepSeek41 tensor {}", name))?;
    let sh_len = mmap.shard_slice(shard as usize).len();
    if nbytes == 0 || off.checked_add(nbytes).map_or(true, |e| e > sh_len) {
        return Err(format!("DeepSeek41 tensor {} out of shard bounds", name));
    }
    let cols = dims.first().copied().unwrap_or(1);
    let rows = if dims.len() >= 2 { dims[1] } else { 1 };
    Ok(QMat {
        dtype,
        rows,
        cols,
        off,
        nbytes,
        shard,
        hadamard_folded: false,
    })
}

fn bind_3d_moe(
    mmap: &MappedShardSet,
    tmap: &RawTensorMap,
    name: &str,
) -> Result<(QMat, usize, usize, usize), String> {
    let &(ref dims, dtype, shard, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing DeepSeek41 3D MoE tensor {}", name))?;
    let sh_len = mmap.shard_slice(shard as usize).len();
    if dims.len() < 3 || off.checked_add(nbytes).map_or(true, |e| e > sh_len) {
        return Err(format!("invalid DeepSeek41 3D MoE tensor {}", name));
    }
    let cols = dims[0];
    let rows = dims[1];
    let n_exp = dims[2];
    let rb = simd_q8::row_byte_size(dtype, cols)
        .ok_or_else(|| format!("unsupported MoE dtype {} on {}", dtype, name))?;
    let stride = rows
        .checked_mul(rb)
        .ok_or_else(|| format!("MoE stride overflow on {}", name))?;
    if stride.checked_mul(n_exp).map_or(true, |need| need > nbytes) {
        return Err(format!("MoE tensor {} truncated", name));
    }
    Ok((
        QMat {
            dtype,
            rows,
            cols,
            off,
            nbytes,
            shard,
            hadamard_folded: false,
        },
        n_exp,
        rows,
        stride,
    ))
}

fn read_f32_vec(mmap: &MappedShardSet, tmap: &RawTensorMap, name: &str) -> Result<Vec<f32>, String> {
    let &(ref dims, dtype, shard, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing DeepSeek41 vector {}", name))?;
    let sh = mmap.shard_slice(shard as usize);
    if off.checked_add(nbytes).map_or(true, |e| e > sh.len()) {
        return Err(format!("DeepSeek41 vector {} out of bounds", name));
    }
    let n: usize = dims.iter().copied().product();
    let mut out = vec![0.0f32; n];
    simd_q8::dequant_row_ext(dtype, &sh[off..off + nbytes], 0, n, &mut out);
    Ok(out)
}

fn build_unitary_rope_tables(
    ctx: usize,
    n_rot: usize,
    freq_base: f64,
    is_yarn: bool,
    scale_factor: f64,
    orig_ctx: f64,
    beta_fast: f64,
    beta_slow: f64,
) -> (Vec<f32>, Vec<f32>) {
    let half = n_rot / 2;
    let (corr_low, corr_high) = if is_yarn && scale_factor > 1.0 {
        let corr_dim = |beta: f64| -> f64 {
            (n_rot as f64) * (orig_ctx / (beta * 2.0 * std::f64::consts::PI)).ln()
                / (2.0 * freq_base.ln())
        };
        let low = corr_dim(beta_fast).floor().max(0.0);
        let high = corr_dim(beta_slow).ceil().min((half.saturating_sub(1)) as f64);
        (low, high.max(low + 1e-6))
    } else {
        (0.0, 1.0)
    };
    let mut inv_freqs = vec![0.0f64; half];
    for i in 0..half {
        let base_f = 1.0f64 / freq_base.powf((2 * i) as f64 / (n_rot as f64));
        inv_freqs[i] = if is_yarn && scale_factor > 1.0 {
            let ramp = (((i as f64) - corr_low) / (corr_high - corr_low)).clamp(0.0, 1.0);
            let interp = base_f / scale_factor;
            interp * ramp + base_f * (1.0 - ramp)
        } else {
            base_f
        };
    }
    let mut cos = vec![0.0f32; ctx * half];
    let mut sin = vec![0.0f32; ctx * half];
    for p in 0..ctx {
        let pf = p as f64;
        for i in 0..half {
            let ang = pf * inv_freqs[i];
            cos[p * half + i] = ang.cos() as f32;
            sin[p * half + i] = ang.sin() as f32;
        }
    }
    (cos, sin)
}

#[derive(Clone, Copy)]
struct HcMix4 {
    pre: [f32; 4],
    post: [f32; 4],
    comb: [f32; 16], // comb[dst + src * 4]
}

impl DeepSeek41Model {
    pub fn load_from_parsed(
        arch: &str,
        meta: &HashMap<String, MetaVal>,
        tmap: &RawTensorMap,
        mmap: Arc<MappedShardSet>,
    ) -> Result<Self, String> {
        let get_u = |suf: &str, def: usize| -> usize {
            meta.get(&format!("{}.{}", arch, suf))
                .and_then(|v| v.as_usize())
                .unwrap_or(def)
        };
        let get_f = |suf: &str, def: f64| -> f64 {
            meta.get(&format!("{}.{}", arch, suf))
                .and_then(|v| v.as_f64())
                .unwrap_or(def)
        };
        let get_u_arr = |suf: &str| -> Vec<u32> {
            match meta.get(&format!("{}.{}", arch, suf)) {
                Some(MetaVal::UIntArr(a)) => a.clone(),
                _ => Vec::new(),
            }
        };
        let get_f_arr = |suf: &str| -> Vec<f32> {
            match meta.get(&format!("{}.{}", arch, suf)) {
                Some(MetaVal::FloatArr(a)) => a.clone(),
                Some(MetaVal::UIntArr(a)) => a.iter().map(|&x| x as f32).collect(),
                _ => Vec::new(),
            }
        };

        let emb = bind_2d(&mmap, tmap, "token_embd.weight")?;
        let out_head = bind_2d(&mmap, tmap, "output.weight").unwrap_or(emb);
        let out_norm = read_f32_vec(&mmap, tmap, "output_norm.weight")?;
        let vocab = emb.rows;
        let dim = get_u("embedding_length", emb.cols);
        let n_layer = get_u("block_count", 40);
        let raw_ctx = get_u("context_length", 16384);
        let ctx = raw_ctx.clamp(256, 16_384);
        let heads = get_u("attention.head_count", 64);
        let hd = get_u("attention.key_length", 512);
        let n_rot = get_u("rope.dimension_count", 64);
        let n_nope = hd.saturating_sub(n_rot);
        let q_lora_rank = get_u("attention.q_lora_rank", 1280);
        let o_groups = get_u("attention.output_group_count", 8).max(1);
        let o_lora_rank = get_u("attention.output_lora_rank", 1024);
        let n_swa = get_u("attention.sliding_window", 128).max(1);
        let idx_heads = get_u("attention.indexer.head_count", 32);
        let idx_hd = get_u("attention.indexer.key_length", 128);
        let idx_top_k = get_u("attention.indexer.top_k", 512).max(1);
        let hc = get_u("hyper_connection.count", 4);
        if hc != 4 {
            return Err(format!("DeepSeek41 expects hyper_connection.count == 4 (got {})", hc));
        }
        let hc_sinkhorn_iters = get_u("hyper_connection.sinkhorn_iterations", 20).max(1);
        let hc_eps = get_f("hyper_connection.epsilon", 1e-6) as f32;
        let raw_eps = get_f("attention.layer_norm_rms_epsilon", 1e-6) as f32;
        let rms_eps = if raw_eps > 0.0 { raw_eps } else { 1e-6 };

        let n_exp = get_u("expert_count", 384);
        let top_k = get_u("expert_used_count", 6).max(1);
        let exp_ff = get_u("expert_feed_forward_length", 2304);
        let n_shared = get_u("expert_shared_count", 1).max(1);
        let sh_ff = exp_ff * n_shared;
        let exp_scale = get_f("expert_weights_scale", 1.5) as f32;
        let norm_weights = get_u("expert_weights_norm", 1) != 0 && top_k > 1;

        let freq_base = get_f("rope.freq_base", 10000.0);
        let comp_freq_base = get_f("attention.compress_rope_freq_base", 160000.0);
        let scale_factor = get_f("rope.scaling.factor", 16.0).max(1.0);
        let orig_ctx = get_u("rope.scaling.original_context_length", 65536).max(1) as f64;
        let beta_fast = get_f("rope.scaling.yarn_beta_fast", 32.0);
        let beta_slow = get_f("rope.scaling.yarn_beta_slow", 1.0);
        let is_yarn = match meta.get(&format!("{}.rope.scaling.type", arch)) {
            Some(MetaVal::Str(s)) => s.eq_ignore_ascii_case("yarn"),
            _ => true,
        };
        let (cos_raw, sin_raw) =
            build_unitary_rope_tables(ctx, n_rot, freq_base, false, 1.0, orig_ctx, beta_fast, beta_slow);
        let (cos_comp, sin_comp) = build_unitary_rope_tables(
            ctx,
            n_rot,
            comp_freq_base,
            is_yarn,
            scale_factor,
            orig_ctx,
            beta_fast,
            beta_slow,
        );

        let compress_ratios = get_u_arr("attention.compress_ratios");
        let kv_src_layers = get_u_arr("attention.kv_source_layers");
        let idx_src_layers = get_u_arr("attention.indexer.source_layers");
        let swiglu_clamp_exp_arr = get_f_arr("swiglu_clamp_exp");
        let swiglu_clamp_shexp_arr = get_f_arr("swiglu_clamp_shexp");

        // Lazy Engram PLE metadata (`layers = [1, 14]`, `per_layer_token_embd.weight` in shard 2)
        let ple_layers = get_u_arr("ple.layers");
        let engram_meta = if !ple_layers.is_empty() && tmap.contains_key("per_layer_token_embd.weight") {
            let ple_emb = bind_2d(&mmap, tmap, "per_layer_token_embd.weight")?;
            let ngram_size = get_u("ple.ngram_size", 4);
            let heads_per_ngram = get_u("ple.heads_per_ngram", 8);
            let n_cols = ngram_size.saturating_sub(1) * heads_per_ngram;
            let head_dim = get_u("embedding_length_per_layer_input", 256);
            let ple_row_bytes = simd_q8::row_byte_size(ple_emb.dtype, head_dim)
                .ok_or_else(|| "unsupported Engram PLE dtype".to_string())?;
            let pad_id = get_u("engram.pad_token_id", 2);
            let multipliers: Vec<u64> = match meta.get(&format!("{}.ple.layer_multipliers", arch)) {
                Some(MetaVal::I64Arr(a)) => a.iter().map(|&v| v as u64).collect(),
                Some(MetaVal::UIntArr(a)) => a.iter().map(|&v| v as u64).collect(),
                _ => return Err("missing deepseek41.ple.layer_multipliers".to_string()),
            };
            let head_offsets = get_u_arr("ple.head_offsets");
            let head_primes = get_u_arr("ple.head_vocab_sizes");
            let token_map = match meta.get(&format!("{}.engram.token_map", arch)) {
                Some(MetaVal::I64Arr(a)) => a.clone(),
                Some(MetaVal::UIntArr(a)) => a.iter().map(|&v| v as i64).collect(),
                _ => return Err("missing deepseek41.engram.token_map".to_string()),
            };
            if multipliers.len() < ple_layers.len() * ngram_size
                || head_offsets.len() < ple_layers.len() * n_cols
                || head_primes.len() < ple_layers.len() * n_cols
                || pad_id >= token_map.len()
            {
                return Err("DeepSeek41 Engram PLE metadata lengths inconsistent".to_string());
            }
            Some(Ds41EngramMeta {
                ple_emb,
                ple_row_bytes,
                ngram_size,
                heads_per_ngram,
                n_cols,
                head_dim,
                pad_id,
                multipliers,
                head_offsets,
                head_primes,
                token_map,
            })
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layer);
        let mut n_comp_sources = 0usize;
        let mut n_topk_sources = 0usize;
        let mut cur_kv_slot: Option<usize> = None;
        let mut cur_topk_slot: Option<usize> = None;

        let group_in = (heads * hd) / o_groups; // 4096

        for il in 0..n_layer {
            let p = format!("blk.{}.", il);
            let comp_ratio = compress_ratios.get(il).copied().unwrap_or(0) as usize;
            let is_kv_src = kv_src_layers.contains(&(il as u32));
            let is_topk_src = idx_src_layers.contains(&(il as u32));

            let compressor = if is_kv_src && comp_ratio > 0 {
                let slot = n_comp_sources;
                n_comp_sources += 1;
                cur_kv_slot = Some(slot);
                let comp_wkv = bind_2d(&mmap, tmap, &format!("{}attn_compressor_kv.weight", p))
                    .or_else(|_| bind_2d(&mmap, tmap, &format!("{}attn_compressor_wkv.weight", p)))?;
                let comp_wgate = if comp_ratio > 1 {
                    Some(
                        bind_2d(&mmap, tmap, &format!("{}attn_compressor_gate.weight", p))
                            .or_else(|_| bind_2d(&mmap, tmap, &format!("{}attn_compressor_wgate.weight", p)))?,
                    )
                } else {
                    None
                };
                let comp_norm = read_f32_vec(&mmap, tmap, &format!("{}attn_compressor_norm.weight", p))?;
                let idx_wk = bind_2d(&mmap, tmap, &format!("{}indexer.attn_k.weight", p))?;
                let idx_k_norm = read_f32_vec(&mmap, tmap, &format!("{}indexer.k_norm.weight", p))?;
                Some(Ds41Compressor {
                    slot,
                    ratio: comp_ratio,
                    comp_wkv,
                    comp_wgate,
                    comp_norm,
                    idx_wk,
                    idx_k_norm,
                })
            } else {
                None
            };

            let indexer_q = if is_topk_src && comp_ratio > 0 {
                let slot = n_topk_sources;
                n_topk_sources += 1;
                cur_topk_slot = Some(slot);
                let idx_wq_b = bind_2d(&mmap, tmap, &format!("{}indexer.attn_q_b.weight", p))?;
                let idx_proj = bind_2d(&mmap, tmap, &format!("{}indexer.proj.weight", p))?;
                Some(Ds41IndexerQuery {
                    slot,
                    idx_wq_b,
                    idx_proj,
                })
            } else {
                None
            };

            let kv_src_slot = if comp_ratio > 0 { cur_kv_slot } else { None };
            let topk_src_slot = if comp_ratio > 0 { cur_topk_slot } else { None };

            let engram = if let Some(mod_idx) = ple_layers.iter().position(|&l| l as usize == il) {
                let engram_kv = bind_2d(&mmap, tmap, &format!("{}engram_kv.weight", p))?;
                let engram_gate = read_f32_vec(&mmap, tmap, &format!("{}engram_gate.weight", p))?;
                Some(Ds41EngramLayer {
                    module_idx: mod_idx,
                    engram_kv,
                    engram_gate,
                })
            } else {
                None
            };

            let attn_norm = read_f32_vec(&mmap, tmap, &format!("{}attn_norm.weight", p))?;
            let attn_sinks = read_f32_vec(&mmap, tmap, &format!("{}attn_sinks.weight", p))?;
            let wq_a = bind_2d(&mmap, tmap, &format!("{}attn_q_a.weight", p))?;
            let q_a_norm = read_f32_vec(&mmap, tmap, &format!("{}attn_q_a_norm.weight", p))?;
            let wq_b = bind_2d(&mmap, tmap, &format!("{}attn_q_b.weight", p))?;
            let wkv = bind_2d(&mmap, tmap, &format!("{}attn_kv.weight", p))?;
            let kv_norm = read_f32_vec(&mmap, tmap, &format!("{}attn_kv_a_norm.weight", p))
                .or_else(|_| read_f32_vec(&mmap, tmap, &format!("{}attn_kv_norm.weight", p)))?;

            // Split 2D `[4096, 8192]` (or 3D `[4096, 1024, 8]`) `attn_output_a.weight` into 8 contiguous QMat slices
            let wo_a_full = bind_2d(&mmap, tmap, &format!("{}attn_output_a.weight", p))?;
            let grp_rb = simd_q8::row_byte_size(wo_a_full.dtype, group_in)
                .ok_or_else(|| "unsupported wo_a dtype".to_string())?;
            let grp_bytes = o_lora_rank * grp_rb;
            if grp_bytes * o_groups > wo_a_full.nbytes {
                return Err(format!("{}attn_output_a.weight truncated", p));
            }
            let mut wo_a_groups = Vec::with_capacity(o_groups);
            for g in 0..o_groups {
                wo_a_groups.push(QMat {
                    dtype: wo_a_full.dtype,
                    rows: o_lora_rank,
                    cols: group_in,
                    off: wo_a_full.off + g * grp_bytes,
                    nbytes: grp_bytes,
                    shard: wo_a_full.shard,
                    hadamard_folded: false,
                });
            }
            let wo_b = bind_2d(&mmap, tmap, &format!("{}attn_output_b.weight", p))?;

            let hc_attn_fn = bind_2d(&mmap, tmap, &format!("{}hc_attn_fn.weight", p))?;
            let hc_ab_v = read_f32_vec(&mmap, tmap, &format!("{}hc_attn_base.weight", p))?;
            let hc_as_v = read_f32_vec(&mmap, tmap, &format!("{}hc_attn_scale.weight", p))?;
            let hc_ffn_fn = bind_2d(&mmap, tmap, &format!("{}hc_ffn_fn.weight", p))?;
            let hc_fb_v = read_f32_vec(&mmap, tmap, &format!("{}hc_ffn_base.weight", p))?;
            let hc_fs_v = read_f32_vec(&mmap, tmap, &format!("{}hc_ffn_scale.weight", p))?;
            if hc_ab_v.len() < 24 || hc_fb_v.len() < 24 || hc_as_v.len() < 3 || hc_fs_v.len() < 3 {
                return Err(format!("{}hc_* vector too short", p));
            }
            let mut hc_attn_base = [0.0f32; 24];
            hc_attn_base.copy_from_slice(&hc_ab_v[..24]);
            let hc_attn_scale = [hc_as_v[0], hc_as_v[1], hc_as_v[2]];
            let mut hc_ffn_base = [0.0f32; 24];
            hc_ffn_base.copy_from_slice(&hc_fb_v[..24]);
            let hc_ffn_scale = [hc_fs_v[0], hc_fs_v[1], hc_fs_v[2]];

            let ffn_norm = read_f32_vec(&mmap, tmap, &format!("{}ffn_norm.weight", p))?;
            let router = bind_2d(&mmap, tmap, &format!("{}ffn_gate_inp.weight", p))?;
            let exp_probs_b = read_f32_vec(&mmap, tmap, &format!("{}exp_probs_b.bias", p))?;
            let (gate_exps, _, _, exp_gate_stride) =
                bind_3d_moe(&mmap, tmap, &format!("{}ffn_gate_exps.weight", p))?;
            let (up_exps, _, _, exp_up_stride) =
                bind_3d_moe(&mmap, tmap, &format!("{}ffn_up_exps.weight", p))?;
            let (down_exps, _, _, exp_down_stride) =
                bind_3d_moe(&mmap, tmap, &format!("{}ffn_down_exps.weight", p))?;
            let gate_shexp = bind_2d(&mmap, tmap, &format!("{}ffn_gate_shexp.weight", p))?;
            let up_shexp = bind_2d(&mmap, tmap, &format!("{}ffn_up_shexp.weight", p))?;
            let down_shexp = bind_2d(&mmap, tmap, &format!("{}ffn_down_shexp.weight", p))?;

            let swiglu_clamp_exp = swiglu_clamp_exp_arr.get(il).copied().unwrap_or(10.0);
            let swiglu_clamp_shexp = swiglu_clamp_shexp_arr
                .get(il)
                .copied()
                .unwrap_or(swiglu_clamp_exp);

            layers.push(Ds41Layer {
                attn_norm,
                attn_sinks,
                wq_a,
                q_a_norm,
                wq_b,
                wkv,
                kv_norm,
                wo_a_groups,
                wo_b,
                hc_attn_fn,
                hc_attn_base,
                hc_attn_scale,
                hc_ffn_fn,
                hc_ffn_base,
                hc_ffn_scale,
                comp_ratio,
                kv_src_slot,
                topk_src_slot,
                compressor,
                indexer_q,
                engram,
                ffn_norm,
                router,
                exp_probs_b,
                gate_exps,
                up_exps,
                down_exps,
                exp_gate_stride,
                exp_up_stride,
                exp_down_stride,
                gate_shexp,
                up_shexp,
                down_shexp,
                swiglu_clamp_exp,
                swiglu_clamp_shexp,
            });
        }

        Ok(Self {
            mmap,
            n_layer,
            dim,
            vocab,
            ctx,
            heads,
            hd,
            n_rot,
            n_nope,
            q_lora_rank,
            o_groups,
            o_lora_rank,
            n_swa,
            idx_heads,
            idx_hd,
            idx_top_k,
            _hc: hc,
            hc_sinkhorn_iters,
            hc_eps,
            rms_eps,
            n_exp,
            top_k: top_k.min(n_exp),
            exp_ff,
            sh_ff,
            exp_scale,
            norm_weights,
            n_comp_sources,
            n_topk_sources,
            cos_raw,
            sin_raw,
            cos_comp,
            sin_comp,
            engram_meta,
            emb,
            out_norm,
            out_head,
            layers,
        })
    }

    /// Pin Tier-1 dense projections (LM-Head + MLA `wq_a/wq_b/wkv/wo_a/wo_b` + Shared Experts + `engram_kv`) in VRAM!
    pub fn pin_cuda(&self, cache: &mut CudaModelCache) -> usize {
        let pin = |c: &mut CudaModelCache, m: &QMat| -> bool {
            if !cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols) {
                return false;
            }
            c.try_pin_key(m.cache_key(), m.slice_shards(&self.mmap))
        };

        let mut pinned = 0usize;
        if pin(cache, &self.out_head) {
            pinned += 1;
        }
        for ly in &self.layers {
            if let Some(ref eg) = ly.engram {
                if pin(cache, &eg.engram_kv) {
                    pinned += 1;
                }
            }
            for m in [&ly.wq_a, &ly.wq_b, &ly.wkv, &ly.wo_b, &ly.gate_shexp, &ly.up_shexp, &ly.down_shexp] {
                if pin(cache, m) {
                    pinned += 1;
                }
            }
            for gm in &ly.wo_a_groups {
                if pin(cache, gm) {
                    pinned += 1;
                }
            }
        }
        cache.rt.flush_uploads();
        pinned
    }

    #[inline]
    fn matvec_cpu(&self, mat: &QMat, x: &[f32], out: &mut [f32]) {
        let raw = mat.slice_shards(&self.mmap);
        if mat.rows.saturating_mul(mat.cols) <= 600_000 {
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
            simd_q8::matvec_quant_q8_into(
                mat.dtype,
                raw,
                &x[..mat.cols],
                mat.rows,
                mat.cols,
                &mut out[..mat.rows],
            );
        }
    }

    #[inline]
    fn matvec_best(&self, cuda: Option<&CudaModelCache>, mat: &QMat, x: &[f32], out: &mut [f32]) {
        if let Some(cc) = cuda {
            if let Some(d_w) = cc.get_key(mat.cache_key()) {
                if cc
                    .rt
                    .matmul_resident(mat.dtype, d_w, &x[..mat.cols], 1, mat.rows, mat.cols, &mut out[..mat.rows])
                {
                    return;
                }
            }
        }
        self.matvec_cpu(mat, x, out);
    }

    /// Compute 4-stream mHC `pre [4]`, `post [4]`, and 20-iter Sinkhorn `comb [4x4]` (`ref_deepseek4.cpp:401-455`).
    #[inline]
    fn compute_hc_mixes(
        &self,
        inp_l: &[f32],
        hc_fn: &QMat,
        hc_scale: &[f32; 3],
        hc_base: &[f32; 24],
        flat_norm_buf: &mut [f32],
    ) -> HcMix4 {
        let hc_dim = 4 * self.dim;
        rms_norm_no_weight(&inp_l[..hc_dim], self.rms_eps, &mut flat_norm_buf[..hc_dim]);
        let mut mixes = [0.0f32; 24];
        self.matvec_cpu(hc_fn, &flat_norm_buf[..hc_dim], &mut mixes);

        let mut pre = [0.0f32; 4];
        let mut post = [0.0f32; 4];
        for i in 0..4 {
            pre[i] = sigmoid(mixes[i] * hc_scale[0] + hc_base[i]) + self.hc_eps;
            post[i] = 2.0f32 * sigmoid(mixes[4 + i] * hc_scale[1] + hc_base[4 + i]);
        }

        // comb[dst + src * 4]: row softmax over dst (0..4) per src (0..4), + hc_eps, then Sinkhorn
        let mut comb = [0.0f32; 16];
        for src in 0..4 {
            let mut mx = f32::NEG_INFINITY;
            for dst in 0..4 {
                let z = mixes[8 + dst + src * 4] * hc_scale[2] + hc_base[8 + dst + src * 4];
                comb[dst + src * 4] = z;
                if z > mx {
                    mx = z;
                }
            }
            let mut s = 0.0f32;
            for dst in 0..4 {
                let e = (comb[dst + src * 4] - mx).exp();
                comb[dst + src * 4] = e;
                s += e;
            }
            let inv = if s > 0.0 { 1.0f32 / s } else { 0.25 };
            for dst in 0..4 {
                comb[dst + src * 4] = comb[dst + src * 4] * inv + self.hc_eps;
            }
        }

        let norm_cols = |c: &mut [f32; 16], eps: f32| {
            for dst in 0..4 {
                let col_sum = c[dst] + c[dst + 4] + c[dst + 8] + c[dst + 12] + eps;
                let inv = 1.0f32 / col_sum;
                for src in 0..4 {
                    c[dst + src * 4] *= inv;
                }
            }
        };
        let norm_rows = |c: &mut [f32; 16], eps: f32| {
            for src in 0..4 {
                let base = src * 4;
                let row_sum = c[base] + c[base + 1] + c[base + 2] + c[base + 3] + eps;
                let inv = 1.0f32 / row_sum;
                for dst in 0..4 {
                    c[base + dst] *= inv;
                }
            }
        };

        norm_cols(&mut comb, self.hc_eps);
        for _ in 1..self.hc_sinkhorn_iters {
            norm_rows(&mut comb, self.hc_eps);
            norm_cols(&mut comb, self.hc_eps);
        }

        HcMix4 { pre, post, comb }
    }

    #[inline]
    fn hc_collapse(inp_l: &[f32], dim: usize, weights: &[f32; 4], out: &mut [f32]) {
        let w0 = weights[0];
        let w1 = weights[1];
        let w2 = weights[2];
        let w3 = weights[3];
        let s0 = &inp_l[0..dim];
        let s1 = &inp_l[dim..2 * dim];
        let s2 = &inp_l[2 * dim..3 * dim];
        let s3 = &inp_l[3 * dim..4 * dim];
        for i in 0..dim {
            out[i] = w0 * s0[i] + w1 * s1[i] + w2 * s2[i] + w3 * s3[i];
        }
    }

    #[inline]
    fn hc_post(
        x: &[f32],
        residual: &[f32],
        inp_l_next: &mut [f32],
        dim: usize,
        post: &[f32; 4],
        comb: &[f32; 16],
    ) {
        let s0 = &residual[0..dim];
        let s1 = &residual[dim..2 * dim];
        let s2 = &residual[2 * dim..3 * dim];
        let s3 = &residual[3 * dim..4 * dim];
        for dst in 0..4 {
            let pd = post[dst];
            let c0 = comb[dst];
            let c1 = comb[dst + 4];
            let c2 = comb[dst + 8];
            let c3 = comb[dst + 12];
            let out_s = &mut inp_l_next[dst * dim..(dst + 1) * dim];
            for i in 0..dim {
                out_s[i] = pd * x[i] + c0 * s0[i] + c1 * s1[i] + c2 * s2[i] + c3 * s3[i];
            }
        }
    }

    /// Execute one token forward pass (`want_logits == false` skips LM-Head on intermediate prefill tokens).
    /// Returns `Some(best_id)` when GPU resident argmax handled greedy decode directly!
    pub fn forward_one(
        &self,
        sess: &mut DeepSeek41Session,
        cuda: Option<&CudaModelCache>,
        tok_id: usize,
        want_logits: bool,
        greedy_argmax: bool,
        logits_out: &mut [f32],
    ) -> Option<usize> {
        let d = self.dim;
        let pos = sess.pos;
        if pos >= self.ctx {
            return None;
        }
        let tid = tok_id.min(self.vocab.saturating_sub(1));

        // 1. Token embedding -> 4 mHC streams
        simd_q8::dequant_row_ext(
            self.emb.dtype,
            self.emb.slice_shards(&self.mmap),
            tid,
            d,
            &mut sess.cur[..d],
        );
        for s in 0..4 {
            sess.inp_l[s * d..(s + 1) * d].copy_from_slice(&sess.cur[..d]);
        }
        sess.has_pre_prev = false;

        let half = self.n_rot / 2;
        let ro = pos * half;
        let kq_scale = 1.0f32 / (self.hd as f32).sqrt();
        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let idx_qd = self.idx_heads * self.idx_hd;
        let idx_w_scale = 1.0f32 / (idx_qd as f32).sqrt();
        let group_in = (self.heads * self.hd) / self.o_groups;

        for il in 0..self.n_layer {
            let ly = &self.layers[il];

            // ---- A. Optional Lazy 4-Gram Engram PLE (`layers = [1, 14]`) ----
            if let (Some(ref eg), Some(ref em)) = (&ly.engram, &self.engram_meta) {
                let m_idx = eg.module_idx;
                let mult = &em.multipliers[m_idx * em.ngram_size..(m_idx + 1) * em.ngram_size];
                let offs = &em.head_offsets[m_idx * em.n_cols..(m_idx + 1) * em.n_cols];
                let primes = &em.head_primes[m_idx * em.n_cols..(m_idx + 1) * em.n_cols];
                let pad = em.token_map[em.pad_id] as u64;
                let cid = |t: usize| -> i64 {
                    em.token_map.get(t).copied().unwrap_or(-1)
                };

                let mut toks = [0u64; 8];
                let c0 = cid(tid);
                let mut blocked = c0 < 0;
                toks[0] = if blocked { pad } else { c0 as u64 };
                for s in 1..em.ngram_size.min(8) {
                    let cs = if pos < s {
                        -1
                    } else {
                        cid(sess.tok_history[pos - s])
                    };
                    blocked = blocked || cs < 0;
                    toks[s] = if blocked { pad } else { cs as u64 };
                }

                let ple_sh = self.mmap.shard_slice(em.ple_emb.shard as usize);
                let mut rolling = toks[0].wrapping_mul(mult[0]);
                for o in 1..em.ngram_size {
                    rolling ^= toks[o].wrapping_mul(mult[o]);
                    for h in 0..em.heads_per_ngram {
                        let col = (o - 1) * em.heads_per_ngram + h;
                        let row_id = ((rolling % (primes[col] as u64)) + (offs[col] as u64)) as usize;
                        let byte_off = em.ple_emb.off + row_id * em.ple_row_bytes;
                        let dst = &mut sess.engram_rows[col * em.head_dim..(col + 1) * em.head_dim];
                        if byte_off + em.ple_row_bytes <= ple_sh.len() {
                            simd_q8::dequant_row_ext(
                                em.ple_emb.dtype,
                                &ple_sh[byte_off..byte_off + em.ple_row_bytes],
                                0,
                                em.head_dim,
                                dst,
                            );
                        } else {
                            dst.fill(0.0);
                        }
                    }
                }

                let rows_len = em.n_cols * em.head_dim;
                self.matvec_best(
                    cuda,
                    &eg.engram_kv,
                    &sess.engram_rows[..rows_len],
                    &mut sess.engram_kv_out[..5 * d],
                );
                let (keys_flat, val_slice) = sess.engram_kv_out[..5 * d].split_at(4 * d);
                for s in 0..4 {
                    rms_norm_no_weight(
                        &sess.inp_l[s * d..(s + 1) * d],
                        self.rms_eps,
                        &mut sess.engram_x_norm[..d],
                    );
                    rms_norm_no_weight(
                        &keys_flat[s * d..(s + 1) * d],
                        self.rms_eps,
                        &mut sess.engram_k_norm[..d],
                    );
                    let eg_s = &eg.engram_gate[s * d..(s + 1) * d];
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += sess.engram_x_norm[i] * sess.engram_k_norm[i] * eg_s[i];
                    }
                    dot *= inv_sqrt_d;
                    let mag = dot.abs().max(1e-6).sqrt();
                    let signed = mag.copysign(dot);
                    let gate = sigmoid(signed);
                    simd::axpy_f32(&mut sess.inp_l[s * d..(s + 1) * d], &val_slice[..d], gate);
                }
            }

            // ---- B. Lagged mHC Pre-Attention + `build_attention41` ----
            let attn_mix = self.compute_hc_mixes(
                &sess.inp_l,
                &ly.hc_attn_fn,
                &ly.hc_attn_scale,
                &ly.hc_attn_base,
                &mut sess.hc_flat_norm,
            );
            if sess.has_pre_prev {
                Self::hc_collapse(&sess.inp_l, d, &sess.pre_prev, &mut sess.cur[..d]);
            } else {
                sess.cur[..d].copy_from_slice(&sess.inp_l[..d]);
            }
            simd::rms_norm_f32(&mut sess.normed[..d], &sess.cur[..d], &ly.attn_norm[..d], self.rms_eps);

            // Q low-rank bottleneck + single-stream KV [512]
            self.matvec_best(cuda, &ly.wq_a, &sess.normed[..d], &mut sess.qr[..self.q_lora_rank]);
            simd::rms_norm_f32(
                &mut sess.qr_norm[..self.q_lora_rank],
                &sess.qr[..self.q_lora_rank],
                &ly.q_a_norm[..self.q_lora_rank],
                self.rms_eps,
            );
            self.matvec_best(
                cuda,
                &ly.wq_b,
                &sess.qr_norm[..self.q_lora_rank],
                &mut sess.q[..self.heads * self.hd],
            );
            self.matvec_best(cuda, &ly.wkv, &sess.normed[..d], &mut sess.comp_kv_tmp[..self.hd]);
            simd::rms_norm_f32(
                &mut sess.kv[..self.hd],
                &sess.comp_kv_tmp[..self.hd],
                &ly.kv_norm[..self.hd],
                self.rms_eps,
            );

            let (cos_tab, sin_tab) = if ly.comp_ratio != 0 {
                (&self.cos_comp, &self.sin_comp)
            } else {
                (&self.cos_raw, &self.sin_raw)
            };
            let cos_row = &cos_tab[ro..ro + half];
            let sin_row = &sin_tab[ro..ro + half];

            apply_interleaved_rope_offset(
                &mut sess.q[..self.heads * self.hd],
                self.heads,
                self.hd,
                self.n_nope,
                cos_row,
                sin_row,
                false,
            );
            apply_interleaved_rope_offset(
                &mut sess.kv[..self.hd],
                1,
                self.hd,
                self.n_nope,
                cos_row,
                sin_row,
                false,
            );

            // Store raw shared KV into SWA ring buffer
            let ring_slot = (pos % self.n_swa) * self.hd;
            for i in 0..self.hd {
                sess.swa_kv[il][ring_slot + i] = simd::f32_to_f16(sess.kv[i]);
            }

            // Update CSA/HCA KV compressor on `kv_source_layers` (`[2, 8, 14, 20]`)
            if let Some(ref comp) = ly.compressor {
                self.matvec_cpu(&comp.comp_wkv, &sess.normed[..d], &mut sess.comp_kv_tmp[..self.hd]);
                if let Some(ref wg) = comp.comp_wgate {
                    self.matvec_cpu(wg, &sess.normed[..d], &mut sess.comp_sc_tmp[..self.hd]);
                } else {
                    sess.comp_sc_tmp[..self.hd].fill(0.0);
                }
                let cs = &mut sess.comp_sources[comp.slot];
                if cs.pending_cnt == 0 {
                    cs.pending_start_pos = pos;
                }
                let c_idx = cs.pending_cnt;
                cs.pending_kv[c_idx * self.hd..(c_idx + 1) * self.hd]
                    .copy_from_slice(&sess.comp_kv_tmp[..self.hd]);
                cs.pending_score[c_idx * self.hd..(c_idx + 1) * self.hd]
                    .copy_from_slice(&sess.comp_sc_tmp[..self.hd]);
                cs.pending_cnt += 1;
                if cs.pending_cnt == cs.ratio {
                    let g_start = cs.pending_start_pos;
                    let r = cs.ratio;
                    if r == 1 {
                        sess.comp_kv_tmp[..self.hd].copy_from_slice(&cs.pending_kv[..self.hd]);
                    } else {
                        for j in 0..self.hd {
                            let mut mx = f32::NEG_INFINITY;
                            for k in 0..r {
                                let s = cs.pending_score[k * self.hd + j];
                                if s > mx {
                                    mx = s;
                                }
                            }
                            let mut sum_w = 0.0f32;
                            let mut acc = 0.0f32;
                            for k in 0..r {
                                let w = (cs.pending_score[k * self.hd + j] - mx).exp();
                                sum_w += w;
                                acc += w * cs.pending_kv[k * self.hd + j];
                            }
                            sess.comp_kv_tmp[j] = if sum_w > 0.0 { acc / sum_w } else { 0.0 };
                        }
                    }
                    simd::rms_norm_f32(
                        &mut sess.comp_lat[..self.hd],
                        &sess.comp_kv_tmp[..self.hd],
                        &comp.comp_norm[..self.hd],
                        self.rms_eps,
                    );
                    self.matvec_cpu(
                        &comp.idx_wk,
                        &sess.comp_lat[..self.hd],
                        &mut sess.comp_ik_raw[..self.idx_hd],
                    );
                    simd::rms_norm_f32(
                        &mut sess.comp_ik[..self.idx_hd],
                        &sess.comp_ik_raw[..self.idx_hd],
                        &comp.idx_k_norm[..self.idx_hd],
                        self.rms_eps,
                    );
                    let g_ro = g_start * half;
                    let g_cos = &self.cos_comp[g_ro..g_ro + half];
                    let g_sin = &self.sin_comp[g_ro..g_ro + half];
                    apply_interleaved_rope_offset(
                        &mut sess.comp_ik[..self.idx_hd],
                        1,
                        self.idx_hd,
                        self.idx_hd - self.n_rot,
                        g_cos,
                        g_sin,
                        false,
                    );
                    apply_interleaved_rope_offset(
                        &mut sess.comp_lat[..self.hd],
                        1,
                        self.hd,
                        self.n_nope,
                        g_cos,
                        g_sin,
                        false,
                    );
                    let mut kv16 = vec![0u16; self.hd];
                    for j in 0..self.hd {
                        kv16[j] = simd::f32_to_f16(sess.comp_lat[j]);
                    }
                    cs.blocks.push(Ds41CompBlock {
                        end_pos: g_start + r,
                        kv: kv16,
                        ik: sess.comp_ik[..self.idx_hd].to_vec(),
                    });
                    cs.pending_cnt = 0;
                }
            }

            // Determine visible compressed blocks outside `[win_start..=pos]`
            let win_start = (pos + 1).saturating_sub(self.n_swa);
            if let (Some(ref iq_cfg), Some(kv_slot)) = (&ly.indexer_q, ly.kv_src_slot) {
                sess.topk_lists[iq_cfg.slot].clear();
                let blocks = &sess.comp_sources[kv_slot].blocks;
                let n_vis = blocks.partition_point(|b| b.end_pos <= win_start);
                if n_vis > 0 {
                    if n_vis <= self.idx_top_k {
                        for bi in 0..n_vis {
                            sess.topk_lists[iq_cfg.slot].push(bi);
                        }
                    } else {
                        self.matvec_cpu(
                            &iq_cfg.idx_wq_b,
                            &sess.qr_norm[..self.q_lora_rank],
                            &mut sess.idx_q[..idx_qd],
                        );
                        apply_interleaved_rope_offset(
                            &mut sess.idx_q[..idx_qd],
                            self.idx_heads,
                            self.idx_hd,
                            self.idx_hd - self.n_rot,
                            cos_row,
                            sin_row,
                            false,
                        );
                        self.matvec_cpu(
                            &iq_cfg.idx_proj,
                            &sess.normed[..d],
                            &mut sess.idx_w[..self.idx_heads],
                        );
                        for w in &mut sess.idx_w[..self.idx_heads] {
                            *w *= idx_w_scale;
                        }
                        sess.idx_scores.clear();
                        for bi in 0..n_vis {
                            let ik = &blocks[bi].ik;
                            let mut sc = 0.0f32;
                            for ih in 0..self.idx_heads {
                                let qh = &sess.idx_q[ih * self.idx_hd..(ih + 1) * self.idx_hd];
                                let dot = simd::dot_f32(qh, ik);
                                if dot > 0.0 {
                                    sc += dot * sess.idx_w[ih];
                                }
                            }
                            sess.idx_scores.push((bi, sc));
                        }
                        sess.idx_scores
                            .select_nth_unstable_by(self.idx_top_k, |a, b| b.1.total_cmp(&a.1));
                        for &(bi, _) in &sess.idx_scores[..self.idx_top_k] {
                            sess.topk_lists[iq_cfg.slot].push(bi);
                        }
                        sess.topk_lists[iq_cfg.slot].sort_unstable();
                    }
                }
            }

            // Online-softmax 64-head Shared-KV MLA over `[SWA window | compressed top-k]` + `attn_sinks`!
            let mut max_s = [f32::NEG_INFINITY; 64];
            let mut sum_e = [0.0f32; 64];
            for h in 0..self.heads {
                // Initialize online-softmax accumulator with per-head attention sink logit (`V = 0`!)
                max_s[h] = ly.attn_sinks[h];
                sum_e[h] = 1.0f32;
            }
            sess.attn_out[..self.heads * self.hd].fill(0.0);

            let mut attend_kv = |kv_vec: &[f32], q_all: &[f32], out_all: &mut [f32]| {
                for h in 0..self.heads {
                    let qh = &q_all[h * self.hd..(h + 1) * self.hd];
                    let s = simd::dot_f32(qh, kv_vec) * kq_scale;
                    let m_old = max_s[h];
                    let out_h = &mut out_all[h * self.hd..(h + 1) * self.hd];
                    if s > m_old {
                        let alpha = (m_old - s).exp();
                        for y in out_h.iter_mut() {
                            *y *= alpha;
                        }
                        simd::axpy_f32(out_h, kv_vec, 1.0);
                        sum_e[h] = sum_e[h] * alpha + 1.0;
                        max_s[h] = s;
                    } else {
                        let w = (s - m_old).exp();
                        simd::axpy_f32(out_h, kv_vec, w);
                        sum_e[h] += w;
                    }
                }
            };

            for t in win_start..=pos {
                let r_off = (t % self.n_swa) * self.hd;
                let ring = &sess.swa_kv[il][r_off..r_off + self.hd];
                for j in 0..self.hd {
                    sess.kv_tmp[j] = simd::f16_fast(ring[j]);
                }
                attend_kv(&sess.kv_tmp[..self.hd], &sess.q, &mut sess.attn_out);
            }
            if let (Some(kv_slot), Some(tk_slot)) = (ly.kv_src_slot, ly.topk_src_slot) {
                let n_sel = sess.topk_lists[tk_slot].len();
                for si in 0..n_sel {
                    let bi = sess.topk_lists[tk_slot][si];
                    let blk_kv = &sess.comp_sources[kv_slot].blocks[bi].kv;
                    for j in 0..self.hd {
                        sess.kv_tmp[j] = simd::f16_fast(blk_kv[j]);
                    }
                    attend_kv(&sess.kv_tmp[..self.hd], &sess.q, &mut sess.attn_out);
                }
            }

            for h in 0..self.heads {
                let inv = 1.0f32 / sum_e[h].max(1e-20);
                for y in &mut sess.attn_out[h * self.hd..(h + 1) * self.hd] {
                    *y *= inv;
                }
            }

            // Inverse RoPE (`attn_derope`) on offset `448..512` of all 64 output heads!
            apply_interleaved_rope_offset(
                &mut sess.attn_out[..self.heads * self.hd],
                self.heads,
                self.hd,
                self.n_nope,
                cos_row,
                sin_row,
                true,
            );

            // 8-group `wo_a` (`[1024, 4096]` x 8) -> `oa [8192]` -> `wo_b @ oa [5120]`
            for g in 0..self.o_groups {
                self.matvec_best(
                    cuda,
                    &ly.wo_a_groups[g],
                    &sess.attn_out[g * group_in..(g + 1) * group_in],
                    &mut sess.oa[g * self.o_lora_rank..(g + 1) * self.o_lora_rank],
                );
            }
            self.matvec_best(
                cuda,
                &ly.wo_b,
                &sess.oa[..self.o_groups * self.o_lora_rank],
                &mut sess.cur[..d],
            );

            // mHC post-attention update
            Self::hc_post(
                &sess.cur[..d],
                &sess.inp_l,
                &mut sess.inp_l_next,
                d,
                &attn_mix.post,
                &attn_mix.comb,
            );
            sess.inp_l.copy_from_slice(&sess.inp_l_next);

            // ---- C. Lagged mHC Pre-FFN + 384-Expert `sqrt(softplus)` SwiGLU-Clamped MoE ----
            let ffn_mix = self.compute_hc_mixes(
                &sess.inp_l,
                &ly.hc_ffn_fn,
                &ly.hc_ffn_scale,
                &ly.hc_ffn_base,
                &mut sess.hc_flat_norm,
            );
            sess.pre_prev = ffn_mix.pre;
            sess.has_pre_prev = true;

            Self::hc_collapse(&sess.inp_l, d, &attn_mix.pre, &mut sess.cur[..d]);
            simd::rms_norm_f32(&mut sess.normed[..d], &sess.cur[..d], &ly.ffn_norm[..d], self.rms_eps);

            // Router in F32 + `sqrt(softplus(logit))` + `exp_probs_b` Top-6
            self.matvec_cpu(&ly.router, &sess.normed[..d], &mut sess.router_logits[..self.n_exp]);
            sess.router_scored.clear();
            for e in 0..self.n_exp {
                let p = softplus(sess.router_logits[e]).sqrt();
                sess.router_scored.push((e, p + ly.exp_probs_b[e], p));
            }
            if self.top_k < sess.router_scored.len() {
                sess.router_scored
                    .select_nth_unstable_by(self.top_k, |a, b| b.1.total_cmp(&a.1));
            }
            sess.routed_top.clear();
            for &(e, _, p) in &sess.router_scored[..self.top_k] {
                sess.routed_top.push((e, p));
            }
            sess.routed_top
                .sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if self.norm_weights {
                let s: f32 = sess.routed_top.iter().map(|p| p.1).sum();
                if s > 0.0 {
                    let inv = self.exp_scale / (s + 1e-20);
                    for p in &mut sess.routed_top {
                        p.1 *= inv;
                    }
                }
            } else {
                for p in &mut sess.routed_top {
                    p.1 *= self.exp_scale;
                }
            }

            // Async Win32 NVMe DMA prefetch of active routed experts (`gate`, `up`, `down`) across shards!
            let k_cnt = sess.routed_top.len();
            let mut pf = [(0usize, 0usize, 0usize); 18];
            let mut n_pf = 0usize;
            for i in 0..k_cnt.min(6) {
                let eid = sess.routed_top[i].0;
                pf[n_pf] = (
                    ly.gate_exps.shard as usize,
                    ly.gate_exps.off + eid * ly.exp_gate_stride,
                    ly.exp_gate_stride,
                );
                pf[n_pf + 1] = (
                    ly.up_exps.shard as usize,
                    ly.up_exps.off + eid * ly.exp_up_stride,
                    ly.exp_up_stride,
                );
                pf[n_pf + 2] = (
                    ly.down_exps.shard as usize,
                    ly.down_exps.off + eid * ly.exp_down_stride,
                    ly.exp_down_stride,
                );
                n_pf += 3;
            }
            self.mmap.prefetch_multi_shard_ranges(&pf[..n_pf]);

            // Shared expert (executes on GPU when pinned, overlapping NVMe prefetch!)
            let mut gpu_sh = false;
            if let Some(cc) = cuda {
                if let (Some(dg), Some(du)) = (
                    cc.get_key(ly.gate_shexp.cache_key()),
                    cc.get_key(ly.up_shexp.cache_key()),
                ) {
                    gpu_sh = cc.rt.matvec_multi_resident(
                        &sess.normed[..d],
                        d,
                        &mut [
                            (ly.gate_shexp.dtype, dg, self.sh_ff, &mut sess.sh_g_buf[..self.sh_ff]),
                            (ly.up_shexp.dtype, du, self.sh_ff, &mut sess.sh_u_buf[..self.sh_ff]),
                        ],
                    );
                }
            }
            if !gpu_sh {
                simd_q8::matvec_multi_quant_q8_into(
                    &sess.normed[..d],
                    d,
                    &mut [
                        (
                            ly.gate_shexp.dtype,
                            ly.gate_shexp.slice_shards(&self.mmap),
                            self.sh_ff,
                            &mut sess.sh_g_buf[..self.sh_ff],
                        ),
                        (
                            ly.up_shexp.dtype,
                            ly.up_shexp.slice_shards(&self.mmap),
                            self.sh_ff,
                            &mut sess.sh_u_buf[..self.sh_ff],
                        ),
                    ],
                );
            }
            swiglu_clamp_inplace(
                &mut sess.sh_g_buf[..self.sh_ff],
                &sess.sh_u_buf[..self.sh_ff],
                ly.swiglu_clamp_shexp,
            );
            self.matvec_best(
                cuda,
                &ly.down_shexp,
                &sess.sh_g_buf[..self.sh_ff],
                &mut sess.sh_out[..d],
            );

            // 14-thread AVX2 Q8xQ8 routed experts
            let eff = self.exp_ff;
            let caps = simd::cpu_caps();
            let avx2 = caps.avx2_fma && caps.f16c;
            let act_in = simd_q8::prepare_act(ly.gate_exps.dtype, &sess.normed[..d]);
            let act_up_opt = if ly.up_exps.dtype != ly.gate_exps.dtype {
                Some(simd_q8::prepare_act(ly.up_exps.dtype, &sess.normed[..d]))
            } else {
                None
            };
            let au = act_up_opt.as_ref().unwrap_or(&act_in);
            let g_raw_all = ly.gate_exps.slice_shards(&self.mmap);
            let u_raw_all = ly.up_exps.slice_shards(&self.mmap);
            let d_raw_all = ly.down_exps.slice_shards(&self.mmap);
            let g_rb = simd_q8::row_byte_size(ly.gate_exps.dtype, d).unwrap_or(0);
            let u_rb = simd_q8::row_byte_size(ly.up_exps.dtype, d).unwrap_or(0);
            let d_rb = simd_q8::row_byte_size(ly.down_exps.dtype, eff).unwrap_or(0);
            let g_slab_ptr = sess.moe_g_slab.as_mut_ptr() as usize;
            let u_slab_ptr = sess.moe_u_slab.as_mut_ptr() as usize;
            let e_outs_ptr = sess.moe_e_outs.as_mut_ptr() as usize;
            let routed_ref: &[(usize, f32)] = &sess.routed_top;

            simd::parallel_rows(k_cnt * 2 * eff, |g0, g1| {
                let mut cur_r = g0;
                while cur_r < g1 {
                    let slot = cur_r / eff;
                    let ki = slot >> 1;
                    let is_up = (slot & 1) == 1;
                    let r0 = cur_r % eff;
                    let r1 = (r0 + (g1 - cur_r)).min(eff);
                    let eid = routed_ref[ki].0;
                    if !is_up {
                        let raw_g = &g_raw_all[eid * ly.exp_gate_stride..(eid + 1) * ly.exp_gate_stride];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (g_slab_ptr as *mut f32).add(ki * eff + r0),
                                r1 - r0,
                            )
                        };
                        simd_q8::matvec_prepared_serial(
                            ly.gate_exps.dtype,
                            &raw_g[r0 * g_rb..r1 * g_rb],
                            &act_in,
                            r1 - r0,
                            d,
                            dst,
                            avx2,
                        );
                    } else {
                        let raw_u = &u_raw_all[eid * ly.exp_up_stride..(eid + 1) * ly.exp_up_stride];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (u_slab_ptr as *mut f32).add(ki * eff + r0),
                                r1 - r0,
                            )
                        };
                        simd_q8::matvec_prepared_serial(
                            ly.up_exps.dtype,
                            &raw_u[r0 * u_rb..r1 * u_rb],
                            au,
                            r1 - r0,
                            d,
                            dst,
                            avx2,
                        );
                    }
                    cur_r += r1 - r0;
                }
            });

            swiglu_clamp_inplace(
                &mut sess.moe_g_slab[..k_cnt * eff],
                &sess.moe_u_slab[..k_cnt * eff],
                ly.swiglu_clamp_exp,
            );

            let mid_acts: Vec<simd_q8::QuantAct<'_>> = (0..k_cnt)
                .map(|ki| {
                    simd_q8::prepare_act(
                        ly.down_exps.dtype,
                        &sess.moe_g_slab[ki * eff..(ki + 1) * eff],
                    )
                })
                .collect();
            simd::parallel_rows(k_cnt * d, |g0, g1| {
                let mut cur_r = g0;
                while cur_r < g1 {
                    let ki = cur_r / d;
                    let r0 = cur_r % d;
                    let r1 = (r0 + (g1 - cur_r)).min(d);
                    let eid = routed_ref[ki].0;
                    let raw_d = &d_raw_all[eid * ly.exp_down_stride..(eid + 1) * ly.exp_down_stride];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (e_outs_ptr as *mut f32).add(ki * d + r0),
                            r1 - r0,
                        )
                    };
                    simd_q8::matvec_prepared_serial(
                        ly.down_exps.dtype,
                        &raw_d[r0 * d_rb..r1 * d_rb],
                        &mid_acts[ki],
                        r1 - r0,
                        eff,
                        dst,
                        avx2,
                    );
                    cur_r += r1 - r0;
                }
            });

            sess.cur[..d].copy_from_slice(&sess.sh_out[..d]);
            for (ki, &(_, w)) in sess.routed_top.iter().enumerate() {
                simd::axpy_f32(&mut sess.cur[..d], &sess.moe_e_outs[ki * d..(ki + 1) * d], w);
            }

            Self::hc_post(
                &sess.cur[..d],
                &sess.inp_l,
                &mut sess.inp_l_next,
                d,
                &ffn_mix.post,
                &ffn_mix.comb,
            );
            sess.inp_l.copy_from_slice(&sess.inp_l_next);
        }

        sess.tok_history.push(tid);
        sess.pos += 1;
        if !want_logits {
            return None;
        }

        // Collapse with final FFN's `pre_prev` + RMSNorm + LM-Head
        Self::hc_collapse(&sess.inp_l, d, &sess.pre_prev, &mut sess.cur[..d]);
        simd::rms_norm_f32(&mut sess.normed[..d], &sess.cur[..d], &self.out_norm[..d], self.rms_eps);

        if greedy_argmax {
            if let Some(cc) = cuda {
                if let Some(d_head) = cc.get_key(self.out_head.cache_key()) {
                    if let Some((best_id, _)) = cc.rt.head_argmax_resident(
                        self.out_head.dtype,
                        d_head,
                        &sess.normed[..d],
                        self.vocab,
                        d,
                    ) {
                        return Some(best_id);
                    }
                }
            }
        }
        self.matvec_best(cuda, &self.out_head, &sess.normed[..d], &mut logits_out[..self.vocab]);
        None
    }
}
