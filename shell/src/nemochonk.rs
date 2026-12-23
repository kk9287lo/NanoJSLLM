//! Pure-Rust Native `NemoChonk` Engine (`NemoChonk-Nano-95B-A7B`, Zero External Crates).
//!
//! Architecture highlights (`general.architecture == "nemochonk"`):
//! - 3-Stream Hyper-Connections (`n_stream = 3`: `hc_attn_read/write/mix`, `hc_ffn_read/write/mix`, `hc_moe_read`, `hc_head_read`)
//! - 3-Householder Gated DeltaProduct (`GDP`: `h=24, d=128, v=64, r=3, k=4`) on recurrent layers (`head_count_kv == 0`)
//! - NoPE Multi-Query Attention (`MQA`: `heads=16, kv_heads=1, hd=256`) + Lightning Indexer Top-2048 (`head_count_kv == 1`)
//! - Tanh-Softcapped ReLU^2 (`relu(tanh(x / 16) * 16)^2`) Dense FFN & 768-dim Latent Bottleneck 512-Expert MoE (`top_k = 10`)
//! - Hybrid Zero-Crate CUDA Tier-1/Tier-2 (`MXFP4` + `Q8_0` + `moe_relu2_burst_resident`) + 14T AVX2 Q8xQ8 + Multi-Shard NVMe Prefetch
//! - Zero heap allocations inside the token forward loop (`NemoChonkSession`).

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
fn relu2_tanh_clamp_inplace(buf: &mut [f32], limit: f32) {
    if limit > 0.0 {
        let inv = 1.0f32 / limit;
        for v in buf.iter_mut() {
            let x = *v;
            if x <= 0.0 {
                *v = 0.0;
            } else {
                let r = (x * inv).tanh() * limit;
                *v = r * r;
            }
        }
    } else {
        for v in buf.iter_mut() {
            let x = *v;
            *v = if x > 0.0 { x * x } else { 0.0 };
        }
    }
}

#[inline]
fn layer_norm_1d(src: &[f32], w: &[f32], b: &[f32], eps: f32, dst: &mut [f32]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    let inv_n = 1.0f32 / (n as f32);
    let mean = src.iter().copied().sum::<f32>() * inv_n;
    let mut var = 0.0f32;
    for &x in src {
        let d = x - mean;
        var += d * d;
    }
    let inv_std = 1.0f32 / (var * inv_n + eps).sqrt();
    for i in 0..n {
        dst[i] = (src[i] - mean) * inv_std * w[i] + b[i];
    }
}

pub(crate) enum NemoMixer {
    Gdp {
        wq: QMat,        // [h*d, dim] = [3072, 3072]
        wk: QMat,        // [r*h*d, dim] = [9216, 3072]
        wv: QMat,        // [r*h*v, dim] = [4608, 3072]
        wg: QMat,        // [h*v, dim] = [1536, 3072]
        wo: QMat,        // [dim, h*v] = [3072, 1536]
        ssm_alpha: QMat, // [h, dim] = [24, 3072]
        ssm_beta: QMat,  // [r*h, dim] = [72, 3072]
        ssm_conv1d: Vec<f32>, // [channels, d_conv] = [16896 * 4]
        ssm_a: Vec<f32>,      // [h] = [24]
        ssm_dt_b: Vec<f32>,   // [h] = [24]
        ssm_norm: Vec<f32>,   // [h*v] = [1536]
    },
    Mqa {
        slot: usize,
        wq: QMat, // [heads*hd, dim] = [4096, 3072]
        wk: QMat, // [hd, dim] = [256, 3072]
        wv: QMat, // [hd, dim] = [256, 3072]
        wo: QMat, // [dim, heads*hd] = [3072, 4096]
        idx_q_norm: Vec<f32>,
        idx_q_norm_b: Vec<f32>,
        idx_k_norm: Vec<f32>,
        idx_k_norm_b: Vec<f32>,
        idx_wq_b: QMat, // [idx_heads*idx_hd, dim] = [512, 3072]
        idx_wk: QMat,   // [idx_hd, dim] = [128, 3072]
        idx_proj: QMat, // [idx_heads, dim] = [4, 3072]
    },
}

pub(crate) enum NemoFfnKind {
    Dense {
        wu: QMat,
        wd: QMat,
        ff: usize,
    },
    LatentMoe {
        hc_moe_read: [f32; 3],
        pre_exp_norm: Vec<f32>,
        router: QMat,
        exp_probs_b: Vec<f32>,
        latent_down: QMat,
        latent_up: QMat,
        routed_norm: Vec<f32>,
        up_exps: QMat,
        down_exps: QMat,
        exp_up_stride: usize,
        exp_down_stride: usize,
        exp_ff: usize,
        up_shexp: QMat,
        down_shexp: QMat,
        sh_ff: usize,
    },
}

pub(crate) struct NemoFfnBlock {
    pub ffn_norm: Vec<f32>,
    pub hc_ffn_read: [f32; 3],
    pub hc_ffn_write: [f32; 3],
    pub hc_ffn_mix: [f32; 9],
    pub kind: NemoFfnKind,
}

pub(crate) struct NemoLayer {
    pub attn_norm: Vec<f32>,
    pub hc_attn_read: [f32; 3],
    pub hc_attn_write: [f32; 3],
    pub hc_attn_mix: [f32; 9],
    pub mixer: NemoMixer,
    pub ffn: Option<NemoFfnBlock>,
}

pub(crate) struct NemoChonkModel {
    pub mmap: Arc<MappedShardSet>,
    pub n_layer: usize,
    pub n_mqa_layers: usize,
    pub dim: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub heads: usize,
    pub hd: usize,
    pub idx_heads: usize,
    pub idx_hd: usize,
    pub idx_top_k: usize,
    pub ssm_h: usize,
    pub ssm_d: usize,
    pub ssm_v: usize,
    pub ssm_r: usize,
    pub ssm_k: usize,
    pub ssm_decay_min: f32,
    pub n_exp: usize,
    pub top_k: usize,
    pub moe_latent: usize,
    pub exp_scale: f32,
    pub norm_weights: bool,
    pub router_bias_on_logits: bool,
    pub relu_clamp: f32,
    pub rms_eps: f32,
    pub ln_eps: f32,
    pub max_ff: usize,
    pub max_exp_ff: usize,
    pub emb: QMat,
    pub out_norm: Vec<f32>,
    pub hc_head_read: [f32; 3],
    pub out_head: QMat,
    pub layers: Vec<NemoLayer>,
}

pub(crate) struct NemoGdpState {
    pub conv: Vec<f32>, // [ssm_k * channels]
    pub mat: Vec<f32>,  // [ssm_h * ssm_d * ssm_v]
}

pub(crate) struct NemoMqaCache {
    pub k: Vec<u16>,     // [ctx * hd] FP16
    pub v: Vec<u16>,     // [ctx * hd] FP16
    pub idx_k: Vec<f32>, // [ctx * idx_hd] F32
}

pub(crate) struct NemoChonkSession {
    pub pos: usize,
    pub gdp_states: Vec<Option<NemoGdpState>>,
    pub mqa_caches: Vec<NemoMqaCache>,
    // Preallocated zero-allocation hot-loop workspace
    streams: Vec<f32>,
    streams_next: Vec<f32>,
    cur: Vec<f32>,
    shortcut: Vec<f32>,
    has_shortcut: bool,
    tmp: Vec<f32>,
    qkv: Vec<f32>,
    mixed: Vec<f32>,
    gate: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    gdp_out: Vec<f32>,
    mqa_q: Vec<f32>,
    mqa_k: Vec<f32>,
    mqa_v: Vec<f32>,
    mqa_out: Vec<f32>,
    k_tmp: Vec<f32>,
    v_tmp: Vec<f32>,
    idx_norm_buf: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k: Vec<f32>,
    idx_w: Vec<f32>,
    idx_scores: Vec<(usize, f32)>,
    idx_sel: Vec<usize>,
    router_logits: Vec<f32>,
    router_scored: Vec<(usize, f32, f32)>,
    routed_top: Vec<(usize, f32)>,
    gpu_jobs: Vec<(u64, u64, f32)>,
    latent: Vec<f32>,
    latent_out: Vec<f32>,
    latent_normed: Vec<f32>,
    moe_u_slab: Vec<f32>,
    moe_e_outs: Vec<f32>,
    ffn_mid: Vec<f32>,
    sh_out: Vec<f32>,
}

impl NemoChonkSession {
    pub fn new(m: &NemoChonkModel) -> Self {
        let channels = m.ssm_h * (m.ssm_d + m.ssm_r * (m.ssm_d + m.ssm_v));
        let mut gdp_states = Vec::with_capacity(m.n_layer);
        for ly in &m.layers {
            match ly.mixer {
                NemoMixer::Gdp { .. } => gdp_states.push(Some(NemoGdpState {
                    conv: vec![0.0f32; m.ssm_k * channels],
                    mat: vec![0.0f32; m.ssm_h * m.ssm_d * m.ssm_v],
                })),
                NemoMixer::Mqa { .. } => gdp_states.push(None),
            }
        }
        let mut mqa_caches = Vec::with_capacity(m.n_mqa_layers);
        for _ in 0..m.n_mqa_layers {
            mqa_caches.push(NemoMqaCache {
                k: vec![0u16; m.ctx * m.hd],
                v: vec![0u16; m.ctx * m.hd],
                idx_k: vec![0.0f32; m.ctx * m.idx_hd],
            });
        }
        let qd = m.heads * m.hd;
        let max_mid = m.max_ff.max(m.max_exp_ff).max(1);
        Self {
            pos: 0,
            gdp_states,
            mqa_caches,
            streams: vec![0.0f32; 3 * m.dim],
            streams_next: vec![0.0f32; 3 * m.dim],
            cur: vec![0.0f32; m.dim],
            shortcut: vec![0.0f32; m.dim],
            has_shortcut: false,
            tmp: vec![0.0f32; m.dim],
            qkv: vec![0.0f32; channels],
            mixed: vec![0.0f32; channels],
            gate: vec![0.0f32; m.ssm_h * m.ssm_v],
            alpha: vec![0.0f32; m.ssm_h],
            beta: vec![0.0f32; m.ssm_h * m.ssm_r],
            gdp_out: vec![0.0f32; m.ssm_h * m.ssm_v],
            mqa_q: vec![0.0f32; qd],
            mqa_k: vec![0.0f32; m.hd],
            mqa_v: vec![0.0f32; m.hd],
            mqa_out: vec![0.0f32; qd],
            k_tmp: vec![0.0f32; m.hd],
            v_tmp: vec![0.0f32; m.hd],
            idx_norm_buf: vec![0.0f32; m.dim],
            idx_q: vec![0.0f32; m.idx_heads * m.idx_hd],
            idx_k: vec![0.0f32; m.idx_hd],
            idx_w: vec![0.0f32; m.idx_heads],
            idx_scores: Vec::with_capacity(m.ctx),
            idx_sel: Vec::with_capacity(m.idx_top_k.min(m.ctx)),
            router_logits: vec![0.0f32; m.n_exp.max(1)],
            router_scored: Vec::with_capacity(m.n_exp.max(1)),
            routed_top: Vec::with_capacity(m.top_k.max(1)),
            gpu_jobs: Vec::with_capacity(m.top_k.max(1)),
            latent: vec![0.0f32; m.moe_latent.max(1)],
            latent_out: vec![0.0f32; m.moe_latent.max(1)],
            latent_normed: vec![0.0f32; m.moe_latent.max(1)],
            moe_u_slab: vec![0.0f32; m.top_k.max(1) * m.max_exp_ff.max(1)],
            moe_e_outs: vec![0.0f32; m.top_k.max(1) * m.moe_latent.max(1)],
            ffn_mid: vec![0.0f32; max_mid],
            sh_out: vec![0.0f32; m.dim],
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for st in self.gdp_states.iter_mut().flatten() {
            st.conv.fill(0.0);
            st.mat.fill(0.0);
        }
    }
}

type RawTensorMap = HashMap<String, (Vec<usize>, u32, u16, usize, usize)>;

fn bind_2d(mmap: &MappedShardSet, tmap: &RawTensorMap, name: &str) -> Result<QMat, String> {
    let &(ref dims, dtype, shard, off, nbytes) = tmap
        .get(name)
        .ok_or_else(|| format!("missing NemoChonk tensor {}", name))?;
    let sh_len = mmap.shard_slice(shard as usize).len();
    if nbytes == 0 || off.checked_add(nbytes).map_or(true, |e| e > sh_len) {
        return Err(format!("NemoChonk tensor {} out of shard bounds", name));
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
        .ok_or_else(|| format!("missing NemoChonk 3D MoE tensor {}", name))?;
    let sh_len = mmap.shard_slice(shard as usize).len();
    if dims.len() < 3 || off.checked_add(nbytes).map_or(true, |e| e > sh_len) {
        return Err(format!("invalid NemoChonk 3D MoE tensor {}", name));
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
        .ok_or_else(|| format!("missing NemoChonk vector {}", name))?;
    let sh = mmap.shard_slice(shard as usize);
    if off.checked_add(nbytes).map_or(true, |e| e > sh.len()) {
        return Err(format!("NemoChonk vector {} out of bounds", name));
    }
    let n: usize = dims.iter().copied().product();
    let mut out = vec![0.0f32; n];
    simd_q8::dequant_row_ext(dtype, &sh[off..off + nbytes], 0, n, &mut out);
    Ok(out)
}

fn read_arr3(mmap: &MappedShardSet, tmap: &RawTensorMap, name: &str) -> Result<[f32; 3], String> {
    let v = read_f32_vec(mmap, tmap, name)?;
    if v.len() < 3 {
        return Err(format!("{} length {} < 3", name, v.len()));
    }
    Ok([v[0], v[1], v[2]])
}

fn read_arr9(mmap: &MappedShardSet, tmap: &RawTensorMap, name: &str) -> Result<[f32; 9], String> {
    let v = read_f32_vec(mmap, tmap, name)?;
    if v.len() < 9 {
        return Err(format!("{} length {} < 9", name, v.len()));
    }
    let mut a = [0.0f32; 9];
    a.copy_from_slice(&v[..9]);
    Ok(a)
}

impl NemoChonkModel {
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
        let get_f = |suf: &str, def: f32| -> f32 {
            meta.get(&format!("{}.{}", arch, suf))
                .and_then(|v| v.as_f32())
                .unwrap_or(def)
        };
        let get_u_arr = |suf: &str| -> Vec<u32> {
            match meta.get(&format!("{}.{}", arch, suf)) {
                Some(MetaVal::UIntArr(a)) => a.clone(),
                _ => Vec::new(),
            }
        };

        let emb = bind_2d(&mmap, tmap, "token_embd.weight")?;
        let out_head = bind_2d(&mmap, tmap, "output.weight").unwrap_or(emb);
        let out_norm = read_f32_vec(&mmap, tmap, "output_norm.weight")?;
        let hc_head_read = read_arr3(&mmap, tmap, "hc_head_read.weight")?;
        let vocab = emb.rows;
        let dim = get_u("embedding_length", emb.cols);

        let block_all = get_u("block_count", 40);
        let nextn = get_u("nextn_predict_layers", 0);
        let mut n_layer = block_all.saturating_sub(nextn);
        while n_layer > 0 && !tmap.contains_key(&format!("blk.{}.hc_attn_read.weight", n_layer - 1)) {
            n_layer -= 1;
        }
        if n_layer == 0 {
            return Err("NemoChonk trunk has 0 layers".to_string());
        }

        let raw_ctx = get_u("context_length", 16384);
        let ctx = raw_ctx.clamp(256, 16_384);
        let heads = get_u("attention.head_count", 16);
        let hd = get_u("attention.key_length", 256);
        let idx_heads = get_u("attention.indexer.head_count", 4);
        let idx_hd = get_u("attention.indexer.key_length", 128);
        let idx_top_k = get_u("attention.indexer.top_k", 2048).max(1);
        let ssm_h = get_u("ssm.group_count", 24);
        let ssm_d = get_u("ssm.state_size", 128);
        let ssm_inner = get_u("ssm.inner_size", 1536);
        let ssm_v = (ssm_inner / ssm_h.max(1)).max(1);
        let ssm_r = 3usize;
        let ssm_k = get_u("ssm.conv_kernel", 4).max(1);
        let ssm_decay_min = get_f("ssm.decay_min", 0.0);
        let n_exp = get_u("expert_count", 512);
        let top_k = get_u("expert_used_count", 10).max(1);
        let moe_latent = get_u("moe_latent_size", 768);
        let exp_scale = get_f("expert_weights_scale", 3.16);
        let norm_weights = get_u("expert_weights_norm", 1) != 0;
        let router_bias_on_logits = match meta.get(&format!("{}.router_bias_space", arch)) {
            Some(MetaVal::Str(s)) => s == "logit",
            _ => false,
        };
        let rms_eps = get_f("attention.layer_norm_rms_epsilon", 1e-5).max(1e-20);
        let ln_eps = get_f("attention.layer_norm_epsilon", 1e-6).max(1e-20);
        let kv_heads_arr = get_u_arr("attention.head_count_kv");

        let mut layers = Vec::with_capacity(n_layer);
        let mut n_mqa_layers = 0usize;
        let mut max_ff = 0usize;
        let mut max_exp_ff = 0usize;

        for il in 0..n_layer {
            let p = format!("blk.{}.", il);
            let attn_norm = read_f32_vec(&mmap, tmap, &format!("{}attn_norm.weight", p))?;
            let hc_attn_read = read_arr3(&mmap, tmap, &format!("{}hc_attn_read.weight", p))?;
            let hc_attn_write = read_arr3(&mmap, tmap, &format!("{}hc_attn_write.weight", p))?;
            let hc_attn_mix = read_arr9(&mmap, tmap, &format!("{}hc_attn_mix.weight", p))?;

            let is_recr = kv_heads_arr
                .get(il)
                .map(|&v| v == 0)
                .unwrap_or_else(|| tmap.contains_key(&format!("{}ssm_conv1d.weight", p)));

            let mixer = if is_recr {
                let wq = bind_2d(&mmap, tmap, &format!("{}attn_q.weight", p))?;
                let wk = bind_2d(&mmap, tmap, &format!("{}attn_k.weight", p))?;
                let wv = bind_2d(&mmap, tmap, &format!("{}attn_v.weight", p))?;
                let wg = bind_2d(&mmap, tmap, &format!("{}attn_gate.weight", p))?;
                let wo = bind_2d(&mmap, tmap, &format!("{}attn_output.weight", p))?;
                let ssm_alpha = bind_2d(&mmap, tmap, &format!("{}ssm_alpha.weight", p))?;
                let ssm_beta = bind_2d(&mmap, tmap, &format!("{}ssm_beta.weight", p))?;
                let ssm_conv1d = read_f32_vec(&mmap, tmap, &format!("{}ssm_conv1d.weight", p))?;
                let ssm_a = read_f32_vec(&mmap, tmap, &format!("{}ssm_a.weight", p))
                    .or_else(|_| read_f32_vec(&mmap, tmap, &format!("{}ssm_a", p)))?;
                let ssm_dt_b = read_f32_vec(&mmap, tmap, &format!("{}ssm_dt.bias", p))?;
                let ssm_norm = read_f32_vec(&mmap, tmap, &format!("{}ssm_norm.weight", p))?;
                NemoMixer::Gdp {
                    wq,
                    wk,
                    wv,
                    wg,
                    wo,
                    ssm_alpha,
                    ssm_beta,
                    ssm_conv1d,
                    ssm_a,
                    ssm_dt_b,
                    ssm_norm,
                }
            } else {
                let slot = n_mqa_layers;
                n_mqa_layers += 1;
                let wq = bind_2d(&mmap, tmap, &format!("{}attn_q.weight", p))?;
                let wk = bind_2d(&mmap, tmap, &format!("{}attn_k.weight", p))?;
                let wv = bind_2d(&mmap, tmap, &format!("{}attn_v.weight", p))?;
                let wo = bind_2d(&mmap, tmap, &format!("{}attn_output.weight", p))?;
                let idx_q_norm = read_f32_vec(&mmap, tmap, &format!("{}indexer.q_norm.weight", p))?;
                let idx_q_norm_b = read_f32_vec(&mmap, tmap, &format!("{}indexer.q_norm.bias", p))?;
                let idx_k_norm = read_f32_vec(&mmap, tmap, &format!("{}indexer.k_norm.weight", p))?;
                let idx_k_norm_b = read_f32_vec(&mmap, tmap, &format!("{}indexer.k_norm.bias", p))?;
                let idx_wq_b = bind_2d(&mmap, tmap, &format!("{}indexer.attn_q_b.weight", p))?;
                let idx_wk = bind_2d(&mmap, tmap, &format!("{}indexer.attn_k.weight", p))?;
                let idx_proj = bind_2d(&mmap, tmap, &format!("{}indexer.proj.weight", p))?;
                NemoMixer::Mqa {
                    slot,
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_wq_b,
                    idx_wk,
                    idx_proj,
                }
            };

            let ffn = if tmap.contains_key(&format!("{}ffn_norm.weight", p)) {
                let ffn_norm = read_f32_vec(&mmap, tmap, &format!("{}ffn_norm.weight", p))?;
                let hc_ffn_read = read_arr3(&mmap, tmap, &format!("{}hc_ffn_read.weight", p))?;
                let hc_ffn_write = read_arr3(&mmap, tmap, &format!("{}hc_ffn_write.weight", p))?;
                let hc_ffn_mix = read_arr9(&mmap, tmap, &format!("{}hc_ffn_mix.weight", p))?;
                let kind = if tmap.contains_key(&format!("{}ffn_gate_inp.weight", p)) {
                    let hc_moe_read = read_arr3(&mmap, tmap, &format!("{}hc_moe_read.weight", p))?;
                    let pre_exp_norm = read_f32_vec(&mmap, tmap, &format!("{}ffn_pre_exp_norm.weight", p))?;
                    let router = bind_2d(&mmap, tmap, &format!("{}ffn_gate_inp.weight", p))?;
                    let exp_probs_b = read_f32_vec(&mmap, tmap, &format!("{}exp_probs_b.bias", p))?;
                    let latent_down = bind_2d(&mmap, tmap, &format!("{}ffn_latent_down.weight", p))?;
                    let latent_up = bind_2d(&mmap, tmap, &format!("{}ffn_latent_up.weight", p))?;
                    let routed_norm = read_f32_vec(&mmap, tmap, &format!("{}ffn_routed_norm.weight", p))?;
                    let (up_exps, _, exp_ff, exp_up_stride) =
                        bind_3d_moe(&mmap, tmap, &format!("{}ffn_up_exps.weight", p))?;
                    let (down_exps, _, _, exp_down_stride) =
                        bind_3d_moe(&mmap, tmap, &format!("{}ffn_down_exps.weight", p))?;
                    let up_shexp = bind_2d(&mmap, tmap, &format!("{}ffn_up_shexp.weight", p))?;
                    let down_shexp = bind_2d(&mmap, tmap, &format!("{}ffn_down_shexp.weight", p))?;
                    let sh_ff = up_shexp.rows;
                    max_exp_ff = max_exp_ff.max(exp_ff);
                    max_ff = max_ff.max(sh_ff);
                    NemoFfnKind::LatentMoe {
                        hc_moe_read,
                        pre_exp_norm,
                        router,
                        exp_probs_b,
                        latent_down,
                        latent_up,
                        routed_norm,
                        up_exps,
                        down_exps,
                        exp_up_stride,
                        exp_down_stride,
                        exp_ff,
                        up_shexp,
                        down_shexp,
                        sh_ff,
                    }
                } else {
                    let wu = bind_2d(&mmap, tmap, &format!("{}ffn_up.weight", p))?;
                    let wd = bind_2d(&mmap, tmap, &format!("{}ffn_down.weight", p))?;
                    let ff = wu.rows;
                    max_ff = max_ff.max(ff);
                    NemoFfnKind::Dense { wu, wd, ff }
                };
                Some(NemoFfnBlock {
                    ffn_norm,
                    hc_ffn_read,
                    hc_ffn_write,
                    hc_ffn_mix,
                    kind,
                })
            } else {
                None
            };

            layers.push(NemoLayer {
                attn_norm,
                hc_attn_read,
                hc_attn_write,
                hc_attn_mix,
                mixer,
                ffn,
            });
        }

        Ok(Self {
            mmap,
            n_layer,
            n_mqa_layers,
            dim,
            vocab,
            ctx,
            heads,
            hd,
            idx_heads,
            idx_hd,
            idx_top_k,
            ssm_h,
            ssm_d,
            ssm_v,
            ssm_r,
            ssm_k,
            ssm_decay_min,
            n_exp,
            top_k: top_k.min(n_exp),
            moe_latent,
            exp_scale,
            norm_weights,
            router_bias_on_logits,
            relu_clamp: 16.0,
            rms_eps,
            ln_eps,
            max_ff,
            max_exp_ff,
            emb,
            out_norm,
            hc_head_read,
            out_head,
            layers,
        })
    }

    /// Pin Tier-1 projections (LM-Head + GDP/MQA + Dense FFN + Latent projections + Shared Experts)
    /// and as many Tier-2 `MXFP4` / `Q8_0` LatentMoE expert layers as fit cleanly in VRAM!
    pub fn pin_cuda(&self, cache: &mut CudaModelCache) -> (usize, usize) {
        let pin = |c: &mut CudaModelCache, m: &QMat| -> bool {
            if !cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols) {
                return false;
            }
            c.try_pin_key(m.cache_key(), m.slice_shards(&self.mmap))
        };

        pin(cache, &self.out_head);
        for ly in &self.layers {
            match &ly.mixer {
                NemoMixer::Gdp {
                    wq,
                    wk,
                    wv,
                    wg,
                    wo,
                    ssm_alpha,
                    ssm_beta,
                    ..
                } => {
                    pin(cache, wq);
                    pin(cache, wk);
                    pin(cache, wv);
                    pin(cache, wg);
                    pin(cache, wo);
                    pin(cache, ssm_alpha);
                    pin(cache, ssm_beta);
                }
                NemoMixer::Mqa {
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_wq_b,
                    idx_wk,
                    idx_proj,
                    ..
                } => {
                    pin(cache, wq);
                    pin(cache, wk);
                    pin(cache, wv);
                    pin(cache, wo);
                    pin(cache, idx_wq_b);
                    pin(cache, idx_wk);
                    pin(cache, idx_proj);
                }
            }
            if let Some(ref fb) = ly.ffn {
                match &fb.kind {
                    NemoFfnKind::Dense { wu, wd, .. } => {
                        pin(cache, wu);
                        pin(cache, wd);
                    }
                    NemoFfnKind::LatentMoe {
                        latent_down,
                        latent_up,
                        up_shexp,
                        down_shexp,
                        ..
                    } => {
                        // Keep small router [512x3072] on CPU to avoid an extra WDDM stream sync per layer
                        pin(cache, latent_down);
                        pin(cache, latent_up);
                        pin(cache, up_shexp);
                        pin(cache, down_shexp);
                    }
                }
            }
        }

        #[cfg(windows)]
        let safe_limit = cache.budget_bytes.saturating_sub(768 * 1_048_576);
        #[cfg(not(windows))]
        let safe_limit = cache.budget_bytes;

        let mut total_moe = 0usize;
        let mut gpu_moe = 0usize;
        for ly in &self.layers {
            if let Some(NemoFfnBlock {
                kind:
                    NemoFfnKind::LatentMoe {
                        ref up_exps,
                        ref down_exps,
                        ..
                    },
                ..
            }) = ly.ffn
            {
                total_moe += 1;
                if !cuda_gpu::dtype_cols_gpu_supported(up_exps.dtype, up_exps.cols)
                    || !cuda_gpu::dtype_cols_gpu_supported(down_exps.dtype, down_exps.cols)
                {
                    continue;
                }
                let need = up_exps.nbytes.saturating_add(down_exps.nbytes);
                if cache.used_bytes.saturating_add(need) <= safe_limit {
                    let ok_u = pin(cache, up_exps);
                    let ok_d = ok_u && pin(cache, down_exps);
                    if ok_d {
                        gpu_moe += 1;
                    } else if ok_u {
                        cache.unpin_key(up_exps.cache_key(), up_exps.nbytes);
                    }
                }
            }
        }
        cache.rt.flush_uploads();
        (gpu_moe, total_moe)
    }

    #[inline]
    fn matvec_cpu(&self, mat: &QMat, x: &[f32], out: &mut [f32]) {
        let raw = mat.slice_shards(&self.mmap);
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

    #[inline]
    fn hc_read3(
        streams: &[f32],
        dim: usize,
        w: &[f32; 3],
        norm_w: &[f32],
        eps: f32,
        tmp: &mut [f32],
        out: &mut [f32],
    ) {
        let (s0, rest) = streams.split_at(dim);
        let (s1, s2) = rest.split_at(dim);
        let w0 = w[0];
        let w1 = w[1];
        let w2 = w[2];
        for i in 0..dim {
            tmp[i] = w0 * s0[i] + w1 * s1[i] + w2 * s2[i];
        }
        simd::rms_norm_f32(&mut out[..dim], &tmp[..dim], &norm_w[..dim], eps);
    }

    #[inline]
    fn hc_write3(
        streams: &mut [f32],
        streams_next: &mut [f32],
        dim: usize,
        mix: &[f32; 9],
        w: &[f32; 3],
        update: &[f32],
    ) {
        let (s0, rest) = streams.split_at(dim);
        let (s1, s2) = rest.split_at(dim);
        for j in 0..3 {
            let m0 = mix[j * 3];
            let m1 = mix[j * 3 + 1];
            let m2 = mix[j * 3 + 2];
            let wj = w[j];
            let dst = &mut streams_next[j * dim..(j + 1) * dim];
            for i in 0..dim {
                dst[i] = m0 * s0[i] + m1 * s1[i] + m2 * s2[i] + wj * update[i];
            }
        }
        streams[..3 * dim].copy_from_slice(&streams_next[..3 * dim]);
    }

    /// Execute one token forward pass (`want_logits == false` skips LM-Head on intermediate prefill tokens).
    /// Returns `Some(best_id)` when GPU resident argmax handled greedy decode directly!
    pub fn forward_one(
        &self,
        sess: &mut NemoChonkSession,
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

        // 1. Token embedding -> replicate across 3 Hyper-Connection streams
        let tid = tok_id.min(self.vocab.saturating_sub(1));
        simd_q8::dequant_row_ext(
            self.emb.dtype,
            self.emb.slice_shards(&self.mmap),
            tid,
            d,
            &mut sess.cur[..d],
        );
        for s in 0..3 {
            sess.streams[s * d..(s + 1) * d].copy_from_slice(&sess.cur[..d]);
        }

        let ssm_h = self.ssm_h;
        let ssm_d = self.ssm_d;
        let ssm_v = self.ssm_v;
        let ssm_r = self.ssm_r;
        let ssm_k = self.ssm_k;
        let q_len = ssm_h * ssm_d;
        let k_len = ssm_r * ssm_h * ssm_d;
        let v_len = ssm_r * ssm_h * ssm_v;
        let channels = q_len + k_len + v_len;
        let q_scale = 1.0f32 / (ssm_d as f32).sqrt();
        let mqa_qd = self.heads * self.hd;
        let mqa_scale = 1.0f32 / (self.hd as f32).sqrt();
        let idx_qd = self.idx_heads * self.idx_hd;
        let idx_w_scale = 1.0f32 / (idx_qd as f32).sqrt();

        for il in 0..self.n_layer {
            let ly = &self.layers[il];

            // Read attn input + pre-attn MoE shortcut BEFORE attn write!
            Self::hc_read3(
                &sess.streams,
                d,
                &ly.hc_attn_read,
                &ly.attn_norm,
                self.rms_eps,
                &mut sess.tmp,
                &mut sess.cur,
            );
            sess.has_shortcut = false;
            if let Some(NemoFfnBlock {
                kind:
                    NemoFfnKind::LatentMoe {
                        ref hc_moe_read,
                        ref pre_exp_norm,
                        ..
                    },
                ..
            }) = ly.ffn
            {
                Self::hc_read3(
                    &sess.streams,
                    d,
                    hc_moe_read,
                    pre_exp_norm,
                    self.rms_eps,
                    &mut sess.tmp,
                    &mut sess.shortcut,
                );
                sess.has_shortcut = true;
            }

            // ---- Mixer: 3-Householder GDP or NoPE MQA + Indexer ----
            match &ly.mixer {
                NemoMixer::Gdp {
                    wq,
                    wk,
                    wv,
                    wg,
                    wo,
                    ssm_alpha,
                    ssm_beta,
                    ssm_conv1d,
                    ssm_a,
                    ssm_dt_b,
                    ssm_norm,
                } => {
                    let mut gpu_batch = false;
                    if let Some(cc) = cuda {
                        if let (
                            Some(dq),
                            Some(dk),
                            Some(dv),
                            Some(dg),
                            Some(da),
                            Some(db),
                        ) = (
                            cc.get_key(wq.cache_key()),
                            cc.get_key(wk.cache_key()),
                            cc.get_key(wv.cache_key()),
                            cc.get_key(wg.cache_key()),
                            cc.get_key(ssm_alpha.cache_key()),
                            cc.get_key(ssm_beta.cache_key()),
                        ) {
                            let (q_s, rest) = sess.qkv.split_at_mut(q_len);
                            let (k_s, v_s) = rest.split_at_mut(k_len);
                            gpu_batch = cc.rt.matvec_multi_resident(
                                &sess.cur[..d],
                                d,
                                &mut [
                                    (wq.dtype, dq, q_len, q_s),
                                    (wk.dtype, dk, k_len, k_s),
                                    (wv.dtype, dv, v_len, &mut v_s[..v_len]),
                                    (wg.dtype, dg, ssm_h * ssm_v, &mut sess.gate[..ssm_h * ssm_v]),
                                    (ssm_alpha.dtype, da, ssm_h, &mut sess.alpha[..ssm_h]),
                                    (ssm_beta.dtype, db, ssm_h * ssm_r, &mut sess.beta[..ssm_h * ssm_r]),
                                ],
                            );
                        }
                    }
                    if !gpu_batch {
                        let (q_s, rest) = sess.qkv.split_at_mut(q_len);
                        let (k_s, v_s) = rest.split_at_mut(k_len);
                        simd_q8::matvec_multi_quant_q8_into(
                            &sess.cur[..d],
                            d,
                            &mut [
                                (wq.dtype, wq.slice_shards(&self.mmap), q_len, q_s),
                                (wk.dtype, wk.slice_shards(&self.mmap), k_len, k_s),
                                (wv.dtype, wv.slice_shards(&self.mmap), v_len, &mut v_s[..v_len]),
                                (
                                    wg.dtype,
                                    wg.slice_shards(&self.mmap),
                                    ssm_h * ssm_v,
                                    &mut sess.gate[..ssm_h * ssm_v],
                                ),
                                (
                                    ssm_alpha.dtype,
                                    ssm_alpha.slice_shards(&self.mmap),
                                    ssm_h,
                                    &mut sess.alpha[..ssm_h],
                                ),
                                (
                                    ssm_beta.dtype,
                                    ssm_beta.slice_shards(&self.mmap),
                                    ssm_h * ssm_r,
                                    &mut sess.beta[..ssm_h * ssm_r],
                                ),
                            ],
                        );
                    }

                    let st = sess.gdp_states[il].as_mut().unwrap();
                    if ssm_k > 1 {
                        st.conv.copy_within(channels..ssm_k * channels, 0);
                    }
                    st.conv[(ssm_k - 1) * channels..ssm_k * channels]
                        .copy_from_slice(&sess.qkv[..channels]);

                    for c in 0..channels {
                        let mut acc = 0.0f32;
                        let w_off = c * ssm_k;
                        for ki in 0..ssm_k {
                            acc += st.conv[ki * channels + c] * ssm_conv1d[w_off + ki];
                        }
                        sess.mixed[c] = silu(acc);
                    }

                    // 3-Householder Gated DeltaProduct across 24 heads in parallel!
                    let mixed_ref: &[f32] = &sess.mixed[..channels];
                    let alpha_ref: &[f32] = &sess.alpha[..ssm_h];
                    let beta_ref: &[f32] = &sess.beta[..ssm_h * ssm_r];
                    let gate_ref: &[f32] = &sess.gate[..ssm_h * ssm_v];
                    let mat_ptr = st.mat.as_mut_ptr() as usize;
                    let out_ptr = sess.gdp_out.as_mut_ptr() as usize;
                    let decay_min = self.ssm_decay_min;
                    let eps_rms = self.rms_eps;

                    simd::parallel_rows(ssm_h, |h0, h1| {
                        let mut q_hat = [0.0f32; 128];
                        let mut k_hat = [0.0f32; 128];
                        let mut v_pred = [0.0f32; 64];
                        for hh in h0..h1 {
                            let s_mat = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (mat_ptr as *mut f32).add(hh * ssm_d * ssm_v),
                                    ssm_d * ssm_v,
                                )
                            };
                            let oh = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (out_ptr as *mut f32).add(hh * ssm_v),
                                    ssm_v,
                                )
                            };

                            // Step 0 decay: g = softplus(alpha + dt_b) * ssm_a
                            let mut g = softplus(alpha_ref[hh] + ssm_dt_b[hh]) * ssm_a[hh];
                            if decay_min < 0.0 {
                                g = g.clamp(decay_min, 0.0);
                            }
                            let decay = g.exp();

                            for step in 0..ssm_r {
                                let k_off = q_len + (step * ssm_h + hh) * ssm_d;
                                let kh = &mixed_ref[k_off..k_off + ssm_d];
                                let k_inv =
                                    1.0f32 / (kh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                                for i in 0..ssm_d {
                                    k_hat[i] = kh[i] * k_inv;
                                }
                                let v_off = q_len + k_len + (step * ssm_h + hh) * ssm_v;
                                let vh = &mixed_ref[v_off..v_off + ssm_v];
                                let beta_val = sigmoid(beta_ref[step * ssm_h + hh]);

                                v_pred.fill(0.0);
                                if step == 0 {
                                    for i in 0..ssm_d {
                                        let ki = k_hat[i];
                                        let row = &mut s_mat[i * ssm_v..(i + 1) * ssm_v];
                                        for j in 0..ssm_v {
                                            let sv = row[j] * decay;
                                            row[j] = sv;
                                            v_pred[j] += sv * ki;
                                        }
                                    }
                                } else {
                                    for i in 0..ssm_d {
                                        let ki = k_hat[i];
                                        let row = &s_mat[i * ssm_v..(i + 1) * ssm_v];
                                        for j in 0..ssm_v {
                                            v_pred[j] += row[j] * ki;
                                        }
                                    }
                                }

                                if step + 1 < ssm_r {
                                    for i in 0..ssm_d {
                                        let ki = k_hat[i];
                                        let row = &mut s_mat[i * ssm_v..(i + 1) * ssm_v];
                                        for j in 0..ssm_v {
                                            row[j] += ki * beta_val * (vh[j] - v_pred[j]);
                                        }
                                    }
                                } else {
                                    // Final step: update state AND read out = S^T @ (l2_norm(q) / sqrt(d))
                                    let q_off = hh * ssm_d;
                                    let qh = &mixed_ref[q_off..q_off + ssm_d];
                                    let q_inv = q_scale
                                        / (qh.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
                                    for i in 0..ssm_d {
                                        q_hat[i] = qh[i] * q_inv;
                                    }
                                    oh.fill(0.0);
                                    for i in 0..ssm_d {
                                        let ki = k_hat[i];
                                        let qi = q_hat[i];
                                        let row = &mut s_mat[i * ssm_v..(i + 1) * ssm_v];
                                        for j in 0..ssm_v {
                                            let sv = row[j] + ki * beta_val * (vh[j] - v_pred[j]);
                                            row[j] = sv;
                                            oh[j] += sv * qi;
                                        }
                                    }
                                    // Gate with silu(wg @ x), per-head RMSNorm, then * ssm_norm
                                    let gh = &gate_ref[hh * ssm_v..(hh + 1) * ssm_v];
                                    let mut ss = 0.0f32;
                                    for j in 0..ssm_v {
                                        let y = oh[j] * silu(gh[j]);
                                        oh[j] = y;
                                        ss += y * y;
                                    }
                                    let inv = 1.0f32 / (ss / (ssm_v as f32) + eps_rms).sqrt();
                                    let nw = &ssm_norm[hh * ssm_v..(hh + 1) * ssm_v];
                                    for j in 0..ssm_v {
                                        oh[j] = oh[j] * inv * nw[j];
                                    }
                                }
                            }
                        }
                    });

                    self.matvec_best(cuda, wo, &sess.gdp_out[..ssm_h * ssm_v], &mut sess.cur[..d]);
                }
                NemoMixer::Mqa {
                    slot,
                    wq,
                    wk,
                    wv,
                    wo,
                    idx_q_norm,
                    idx_q_norm_b,
                    idx_k_norm,
                    idx_k_norm_b,
                    idx_wq_b,
                    idx_wk,
                    idx_proj,
                } => {
                    let mut gpu_qkv = false;
                    if let Some(cc) = cuda {
                        if let (Some(dq), Some(dk), Some(dv), Some(dik)) = (
                            cc.get_key(wq.cache_key()),
                            cc.get_key(wk.cache_key()),
                            cc.get_key(wv.cache_key()),
                            cc.get_key(idx_wk.cache_key()),
                        ) {
                            gpu_qkv = cc.rt.matvec_multi_resident(
                                &sess.cur[..d],
                                d,
                                &mut [
                                    (wq.dtype, dq, mqa_qd, &mut sess.mqa_q[..mqa_qd]),
                                    (wk.dtype, dk, self.hd, &mut sess.mqa_k[..self.hd]),
                                    (wv.dtype, dv, self.hd, &mut sess.mqa_v[..self.hd]),
                                    (idx_wk.dtype, dik, self.idx_hd, &mut sess.idx_k[..self.idx_hd]),
                                ],
                            );
                        }
                    }
                    if !gpu_qkv {
                        simd_q8::matvec_multi_quant_q8_into(
                            &sess.cur[..d],
                            d,
                            &mut [
                                (wq.dtype, wq.slice_shards(&self.mmap), mqa_qd, &mut sess.mqa_q[..mqa_qd]),
                                (wk.dtype, wk.slice_shards(&self.mmap), self.hd, &mut sess.mqa_k[..self.hd]),
                                (wv.dtype, wv.slice_shards(&self.mmap), self.hd, &mut sess.mqa_v[..self.hd]),
                                (
                                    idx_wk.dtype,
                                    idx_wk.slice_shards(&self.mmap),
                                    self.idx_hd,
                                    &mut sess.idx_k[..self.idx_hd],
                                ),
                            ],
                        );
                    }

                    // Store MQA K/V (FP16) and LayerNormed Indexer K into cache
                    let mc = &mut sess.mqa_caches[*slot];
                    let kv_base = pos * self.hd;
                    for i in 0..self.hd {
                        mc.k[kv_base + i] = simd::f32_to_f16(sess.mqa_k[i]);
                        mc.v[kv_base + i] = simd::f32_to_f16(sess.mqa_v[i]);
                    }
                    let ik_dst = &mut mc.idx_k[pos * self.idx_hd..(pos + 1) * self.idx_hd];
                    layer_norm_1d(
                        &sess.idx_k[..self.idx_hd],
                        idx_k_norm,
                        idx_k_norm_b,
                        self.ln_eps,
                        ik_dst,
                    );

                    let n_kv = pos + 1;
                    sess.idx_sel.clear();
                    if n_kv > self.idx_top_k {
                        layer_norm_1d(
                            &sess.cur[..d],
                            idx_q_norm,
                            idx_q_norm_b,
                            self.ln_eps,
                            &mut sess.idx_norm_buf[..d],
                        );
                        self.matvec_best(
                            cuda,
                            idx_wq_b,
                            &sess.idx_norm_buf[..d],
                            &mut sess.idx_q[..idx_qd],
                        );
                        self.matvec_best(
                            cuda,
                            idx_proj,
                            &sess.cur[..d],
                            &mut sess.idx_w[..self.idx_heads],
                        );
                        for w in &mut sess.idx_w[..self.idx_heads] {
                            *w *= idx_w_scale;
                        }
                        sess.idx_scores.clear();
                        let mc_ik = &sess.mqa_caches[*slot].idx_k[..n_kv * self.idx_hd];
                        for t in 0..n_kv {
                            let kt = &mc_ik[t * self.idx_hd..(t + 1) * self.idx_hd];
                            let mut sc = 0.0f32;
                            for ih in 0..self.idx_heads {
                                let qh = &sess.idx_q[ih * self.idx_hd..(ih + 1) * self.idx_hd];
                                let dot = simd::dot_f32(qh, kt);
                                if dot > 0.0 {
                                    sc += dot * sess.idx_w[ih];
                                }
                            }
                            sess.idx_scores.push((t, sc));
                        }
                        sess.idx_scores
                            .select_nth_unstable_by(self.idx_top_k, |a, b| b.1.total_cmp(&a.1));
                        for &(t, _) in &sess.idx_scores[..self.idx_top_k] {
                            sess.idx_sel.push(t);
                        }
                        sess.idx_sel.sort_unstable();
                    }

                    // Online-softmax NoPE MQA across 16 query heads sharing 1 KV head
                    let mc_ref = &sess.mqa_caches[*slot];
                    let mut max_s = [f32::NEG_INFINITY; 16];
                    let mut sum_e = [0.0f32; 16];
                    sess.mqa_out[..mqa_qd].fill(0.0);

                    let mut attend_pos = |t: usize,
                                          k_buf: &mut [f32],
                                          v_buf: &mut [f32],
                                          mqa_out: &mut [f32]| {
                        let kb = t * self.hd;
                        for i in 0..self.hd {
                            k_buf[i] = simd::f16_fast(mc_ref.k[kb + i]);
                            v_buf[i] = simd::f16_fast(mc_ref.v[kb + i]);
                        }
                        for hh in 0..self.heads {
                            let qh = &sess.mqa_q[hh * self.hd..(hh + 1) * self.hd];
                            let s = simd::dot_f32(qh, k_buf) * mqa_scale;
                            let m_old = max_s[hh];
                            let out_h = &mut mqa_out[hh * self.hd..(hh + 1) * self.hd];
                            if s > m_old {
                                let alpha = if m_old.is_finite() {
                                    (m_old - s).exp()
                                } else {
                                    0.0
                                };
                                if alpha != 1.0 {
                                    for y in out_h.iter_mut() {
                                        *y *= alpha;
                                    }
                                }
                                simd::axpy_f32(out_h, v_buf, 1.0);
                                sum_e[hh] = sum_e[hh] * alpha + 1.0;
                                max_s[hh] = s;
                            } else {
                                let w = (s - m_old).exp();
                                simd::axpy_f32(out_h, v_buf, w);
                                sum_e[hh] += w;
                            }
                        }
                    };

                    if !sess.idx_sel.is_empty() {
                        for idx_i in 0..sess.idx_sel.len() {
                            let t = sess.idx_sel[idx_i];
                            attend_pos(t, &mut sess.k_tmp, &mut sess.v_tmp, &mut sess.mqa_out);
                        }
                    } else {
                        for t in 0..n_kv {
                            attend_pos(t, &mut sess.k_tmp, &mut sess.v_tmp, &mut sess.mqa_out);
                        }
                    }
                    for hh in 0..self.heads {
                        let denom = sum_e[hh];
                        if denom > 0.0 {
                            let inv = 1.0f32 / denom;
                            for y in &mut sess.mqa_out[hh * self.hd..(hh + 1) * self.hd] {
                                *y *= inv;
                            }
                        }
                    }

                    self.matvec_best(cuda, wo, &sess.mqa_out[..mqa_qd], &mut sess.cur[..d]);
                }
            }

            Self::hc_write3(
                &mut sess.streams,
                &mut sess.streams_next,
                d,
                &ly.hc_attn_mix,
                &ly.hc_attn_write,
                &sess.cur[..d],
            );

            // ---- FFN: Dense ReLU^2 or 768-Latent 512-Expert MoE ----
            if let Some(ref fb) = ly.ffn {
                Self::hc_read3(
                    &sess.streams,
                    d,
                    &fb.hc_ffn_read,
                    &fb.ffn_norm,
                    self.rms_eps,
                    &mut sess.tmp,
                    &mut sess.cur,
                );
                match &fb.kind {
                    NemoFfnKind::Dense { wu, wd, ff } => {
                        self.matvec_best(cuda, wu, &sess.cur[..d], &mut sess.ffn_mid[..*ff]);
                        relu2_tanh_clamp_inplace(&mut sess.ffn_mid[..*ff], self.relu_clamp);
                        self.matvec_best(cuda, wd, &sess.ffn_mid[..*ff], &mut sess.cur[..d]);
                    }
                    NemoFfnKind::LatentMoe {
                        router,
                        exp_probs_b,
                        latent_down,
                        latent_up,
                        routed_norm,
                        up_exps,
                        down_exps,
                        exp_up_stride,
                        exp_down_stride,
                        exp_ff,
                        up_shexp,
                        down_shexp,
                        sh_ff,
                        ..
                    } => {
                        let lat = self.moe_latent;
                        let eff = *exp_ff;

                        // 1. Router logits & latent_down projection from pre-attn `shortcut`
                        self.matvec_cpu(
                            router,
                            &sess.shortcut[..d],
                            &mut sess.router_logits[..self.n_exp],
                        );
                        self.matvec_best(
                            cuda,
                            latent_down,
                            &sess.shortcut[..d],
                            &mut sess.latent[..lat],
                        );

                        // 2. Sigmoid + exp_probs_b Top-10 routing
                        sess.router_scored.clear();
                        if self.router_bias_on_logits {
                            for e in 0..self.n_exp {
                                let p = sigmoid(sess.router_logits[e]);
                                sess.router_scored
                                    .push((e, sess.router_logits[e] + exp_probs_b[e], p));
                            }
                        } else {
                            for e in 0..self.n_exp {
                                let p = sigmoid(sess.router_logits[e]);
                                sess.router_scored.push((e, p + exp_probs_b[e], p));
                            }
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

                        // 3. Routed experts in latent space [768 -> 4096 -> 768]
                        let k_cnt = sess.routed_top.len();
                        let mut gpu_moe_done = false;
                        if let Some(cc) = cuda {
                            if let (Some(du), Some(dd)) = (
                                cc.get_key(up_exps.cache_key()),
                                cc.get_key(down_exps.cache_key()),
                            ) {
                                sess.gpu_jobs.clear();
                                for &(eid, w) in &sess.routed_top {
                                    sess.gpu_jobs.push((
                                        du + (eid * *exp_up_stride) as u64,
                                        dd + (eid * *exp_down_stride) as u64,
                                        w,
                                    ));
                                }
                                gpu_moe_done = cc.rt.moe_relu2_burst_resident(
                                    &sess.latent[..lat],
                                    lat,
                                    eff,
                                    up_exps.dtype,
                                    down_exps.dtype,
                                    self.relu_clamp,
                                    &sess.gpu_jobs,
                                    &mut sess.latent_out[..lat],
                                );
                            }
                        }

                        if !gpu_moe_done {
                            let mut pf = [(0usize, 0usize, 0usize); 16];
                            let n_pf = k_cnt.min(16);
                            for i in 0..n_pf {
                                pf[i] = (
                                    down_exps.shard as usize,
                                    down_exps.off + sess.routed_top[i].0 * *exp_down_stride,
                                    *exp_down_stride,
                                );
                            }
                            self.mmap.prefetch_multi_shard_ranges(&pf[..n_pf]);

                            let caps = simd::cpu_caps();
                            let avx2 = caps.avx2_fma && caps.f16c;
                            let act_in = simd_q8::prepare_act(up_exps.dtype, &sess.latent[..lat]);
                            let u_raw_all = up_exps.slice_shards(&self.mmap);
                            let d_raw_all = down_exps.slice_shards(&self.mmap);
                            let u_rb = simd_q8::row_byte_size(up_exps.dtype, lat).unwrap_or(0);
                            let d_rb = simd_q8::row_byte_size(down_exps.dtype, eff).unwrap_or(0);
                            let u_slab_ptr = sess.moe_u_slab.as_mut_ptr() as usize;
                            let e_outs_ptr = sess.moe_e_outs.as_mut_ptr() as usize;
                            let routed_ref: &[(usize, f32)] = &sess.routed_top;

                            simd::parallel_rows(k_cnt * eff, |g0, g1| {
                                let mut cur_r = g0;
                                while cur_r < g1 {
                                    let ki = cur_r / eff;
                                    let r0 = cur_r % eff;
                                    let r1 = (r0 + (g1 - cur_r)).min(eff);
                                    let eid = routed_ref[ki].0;
                                    let raw_u = &u_raw_all[eid * *exp_up_stride..(eid + 1) * *exp_up_stride];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (u_slab_ptr as *mut f32).add(ki * eff + r0),
                                            r1 - r0,
                                        )
                                    };
                                    simd_q8::matvec_prepared_serial(
                                        up_exps.dtype,
                                        &raw_u[r0 * u_rb..r1 * u_rb],
                                        &act_in,
                                        r1 - r0,
                                        lat,
                                        dst,
                                        avx2,
                                    );
                                    cur_r += r1 - r0;
                                }
                            });

                            relu2_tanh_clamp_inplace(
                                &mut sess.moe_u_slab[..k_cnt * eff],
                                self.relu_clamp,
                            );

                            let mid_acts: Vec<simd_q8::QuantAct<'_>> = (0..k_cnt)
                                .map(|ki| {
                                    simd_q8::prepare_act(
                                        down_exps.dtype,
                                        &sess.moe_u_slab[ki * eff..(ki + 1) * eff],
                                    )
                                })
                                .collect();
                            simd::parallel_rows(k_cnt * lat, |g0, g1| {
                                let mut cur_r = g0;
                                while cur_r < g1 {
                                    let ki = cur_r / lat;
                                    let r0 = cur_r % lat;
                                    let r1 = (r0 + (g1 - cur_r)).min(lat);
                                    let eid = routed_ref[ki].0;
                                    let raw_d =
                                        &d_raw_all[eid * *exp_down_stride..(eid + 1) * *exp_down_stride];
                                    let dst = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (e_outs_ptr as *mut f32).add(ki * lat + r0),
                                            r1 - r0,
                                        )
                                    };
                                    simd_q8::matvec_prepared_serial(
                                        down_exps.dtype,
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

                            sess.latent_out[..lat].fill(0.0);
                            for (ki, &(_, w)) in sess.routed_top.iter().enumerate() {
                                simd::axpy_f32(
                                    &mut sess.latent_out[..lat],
                                    &sess.moe_e_outs[ki * lat..(ki + 1) * lat],
                                    w,
                                );
                            }
                        }

                        // 4. ffn_routed_norm -> ffn_latent_up + shared expert(cur)
                        simd::rms_norm_f32(
                            &mut sess.latent_normed[..lat],
                            &sess.latent_out[..lat],
                            &routed_norm[..lat],
                            self.rms_eps,
                        );
                        self.matvec_best(cuda, up_shexp, &sess.cur[..d], &mut sess.ffn_mid[..*sh_ff]);
                        relu2_tanh_clamp_inplace(&mut sess.ffn_mid[..*sh_ff], self.relu_clamp);
                        self.matvec_best(cuda, down_shexp, &sess.ffn_mid[..*sh_ff], &mut sess.sh_out[..d]);
                        self.matvec_best(
                            cuda,
                            latent_up,
                            &sess.latent_normed[..lat],
                            &mut sess.cur[..d],
                        );
                        simd::add_inplace_f32(&mut sess.cur[..d], &sess.sh_out[..d]);
                    }
                }

                Self::hc_write3(
                    &mut sess.streams,
                    &mut sess.streams_next,
                    d,
                    &fb.hc_ffn_mix,
                    &fb.hc_ffn_write,
                    &sess.cur[..d],
                );
            }
        }

        sess.pos += 1;
        if !want_logits {
            return None;
        }

        // Final head collapse + RMSNorm + LM-Head
        Self::hc_read3(
            &sess.streams,
            d,
            &self.hc_head_read,
            &self.out_norm,
            self.rms_eps,
            &mut sess.tmp,
            &mut sess.cur,
        );
        if greedy_argmax {
            if let Some(cc) = cuda {
                if let Some(d_head) = cc.get_key(self.out_head.cache_key()) {
                    if let Some((best_id, _)) = cc.rt.head_argmax_resident(
                        self.out_head.dtype,
                        d_head,
                        &sess.cur[..d],
                        self.vocab,
                        d,
                    ) {
                        return Some(best_id);
                    }
                }
            }
        }
        self.matvec_best(cuda, &self.out_head, &sess.cur[..d], &mut logits_out[..self.vocab]);
        None
    }
}
