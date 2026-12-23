//! Pure-Rust Native GGUF v2/v3 Extreme LLM Inference Engine
//! (Zero Chrome, Zero Node, Zero V8, Zero External Crates).
//! Features clean-room Strata 0.2.31+ innovations:
//! - Zero-copy Win32 `MappedFile` tensor loading + budgeted parallel page warm-up
//! - 16 native GGUF dtypes via AVX2/AVX-512 VNNI/NEON DotProd Integer Q8xQ8 (`vpmaddubsw`/`vpmaddwd`/`vpsignb`/`vpshufb`)
//! - Dense + Sparse MoE (including Qwen3-MoE / Mixtral / LLM-jp 4.1 32B-A3B), QKV biases, Fused QKV
//! - Table-baked f64 YaRN / NeoX / Partial RoPE up to 16K ctx
//! - Quantized KV Cache (F32 / Q8 / FWHT-Rotated K8V4) + Attention Sink + Multi-Turn Prefix KV Reuse
//! - M>=2 Weight-Reuse Batched Prefill GEMM + Zero-Weight Suffix Speculative Verification
//! - Canonical Sampling Chain (repeat penalty -> top-k -> min-p -> top-p -> temp -> Philox4x32 PRNG)

use crate::cuda_gpu::{self, CudaModelCache};
use crate::native_hybrid::{
    CrossLayerRoutingOracle, DeltaNetState, GatedDeltaNetLayer, Gemma4PleGlobal, Gemma4PleLayer,
    HadamardConfig, HybridLayerState, Mamba2Layer, Mamba2State, MlaAttnLayer, ShardData,
    ShortConvLayer, ShortConvState,
};
use crate::native_spec::{
    sample_next, BasinKvTier, KvCache, KvQuant, ReasoningBudgetGuard, ReasoningGuardState,
    SampleParams, SuffixDrafter,
};
use crate::nvme::MappedShardSet;
use crate::simd;
use crate::simd_q8;
use crate::supervisor;

thread_local! {
    static HAD_TLS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Pluggable logit constraint / grammar hook for structured generation (e.g. JSON Schema).
pub trait TokenConstraint {
    fn mask_logits(&mut self, model: &NativeModel, logits: &mut [f32]);
    /// Advance grammar state with the chosen token; return `true` if grammar is complete and should stop.
    fn accept_token(&mut self, model: &NativeModel, tok_id: usize) -> bool;
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ActKind {
    Silu,
    Gelu,
    Relu2,
    QuickGelu,
}

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Clone)]
struct TensorDesc {
    dtype: u32,
    dims: [usize; 4],
    nd: usize,
    abs_off: usize,
    nbytes: usize,
    shard: u16,
}

/// Optional companion scale tensors (`<tensor>.scale` and `<tensor>.input_scale`) for general NVFP4 (dtype 40) GGUFs.
#[derive(Clone, Debug)]
pub struct TensorScaleMeta {
    /// Weight / output scale: scalar (`len == 1`), per-expert (`len == n_exp`), per-row (`len == rows`),
    /// or 2D per-expert-per-row (`len == n_exp * rows`).
    pub scale: Option<Vec<f32>>,
    /// Optional input activation scale (`len == 1` scalar or per-expert `len == n_exp`).
    pub input_scale: Option<Vec<f32>>,
}

impl TensorScaleMeta {
    /// Combined scalar `(weight_scale * input_scale)` when both are scalar (or absent); defaults to `1.0`.
    #[inline]
    pub fn scalar_combined_scale(&self) -> f32 {
        let w_s = self
            .scale
            .as_ref()
            .and_then(|v| if v.len() == 1 && v[0].is_finite() { Some(v[0]) } else { None })
            .unwrap_or(1.0);
        let in_s = self
            .input_scale
            .as_ref()
            .and_then(|v| if v.len() == 1 && v[0].is_finite() { Some(v[0]) } else { None })
            .unwrap_or(1.0);
        let s = w_s * in_s;
        if s.is_finite() { s } else { 1.0 }
    }

    /// Apply output weight `.scale` and scalar `.input_scale` cleanly to `out_flat` (`[n_tok, rows]`).
    /// Since linear `W (s_in * x) = s_in * (W x)`, folding `input_scale * scale` is exact and zero-alloc.
    #[inline]
    pub fn apply_output(&self, rows: usize, out_flat: &mut [f32], n_tok: usize) {
        let total = n_tok.saturating_mul(rows).min(out_flat.len());
        if rows == 0 || total == 0 {
            return;
        }
        let in_s = self
            .input_scale
            .as_ref()
            .and_then(|v| if v.len() == 1 && v[0].is_finite() { Some(v[0]) } else { None })
            .unwrap_or(1.0);
        if let Some(ref sc) = self.scale {
            if sc.len() == 1 {
                let w_s = if sc[0].is_finite() { sc[0] } else { 1.0 };
                let s = w_s * in_s;
                if s.is_finite() && (s - 1.0).abs() > 1e-7 {
                    for v in &mut out_flat[..total] {
                        *v *= s;
                    }
                }
            } else if sc.len() >= rows {
                let n_full = total / rows;
                for t in 0..n_full {
                    let dst = &mut out_flat[t * rows..(t + 1) * rows];
                    for r in 0..rows {
                        let sr = sc[r];
                        let eff = if sr.is_finite() { sr * in_s } else { in_s };
                        if eff.is_finite() && (eff - 1.0).abs() > 1e-7 {
                            dst[r] *= eff;
                        }
                    }
                }
                let rem_start = n_full * rows;
                for (r, dst_v) in out_flat[rem_start..total].iter_mut().enumerate() {
                    let sr = sc[r];
                    let eff = if sr.is_finite() { sr * in_s } else { in_s };
                    if eff.is_finite() && (eff - 1.0).abs() > 1e-7 {
                        *dst_v *= eff;
                    }
                }
            } else if (in_s - 1.0).abs() > 1e-7 {
                for v in &mut out_flat[..total] {
                    *v *= in_s;
                }
            }
        } else if (in_s - 1.0).abs() > 1e-7 {
            for v in &mut out_flat[..total] {
                *v *= in_s;
            }
        }
    }
}

/// Native `qwen4exp` GGUF architecture metadata (Hyper-Connections, QSA Lightning Indexer, compression ratios).
#[derive(Clone, Debug, Default)]
pub struct Qwen4ExpConfig {
    pub hc_count: usize,
    pub hc_low_rank: usize,
    pub indexer_head_count: usize,
    pub indexer_key_length: usize,
    pub indexer_top_k: usize,
    pub compress_ratios: Vec<u32>,
}

#[derive(Clone, Copy)]
pub struct QMat {
    pub dtype: u32,
    pub rows: usize,
    pub cols: usize,
    pub off: usize,
    pub nbytes: usize,
    pub shard: u16,
    pub hadamard_folded: bool,
}

impl QMat {
    #[inline]
    pub fn slice<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.off..self.off + self.nbytes]
    }

    #[inline]
    pub fn slice_shards<'a>(&self, mmap: &'a MappedShardSet) -> &'a [u8] {
        let sh = mmap.shard_slice(self.shard as usize);
        &sh[self.off..self.off + self.nbytes]
    }

    #[inline]
    pub const fn cache_key(&self) -> u64 {
        CudaModelCache::make_key(self.shard, self.off)
    }
}

enum AttnProj {
    None,
    Split {
        wq: QMat,
        wk: QMat,
        wv: Option<QMat>,
        bq: Option<Vec<f32>>,
        bk: Option<Vec<f32>>,
        bv: Option<Vec<f32>>,
    },
    Fused {
        wqkv: QMat,
        bqkv: Option<Vec<f32>>,
    },
    Mla(Box<MlaAttnLayer>),
    Mamba2(Box<Mamba2Layer>),
    DeltaNet(Box<GatedDeltaNetLayer>),
    ShortConv(Box<ShortConvLayer>),
}

enum FfnKind {
    None,
    Dense {
        wg: QMat,
        wu: QMat,
        wd: QMat,
        bg: Option<Vec<f32>>,
        bu: Option<Vec<f32>>,
        bd: Option<Vec<f32>>,
    },
    DenseFused {
        wgu: QMat,
        wd: QMat,
        bgu: Option<Vec<f32>>,
        bd: Option<Vec<f32>>,
    },
    DenseNoGate {
        wu: QMat,
        wd: QMat,
        bu: Option<Vec<f32>>,
        bd: Option<Vec<f32>>,
    },
    Moe {
        router: QMat,
        router_b: Option<Vec<f32>>,
        exp_probs_b: Option<Vec<f32>>,
        gate_exps: Option<QMat>,
        up_exps: Option<QMat>,
        gate_up_exps: Option<QMat>,
        down_exps: QMat,
        exp_gate_stride: usize,
        exp_up_stride: usize,
        exp_gu_stride: usize,
        exp_down_stride: usize,
        exp_ff: usize,
        n_exp: usize,
        top_k: usize,
        norm_weights: bool,
        use_sigmoid: bool,
        gating_func: u8, // 0=auto, 1=softmax, 2=sigmoid, 3=softmax_weight (top-k then softmax)
        exp_scale: f32,
        sh_g: Option<QMat>,
        sh_u: Option<QMat>,
        sh_d: Option<QMat>,
        sh_gate_inp: Option<QMat>,
    },
}

struct DualDenseFfn {
    pre_norm: Option<Vec<f32>>,
    pre_norm_b: Option<Vec<f32>>,
    ffn: FfnKind,
    post_norm: Option<Vec<f32>>,
    post_norm_b: Option<Vec<f32>>,
}

struct Layer {
    n1: Option<Vec<f32>>,
    n1_b: Option<Vec<f32>>,
    attn: AttnProj,
    attn_gate: Option<QMat>,
    q_gate_interleaved: bool,
    wo: Option<QMat>,
    b_wo: Option<Vec<f32>>,
    qn: Option<Vec<f32>>,
    qn_b: Option<Vec<f32>>,
    kn: Option<Vec<f32>>,
    kn_b: Option<Vec<f32>>,
    vn: Option<Vec<f32>>,
    post_attn_norm: Option<Vec<f32>>,
    post_attn_norm_b: Option<Vec<f32>>,
    n2: Option<Vec<f32>>,
    n2_b: Option<Vec<f32>>,
    ffn: FfnKind,
    post_ffn_norm: Option<Vec<f32>>,
    post_ffn_norm_b: Option<Vec<f32>>,
    dual_dense: Option<Box<DualDenseFfn>>,
    is_parallel_block: bool,
    l_heads: usize,
    l_hd: usize,
    l_kv_heads: usize,
    l_kv_dim: usize,
    l_rope_dim: usize,
    l_no_rope: bool,
    is_swa: bool,
    swa_window: usize,
    shared_kv_src: Option<usize>,
    layer_out_scale: f32,
    layer_out_scale_vec: Option<Vec<f32>>,
    ple_layer: Option<Gemma4PleLayer>,
}

pub struct NativeModel {
    pub name: String,
    pub arch: String,
    pub is_moe: bool,
    pub is_qwen4exp: bool,
    pub qwen4exp: Option<Qwen4ExpConfig>,
    pub layers: usize,
    pub dim: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub hd: usize,
    pub kv_dim: usize,
    pub rope_dim: usize,
    pub vocab: usize,
    pub ctx: usize,
    pub eps: f32,
    ln_eps: f32,
    post_norm_eps: f32,
    embd_norm: bool,
    pub rope_neox: bool,
    act: ActKind,
    emb_scale: f32,
    pub logit_scale: f32,
    residual_scale: f32,
    attn_temp_scale: f32,
    pub logit_softcap: f32,
    attn_softcap: f32,
    attn_scale: f32,
    yarn_mscale: f32,
    v_norm: bool,
    pub suppress_ids: Vec<usize>,
    has_recurrent: bool,
    _is_heterogeneous: bool,
    rope_dim_swa: usize,
    cos_swa: Vec<f32>,
    sin_swa: Vec<f32>,
    inv_freqs_swa: Vec<f64>,
    ple_global: Option<Gemma4PleGlobal>,
    hadamard: Option<HadamardConfig>,
    tensor_scales: HashMap<u64, TensorScaleMeta>,
    pub bos_id: usize,
    pub eos_id: usize,
    pub stop_ids: Vec<usize>,
    add_bos_token: Option<bool>,
    chat_template: String,
    special_tokens: Vec<(String, usize)>,
    special_first_bytes: [u64; 4],
    pub tokens: Vec<String>,
    tok_to_id: HashMap<String, usize>,
    bpe_pair_rank: HashMap<u64, (usize, u32)>,
    bpe_sym_to_tok: Vec<Option<usize>>,
    bpe_byte_sym: [u32; 256],
    byte_fallback_ids: [Option<usize>; 256],
    is_gpt2_bpe: bool,
    is_gpt4o_pre: bool,
    ignore_merges: bool,
    num3_mode: u8,
    is_spm: bool,
    add_space_prefix: bool,
    gpt2_rev: HashMap<char, u8>,
    compact_nb: usize,
    compact_rank: HashMap<u64, usize>,
    compact_bytes: Vec<Vec<u8>>,
    mmap: Arc<MappedShardSet>,
    emb: QMat,
    out_norm: Vec<f32>,
    out_norm_b: Option<Vec<f32>>,
    out_head: Option<QMat>,
    out_bias: Option<Vec<f32>>,
    blks: Vec<Layer>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    inv_freqs: Vec<f64>,
    cs_head_idx: std::sync::OnceLock<Option<simd_q8::ExactCsHeadIndex>>,
    sketch_head_idx: std::sync::OnceLock<Option<simd_q8::SketchHeadIndex>>,
    cuda_cache: std::sync::OnceLock<Option<CudaModelCache>>,
    cuda_ink_tag: std::sync::OnceLock<String>,
    inkling2: Option<Box<crate::inkling2::Inkling2Model>>,
    nemochonk: Option<Box<crate::nemochonk::NemoChonkModel>>,
    deepseek41: Option<Box<crate::deepseek41::DeepSeek41Model>>,
    tok_bytes_flat: std::sync::OnceLock<(Vec<u8>, Vec<(u32, u32)>)>,
}

#[derive(Default)]
struct ForwardScratch {
    x: Vec<f32>,
    h: Vec<f32>,
    h_par: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn: Vec<f32>,
    attn_gate: Vec<f32>,
    tmp: Vec<f32>,
    tmp2: Vec<f32>,
    g_buf: Vec<f32>,
    u_buf: Vec<f32>,
    qkv: Vec<f32>,
    draft_logits: Vec<f32>,
    moe_r: Vec<f32>,
    moe_e_outs: Vec<f32>,
    moe_g_slab: Vec<f32>,
    moe_u_slab: Vec<f32>,
    moe_gu_slab: Vec<f32>,
    all_l: Vec<f32>,
    ple_flat: Vec<f32>,
    ple_tok_tmp: Vec<f32>,
    ple_mod_tmp: Vec<f32>,
    ple_g_tmp: Vec<f32>,
    ple_d_tmp: Vec<f32>,
    lora_tmp: Vec<f32>,
    dora_ratios: HashMap<(i32, u8), Vec<f32>>,
    dora_sig: u64,
    moe_exp_sum: usize,
    moe_exp_calls: usize,
    oracle_prev_top1: Vec<usize>,
    oracle_active_eids: Vec<usize>,
    oracle_prefetch_eids: Vec<usize>,
    oracle_bonuses: Vec<f32>,
    oracle_resident_mask: Vec<bool>,
    oracle_prefetches_emitted: u64,
    basin_blocks_tmp: Vec<usize>,
    mla_q_tok: Vec<f32>,
    mla_k_tok: Vec<f32>,
    mla_v_tok: Vec<f32>,
    mla_k_pad: Vec<f32>,
    mla_v_pad: Vec<f32>,
    mla_q_pad: Vec<f32>,
    mla_o_pad: Vec<f32>,
    mla_attn_v: Vec<f32>,
    dyn_cos: Vec<f32>,
    dyn_sin: Vec<f32>,
}

/// Proof-of-Concept Research Controls for `NativeSession`:
/// - `win_prefetch`: async Win32 `PrefetchVirtualMemory` overlap for active MoE `down_exps` (lossless)
/// - `exact_cs_head`: Centered Cauchy-Schwarz lock-free Branch-and-Bound exact greedy LM-Head pruning (100% exact)
/// - `moe_spec_shortlist`: 4K-row shortlist draft head + Top-2 MoE-Spec -> exact full-vocab verify (100% lossless)
/// - `moe_mass_tau`: adaptive cumulative-mass MoE tail expert pruning threshold (0.0 = exact full top_k; e.g. 0.85)
#[derive(Clone, Copy, Debug)]
pub struct PocConfig {
    pub win_prefetch: bool,
    pub exact_cs_head: bool,
    pub sketch_head_k: usize,
    pub moe_spec_shortlist: bool,
    pub moe_mass_tau: f32,
    pub moe_max_k: usize,
}

impl Default for PocConfig {
    fn default() -> Self {
        Self {
            win_prefetch: true,
            exact_cs_head: false,
            sketch_head_k: 0,
            moe_spec_shortlist: false,
            moe_mass_tau: 0.0,
            moe_max_k: 0,
        }
    }
}

#[inline]
fn ensure_len(v: &mut Vec<f32>, need: usize) {
    if v.len() < need {
        v.resize(need, 0.0);
    }
}

#[derive(Clone, Debug)]
pub struct NativeStats {
    pub prompt_tokens: usize,
    pub cached_prefix_tokens: usize,
    pub gen_tokens: usize,
    pub spec_proposed: usize,
    pub spec_accepted: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub tok_per_sec: f64,
    pub ctx_used: usize,
    pub ctx_max: usize,
    pub kv_quant: &'static str,
    pub cs_head_skip_pct: f32,
    pub avg_active_experts: f32,
}

/// Persistent multi-turn session holding quantized KV cache, prefix history, suffix drafter, and reusable scratch buffers.
pub struct NativeSession {
    pub kv: KvCache,
    pub gpu_kv: Option<cuda_gpu::CudaKvCache>,
    pub gpu_kv_synced_pos: usize,
    pub cached_ids: Vec<usize>,
    pub drafter: SuffixDrafter,
    pub pos: usize,
    pub sink: usize,
    pub poc: PocConfig,
    pub loras: Vec<(Arc<crate::native_lora::LoraAdapter>, f32)>,
    pub moe_oracle: Option<CrossLayerRoutingOracle>,
    pub basin_kv: Option<BasinKvTier>,
    pub reasoning_guard: Option<ReasoningBudgetGuard>,
    basin_ram_budget: usize,
    basin_spill_path: Option<std::path::PathBuf>,
    basin_kv_heads: usize,
    basin_head_dim: usize,
    rope_offset: usize,
    last_moe_hits: u64,
    last_moe_misses: u64,
    moe_spec_ewma: f32,
    moe_spec_cooldown: usize,
    moe_spec_misses: usize,
    scratch: ForwardScratch,
    ink: Option<Box<crate::inkling2::Inkling2Session>>,
    nemo: Option<Box<crate::nemochonk::NemoChonkSession>>,
    ds41: Option<Box<crate::deepseek41::DeepSeek41Session>>,
    pub(crate) hybrid_states: Vec<HybridLayerState>,
}

impl NativeSession {
    pub fn new(m: &NativeModel, quant: KvQuant) -> Self {
        let ink = m
            .inkling2
            .as_ref()
            .map(|im| Box::new(crate::inkling2::Inkling2Session::new(im)));
        let nemo = m
            .nemochonk
            .as_ref()
            .map(|nm| Box::new(crate::nemochonk::NemoChonkSession::new(nm)));
        let ds41 = m
            .deepseek41
            .as_ref()
            .map(|dm| Box::new(crate::deepseek41::DeepSeek41Session::new(dm)));
        let layer_dims: Vec<(usize, usize)> = m
            .blks
            .iter()
            .map(|b| {
                if b.shared_kv_src.is_some() {
                    return (0, 0);
                }
                match &b.attn {
                    AttnProj::Split { .. } | AttnProj::Fused { .. } => (b.l_kv_heads, b.l_hd),
                    AttnProj::Mla(mla) => (mla.heads, (mla.qk_nope_dim + mla.qk_rope_dim).max(mla.v_head_dim)),
                    _ => (0, 0),
                }
            })
            .collect();
        let hybrid_states: Vec<HybridLayerState> = m
            .blks
            .iter()
            .map(|b| match &b.attn {
                AttnProj::Mamba2(m2) => HybridLayerState::Mamba2(Mamba2State::new(m2)),
                AttnProj::DeltaNet(dn) => HybridLayerState::DeltaNet(DeltaNetState::new(dn)),
                AttnProj::ShortConv(sc) => HybridLayerState::ShortConv(ShortConvState::new(sc)),
                _ => HybridLayerState::None,
            })
            .collect();
        let max_n_exp = m
            .blks
            .iter()
            .filter_map(|b| match &b.ffn {
                FfnKind::Moe { n_exp, .. } => Some(*n_exp),
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let moe_oracle = if m.is_moe && max_n_exp > 0 && m.layers > 1 {
            Some(CrossLayerRoutingOracle::new(m.layers, max_n_exp, 1))
        } else {
            None
        };
        let tel = crate::gpu_probe::global_telemetry();
        tel.set_model_info(&m.name, &m.arch, m.is_moe, m.ctx as u32);
        tel.set_kv_format(quant.as_str());
        let mut scratch = ForwardScratch::default();
        if max_n_exp > 0 {
            scratch.oracle_prev_top1 = vec![usize::MAX; m.layers];
            scratch.oracle_active_eids = Vec::with_capacity(16);
            scratch.oracle_prefetch_eids = Vec::with_capacity(4);
            scratch.oracle_bonuses = vec![0.0f32; max_n_exp];
            scratch.oracle_resident_mask = vec![false; max_n_exp];
        }
        let gpu_split_l = m
            .cuda()
            .and_then(|c| c.resident.as_ref())
            .map_or(0, |r| r.layers.len());
        let kv_init_caps: Vec<usize> = (0..layer_dims.len())
            .map(|l| {
                if l < gpu_split_l {
                    0
                } else {
                    m.ctx.min(KvCache::SLAB_TOKENS)
                }
            })
            .collect();
        Self {
            kv: KvCache::new_heterogeneous_with_init(
                quant,
                &layer_dims,
                &kv_init_caps,
                m.ctx,
                m.kv_heads,
                m.hd,
            ),
            gpu_kv: None,
            gpu_kv_synced_pos: 0,
            cached_ids: Vec::with_capacity(m.ctx.min(KvCache::SLAB_TOKENS)),
            drafter: SuffixDrafter::new(),
            pos: 0,
            sink: 4.min(m.ctx / 8),
            poc: PocConfig::default(),
            loras: Vec::new(),
            moe_oracle,
            basin_kv: None,
            reasoning_guard: None,
            basin_ram_budget: 0,
            basin_spill_path: None,
            basin_kv_heads: m.kv_heads.max(1),
            basin_head_dim: m.hd.max(1),
            rope_offset: 0,
            last_moe_hits: 0,
            last_moe_misses: 0,
            moe_spec_ewma: 0.70,
            moe_spec_cooldown: 0,
            moe_spec_misses: 0,
            scratch,
            ink,
            nemo,
            ds41,
            hybrid_states,
        }
    }

    /// Enable or disable the UTF-8-safe `ReasoningBudgetGuard` on this session.
    pub fn set_reasoning_budget(&mut self, model: &NativeModel, max_reasoning_tokens: Option<usize>) {
        self.reasoning_guard = max_reasoning_tokens.and_then(|b| model.try_build_reasoning_guard(b));
    }

    /// Copy active GPU FP16 KV slices `[0..gpu_kv_synced_pos)` back into CPU `self.kv` (batched 1-sync export!).
    pub fn sync_gpu_kv_to_cpu(&mut self) {
        let Some(ref gkv) = self.gpu_kv else { return; };
        let pos = self.gpu_kv_synced_pos.min(gkv.ctx);
        if pos == 0 {
            return;
        }
        let Some(exported) = gkv.export_all_f16(pos) else {
            return;
        };
        let mut kf = Vec::new();
        let mut vf = Vec::new();
        for (l, item) in exported.into_iter().enumerate() {
            let Some((k16, v16)) = item else { continue; };
            let kvd = gkv.layer_kvd(l);
            if kvd == 0 {
                continue;
            }
            kf.resize(kvd, 0.0);
            vf.resize(kvd, 0.0);
            for p in 0..pos {
                let base = p * kvd;
                for i in 0..kvd {
                    kf[i] = simd::f16_fast(k16[base + i]);
                    vf[i] = simd::f16_fast(v16[base + i]);
                }
                self.kv.store(l, p, &kf, &vf);
            }
        }
    }

    /// Enable the non-destructive NVFP4 cold `BasinKvTier` archive on this session (zero-loss long-context spillover).
    pub fn enable_basin_kv(
        &mut self,
        model: &NativeModel,
        ram_budget_bytes: usize,
        spill_path: Option<&Path>,
    ) {
        self.basin_ram_budget = ram_budget_bytes;
        self.basin_spill_path = spill_path.map(|p| p.to_path_buf());
        self.basin_kv_heads = model.kv_heads.max(1);
        self.basin_head_dim = model.hd.max(1);
        self.basin_kv = Some(BasinKvTier::with_spill_path(
            model.layers,
            self.basin_kv_heads,
            self.basin_head_dim,
            ram_budget_bytes,
            spill_path,
        ));
    }

    fn reset_basin_kv(&mut self) {
        if self.basin_kv.is_some() {
            let n_layers = self.kv.data.len();
            let kvh = self.basin_kv_heads.max(self.kv.kv_heads).max(1);
            let hd = self.basin_head_dim.max(self.kv.head_dim).max(1);
            self.basin_kv = Some(BasinKvTier::with_spill_path(
                n_layers,
                kvh,
                hd,
                self.basin_ram_budget,
                self.basin_spill_path.as_deref(),
            ));
        }
    }

    /// Load an offline Betelgeuse `Q4O3` / `I2O2` linear INT8 predictor binary into this session's MoE routing oracle.
    pub fn load_moe_oracle_q4o3(&mut self, bytes: &[u8]) -> Result<(), String> {
        let oracle = CrossLayerRoutingOracle::from_q4o3_bytes(bytes)?;
        self.moe_oracle = Some(oracle);
        Ok(())
    }

    pub fn reset(&mut self) {
        self.cached_ids.clear();
        self.pos = 0;
        self.rope_offset = 0;
        self.gpu_kv_synced_pos = 0;
        self.drafter.reset();
        self.moe_spec_ewma = 0.70;
        self.moe_spec_cooldown = 0;
        self.moe_spec_misses = 0;
        self.scratch.oracle_prev_top1.fill(usize::MAX);
        if let Some(ref mut g) = self.reasoning_guard {
            g.reset();
        }
        self.reset_basin_kv();
        if let Some(ref mut isess) = self.ink {
            isess.reset();
        }
        if let Some(ref mut nsess) = self.nemo {
            nsess.reset();
        }
        if let Some(ref mut dsess) = self.ds41 {
            dsess.reset();
        }
        for hs in &mut self.hybrid_states {
            hs.reset();
        }
    }

    /// Attach (or replace by name) a runtime LoRA/DoRA adapter and reset KV cache cleanly.
    pub fn attach_lora(&mut self, adapter: Arc<crate::native_lora::LoraAdapter>, scale: f32) {
        if !scale.is_finite() {
            return;
        }
        if let Some(slot) = self.loras.iter_mut().find(|(a, _)| a.name == adapter.name) {
            *slot = (adapter, scale);
        } else {
            self.loras.push((adapter, scale));
        }
        self.scratch.dora_ratios.clear();
        self.scratch.dora_sig = 0;
        self.reset();
    }

    /// Update scale of an attached LoRA adapter by name; returns `true` if found and updated.
    pub fn set_lora_scale(&mut self, name: &str, scale: f32) -> bool {
        if !scale.is_finite() {
            return false;
        }
        if let Some(slot) = self.loras.iter_mut().find(|(a, _)| a.name == name) {
            slot.1 = scale;
            self.scratch.dora_ratios.clear();
            self.scratch.dora_sig = 0;
            self.reset();
            return true;
        }
        false
    }

    /// Detach a single runtime LoRA adapter by name; returns `true` if removed.
    pub fn detach_lora(&mut self, name: &str) -> bool {
        let before = self.loras.len();
        self.loras.retain(|(a, _)| a.name != name);
        if self.loras.len() != before {
            self.scratch.dora_ratios.clear();
            self.scratch.dora_sig = 0;
            self.reset();
            return true;
        }
        false
    }

    /// Clear all attached runtime LoRA adapters and reset KV cache cleanly.
    pub fn clear_loras(&mut self) {
        if !self.loras.is_empty() {
            self.loras.clear();
            self.scratch.dora_ratios.clear();
            self.scratch.dora_sig = 0;
            self.reset();
        }
    }

    /// Return metadata summary for all attached runtime LoRAs.
    pub fn list_loras(&self) -> Vec<(String, usize, f32, f32, bool, bool, usize)> {
        self.loras
            .iter()
            .map(|(a, s)| (a.name.clone(), a.rank, a.alpha, *s, a.rslora, a.is_dora, a.modules.len()))
            .collect()
    }

    /// Combined 64-bit signature of all active LoRAs + scales (0 when none active).
    pub fn lora_signature_u64(&self) -> u64 {
        if self.loras.is_empty() {
            return 0;
        }
        let mut h: u64 = 0xcbf29ce484222325;
        for (ad, sc) in &self.loras {
            if !sc.is_finite() || *sc == 0.0 {
                continue;
            }
            for b in ad.fingerprint_u64().to_le_bytes().iter().chain(sc.to_bits().to_le_bytes().iter()) {
                h ^= *b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    /// True if any active attached LoRA targets `LmHead`.
    pub fn has_lm_head_lora(&self) -> bool {
        self.loras
            .iter()
            .any(|(a, s)| s.is_finite() && *s != 0.0 && a.has_target(-1, crate::native_lora::LoraProj::LmHead))
    }
}

// ============================================================================
// Zero-Copy Cursor over MappedFile for GGUF v2/v3 Header Parsing
// ============================================================================
struct SliceCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn take(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos.saturating_add(n) > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u8(&mut self) -> io::Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> io::Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> io::Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64(&mut self) -> io::Result<u64> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }
    fn f32(&mut self) -> io::Result<f32> {
        let b = self.take(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn str(&mut self) -> io::Result<String> {
        let n = self.u64()? as usize;
        if n > 16 * 1024 * 1024 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "string too large"));
        }
        let b = self.take(n)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn skip_value(&mut self, ty: u32, depth: usize) -> io::Result<()> {
        if depth > 4 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "nested gguf array too deep"));
        }
        match ty {
            0 | 1 | 7 => {
                self.take(1)?;
            }
            2 | 3 => {
                self.take(2)?;
            }
            4 | 5 | 6 => {
                self.take(4)?;
            }
            10 | 11 | 12 => {
                self.take(8)?;
            }
            8 => {
                let n = usize::try_from(self.u64()?)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "string len overflow"))?;
                self.take(n)?;
            }
            9 => {
                let elem_ty = self.u32()?;
                let count = usize::try_from(self.u64()?)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "array len overflow"))?;
                if count > 4_194_304 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "array exceeds safety cap"));
                }
                for _ in 0..count {
                    self.skip_value(elem_ty, depth + 1)?;
                }
            }
            _ => return Err(io::Error::new(io::ErrorKind::InvalidData, "unknown gguf type")),
        }
        Ok(())
    }
}

pub(crate) enum MetaVal {
    UInt(u64),
    Int(i64),
    Float(f64),
    Str(String),
    StrArr(Vec<String>),
    UIntArr(Vec<u32>),
    I64Arr(Vec<i64>),
    FloatArr(Vec<f32>),
}

impl MetaVal {
    pub(crate) fn as_usize(&self) -> Option<usize> {
        match self {
            MetaVal::UInt(v) => Some(*v as usize),
            MetaVal::Int(v) if *v >= 0 => Some(*v as usize),
            MetaVal::Float(v) if v.is_finite() && *v >= 0.0 => Some(*v as usize),
            _ => None,
        }
    }

    pub(crate) fn as_f32(&self) -> Option<f32> {
        match self {
            MetaVal::Float(v) if v.is_finite() => Some(*v as f32),
            MetaVal::UInt(v) => Some(*v as f32),
            MetaVal::Int(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            MetaVal::Float(v) if v.is_finite() => Some(*v),
            MetaVal::UInt(v) => Some(*v as f64),
            MetaVal::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            MetaVal::Int(v) => Some(*v),
            MetaVal::UInt(v) => i64::try_from(*v).ok(),
            MetaVal::Float(v) if v.is_finite() => Some(*v as i64),
            _ => None,
        }
    }
}

fn read_meta_val(c: &mut SliceCursor<'_>, ty: u32, key: &str) -> io::Result<Option<MetaVal>> {
    match ty {
        0 => Ok(Some(MetaVal::UInt(c.u8()? as u64))),
        1 => Ok(Some(MetaVal::Int((c.u8()? as i8) as i64))),
        2 => {
            let b = c.take(2)?;
            Ok(Some(MetaVal::UInt(u16::from_le_bytes([b[0], b[1]]) as u64)))
        }
        3 => {
            let b = c.take(2)?;
            Ok(Some(MetaVal::Int(i16::from_le_bytes([b[0], b[1]]) as i64)))
        }
        4 => Ok(Some(MetaVal::UInt(c.u32()? as u64))),
        5 => Ok(Some(MetaVal::Int(c.i32()? as i64))),
        6 => Ok(Some(MetaVal::Float(c.f32()? as f64))),
        7 => Ok(Some(MetaVal::UInt(if c.u8()? != 0 { 1 } else { 0 }))),
        8 => Ok(Some(MetaVal::Str(c.str()?))),
        10 => Ok(Some(MetaVal::UInt(c.u64()?))),
        11 => Ok(Some(MetaVal::Int(c.u64()? as i64))),
        12 => {
            let b = c.take(8)?;
            Ok(Some(MetaVal::Float(f64::from_le_bytes([
                b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
            ]))))
        }
        9 => {
            let elem_ty = c.u32()?;
            let count = c.u64()? as usize;
            if (key == "tokenizer.ggml.tokens"
                || key == "tokenizer.ggml.merges"
                || key == "tokenizer.ggml.specials"
                || key == "prism.hadamard.weight_names"
                || key == "prism.hadamard.inverse_weight_names")
                && elem_ty == 8
                && count <= 2_097_152
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    arr.push(c.str()?);
                }
                Ok(Some(MetaVal::StrArr(arr)))
            } else if (key.ends_with(".ple.layer_multipliers")
                || key.ends_with(".engram.token_map"))
                && matches!(elem_ty, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
                && count <= 1_048_576
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    let v: i64 = match elem_ty {
                        0 | 7 => c.u8()? as i64,
                        1 => (c.u8()? as i8) as i64,
                        2 => {
                            let b = c.take(2)?;
                            u16::from_le_bytes([b[0], b[1]]) as i64
                        }
                        3 => {
                            let b = c.take(2)?;
                            i16::from_le_bytes([b[0], b[1]]) as i64
                        }
                        4 => c.u32()? as i64,
                        5 => c.i32()? as i64,
                        10 | 11 => c.u64()? as i64,
                        _ => 0,
                    };
                    arr.push(v);
                }
                Ok(Some(MetaVal::I64Arr(arr)))
            } else if key == "tokenizer.ggml.merges"
                && matches!(elem_ty, 2 | 3 | 4 | 5 | 10)
                && count <= 1_048_576
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    let v: u32 = match elem_ty {
                        2 | 3 => {
                            let b = c.take(2)?;
                            u16::from_le_bytes([b[0], b[1]]) as u32
                        }
                        4 | 5 => c.u32()?,
                        10 => c.u64()? as u32,
                        _ => 0,
                    };
                    arr.push(v);
                }
                Ok(Some(MetaVal::UIntArr(arr)))
            } else if key == "tokenizer.ggml.token_type"
                && matches!(elem_ty, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
                && count <= 524_288
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    let v = match elem_ty {
                        0 | 7 => c.u8()? as u32,
                        1 => (c.u8()? as i8).max(0) as u32,
                        2 => {
                            let b = c.take(2)?;
                            u16::from_le_bytes([b[0], b[1]]) as u32
                        }
                        3 => {
                            let b = c.take(2)?;
                            i16::from_le_bytes([b[0], b[1]]).max(0) as u32
                        }
                        4 => c.u32()?,
                        5 => c.i32()?.max(0) as u32,
                        10 => c.u64()? as u32,
                        11 => (c.u64()? as i64).max(0) as u32,
                        _ => 0,
                    };
                    arr.push(v);
                }
                Ok(Some(MetaVal::UIntArr(arr)))
            } else if (key.ends_with(".attention.head_count")
                || key.ends_with(".attention.head_count_kv")
                || key.ends_with(".attention.key_length")
                || key.ends_with(".attention.value_length")
                || key.ends_with(".attention.sliding_window_pattern")
                || key.ends_with(".attention.recurrent_layers")
                || key.ends_with(".attention.compress_ratios")
                || key.ends_with(".attention.kv_source_layers")
                || key.ends_with(".attention.indexer.source_layers")
                || key.ends_with(".rope.dimension_count")
                || key.ends_with(".feed_forward_length")
                || key.ends_with(".expert_feed_forward_length")
                || key.ends_with(".ple.head_offsets")
                || key.ends_with(".ple.head_vocab_sizes")
                || key.ends_with(".ple.layers")
                || key.ends_with(".target_layers")
                || key == "tokenizer.ggml.suppress_tokens"
                || key == "prism.hadamard.sign_widths")
                && matches!(elem_ty, 0 | 1 | 2 | 3 | 4 | 5 | 7 | 10 | 11)
                && count <= 65_536
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    let v = match elem_ty {
                        0 | 7 => c.u8()? as u32,
                        1 => (c.u8()? as i8).max(0) as u32,
                        2 => {
                            let b = c.take(2)?;
                            u16::from_le_bytes([b[0], b[1]]) as u32
                        }
                        3 => {
                            let b = c.take(2)?;
                            i16::from_le_bytes([b[0], b[1]]).max(0) as u32
                        }
                        4 => c.u32()?,
                        5 => c.i32()?.max(0) as u32,
                        10 => c.u64()? as u32,
                        11 => (c.u64()? as i64).max(0) as u32,
                        _ => 0,
                    };
                    arr.push(v);
                }
                Ok(Some(MetaVal::UIntArr(arr)))
            } else if (key == "prism.hadamard.sign_values"
                || key.ends_with(".rope.freq_base")
                || key.ends_with(".swiglu_clamp_exp")
                || key.ends_with(".swiglu_clamp_shexp"))
                && matches!(elem_ty, 1 | 3 | 5 | 6 | 11 | 12)
                && count <= 262_144
            {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    let v = match elem_ty {
                        1 => (c.u8()? as i8) as f32,
                        3 => {
                            let b = c.take(2)?;
                            i16::from_le_bytes([b[0], b[1]]) as f32
                        }
                        5 => c.i32()? as f32,
                        6 => c.f32()?,
                        11 => (c.u64()? as i64) as f32,
                        12 => {
                            let b = c.take(8)?;
                            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
                        }
                        _ => 1.0,
                    };
                    arr.push(v);
                }
                Ok(Some(MetaVal::FloatArr(arr)))
            } else {
                if count > 4_194_304 {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "gguf metadata array too large"));
                }
                for _ in 0..count {
                    c.skip_value(elem_ty, 1)?;
                }
                Ok(None)
            }
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidData, "unknown gguf meta type")),
    }
}

fn tensor_total_bytes(dtype: u32, first_dim: usize, nelem: usize) -> Option<usize> {
    if first_dim == 0 || nelem % first_dim != 0 {
        return None;
    }
    let rows = nelem / first_dim;
    simd_q8::row_byte_size(dtype, first_dim)?.checked_mul(rows)
}

/// Zero-copy PHOTON v1 (`PHOTON1\n` + u64 json_len + JSON entries) container unwrap -> (gguf_base_off, gguf_len).
fn unwrap_photon_slice(data: &[u8]) -> Option<(usize, usize)> {
    let head = &data[..data.len().min(2 * 1024 * 1024 + 64)];
    let (poff_u64, plen_u64) = crate::gguf_preflight::parse_photon_v1_base(head, data.len() as u64)?;
    let base_off = usize::try_from(poff_u64).ok()?;
    let sub_len = usize::try_from(plen_u64).ok()?;
    let end_off = base_off.checked_add(sub_len)?;
    if sub_len >= 24 && end_off <= data.len() && &data[base_off..base_off + 4] == b"GGUF" {
        Some((base_off, sub_len))
    } else {
        None
    }
}

/// Strip internal `<think>...</think>` or raw ATEM `to=self<|message|>...<|eom|>` reasoning spans
/// from prior assistant turns before re-encoding multi-turn chat history.
pub fn clean_assistant_history_content(raw: &str) -> &str {
    let mut s = raw;
    if let Some(idx) = s.rfind("<|start|>assistant to=user<|message|>") {
        s = &s[idx + "<|start|>assistant to=user<|message|>".len()..];
    } else if let Some(idx) = s.rfind("to=user<|message|>") {
        if s.contains("<|eom|>")
            || s.starts_with(" to=self<|message|>")
            || s.starts_with("to=self<|message|>")
        {
            s = &s[idx + "to=user<|message|>".len()..];
        }
    }
    if let Some(eot) = s.strip_suffix("<|eot|>") {
        s = eot;
    }
    if let Some(eom) = s.strip_suffix("<|eom|>") {
        s = eom;
    }
    let trimmed_start = s.trim_start();
    if trimmed_start.starts_with("<think>") {
        if let Some(close_pos) = trimmed_start.find("</think>") {
            let after = trimmed_start[close_pos + "</think>".len()..].trim_start();
            if !after.is_empty() {
                return after;
            }
        }
    }
    s
}

/// Zero-overhead streaming normalizer for Muse-Glimmer / Muse-Spark ATEM multi-message turns:
/// - Converts internal ` to=self<|message|>...<|eom|>` spans into clean `<think>\n...\n</think>\n\n`.
/// - Strips raw `<|start|>assistant to=user<|message|>` / `to=commentary<|message|>` / `to=<tool><|message|>`
///   envelope headers while preserving user-facing prose and `<atem:function_calls>` tool payloads intact.
/// - Complete zero-cost passthrough (`active == false`) for all non-ATEM models and raw non-chat token prompts.
pub struct AtemStreamNormalizer {
    active: bool,
    st_id: usize,
    msg_id: usize,
    eom_id: usize,
    in_header: bool,
    in_self_think: bool,
    last_was_nl: bool,
    emitted_body: bool,
    hdr_buf: String,
    hdr_toks: usize,
}

impl AtemStreamNormalizer {
    pub fn new(model: &NativeModel, prompt_ids: &[usize]) -> Self {
        if !model.is_atem_model() {
            return Self {
                active: false,
                st_id: usize::MAX,
                msg_id: usize::MAX,
                eom_id: usize::MAX,
                in_header: false,
                in_self_think: false,
                last_was_nl: false,
                emitted_body: false,
                hdr_buf: String::new(),
                hdr_toks: 0,
            };
        }
        let (Some(&st_id), Some(&msg_id), Some(&eom_id)) = (
            model.tok_to_id.get("<|start|>"),
            model.tok_to_id.get("<|message|>"),
            model.tok_to_id.get("<|eom|>"),
        ) else {
            return Self {
                active: false,
                st_id: usize::MAX,
                msg_id: usize::MAX,
                eom_id: usize::MAX,
                in_header: false,
                in_self_think: false,
                last_was_nl: false,
                emitted_body: false,
                hdr_buf: String::new(),
                hdr_toks: 0,
            };
        };

        let mut in_header = false;
        let mut in_self_think = false;
        let mut hdr_buf = String::new();
        let tail_start = prompt_ids.len().saturating_sub(32);
        let tail = &prompt_ids[tail_start..];
        if tail.last() == Some(&msg_id) {
            let mut pre = String::new();
            let sub = &tail[..tail.len() - 1];
            let after_st = if let Some(p) = sub.iter().rposition(|&id| id == st_id) {
                &sub[p + 1..]
            } else {
                sub
            };
            for &tid in after_st {
                pre.push_str(&String::from_utf8_lossy(&model.decode_token_bytes(tid)));
            }
            let pt = pre.trim();
            if pt == "to=self" || pt.ends_with(" to=self") {
                in_self_think = true;
            }
        } else if let Some(st_pos) = tail.iter().rposition(|&id| id == st_id) {
            let after_st = &tail[st_pos + 1..];
            if !after_st.contains(&msg_id) && !after_st.contains(&eom_id) {
                in_header = true;
                for &tid in after_st {
                    hdr_buf.push_str(&String::from_utf8_lossy(&model.decode_token_bytes(tid)));
                }
            }
        }

        Self {
            active: true,
            st_id,
            msg_id,
            eom_id,
            in_header,
            in_self_think,
            last_was_nl: false,
            emitted_body: false,
            hdr_buf,
            hdr_toks: 0,
        }
    }

    #[inline]
    fn flush_pending(pending_utf8: &mut Vec<u8>) -> String {
        let mut out = drain_valid_utf8(pending_utf8);
        if !pending_utf8.is_empty() {
            out.push_str(&String::from_utf8_lossy(pending_utf8));
            pending_utf8.clear();
        }
        out
    }

    #[inline]
    pub fn push_token(&mut self, tok_id: usize, tok_bytes: &[u8], pending_utf8: &mut Vec<u8>) -> String {
        if !self.active {
            pending_utf8.extend_from_slice(tok_bytes);
            return drain_valid_utf8(pending_utf8);
        }
        if tok_id == self.eom_id {
            let mut out = Self::flush_pending(pending_utf8);
            if !out.is_empty() {
                self.last_was_nl = out.ends_with('\n');
                self.emitted_body = true;
            }
            if self.in_self_think {
                if self.last_was_nl {
                    out.push_str("</think>\n\n");
                } else {
                    out.push_str("\n</think>\n\n");
                }
                self.in_self_think = false;
                self.last_was_nl = true;
            } else if !self.in_header && self.emitted_body && !self.last_was_nl {
                out.push_str("\n\n");
                self.last_was_nl = true;
            }
            self.in_header = true;
            self.emitted_body = false;
            self.hdr_buf.clear();
            self.hdr_toks = 0;
            return out;
        }
        if tok_id == self.st_id {
            let mut out = Self::flush_pending(pending_utf8);
            if !out.is_empty() {
                self.last_was_nl = out.ends_with('\n');
            }
            if self.in_self_think {
                if self.last_was_nl {
                    out.push_str("</think>\n\n");
                } else {
                    out.push_str("\n</think>\n\n");
                }
                self.in_self_think = false;
                self.last_was_nl = true;
            }
            self.in_header = true;
            self.emitted_body = false;
            self.hdr_buf.clear();
            self.hdr_toks = 0;
            return out;
        }
        if self.in_header {
            if tok_id == self.msg_id {
                let h = self.hdr_buf.trim();
                let is_self = h == "to=self" || h.ends_with(" to=self");
                self.in_header = false;
                self.hdr_buf.clear();
                self.hdr_toks = 0;
                self.emitted_body = false;
                if is_self {
                    self.in_self_think = true;
                    self.last_was_nl = true;
                    return "<think>\n".to_string();
                } else {
                    self.in_self_think = false;
                    return String::new();
                }
            }
            self.hdr_buf.push_str(&String::from_utf8_lossy(tok_bytes));
            self.hdr_toks += 1;
            if self.hdr_toks > 64 {
                self.in_header = false;
                let leaked = std::mem::take(&mut self.hdr_buf);
                self.hdr_toks = 0;
                self.last_was_nl = leaked.ends_with('\n');
                return leaked;
            }
            return String::new();
        }
        pending_utf8.extend_from_slice(tok_bytes);
        let piece = drain_valid_utf8(pending_utf8);
        if !piece.is_empty() {
            self.last_was_nl = piece.ends_with('\n');
            self.emitted_body = true;
        }
        piece
    }
}

impl NativeModel {
    pub fn load_gguf(path: &Path) -> Result<Self, String> {
        let mmap = Arc::new(
            MappedShardSet::open_auto(path).map_err(|e| format!("mmap open failed: {}", e))?,
        );
        let shard_cnt = mmap.shard_count();
        if shard_cnt == 0 || shard_cnt > u16::MAX as usize {
            return Err("Invalid GGUF shard count".to_string());
        }

        let mut meta: HashMap<String, MetaVal> = HashMap::new();
        let mut tmap: HashMap<String, TensorDesc> = HashMap::new();

        for sh_idx in 0..shard_cnt {
            let full_data = mmap.shard_slice(sh_idx);
            let (gguf_base, gguf_len) = if sh_idx == 0 {
                if let Some((poff, plen)) = unwrap_photon_slice(full_data) {
                    (poff, plen)
                } else if full_data.len() >= 24 && &full_data[0..4] == b"GGUF" {
                    (0usize, full_data.len())
                } else {
                    return Err("Native Rust engine supports .gguf and PHOTON v1 (.photon) files (use NanoJSLLM for .safetensors)".to_string());
                }
            } else if full_data.len() >= 24 && &full_data[0..4] == b"GGUF" {
                (0usize, full_data.len())
            } else {
                return Err(format!("Shard {} is not a valid GGUF file", sh_idx + 1));
            };
            let data = &full_data[gguf_base..gguf_base + gguf_len];
            let mut cur = SliceCursor::new(data);
            let _ = cur.take(4);
            let ver = cur.u32().map_err(|e| e.to_string())?;
            if !(2..=3).contains(&ver) {
                return Err(format!("Unsupported GGUF version {} on shard {}", ver, sh_idx + 1));
            }
            let n_tensors = cur.u64().map_err(|e| e.to_string())? as usize;
            let n_kv = cur.u64().map_err(|e| e.to_string())? as usize;
            if n_tensors > 262_144 || n_kv > 65_536 {
                return Err("GGUF header exceeds safety limits".to_string());
            }

            let mut sh_align_opt: Option<usize> = None;
            for _ in 0..n_kv {
                let k = cur.str().map_err(|e| e.to_string())?;
                let ty = cur.u32().map_err(|e| e.to_string())?;
                if let Some(v) = read_meta_val(&mut cur, ty, &k).map_err(|e| e.to_string())? {
                    if k == "general.alignment" {
                        sh_align_opt = v.as_usize();
                    }
                    if sh_idx == 0 || !meta.contains_key(&k) {
                        meta.insert(k, v);
                    }
                }
            }
            let sh_align = match sh_align_opt.or_else(|| meta.get("general.alignment").and_then(|v| v.as_usize())) {
                Some(av) if (1..=4096).contains(&av) && av.is_power_of_two() => av,
                Some(av) => {
                    return Err(format!(
                        "Invalid general.alignment {} (must be power of 2 <= 4096)",
                        av
                    ))
                }
                None => 32,
            };

            let mut sh_tensors: Vec<(String, u32, [usize; 4], usize, u64, usize)> =
                Vec::with_capacity(n_tensors);
            for _ in 0..n_tensors {
                let tname = cur.str().map_err(|e| e.to_string())?;
                let nd = cur.u32().map_err(|e| e.to_string())? as usize;
                if nd == 0 || nd > 8 {
                    return Err(format!("Invalid tensor ndim {} on {}", nd, tname));
                }
                let mut dims = [1usize; 4];
                let mut nelem = 1usize;
                let mut dim_overflow = false;
                for d in 0..nd {
                    let raw_d = cur.u64().map_err(|e| e.to_string())?;
                    let dv = usize::try_from(raw_d)
                        .map_err(|_| format!("Tensor {} dimension overflow", tname))?;
                    if dv == 0 {
                        return Err(format!("Zero dimension in tensor {}", tname));
                    }
                    if d < 4 {
                        dims[d] = dv;
                    }
                    match nelem.checked_mul(dv) {
                        Some(v) => nelem = v,
                        None => dim_overflow = true,
                    }
                }
                let dtype = cur.u32().map_err(|e| e.to_string())?;
                let off = cur.u64().map_err(|e| e.to_string())?;
                let nbytes = if dim_overflow {
                    0
                } else {
                    tensor_total_bytes(dtype, dims[0], nelem).unwrap_or(0)
                };
                sh_tensors.push((tname, dtype, dims, nd, off, nbytes));
            }

            let aligned_rel = if n_tensors > 0 {
                cur.pos
                    .checked_add(sh_align - 1)
                    .map(|v| v & !(sh_align - 1))
                    .ok_or_else(|| "GGUF data_base overflow".to_string())?
            } else {
                cur.pos
            };
            let sh_data_base = gguf_base
                .checked_add(aligned_rel)
                .ok_or_else(|| "PHOTON GGUF data_base overflow".to_string())?;
            let sh_gguf_end = gguf_base + gguf_len;

            tmap.reserve(sh_tensors.len());
            for (tname, dtype, dims, nd, rel_u64, nbytes) in sh_tensors {
                let rel_off = usize::try_from(rel_u64)
                    .map_err(|_| format!("tensor {} offset exceeds address space", tname))?;
                let abs_off = sh_data_base
                    .checked_add(rel_off)
                    .ok_or_else(|| format!("tensor {} offset overflow", tname))?;
                if nbytes > 0 {
                    let end_off = abs_off
                        .checked_add(nbytes)
                        .ok_or_else(|| format!("tensor {} end overflow", tname))?;
                    if end_off > sh_gguf_end {
                        return Err(format!(
                            "tensor {} exceeds GGUF shard {} slice length",
                            tname,
                            sh_idx + 1
                        ));
                    }
                }
                tmap.insert(
                    tname,
                    TensorDesc {
                        dtype,
                        dims,
                        nd,
                        abs_off,
                        nbytes,
                        shard: sh_idx as u16,
                    },
                );
            }
        }

        let arch = match meta.get("general.architecture") {
            Some(MetaVal::Str(s)) => s.clone(),
            _ => "llama".to_string(),
        };
        let arch_l = arch.to_ascii_lowercase();
        let is_gemma = arch_l.starts_with("gemma");
        let is_gemma4 = arch_l.starts_with("gemma4");
        let is_nemotron_h = arch_l.starts_with("nemotron_h");
        let is_minicpm5 = arch_l.starts_with("minicpm5");
        let is_muse_glimmer = arch_l == "muse-glimmer";
        let is_qwen4exp = arch_l == "qwen4exp";
        let is_nemochonk = arch_l == "nemochonk";
        let is_deepseek41 = arch_l == "deepseek41" || arch_l == "deepseek4";

        let name = match meta.get("general.name") {
            Some(MetaVal::Str(s)) => s.clone(),
            _ => path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string(),
        };

        let is_aux_meta_key = |k: &str| -> bool {
            k.contains(".vision.")
                || k.contains(".audio.")
                || k.contains(".mmproj.")
                || k.contains(".mtp.")
                || k.contains(".nextn.")
                || k.contains(".draft.")
                || k.contains(".projector.")
                || k.contains(".clip.")
        };
        let mut sorted_meta_keys: Vec<&String> = meta.keys().collect();
        sorted_meta_keys.sort_unstable();

        let get_u_opt = |suffix: &str| -> Option<usize> {
            let k1 = format!("{}.{}", arch, suffix);
            if let Some(v) = meta.get(&k1) {
                match v {
                    MetaVal::UIntArr(a) => {
                        if let Some(&mx) = a.iter().max() {
                            if mx > 0 {
                                return Some(mx as usize);
                            }
                        }
                    }
                    other => {
                        if let Some(u) = other.as_usize() {
                            return Some(u);
                        }
                    }
                }
            }
            let dot_sfx = format!(".{}", suffix);
            for k in &sorted_meta_keys {
                if k.ends_with(&dot_sfx) && !is_aux_meta_key(k) {
                    if let Some(v) = meta.get(*k) {
                        match v {
                            MetaVal::UIntArr(a) => {
                                if let Some(&mx) = a.iter().max() {
                                    if mx > 0 {
                                        return Some(mx as usize);
                                    }
                                }
                            }
                            other => {
                                if let Some(u) = other.as_usize() {
                                    return Some(u);
                                }
                            }
                        }
                    }
                }
            }
            None
        };
        let get_u = |suffix: &str, def: usize| -> usize { get_u_opt(suffix).unwrap_or(def) };
        let get_u_arr = |suffix: &str| -> Option<Vec<u32>> {
            let k1 = format!("{}.{}", arch, suffix);
            if let Some(MetaVal::UIntArr(a)) = meta.get(&k1) {
                return Some(a.clone());
            }
            let dot_sfx = format!(".{}", suffix);
            for k in &sorted_meta_keys {
                if k.ends_with(&dot_sfx) && !is_aux_meta_key(k) {
                    if let Some(MetaVal::UIntArr(a)) = meta.get(*k) {
                        return Some(a.clone());
                    }
                }
            }
            None
        };
        let get_f_opt = |suffix: &str| -> Option<f64> {
            let k1 = format!("{}.{}", arch, suffix);
            if let Some(v) = meta.get(&k1) {
                if let Some(f) = v.as_f64() {
                    return Some(f);
                }
            }
            let dot_sfx = format!(".{}", suffix);
            for k in &sorted_meta_keys {
                if k.ends_with(&dot_sfx) && !is_aux_meta_key(k) {
                    if let Some(v) = meta.get(*k) {
                        if let Some(f) = v.as_f64() {
                            return Some(f);
                        }
                    }
                }
            }
            None
        };
        let get_f = |suffix: &str, def: f64| -> f64 { get_f_opt(suffix).unwrap_or(def) };
        let get_s = |suffix: &str| -> String {
            let k1 = format!("{}.{}", arch, suffix);
            if let Some(MetaVal::Str(v)) = meta.get(&k1) {
                return v.clone();
            }
            let dot_sfx = format!(".{}", suffix);
            for k in &sorted_meta_keys {
                if k.ends_with(&dot_sfx) && !is_aux_meta_key(k) {
                    if let Some(MetaVal::Str(s)) = meta.get(*k) {
                        return s.clone();
                    }
                }
            }
            String::new()
        };

        let act_meta = {
            let mut s = get_s("activation");
            if s.is_empty() { s = get_s("feed_forward.activation"); }
            if s.is_empty() { s = get_s("hidden_act"); }
            if s.is_empty() { s = get_s("ffn_act"); }
            s.to_ascii_lowercase()
        };
        let mut act = if act_meta.contains("relu2") || act_meta.contains("relu_squared") || act_meta.contains("sqr_relu") {
            ActKind::Relu2
        } else if act_meta.contains("quick_gelu") || act_meta.contains("quickgelu") {
            ActKind::QuickGelu
        } else if act_meta.contains("gelu") || act_meta.contains("geglu") {
            ActKind::Gelu
        } else if act_meta.contains("silu") || act_meta.contains("swish") || act_meta.contains("swiglu") {
            ActKind::Silu
        } else if is_nemotron_h {
            ActKind::Relu2
        } else if is_gemma || matches!(arch_l.as_str(), "gpt2" | "gptj" | "gptneox" | "phi2" | "falcon" | "bloom" | "mpt" | "starcoder" | "starcoder2") {
            ActKind::Gelu
        } else {
            ActKind::Silu
        };

        let raw_layers = get_u("block_count", 0);
        let nextn_layers = get_u("nextn_predict_layers", 0);
        let layers = if nextn_layers > 0 && raw_layers > nextn_layers {
            raw_layers - nextn_layers
        } else {
            raw_layers
        };
        let dim = get_u("embedding_length", 0);
        let heads = get_u("attention.head_count", 0);
        let heads_arr = get_u_arr("attention.head_count");
        let kv_heads = get_u("attention.head_count_kv", heads);
        let raw_ctx = get_u("context_length", 2048);
        let ctx = raw_ctx.clamp(256, 16_384);
        let raw_eps = get_f_opt("attention.layer_norm_rms_epsilon")
            .or_else(|| get_f_opt("attention.layer_norm_epsilon"))
            .unwrap_or(1e-5);
        let eps = if raw_eps.is_finite() && raw_eps >= 0.0 {
            (raw_eps as f32).max(1e-20)
        } else {
            1e-5
        };
        let ln_eps = {
            let v = get_f_opt("attention.layer_norm_epsilon").unwrap_or(eps as f64);
            if v.is_finite() && v >= 0.0 { (v as f32).max(1e-20) } else { eps }
        };
        let post_norm_eps = if is_muse_glimmer { 1e-8f32 } else { eps };
        let embd_norm = is_muse_glimmer;
        let theta = get_f("rope.freq_base", 10000.0);
        let rope_dim_meta_opt = get_u_opt("rope.dimension_count");
        let rope_dim_meta = rope_dim_meta_opt.unwrap_or(0);
        let rope_dim_arr = get_u_arr("rope.dimension_count");
        let no_rope_interval = get_u("rope.no_rope_layer_interval", 0);
        let expert_count = get_u("expert_count", 0);
        let expert_used = get_u("expert_used_count", 2).max(1);
        let scaling_type = get_s("rope.scaling.type");
        let scale_factor = get_f("rope.scaling.factor", 1.0).max(1.0);
        let orig_ctx = get_u("rope.scaling.original_context_length", raw_ctx).max(1) as f64;
        let attn_factor = get_f("rope.scaling.attn_factor", 1.0);
        let norm_weights_default = get_u("expert_weights_norm", 1) != 0;
        let expert_weights_scale = get_f("expert_weights_scale", 1.0) as f32;
        let expert_gating_func = {
            let gu = get_u("expert_gating_func", 0);
            if gu > 0 {
                gu
            } else {
                let gs = get_s("expert_gating_func").to_ascii_lowercase();
                if gs == "sigmoid" { 2 } else if gs == "softmax_weight" { 3 } else if gs == "softmax" { 1 } else { 0 }
            }
        };
        let emb_scale_meta = get_f("embedding_scale", 0.0) as f32;
        let logit_scale = {
            let v = get_f("logit_scale", 1.0) as f32;
            if v.is_finite() && v > 0.0 { v } else { 1.0 }
        };
        let residual_scale = {
            let v = get_f("residual_scale", 1.0) as f32;
            if v.is_finite() && v > 0.0 { v } else { 1.0 }
        };
        let attn_temp_scale = get_f("attention.temperature_scale", 0.0).max(0.0) as f32;
        let parallel_residual_meta = get_u_opt("attention.parallel_residual")
            .or_else(|| get_u_opt("use_parallel_residual"))
            .map(|v| v != 0);
        let logit_softcap = get_f("final_logit_softcapping", 0.0) as f32;
        let attn_softcap = get_f("attention.logit_softcapping", 0.0) as f32;
        let key_len_meta = get_u("attention.key_length", 0);
        let key_len_arr = get_u_arr("attention.key_length");
        let key_len_swa_meta = get_u("attention.key_length_swa", 0);
        let swa_window_meta = get_u("attention.sliding_window", 0);
        let swa_pattern_arr = get_u_arr("attention.sliding_window_pattern");
        let swa_pattern_scalar = if swa_pattern_arr.is_none() {
            get_u("attention.sliding_window_pattern", 0)
        } else {
            0
        };
        let kv_heads_arr = get_u_arr("attention.head_count_kv");
        let shared_kv_layers = get_u("attention.shared_kv_layers", 0);
        let theta_swa = get_f("rope.freq_base_swa", 0.0);
        let rope_dim_swa_meta = get_u("rope.dimension_count_swa", 0);
        let ssm_d_conv_meta = get_u("ssm.conv_kernel", 4);
        let ssm_d_state_meta = get_u("ssm.state_size", 128);
        let ssm_n_groups_meta = get_u("ssm.group_count", 1);
        let ssm_n_heads_meta = get_u("ssm.time_step_rank", 0);
        let ssm_d_inner_meta = get_u("ssm.inner_size", 0);
        let shortconv_l_cache = get_u("shortconv.l_cache", 3);
        let kv_lora_rank_meta = get_u("attention.kv_lora_rank", 0);
        let qk_rope_dim_meta = rope_dim_meta_opt.unwrap_or(64);
        let ple_dim_meta = get_u("embedding_length_per_layer_input", 0);
        let q4_hc_count = get_u("hyper_connection.count", 0);
        let q4_hc_low_rank = get_u("hyper_connection.low_rank", 0);
        let q4_idx_heads = get_u("attention.indexer.head_count", 0);
        let q4_idx_key_len = get_u("attention.indexer.key_length", 0);
        let q4_idx_top_k = get_u("attention.indexer.top_k", 0);
        let q4_compress_ratios = get_u_arr("attention.compress_ratios").unwrap_or_default();
        let qwen4exp_cfg = if is_qwen4exp
            || q4_hc_count > 0
            || q4_hc_low_rank > 0
            || q4_idx_heads > 0
            || !q4_compress_ratios.is_empty()
        {
            Some(Qwen4ExpConfig {
                hc_count: q4_hc_count,
                hc_low_rank: q4_hc_low_rank,
                indexer_head_count: q4_idx_heads,
                indexer_key_length: q4_idx_key_len,
                indexer_top_k: q4_idx_top_k,
                compress_ratios: q4_compress_ratios,
            })
        } else {
            None
        };
        let rope_type_meta = get_s("rope.type").to_ascii_lowercase();
        let rope_neox_meta = get_u_opt("rope.neox").map(|v| v != 0);
        let rope_type_int = get_u_opt("rope.type");
        let global_no_rope = rope_type_meta == "none"
            || rope_type_meta == "nope"
            || matches!(arch_l.as_str(), "gpt2" | "bloom" | "opt" | "bert");
        let v_norm = get_u_opt("attention.value_norm").map(|v| v != 0).unwrap_or(is_gemma4);
        let attn_scale_override = get_f_opt("attention.scale")
            .filter(|v| v.is_finite() && *v > 0.0)
            .map(|v| v as f32)
            .unwrap_or_else(|| if is_gemma4 { 1.0f32 } else { 0.0f32 });
        let hadamard_weight_set: HashSet<String> = match meta.get("prism.hadamard.weight_names") {
            Some(MetaVal::StrArr(names)) => names.iter().cloned().collect(),
            _ => HashSet::new(),
        };
        let hadamard = if let Some(bs) = meta.get("prism.hadamard.block_size").and_then(|v| v.as_usize()) {
            let version = meta
                .get("prism.hadamard.version")
                .and_then(|v| v.as_usize())
                .unwrap_or(1) as u32;
            let sign_mode = match meta.get("prism.hadamard.sign_mode") {
                Some(MetaVal::Str(s)) => s.as_str(),
                _ => "explicit",
            };
            let signs_after = sign_mode == "explicit-post";
            let identity_signs = sign_mode == "identity";
            let mut signs_by_width = Vec::new();
            if let (Some(MetaVal::UIntArr(widths)), Some(MetaVal::FloatArr(vals))) = (
                meta.get("prism.hadamard.sign_widths"),
                meta.get("prism.hadamard.sign_values"),
            ) {
                let mut off = 0usize;
                for &w in widths {
                    let wu = w as usize;
                    if off + wu <= vals.len() {
                        signs_by_width.push((wu, vals[off..off + wu].to_vec()));
                        off += wu;
                    }
                }
            }
            let inverse_emb = matches!(
                meta.get("prism.hadamard.inverse_weight_names"),
                Some(MetaVal::StrArr(names)) if names.iter().any(|n| n == "token_embd.weight")
            );
            let gdn_v_grouped = meta
                .get("prism.hadamard.gdn_v_grouped")
                .and_then(|v| v.as_usize())
                .map_or(false, |v| v != 0);
            let tied_output = meta
                .get("prism.hadamard.tied_output")
                .and_then(|v| v.as_usize())
                .map_or(false, |v| v != 0);
            if bs > 0 && (!signs_by_width.is_empty() || identity_signs) {
                Some(HadamardConfig {
                    version,
                    block_size: bs,
                    signs_by_width,
                    inverse_emb,
                    gdn_v_grouped,
                    signs_after,
                    identity_signs,
                    tied_output,
                })
            } else {
                None
            }
        } else {
            None
        };
        let is_inkling2 = arch_l.contains("inkling")
            || (tmap.keys().any(|k| k.contains("loop_")) && tmap.keys().any(|k| k.ends_with(".scale")));
        let is_custom_arch = is_inkling2 || is_nemochonk || is_deepseek41;

        let bind_qmat = |tname: &str| -> Result<QMat, String> {
            let td = tmap
                .get(tname)
                .ok_or_else(|| format!("missing tensor {}", tname))?;
            if td.nbytes == 0 || !simd_q8::dtype_supported(td.dtype) {
                return Err(format!(
                    "unsupported quant dtype {} or invalid shape on {} (use NanoJSLLM engine)",
                    td.dtype, tname
                ));
            }
            let cols = td.dims[0];
            let rows = if td.nd >= 2 { td.dims[1] } else { 1 };
            Ok(QMat {
                dtype: td.dtype,
                rows,
                cols,
                off: td.abs_off,
                nbytes: td.nbytes,
                shard: td.shard,
                hadamard_folded: td.dtype == 143 || hadamard_weight_set.contains(tname),
            })
        };
        let read_f1 = |tname: &str| -> Result<Vec<f32>, String> {
            let td = tmap
                .get(tname)
                .ok_or_else(|| format!("missing tensor {}", tname))?;
            let qm = bind_qmat(tname)?;
            let n = td.dims[..td.nd.min(4)]
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(|| format!("tensor {} size overflow", tname))?;
            let mut out = vec![0.0f32; n];
            simd_q8::dequant_row_ext(qm.dtype, qm.slice_shards(&mmap), 0, n, &mut out);
            Ok(out)
        };

        let mut emb = bind_qmat("token_embd.weight")?;
        let vocab = emb.rows;
        let dim = if dim > 0 { dim } else { emb.cols };
        let out_norm = read_f1("output_norm.weight")?;
        let out_norm_b = read_f1("output_norm.bias").ok().filter(|v| v.len() >= dim);
        let out_head = if tmap.contains_key("output.weight") {
            Some(bind_qmat("output.weight")?)
        } else {
            None
        };
        if out_head.is_none()
            && hadamard
                .as_ref()
                .map_or(false, |h| h.should_transform_tied_output())
        {
            emb.hadamard_folded = true;
        }
        let out_bias = read_f1("output.bias").ok().filter(|v| v.len() >= vocab);

        // Load optional companion NVFP4 `.scale` / `.input_scale` tensors into sidecar table (zero overhead when absent).
        let mut tensor_scales: HashMap<u64, TensorScaleMeta> = HashMap::new();
        if !is_custom_arch
            && tmap
                .keys()
                .any(|k| k.ends_with(".scale") || k.ends_with(".input_scale"))
        {
            for (tname, td) in &tmap {
                if tname.ends_with(".scale") || tname.ends_with(".input_scale") {
                    continue;
                }
                let stem = tname.strip_suffix(".weight").unwrap_or(tname.as_str());
                let scale_cand1 = format!("{}.scale", tname);
                let scale_cand2 = format!("{}.scale", stem);
                let scale = if tmap.contains_key(&scale_cand1) {
                    read_f1(&scale_cand1).ok()
                } else if tmap.contains_key(&scale_cand2) {
                    read_f1(&scale_cand2).ok()
                } else {
                    None
                };
                let in_cand1 = format!("{}.input_scale", tname);
                let in_cand2 = format!("{}.input_scale", stem);
                let input_scale = if tmap.contains_key(&in_cand1) {
                    read_f1(&in_cand1).ok()
                } else if tmap.contains_key(&in_cand2) {
                    read_f1(&in_cand2).ok()
                } else {
                    None
                };
                if scale.is_some() || input_scale.is_some() {
                    let key = CudaModelCache::make_key(td.shard, td.abs_off);
                    tensor_scales.insert(key, TensorScaleMeta { scale, input_scale });
                }
            }
        }

        let mut inkling2_opt: Option<Box<crate::inkling2::Inkling2Model>> = None;
        let mut nemochonk_opt: Option<Box<crate::nemochonk::NemoChonkModel>> = None;
        let mut deepseek41_opt: Option<Box<crate::deepseek41::DeepSeek41Model>> = None;
        let mut blks = Vec::new();
        let mut ff = 0usize;
        let mut hd = key_len_meta;
        let mut kv_dim = if hd > 0 { kv_heads * hd } else { 0 };
        let mut is_moe = false;
        let mut heads = heads;
        let mut kv_heads = kv_heads;
        let mut layers = layers;
        let mut ctx = ctx;

        // Tensor-driven structural fallback when metadata omits `block_count` / `head_count` / `head_count_kv`
        if layers == 0 && !is_custom_arch {
            let mut max_blk: Option<usize> = None;
            for k in tmap.keys() {
                if let Some(rest) = k.strip_prefix("blk.") {
                    if let Some((idx_s, tail)) = rest.split_once('.') {
                        if !tail.starts_with("nextn.") && !tail.starts_with("mtp.") {
                            if let Ok(idx) = idx_s.parse::<usize>() {
                                max_blk = Some(max_blk.map_or(idx, |m| m.max(idx)));
                            }
                        }
                    }
                }
            }
            if let Some(m) = max_blk {
                layers = m + 1;
            }
        }
        if heads == 0 && !is_custom_arch && layers > 0 && dim > 0 {
            for l in 0..layers {
                let qk = format!("blk.{}.attn_q.weight", l);
                if let Some(qtd) = tmap.get(&qk) {
                    let q_rows = if qtd.nd >= 2 { qtd.dims[1] } else { 0 };
                    let qn_d = tmap.get(&format!("blk.{}.attn_q_norm.weight", l)).map(|t| t.dims[0]).unwrap_or(0);
                    let est_hd = if key_len_meta > 0 {
                        key_len_meta
                    } else if qn_d > 0 && qn_d <= 256 && q_rows % qn_d == 0 {
                        qn_d
                    } else if q_rows % 128 == 0 {
                        128
                    } else if q_rows % 64 == 0 {
                        64
                    } else if q_rows % 32 == 0 {
                        32
                    } else {
                        q_rows.max(1)
                    };
                    if est_hd > 0 && q_rows >= est_hd && q_rows % est_hd == 0 {
                        heads = q_rows / est_hd;
                        if kv_heads == 0 {
                            if let Some(ktd) = tmap.get(&format!("blk.{}.attn_k.weight", l)) {
                                let k_rows = if ktd.nd >= 2 { ktd.dims[1] } else { 0 };
                                if k_rows >= est_hd && k_rows % est_hd == 0 {
                                    kv_heads = k_rows / est_hd;
                                }
                            }
                            if kv_heads == 0 {
                                kv_heads = heads;
                            }
                        }
                        break;
                    }
                }
            }
        }
        if kv_heads == 0 && heads > 0 {
            kv_heads = heads;
        }

        if is_inkling2 {
            let mut ink_tmap: HashMap<String, (Vec<usize>, u32, usize, usize)> =
                HashMap::with_capacity(tmap.len());
            for (k, td) in &tmap {
                let dims = td.dims[..td.nd.min(4)].to_vec();
                ink_tmap.insert(k.clone(), (dims, td.dtype, td.abs_off, td.nbytes));
            }
            let im = crate::inkling2::Inkling2Model::load_from_parsed(
                &arch,
                &meta,
                &ink_tmap,
                Arc::clone(&mmap),
            )?;
            layers = im.n_phys;
            heads = im.heads;
            kv_heads = im.kv_heads;
            hd = im.hd;
            kv_dim = im.kv_dim;
            ctx = im.ctx;
            ff = im.layers.first().map(|l| l.exp_ff).unwrap_or(1152);
            is_moe = true;
            inkling2_opt = Some(Box::new(im));
        } else if is_nemochonk {
            let mut raw_tmap: HashMap<String, (Vec<usize>, u32, u16, usize, usize)> =
                HashMap::with_capacity(tmap.len());
            for (k, td) in &tmap {
                let dims = td.dims[..td.nd.min(4)].to_vec();
                raw_tmap.insert(k.clone(), (dims, td.dtype, td.shard, td.abs_off, td.nbytes));
            }
            let nm = crate::nemochonk::NemoChonkModel::load_from_parsed(
                &arch,
                &meta,
                &raw_tmap,
                Arc::clone(&mmap),
            )?;
            layers = nm.n_layer;
            heads = nm.heads;
            kv_heads = 1;
            hd = nm.hd;
            kv_dim = nm.hd;
            ctx = nm.ctx;
            ff = nm.max_ff.max(nm.max_exp_ff);
            is_moe = true;
            nemochonk_opt = Some(Box::new(nm));
        } else if is_deepseek41 {
            let mut raw_tmap: HashMap<String, (Vec<usize>, u32, u16, usize, usize)> =
                HashMap::with_capacity(tmap.len());
            for (k, td) in &tmap {
                let dims = td.dims[..td.nd.min(4)].to_vec();
                raw_tmap.insert(k.clone(), (dims, td.dtype, td.shard, td.abs_off, td.nbytes));
            }
            let dm = crate::deepseek41::DeepSeek41Model::load_from_parsed(
                &arch,
                &meta,
                &raw_tmap,
                Arc::clone(&mmap),
            )?;
            layers = dm.n_layer;
            heads = dm.heads;
            kv_heads = 1;
            hd = dm.hd;
            kv_dim = dm.hd;
            ctx = dm.ctx;
            ff = dm.exp_ff.max(dm.sh_ff);
            is_moe = true;
            deepseek41_opt = Some(Box::new(dm));
        }

        if layers == 0
            || dim == 0
            || vocab == 0
            || !eps.is_finite()
            || eps <= 0.0
            || emb.cols != dim
            || out_norm.len() < dim
        {
            return Err("Invalid model dimensions or norm size in GGUF".to_string());
        }
        // Only require heads/kv_heads when model actually has attention layers (pure SSM / DeltaNet models may omit them)
        let any_attn_tensor = !is_custom_arch && (0..layers).any(|l| {
            let is_gdn = tmap.contains_key(&format!("blk.{}.ssm_alpha.weight", l))
                && tmap.contains_key(&format!("blk.{}.ssm_beta.weight", l));
            tmap.contains_key(&format!("blk.{}.attn_q.weight", l))
                || (!is_gdn && tmap.contains_key(&format!("blk.{}.attn_qkv.weight", l)))
                || tmap.contains_key(&format!("blk.{}.attn_kv_a_mqa.weight", l))
        });
        if any_attn_tensor && (heads == 0 || kv_heads == 0) {
            return Err("Invalid zero attention head count in GGUF".to_string());
        }
        if let Some(ref oh) = out_head {
            if oh.rows != vocab || oh.cols != dim {
                return Err(format!(
                    "output.weight shape [{}x{}] does not match [vocab={} x dim={}]",
                    oh.rows, oh.cols, vocab, dim
                ));
            }
        }

        let emb_scale = if emb_scale_meta > 0.0 {
            emb_scale_meta
        } else if is_gemma {
            (dim as f32).sqrt()
        } else {
            1.0
        };

        let mut has_recurrent = is_nemochonk || is_deepseek41;
        let mut is_heterogeneous = false;
        let ple_global = if !is_custom_arch
            && ple_dim_meta > 0
            && tmap.contains_key("per_layer_token_embd.weight")
            && tmap.contains_key("per_layer_model_proj.weight")
            && tmap.contains_key("per_layer_proj_norm.weight")
        {
            let tok_embd = bind_qmat("per_layer_token_embd.weight")?;
            let model_proj = bind_qmat("per_layer_model_proj.weight")?;
            let proj_norm = read_f1("per_layer_proj_norm.weight")?;
            let ple_tot = layers.saturating_mul(ple_dim_meta);
            if tok_embd.cols >= ple_tot
                && model_proj.cols == dim
                && model_proj.rows >= ple_tot
                && proj_norm.len() >= ple_dim_meta
            {
                Some(Gemma4PleGlobal {
                    tok_embd,
                    model_proj,
                    proj_norm,
                    ple_dim: ple_dim_meta,
                    layers,
                })
            } else {
                None
            }
        } else {
            None
        };

        if !is_custom_arch {
        blks.reserve(layers);
        for l in 0..layers {
            let p = format!("blk.{}.", l);
            let is_swa = if let Some(ref arr) = swa_pattern_arr {
                arr.get(l).copied().unwrap_or(0) != 0
            } else if swa_pattern_scalar > 1 {
                (l + 1) % swa_pattern_scalar != 0
            } else if is_muse_glimmer {
                (l + 1) % 4 != 0
            } else {
                false
            };
            let swa_window = if is_swa && swa_window_meta > 0 {
                swa_window_meta
            } else {
                0
            };
            let l_heads = heads_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(heads);
            let l_kv_heads_meta = kv_heads_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize)
                .filter(|&v| v > 0)
                .unwrap_or(kv_heads.min(l_heads).max(1));
            let mut l_hd = if let Some(v) = key_len_arr.as_ref().and_then(|a| a.get(l).copied()).map(|v| v as usize).filter(|&v| v > 0) {
                v
            } else if is_swa && key_len_swa_meta > 0 {
                key_len_swa_meta
            } else if key_len_meta > 0 {
                key_len_meta
            } else {
                hd
            };
            let mut l_kv_heads = l_kv_heads_meta;
            let mut l_kv_dim = if l_hd > 0 { l_kv_heads * l_hd } else { 0 };
            let l_rope_dim_explicit: Option<usize> = rope_dim_arr
                .as_ref()
                .and_then(|a| a.get(l).copied())
                .map(|v| v as usize);
            let l_no_rope = global_no_rope
                || l_rope_dim_explicit == Some(0)
                || (no_rope_interval > 0 && (l + 1) % no_rope_interval == 0)
                || (is_muse_glimmer && !is_swa);
            let mut l_rope_dim = if l_no_rope {
                0
            } else if let Some(rd) = l_rope_dim_explicit {
                rd
            } else if is_swa && rope_dim_swa_meta > 0 {
                rope_dim_swa_meta
            } else if is_swa && key_len_swa_meta > 0 {
                key_len_swa_meta
            } else if rope_dim_meta > 0 {
                rope_dim_meta
            } else {
                l_hd
            };

            let is_deltanet = tmap.contains_key(&format!("{}ssm_alpha.weight", p))
                && tmap.contains_key(&format!("{}ssm_beta.weight", p))
                && tmap.contains_key(&format!("{}attn_qkv.weight", p));
            let is_mamba1 = tmap.contains_key(&format!("{}ssm_x.weight", p));
            let is_mamba2 = !is_deltanet
                && !is_mamba1
                && (tmap.contains_key(&format!("{}ssm_in.weight", p))
                    || tmap.contains_key(&format!("{}ssm_a", p)));
            let is_shortconv = tmap.contains_key(&format!("{}shortconv.in_proj.weight", p));
            let has_mla_kv_b_fused = tmap.contains_key(&format!("{}attn_kv_b.weight", p));
            let has_mla_kv_b_split = tmap.contains_key(&format!("{}attn_k_b.weight", p))
                && tmap.contains_key(&format!("{}attn_v_b.weight", p));
            let is_mla = tmap.contains_key(&format!("{}attn_kv_a_mqa.weight", p))
                && (has_mla_kv_b_fused || has_mla_kv_b_split);
            let has_qkv = !is_deltanet && tmap.contains_key(&format!("{}attn_qkv.weight", p));
            let has_q = !is_mla && tmap.contains_key(&format!("{}attn_q.weight", p));
            let has_attn = is_deltanet || is_mamba2 || is_shortconv || is_mla || has_qkv || has_q;
            let has_moe = tmap.contains_key(&format!("{}ffn_gate_inp.weight", p));
            let has_dense_ffn = (tmap.contains_key(&format!("{}ffn_up.weight", p))
                || tmap.contains_key(&format!("{}ffn_gate_up.weight", p)))
                && tmap.contains_key(&format!("{}ffn_down.weight", p));
            let has_ffn = has_moe || has_dense_ffn;

            let n1 = if has_attn {
                let v = read_f1(&format!("{}attn_norm.weight", p))?;
                if v.len() < dim {
                    return Err(format!("{}attn_norm.weight length < dim", p));
                }
                Some(v)
            } else {
                None
            };
            let n1_b = if has_attn {
                read_f1(&format!("{}attn_norm.bias", p)).ok().filter(|v| v.len() >= dim)
            } else {
                None
            };
            let mut shared_kv_src: Option<usize> = None;
            let mut q_gate_interleaved = false;
            let mut b_wo: Option<Vec<f32>> = None;
            let mut qn_b: Option<Vec<f32>> = None;
            let mut kn_b: Option<Vec<f32>> = None;
            let mut vn: Option<Vec<f32>> = None;
            let (attn, attn_gate, wo, qn, kn) = if is_deltanet {
                has_recurrent = true;
                is_heterogeneous = true;
                let wqkv = bind_qmat(&format!("{}attn_qkv.weight", p))?;
                let wgate = bind_qmat(&format!("{}attn_gate.weight", p)).ok();
                let w_alpha = bind_qmat(&format!("{}ssm_alpha.weight", p))?;
                let w_beta = bind_qmat(&format!("{}ssm_beta.weight", p))?;
                let ssm_out = bind_qmat(&format!("{}ssm_out.weight", p))?;
                let conv_td = tmap
                    .get(&format!("{}ssm_conv1d.weight", p))
                    .ok_or_else(|| format!("missing {}ssm_conv1d.weight", p))?;
                let d_conv = conv_td.dims[0].max(1);
                let ssm_conv1d = read_f1(&format!("{}ssm_conv1d.weight", p))?;
                let ssm_conv1d_b = read_f1(&format!("{}ssm_conv1d.bias", p)).ok();
                let ssm_a = read_f1(&format!("{}ssm_a", p))?;
                let ssm_dt_b = read_f1(&format!("{}ssm_dt.bias", p))?;
                let ssm_norm = read_f1(&format!("{}ssm_norm.weight", p)).ok();
                let n_v_heads = w_alpha.rows.max(1);
                let v_total = ssm_out.cols;
                let head_v_dim = (v_total / n_v_heads).max(1);
                let qk_total = wqkv.rows.saturating_sub(v_total) / 2;
                let head_k_dim = ssm_d_state_meta.min(qk_total).max(1);
                let n_qk_heads = (qk_total / head_k_dim).max(1);
                (
                    AttnProj::DeltaNet(Box::new(GatedDeltaNetLayer {
                        wqkv,
                        wgate,
                        w_alpha,
                        w_beta,
                        ssm_conv1d,
                        ssm_conv1d_b,
                        ssm_a,
                        ssm_dt_b,
                        ssm_norm,
                        ssm_out,
                        n_qk_heads,
                        n_v_heads,
                        head_k_dim,
                        head_v_dim,
                        d_conv,
                        eps,
                        use_sigmoid_gate: is_qwen4exp,
                    })),
                    None,
                    None,
                    None,
                    None,
                )
            } else if is_mamba2 {
                has_recurrent = true;
                is_heterogeneous = true;
                let ssm_in = bind_qmat(&format!("{}ssm_in.weight", p))?;
                let ssm_in_b = read_f1(&format!("{}ssm_in.bias", p)).ok();
                let ssm_out = bind_qmat(&format!("{}ssm_out.weight", p))?;
                let ssm_out_b = read_f1(&format!("{}ssm_out.bias", p)).ok();
                let conv_td = tmap
                    .get(&format!("{}ssm_conv1d.weight", p))
                    .ok_or_else(|| format!("missing {}ssm_conv1d.weight", p))?;
                let d_conv = if conv_td.dims[0] > 0 {
                    conv_td.dims[0]
                } else {
                    ssm_d_conv_meta.max(1)
                };
                let ssm_conv1d = read_f1(&format!("{}ssm_conv1d.weight", p))?;
                let ssm_conv1d_b = read_f1(&format!("{}ssm_conv1d.bias", p)).ok();
                let ssm_a = read_f1(&format!("{}ssm_a", p))?;
                let ssm_d = read_f1(&format!("{}ssm_d", p)).unwrap_or_else(|_| vec![1.0; ssm_a.len()]);
                let ssm_dt_b = read_f1(&format!("{}ssm_dt.bias", p)).unwrap_or_else(|_| vec![0.0; ssm_a.len()]);
                let ssm_norm = read_f1(&format!("{}ssm_norm.weight", p)).ok();
                let d_inner = if ssm_d_inner_meta > 0 { ssm_d_inner_meta } else { ssm_out.cols };
                let n_heads = if ssm_n_heads_meta > 0 { ssm_n_heads_meta } else { ssm_a.len().max(1) };
                let head_dim = (d_inner / n_heads).max(1);
                let n_groups = ssm_n_groups_meta.max(1);
                let d_state = ssm_d_state_meta.max(1);
                (
                    AttnProj::Mamba2(Box::new(Mamba2Layer {
                        ssm_in,
                        ssm_in_b,
                        ssm_conv1d,
                        ssm_conv1d_b,
                        ssm_a,
                        ssm_d,
                        ssm_dt_b,
                        ssm_norm,
                        ssm_out,
                        ssm_out_b,
                        d_inner,
                        d_state,
                        d_conv,
                        n_heads,
                        n_groups,
                        head_dim,
                        eps,
                    })),
                    None,
                    None,
                    None,
                    None,
                )
            } else if is_shortconv {
                has_recurrent = true;
                is_heterogeneous = true;
                let in_proj = bind_qmat(&format!("{}shortconv.in_proj.weight", p))?;
                let conv_td = tmap
                    .get(&format!("{}shortconv.conv.weight", p))
                    .ok_or_else(|| format!("missing {}shortconv.conv.weight", p))?;
                let l_cache = if conv_td.dims[0] > 0 {
                    conv_td.dims[0]
                } else {
                    shortconv_l_cache.max(1)
                };
                let conv_w = read_f1(&format!("{}shortconv.conv.weight", p))?;
                let conv_b = read_f1(&format!("{}shortconv.conv.bias", p)).ok();
                let out_proj = bind_qmat(&format!("{}shortconv.out_proj.weight", p))?;
                (
                    AttnProj::ShortConv(Box::new(ShortConvLayer {
                        in_proj,
                        conv_w,
                        conv_b,
                        out_proj,
                        dim,
                        l_cache,
                    })),
                    None,
                    None,
                    None,
                    None,
                )
            } else if is_mla {
                is_heterogeneous = true;
                let wq_a = bind_qmat(&format!("{}attn_q_a.weight", p)).ok();
                let q_a_norm = read_f1(&format!("{}attn_q_a_norm.weight", p)).ok();
                let wq_b = bind_qmat(&format!("{}attn_q_b.weight", p))
                    .or_else(|_| bind_qmat(&format!("{}attn_q.weight", p)))?;
                let wkv_a = bind_qmat(&format!("{}attn_kv_a_mqa.weight", p))?;
                let kv_a_norm = read_f1(&format!("{}attn_kv_a_norm.weight", p)).ok();
                let wkv_b = if has_mla_kv_b_fused {
                    Some(bind_qmat(&format!("{}attn_kv_b.weight", p))?)
                } else {
                    None
                };
                let (wk_b, wk_b_transposed, wv_b) = if wkv_b.is_none() {
                    let kb_name = format!("{}attn_k_b.weight", p);
                    let vb_name = format!("{}attn_v_b.weight", p);
                    let mut kb = bind_qmat(&kb_name)?;
                    let mut vb = bind_qmat(&vb_name)?;
                    let kb_td = &tmap[&kb_name];
                    let vb_td = &tmap[&vb_name];
                    if kb_td.nd == 3 {
                        kb.rows = kb_td.dims[1].saturating_mul(kb_td.dims[2]);
                    }
                    if vb_td.nd == 3 {
                        vb.rows = vb_td.dims[1].saturating_mul(vb_td.dims[2]);
                    }
                    let kb_t = kb_td.nd == 3 && kb.cols != kv_lora_rank_meta && kb_td.dims[1] == kv_lora_rank_meta;
                    (Some(kb), kb_t, Some(vb))
                } else {
                    (None, false, None)
                };
                let wo_m = bind_qmat(&format!("{}attn_output.weight", p))?;
                b_wo = read_f1(&format!("{}attn_output.bias", p)).ok().filter(|v| v.len() >= dim);
                let qk_rope_dim = if l_no_rope { 0 } else { qk_rope_dim_meta };
                let kv_lora_rank = if kv_lora_rank_meta > 0 {
                    kv_lora_rank_meta
                } else {
                    wkv_a.rows.saturating_sub(qk_rope_dim).max(1)
                };
                let qk_total_head = (wq_b.rows / l_heads.max(1)).max(qk_rope_dim);
                let qk_nope_dim = qk_total_head.saturating_sub(qk_rope_dim);
                let v_head_dim = (wo_m.cols / l_heads.max(1)).max(1);
                let wk_b_transposed = wk_b_transposed
                    || wk_b.as_ref().map_or(false, |kb| kb.cols == qk_nope_dim && kb.cols != kv_lora_rank && kb.rows >= l_heads * kv_lora_rank);
                let kv_b_valid = if let Some(ref fb) = wkv_b {
                    fb.cols == kv_lora_rank && fb.rows >= l_heads * (qk_nope_dim + v_head_dim)
                } else if let (Some(ref kb), Some(ref vb)) = (&wk_b, &wv_b) {
                    let kb_ok = if wk_b_transposed {
                        kb.cols == qk_nope_dim && kb.rows >= l_heads * kv_lora_rank
                    } else {
                        kb.cols == kv_lora_rank && kb.rows >= l_heads * qk_nope_dim
                    };
                    kb_ok && vb.cols == kv_lora_rank && vb.rows >= l_heads * v_head_dim
                } else {
                    false
                };
                if wkv_a.rows < kv_lora_rank + qk_rope_dim
                    || !kv_b_valid
                    || wq_b.rows != l_heads * qk_total_head
                    || wo_m.rows != dim
                {
                    return Err(format!("Invalid MLA tensor dimensions on {}", p));
                }
                l_hd = qk_total_head.max(v_head_dim);
                l_kv_heads = l_heads;
                l_kv_dim = l_kv_heads * l_hd;
                l_rope_dim = qk_rope_dim;
                hd = hd.max(l_hd);
                kv_heads = kv_heads.max(l_kv_heads);
                kv_dim = kv_dim.max(l_kv_dim);
                (
                    AttnProj::Mla(Box::new(MlaAttnLayer {
                        wq_a,
                        q_a_norm,
                        wq_b,
                        wkv_a,
                        kv_a_norm,
                        wkv_b,
                        wk_b,
                        wk_b_transposed,
                        wv_b,
                        wo: wo_m,
                        heads: l_heads,
                        qk_nope_dim,
                        qk_rope_dim,
                        v_head_dim,
                        kv_lora_rank,
                        eps,
                    })),
                    None,
                    Some(wo_m),
                    None,
                    None,
                )
            } else if has_attn {
                let attn_proj = if has_qkv {
                    let wqkv = bind_qmat(&format!("{}attn_qkv.weight", p))?;
                    if l_hd == 0 {
                        let tot = wqkv.rows;
                        let denom = l_heads + 2 * l_kv_heads;
                        if denom == 0 || tot < denom || tot % denom != 0 {
                            return Err(format!("Invalid fused QKV rows {} for H={}/KV={}", tot, l_heads, l_kv_heads));
                        }
                        l_hd = tot / denom;
                    }
                    l_kv_dim = l_kv_heads * l_hd;
                    if hd == 0 {
                        hd = l_hd;
                        kv_dim = kv_heads * hd;
                    } else if l_hd != hd || l_kv_heads != kv_heads || l_heads != heads {
                        is_heterogeneous = true;
                        hd = hd.max(l_hd);
                        kv_heads = kv_heads.max(l_kv_heads);
                        kv_dim = kv_dim.max(l_kv_dim);
                    }
                    if !l_no_rope && (l_rope_dim == 0 || l_rope_dim > l_hd) {
                        l_rope_dim = l_hd;
                    }
                    if wqkv.cols != dim {
                        return Err(format!("{}attn_qkv.weight cols {} != dim {}", p, wqkv.cols, dim));
                    }
                    if wqkv.rows != (l_heads + 2 * l_kv_heads) * l_hd {
                        return Err(format!("{}attn_qkv.weight rows {} mismatches (H+2KV)*hd", p, wqkv.rows));
                    }
                    let bqkv = read_f1(&format!("{}attn_qkv.bias", p))
                        .ok()
                        .filter(|v| v.len() >= wqkv.rows);
                    AttnProj::Fused { wqkv, bqkv }
                } else {
                    let is_shared_kv_layer =
                        shared_kv_layers > 0 && l >= layers.saturating_sub(shared_kv_layers);
                    let wq = bind_qmat(&format!("{}attn_q.weight", p))?;
                    let wk_opt = if is_shared_kv_layer {
                        None
                    } else {
                        bind_qmat(&format!("{}attn_k.weight", p)).ok()
                    };
                    let wv_opt = if is_shared_kv_layer {
                        None
                    } else {
                        bind_qmat(&format!("{}attn_v.weight", p)).ok()
                    };
                    let wo_cols_peek = tmap
                        .get(&format!("{}attn_output.weight", p))
                        .map(|td| td.dims[0])
                        .unwrap_or(0);
                    if wo_cols_peek > 0
                        && wq.rows == 2 * wo_cols_peek
                        && wo_cols_peek >= l_heads
                        && wo_cols_peek % l_heads == 0
                    {
                        // Interleaved [Q_h, Gate_h] projection (Qwen 3.5 / Qwen 4 / general)
                        q_gate_interleaved = true;
                        is_heterogeneous = true;
                        l_hd = wo_cols_peek / l_heads;
                    } else {
                        if wq.rows < l_heads || wq.rows % l_heads != 0 {
                            return Err(format!("Invalid attn_q rows {} for heads {}", wq.rows, l_heads));
                        }
                        l_hd = wq.rows / l_heads;
                    }
                    if let Some(ref wk) = wk_opt {
                        if wk.rows % l_hd == 0 && wk.rows / l_hd > 0 {
                            l_kv_heads = wk.rows / l_hd;
                        }
                        l_kv_dim = wk.rows;
                    } else {
                        l_kv_dim = l_kv_heads * l_hd;
                    }
                    if hd == 0 {
                        hd = l_hd;
                        kv_dim = kv_heads * hd;
                    } else if l_hd != hd || l_kv_heads != kv_heads || l_heads != heads {
                        is_heterogeneous = true;
                        hd = hd.max(l_hd);
                        kv_heads = kv_heads.max(l_kv_heads);
                        kv_dim = kv_dim.max(l_kv_dim);
                    }
                    if !l_no_rope && (l_rope_dim == 0 || l_rope_dim > l_hd) {
                        l_rope_dim = l_hd;
                    }
                    if wq.cols != dim {
                        return Err(format!("Invalid attn_q cols on {}", p));
                    }
                    let wk = if let Some(wk) = wk_opt {
                        if wk.cols != dim || wk.rows != l_kv_dim {
                            return Err(format!("Invalid attn_k shape on {}", p));
                        }
                        wk
                    } else if shared_kv_layers > 0 && l >= layers.saturating_sub(shared_kv_layers) {
                        for prev in (0..l).rev() {
                            let pb: &Layer = &blks[prev];
                            if pb.shared_kv_src.is_none() && pb.is_swa == is_swa && pb.l_hd == l_hd {
                                shared_kv_src = Some(prev);
                                l_kv_heads = pb.l_kv_heads;
                                l_kv_dim = pb.l_kv_dim;
                                is_heterogeneous = true;
                                break;
                            }
                        }
                        if shared_kv_src.is_none() {
                            return Err(format!("missing {}attn_k.weight and no matching shared KV source", p));
                        }
                        wq // dummy placeholder, never executed when shared_kv_src.is_some()
                    } else {
                        return Err(format!("missing {}attn_k.weight", p));
                    };
                    if let Some(ref wv) = wv_opt {
                        if wv.cols != dim || wv.rows != l_kv_dim {
                            return Err(format!("Invalid attn_v shape on {}", p));
                        }
                    } else if shared_kv_src.is_none() {
                        // Structural K=V tying (Gemma-4 & any future tied-KV model): V inherits K automatically!
                        is_heterogeneous = true;
                    }
                    let bq = read_f1(&format!("{}attn_q.bias", p)).ok().filter(|v| v.len() >= wq.rows);
                    let bk = if shared_kv_src.is_some() {
                        None
                    } else {
                        read_f1(&format!("{}attn_k.bias", p)).ok().filter(|v| v.len() >= wk.rows)
                    };
                    let bv = wv_opt
                        .as_ref()
                        .and_then(|wv| read_f1(&format!("{}attn_v.bias", p)).ok().filter(|v| v.len() >= wv.rows));
                    AttnProj::Split { wq, wk, wv: wv_opt, bq, bk, bv }
                };
                if l_hd == 0 || l_kv_dim == 0 || l_heads % l_kv_heads != 0 {
                    return Err(format!("Invalid attention geometry on {} (H={} KV={} hd={})", p, l_heads, l_kv_heads, l_hd));
                }
                let ag = if tmap.contains_key(&format!("{}attn_gate.weight", p)) {
                    let m_ag = bind_qmat(&format!("{}attn_gate.weight", p))?;
                    if m_ag.rows != l_heads * l_hd || m_ag.cols != dim {
                        return Err(format!(
                            "{}attn_gate.weight shape [{}x{}] != [{}x{}]",
                            p, m_ag.rows, m_ag.cols, l_heads * l_hd, dim
                        ));
                    }
                    Some(m_ag)
                } else {
                    None
                };
                let wo_m = bind_qmat(&format!("{}attn_output.weight", p))?;
                if wo_m.cols != l_heads * l_hd || wo_m.rows != dim {
                    return Err(format!(
                        "{}attn_output.weight shape [{}x{}] != [{}x{}]",
                        p, wo_m.rows, wo_m.cols, dim, l_heads * l_hd
                    ));
                }
                b_wo = read_f1(&format!("{}attn_output.bias", p)).ok().filter(|v| v.len() >= dim);
                let qn_v = read_f1(&format!("{}attn_q_norm.weight", p)).ok().filter(|v| v.len() >= l_hd);
                qn_b = read_f1(&format!("{}attn_q_norm.bias", p)).ok().filter(|v| v.len() >= l_hd);
                let kn_v = read_f1(&format!("{}attn_k_norm.weight", p)).ok().filter(|v| v.len() >= l_hd);
                kn_b = read_f1(&format!("{}attn_k_norm.bias", p)).ok().filter(|v| v.len() >= l_hd);
                vn = read_f1(&format!("{}attn_v_norm.weight", p)).ok().filter(|v| v.len() >= l_hd);
                (attn_proj, ag, Some(wo_m), qn_v, kn_v)
            } else {
                (AttnProj::None, None, None, None, None)
            };

            let has_ffn_norm = tmap.contains_key(&format!("{}ffn_norm.weight", p));
            let has_post_attn_norm_t = tmap.contains_key(&format!("{}post_attention_norm.weight", p));
            let is_parallel_block = has_attn
                && has_ffn
                && parallel_residual_meta.unwrap_or(!has_ffn_norm && !has_post_attn_norm_t);
            // Decouple post_attn_norm from has_ffn_norm: on attention-only layers or standard pre-FFN layers load it cleanly;
            // only treat post_attention_norm as pre-FFN norm when has_ffn && !has_ffn_norm && !is_parallel_block.
            let post_attn_norm = if has_attn && has_post_attn_norm_t && (has_ffn_norm || !has_ffn || is_parallel_block) {
                read_f1(&format!("{}post_attention_norm.weight", p))
                    .ok()
                    .filter(|v| v.len() >= dim)
            } else {
                None
            };
            let post_attn_norm_b = if post_attn_norm.is_some() {
                read_f1(&format!("{}post_attention_norm.bias", p)).ok().filter(|v| v.len() >= dim)
            } else {
                None
            };
            let (n2, n2_b) = if has_ffn {
                let (v, vb) = if has_ffn_norm {
                    (
                        read_f1(&format!("{}ffn_norm.weight", p))?,
                        read_f1(&format!("{}ffn_norm.bias", p)).ok().filter(|v| v.len() >= dim),
                    )
                } else if has_post_attn_norm_t && !is_parallel_block {
                    (
                        read_f1(&format!("{}post_attention_norm.weight", p))?,
                        read_f1(&format!("{}post_attention_norm.bias", p)).ok().filter(|v| v.len() >= dim),
                    )
                } else {
                    (
                        read_f1(&format!("{}attn_norm.weight", p))?,
                        read_f1(&format!("{}attn_norm.bias", p)).ok().filter(|v| v.len() >= dim),
                    )
                };
                if v.len() < dim {
                    return Err(format!("{}ffn_norm.weight length < dim", p));
                }
                (Some(v), vb)
            } else {
                (None, None)
            };

            let load_dense_ffn = |ff_acc: &mut usize| -> Result<FfnKind, String> {
                let wd = bind_qmat(&format!("{}ffn_down.weight", p))?;
                let bd = read_f1(&format!("{}ffn_down.bias", p)).ok().filter(|v| v.len() >= dim);
                if tmap.contains_key(&format!("{}ffn_gate_up.weight", p)) && !tmap.contains_key(&format!("{}ffn_up.weight", p)) {
                    let wgu = bind_qmat(&format!("{}ffn_gate_up.weight", p))?;
                    if wgu.cols != dim || wd.rows != dim || wgu.rows != 2 * wd.cols {
                        return Err(format!("{}ffn_gate_up/down shape mismatch", p));
                    }
                    let bgu = read_f1(&format!("{}ffn_gate_up.bias", p)).ok().filter(|v| v.len() >= wgu.rows);
                    *ff_acc = (*ff_acc).max(wd.cols);
                    return Ok(FfnKind::DenseFused { wgu, wd, bgu, bd });
                }
                let wu = bind_qmat(&format!("{}ffn_up.weight", p))?;
                if wu.cols != dim || wd.rows != dim {
                    return Err(format!("{}ffn_up/down shape mismatch against dim {}", p, dim));
                }
                let bu = read_f1(&format!("{}ffn_up.bias", p)).ok().filter(|v| v.len() >= wu.rows);
                if tmap.contains_key(&format!("{}ffn_gate.weight", p)) {
                    let wg = bind_qmat(&format!("{}ffn_gate.weight", p))?;
                    if wg.cols != dim || wg.rows != wu.rows || wd.cols != wg.rows {
                        return Err(format!(
                            "{}ffn_gate/up/down shape mismatch ([{}x{}], [{}x{}], [{}x{}])",
                            p, wg.rows, wg.cols, wu.rows, wu.cols, wd.rows, wd.cols
                        ));
                    }
                    let bg = read_f1(&format!("{}ffn_gate.bias", p)).ok().filter(|v| v.len() >= wg.rows);
                    *ff_acc = (*ff_acc).max(wg.rows);
                    Ok(FfnKind::Dense { wg, wu, wd, bg, bu, bd })
                } else if wu.rows == wd.cols {
                    *ff_acc = (*ff_acc).max(wu.rows);
                    Ok(FfnKind::DenseNoGate { wu, wd, bu, bd })
                } else if wu.rows == 2 * wd.cols && !is_nemotron_h {
                    *ff_acc = (*ff_acc).max(wd.cols);
                    Ok(FfnKind::DenseFused { wgu: wu, wd, bgu: bu, bd })
                } else {
                    Err(format!(
                        "{}ffn_up rows {} != ffn_down cols {} (or 2x fused)",
                        p, wu.rows, wd.cols
                    ))
                }
            };

            let mut dual_dense: Option<Box<DualDenseFfn>> = None;
            let ffn = if has_moe {
                is_moe = true;
                let router = bind_qmat(&format!("{}ffn_gate_inp.weight", p))?;
                let n_exp = router.rows;
                if n_exp == 0 || router.cols != dim {
                    return Err(format!(
                        "MoE router shape [{}x{}] mismatches dim={}",
                        router.rows, router.cols, dim
                    ));
                }
                let router_b = read_f1(&format!("{}ffn_gate_inp.bias", p))
                    .ok()
                    .filter(|v| v.len() >= n_exp);
                let exp_probs_b = read_f1(&format!("{}exp_probs_b.bias", p))
                    .ok()
                    .filter(|v| v.len() >= n_exp);
                let down_td = tmap
                    .get(&format!("{}ffn_down_exps.weight", p))
                    .ok_or_else(|| format!("missing {}ffn_down_exps.weight", p))?;
                let down_exps = bind_qmat(&format!("{}ffn_down_exps.weight", p))?;
                let exp_ff = down_td.dims[0];
                let exp_down_stride = down_exps.nbytes / n_exp;
                let down_row_b = simd_q8::row_byte_size(down_exps.dtype, exp_ff)
                    .ok_or_else(|| format!("invalid {}ffn_down_exps row width {}", p, exp_ff))?;
                if exp_ff == 0 || dim.checked_mul(down_row_b).map_or(true, |need| exp_down_stride < need) {
                    return Err(format!("MoE {}ffn_down_exps stride too small", p));
                }

                let (gate_exps, up_exps, gate_up_exps, exp_gate_stride, exp_up_stride, exp_gu_stride) =
                    if tmap.contains_key(&format!("{}ffn_gate_up_exps.weight", p)) {
                        let gu = bind_qmat(&format!("{}ffn_gate_up_exps.weight", p))?;
                        let st = gu.nbytes / n_exp;
                        let gu_rb = simd_q8::row_byte_size(gu.dtype, dim)
                            .ok_or_else(|| format!("invalid {}ffn_gate_up_exps row width", p))?;
                        if (2 * exp_ff).checked_mul(gu_rb).map_or(true, |need| st < need) {
                            return Err(format!("MoE {}ffn_gate_up_exps stride too small", p));
                        }
                        (None, None, Some(gu), 0, 0, st)
                    } else if tmap.contains_key(&format!("{}ffn_gate_exps.weight", p)) {
                        let ge = bind_qmat(&format!("{}ffn_gate_exps.weight", p))?;
                        let ue = bind_qmat(&format!("{}ffn_up_exps.weight", p))?;
                        let sg = ge.nbytes / n_exp;
                        let su = ue.nbytes / n_exp;
                        let g_rb = simd_q8::row_byte_size(ge.dtype, dim)
                            .ok_or_else(|| format!("invalid {}ffn_gate_exps row width", p))?;
                        let u_rb = simd_q8::row_byte_size(ue.dtype, dim)
                            .ok_or_else(|| format!("invalid {}ffn_up_exps row width", p))?;
                        if exp_ff.checked_mul(g_rb).map_or(true, |need| sg < need)
                            || exp_ff.checked_mul(u_rb).map_or(true, |need| su < need)
                        {
                            return Err(format!("MoE {}ffn_gate/up_exps stride too small", p));
                        }
                        (Some(ge), Some(ue), None, sg, su, 0)
                    } else {
                        // Gate-less MoE (e.g. Nemotron-H ReLU^2 MoE: up_exps + down_exps only)
                        let ue = bind_qmat(&format!("{}ffn_up_exps.weight", p))?;
                        let su = ue.nbytes / n_exp;
                        let u_rb = simd_q8::row_byte_size(ue.dtype, dim)
                            .ok_or_else(|| format!("invalid {}ffn_up_exps row width", p))?;
                        if exp_ff.checked_mul(u_rb).map_or(true, |need| su < need) {
                            return Err(format!("MoE {}ffn_up_exps stride too small", p));
                        }
                        (None, Some(ue), None, 0, su, 0)
                    };
                let sh_g = bind_qmat(&format!("{}ffn_gate_shexp.weight", p)).ok();
                let sh_u = bind_qmat(&format!("{}ffn_up_shexp.weight", p)).ok();
                let sh_d = bind_qmat(&format!("{}ffn_down_shexp.weight", p)).ok();
                let sh_gate_inp = bind_qmat(&format!("{}ffn_gate_inp_shexp.weight", p))
                    .ok()
                    .filter(|m| m.rows == 1 && m.cols == dim);
                if let (Some(su), Some(sd)) = (sh_u, sh_d) {
                    if su.cols != dim || sd.rows != dim || su.rows != sd.cols {
                        return Err(format!("MoE {}shared expert shape mismatch", p));
                    }
                    if let Some(sg) = sh_g {
                        if sg.rows != su.rows || sg.cols != dim {
                            return Err(format!("MoE {}ffn_gate_shexp shape mismatch", p));
                        }
                    }
                }
                let sh_ff = sh_g.or(sh_u).map(|m| m.rows).unwrap_or(0);
                ff = ff.max(exp_ff).max(sh_ff);
                // Dual-Branch MoE + Parallel Dense FFN in same block (e.g. Gemma-4 26B-A4B)
                if has_dense_ffn {
                    let df = load_dense_ffn(&mut ff)?;
                    let pre_n = read_f1(&format!("{}ffn_norm_1.weight", p))
                        .ok()
                        .filter(|v| v.len() >= dim);
                    let pre_nb = read_f1(&format!("{}ffn_norm_1.bias", p))
                        .ok()
                        .filter(|v| v.len() >= dim);
                    let post_n = read_f1(&format!("{}post_ffw_norm_1.weight", p))
                        .or_else(|_| read_f1(&format!("{}ffn_post_norm_1.weight", p)))
                        .ok()
                        .filter(|v| v.len() >= dim);
                    let post_nb = read_f1(&format!("{}post_ffw_norm_1.bias", p))
                        .ok()
                        .filter(|v| v.len() >= dim);
                    dual_dense = Some(Box::new(DualDenseFfn {
                        pre_norm: pre_n,
                        pre_norm_b: pre_nb,
                        ffn: df,
                        post_norm: post_n,
                        post_norm_b: post_nb,
                    }));
                    is_heterogeneous = true;
                }
                let use_sigmoid = if expert_gating_func > 0 {
                    expert_gating_func == 2
                } else {
                    is_minicpm5 || is_nemotron_h || exp_probs_b.is_some()
                };
                FfnKind::Moe {
                    router,
                    router_b,
                    exp_probs_b,
                    gate_exps,
                    up_exps,
                    gate_up_exps,
                    down_exps,
                    exp_gate_stride,
                    exp_up_stride,
                    exp_gu_stride,
                    exp_down_stride,
                    exp_ff,
                    n_exp,
                    top_k: expert_used.min(n_exp),
                    norm_weights: norm_weights_default,
                    use_sigmoid,
                    gating_func: expert_gating_func.min(255) as u8,
                    exp_scale: expert_weights_scale,
                    sh_g,
                    sh_u,
                    sh_d,
                    sh_gate_inp,
                }
            } else if has_dense_ffn {
                load_dense_ffn(&mut ff)?
            } else if has_attn {
                FfnKind::None
            } else {
                return Err(format!("Layer {} has neither Attention nor FFN tensors", l));
            };

            let post_ffn_norm = if has_ffn {
                let p_primary = if dual_dense.is_some() {
                    read_f1(&format!("{}post_ffw_norm_2.weight", p))
                        .or_else(|_| read_f1(&format!("{}ffn_post_norm_2.weight", p)))
                        .or_else(|_| read_f1(&format!("{}post_ffw_norm.weight", p)))
                        .or_else(|_| read_f1(&format!("{}post_ffn_norm.weight", p)))
                } else {
                    read_f1(&format!("{}post_ffw_norm.weight", p))
                        .or_else(|_| read_f1(&format!("{}post_ffn_norm.weight", p)))
                };
                p_primary.ok().filter(|v| v.len() >= dim)
            } else {
                None
            };
            let post_ffn_norm_b = if post_ffn_norm.is_some() {
                read_f1(&format!("{}post_ffw_norm.bias", p))
                    .or_else(|_| read_f1(&format!("{}post_ffn_norm.bias", p)))
                    .ok()
                    .filter(|v| v.len() >= dim)
            } else {
                None
            };
            let layer_out_scale_raw = read_f1(&format!("{}layer_output_scale.weight", p))
                .or_else(|_| read_f1(&format!("{}layer_output_scale", p)))
                .ok();
            let (layer_out_scale, layer_out_scale_vec) = match layer_out_scale_raw {
                Some(ref v) if v.len() >= dim => (1.0f32, Some(v[..dim].to_vec())),
                Some(ref v) => (
                    v.first().copied().filter(|x| x.is_finite() && *x != 0.0).unwrap_or(1.0),
                    None,
                ),
                None => (1.0f32, None),
            };
            let ple_layer = if let Some(ref pg) = ple_global {
                if tmap.contains_key(&format!("{}inp_gate.weight", p))
                    && tmap.contains_key(&format!("{}proj.weight", p))
                {
                    let inp_gate = bind_qmat(&format!("{}inp_gate.weight", p))?;
                    let proj = bind_qmat(&format!("{}proj.weight", p))?;
                    if inp_gate.cols == dim
                        && inp_gate.rows == pg.ple_dim
                        && proj.cols == pg.ple_dim
                        && proj.rows == dim
                    {
                        Some(Gemma4PleLayer {
                            inp_gate,
                            proj,
                            post_norm: read_f1(&format!("{}post_norm.weight", p))
                                .ok()
                                .filter(|v| v.len() >= dim),
                        })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            if is_swa
                || layer_out_scale != 1.0
                || layer_out_scale_vec.is_some()
                || ple_layer.is_some()
                || v_norm
                || vn.is_some()
                || attn_softcap > 0.0
                || is_parallel_block
                || l_no_rope
                || l_heads != heads
                || n1_b.is_some()
                || n2_b.is_some()
                || b_wo.is_some()
                || qn_b.is_some()
                || kn_b.is_some()
                || post_attn_norm_b.is_some()
                || post_ffn_norm_b.is_some()
            {
                is_heterogeneous = true;
            }

            blks.push(Layer {
                n1,
                n1_b,
                attn,
                attn_gate,
                q_gate_interleaved,
                wo,
                b_wo,
                qn,
                qn_b,
                kn,
                kn_b,
                vn,
                post_attn_norm,
                post_attn_norm_b,
                n2,
                n2_b,
                ffn,
                post_ffn_norm,
                post_ffn_norm_b,
                dual_dense,
                is_parallel_block,
                l_heads,
                l_hd,
                l_kv_heads,
                l_kv_dim,
                l_rope_dim,
                l_no_rope,
                is_swa,
                swa_window,
                shared_kv_src,
                layer_out_scale,
                layer_out_scale_vec,
                ple_layer,
            });
        }
        // If no explicit activation metadata was set and ALL dense FFN layers are non-gated (`DenseNoGate`)
        // on an unknown architecture, default to GELU (classic 2-layer MLP) instead of SiLU!
        if act_meta.is_empty() && !is_nemotron_h && act == ActKind::Silu && !blks.is_empty() {
            let any_dense_nogate = blks.iter().any(|b| matches!(b.ffn, FfnKind::DenseNoGate { .. }));
            let any_gated = blks.iter().any(|b| matches!(b.ffn, FfnKind::Dense { .. } | FfnKind::DenseFused { .. }));
            if any_dense_nogate && !any_gated {
                act = ActKind::Gelu;
            }
        }
        } // end if !is_custom_arch
        if hd == 0 {
            hd = dim / heads.max(1);
            kv_dim = kv_heads * hd;
        }
        let _ = expert_count;

        // Budgeted parallel OS page fault-in ONLY when entire model comfortably fits in RAM (never faults 28-290 GB shards!)
        let (_tot_mb, avail_mb) = supervisor::system_ram_mb();
        mmap.warm_if_fits_ram((avail_mb as u64) * 1_048_576);

        // Tokenizer setup
        let mut compact_nb = 0usize;
        let mut compact_rank: HashMap<u64, usize> = HashMap::new();
        let mut compact_bytes: Vec<Vec<u8>> = Vec::new();
        let mut raw_merges: Vec<String> = Vec::new();

        let tokens = match meta.remove("tokenizer.ggml.tokens") {
            Some(MetaVal::StrArr(v)) => {
                if let Some(MetaVal::StrArr(mv)) = meta.remove("tokenizer.ggml.merges") {
                    raw_merges = mv;
                }
                v
            }
            _ => {
                if let Some(MetaVal::UIntArr(mv)) = meta.remove("tokenizer.ggml.merges") {
                    let specials: Vec<String> = match meta.remove("tokenizer.ggml.specials") {
                        Some(MetaVal::StrArr(sp)) if !sp.is_empty() => sp,
                        _ => vec![
                            "<|pad|>".into(),
                            "<|bos|>".into(),
                            "<|eos|>".into(),
                            "<|user|>".into(),
                            "<|assistant|>".into(),
                            "<|system|>".into(),
                            "<|tool|>".into(),
                            "<|result|>".into(),
                        ],
                    };
                    compact_nb = specials.len().max(16);
                    let mut toks = Vec::with_capacity(vocab);
                    for i in 0..compact_nb {
                        let s = specials.get(i).cloned().unwrap_or_else(|| format!("<|sp{}|>", i));
                        toks.push(s);
                        compact_bytes.push(Vec::new());
                    }
                    for b in 0..256u16 {
                        toks.push(format!("<0x{:02X}>", b));
                        compact_bytes.push(vec![b as u8]);
                    }
                    let pairs = mv.len() / 2;
                    for rank in 0..pairs {
                        let a = mv[rank * 2] as usize;
                        let b = mv[rank * 2 + 1] as usize;
                        compact_rank.insert(((a as u64) << 32) | (b as u64), rank);
                        let mut combined = compact_bytes.get(a).cloned().unwrap_or_default();
                        if let Some(bb) = compact_bytes.get(b) {
                            combined.extend_from_slice(bb);
                        }
                        toks.push(String::from_utf8_lossy(&combined).to_string());
                        compact_bytes.push(combined);
                    }
                    while toks.len() < vocab {
                        toks.push(format!("<t{}>", toks.len()));
                        compact_bytes.push(Vec::new());
                    }
                    toks
                } else {
                    (0..vocab).map(|i| format!("<t{}>", i)).collect()
                }
            }
        };
        let mut tok_to_id = HashMap::with_capacity(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            tok_to_id.insert(t.clone(), i);
        }
        let mut gpt2_rev: HashMap<char, u8> = HashMap::with_capacity(256);
        let mut bpe_byte_sym = [0u32; 256];
        let mut bpe_sym_to_tok: Vec<Option<usize>> = Vec::new();
        let mut bpe_pair_rank: HashMap<u64, (usize, u32)> = HashMap::new();
        let tok_model = match meta.get("tokenizer.ggml.model") {
            Some(MetaVal::Str(s)) => s.to_ascii_lowercase(),
            _ => String::new(),
        };
        let tok_pre = match meta.get("tokenizer.ggml.pre") {
            Some(MetaVal::Str(s)) => s.to_ascii_lowercase(),
            _ => String::new(),
        };
        let is_gpt2_bpe = tok_model == "gpt2";
        let is_gpt4o_pre = matches!(
            tok_pre.as_str(),
            "inkling2" | "gpt4o" | "minimax-m2" | "o200k" | "llama4" | "joyai-llm"
        );
        let ignore_merges = meta
            .get("tokenizer.ggml.ignore_merges")
            .and_then(|v| v.as_usize())
            .map_or(false, |v| v != 0)
            || matches!(
                tok_pre.as_str(),
                "inkling2"
                    | "gpt4o"
                    | "minimax-m2"
                    | "o200k"
                    | "llama3"
                    | "llama-v3"
                    | "llama-bpe"
                    | "llama4"
                    | "joyai-llm"
                    | "lfm2"
                    | "qwen4"
                    | "minicpm5"
                    | "tekken"
                    | "tekken-num3"
                    | "pixtral"
            );
        let num3_mode: u8 = if tok_pre == "tekken-num3" {
            2 // right-aligned 3-digit splits (e.g. 1234 -> "1", "234")
        } else if matches!(
            tok_pre.as_str(),
            "joyai-llm"
                | "deepseek-v3"
                | "deepseek-r1"
                | "qwen2"
                | "qwen3"
                | "qwen35"
                | "qwen4"
                | "gpt4o"
                | "o200k"
                | "llama3"
                | "llama-v3"
                | "llama-bpe"
                | "llama4"
                | "inkling2"
                | "minicpm5"
        ) {
            1 // left-aligned 1..=3 digit splits (e.g. 1234 -> "123", "4")
        } else {
            0 // 1-digit splits
        };
        let is_spm = tok_model == "llama" || tok_model == "t5" || tok_model == "gemma4";
        let add_space_prefix = meta
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_usize())
            .map(|v| v != 0)
            .unwrap_or(!is_gemma);
        let suppress_ids: Vec<usize> = match meta.get("tokenizer.ggml.suppress_tokens") {
            Some(MetaVal::UIntArr(arr)) => arr.iter().map(|&v| v as usize).filter(|&v| v < vocab).collect(),
            _ => Vec::new(),
        };
        {
            let mut tmp_ch = [0u8; 4];
            let mut sym_intern: HashMap<String, u32> = if is_gpt2_bpe {
                HashMap::with_capacity(256 + raw_merges.len())
            } else {
                HashMap::new()
            };
            for b in 0..256usize {
                let ch = compute_gpt2_byte_char(b as u8);
                gpt2_rev.insert(ch, b as u8);
                if is_gpt2_bpe {
                    let s = ch.encode_utf8(&mut tmp_ch);
                    let id = bpe_sym_to_tok.len() as u32;
                    bpe_byte_sym[b] = id;
                    bpe_sym_to_tok.push(tok_to_id.get(s).copied());
                    sym_intern.insert(s.to_string(), id);
                }
            }
            if is_gpt2_bpe && !raw_merges.is_empty() {
                bpe_pair_rank.reserve(raw_merges.len());
                let mut joined = String::with_capacity(64);
                let mut intern = |s: &str| -> u32 {
                    if let Some(&id) = sym_intern.get(s) {
                        id
                    } else {
                        let id = bpe_sym_to_tok.len() as u32;
                        bpe_sym_to_tok.push(tok_to_id.get(s).copied());
                        sym_intern.insert(s.to_string(), id);
                        id
                    }
                };
                for (rank, line) in raw_merges.iter().enumerate() {
                    if let Some((a, b)) = line.split_once(' ') {
                        let ia = intern(a);
                        let ib = intern(b);
                        joined.clear();
                        joined.push_str(a);
                        joined.push_str(b);
                        let im = intern(&joined);
                        bpe_pair_rank.entry(((ia as u64) << 32) | (ib as u64)).or_insert((rank, im));
                    }
                }
            }
        }
        let mut byte_fallback_ids = [None; 256];
        for b in 0..256usize {
            let hex = format!("<0x{:02X}>", b);
            byte_fallback_ids[b] = tok_to_id.get(&hex).copied();
        }
        let bos_id = meta.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_usize()).unwrap_or(1);
        let eos_id = meta.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_usize()).unwrap_or(2);
        let add_bos_token = meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_usize()).map(|v| v != 0);
        let chat_template = match meta.get("tokenizer.chat_template") {
            Some(MetaVal::Str(s)) => s.clone(),
            _ => String::new(),
        };

        // Build longest-first atomic special-token table from `tokenizer.ggml.token_type` (3=CONTROL, 4=USER_DEFINED)
        // excluding placeholder tokens (`unused`/`reserved`/`extra_id`) and whitespace-only USER_DEFINED tokens
        // so real chat/tool/reasoning tags (`<|im_start|>`, `<|eot_id|>`, `<|thought_begin|>`, etc.) are NEVER evicted!
        let mut special_tokens: Vec<(String, usize)> = Vec::new();
        if let Some(MetaVal::UIntArr(ttypes)) = meta.get("tokenizer.ggml.token_type") {
            for (tid, &tt) in ttypes.iter().enumerate() {
                if (tt == 3 || tt == 4) && tid < tokens.len() {
                    let s = &tokens[tid];
                    if s.len() >= 2 && s.len() <= 64 {
                        if tt == 4 && s.trim().is_empty() {
                            continue;
                        }
                        let sl = s.to_ascii_lowercase();
                        if sl.contains("unused") || sl.contains("reserved") || sl.contains("extra_id") || sl.contains("dummy") {
                            continue;
                        }
                        special_tokens.push((s.clone(), tid));
                    }
                }
            }
        }
        if special_tokens.is_empty() {
            for (tid, s) in tokens.iter().enumerate() {
                if s.len() >= 3
                    && s.len() <= 48
                    && ((s.starts_with("<|") && s.ends_with("|>"))
                        || (s.starts_with("<") && s.ends_with(">") && (s.contains("turn") || s.contains("think") || s == "<s>" || s == "</s>"))
                        || s == "[INST]"
                        || s == "[/INST]")
                {
                    let sl = s.to_ascii_lowercase();
                    if !sl.contains("unused") && !sl.contains("reserved") && !sl.contains("extra_id") {
                        special_tokens.push((s.clone(), tid));
                    }
                }
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));
        special_tokens.dedup_by(|a, b| a.0 == b.0);
        if special_tokens.len() > 512 {
            special_tokens.truncate(512);
        }
        let mut special_first_bytes = [0u64; 4];
        for (sp, _) in &special_tokens {
            if let Some(&b0) = sp.as_bytes().first() {
                special_first_bytes[(b0 >> 6) as usize] |= 1u64 << (b0 & 63);
            }
        }

        let mut stop_ids = vec![eos_id];
        for k in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eog_token_id"] {
            if let Some(id) = meta.get(k).and_then(|v| v.as_usize()) {
                if id < vocab && !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        for sp in [
            "<|im_end|>",
            "<|eot_id|>",
            "<|eot|>",
            "<end_of_turn>",
            "<turn|>",
            "<|end|>",
            "<|return|>",
            "<|content_model_end_sampling|>",
            "<|end_message|>",
            "<|endoftext|>",
            "<|end_of_text|>",
            "<|END_OF_TURN_TOKEN|>",
            "<｜end▁of▁sentence｜>",
            "</s>",
        ] {
            if let Some(&id) = tok_to_id.get(sp) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        // Table-baked f64 RoPE with metadata-first NeoX / Norm / NoPE detection + YaRN / Linear / Partial RoPE
        let rope_neox = if let Some(b) = rope_neox_meta {
            b
        } else if rope_type_meta.contains("neox") {
            true
        } else if rope_type_meta == "norm" || rope_type_meta == "llama" || rope_type_meta == "interleaved" {
            false
        } else if let Some(rt_int) = rope_type_int {
            rt_int == 2
        } else {
            // Modern default: split-half NeoX covers almost all post-2023 HF architectures (including Falcon);
            // explicitly preserve interleaved LLaMA-style RoPE for verified NORM families.
            let is_classic_interleaved = matches!(
                arch_l.as_str(),
                "llama"
                    | "llama4"
                    | "muse-glimmer"
                    | "mistral"
                    | "mistral3"
                    | "deepseek"
                    | "deepseek2"
                    | "deepseek4"
                    | "deepseek41"
                    | "granite"
                    | "granitemoe"
                    | "granitehybrid"
                    | "baichuan"
                    | "internlm"
                    | "internlm2"
                    | "command-r"
                    | "cohere2"
                    | "exaone"
                    | "minicpm"
                    | "minicpm3"
                    | "mixtral"
                    | "codellama"
                    | "solar"
                    | "yi"
                    | "openelm"
                    | "jamba"
                    | "olmo"
                    | "grok"
                    | "arctic"
                    | "dbrx"
                    | "chameleon"
                    | "mamba"
                    | "mamba2"
                    | "rwkv"
                    | "gpt2"
                    | "gptj"
                    | "bloom"
                    | "mpt"
                    | "opt"
                    | "bert"
            );
            !is_classic_interleaved
        };
        if global_no_rope {
            is_heterogeneous = true;
        }
        let first_global_l = blks.iter().position(|b| !b.is_swa).unwrap_or(0);
        let rope_freqs_w = read_f1("rope_freqs.weight")
            .or_else(|_| read_f1(&format!("blk.{}.rope_freqs.weight", first_global_l)))
            .or_else(|_| read_f1("blk.0.rope_freqs.weight"))
            .ok();
        let rope_dim = if rope_dim_meta > 0 && rope_dim_meta <= hd {
            rope_dim_meta
        } else {
            hd
        };
        let half = rope_dim / 2;
        let is_yarn = scaling_type.eq_ignore_ascii_case("yarn") && scale_factor > 1.0;

        let (mscale, corr_low, corr_high) = if is_yarn {
            let corr_dim = |beta: f64| -> f64 {
                (rope_dim as f64) * (orig_ctx / (beta * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * theta.ln())
            };
            let low = corr_dim(32.0).floor().max(0.0);
            let high = corr_dim(1.0).ceil().min((half.saturating_sub(1)) as f64);
            let ms = attn_factor * (1.0 + 0.1 * scale_factor.ln());
            (ms, low, high.max(low + 1e-6))
        } else {
            (1.0, 0.0, 1.0)
        };
        let yarn_mscale = mscale as f32;

        let mut cos = vec![0.0f32; ctx * half];
        let mut sin = vec![0.0f32; ctx * half];
        let mut inv_freqs = vec![0.0f64; half];
        for i in 0..half {
            let base_freq = match rope_freqs_w.as_ref().and_then(|v| v.get(i).copied()) {
                Some(v) if (v.is_infinite() && v > 0.0) || v == 0.0 => 0.0,
                Some(v) if v.is_finite() && v > 0.0 => {
                    (1.0f64 / theta.powf((2 * i) as f64 / (rope_dim as f64))) / (v as f64)
                }
                _ => 1.0f64 / theta.powf((2 * i) as f64 / (rope_dim as f64)),
            };
            inv_freqs[i] = if is_yarn {
                let ramp = (((i as f64) - corr_low) / (corr_high - corr_low)).clamp(0.0, 1.0);
                let interp = base_freq / scale_factor;
                interp * ramp + base_freq * (1.0 - ramp)
            } else if scaling_type.eq_ignore_ascii_case("linear") && scale_factor > 1.0 {
                base_freq / scale_factor
            } else {
                base_freq
            };
        }
        for p in 0..ctx {
            let pf = p as f64;
            for i in 0..half {
                let ang = pf * inv_freqs[i];
                cos[p * half + i] = ang.cos() as f32;
                sin[p * half + i] = ang.sin() as f32;
            }
        }

        let rope_dim_swa = if rope_dim_swa_meta > 0 {
            rope_dim_swa_meta
        } else if key_len_swa_meta > 0 {
            key_len_swa_meta
        } else if theta_swa > 0.0 {
            rope_dim
        } else {
            0
        };
        let (cos_swa, sin_swa, inv_freqs_swa) = if rope_dim_swa > 0 {
            let h_swa = rope_dim_swa / 2;
            let th_s = if theta_swa > 0.0 { theta_swa } else { theta };
            let mut cs = vec![0.0f32; ctx * h_swa];
            let mut ss = vec![0.0f32; ctx * h_swa];
            let mut inv_s = vec![0.0f64; h_swa];
            for i in 0..h_swa {
                inv_s[i] = 1.0f64 / th_s.powf((2 * i) as f64 / (rope_dim_swa as f64));
            }
            for p in 0..ctx {
                let pf = p as f64;
                for i in 0..h_swa {
                    let ang = pf * inv_s[i];
                    cs[p * h_swa + i] = ang.cos() as f32;
                    ss[p * h_swa + i] = ang.sin() as f32;
                }
            }
            (cs, ss, inv_s)
        } else {
            (Vec::new(), Vec::new(), Vec::new())
        };

        supervisor::log_info(
            "native",
            format!(
                "Loaded {} ({}, L={} D={} H={}/{} ctx={} shards={} mmap={:.1}MB{})",
                name,
                arch,
                layers,
                dim,
                heads,
                kv_heads,
                ctx,
                mmap.shard_count(),
                mmap.total_bytes() as f64 / 1_048_576.0,
                if is_moe { " MoE" } else { "" }
            ),
        );

        crate::gpu_probe::global_telemetry().set_model_info(&name, &arch, is_moe, ctx as u32);

        Ok(Self {
            name,
            arch,
            is_moe,
            is_qwen4exp,
            qwen4exp: qwen4exp_cfg,
            layers,
            dim,
            ff,
            heads,
            kv_heads,
            hd,
            kv_dim,
            rope_dim,
            vocab,
            ctx,
            eps,
            ln_eps,
            post_norm_eps,
            embd_norm,
            rope_neox,
            act,
            emb_scale,
            logit_scale,
            residual_scale,
            attn_temp_scale,
            logit_softcap,
            attn_softcap,
            attn_scale: attn_scale_override,
            yarn_mscale,
            v_norm,
            suppress_ids,
            has_recurrent,
            _is_heterogeneous: is_heterogeneous,
            rope_dim_swa,
            cos_swa,
            sin_swa,
            inv_freqs_swa,
            ple_global,
            hadamard,
            tensor_scales,
            bos_id,
            eos_id,
            stop_ids,
            add_bos_token,
            chat_template,
            special_tokens,
            special_first_bytes,
            tokens,
            tok_to_id,
            bpe_pair_rank,
            bpe_sym_to_tok,
            bpe_byte_sym,
            byte_fallback_ids,
            is_gpt2_bpe,
            is_gpt4o_pre,
            ignore_merges,
            num3_mode,
            is_spm,
            add_space_prefix,
            gpt2_rev,
            compact_nb,
            compact_rank,
            compact_bytes,
            mmap,
            emb,
            out_norm,
            out_norm_b,
            out_head,
            out_bias,
            blks,
            cos,
            sin,
            inv_freqs,
            cs_head_idx: std::sync::OnceLock::new(),
            sketch_head_idx: std::sync::OnceLock::new(),
            cuda_cache: std::sync::OnceLock::new(),
            cuda_ink_tag: std::sync::OnceLock::new(),
            inkling2: inkling2_opt,
            nemochonk: nemochonk_opt,
            deepseek41: deepseek41_opt,
            tok_bytes_flat: std::sync::OnceLock::new(),
        })
    }

    /// Lazily decoded flat byte arena for all `vocab` tokens (built once per model, zero per-request alloc).
    pub fn decoded_vocab_bytes(&self) -> (&[u8], &[(u32, u32)]) {
        let (arena, spans) = self.tok_bytes_flat.get_or_init(|| {
            let mut arena = Vec::with_capacity(self.vocab.saturating_mul(6));
            let mut spans = Vec::with_capacity(self.vocab);
            for id in 0..self.vocab {
                let start = arena.len() as u32;
                let b = self.decode_token_bytes(id);
                arena.extend_from_slice(&b);
                spans.push((start, b.len() as u32));
            }
            (arena, spans)
        });
        (arena.as_slice(), spans.as_slice())
    }

    /// Enable Zero-Crate Native NVIDIA CUDA PTX GPU Offload with VRAM-Budgeted Priority Pinning:
    /// Tier 1: LM-Head (`output.weight`) + Attention + Router + Dense FFN + Shared Experts (100% resident).
    /// Tier 2: Full MoE Expert Layers (`gate_exps`/`up_exps`/`down_exps` pinned together for fused GPU MoE burst).
    /// Models fitting within VRAM (e.g. MiniCPM5-15B-A2.5B 8.66 GB on RTX 4070 SUPER) run 100% GPU-resident;
    /// larger models (e.g. LLM-jp 32B-A3B 21.5 GB) run automatically in Hybrid GPU + Multi-Core AVX2 CPU mode!
    pub fn enable_cuda(&self, reserve_mb: usize) -> Result<String, String> {
        let opt = self.cuda_cache.get_or_init(|| {
            let rt = cuda_gpu::get_cuda()?;
            let mut cache = CudaModelCache::new(rt, reserve_mb);
            if cache.budget_bytes == 0 {
                return None;
            }
            if let Some(ref im) = self.inkling2 {
                let (gpu_phys, gpu_slots) = im.pin_cuda(&mut cache);
                if cache.map.is_empty() {
                    return None;
                }
                let _ = self.cuda_ink_tag.set(format!(
                    ", Inkling2 Loop-CUDA ({}/{} MoE phys, {}/{} slots GPU)",
                    gpu_phys, im.n_phys, gpu_slots, im.n_slots
                ));
                return Some(cache);
            }
            if let Some(ref nm) = self.nemochonk {
                let (gpu_moe, tot_moe) = nm.pin_cuda(&mut cache);
                if cache.map.is_empty() {
                    return None;
                }
                let _ = self.cuda_ink_tag.set(format!(
                    ", NemoChonk Hybrid-CUDA ({}/{} MoE layers GPU)",
                    gpu_moe, tot_moe
                ));
                return Some(cache);
            }
            if let Some(ref dm) = self.deepseek41 {
                let pinned = dm.pin_cuda(&mut cache);
                if pinned == 0 || cache.map.is_empty() {
                    return None;
                }
                let _ = self.cuda_ink_tag.set(format!(
                    ", DeepSeek-4.1 Tier-1 MLA+SharedExp CUDA ({} tensors GPU)",
                    pinned
                ));
                return Some(cache);
            }
            let pin = |c: &mut CudaModelCache, m: &QMat| -> bool {
                if !cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols) {
                    return false;
                }
                c.try_pin_key(m.cache_key(), m.slice_shards(&self.mmap))
            };
            fn collect_tier1_mats<'a>(b: &'a Layer, out: &mut Vec<&'a QMat>) {
                out.clear();
                match &b.attn {
                    AttnProj::None | AttnProj::Mla(_) => {}
                    AttnProj::Split { wq, wk, wv, .. } => {
                        out.push(wq);
                        if b.shared_kv_src.is_none() {
                            out.push(wk);
                            if let Some(wv) = wv {
                                out.push(wv);
                            }
                        }
                    }
                    AttnProj::Fused { wqkv, .. } => out.push(wqkv),
                    AttnProj::Mamba2(m2) => {
                        out.push(&m2.ssm_in);
                        out.push(&m2.ssm_out);
                    }
                    AttnProj::DeltaNet(dn) => {
                        out.push(&dn.wqkv);
                        if let Some(ref wg) = dn.wgate {
                            out.push(wg);
                        }
                        out.push(&dn.ssm_out);
                    }
                    AttnProj::ShortConv(sc) => {
                        out.push(&sc.in_proj);
                        out.push(&sc.out_proj);
                    }
                }
                if let Some(ref ag) = b.attn_gate {
                    out.push(ag);
                }
                if let Some(ref wo) = b.wo {
                    out.push(wo);
                }
                if let Some(ref pl) = b.ple_layer {
                    out.push(&pl.inp_gate);
                    out.push(&pl.proj);
                }
                match &b.ffn {
                    FfnKind::None => {}
                    FfnKind::Dense { wg, wu, wd, .. } => {
                        out.push(wg);
                        out.push(wu);
                        out.push(wd);
                    }
                    FfnKind::DenseFused { wgu, wd, .. } => {
                        out.push(wgu);
                        out.push(wd);
                    }
                    FfnKind::DenseNoGate { wu, wd, .. } => {
                        out.push(wu);
                        out.push(wd);
                    }
                    FfnKind::Moe {
                        router,
                        sh_g,
                        sh_u,
                        sh_d,
                        sh_gate_inp,
                        ..
                    } => {
                        out.push(router);
                        if let Some(m) = sh_g {
                            out.push(m);
                        }
                        if let Some(m) = sh_u {
                            out.push(m);
                        }
                        if let Some(m) = sh_d {
                            out.push(m);
                        }
                        if let Some(m) = sh_gate_inp {
                            out.push(m);
                        }
                    }
                }
            }

            // Windows WDDM `CudaModelCache::new` leaves >= 1280 MB free (512 MB reserved by CudaKvCache::alloc
            // -> ~640 MB free KV budget inside existing headroom!).
            #[cfg(windows)]
            let free_kv_headroom: usize = 640 * 1_048_576;
            #[cfg(not(windows))]
            let free_kv_headroom: usize = 0;

            // Tier 1: LM-Head + Attention / SSM / Router / Dense / Shared Experts / PLE.
            // For oversized dense models (`!self.is_moe && !self.has_recurrent`), pin contiguous full prefix
            // layers `0..split_layers` + `output.weight` and stop cleanly at the first layer exceeding budget
            // so Split-Resident CUDA executes `0..split_layers` + `Head` in VRAM and tail layers purely in AVX2!
            let head = self.out_head.as_ref().unwrap_or(&self.emb);
            let mut blk_mats: Vec<&QMat> = Vec::with_capacity(12);
            let mut dense_total_bytes = head.nbytes;
            if !self.is_moe && !self.has_recurrent {
                let mut seen_keys = std::collections::HashSet::with_capacity(self.layers * 10 + 4);
                seen_keys.insert(head.cache_key());
                for b in &self.blks {
                    collect_tier1_mats(b, &mut blk_mats);
                    for m in &blk_mats {
                        if seen_keys.insert(m.cache_key()) {
                            dense_total_bytes = dense_total_bytes.saturating_add(m.nbytes);
                        }
                    }
                }
            }
            let is_pure_dense = !self.is_moe && !self.has_recurrent;
            let is_oversized_dense = is_pure_dense && dense_total_bytes > cache.budget_bytes;
            let mut pinned_dense_prefix: Option<usize> = None;
            if is_pure_dense {
                let full_kvd_per_tok: usize = self
                    .blks
                    .iter()
                    .map(|b| {
                        if b.shared_kv_src.is_none()
                            && matches!(b.attn, AttnProj::Split { .. } | AttnProj::Fused { .. })
                        {
                            b.l_kv_heads.saturating_mul(b.l_hd)
                        } else {
                            0
                        }
                    })
                    .sum();
                let split_kv_target = full_kvd_per_tok
                    .saturating_mul(self.ctx.min(4096))
                    .saturating_mul(4)
                    .saturating_add(64 * 1_048_576);
                let split_kv_reserve = split_kv_target.saturating_sub(free_kv_headroom);
                let dense_pin_limit = cache.budget_bytes.saturating_sub(split_kv_reserve);
                let min_vram_floor = if dense_total_bytes > dense_pin_limit {
                    832 * 1_048_576
                } else {
                    576 * 1_048_576
                };
                if head.nbytes <= dense_pin_limit && pin(&mut cache, head) {
                    let mut prefix_cnt = 0usize;
                    let mut newly_pinned: Vec<(u64, usize)> = Vec::with_capacity(12);
                    for b in &self.blks {
                        collect_tier1_mats(b, &mut blk_mats);
                        if !blk_mats
                            .iter()
                            .all(|m| cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols))
                        {
                            break;
                        }
                        let mut need_b = 0usize;
                        let mut local_seen: Vec<u64> = Vec::with_capacity(blk_mats.len());
                        for m in &blk_mats {
                            let k = m.cache_key();
                            if !cache.map.contains_key(&k) && !local_seen.contains(&k) {
                                local_seen.push(k);
                                need_b = need_b.saturating_add(m.nbytes);
                            }
                        }
                        if cache.used_bytes.saturating_add(need_b) > dense_pin_limit
                            || need_b.saturating_add(min_vram_floor) > cache.rt.free_vram_bytes()
                        {
                            break;
                        }
                        newly_pinned.clear();
                        let mut all_ok = true;
                        for m in &blk_mats {
                            let k = m.cache_key();
                            if !cache.map.contains_key(&k) {
                                if pin(&mut cache, m) {
                                    newly_pinned.push((k, m.nbytes));
                                } else {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if !all_ok {
                            for (k, nb) in newly_pinned.drain(..) {
                                cache.unpin_key(k, nb);
                            }
                            break;
                        }
                        prefix_cnt += 1;
                    }
                    // Multi-GPU 1TB+ spill: if primary GPU 0 stopped at `prefix_cnt < self.blks.len()`,
                    // pin remaining tail layers `prefix_cnt..L` across secondary GPUs 1..K-1!
                    if !cache.peers.is_empty() && prefix_cnt < self.blks.len() {
                        for b in &self.blks[prefix_cnt..] {
                            collect_tier1_mats(b, &mut blk_mats);
                            if !blk_mats
                                .iter()
                                .all(|m| cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols))
                            {
                                continue;
                            }
                            let grp: Vec<(u64, &[u8])> = blk_mats
                                .iter()
                                .map(|m| (m.cache_key(), m.slice_shards(&self.mmap)))
                                .collect();
                            let _ = cache.try_pin_group_on_peer(&grp);
                        }
                    }
                    pinned_dense_prefix = Some(prefix_cnt);
                }
            } else {
                pin(&mut cache, head);
                for b in &self.blks {
                    collect_tier1_mats(b, &mut blk_mats);
                    let mut all_primary = true;
                    for m in &blk_mats {
                        if !pin(&mut cache, m) {
                            all_primary = false;
                        }
                    }
                    if !all_primary && !cache.peers.is_empty() {
                        let grp: Vec<(u64, &[u8])> = blk_mats
                            .iter()
                            .filter(|m| cuda_gpu::dtype_cols_gpu_supported(m.dtype, m.cols) && !cache.map.contains_key(&m.cache_key()))
                            .map(|m| (m.cache_key(), m.slice_shards(&self.mmap)))
                            .collect();
                        let _ = cache.try_pin_group_on_peer(&grp);
                    }
                }
            }

            // Compute GPU FP16 KV context budget using exact active GPU layers so `CudaKvCache::alloc_hetero` ALWAYS succeeds!
            let active_kv_layers = pinned_dense_prefix.unwrap_or(self.blks.len());
            let total_kvd_per_tok: usize = self
                .blks
                .iter()
                .take(active_kv_layers)
                .map(|b| {
                    if b.shared_kv_src.is_none()
                        && matches!(b.attn, AttnProj::Split { .. } | AttnProj::Fused { .. })
                    {
                        b.l_kv_heads.saturating_mul(b.l_hd)
                    } else {
                        0
                    }
                })
                .sum();
            let kv_bytes_for = |c: usize| -> usize {
                total_kvd_per_tok.saturating_mul(c).saturating_mul(4) // K + V in FP16
            };
            let mut moe_candidates: Vec<(usize, usize)> = Vec::new();
            let mut total_moe_bytes = 0usize;
            if self.act == ActKind::Silu && self.dim % 256 == 0 {
                for (li, b) in self.blks.iter().enumerate() {
                    if let FfnKind::Moe {
                        gate_exps: Some(ge),
                        up_exps: Some(ue),
                        down_exps,
                        exp_ff,
                        ..
                    } = &b.ffn
                    {
                        let down_align_ok = if matches!(down_exps.dtype, 6 | 8) {
                            *exp_ff % 32 == 0
                        } else {
                            *exp_ff % 256 == 0
                        };
                        let all_ok = down_align_ok
                            && ge.dtype == ue.dtype
                            && matches!(ge.dtype, 12 | 13 | 14)
                            && matches!(down_exps.dtype, 6 | 8 | 12 | 13 | 14)
                            && cuda_gpu::dtype_gpu_supported(ge.dtype)
                            && cuda_gpu::dtype_gpu_supported(down_exps.dtype);
                        if all_ok {
                            let need = ge
                                .nbytes
                                .saturating_add(ue.nbytes)
                                .saturating_add(down_exps.nbytes);
                            total_moe_bytes = total_moe_bytes.saturating_add(need);
                            moe_candidates.push((li, need));
                        }
                    }
                }
            } else if self.act == ActKind::Relu2 {
                for (li, b) in self.blks.iter().enumerate() {
                    if let FfnKind::Moe {
                        gate_exps: None,
                        up_exps: Some(ue),
                        down_exps,
                        ..
                    } = &b.ffn
                    {
                        if cuda_gpu::dtype_cols_gpu_supported(ue.dtype, ue.cols)
                            && cuda_gpu::dtype_cols_gpu_supported(down_exps.dtype, down_exps.cols)
                        {
                            let need = ue.nbytes.saturating_add(down_exps.nbytes);
                            total_moe_bytes = total_moe_bytes.saturating_add(need);
                            moe_candidates.push((li, need));
                        }
                    }
                }
            }
            let is_hybrid_moe =
                self.is_moe && cache.used_bytes.saturating_add(total_moe_bytes) > cache.budget_bytes;
            let mut gpu_kv_ctx = if is_hybrid_moe {
                // In hybrid MoE mode, pick the largest context (up to self.ctx) whose FP16 KV fits comfortably
                // without cannibalizing Tier-2 MoE VRAM!
                let cap_b = free_kv_headroom.max(576 * 1_048_576);
                let mut best = self.ctx.min(2048);
                for &cand in &[self.ctx, self.ctx.min(8192), self.ctx.min(4096), self.ctx.min(2048)] {
                    if cand >= 256 && kv_bytes_for(cand) <= cap_b {
                        best = cand;
                        break;
                    }
                }
                best
            } else if is_oversized_dense
                || pinned_dense_prefix.map_or(false, |cnt| cnt < self.blks.len())
            {
                let commit_kv_cap = cache
                    .rt
                    .avail_wddm_commit_bytes()
                    .map_or(usize::MAX, |ac| ac.saturating_sub(512 * 1_048_576));
                let phys_cap = cache
                    .rt
                    .free_vram_bytes()
                    .saturating_sub(576 * 1_048_576)
                    .min(commit_kv_cap);
                let mut best = 0usize;
                for &cand in &[
                    self.ctx.min(8192),
                    self.ctx.min(4096),
                    self.ctx.min(2048),
                    self.ctx.min(1024),
                    self.ctx.min(512),
                    256.min(self.ctx),
                ] {
                    if cand > 0 && kv_bytes_for(cand) <= phys_cap {
                        best = cand;
                        break;
                    }
                }
                best
            } else if kv_bytes_for(self.ctx) > cache.budget_bytes / 3 {
                self.ctx.min(8192)
            } else {
                self.ctx
            };
            let extra_kv_reserve = kv_bytes_for(gpu_kv_ctx).saturating_sub(free_kv_headroom);
            let tier2_limit = cache.budget_bytes.saturating_sub(extra_kv_reserve);

            // Tier 2:
            // - If ALL MoE layers fit in VRAM -> pin 100% full layers for 100% Zero-Sync GPU-Resident!
            // - If MoE exceeds VRAM (e.g. 20 GB 32B MoE on 12 GB GPU) -> allocate an Adaptive LFU Per-Expert
            //   VRAM Slot Pool across ALL layers so GPU + 14T AVX2 CPU execute SIMULTANEOUSLY within every layer!
            let mut expert_pools: HashMap<usize, (u64, u64, u64, usize)> = HashMap::new();
            let mut used_per_expert_pool = false;
            let want_lfu_pool = self.act == ActKind::Silu
                && !self.has_recurrent
                && std::env::var("NANO_MOE_MODE")
                    .map(|v| v != "layers")
                    .unwrap_or(false);
            if want_lfu_pool && is_hybrid_moe && !moe_candidates.is_empty() {
                let mut per_slot_sum = 0usize;
                let mut min_n_exp = usize::MAX;
                for &(li, _) in &moe_candidates {
                    if let FfnKind::Moe {
                        exp_gate_stride,
                        exp_up_stride,
                        exp_down_stride,
                        n_exp,
                        ..
                    } = &self.blks[li].ffn
                    {
                        per_slot_sum = per_slot_sum
                            .saturating_add(*exp_gate_stride)
                            .saturating_add(*exp_up_stride)
                            .saturating_add(*exp_down_stride);
                        min_n_exp = min_n_exp.min(*n_exp);
                    }
                }
                let pool_budget = tier2_limit
                    .saturating_sub(cache.used_bytes)
                    .saturating_sub(256 * 1_048_576);
                let slots_per_layer = if per_slot_sum > 0 && min_n_exp < usize::MAX {
                    (pool_budget / per_slot_sum).min(min_n_exp)
                } else {
                    0
                };
                if slots_per_layer >= 8 && slots_per_layer < min_n_exp {
                    for &(li, _) in &moe_candidates {
                        if let FfnKind::Moe {
                            gate_exps: Some(ge),
                            up_exps: Some(ue),
                            down_exps,
                            exp_gate_stride,
                            exp_up_stride,
                            exp_down_stride,
                            ..
                        } = &self.blks[li].ffn
                        {
                            let g_bytes = slots_per_layer * *exp_gate_stride;
                            let u_bytes = slots_per_layer * *exp_up_stride;
                            let d_bytes = slots_per_layer * *exp_down_stride;
                            let g_sl = ge.slice_shards(&self.mmap);
                            let u_sl = ue.slice_shards(&self.mmap);
                            let d_sl = down_exps.slice_shards(&self.mmap);
                            let pg = cache.try_alloc_pool(&g_sl[..g_bytes]);
                            let pu = pg.and_then(|_| cache.try_alloc_pool(&u_sl[..u_bytes]));
                            let pd = pu.and_then(|_| cache.try_alloc_pool(&d_sl[..d_bytes]));
                            if let (Some(dg), Some(du), Some(dd)) = (pg, pu, pd) {
                                expert_pools.insert(li, (dg, du, dd, slots_per_layer));
                            }
                        }
                    }
                    used_per_expert_pool = !expert_pools.is_empty();
                }
            }
            if !used_per_expert_pool {
                moe_candidates.sort_by_key(|&(li, need)| (need, li));
                for (li, need) in moe_candidates {
                    match &self.blks[li].ffn {
                        FfnKind::Moe {
                            gate_exps: Some(ge),
                            up_exps: Some(ue),
                            down_exps,
                            ..
                        } => {
                            let mut pinned_primary = false;
                            if cache.used_bytes.saturating_add(need) <= tier2_limit {
                                let ok_g = pin(&mut cache, ge);
                                let ok_u = ok_g && pin(&mut cache, ue);
                                let ok_d = ok_u && pin(&mut cache, down_exps);
                                if ok_d {
                                    pinned_primary = true;
                                } else {
                                    if ok_g {
                                        cache.unpin_key(ge.cache_key(), ge.nbytes);
                                    }
                                    if ok_u {
                                        cache.unpin_key(ue.cache_key(), ue.nbytes);
                                    }
                                }
                            }
                            if !pinned_primary && !cache.peers.is_empty() {
                                let _ = cache.try_pin_group_on_peer(&[
                                    (ge.cache_key(), ge.slice_shards(&self.mmap)),
                                    (ue.cache_key(), ue.slice_shards(&self.mmap)),
                                    (down_exps.cache_key(), down_exps.slice_shards(&self.mmap)),
                                ]);
                            }
                        }
                        FfnKind::Moe {
                            gate_exps: None,
                            up_exps: Some(ue),
                            down_exps,
                            ..
                        } => {
                            let mut pinned_primary = false;
                            if cache.used_bytes.saturating_add(need) <= tier2_limit {
                                let ok_u = pin(&mut cache, ue);
                                let ok_d = ok_u && pin(&mut cache, down_exps);
                                if ok_d {
                                    pinned_primary = true;
                                } else if ok_u {
                                    cache.unpin_key(ue.cache_key(), ue.nbytes);
                                }
                            }
                            if !pinned_primary && !cache.peers.is_empty() {
                                let _ = cache.try_pin_group_on_peer(&[
                                    (ue.cache_key(), ue.slice_shards(&self.mmap)),
                                    (down_exps.cache_key(), down_exps.slice_shards(&self.mmap)),
                                ]);
                            }
                        }
                        _ => {}
                    }
                }
            }
            if cache.total_pinned_tensors() == 0 {
                return None;
            }
            cache.flush_all_uploads();
            if total_kvd_per_tok > 0 && gpu_kv_ctx > 0 {
                let commit_kv_cap = cache
                    .rt
                    .avail_wddm_commit_bytes()
                    .map_or(usize::MAX, |ac| ac.saturating_sub(512 * 1_048_576));
                let phys_cap = cache
                    .rt
                    .free_vram_bytes()
                    .saturating_sub(560 * 1_048_576)
                    .min(commit_kv_cap);
                if kv_bytes_for(gpu_kv_ctx) > phys_cap {
                    let max_c = phys_cap / (total_kvd_per_tok.saturating_mul(4));
                    gpu_kv_ctx = if max_c >= 256.min(self.ctx) {
                        gpu_kv_ctx.min(max_c)
                    } else {
                        0
                    };
                }
            }
            if gpu_kv_ctx > 0 {
                self.try_build_cuda_resident(&mut cache, gpu_kv_ctx, &expert_pools);
            }
            Some(cache)
        });
        if let Some(c) = opt {
            let res_tag = match c.resident.as_ref() {
                Some(r) if r.cached_moe_layers > 0 => format!(
                    ", Hybrid Per-Expert LFU ({}L x {} exp/L GPU, kv_ctx={})",
                    r.cached_moe_layers,
                    r.cached_slots_per_layer,
                    r.gpu_kv_ctx
                ),
                Some(r) if r.cpu_moe_layers > 0 => format!(
                    ", Hybrid Zero-Sync ({}/{} MoE GPU, kv_ctx={})",
                    r.gpu_moe_layers,
                    r.gpu_moe_layers + r.cpu_moe_layers,
                    r.gpu_kv_ctx
                ),
                Some(r) if r.layers.len() < r.total_layers => format!(
                    ", Split-Resident ({}/{}L + Head GPU, kv_ctx={})",
                    r.layers.len(),
                    r.total_layers,
                    r.gpu_kv_ctx
                ),
                Some(r) => format!(", Zero-Sync GPU-Resident (kv_ctx={})", r.gpu_kv_ctx),
                None => self.cuda_ink_tag.get().cloned().unwrap_or_default(),
            };
            let n_gpus = c.active_gpu_count();
            let dev_label = if n_gpus > 1 {
                format!("{}x {}", n_gpus, c.rt.info.name)
            } else {
                c.rt.info.name.clone()
            };
            let msg = format!(
                "{} SM {}.{} ({:.1} MB pinned / {:.1} MB VRAM budget, {} tensors{})",
                dev_label,
                c.rt.info.sm_major,
                c.rt.info.sm_minor,
                c.total_used_bytes() as f64 / 1_048_576.0,
                c.total_budget_bytes() as f64 / 1_048_576.0,
                c.total_pinned_tensors(),
                res_tag
            );
            supervisor::log_info("cuda", format!("Enabled GPU offload: {}", msg));
            Ok(msg)
        } else {
            Err(cuda_gpu::get_cuda_result()
                .err()
                .unwrap_or_else(|| "CUDA unavailable".to_string()))
        }
    }

    pub fn cuda_status(&self) -> Option<(String, usize, usize)> {
        self.cuda_cache.get().and_then(|o| o.as_ref()).map(|c| {
            let n_gpus = c.active_gpu_count();
            let label = if n_gpus > 1 {
                format!("{}x {}", n_gpus, c.rt.info.name)
            } else {
                c.rt.info.name.clone()
            };
            (
                label,
                c.total_used_bytes() / 1_048_576,
                c.total_budget_bytes() / 1_048_576,
            )
        })
    }

    #[inline]
    pub(crate) fn cuda(&self) -> Option<&CudaModelCache> {
        self.cuda_cache.get().and_then(|o| o.as_ref())
    }

    /// Build a Zero-PCIe-Sync GPU-Resident (or Hybrid Per-Expert LFU / Zero-Sync for oversized MoE)
    /// model descriptor whenever ALL Attention + Router + Shared Expert + LM-Head tensors are pinned in VRAM.
    fn try_build_cuda_resident(
        &self,
        cache: &mut CudaModelCache,
        gpu_kv_ctx: usize,
        expert_pools: &HashMap<usize, (u64, u64, u64, usize)>,
    ) {
        if self.has_recurrent
            || self.inkling2.is_some()
            || self.nemochonk.is_some()
            || self.deepseek41.is_some()
            || self.hadamard.is_some()
            || !self.tensor_scales.is_empty()
            || self.out_norm_b.is_some()
            || self.out_bias.is_some()
            || self.act == ActKind::QuickGelu
            || (self.yarn_mscale - 1.0).abs() > 1e-6
            || (self.residual_scale - 1.0).abs() > 1e-6
            || self.attn_temp_scale > 0.0
            || self.ctx == 0
            || self.heads == 0
            || self.kv_heads == 0
            || self.hd == 0
            || self.hd > 512
            || self.rope_dim > self.hd
            || self.rope_dim % 2 != 0
            || self.heads > 128
            || self.kv_heads > 64
        {
            return;
        }
        let head = self.out_head.as_ref().unwrap_or(&self.emb);
        let Some(d_head) = cache.get_key(head.cache_key()) else { return; };

        let mut owned_aux: Vec<u64> = Vec::new();
        fn up_f32_fn(rt: &cuda_gpu::CudaRuntime, owned: &mut Vec<u64>, v: &[f32]) -> Option<u64> {
            let p = rt.upload_f32_slice(v).ok()?;
            owned.push(p);
            Some(p)
        }
        fn up_opt_fn(rt: &cuda_gpu::CudaRuntime, owned: &mut Vec<u64>, ov: &Option<Vec<f32>>) -> Option<u64> {
            match ov {
                Some(v) => up_f32_fn(rt, owned, v),
                None => Some(0),
            }
        }

        let (d_cos_swa, d_sin_swa) = if self.rope_dim_swa > 0 && !self.cos_swa.is_empty() {
            match (
                up_f32_fn(&cache.rt, &mut owned_aux, &self.cos_swa),
                up_f32_fn(&cache.rt, &mut owned_aux, &self.sin_swa),
            ) {
                (Some(dc), Some(ds)) => (dc, ds),
                _ => {
                    cache.rt.flush_uploads();
                    for p in owned_aux { cache.rt.free_dev_ptr(p); }
                    return;
                }
            }
        } else {
            (0, 0)
        };
        let model_ple_dim = self.ple_global.as_ref().map(|pg| pg.ple_dim).unwrap_or(0);

        let mut max_ff = self.ff;
        let mut max_exp_ff = 0usize;
        let mut max_sh_ff = 0usize;
        let mut max_top_k = 0usize;
        let mut max_n_exp = 0usize;
        let mut max_qd = self.heads * self.hd;
        let mut max_kvd = self.kv_heads * self.hd;
        let mut gpu_moe_layers = 0usize;
        let mut cpu_moe_layers = 0usize;
        let mut cached_moe_layers = 0usize;
        let mut cached_slots_per_layer = 0usize;
        let mut ec_state = if !expert_pools.is_empty() {
            Some(cuda_gpu::ExpertCacheState::new(self.layers))
        } else {
            None
        };
        let mut layers = Vec::with_capacity(self.layers);

        let allow_split_dense = !self.is_moe && self.ple_global.is_none() && !self.has_recurrent;
        let build_ok = (|| -> Option<()> {
            for (layer_idx, b) in self.blks.iter().enumerate() {
                if allow_split_dense && layer_idx >= 1 {
                    let attn_pinned = match (&b.n1, &b.wo) {
                        (Some(_), Some(ref wo)) => {
                            cache.get_key(wo.cache_key()).is_some()
                                && b.attn_gate
                                    .as_ref()
                                    .map_or(true, |ag| cache.get_key(ag.cache_key()).is_some())
                                && match &b.attn {
                                    AttnProj::Split { wq, wk, wv, .. } => {
                                        cache.get_key(wq.cache_key()).is_some()
                                            && (b.shared_kv_src.is_some()
                                                || (cache.get_key(wk.cache_key()).is_some()
                                                    && wv.as_ref().map_or(true, |m| {
                                                        cache.get_key(m.cache_key()).is_some()
                                                    })))
                                    }
                                    AttnProj::Fused { wqkv, .. } => {
                                        cache.get_key(wqkv.cache_key()).is_some()
                                    }
                                    _ => false,
                                }
                        }
                        _ => true,
                    };
                    let ffn_pinned = match (&b.n2, &b.ffn) {
                        (Some(_), FfnKind::Dense { wg, wu, wd, .. }) => {
                            cache.get_key(wg.cache_key()).is_some()
                                && cache.get_key(wu.cache_key()).is_some()
                                && cache.get_key(wd.cache_key()).is_some()
                        }
                        (Some(_), FfnKind::DenseNoGate { wu, wd, .. }) => {
                            cache.get_key(wu.cache_key()).is_some()
                                && cache.get_key(wd.cache_key()).is_some()
                        }
                        (Some(_), FfnKind::None) | (None, _) => true,
                        _ => false,
                    };
                    if !attn_pinned || !ffn_pinned {
                        break;
                    }
                }
                if b.is_parallel_block
                    || b.dual_dense.is_some()
                    || b.q_gate_interleaved
                    || b.l_heads == 0
                    || b.l_heads > 128
                    || b.l_kv_heads == 0
                    || b.l_kv_heads > 64
                    || b.l_heads % b.l_kv_heads != 0
                    || b.l_hd == 0
                    || b.l_hd > 512
                    || (!b.l_no_rope && (b.l_rope_dim > b.l_hd || b.l_rope_dim % 2 != 0))
                    || b.n1_b.is_some()
                    || b.n2_b.is_some()
                    || b.b_wo.is_some()
                    || b.qn_b.is_some()
                    || b.kn_b.is_some()
                    || b.post_attn_norm_b.is_some()
                    || b.post_ffn_norm_b.is_some()
                    || b.layer_out_scale_vec.is_some()
                    || b.qn.as_ref().map_or(false, |v| v.len() != b.l_hd)
                    || b.kn.as_ref().map_or(false, |v| v.len() != b.l_hd)
                    || b.vn.as_ref().map_or(false, |v| v.len() != b.l_hd)
                {
                    return None;
                }
                max_qd = max_qd.max(b.l_heads * b.l_hd);
                max_kvd = max_kvd.max(b.l_kv_heads * b.l_hd);

                let (d_n1, d_qn, d_kn, d_vn, attn, attn_uses_q4k, dt_ag, d_ag, dt_wo, d_wo, d_pan) =
                    if let (Some(ref n1), Some(ref wo)) = (&b.n1, &b.wo) {
                        let d_wo = cache.get_key(wo.cache_key())?;
                        let (attn, uses_q4k) = match &b.attn {
                            AttnProj::None
                            | AttnProj::Mla(_)
                            | AttnProj::Mamba2(_)
                            | AttnProj::DeltaNet(_)
                            | AttnProj::ShortConv(_) => return None,
                            AttnProj::Split { wq, wk, wv, bq, bk, bv } => {
                                let d_q = cache.get_key(wq.cache_key())?;
                                let b_q = up_opt_fn(&cache.rt, &mut owned_aux, bq)?;
                                let (dt_k, d_k, b_k, dt_v, d_v, b_v, kv_q4k) = if b.shared_kv_src.is_some() {
                                    (0, 0, 0, 0, 0, 0, false)
                                } else {
                                    let dk = cache.get_key(wk.cache_key())?;
                                    let bk_p = up_opt_fn(&cache.rt, &mut owned_aux, bk)?;
                                    if let Some(wv_m) = wv.as_ref() {
                                        let dv = cache.get_key(wv_m.cache_key())?;
                                        let bv_p = up_opt_fn(&cache.rt, &mut owned_aux, bv)?;
                                        (
                                            wk.dtype,
                                            dk,
                                            bk_p,
                                            wv_m.dtype,
                                            dv,
                                            bv_p,
                                            matches!(wk.dtype, 12 | 13) || matches!(wv_m.dtype, 12 | 13),
                                        )
                                    } else {
                                        // Tied K=V (`Bolt-E4B` / `Gemma-4`): `d_v = 0` ties V directly to `d_rk`!
                                        if bk.is_some() {
                                            return None;
                                        }
                                        (wk.dtype, dk, 0, 0, 0, 0, matches!(wk.dtype, 12 | 13))
                                    }
                                };
                                (
                                    cuda_gpu::CudaResAttn::Split {
                                        dt_q: wq.dtype, d_q, b_q,
                                        dt_k, d_k, b_k,
                                        dt_v, d_v, b_v,
                                    },
                                    matches!(wq.dtype, 12 | 13) || kv_q4k,
                                )
                            }
                            AttnProj::Fused { wqkv, bqkv } => (
                                cuda_gpu::CudaResAttn::Fused {
                                    dt_qkv: wqkv.dtype,
                                    d_qkv: cache.get_key(wqkv.cache_key())?,
                                    b_qkv: up_opt_fn(&cache.rt, &mut owned_aux, bqkv)?,
                                },
                                matches!(wqkv.dtype, 12 | 13),
                            ),
                        };
                        let (dt_ag, d_ag, ag_q4k) = if let Some(ref ag) = b.attn_gate {
                            (ag.dtype, cache.get_key(ag.cache_key())?, matches!(ag.dtype, 12 | 13))
                        } else {
                            (0, 0, false)
                        };
                        let d_vn_l = if let Some(ref vnw) = b.vn {
                            up_f32_fn(&cache.rt, &mut owned_aux, vnw)?
                        } else if self.v_norm {
                            1
                        } else {
                            0
                        };
                        (
                            up_f32_fn(&cache.rt, &mut owned_aux, n1)?,
                            up_opt_fn(&cache.rt, &mut owned_aux, &b.qn)?,
                            up_opt_fn(&cache.rt, &mut owned_aux, &b.kn)?,
                            d_vn_l,
                            attn,
                            uses_q4k || ag_q4k,
                            dt_ag,
                            d_ag,
                            wo.dtype,
                            d_wo,
                            up_opt_fn(&cache.rt, &mut owned_aux, &b.post_attn_norm)?,
                        )
                    } else {
                        (0, 0, 0, 0, cuda_gpu::CudaResAttn::None, false, 0, 0, 0, 0, 0)
                    };

                let (d_n2, ffn, d_pfn) = if let Some(ref n2) = b.n2 {
                    let rf = match &b.ffn {
                        FfnKind::None => cuda_gpu::CudaResFfn::None,
                        FfnKind::Dense { wg, wu, wd, bg, bu, bd } => {
                            if self.act == ActKind::Relu2 || bg.is_some() || bu.is_some() || bd.is_some() {
                                return None;
                            }
                            max_ff = max_ff.max(wg.rows);
                            cuda_gpu::CudaResFfn::Dense {
                                dt_g: wg.dtype, d_g: cache.get_key(wg.cache_key())?,
                                dt_u: wu.dtype, d_u: cache.get_key(wu.cache_key())?,
                                dt_d: wd.dtype, d_d: cache.get_key(wd.cache_key())?,
                                ff: wg.rows,
                            }
                        }
                        FfnKind::DenseNoGate { wu, wd, bu, bd } => {
                            if self.act != ActKind::Relu2 || bu.is_some() || bd.is_some() {
                                return None;
                            }
                            max_ff = max_ff.max(wu.rows);
                            cuda_gpu::CudaResFfn::DenseNoGate {
                                dt_u: wu.dtype, d_u: cache.get_key(wu.cache_key())?,
                                dt_d: wd.dtype, d_d: cache.get_key(wd.cache_key())?,
                                ff: wu.rows,
                                relu_clamp: 0.0,
                            }
                        }
                        FfnKind::DenseFused { .. } => return None,
                        FfnKind::Moe {
                            router, router_b, exp_probs_b, gate_exps, up_exps, down_exps,
                            exp_gate_stride, exp_up_stride, exp_down_stride,
                            exp_ff, n_exp, top_k, norm_weights, use_sigmoid, gating_func, exp_scale,
                            sh_g, sh_u, sh_d, sh_gate_inp, ..
                        } => {
                            if router_b.is_some()
                                || *gating_func == 3
                                || sh_gate_inp.is_some()
                                || b.post_ffn_norm.is_some()
                                || (sh_g.is_none() && sh_u.is_some() && sh_d.is_some())
                                || (sh_g.is_some() && self.act == ActKind::Relu2)
                                || *n_exp > 2048 || *top_k > 32 || *top_k == 0
                            {
                                return None;
                            }
                            let d_rt = cache.get_key(router.cache_key())?;
                            let (sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff) =
                                if let (Some(sg), Some(su), Some(sd)) = (sh_g.as_ref(), sh_u.as_ref(), sh_d.as_ref()) {
                                    max_sh_ff = max_sh_ff.max(sg.rows);
                                    (
                                        sg.dtype,
                                        cache.get_key(sg.cache_key())?,
                                        su.dtype,
                                        cache.get_key(su.cache_key())?,
                                        sd.dtype,
                                        cache.get_key(sd.cache_key())?,
                                        sg.rows,
                                    )
                                } else {
                                    (0, 0, 0, 0, 0, 0, 0)
                                };
                            let d_epb = up_opt_fn(&cache.rt, &mut owned_aux, exp_probs_b)?;
                            max_exp_ff = max_exp_ff.max(*exp_ff);
                            max_top_k = max_top_k.max(*top_k);
                            max_n_exp = max_n_exp.max(*n_exp);

                            let down_align_ok = if matches!(down_exps.dtype, 6 | 8) {
                                *exp_ff % 32 == 0
                            } else {
                                *exp_ff % 256 == 0
                            };
                            let gpu_ptrs = if self.act == ActKind::Silu
                                && self.dim % 256 == 0
                                && down_align_ok
                                && matches!(down_exps.dtype, 6 | 8 | 12 | 13 | 14)
                            {
                                if let (Some(ge), Some(ue)) = (gate_exps.as_ref(), up_exps.as_ref()) {
                                    if ge.dtype == ue.dtype && matches!(ge.dtype, 12 | 13 | 14) {
                                        match (
                                            cache.get_key(ge.cache_key()),
                                            cache.get_key(ue.cache_key()),
                                            cache.get_key(down_exps.cache_key()),
                                        ) {
                                            (Some(d_ge), Some(d_ue), Some(d_de)) => Some((ge.dtype, d_ge, d_ue, d_de)),
                                            _ => None,
                                        }
                                    } else {
                                        None
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                            if let Some((dt_gu, d_ge, d_ue, d_de)) = gpu_ptrs {
                                gpu_moe_layers += 1;
                                cuda_gpu::CudaResFfn::Moe {
                                    dt_router: router.dtype,
                                    d_router: d_rt,
                                    d_exp_probs_b: d_epb,
                                    dt_gu,
                                    d_gate_base: d_ge,
                                    d_up_base: d_ue,
                                    dt_down: down_exps.dtype,
                                    d_down_base: d_de,
                                    gate_stride: *exp_gate_stride,
                                    up_stride: *exp_up_stride,
                                    down_stride: *exp_down_stride,
                                    exp_ff: *exp_ff,
                                    n_exp: *n_exp,
                                    top_k: *top_k,
                                    norm_weights: *norm_weights,
                                    use_sigmoid: *use_sigmoid,
                                    exp_scale: *exp_scale,
                                    sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                                }
                            } else if let Some(&(d_gp, d_up, d_dp, n_slots)) = expert_pools.get(&layer_idx) {
                                let dt_gu = gate_exps.as_ref().map(|g| g.dtype).unwrap_or(12);
                                cached_moe_layers += 1;
                                cached_slots_per_layer = cached_slots_per_layer.max(n_slots);
                                if let Some(ref mut ec) = ec_state {
                                    ec.init_layer(layer_idx, *n_exp, n_slots);
                                }
                                cuda_gpu::CudaResFfn::MoeExpertCache {
                                    layer_idx,
                                    dt_router: router.dtype,
                                    d_router: d_rt,
                                    d_exp_probs_b: d_epb,
                                    dt_gu,
                                    d_gate_pool: d_gp,
                                    d_up_pool: d_up,
                                    dt_down: down_exps.dtype,
                                    d_down_pool: d_dp,
                                    gate_stride: *exp_gate_stride,
                                    up_stride: *exp_up_stride,
                                    down_stride: *exp_down_stride,
                                    exp_ff: *exp_ff,
                                    n_exp: *n_exp,
                                    top_k: *top_k,
                                    n_slots,
                                    norm_weights: *norm_weights,
                                    use_sigmoid: *use_sigmoid,
                                    exp_scale: *exp_scale,
                                    sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                                }
                            } else {
                                cpu_moe_layers += 1;
                                cuda_gpu::CudaResFfn::MoeCpuFallback {
                                    layer_idx,
                                    dt_router: router.dtype,
                                    d_router: d_rt,
                                    d_exp_probs_b: d_epb,
                                    n_exp: *n_exp,
                                    top_k: *top_k,
                                    norm_weights: *norm_weights,
                                    use_sigmoid: *use_sigmoid,
                                    exp_scale: *exp_scale,
                                    sh_dt_g, sh_d_g, sh_dt_u, sh_d_u, sh_dt_d, sh_d_d, sh_ff,
                                }
                            }
                        }
                    };
                    (up_f32_fn(&cache.rt, &mut owned_aux, n2)?, rf, up_opt_fn(&cache.rt, &mut owned_aux, &b.post_ffn_norm)?)
                } else {
                    (0, cuda_gpu::CudaResFfn::None, 0)
                };

                let use_swa_rope = b.is_swa && self.rope_dim_swa > 0 && d_cos_swa != 0;
                let (l_rope_dim, rstride, d_cos_l, d_sin_l) = if b.l_no_rope || b.l_rope_dim == 0 {
                    (0, 0, 0, 0)
                } else if use_swa_rope {
                    let rd = b.l_rope_dim.min(self.rope_dim_swa).min(b.l_hd);
                    (rd, self.rope_dim_swa / 2, d_cos_swa, d_sin_swa)
                } else {
                    let rd = b.l_rope_dim.min(self.rope_dim).min(b.l_hd);
                    (rd, self.rope_dim / 2, 0, 0)
                };

                let (dt_ple_inp, d_ple_inp, dt_ple_proj, d_ple_proj, d_ple_norm, ple_dim_l) =
                    if let Some(ref pl) = b.ple_layer {
                        if model_ple_dim == 0 {
                            return None;
                        }
                        (
                            pl.inp_gate.dtype,
                            cache.get_key(pl.inp_gate.cache_key())?,
                            pl.proj.dtype,
                            cache.get_key(pl.proj.cache_key())?,
                            up_opt_fn(&cache.rt, &mut owned_aux, &pl.post_norm)?,
                            model_ple_dim,
                        )
                    } else {
                        (0, 0, 0, 0, 0, 0)
                    };

                layers.push(cuda_gpu::CudaResLayer {
                    d_n1, d_qn, d_kn, attn, attn_uses_q4k,
                    dt_attn_gate: dt_ag, d_attn_gate: d_ag,
                    dt_wo, d_wo, d_post_attn_norm: d_pan,
                    d_n2, ffn, d_post_ffn_norm: d_pfn,
                    l_heads: b.l_heads,
                    l_kv_heads: b.l_kv_heads,
                    l_hd: b.l_hd,
                    l_rope_dim,
                    rstride,
                    d_cos_l,
                    d_sin_l,
                    attn_scale_l: self.attn_scale,
                    swa_window: b.swa_window,
                    shared_kv_src: b.shared_kv_src,
                    d_vn,
                    post_norm_eps: self.post_norm_eps,
                    layer_out_scale: b.layer_out_scale,
                    dt_ple_inp,
                    d_ple_inp,
                    dt_ple_proj,
                    d_ple_proj,
                    d_ple_norm,
                    ple_dim: ple_dim_l,
                });
            }
            Some(())
        })();

        if allow_split_dense && layers.len() < self.layers {
            // Ensure no CPU tail layer references a shared KV source layer that only lives in GPU VRAM
            while !layers.is_empty() {
                let split_l = layers.len();
                let cross_shared = self.blks[split_l..]
                    .iter()
                    .any(|tb| tb.shared_kv_src.map_or(false, |s| s < split_l));
                if !cross_shared {
                    break;
                }
                layers.pop();
            }
        }
        if build_ok.is_none() || (self.layers > 0 && layers.is_empty()) {
            cache.rt.flush_uploads();
            for p in owned_aux {
                cache.rt.free_dev_ptr(p);
            }
            return;
        }
        let Some(d_cos) = up_f32_fn(&cache.rt, &mut owned_aux, &self.cos) else {
            cache.rt.flush_uploads();
            for p in owned_aux { cache.rt.free_dev_ptr(p); }
            return;
        };
        let Some(d_sin) = up_f32_fn(&cache.rt, &mut owned_aux, &self.sin) else {
            cache.rt.flush_uploads();
            for p in owned_aux { cache.rt.free_dev_ptr(p); }
            return;
        };
        let Some(d_out_norm) = up_f32_fn(&cache.rt, &mut owned_aux, &self.out_norm) else {
            cache.rt.flush_uploads();
            for p in owned_aux { cache.rt.free_dev_ptr(p); }
            return;
        };
        cache.rt.flush_uploads();
        let act_kind = match self.act {
            ActKind::Silu => 0,
            ActKind::Gelu => 1,
            ActKind::Relu2 => 2,
            ActKind::QuickGelu => 1,
        };
        if cached_moe_layers > 0 {
            let perm_slots = if cached_slots_per_layer >= 2 {
                (cached_slots_per_layer / 4).min(cached_slots_per_layer.saturating_sub(1))
            } else {
                0
            };
            crate::gpu_probe::global_telemetry().update_moe_config(
                cached_slots_per_layer as u32,
                max_n_exp as u32,
                perm_slots as u32,
            );
        } else if gpu_moe_layers > 0 && max_n_exp > 0 {
            crate::gpu_probe::global_telemetry().update_moe_config(
                max_n_exp as u32,
                max_n_exp as u32,
                max_n_exp as u32,
            );
        }
        cache.resident = Some(cuda_gpu::CudaResModel {
            dim: self.dim,
            heads: self.heads,
            kv_heads: self.kv_heads,
            hd: self.hd,
            rope_dim: self.rope_dim,
            rope_neox: self.rope_neox,
            ctx: self.ctx,
            gpu_kv_ctx,
            gpu_moe_layers,
            cpu_moe_layers,
            cached_moe_layers,
            cached_slots_per_layer,
            expert_cache: ec_state.map(std::sync::Mutex::new),
            vocab: self.vocab,
            eps: self.eps,
            act_kind,
            max_ff,
            max_exp_ff,
            max_sh_ff,
            max_top_k,
            max_n_exp,
            max_qd,
            max_kvd,
            ple_dim: model_ple_dim,
            attn_softcap: self.attn_softcap,
            logit_scale: self.logit_scale,
            logit_softcap: self.logit_softcap,
            d_cos,
            d_sin,
            d_out_norm,
            dt_head: head.dtype,
            d_head,
            total_layers: self.layers,
            layers,
            owned_aux,
            rt: Arc::clone(&cache.rt),
        });
    }

    /// Copy active GPU FP16 KV slices `[0..gpu_kv_synced_pos)` back into CPU `sess.kv` (batched 1-sync export!).
    pub fn sync_gpu_kv_to_cpu(&self, sess: &mut NativeSession) {
        sess.sync_gpu_kv_to_cpu();
    }

    /// Copy active CPU `sess.kv` slices `[0..pos)` into GPU FP16 KV cache (batched 1-sync import!).
    pub fn sync_cpu_kv_to_gpu(&self, sess: &mut NativeSession, pos: usize) -> bool {
        let Some(ref gkv) = sess.gpu_kv else { return false; };
        let n = pos.min(gkv.ctx);
        if n == 0 {
            sess.gpu_kv_synced_pos = 0;
            return true;
        }
        let mut kf = Vec::new();
        let mut vf = Vec::new();
        let mut layers: Vec<Option<(Vec<u16>, Vec<u16>)>> = Vec::with_capacity(self.layers);
        for l in 0..self.layers {
            let kvd = gkv.layer_kvd(l);
            if gkv.layer_ptrs(l).0 == 0 || kvd == 0 {
                layers.push(None);
                continue;
            }
            kf.resize(kvd, 0.0);
            vf.resize(kvd, 0.0);
            let mut k16 = vec![0u16; n * kvd];
            let mut v16 = vec![0u16; n * kvd];
            for p in 0..n {
                sess.kv.load_f32(l, p, &mut kf, &mut vf);
                let base = p * kvd;
                for i in 0..kvd {
                    k16[base + i] = simd::f32_to_f16(kf[i]);
                    v16[base + i] = simd::f32_to_f16(vf[i]);
                }
            }
            layers.push(Some((k16, v16)));
        }
        if gkv.import_all_f16(&layers) {
            sess.gpu_kv_synced_pos = n;
            true
        } else {
            sess.gpu_kv_synced_pos = 0;
            false
        }
    }

    /// Collision-resistant 64-bit hex fingerprint for NVMe `NJKV1` caches (includes file size, 64KB header hash, geometry, RoPE, attn_mask & KV quant).
    pub fn kv_fingerprint(&self, kv_quant: KvQuant) -> String {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        };
        let raw = self.mmap.as_slice();
        mix(self.name.as_bytes());
        mix(self.arch.as_bytes());
        mix(&(raw.len() as u64).to_le_bytes());
        mix(&raw[..raw.len().min(65536)]);
        mix(&(self.layers as u32).to_le_bytes());
        mix(&(self.dim as u32).to_le_bytes());
        mix(&(self.heads as u32).to_le_bytes());
        mix(&(self.kv_heads as u32).to_le_bytes());
        mix(&(self.hd as u32).to_le_bytes());
        mix(&(self.vocab as u32).to_le_bytes());
        mix(&(self.ctx as u32).to_le_bytes());
        mix(&(self.rope_dim as u32).to_le_bytes());
        mix(&[if self.rope_neox { 1 } else { 0 }]);
        mix(kv_quant.as_str().as_bytes());
        for b in &self.blks {
            mix(&[
                if matches!(b.attn, AttnProj::None) { 0 } else { 1 },
                if b.is_swa { 1 } else { 0 },
                if b.l_no_rope { 1 } else { 0 },
                if b.is_parallel_block { 1 } else { 0 },
            ]);
            mix(&(b.l_kv_heads as u32).to_le_bytes());
            mix(&(b.l_hd as u32).to_le_bytes());
            mix(&(b.swa_window as u32).to_le_bytes());
            mix(&(b.shared_kv_src.map(|s| s as u32 + 1).unwrap_or(0)).to_le_bytes());
        }
        format!("{:016x}", h)
    }

    #[inline]
    pub fn dequant_raw_tokens_into(&self, ids: &[usize], scale: f32, dst: &mut [f32]) {
        let emb_raw = self.emb.slice_shards(&self.mmap);
        let d = self.dim;
        let do_sc = (scale - 1.0).abs() > 1e-6;
        for (t, &tid) in ids.iter().enumerate() {
            let x_t = &mut dst[t * d..(t + 1) * d];
            simd_q8::dequant_row_ext(self.emb.dtype, emb_raw, tid.min(self.vocab.saturating_sub(1)), d, x_t);
            if let Some(ref hc) = self.hadamard {
                if hc.inverse_emb {
                    hc.apply_inverse_inplace(x_t);
                }
            }
            if do_sc {
                for v in x_t.iter_mut() {
                    *v *= scale;
                }
            }
        }
    }

    #[inline]
    fn dequant_tokens_into(&self, ids: &[usize], dst: &mut [f32]) {
        self.dequant_raw_tokens_into(ids, self.emb_scale, dst);
        if self.embd_norm {
            let d = self.dim;
            for t in 0..ids.len() {
                rms_head_no_weight(&mut dst[t * d..(t + 1) * d], 1, d, self.eps);
            }
        }
    }

    /// Lazily build and cache the Centered Cauchy-Schwarz Exact Greedy LM-Head Index.
    pub fn get_cs_head_index(&self) -> Option<&simd_q8::ExactCsHeadIndex> {
        self.cs_head_idx
            .get_or_init(|| {
                let head = self.out_head.as_ref().unwrap_or(&self.emb);
                let raw = head.slice_shards(&self.mmap);
                simd_q8::ExactCsHeadIndex::build(head.dtype, raw, self.vocab, self.dim)
            })
            .as_ref()
    }

    /// Lazily build and cache the 128-dim Top-Energy-Channel Int8 Coarse-to-Fine LM-Head Sketch Index.
    pub fn get_sketch_head_index(&self) -> Option<&simd_q8::SketchHeadIndex> {
        self.sketch_head_idx
            .get_or_init(|| {
                let head = self.out_head.as_ref().unwrap_or(&self.emb);
                let raw = head.slice_shards(&self.mmap);
                simd_q8::SketchHeadIndex::build(head.dtype, raw, self.vocab, self.dim)
            })
            .as_ref()
    }

    /// Inspect loaded companion `.scale` / `.input_scale` metadata for a weight matrix (if present).
    #[inline]
    pub fn tensor_scale_meta(&self, mat: &QMat) -> Option<&TensorScaleMeta> {
        if self.tensor_scales.is_empty() {
            return None;
        }
        self.tensor_scales.get(&mat.cache_key())
    }

    /// Returns `true` when this model uses the Muse-Glimmer ATEM format (strictly gated so Harmony/GPT-OSS is never hijacked).
    #[inline]
    pub fn is_atem_model(&self) -> bool {
        let arch_lc = self.arch.to_ascii_lowercase();
        arch_lc.contains("glimmer")
            || arch_lc.contains("muse")
            || (self.chat_template.contains("<|eot|>") && self.chat_template.contains("<|message|>"))
    }

    /// Build a model-aware `ReasoningBudgetGuard` only if `budget > 0` and this model has reasoning markers.
    pub fn try_build_reasoning_guard(&self, budget: usize) -> Option<ReasoningBudgetGuard> {
        if budget == 0 {
            return None;
        }
        let is_atem = self.is_atem_model();
        let close_ids: Vec<usize> = if is_atem {
            let mut v = Vec::new();
            if let Some(&eom_id) = self.tok_to_id.get("<|eom|>") {
                v.push(eom_id);
            }
            if let Some(&st_id) = self.tok_to_id.get("<|start|>") {
                v.push(st_id);
                v.extend(self.encode("assistant to=user"));
                if let Some(&msg_id) = self.tok_to_id.get("<|message|>") {
                    v.push(msg_id);
                }
            }
            if v.is_empty() {
                return None;
            }
            v
        } else if let Some(&et_id) = self.tok_to_id.get("</think>") {
            vec![et_id]
        } else if self.tok_to_id.contains_key("<think>")
            || self.chat_template.contains("<think>")
            || self.chat_template.contains("</think>")
        {
            self.encode("\n</think>\n")
        } else {
            return None;
        };
        if close_ids.is_empty() {
            None
        } else {
            Some(ReasoningBudgetGuard::new(budget, &close_ids))
        }
    }

    /// Build a model-aware `ReasoningBudgetGuard` (ATEM `<|eom|><|start|>assistant to=user<|message|>` or `<think>` `</think>`).
    pub fn build_reasoning_guard(&self, budget: usize) -> ReasoningBudgetGuard {
        if let Some(g) = self.try_build_reasoning_guard(budget) {
            return g;
        }
        let close_ids = self.encode("\n</think>\n");
        ReasoningBudgetGuard::new(budget, &close_ids)
    }

    fn init_reasoning_guard_for_prompt(&self, pf_ids: &[usize], guard: &mut ReasoningBudgetGuard) {
        guard.reset();
        // Detect prompt-prefilled `<think>\n` (e.g. DeepSeek-R1 `<｜Assistant｜><think>\n`) so budget starts immediately!
        let tail_start = pf_ids.len().saturating_sub(16);
        let mut tail_bytes = Vec::with_capacity(64);
        for &tid in &pf_ids[tail_start..] {
            tail_bytes.extend(self.decode_token_bytes(tid));
        }
        if let Some(open_idx) = tail_bytes.windows(7).rposition(|w| w == b"<think>") {
            let after = &tail_bytes[open_idx + 7..];
            let has_close = after.windows(8).any(|w| w == b"</think>");
            if !has_close && after.iter().all(|&b| matches!(b, b' ' | b'\t' | b'\r' | b'\n')) {
                guard.enter_reasoning(crate::native_spec::ReasoningSpanStyle::ThinkTag);
            }
        }
    }

    #[inline]
    fn apply_mat_output_scale(&self, mat: &QMat, out_flat: &mut [f32], n_tok: usize) {
        if self.tensor_scales.is_empty() {
            return;
        }
        let Some(meta) = self.tensor_scales.get(&mat.cache_key()) else {
            return;
        };
        meta.apply_output(mat.rows, out_flat, n_tok);
    }

    #[inline]
    fn apply_expert_output_scale(
        &self,
        mat: &QMat,
        eid: usize,
        n_exp: usize,
        rows: usize,
        out_flat: &mut [f32],
        n_tok: usize,
    ) {
        if self.tensor_scales.is_empty() {
            return;
        }
        let Some(meta) = self.tensor_scales.get(&mat.cache_key()) else {
            return;
        };
        let total = n_tok.saturating_mul(rows).min(out_flat.len());
        if rows == 0 || total == 0 {
            return;
        }
        let in_s = meta
            .input_scale
            .as_ref()
            .and_then(|v| {
                if v.len() == 1 && v[0].is_finite() {
                    Some(v[0])
                } else if v.len() == n_exp && eid < n_exp && v[eid].is_finite() {
                    Some(v[eid])
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        if let Some(ref sc) = meta.scale {
            if sc.len() == 1 {
                let w_s = if sc[0].is_finite() { sc[0] } else { 1.0 };
                let s = w_s * in_s;
                if s.is_finite() && (s - 1.0).abs() > 1e-7 {
                    for v in &mut out_flat[..total] {
                        *v *= s;
                    }
                }
            } else if sc.len() == n_exp && eid < n_exp {
                let w_s = if sc[eid].is_finite() { sc[eid] } else { 1.0 };
                let s = w_s * in_s;
                if s.is_finite() && (s - 1.0).abs() > 1e-7 {
                    for v in &mut out_flat[..total] {
                        *v *= s;
                    }
                }
            } else if sc.len() == n_exp.saturating_mul(rows) && eid < n_exp {
                let row_sc = &sc[eid * rows..(eid + 1) * rows];
                let n_full = total / rows;
                for t in 0..n_full {
                    let dst = &mut out_flat[t * rows..(t + 1) * rows];
                    for r in 0..rows {
                        let sr = row_sc[r];
                        let eff = if sr.is_finite() { sr * in_s } else { in_s };
                        if eff.is_finite() && (eff - 1.0).abs() > 1e-7 {
                            dst[r] *= eff;
                        }
                    }
                }
                let rem_start = n_full * rows;
                for (r, dst_v) in out_flat[rem_start..total].iter_mut().enumerate() {
                    let sr = row_sc[r];
                    let eff = if sr.is_finite() { sr * in_s } else { in_s };
                    if eff.is_finite() && (eff - 1.0).abs() > 1e-7 {
                        *dst_v *= eff;
                    }
                }
            } else if (in_s - 1.0).abs() > 1e-7 {
                for v in &mut out_flat[..total] {
                    *v *= in_s;
                }
            }
        } else if (in_s - 1.0).abs() > 1e-7 {
            for v in &mut out_flat[..total] {
                *v *= in_s;
            }
        }
    }

    #[inline]
    fn matvec_exec(&self, mat: &QMat, x_eff: &[f32], out: &mut [f32]) {
        if let Some(cc) = self.cuda() {
            if let Some((rt_t, d_w)) = cc.get_key_rt(mat.cache_key()) {
                if rt_t.matmul_resident(mat.dtype, d_w, x_eff, 1, mat.rows, mat.cols, out) {
                    self.apply_mat_output_scale(mat, out, 1);
                    return;
                }
            }
        }
        let raw = mat.slice_shards(&self.mmap);
        if self.dim <= 256 && matches!(mat.dtype, 0 | 1 | 2 | 8) {
            simd::matvec_quant_into(mat.dtype, raw, x_eff, mat.rows, mat.cols, out);
        } else {
            simd_q8::matvec_quant_q8_into(mat.dtype, raw, x_eff, mat.rows, mat.cols, out);
        }
        self.apply_mat_output_scale(mat, out, 1);
    }

    #[inline]
    fn matvec_one(&self, mat: &QMat, x: &[f32], out: &mut [f32]) {
        if mat.hadamard_folded || mat.dtype == 143 {
            if let Some(ref had) = self.hadamard {
                let applied = HAD_TLS.with(|cell| {
                    let mut x_had = cell.borrow_mut();
                    if had.apply_if_matching(x, &mut x_had) {
                        self.matvec_exec(mat, &x_had, out);
                        true
                    } else {
                        false
                    }
                });
                if applied {
                    return;
                }
            }
        }
        self.matvec_exec(mat, x, out);
    }

    #[inline]
    fn matmul_batch(&self, mat: &QMat, x_flat: &[f32], n_tok: usize, out_flat: &mut [f32]) {
        if n_tok == 1 {
            self.matvec_one(mat, &x_flat[..mat.cols], &mut out_flat[..mat.rows]);
            return;
        }
        if (mat.hadamard_folded || mat.dtype == 143) && self.hadamard.is_some() {
            for t in 0..n_tok {
                self.matvec_one(
                    mat,
                    &x_flat[t * mat.cols..(t + 1) * mat.cols],
                    &mut out_flat[t * mat.rows..(t + 1) * mat.rows],
                );
            }
            return;
        }
        if let Some(cc) = self.cuda() {
            if let Some((rt_t, d_w)) = cc.get_key_rt(mat.cache_key()) {
                if rt_t.matmul_resident(mat.dtype, d_w, x_flat, n_tok, mat.rows, mat.cols, out_flat) {
                    self.apply_mat_output_scale(mat, out_flat, n_tok);
                    return;
                }
            }
        }
        let raw = mat.slice_shards(&self.mmap);
        if self.dim <= 256 && matches!(mat.dtype, 0 | 1 | 2 | 8) {
            for t in 0..n_tok {
                simd::matvec_quant_into(
                    mat.dtype,
                    raw,
                    &x_flat[t * mat.cols..(t + 1) * mat.cols],
                    mat.rows,
                    mat.cols,
                    &mut out_flat[t * mat.rows..(t + 1) * mat.rows],
                );
            }
        } else {
            simd_q8::matmul_quant_batch_into(mat.dtype, raw, x_flat, n_tok, mat.rows, mat.cols, out_flat);
        }
        self.apply_mat_output_scale(mat, out_flat, n_tok);
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        if text.is_empty() {
            return Vec::new();
        }
        if self.special_tokens.is_empty() {
            return self.encode_plain(text, true);
        }
        // O(N) first-byte bitmap pre-check: skip scanning completely if text has zero trigger bytes!
        let bytes = text.as_bytes();
        let has_trigger = bytes.iter().any(|&b| (self.special_first_bytes[(b >> 6) as usize] & (1u64 << (b & 63))) != 0);
        if !has_trigger {
            return self.encode_plain(text, true);
        }
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let mut best_pos = usize::MAX;
            let mut best_len = 0usize;
            let mut best_id = 0usize;
            let rem = &text[cursor..];
            for (sp, id) in &self.special_tokens {
                if let Some(rel) = rem.find(sp.as_str()) {
                    let abs = cursor + rel;
                    if abs < best_pos || (abs == best_pos && sp.len() > best_len) {
                        best_pos = abs;
                        best_len = sp.len();
                        best_id = *id;
                        if rel == 0 {
                            break;
                        }
                    }
                }
            }
            if best_pos == usize::MAX {
                out.extend(self.encode_plain(&text[cursor..], cursor == 0));
                break;
            }
            if best_pos > cursor {
                out.extend(self.encode_plain(&text[cursor..best_pos], cursor == 0));
            }
            out.push(best_id);
            cursor = best_pos + best_len;
        }
        out
    }

    fn encode_plain(&self, text: &str, is_start: bool) -> Vec<usize> {
        if self.compact_nb > 0 && !self.compact_rank.is_empty() {
            let mut out = Vec::new();
            for piece in compact_pretok(text, 0, false) {
                let mut ids: Vec<usize> = piece.as_bytes().iter().map(|&b| self.compact_nb + b as usize).collect();
                while ids.len() >= 2 {
                    let mut best_rank = usize::MAX;
                    let mut best_idx = usize::MAX;
                    for i in 0..ids.len() - 1 {
                        let key = ((ids[i] as u64) << 32) | (ids[i + 1] as u64);
                        if let Some(&r) = self.compact_rank.get(&key) {
                            if r < best_rank {
                                best_rank = r;
                                best_idx = i;
                            }
                        }
                    }
                    if best_idx == usize::MAX {
                        break;
                    }
                    let merged = self.compact_nb + 256 + best_rank;
                    ids[best_idx] = merged;
                    ids.remove(best_idx + 1);
                }
                out.extend(ids);
            }
            return out;
        }

        if self.is_gpt2_bpe {
            // Pre-split into short chunks (eliminates O(N^2) stalls on long prompts & supports ignore_merges!)
            let mut out = Vec::new();
            for piece in compact_pretok(text, self.num3_mode, self.is_gpt4o_pre) {
                if self.ignore_merges && piece.len() <= 64 {
                    let mut bpe_s = String::with_capacity(piece.len() * 2);
                    for &b in piece.as_bytes() {
                        bpe_s.push(compute_gpt2_byte_char(b));
                    }
                    if let Some(&id) = self.tok_to_id.get(&bpe_s) {
                        out.push(id);
                        continue;
                    }
                }
                out.extend(run_interned_bpe(
                    piece.as_bytes(),
                    &self.bpe_byte_sym,
                    &self.bpe_pair_rank,
                    &self.bpe_sym_to_tok,
                    &self.byte_fallback_ids,
                ));
            }
            return out;
        }

        // SentencePiece / greedy longest-match with `▁` space normalization & precomputed `<0xXX>` LUT
        let normalized = if self.is_spm {
            let mut s = String::with_capacity(text.len() + 8);
            if is_start && self.add_space_prefix && !text.is_empty() && !text.starts_with(' ') && !text.starts_with('\n') {
                s.push('\u{2581}');
            }
            for ch in text.chars() {
                if ch == ' ' {
                    s.push('\u{2581}');
                } else {
                    s.push(ch);
                }
            }
            s
        } else {
            text.to_string()
        };

        let mut out = Vec::new();
        let bytes = normalized.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let mut matched = None;
            let max_end = (i + 32).min(bytes.len());
            for end in (i + 1..=max_end).rev() {
                if let Ok(sub) = std::str::from_utf8(&bytes[i..end]) {
                    if let Some(&id) = self.tok_to_id.get(sub) {
                        matched = Some((id, end));
                        break;
                    }
                }
            }
            if let Some((id, end)) = matched {
                out.push(id);
                i = end;
            } else {
                if let Some(id) = self.byte_fallback_ids[bytes[i] as usize] {
                    out.push(id);
                }
                i += 1;
            }
        }
        out
    }

    pub fn format_prompt(&self, prompt: &str) -> Vec<usize> {
        self.format_prompt_with_reasoning(prompt, None, false)
    }

    /// Format a single-turn user prompt with optional Betelgeuse reasoning effort control
    /// (`"none"`/`"off"`, `"low"`, `"medium"`, `"high"`, `"xhigh"`) and tool-calling flag (`has_tools`).
    pub fn format_prompt_with_reasoning(
        &self,
        user: &str,
        reasoning_effort: Option<&str>,
        has_tools: bool,
    ) -> Vec<usize> {
        self.format_chat_with_reasoning(
            &[("user".to_string(), user.to_string())],
            reasoning_effort,
            has_tools,
        )
    }

    pub fn format_chat(&self, messages: &[(String, String)]) -> Vec<usize> {
        self.format_chat_with_reasoning(messages, None, false)
    }

    /// Format multi-turn chat messages with Betelgeuse ATEM reasoning controls (`Reasoning strength: {0|8|32|256|512}`)
    /// and generic `<think>\n</think>\n` empty-thought prefill when `reasoning_effort` is `"none"` / `"off"`.
    pub fn format_chat_with_reasoning(
        &self,
        messages: &[(String, String)],
        reasoning_effort: Option<&str>,
        has_tools: bool,
    ) -> Vec<usize> {
        let tpl = self.chat_template.as_str();
        let want_bos = self.add_bos_token.unwrap_or(true);
        let push_bos = |ids: &mut Vec<usize>| {
            if want_bos && self.bos_id < self.vocab {
                ids.push(self.bos_id);
            }
        };
        let norm_effort: Option<&'static str> = reasoning_effort.and_then(|raw| {
            match raw.trim().to_ascii_lowercase().as_str() {
                "none" | "off" | "0" | "disabled" | "false" => Some("none"),
                "low" => Some("low"),
                "medium" | "med" => Some("medium"),
                "high" => Some("high"),
                "xhigh" | "extra_high" | "max" => Some("xhigh"),
                _ => None,
            }
        });
        let disable_think = norm_effort == Some("none");
        let model_has_think = self.tok_to_id.contains_key("<think>")
            || self.tok_to_id.contains_key("</think>")
            || tpl.contains("<think>")
            || tpl.contains("</think>");
        let think_open_ids = self.encode("<think>");
        let think_close_ids = self.encode("</think>");
        let maybe_append_empty_think = |ids: &mut Vec<usize>| {
            if !(disable_think && model_has_think) {
                return;
            }
            // Scan past trailing newline-only tokens so templates ending in `<think>\n` or `</think>\n` never double-prefill!
            let mut end = ids.len();
            while end > 0 {
                let tid = ids[end - 1];
                let is_nl = self
                    .tokens
                    .get(tid)
                    .map(|s| !s.is_empty() && s.bytes().all(|b| b == b'\n' || b == b'\r'))
                    .unwrap_or(false)
                    || {
                        let b = self.decode_token_bytes(tid);
                        !b.is_empty() && b.iter().all(|&c| c == b'\n' || c == b'\r')
                    };
                if is_nl {
                    end -= 1;
                } else {
                    break;
                }
            }
            let prefix = &ids[..end];
            if !think_close_ids.is_empty() && prefix.ends_with(&think_close_ids) {
                return;
            }
            if !think_open_ids.is_empty() && prefix.ends_with(&think_open_ids) {
                if end == ids.len() {
                    ids.extend(self.encode("\n</think>\n"));
                } else {
                    ids.extend(self.encode("</think>\n"));
                }
                return;
            }
            ids.extend(self.encode("<think>\n</think>\n"));
        };

        // Strict ATEM gating: arch containing "glimmer"/"muse" OR chat_template containing BOTH "<|eot|>" AND "<|message|>"
        // (never hijacks Harmony / GPT-OSS models that lack "<|eot|>" in their template!)
        let arch_lc = self.arch.to_ascii_lowercase();
        let is_atem = arch_lc.contains("glimmer")
            || arch_lc.contains("muse")
            || (tpl.contains("<|eot|>") && tpl.contains("<|message|>"));
        if is_atem {
            if let (Some(&st_id), Some(&msg_id), Some(&eot_id)) = (
                self.tok_to_id.get("<|start|>"),
                self.tok_to_id.get("<|message|>"),
                self.tok_to_id.get("<|eot|>"),
            ) {
                let mut ids = Vec::new();
                push_bos(&mut ids);
                let mut user_sys = String::new();
                for (role, content) in messages {
                    if role == "system" {
                        if !user_sys.is_empty() {
                            user_sys.push_str("\n\n");
                        }
                        user_sys.push_str(content);
                    }
                }
                let strength: u32 = match norm_effort {
                    Some("none") => 0,
                    Some("low") => 8,
                    Some("medium") => 32,
                    Some("high") => 256,
                    Some("xhigh") => 512,
                    _ => 8,
                };
                let sys_body = if user_sys.is_empty() {
                    format!(
                        "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nReasoning strength: {}.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".",
                        strength
                    )
                } else {
                    format!(
                        "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n{}\n\nReasoning strength: {}.\n\n# Valid recipients: \"self\", \"commentary\", \"user\".",
                        user_sys, strength
                    )
                };
                ids.push(st_id);
                ids.extend(self.encode("system"));
                ids.push(msg_id);
                ids.extend(self.encode(&sys_body));
                ids.push(eot_id);
                for (role, content) in messages {
                    if role == "system" {
                        continue;
                    } else if role == "assistant" {
                        let clean = clean_assistant_history_content(content);
                        ids.push(st_id);
                        ids.extend(self.encode("assistant to=user"));
                        ids.push(msg_id);
                        ids.extend(self.encode(clean));
                        ids.push(eot_id);
                    } else {
                        ids.push(st_id);
                        ids.extend(self.encode("user"));
                        ids.push(msg_id);
                        ids.extend(self.encode(content));
                        ids.push(eot_id);
                    }
                }
                ids.push(st_id);
                match norm_effort {
                    Some("none") => {
                        if !has_tools {
                            ids.extend(self.encode("assistant to=user"));
                            ids.push(msg_id);
                        } else {
                            ids.extend(self.encode("assistant"));
                        }
                    }
                    _ => {
                        // Default (`None`, matching Betelgeuse `enable_thinking = true`) and explicit
                        // `low` / `medium` / `high` / `xhigh`: leave recipient open (`<|start|>assistant`)
                        // matching `Reasoning strength: {8|32|256|512}.` so the model emits
                        // ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...<|eot|>`.
                        ids.extend(self.encode("assistant"));
                    }
                }
                return ids;
            }
        }

        // Template-first dispatch when `tokenizer.chat_template` is present (prevents token-collision hijacks like Phi-3/4 `<|user|>` vs js-nano!)
        if !tpl.is_empty() {
            if tpl.contains("[MODEL_SETTINGS]") {
                let mut ids = Vec::new();
                push_bos(&mut ids);
                let mut sys_buf = String::new();
                for (role, content) in messages {
                    if role == "system" {
                        if !sys_buf.is_empty() {
                            sys_buf.push('\n');
                        }
                        sys_buf.push_str(content);
                    }
                }
                if !sys_buf.is_empty() {
                    ids.extend(self.encode(&format!("[SYSTEM_PROMPT]{}[/SYSTEM_PROMPT]", sys_buf)));
                }
                let eff_str = norm_effort.unwrap_or("low");
                ids.extend(self.encode(&format!(
                    "[MODEL_SETTINGS]{{\"reasoning_effort\": \"{}\"}}[/MODEL_SETTINGS]",
                    eff_str
                )));
                for (role, content) in messages {
                    if role == "system" {
                        continue;
                    } else if role == "assistant" {
                        ids.extend(self.encode(content));
                        if self.eos_id < self.vocab {
                            ids.push(self.eos_id);
                        }
                    } else {
                        ids.extend(self.encode(&format!("[INST]{}[/INST]", content)));
                    }
                }
                maybe_append_empty_think(&mut ids);
                return ids;
            }
            if tpl.contains("<|start_header_id|>") {
                if let (Some(&sh), Some(&eh), Some(&eot)) = (
                    self.tok_to_id.get("<|start_header_id|>"),
                    self.tok_to_id.get("<|end_header_id|>"),
                    self.tok_to_id.get("<|eot_id|>"),
                ) {
                    let mut ids = Vec::new();
                    push_bos(&mut ids);
                    for (role, content) in messages {
                        ids.push(sh);
                        ids.extend(self.encode(role));
                        ids.push(eh);
                        ids.extend(self.encode(&format!("\n\n{}", content)));
                        ids.push(eot);
                    }
                    ids.push(sh);
                    ids.extend(self.encode("assistant"));
                    ids.push(eh);
                    ids.extend(self.encode("\n\n"));
                    maybe_append_empty_think(&mut ids);
                    return ids;
                }
            }
            if tpl.contains("<|im_start|>") {
                if let (Some(&s_id), Some(&e_id)) = (
                    self.tok_to_id.get("<|im_start|>"),
                    self.tok_to_id.get("<|im_end|>"),
                ) {
                    let mut ids = Vec::new();
                    if self.add_bos_token == Some(true) && self.bos_id < self.vocab {
                        ids.push(self.bos_id);
                    }
                    for (role, content) in messages {
                        ids.push(s_id);
                        ids.extend(self.encode(&format!("{}\n{}", role, content)));
                        ids.push(e_id);
                        ids.extend(self.encode("\n"));
                    }
                    ids.push(s_id);
                    ids.extend(self.encode("assistant\n"));
                    maybe_append_empty_think(&mut ids);
                    return ids;
                }
            }
            if tpl.contains("<|turn>") {
                if let (Some(&sot), Some(&eot)) = (
                    self.tok_to_id.get("<|turn>"),
                    self.tok_to_id.get("<turn|>"),
                ) {
                    let mut ids = Vec::new();
                    push_bos(&mut ids);
                    for (role, content) in messages {
                        let r = if role == "assistant" { "model" } else if role == "system" { "system" } else { "user" };
                        ids.push(sot);
                        ids.extend(self.encode(&format!("{}\n{}", r, content)));
                        ids.push(eot);
                        ids.extend(self.encode("\n"));
                    }
                    ids.push(sot);
                    ids.extend(self.encode("model\n"));
                    maybe_append_empty_think(&mut ids);
                    return ids;
                }
            }
            if tpl.contains("<start_of_turn>") {
                if let (Some(&sot), Some(&eot)) = (
                    self.tok_to_id.get("<start_of_turn>"),
                    self.tok_to_id.get("<end_of_turn>"),
                ) {
                    let mut ids = Vec::new();
                    push_bos(&mut ids);
                    for (role, content) in messages {
                        let r = if role == "assistant" { "model" } else { "user" };
                        ids.push(sot);
                        ids.extend(self.encode(&format!("{}\n{}", r, content)));
                        ids.push(eot);
                        ids.extend(self.encode("\n"));
                    }
                    ids.push(sot);
                    ids.extend(self.encode("model\n"));
                    maybe_append_empty_think(&mut ids);
                    return ids;
                }
            }
            if tpl.contains("<|user|>") && tpl.contains("<|end|>") {
                if let (Some(&u_id), Some(&a_id), Some(&end_id)) = (
                    self.tok_to_id.get("<|user|>"),
                    self.tok_to_id.get("<|assistant|>"),
                    self.tok_to_id.get("<|end|>"),
                ) {
                    let s_id = self.tok_to_id.get("<|system|>").copied();
                    let mut ids = Vec::new();
                    if self.add_bos_token == Some(true) && self.bos_id < self.vocab {
                        ids.push(self.bos_id);
                    }
                    for (role, content) in messages {
                        let rtok = if role == "assistant" { a_id } else if role == "system" { s_id.unwrap_or(u_id) } else { u_id };
                        ids.push(rtok);
                        ids.extend(self.encode(&format!("\n{}", content)));
                        ids.push(end_id);
                        ids.extend(self.encode("\n"));
                    }
                    ids.push(a_id);
                    ids.extend(self.encode("\n"));
                    maybe_append_empty_think(&mut ids);
                    return ids;
                }
            }
            if tpl.contains("[INST]") {
                let mut ids = Vec::new();
                push_bos(&mut ids);
                let mut sys_buf = String::new();
                for (role, content) in messages {
                    if role == "system" {
                        if !sys_buf.is_empty() { sys_buf.push('\n'); }
                        sys_buf.push_str(content);
                    } else if role == "assistant" {
                        ids.extend(self.encode(content));
                        if self.eos_id < self.vocab { ids.push(self.eos_id); }
                    } else {
                        let body = if !sys_buf.is_empty() {
                            let b = format!("{}\n\n{}", sys_buf, content);
                            sys_buf.clear();
                            b
                        } else {
                            content.clone()
                        };
                        ids.extend(self.encode(&format!("[INST] {} [/INST]", body)));
                    }
                }
                maybe_append_empty_think(&mut ids);
                return ids;
            }
            if tpl.contains("<|START_OF_TURN_TOKEN|>") {
                let mut ids = Vec::new();
                push_bos(&mut ids);
                for (role, content) in messages {
                    let rtok = match role.as_str() {
                        "system" => "<|SYSTEM_TOKEN|>",
                        "assistant" => "<|CHATBOT_TOKEN|>",
                        _ => "<|USER_TOKEN|>",
                    };
                    ids.extend(self.encode(&format!("<|START_OF_TURN_TOKEN|>{}{}<|END_OF_TURN_TOKEN|>", rtok, content)));
                }
                ids.extend(self.encode("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>"));
                maybe_append_empty_think(&mut ids);
                return ids;
            }
            if tpl.contains("<|start_of_role|>") {
                let mut ids = Vec::new();
                for (role, content) in messages {
                    ids.extend(self.encode(&format!("<|start_of_role|>{}<|end_of_role|>{}<|end_of_text|>\n", role, content)));
                }
                ids.extend(self.encode("<|start_of_role|>assistant<|end_of_role|>"));
                maybe_append_empty_think(&mut ids);
                return ids;
            }
            if tpl.contains("<｜User｜>") {
                let mut ids = Vec::new();
                push_bos(&mut ids);
                let has_sys_tag = tpl.contains("<｜System｜>");
                let has_end_think = tpl.contains("</think>");
                for (role, content) in messages {
                    if role == "system" {
                        if has_sys_tag {
                            ids.extend(self.encode(&format!("<｜System｜>{}", content)));
                        } else {
                            ids.extend(self.encode(content));
                        }
                    } else if role == "assistant" {
                        if has_end_think {
                            ids.extend(self.encode(&format!("<｜Assistant｜></think>{}<｜end▁of▁sentence｜>", content)));
                        } else {
                            ids.extend(self.encode(&format!("<｜Assistant｜>{}<｜end▁of▁sentence｜>", content)));
                        }
                    } else {
                        ids.extend(self.encode(&format!("<｜User｜>{}", content)));
                    }
                }
                if disable_think {
                    ids.extend(self.encode("<｜Assistant｜><think>\n</think>\n"));
                } else if has_end_think || tpl.contains("<think>") {
                    ids.extend(self.encode("<｜Assistant｜><think>\n"));
                } else {
                    ids.extend(self.encode("<｜Assistant｜>"));
                }
                return ids;
            }
        }

        // Fallback vocab-signature detection (for models omitting `tokenizer.chat_template`, e.g. js-nano, Harmony, Inkling-2)
        // 1a. Phi-3/4 (`<|user|>` + `<|assistant|>` + `<|end|>` without js-nano compact tokenizer)
        if self.compact_nb == 0 {
            if let (Some(&u_id), Some(&a_id), Some(&end_id)) = (
                self.tok_to_id.get("<|user|>"),
                self.tok_to_id.get("<|assistant|>"),
                self.tok_to_id.get("<|end|>"),
            ) {
                let s_id = self.tok_to_id.get("<|system|>").copied();
                let mut ids = Vec::new();
                for (role, content) in messages {
                    let rtok = if role == "assistant" { a_id } else if role == "system" { s_id.unwrap_or(u_id) } else { u_id };
                    ids.push(rtok);
                    ids.extend(self.encode(&format!("\n{}", content)));
                    ids.push(end_id);
                    ids.extend(self.encode("\n"));
                }
                ids.push(a_id);
                ids.extend(self.encode("\n"));
                return ids;
            }
        }
        // 1b. Compact js-nano format (`<|user|>` / `<|assistant|>`)
        if let (Some(&u_id), Some(&a_id)) = (
            self.tok_to_id.get("<|user|>"),
            self.tok_to_id.get("<|assistant|>"),
        ) {
            let s_id = self.tok_to_id.get("<|system|>").copied();
            let mut ids = Vec::new();
            push_bos(&mut ids);
            for (role, content) in messages {
                if role == "assistant" {
                    ids.push(a_id);
                    ids.extend(self.encode(content));
                    ids.push(self.eos_id);
                } else if role == "system" {
                    if let Some(sid) = s_id {
                        ids.push(sid);
                    } else {
                        ids.push(u_id);
                    }
                    ids.extend(self.encode(content));
                } else {
                    ids.push(u_id);
                    ids.extend(self.encode(content));
                }
            }
            ids.push(a_id);
            return ids;
        }
        // 2. Harmony (`llm-jp-4.1`: `<|start|>` / `<|message|>` / `<|end|>`)
        if let (Some(&st_id), Some(&msg_id), Some(&end_id)) = (
            self.tok_to_id.get("<|start|>"),
            self.tok_to_id.get("<|message|>"),
            self.tok_to_id.get("<|end|>"),
        ) {
            let mut ids = Vec::new();
            for (role, content) in messages {
                ids.push(st_id);
                ids.extend(self.encode(role));
                ids.push(msg_id);
                ids.extend(self.encode(content));
                ids.push(end_id);
            }
            ids.push(st_id);
            ids.extend(self.encode("assistant"));
            if let Some(&ch_id) = self.tok_to_id.get("<|channel|>") {
                ids.push(ch_id);
                ids.extend(self.encode("final"));
            }
            ids.push(msg_id);
            return ids;
        }
        // 2b. Thinking Machines Inkling-2 (`<|message_user|>` / `<|message_model|>` / `<|content_text|>` / `<|end_message|>`)
        if let (Some(&ink_u), Some(&ink_m), Some(&ink_t), Some(&ink_e)) = (
            self.tok_to_id.get("<|message_user|>"),
            self.tok_to_id.get("<|message_model|>"),
            self.tok_to_id.get("<|content_text|>"),
            self.tok_to_id.get("<|end_message|>"),
        ) {
            let ink_s = self.tok_to_id.get("<|message_system|>").copied();
            let ink_stop = self.tok_to_id.get("<|content_model_end_sampling|>").copied();
            let mut ids = Vec::new();
            let mut effort_emitted = false;
            let emit_effort = |dst: &mut Vec<usize>| {
                if let Some(sid) = ink_s {
                    dst.push(sid);
                    dst.push(ink_t);
                    dst.extend(self.encode("Thinking effort level: 0"));
                    dst.push(ink_e);
                }
            };
            for (role, content) in messages {
                if !effort_emitted && role != "system" {
                    emit_effort(&mut ids);
                    effort_emitted = true;
                }
                let r_tok = if role == "system" {
                    ink_s.unwrap_or(ink_u)
                } else if role == "assistant" {
                    ink_m
                } else {
                    ink_u
                };
                ids.push(r_tok);
                ids.push(ink_t);
                ids.extend(self.encode(content));
                ids.push(ink_e);
                if role == "assistant" {
                    if let Some(st) = ink_stop {
                        ids.push(st);
                    }
                }
            }
            if !effort_emitted {
                emit_effort(&mut ids);
            }
            ids.push(ink_m);
            ids.push(ink_t);
            return ids;
        }
        // 3. ChatML (`<|im_start|>` / `<|im_end|>`)
        if let (Some(&s_id), Some(&e_id)) = (
            self.tok_to_id.get("<|im_start|>"),
            self.tok_to_id.get("<|im_end|>"),
        ) {
            let mut ids = Vec::new();
            for (role, content) in messages {
                ids.push(s_id);
                ids.extend(self.encode(&format!("{}\n{}", role, content)));
                ids.push(e_id);
                ids.extend(self.encode("\n"));
            }
            ids.push(s_id);
            ids.extend(self.encode("assistant\n"));
            maybe_append_empty_think(&mut ids);
            return ids;
        }
        // 4. Llama-3 (`<|start_header_id|>` / `<|end_header_id|>` / `<|eot_id|>`)
        if let (Some(&sh), Some(&eh), Some(&eot)) = (
            self.tok_to_id.get("<|start_header_id|>"),
            self.tok_to_id.get("<|end_header_id|>"),
            self.tok_to_id.get("<|eot_id|>"),
        ) {
            let mut ids = Vec::new();
            push_bos(&mut ids);
            for (role, content) in messages {
                ids.push(sh);
                ids.extend(self.encode(role));
                ids.push(eh);
                ids.extend(self.encode(&format!("\n\n{}", content)));
                ids.push(eot);
            }
            ids.push(sh);
            ids.extend(self.encode("assistant"));
            ids.push(eh);
            ids.extend(self.encode("\n\n"));
            return ids;
        }
        // 4b. Gemma-4 (`<|turn>` / `<turn|>`)
        if let (Some(&sot), Some(&eot)) = (
            self.tok_to_id.get("<|turn>"),
            self.tok_to_id.get("<turn|>"),
        ) {
            let mut ids = Vec::new();
            push_bos(&mut ids);
            for (role, content) in messages {
                let r = if role == "assistant" {
                    "model"
                } else if role == "system" {
                    "system"
                } else {
                    "user"
                };
                ids.push(sot);
                ids.extend(self.encode(&format!("{}\n{}", r, content)));
                ids.push(eot);
                ids.extend(self.encode("\n"));
            }
            ids.push(sot);
            ids.extend(self.encode("model\n"));
            maybe_append_empty_think(&mut ids);
            return ids;
        }
        // 5. Gemma-2/3 (`<start_of_turn>` / `<end_of_turn>`)
        if let (Some(&sot), Some(&eot)) = (
            self.tok_to_id.get("<start_of_turn>"),
            self.tok_to_id.get("<end_of_turn>"),
        ) {
            let mut ids = Vec::new();
            push_bos(&mut ids);
            for (role, content) in messages {
                let r = if role == "assistant" { "model" } else { "user" };
                ids.push(sot);
                ids.extend(self.encode(&format!("{}\n{}", r, content)));
                ids.push(eot);
                ids.extend(self.encode("\n"));
            }
            ids.push(sot);
            ids.extend(self.encode("model\n"));
            return ids;
        }
        // 6. Generic multi-turn transcript fallback (never drops prior history!)
        let mut ids = Vec::new();
        push_bos(&mut ids);
        for (role, content) in messages {
            let tag = match role.as_str() {
                "system" => "System: ",
                "assistant" => "Assistant: ",
                _ => "User: ",
            };
            ids.extend(self.encode(&format!("{}{}\n", tag, content)));
        }
        ids.extend(self.encode("Assistant:"));
        ids
    }

    pub fn decode_token_bytes(&self, id: usize) -> Vec<u8> {
        if self.compact_nb > 0 && id < self.compact_bytes.len() {
            return self.compact_bytes[id].clone();
        }
        let Some(raw) = self.tokens.get(id) else {
            return Vec::new();
        };
        if raw.starts_with("<0x") && raw.ends_with('>') && raw.len() == 6 {
            if let Ok(b) = u8::from_str_radix(&raw[3..5], 16) {
                return vec![b];
            }
        }
        if self.is_gpt2_bpe {
            let mut out = Vec::with_capacity(raw.len());
            for ch in raw.chars() {
                if let Some(&b) = self.gpt2_rev.get(&ch) {
                    out.push(b);
                } else {
                    let mut tmp = [0u8; 4];
                    out.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            return out;
        }
        raw.replace('\u{2581}', " ").into_bytes()
    }

    /// Observe routed experts at `layer_idx` in the session's `CrossLayerRoutingOracle`,
    /// update `ExpertCacheState::set_evict_bonus` on `layer_idx + lead_k` (if CUDA LFU cache active),
    /// and asynchronously prefetch predicted next-layer MoE weights via OS mmap prefetch. Zero allocations.
    fn apply_oracle_route_and_prefetch(
        &self,
        layer_idx: usize,
        top1_eid: usize,
        oracle: Option<&mut CrossLayerRoutingOracle>,
        poc: &PocConfig,
        scratch: &mut ForwardScratch,
    ) {
        let Some(orc) = oracle else {
            return;
        };
        if layer_idx >= self.layers {
            return;
        }
        if scratch.oracle_prev_top1.len() < self.layers {
            scratch.oracle_prev_top1.resize(self.layers, usize::MAX);
        }
        scratch.oracle_prev_top1[layer_idx] = top1_eid;
        let lead = orc.lead_k.max(1);
        if layer_idx >= lead {
            let src_l = layer_idx - lead;
            let prev_top1 = scratch.oracle_prev_top1[src_l];
            if prev_top1 != usize::MAX {
                orc.observe_route(src_l, prev_top1, &scratch.oracle_active_eids);
            }
        }
        let dst_l = layer_idx + lead;
        if dst_l >= self.layers {
            return;
        }
        if scratch.oracle_bonuses.len() < orc.n_experts {
            scratch.oracle_bonuses.resize(orc.n_experts, 0.0);
        }
        if scratch.oracle_resident_mask.len() < orc.n_experts {
            scratch.oracle_resident_mask.resize(orc.n_experts, false);
        }
        scratch.oracle_resident_mask.fill(false);

        let mut ec_guard = self
            .cuda()
            .and_then(|c| c.resident.as_ref())
            .and_then(|r| r.expert_cache.as_ref())
            .and_then(|mtx| mtx.try_lock().ok());
        if let Some(ref ec) = ec_guard {
            if let Some(Some(ly)) = ec.layers.get(dst_l) {
                let n = ly.eid_to_slot.len().min(scratch.oracle_resident_mask.len());
                for e in 0..n {
                    scratch.oracle_resident_mask[e] = ly.eid_to_slot[e] >= 0;
                }
            }
        }
        orc.predict_prefetch_into(
            layer_idx,
            top1_eid,
            &scratch.oracle_resident_mask,
            0.35,
            2,
            &mut scratch.oracle_prefetch_eids,
            &mut scratch.oracle_bonuses,
        );
        if let Some(ref mut ec) = ec_guard {
            ec.clear_evict_bonuses(dst_l);
            for (eid, &bonus) in scratch.oracle_bonuses.iter().enumerate() {
                if bonus > 0.0 {
                    ec.set_evict_bonus(dst_l, eid, bonus);
                }
            }
        }
        drop(ec_guard);

        if poc.win_prefetch && !scratch.oracle_prefetch_eids.is_empty() {
            if let Some(blk) = self.blks.get(dst_l) {
                if let FfnKind::Moe {
                    gate_up_exps,
                    gate_exps,
                    up_exps,
                    down_exps,
                    exp_gu_stride,
                    exp_gate_stride,
                    exp_up_stride,
                    exp_down_stride,
                    n_exp,
                    ..
                } = &blk.ffn
                {
                    let mut pf = [(0usize, 0usize, 0usize); 8];
                    let mut n_pf = 0usize;
                    for &eid in &scratch.oracle_prefetch_eids {
                        if eid >= *n_exp || n_pf >= pf.len() {
                            break;
                        }
                        if let Some(gu) = gate_up_exps {
                            pf[n_pf] = (gu.shard as usize, gu.off + eid * *exp_gu_stride, *exp_gu_stride);
                            n_pf += 1;
                        } else if let Some(ge) = gate_exps {
                            pf[n_pf] = (ge.shard as usize, ge.off + eid * *exp_gate_stride, *exp_gate_stride);
                            n_pf += 1;
                            if n_pf < pf.len() {
                                if let Some(ue) = up_exps {
                                    pf[n_pf] = (ue.shard as usize, ue.off + eid * *exp_up_stride, *exp_up_stride);
                                    n_pf += 1;
                                }
                            }
                        } else if let Some(ue) = up_exps {
                            pf[n_pf] = (ue.shard as usize, ue.off + eid * *exp_up_stride, *exp_up_stride);
                            n_pf += 1;
                        }
                        if n_pf < pf.len() {
                            pf[n_pf] = (
                                down_exps.shard as usize,
                                down_exps.off + eid * *exp_down_stride,
                                *exp_down_stride,
                            );
                            n_pf += 1;
                        }
                    }
                    if n_pf > 0 {
                        self.mmap.prefetch_multi_shard_ranges(&pf[..n_pf]);
                        scratch.oracle_prefetches_emitted += scratch.oracle_prefetch_eids.len() as u64;
                    }
                }
            }
        }
    }

    /// Extreme MoE FFN Batch Executor:
    /// - M == 1 (Decode): Quantizes `h` ONCE and dispatches all `top_k` experts in ONE `parallel_rows` barrier
    ///   using pre-allocated `ForwardScratch` slabs (ZERO heap allocations per layer!).
    /// - M >= 2 (Prefill): Layer-Major Expert-Grouped Batched MoE — sorts active experts by physical offset
    ///   and loads each unique expert ONCE across all assigned prompt tokens via weight-reuse GEMM!
    fn run_moe_batch(
        &self,
        layer_idx: i32,
        router: &QMat,
        router_b: &Option<Vec<f32>>,
        exp_probs_b: &Option<Vec<f32>>,
        gate_exps: &Option<QMat>,
        up_exps: &Option<QMat>,
        gate_up_exps: &Option<QMat>,
        down_exps: &QMat,
        exp_gate_stride: usize,
        exp_up_stride: usize,
        exp_gu_stride: usize,
        exp_down_stride: usize,
        exp_ff: usize,
        n_exp: usize,
        top_k: usize,
        norm_weights: bool,
        use_sigmoid: bool,
        gating_func: u8,
        exp_scale: f32,
        sh_g: &Option<QMat>,
        sh_u: &Option<QMat>,
        sh_d: &Option<QMat>,
        sh_gate_inp: &Option<QMat>,
        h_flat: &[f32],
        n_tok: usize,
        draft_top_k_cap: usize,
        poc: &PocConfig,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
        moe_oracle: Option<&mut CrossLayerRoutingOracle>,
        out_flat: &mut [f32],
        scratch: &mut ForwardScratch,
    ) {
        let d = self.dim;
        let eff_top_k = if draft_top_k_cap > 0 {
            draft_top_k_cap.min(top_k).max(1)
        } else if poc.moe_max_k > 0 {
            poc.moe_max_k.min(top_k).max(1)
        } else {
            top_k
        };
        out_flat[..n_tok * d].fill(0.0);
        let caps = simd::cpu_caps();
        let avx2 = caps.avx2_fma && caps.f16c;

        ensure_len(&mut scratch.moe_r, n_tok * n_exp);
        self.matmul_batch(router, h_flat, n_tok, &mut scratch.moe_r[..n_tok * n_exp]);
        if let Some(rb) = router_b.as_ref() {
            for t in 0..n_tok {
                add_bias(&mut scratch.moe_r[t * n_exp..(t + 1) * n_exp], rb);
            }
        }

        // Route all tokens -> eff_top_k `(exp_id, weight)` pairs:
        // Supports Softmax (Qwen3/Mixtral), SOFTMAX_WEIGHT (gating_func==3: top-k then softmax),
        // and Sigmoid + exp_probs_b + exp_scale (MiniCPM5 / Nemotron-H / DeepSeek-V3)
        // + optional Adaptive Entropy-Coupled Mass Pruning (`poc.moe_mass_tau`)
        let use_mass_prune =
            draft_top_k_cap == 0 && poc.moe_mass_tau > 0.0 && poc.moe_mass_tau < 0.999 && eff_top_k > 2;
        let min_keep_k = (eff_top_k / 2).max(2);
        let mut routed: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n_tok);
        for t in 0..n_tok {
            let rl = &mut scratch.moe_r[t * n_exp..(t + 1) * n_exp];
            let mut probs: Vec<(usize, f32)> = if use_sigmoid {
                let mut scored: Vec<(usize, f32, f32)> = Vec::with_capacity(n_exp);
                if let Some(epb) = exp_probs_b.as_ref() {
                    for e in 0..n_exp {
                        let p = 1.0f32 / (1.0f32 + (-rl[e]).exp());
                        scored.push((e, p + epb[e], p));
                    }
                } else {
                    for e in 0..n_exp {
                        let p = 1.0f32 / (1.0f32 + (-rl[e]).exp());
                        scored.push((e, p, p));
                    }
                }
                scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                scored.truncate(eff_top_k);
                scored.into_iter().map(|(e, _, p)| (e, p)).collect()
            } else if gating_func == 3 {
                // SOFTMAX_WEIGHT: select top-k on raw logits first, then softmax over top-k
                let mut top: Vec<(usize, f32)> = rl.iter().copied().enumerate().collect();
                if eff_top_k < top.len() {
                    top.select_nth_unstable_by(eff_top_k, |a, b| b.1.total_cmp(&a.1));
                    top.truncate(eff_top_k);
                }
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let m = top.first().map(|x| x.1).unwrap_or(0.0);
                let mut s = 0.0f32;
                for p in &mut top {
                    p.1 = (p.1 - m).exp();
                    s += p.1;
                }
                if s > 0.0 {
                    let inv = 1.0 / s;
                    for p in &mut top {
                        p.1 *= inv;
                    }
                }
                top
            } else if exp_probs_b.is_none() && norm_weights && !use_mass_prune && eff_top_k < n_exp {
                // Single-pass top-k selection on raw logits + softmax ONLY over winners (mathematically identical
                // because softmax is monotonic and renormalized to sum = 1 over the top-k!).
                let mut top: Vec<(usize, f32)> = rl.iter().copied().enumerate().collect();
                top.select_nth_unstable_by(eff_top_k, |a, b| b.1.total_cmp(&a.1));
                top.truncate(eff_top_k);
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let m = top[0].1;
                for p in &mut top {
                    p.1 = (p.1 - m).exp();
                }
                top
            } else {
                simd::softmax_inplace(rl);
                if let Some(epb) = exp_probs_b.as_ref() {
                    let mut scored: Vec<(usize, f32, f32)> = (0..n_exp)
                        .map(|e| (e, rl[e] + epb[e], rl[e]))
                        .collect();
                    if eff_top_k < scored.len() {
                        scored.select_nth_unstable_by(eff_top_k, |a, b| b.1.total_cmp(&a.1));
                        scored.truncate(eff_top_k);
                    }
                    scored.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    scored.into_iter().map(|(e, _, p)| (e, p)).collect()
                } else {
                    let mut p: Vec<(usize, f32)> = rl.iter().copied().enumerate().collect();
                    if eff_top_k < p.len() {
                        p.select_nth_unstable_by(eff_top_k, |a, b| b.1.total_cmp(&a.1));
                        p.truncate(eff_top_k);
                    }
                    p.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    p
                }
            };
            if use_mass_prune {
                let tot_m: f32 = probs.iter().map(|p| p.1).sum();
                let top0 = probs[0].1;
                let mut cum = 0.0f32;
                let mut keep = 0usize;
                for (i, &(_, w)) in probs.iter().enumerate() {
                    cum += w;
                    keep = i + 1;
                    if keep >= min_keep_k && cum >= poc.moe_mass_tau * tot_m && w < 0.35 * top0 {
                        break;
                    }
                }
                probs.truncate(keep);
            }
            if norm_weights {
                let s: f32 = probs.iter().map(|p| p.1).sum();
                if s > 0.0 {
                    let inv = exp_scale / (s + 1e-20);
                    for p in &mut probs {
                        p.1 *= inv;
                    }
                }
            } else if (exp_scale - 1.0).abs() > 1e-6 {
                for p in &mut probs {
                    p.1 *= exp_scale;
                }
            }
            scratch.moe_exp_sum += probs.len();
            scratch.moe_exp_calls += 1;
            routed.push(probs);
        }

        if n_tok == 1 {
            let probs = &routed[0];
            let k_cnt = probs.len();
            if k_cnt > 0 && layer_idx >= 0 && moe_oracle.is_some() {
                scratch.oracle_active_eids.clear();
                for &(eid, _) in probs {
                    scratch.oracle_active_eids.push(eid);
                }
                self.apply_oracle_route_and_prefetch(
                    layer_idx as usize,
                    probs[0].0,
                    moe_oracle,
                    poc,
                    scratch,
                );
            }

            // ZERO-COPY FUSED SINGLE-STREAM CUDA GPU MoE BURST:
            // When this layer's experts are pinned in VRAM, executes ALL k_cnt experts (Gate + Up + SiLU*Up + Down + AXPY)
            // completely on GPU with ONE 8KB upload and ONE 8KB download!
            let mut gpu_done = false;
            if self.tensor_scales.is_empty() && self.act == ActKind::Silu && k_cnt > 0 {
                if let (Some(cc), Some(ge), Some(ue)) = (self.cuda(), gate_exps.as_ref(), up_exps.as_ref()) {
                    if let Some((rt_m, dg, du, dd)) = cc.get_triple_rt(
                        ge.cache_key(),
                        ue.cache_key(),
                        down_exps.cache_key(),
                    ) {
                        let mut jobs: Vec<(u64, u64, u64, f32)> = Vec::with_capacity(k_cnt);
                        for &(eid, w) in probs {
                            jobs.push((
                                dg + (eid * exp_gate_stride) as u64,
                                du + (eid * exp_up_stride) as u64,
                                dd + (eid * exp_down_stride) as u64,
                                w,
                            ));
                        }
                        if rt_m.moe_burst_resident(
                            &h_flat[..d],
                            d,
                            exp_ff,
                            ge.dtype,
                            ue.dtype,
                            down_exps.dtype,
                            &jobs,
                            &mut out_flat[..d],
                        ) {
                            gpu_done = true;
                        }
                    }
                }
            } else if self.tensor_scales.is_empty() && self.act == ActKind::Relu2 && gate_exps.is_none() && k_cnt > 0 {
                if let (Some(cc), Some(ue)) = (self.cuda(), up_exps.as_ref()) {
                    if let Some((rt_m, du, dd)) = cc.get_pair_rt(
                        ue.cache_key(),
                        down_exps.cache_key(),
                    ) {
                        let mut jobs_r2: Vec<(u64, u64, f32)> = Vec::with_capacity(k_cnt);
                        for &(eid, w) in probs {
                            jobs_r2.push((
                                du + (eid * exp_up_stride) as u64,
                                dd + (eid * exp_down_stride) as u64,
                                w,
                            ));
                        }
                        if rt_m.moe_relu2_burst_resident(
                            &h_flat[..d],
                            d,
                            exp_ff,
                            ue.dtype,
                            down_exps.dtype,
                            0.0,
                            &jobs_r2,
                            &mut out_flat[..d],
                        ) {
                            gpu_done = true;
                        }
                    }
                }
            }

            if !gpu_done {
                // 100%-CORE GSS TILE-PARALLEL ZERO-ALLOC CPU MoE DECODE:
                // + Win32 PrefetchVirtualMemory async DMA prefetch of active `down_exps` during Gate+Up compute!
                if poc.win_prefetch && k_cnt > 0 {
                    let mut pf = [(0usize, 0usize, 0usize); 16];
                    let n_pf = k_cnt.min(16);
                    for i in 0..n_pf {
                        pf[i] = (
                            down_exps.shard as usize,
                            down_exps.off + probs[i].0 * exp_down_stride,
                            exp_down_stride,
                        );
                    }
                    self.mmap.prefetch_multi_shard_ranges(&pf[..n_pf]);
                }
                let h = &h_flat[..d];
                let primary_mat = gate_up_exps
                    .as_ref()
                    .or(gate_exps.as_ref())
                    .or(up_exps.as_ref());
                let primary_dtype = primary_mat.map(|m| m.dtype).unwrap_or(12);
                let primary_had = primary_mat.map_or(false, |m| m.hadamard_folded || m.dtype == 143);
                let mut h_had_buf = Vec::new();
                let h_eff = if primary_had {
                    if let Some(ref hc) = self.hadamard {
                        if hc.apply_if_matching(h, &mut h_had_buf) {
                            &h_had_buf[..]
                        } else {
                            h
                        }
                    } else {
                        h
                    }
                } else {
                    h
                };
                let act_in = simd_q8::prepare_act(primary_dtype, h_eff);
                let act_up_opt = match (gate_exps, up_exps) {
                    (Some(ge), Some(ue)) if ue.dtype != ge.dtype => {
                        let hu = if (ue.hadamard_folded || ue.dtype == 143) && !h_had_buf.is_empty() {
                            &h_had_buf[..]
                        } else {
                            h
                        };
                        Some(simd_q8::prepare_act(ue.dtype, hu))
                    }
                    _ => None,
                };

                ensure_len(&mut scratch.moe_e_outs, k_cnt * d);
                ensure_len(&mut scratch.moe_g_slab, k_cnt * exp_ff);
                if gate_up_exps.is_some() {
                    ensure_len(&mut scratch.moe_gu_slab, k_cnt * exp_ff * 2);
                } else if gate_exps.is_some() {
                    ensure_len(&mut scratch.moe_u_slab, k_cnt * exp_ff);
                }
                let e_outs_ptr = scratch.moe_e_outs.as_mut_ptr() as usize;
                let g_slab_ptr = scratch.moe_g_slab.as_mut_ptr() as usize;
                let u_slab_ptr = scratch.moe_u_slab.as_mut_ptr() as usize;
                let gu_slab_ptr = scratch.moe_gu_slab.as_mut_ptr() as usize;

                if let Some(gu) = gate_up_exps {
                    let gu_all = gu.slice_shards(&self.mmap);
                    let gu_rows = exp_ff * 2;
                    let total_gu = k_cnt * gu_rows;
                    let gu_rb = simd_q8::row_byte_size(gu.dtype, d).unwrap_or(0);
                    simd::parallel_rows(total_gu, |g0, g1| {
                        let mut cur = g0;
                        while cur < g1 {
                            let ki = cur / gu_rows;
                            let r0 = cur % gu_rows;
                            let r1 = (r0 + (g1 - cur)).min(gu_rows);
                            let eid = probs[ki].0;
                            let raw_gu = &gu_all[eid * exp_gu_stride..(eid + 1) * exp_gu_stride];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (gu_slab_ptr as *mut f32).add(ki * gu_rows + r0),
                                    r1 - r0,
                                )
                            };
                            simd_q8::matvec_prepared_serial(
                                gu.dtype,
                                &raw_gu[r0 * gu_rb..r1 * gu_rb],
                                &act_in,
                                r1 - r0,
                                d,
                                dst,
                                avx2,
                            );
                            cur += r1 - r0;
                        }
                    });
                    for ki in 0..k_cnt {
                        let eid = probs[ki].0;
                        let gu_s = &mut scratch.moe_gu_slab[ki * gu_rows..(ki + 1) * gu_rows];
                        self.apply_expert_output_scale(gu, eid, n_exp, gu_rows, gu_s, 1);
                        let g_buf = &mut scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff];
                        g_buf.copy_from_slice(&gu_s[..exp_ff]);
                        apply_act_gated(self.act, g_buf, &gu_s[exp_ff..gu_rows]);
                    }
                } else if let (Some(ge), Some(ue)) = (gate_exps, up_exps) {
                    let g_all = ge.slice_shards(&self.mmap);
                    let u_all = ue.slice_shards(&self.mmap);
                    let total_gu = k_cnt * 2 * exp_ff;
                    let g_rb = simd_q8::row_byte_size(ge.dtype, d).unwrap_or(0);
                    let u_rb = simd_q8::row_byte_size(ue.dtype, d).unwrap_or(0);
                    let au = act_up_opt.as_ref().unwrap_or(&act_in);
                    simd::parallel_rows(total_gu, |g0, g1| {
                        let mut cur = g0;
                        while cur < g1 {
                            let slot = cur / exp_ff;
                            let ki = slot >> 1;
                            let is_up = (slot & 1) == 1;
                            let r0 = cur % exp_ff;
                            let r1 = (r0 + (g1 - cur)).min(exp_ff);
                            let eid = probs[ki].0;
                            if !is_up {
                                let raw_g = &g_all[eid * exp_gate_stride..(eid + 1) * exp_gate_stride];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (g_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                                        r1 - r0,
                                    )
                                };
                                simd_q8::matvec_prepared_serial(
                                    ge.dtype,
                                    &raw_g[r0 * g_rb..r1 * g_rb],
                                    &act_in,
                                    r1 - r0,
                                    d,
                                    dst,
                                    avx2,
                                );
                            } else {
                                let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        (u_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                                        r1 - r0,
                                    )
                                };
                                simd_q8::matvec_prepared_serial(
                                    ue.dtype,
                                    &raw_u[r0 * u_rb..r1 * u_rb],
                                    au,
                                    r1 - r0,
                                    d,
                                    dst,
                                    avx2,
                                );
                            }
                            cur += r1 - r0;
                        }
                    });
                    if !self.tensor_scales.is_empty() {
                        for ki in 0..k_cnt {
                            let eid = probs[ki].0;
                            self.apply_expert_output_scale(
                                ge,
                                eid,
                                n_exp,
                                exp_ff,
                                &mut scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff],
                                1,
                            );
                            self.apply_expert_output_scale(
                                ue,
                                eid,
                                n_exp,
                                exp_ff,
                                &mut scratch.moe_u_slab[ki * exp_ff..(ki + 1) * exp_ff],
                                1,
                            );
                        }
                    }
                    apply_act_gated(
                        self.act,
                        &mut scratch.moe_g_slab[..k_cnt * exp_ff],
                        &scratch.moe_u_slab[..k_cnt * exp_ff],
                    );
                } else if let Some(ue) = up_exps {
                    // Gate-less MoE (e.g. Nemotron-H ReLU^2 MoE)
                    let u_all = ue.slice_shards(&self.mmap);
                    let total_u = k_cnt * exp_ff;
                    let u_rb = simd_q8::row_byte_size(ue.dtype, d).unwrap_or(0);
                    simd::parallel_rows(total_u, |g0, g1| {
                        let mut cur = g0;
                        while cur < g1 {
                            let ki = cur / exp_ff;
                            let r0 = cur % exp_ff;
                            let r1 = (r0 + (g1 - cur)).min(exp_ff);
                            let eid = probs[ki].0;
                            let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (g_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                                    r1 - r0,
                                )
                            };
                            simd_q8::matvec_prepared_serial(
                                ue.dtype,
                                &raw_u[r0 * u_rb..r1 * u_rb],
                                &act_in,
                                r1 - r0,
                                d,
                                dst,
                                avx2,
                            );
                            cur += r1 - r0;
                        }
                    });
                    if !self.tensor_scales.is_empty() {
                        for ki in 0..k_cnt {
                            self.apply_expert_output_scale(
                                ue,
                                probs[ki].0,
                                n_exp,
                                exp_ff,
                                &mut scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff],
                                1,
                            );
                        }
                    }
                    apply_act_nogate(self.act, &mut scratch.moe_g_slab[..k_cnt * exp_ff]);
                }

                let mid_acts: Vec<simd_q8::QuantAct<'_>> = (0..k_cnt)
                    .map(|ki| {
                        simd_q8::prepare_act(
                            down_exps.dtype,
                            &scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff],
                        )
                    })
                    .collect();
                let d_all = down_exps.slice_shards(&self.mmap);
                let d_rb = simd_q8::row_byte_size(down_exps.dtype, exp_ff).unwrap_or(0);
                let total_down = k_cnt * d;
                simd::parallel_rows(total_down, |g0, g1| {
                    let mut cur = g0;
                    while cur < g1 {
                        let ki = cur / d;
                        let r0 = cur % d;
                        let r1 = (r0 + (g1 - cur)).min(d);
                        let eid = probs[ki].0;
                        let raw_d = &d_all[eid * exp_down_stride..(eid + 1) * exp_down_stride];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (e_outs_ptr as *mut f32).add(ki * d + r0),
                                r1 - r0,
                            )
                        };
                        simd_q8::matvec_prepared_serial(
                            down_exps.dtype,
                            &raw_d[r0 * d_rb..r1 * d_rb],
                            &mid_acts[ki],
                            r1 - r0,
                            exp_ff,
                            dst,
                            avx2,
                        );
                        cur += r1 - r0;
                    }
                });
                for (ki, &(eid, w)) in probs.iter().enumerate() {
                    let e_out = &mut scratch.moe_e_outs[ki * d..(ki + 1) * d];
                    self.apply_expert_output_scale(down_exps, eid, n_exp, d, e_out, 1);
                    simd::axpy_f32(&mut out_flat[..d], e_out, w);
                }
            }
        } else {
            // HYBRID LAYER-MAJOR EXPERT-GROUPED PREFILL:
            // - GPU fast-path for VRAM-resident experts (batch M GEMM per active expert!)
            // - CPU Light experts (m <= 3): ALL dispatched in ONE single parallel_rows barrier
            // - CPU Heavy experts (m >= 4): Full-thread weight-reuse Batch GEMM
            let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
            for (t, probs) in routed.iter().enumerate() {
                for &(eid, w) in probs {
                    buckets[eid].push((t, w));
                }
            }

            // If this layer's experts are resident on CUDA GPU, execute batched expert GEMM directly on GPU!
            let gpu_prefill_done = if !self.tensor_scales.is_empty() {
                false
            } else if let (Some(cc), Some(ge), Some(ue)) =
                (self.cuda(), gate_exps.as_ref(), up_exps.as_ref())
            {
                if let Some((rt_m, dg, du, dd)) = cc.get_triple_rt(
                    ge.cache_key(),
                    ue.cache_key(),
                    down_exps.cache_key(),
                ) {
                    let mut x_sub: Vec<f32> = Vec::new();
                    let mut mid: Vec<f32> = Vec::new();
                    let mut u_b: Vec<f32> = Vec::new();
                    let mut y_sub: Vec<f32> = Vec::new();
                    let mut ok = true;
                    for (eid, members) in buckets.iter().enumerate() {
                        let m = members.len();
                        if m == 0 {
                            continue;
                        }
                        x_sub.resize(m * d, 0.0);
                        for (j, &(t, _)) in members.iter().enumerate() {
                            x_sub[j * d..(j + 1) * d].copy_from_slice(&h_flat[t * d..(t + 1) * d]);
                        }
                        mid.resize(m * exp_ff, 0.0);
                        u_b.resize(m * exp_ff, 0.0);
                        y_sub.resize(m * d, 0.0);
                        if !rt_m.matmul_resident(ge.dtype, dg + (eid * exp_gate_stride) as u64, &x_sub, m, exp_ff, d, &mut mid)
                            || !rt_m.matmul_resident(ue.dtype, du + (eid * exp_up_stride) as u64, &x_sub, m, exp_ff, d, &mut u_b)
                        {
                            ok = false;
                            break;
                        }
                        apply_act_gated(self.act, &mut mid, &u_b);
                        if !rt_m.matmul_resident(down_exps.dtype, dd + (eid * exp_down_stride) as u64, &mid, m, d, exp_ff, &mut y_sub) {
                            ok = false;
                            break;
                        }
                        for (j, &(t, w)) in members.iter().enumerate() {
                            simd::axpy_f32(&mut out_flat[t * d..(t + 1) * d], &y_sub[j * d..(j + 1) * d], w);
                        }
                    }
                    if !ok {
                        out_flat[..n_tok * d].fill(0.0);
                    }
                    ok
                } else {
                    false
                }
            } else {
                false
            };

            if !gpu_prefill_done {
                let mut light_jobs: Vec<(usize, usize, usize)> = Vec::new();
                let mut light_total_m = 0usize;
                let mut heavy_eids: Vec<usize> = Vec::new();
                for (eid, members) in buckets.iter().enumerate() {
                    let m = members.len();
                    if m == 0 {
                        continue;
                    }
                    if m <= 3 {
                        light_jobs.push((eid, light_total_m, m));
                        light_total_m += m;
                    } else {
                        heavy_eids.push(eid);
                    }
                }
                // Pre-quantize h_flat[0..n_tok] ONCE for ALL MoE experts (eliminates 2*top_k redundant quantizations & x_sub copies!)
                let exp_in_mat = gate_up_exps
                    .as_ref()
                    .or(gate_exps.as_ref())
                    .or(up_exps.as_ref());
                let exp_in_dt = exp_in_mat.map(|g| g.dtype).unwrap_or(0);
                let exp_in_had = exp_in_mat.map_or(false, |g| g.hadamard_folded || g.dtype == 143);
                let same_gu_family = match (gate_exps, up_exps) {
                    (Some(ge), Some(ue)) => {
                        let qfam = |dt: u32| match dt {
                            2 | 3 | 6 | 7 | 8 | 20 | 39 | 40 => 1u8,
                            10 | 11 | 12 | 13 | 14 => 2u8,
                            _ => 0u8,
                        };
                        qfam(ge.dtype) == qfam(ue.dtype)
                    }
                    _ => true,
                };
                let mut h_had_batch: Vec<Vec<f32>> = Vec::new();
                if exp_in_had {
                    if let Some(ref hc) = self.hadamard {
                        h_had_batch.reserve(n_tok);
                        for t in 0..n_tok {
                            let mut dst = Vec::new();
                            if hc.apply_if_matching(&h_flat[t * d..(t + 1) * d], &mut dst) {
                                h_had_batch.push(dst);
                            } else {
                                h_had_batch.clear();
                                break;
                            }
                        }
                    }
                }
                let pre_h_acts: Vec<simd_q8::QuantAct<'_>> = (0..n_tok)
                    .map(|t| {
                        let slice = if h_had_batch.len() == n_tok {
                            &h_had_batch[t][..]
                        } else {
                            &h_flat[t * d..(t + 1) * d]
                        };
                        simd_q8::prepare_act(exp_in_dt, slice)
                    })
                    .collect();

                let gu_all_opt = gate_up_exps.as_ref().map(|m| m.slice_shards(&self.mmap));
                let g_all_opt = gate_exps.as_ref().map(|m| m.slice_shards(&self.mmap));
                let u_all_opt = up_exps.as_ref().map(|m| m.slice_shards(&self.mmap));
                let d_all = down_exps.slice_shards(&self.mmap);

                if !light_jobs.is_empty() {
                    ensure_len(&mut scratch.moe_e_outs, light_total_m * d);
                    let out_slab_ptr = scratch.moe_e_outs.as_mut_ptr() as usize;
                    let n_light = light_jobs.len();
                    let act = self.act;
                    simd::parallel_rows(n_light, |j0, j1| {
                        let mut act_refs: Vec<&simd_q8::QuantAct<'_>> = Vec::with_capacity(4);
                        let mut x_sub = Vec::with_capacity(3 * d);
                        let mut mid = Vec::with_capacity(3 * exp_ff);
                        let mut aux = Vec::with_capacity(3 * exp_ff * 2);
                        for ji in j0..j1 {
                            let (eid, slot_off, m) = light_jobs[ji];
                            let members = &buckets[eid];
                            act_refs.clear();
                            for &(t, _) in members.iter() {
                                act_refs.push(&pre_h_acts[t]);
                            }
                            mid.resize(m * exp_ff, 0.0);
                            if let (Some(gu), Some(gu_all)) = (gate_up_exps, gu_all_opt) {
                                let raw_gu = &gu_all[eid * exp_gu_stride..(eid + 1) * exp_gu_stride];
                                aux.resize(m * exp_ff * 2, 0.0);
                                simd_q8::matmul_prepared_batch_serial(gu.dtype, raw_gu, &act_refs, exp_ff * 2, d, &mut aux, avx2);
                                self.apply_expert_output_scale(gu, eid, n_exp, exp_ff * 2, &mut aux, m);
                                for j in 0..m {
                                    let base = j * exp_ff * 2;
                                    let dst_j = &mut mid[j * exp_ff..(j + 1) * exp_ff];
                                    dst_j.copy_from_slice(&aux[base..base + exp_ff]);
                                    apply_act_gated(act, dst_j, &aux[base + exp_ff..base + exp_ff * 2]);
                                }
                            } else if let (Some(ge), Some(ue), Some(g_all), Some(u_all)) = (gate_exps, up_exps, g_all_opt, u_all_opt) {
                                let raw_g = &g_all[eid * exp_gate_stride..(eid + 1) * exp_gate_stride];
                                let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                                aux.resize(m * exp_ff, 0.0);
                                simd_q8::matmul_prepared_batch_serial(ge.dtype, raw_g, &act_refs, exp_ff, d, &mut mid, avx2);
                                if same_gu_family {
                                    simd_q8::matmul_prepared_batch_serial(ue.dtype, raw_u, &act_refs, exp_ff, d, &mut aux, avx2);
                                } else {
                                    x_sub.resize(m * d, 0.0);
                                    for (j, &(t, _)) in members.iter().enumerate() {
                                        x_sub[j * d..(j + 1) * d].copy_from_slice(&h_flat[t * d..(t + 1) * d]);
                                    }
                                    simd_q8::matmul_quant_batch_serial(ue.dtype, raw_u, &x_sub, m, exp_ff, d, &mut aux, avx2);
                                }
                                if !self.tensor_scales.is_empty() {
                                    self.apply_expert_output_scale(ge, eid, n_exp, exp_ff, &mut mid, m);
                                    self.apply_expert_output_scale(ue, eid, n_exp, exp_ff, &mut aux, m);
                                }
                                apply_act_gated(act, &mut mid, &aux);
                            } else if let (Some(ue), Some(u_all)) = (up_exps, u_all_opt) {
                                let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                                simd_q8::matmul_prepared_batch_serial(ue.dtype, raw_u, &act_refs, exp_ff, d, &mut mid, avx2);
                                self.apply_expert_output_scale(ue, eid, n_exp, exp_ff, &mut mid, m);
                                apply_act_nogate(act, &mut mid);
                            }
                            let raw_d = &d_all[eid * exp_down_stride..(eid + 1) * exp_down_stride];
                            let y_dst = unsafe {
                                std::slice::from_raw_parts_mut((out_slab_ptr as *mut f32).add(slot_off * d), m * d)
                            };
                            simd_q8::matmul_quant_batch_serial(down_exps.dtype, raw_d, &mid, m, d, exp_ff, y_dst, avx2);
                            self.apply_expert_output_scale(down_exps, eid, n_exp, d, y_dst, m);
                        }
                    });
                    for &(eid, slot_off, _) in &light_jobs {
                        for (j, &(t, w)) in buckets[eid].iter().enumerate() {
                            let y_src = &scratch.moe_e_outs[(slot_off + j) * d..(slot_off + j + 1) * d];
                            simd::axpy_f32(&mut out_flat[t * d..(t + 1) * d], y_src, w);
                        }
                    }
                }

                for eid in heavy_eids {
                    let members = &buckets[eid];
                    let m = members.len();
                    let act_refs: Vec<&simd_q8::QuantAct<'_>> = members.iter().map(|&(t, _)| &pre_h_acts[t]).collect();
                    let mut mid = vec![0.0f32; m * exp_ff];
                    if let (Some(gu), Some(gu_all)) = (gate_up_exps, gu_all_opt) {
                        let raw_gu = &gu_all[eid * exp_gu_stride..(eid + 1) * exp_gu_stride];
                        let mut gu_b = vec![0.0f32; m * exp_ff * 2];
                        simd_q8::matmul_prepared_batch_into(gu.dtype, raw_gu, &act_refs, exp_ff * 2, d, &mut gu_b);
                        self.apply_expert_output_scale(gu, eid, n_exp, exp_ff * 2, &mut gu_b, m);
                        for j in 0..m {
                            let base = j * exp_ff * 2;
                            let dst_j = &mut mid[j * exp_ff..(j + 1) * exp_ff];
                            dst_j.copy_from_slice(&gu_b[base..base + exp_ff]);
                            apply_act_gated(self.act, dst_j, &gu_b[base + exp_ff..base + exp_ff * 2]);
                        }
                    } else if let (Some(ge), Some(ue), Some(g_all), Some(u_all)) = (gate_exps, up_exps, g_all_opt, u_all_opt) {
                        let raw_g = &g_all[eid * exp_gate_stride..(eid + 1) * exp_gate_stride];
                        let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                        let mut u_b = vec![0.0f32; m * exp_ff];
                        simd_q8::matmul_prepared_batch_into(ge.dtype, raw_g, &act_refs, exp_ff, d, &mut mid);
                        if same_gu_family {
                            simd_q8::matmul_prepared_batch_into(ue.dtype, raw_u, &act_refs, exp_ff, d, &mut u_b);
                        } else {
                            let mut x_sub = vec![0.0f32; m * d];
                            for (j, &(t, _)) in members.iter().enumerate() {
                                x_sub[j * d..(j + 1) * d].copy_from_slice(&h_flat[t * d..(t + 1) * d]);
                            }
                            simd_q8::matmul_quant_batch_into(ue.dtype, raw_u, &x_sub, m, exp_ff, d, &mut u_b);
                        }
                        if !self.tensor_scales.is_empty() {
                            self.apply_expert_output_scale(ge, eid, n_exp, exp_ff, &mut mid, m);
                            self.apply_expert_output_scale(ue, eid, n_exp, exp_ff, &mut u_b, m);
                        }
                        apply_act_gated(self.act, &mut mid, &u_b);
                    } else if let (Some(ue), Some(u_all)) = (up_exps, u_all_opt) {
                        let raw_u = &u_all[eid * exp_up_stride..(eid + 1) * exp_up_stride];
                        simd_q8::matmul_prepared_batch_into(ue.dtype, raw_u, &act_refs, exp_ff, d, &mut mid);
                        self.apply_expert_output_scale(ue, eid, n_exp, exp_ff, &mut mid, m);
                        apply_act_nogate(self.act, &mut mid);
                    }
                    let raw_d = &d_all[eid * exp_down_stride..(eid + 1) * exp_down_stride];
                    let mut y_sub = vec![0.0f32; m * d];
                    simd_q8::matmul_quant_batch_into(down_exps.dtype, raw_d, &mid, m, d, exp_ff, &mut y_sub);
                    self.apply_expert_output_scale(down_exps, eid, n_exp, d, &mut y_sub, m);
                    for (j, &(t, w)) in members.iter().enumerate() {
                        simd::axpy_f32(&mut out_flat[t * d..(t + 1) * d], &y_sub[j * d..(j + 1) * d], w);
                    }
                }
            }
        }

        if let (Some(su), Some(sd)) = (sh_u, sh_d) {
            let sff = su.rows;
            ensure_len(&mut scratch.g_buf, n_tok * sff);
            ensure_len(&mut scratch.moe_e_outs, n_tok * d);
            if let Some(sg) = sh_g {
                ensure_len(&mut scratch.u_buf, n_tok * sff);
                let mut gpu_sh = false;
                if n_tok == 1 && self.tensor_scales.is_empty() {
                    if let Some(cc) = self.cuda() {
                        if let Some((rt_s, dg, du)) = cc.get_pair_rt(sg.cache_key(), su.cache_key()) {
                            gpu_sh = rt_s.matvec_multi_resident(&h_flat[..d], d, &mut [
                                (sg.dtype, dg, sff, &mut scratch.g_buf[..sff]),
                                (su.dtype, du, sff, &mut scratch.u_buf[..sff]),
                            ]);
                        }
                    }
                }
                if !gpu_sh {
                    if n_tok == 1 && self.tensor_scales.is_empty() && self.dim > 256 && self.hadamard.is_none() && !sg.hadamard_folded && !su.hadamard_folded {
                        simd_q8::matvec_multi_quant_q8_into(&h_flat[..d], d, &mut [
                            (sg.dtype, sg.slice_shards(&self.mmap), sff, &mut scratch.g_buf[..sff]),
                            (su.dtype, su.slice_shards(&self.mmap), sff, &mut scratch.u_buf[..sff]),
                        ]);
                    } else {
                        self.matmul_batch(sg, h_flat, n_tok, &mut scratch.g_buf[..n_tok * sff]);
                        self.matmul_batch(su, h_flat, n_tok, &mut scratch.u_buf[..n_tok * sff]);
                    }
                }
                if !loras.is_empty() {
                    let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                    crate::native_lora::apply_lora_stack_with_dora(loras, dr, layer_idx, crate::native_lora::LoraProj::Gate, h_flat, n_tok, &mut scratch.g_buf[..n_tok * sff], &mut scratch.lora_tmp);
                    crate::native_lora::apply_lora_stack_with_dora(loras, dr, layer_idx, crate::native_lora::LoraProj::Up, h_flat, n_tok, &mut scratch.u_buf[..n_tok * sff], &mut scratch.lora_tmp);
                }
                apply_act_gated(self.act, &mut scratch.g_buf[..n_tok * sff], &scratch.u_buf[..n_tok * sff]);
            } else {
                self.matmul_batch(su, h_flat, n_tok, &mut scratch.g_buf[..n_tok * sff]);
                if !loras.is_empty() {
                    let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                    crate::native_lora::apply_lora_stack_with_dora(loras, dr, layer_idx, crate::native_lora::LoraProj::Up, h_flat, n_tok, &mut scratch.g_buf[..n_tok * sff], &mut scratch.lora_tmp);
                }
                apply_act_nogate(self.act, &mut scratch.g_buf[..n_tok * sff]);
            }
            self.matmul_batch(sd, &scratch.g_buf[..n_tok * sff], n_tok, &mut scratch.moe_e_outs[..n_tok * d]);
            if !loras.is_empty() {
                let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                crate::native_lora::apply_lora_stack_with_dora(loras, dr, layer_idx, crate::native_lora::LoraProj::Down, &scratch.g_buf[..n_tok * sff], n_tok, &mut scratch.moe_e_outs[..n_tok * d], &mut scratch.lora_tmp);
            }
            if let Some(sg_in) = sh_gate_inp {
                let mut sg_out = vec![0.0f32; n_tok];
                self.matmul_batch(sg_in, h_flat, n_tok, &mut sg_out);
                for t in 0..n_tok {
                    let g = 1.0f32 / (1.0f32 + (-sg_out[t]).exp());
                    simd::axpy_f32(
                        &mut out_flat[t * d..(t + 1) * d],
                        &scratch.moe_e_outs[t * d..(t + 1) * d],
                        g,
                    );
                }
            } else {
                simd::add_inplace_f32(&mut out_flat[..n_tok * d], &scratch.moe_e_outs[..n_tok * d]);
            }
        }
    }

    /// Single-token 14T AVX2+FMA+Q8xQ8 CPU routed MoE evaluator invoked directly by
    /// `CudaRuntime::resident_forward_batch` on `CudaResFfn::MoeCpuFallback` layers!
    /// Router + Top-K + Shared Expert already execute on GPU (with Shared Expert overlapping in parallel!).
    fn eval_cpu_moe_experts_one(
        &self,
        layer_idx: usize,
        h: &[f32],
        ids: &[u32],
        wts: &[f32],
        out: &mut [f32],
        moe_oracle: Option<&mut CrossLayerRoutingOracle>,
        poc: &PocConfig,
        scratch: &mut ForwardScratch,
    ) -> bool {
        let Some(blk) = self.blks.get(layer_idx) else {
            return false;
        };
        let FfnKind::Moe {
            gate_up_exps,
            gate_exps,
            up_exps,
            down_exps,
            exp_gu_stride,
            exp_gate_stride,
            exp_up_stride,
            exp_down_stride,
            exp_ff,
            n_exp,
            ..
        } = &blk.ffn
        else {
            return false;
        };
        let d = self.dim;
        let k_cnt = ids.len().min(wts.len());
        if k_cnt == 0 || h.len() < d || out.len() < d {
            return false;
        }
        for &eid in &ids[..k_cnt] {
            if (eid as usize) >= *n_exp {
                return false;
            }
        }
        if moe_oracle.is_some() {
            scratch.oracle_active_eids.clear();
            for &eid in &ids[..k_cnt] {
                scratch.oracle_active_eids.push(eid as usize);
            }
            self.apply_oracle_route_and_prefetch(
                layer_idx,
                ids[0] as usize,
                moe_oracle,
                poc,
                scratch,
            );
        }
        let avx2 = simd::cpu_caps().avx2_fma;
        let exp_ff = *exp_ff;
        let primary_mat = gate_up_exps
            .as_ref()
            .or(gate_exps.as_ref())
            .or(up_exps.as_ref());
        let primary_dtype = primary_mat.map(|m| m.dtype).unwrap_or(0);
        let primary_had = primary_mat.map_or(false, |m| m.hadamard_folded || m.dtype == 143);
        let mut h_had_buf = Vec::new();
        let h_eff = if primary_had {
            if let Some(ref hc) = self.hadamard {
                if hc.apply_if_matching(&h[..d], &mut h_had_buf) {
                    &h_had_buf[..]
                } else {
                    &h[..d]
                }
            } else {
                &h[..d]
            }
        } else {
            &h[..d]
        };
        let act_in = simd_q8::prepare_act(primary_dtype, h_eff);
        let act_up_opt = match (gate_exps.as_ref(), up_exps.as_ref()) {
            (Some(ge), Some(ue)) if ue.dtype != ge.dtype => {
                let hu = if (ue.hadamard_folded || ue.dtype == 143) && !h_had_buf.is_empty() {
                    &h_had_buf[..]
                } else {
                    &h[..d]
                };
                Some(simd_q8::prepare_act(ue.dtype, hu))
            }
            _ => None,
        };

        ensure_len(&mut scratch.moe_e_outs, k_cnt * d);
        ensure_len(&mut scratch.moe_g_slab, k_cnt * exp_ff);
        if gate_up_exps.is_some() {
            ensure_len(&mut scratch.moe_gu_slab, k_cnt * exp_ff * 2);
        } else if gate_exps.is_some() {
            ensure_len(&mut scratch.moe_u_slab, k_cnt * exp_ff);
        }
        let e_outs_ptr = scratch.moe_e_outs.as_mut_ptr() as usize;
        let g_slab_ptr = scratch.moe_g_slab.as_mut_ptr() as usize;
        let u_slab_ptr = scratch.moe_u_slab.as_mut_ptr() as usize;
        let gu_slab_ptr = scratch.moe_gu_slab.as_mut_ptr() as usize;

        if let Some(gu) = gate_up_exps.as_ref() {
            let gu_all = gu.slice_shards(&self.mmap);
            let gu_rows = exp_ff * 2;
            let total_gu = k_cnt * gu_rows;
            let gu_rb = simd_q8::row_byte_size(gu.dtype, d).unwrap_or(0);
            simd::parallel_rows(total_gu, |g0, g1| {
                let mut cur = g0;
                while cur < g1 {
                    let ki = cur / gu_rows;
                    let r0 = cur % gu_rows;
                    let r1 = (r0 + (g1 - cur)).min(gu_rows);
                    let eid = ids[ki] as usize;
                    let raw_gu = &gu_all[eid * *exp_gu_stride..(eid + 1) * *exp_gu_stride];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (gu_slab_ptr as *mut f32).add(ki * gu_rows + r0),
                            r1 - r0,
                        )
                    };
                    simd_q8::matvec_prepared_serial(gu.dtype, &raw_gu[r0 * gu_rb..r1 * gu_rb], &act_in, r1 - r0, d, dst, avx2);
                    cur += r1 - r0;
                }
            });
            for ki in 0..k_cnt {
                let g_buf = &mut scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff];
                let gu_s = &scratch.moe_gu_slab[ki * gu_rows..(ki + 1) * gu_rows];
                g_buf.copy_from_slice(&gu_s[..exp_ff]);
                apply_act_gated(self.act, g_buf, &gu_s[exp_ff..gu_rows]);
            }
        } else if let (Some(ge), Some(ue)) = (gate_exps.as_ref(), up_exps.as_ref()) {
            let g_all = ge.slice_shards(&self.mmap);
            let u_all = ue.slice_shards(&self.mmap);
            let total_gu = k_cnt * 2 * exp_ff;
            let g_rb = simd_q8::row_byte_size(ge.dtype, d).unwrap_or(0);
            let u_rb = simd_q8::row_byte_size(ue.dtype, d).unwrap_or(0);
            let au = act_up_opt.as_ref().unwrap_or(&act_in);
            simd::parallel_rows(total_gu, |g0, g1| {
                let mut cur = g0;
                while cur < g1 {
                    let slot = cur / exp_ff;
                    let ki = slot >> 1;
                    let is_up = (slot & 1) == 1;
                    let r0 = cur % exp_ff;
                    let r1 = (r0 + (g1 - cur)).min(exp_ff);
                    let eid = ids[ki] as usize;
                    if !is_up {
                        let raw_g = &g_all[eid * *exp_gate_stride..(eid + 1) * *exp_gate_stride];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (g_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                                r1 - r0,
                            )
                        };
                        simd_q8::matvec_prepared_serial(ge.dtype, &raw_g[r0 * g_rb..r1 * g_rb], &act_in, r1 - r0, d, dst, avx2);
                    } else {
                        let raw_u = &u_all[eid * *exp_up_stride..(eid + 1) * *exp_up_stride];
                        let dst = unsafe {
                            std::slice::from_raw_parts_mut(
                                (u_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                                r1 - r0,
                            )
                        };
                        simd_q8::matvec_prepared_serial(ue.dtype, &raw_u[r0 * u_rb..r1 * u_rb], au, r1 - r0, d, dst, avx2);
                    }
                    cur += r1 - r0;
                }
            });
            apply_act_gated(self.act, &mut scratch.moe_g_slab[..k_cnt * exp_ff], &scratch.moe_u_slab[..k_cnt * exp_ff]);
        } else if let Some(ue) = up_exps.as_ref() {
            let u_all = ue.slice_shards(&self.mmap);
            let total_u = k_cnt * exp_ff;
            let u_rb = simd_q8::row_byte_size(ue.dtype, d).unwrap_or(0);
            simd::parallel_rows(total_u, |g0, g1| {
                let mut cur = g0;
                while cur < g1 {
                    let ki = cur / exp_ff;
                    let r0 = cur % exp_ff;
                    let r1 = (r0 + (g1 - cur)).min(exp_ff);
                    let eid = ids[ki] as usize;
                    let raw_u = &u_all[eid * *exp_up_stride..(eid + 1) * *exp_up_stride];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (g_slab_ptr as *mut f32).add(ki * exp_ff + r0),
                            r1 - r0,
                        )
                    };
                    simd_q8::matvec_prepared_serial(ue.dtype, &raw_u[r0 * u_rb..r1 * u_rb], &act_in, r1 - r0, d, dst, avx2);
                    cur += r1 - r0;
                }
            });
            apply_act_nogate(self.act, &mut scratch.moe_g_slab[..k_cnt * exp_ff]);
        } else {
            return false;
        }

        let mid_acts: Vec<simd_q8::QuantAct<'_>> = (0..k_cnt)
            .map(|ki| simd_q8::prepare_act(down_exps.dtype, &scratch.moe_g_slab[ki * exp_ff..(ki + 1) * exp_ff]))
            .collect();
        let d_all = down_exps.slice_shards(&self.mmap);
        let d_rb = simd_q8::row_byte_size(down_exps.dtype, exp_ff).unwrap_or(0);
        let total_down = k_cnt * d;
        simd::parallel_rows(total_down, |g0, g1| {
            let mut cur = g0;
            while cur < g1 {
                let ki = cur / d;
                let r0 = cur % d;
                let r1 = (r0 + (g1 - cur)).min(d);
                let eid = ids[ki] as usize;
                let raw_d = &d_all[eid * *exp_down_stride..(eid + 1) * *exp_down_stride];
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        (e_outs_ptr as *mut f32).add(ki * d + r0),
                        r1 - r0,
                    )
                };
                simd_q8::matvec_prepared_serial(down_exps.dtype, &raw_d[r0 * d_rb..r1 * d_rb], &mid_acts[ki], r1 - r0, exp_ff, dst, avx2);
                cur += r1 - r0;
            }
        });
        for ki in 0..k_cnt {
            simd::axpy_f32(&mut out[..d], &scratch.moe_e_outs[ki * d..(ki + 1) * d], wts[ki]);
        }
        true
    }

    /// Borrow raw `(gate, up, down)` mmap byte slices for one expert `(layer_idx, eid)` for async LFU VRAM promotion.
    #[inline]
    fn get_moe_expert_slices(&self, layer_idx: usize, eid: usize) -> Option<(&[u8], &[u8], &[u8])> {
        let blk = self.blks.get(layer_idx)?;
        let FfnKind::Moe {
            gate_exps: Some(ge),
            up_exps: Some(ue),
            down_exps,
            exp_gate_stride,
            exp_up_stride,
            exp_down_stride,
            n_exp,
            ..
        } = &blk.ffn
        else {
            return None;
        };
        if eid >= *n_exp {
            return None;
        }
        let g_all = ge.slice_shards(&self.mmap);
        let u_all = ue.slice_shards(&self.mmap);
        let d_all = down_exps.slice_shards(&self.mmap);
        let g = &g_all[eid * *exp_gate_stride..(eid + 1) * *exp_gate_stride];
        let u = &u_all[eid * *exp_up_stride..(eid + 1) * *exp_up_stride];
        let d = &d_all[eid * *exp_down_stride..(eid + 1) * *exp_down_stride];
        Some((g, u, d))
    }

    /// Unified Batched Forward Pass (`n_tok >= 1`) supporting M>=2 Weight-Reuse Prefill & Speculative Verification!
    /// Populates `logits_out[t * vocab..(t+1) * vocab]` for all requested logits (or only last token when `all_logits == false`).
    pub fn forward_chunk(
        &self,
        kv: &mut KvCache,
        tok_ids: &[usize],
        start_pos: usize,
        all_logits: bool,
        logits_out: &mut [f32],
    ) {
        let mut scratch = ForwardScratch::default();
        let mut hstates: Vec<HybridLayerState> = self
            .blks
            .iter()
            .map(|b| match &b.attn {
                AttnProj::Mamba2(m2) => HybridLayerState::Mamba2(Mamba2State::new(m2)),
                AttnProj::DeltaNet(dn) => HybridLayerState::DeltaNet(DeltaNetState::new(dn)),
                AttnProj::ShortConv(sc) => HybridLayerState::ShortConv(ShortConvState::new(sc)),
                _ => HybridLayerState::None,
            })
            .collect();
        let poc = PocConfig::default();
        self.forward_chunk_impl(kv, &mut hstates, tok_ids, start_pos, all_logits, true, 0, &poc, &[], logits_out, &mut scratch);
    }

    /// Whether this model supports stateless `forward_chunk` standalone speculative drafting.
    pub fn supports_standalone_spec_draft(&self) -> bool {
        !self.has_recurrent
            && self.inkling2.is_none()
            && self.nemochonk.is_none()
            && self.deepseek41.is_none()
    }

    pub fn is_inkling2(&self) -> bool {
        self.inkling2.is_some()
    }

    /// Run a forward pass on `tok_ids` returning `(post_norm_hidden[n_tok * dim], logits[n_tok * vocab])`
    /// for Pure-Rust QLoRA/DoRA training and MTP speculative drafting.
    pub fn forward_hidden_and_logits(&self, tok_ids: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let tok_ids = if tok_ids.len() > self.ctx {
            &tok_ids[tok_ids.len() - self.ctx..]
        } else {
            tok_ids
        };
        let n_tok = tok_ids.len();
        if n_tok == 0 || self.inkling2.is_some() || self.nemochonk.is_some() || self.deepseek41.is_some() {
            return (Vec::new(), Vec::new());
        }
        let d = self.dim;
        let mut sess = NativeSession::new(self, KvQuant::F32);
        let poc = PocConfig::default();
        let mut logits = vec![0.0f32; n_tok * self.vocab];
        self.forward_chunk_impl(
            &mut sess.kv,
            &mut sess.hybrid_states,
            tok_ids,
            0,
            true,
            true,
            0,
            &poc,
            &[],
            &mut logits,
            &mut sess.scratch,
        );
        if sess.scratch.x.len() < n_tok * d {
            return (Vec::new(), Vec::new());
        }
        let mut hidden = vec![0.0f32; n_tok * d];
        for t in 0..n_tok {
            apply_norm(
                &sess.scratch.x[t * d..(t + 1) * d],
                &self.out_norm,
                self.out_norm_b.as_deref(),
                self.eps,
                self.ln_eps,
                &mut hidden[t * d..(t + 1) * d],
            );
        }
        (hidden, logits)
    }

    /// Run a forward pass returning `(post_norm_hidden[n_tok * dim], raw_pre_softcap_logits[n_tok * vocab])`
    /// so QLoRA/DoRA training applies `logit_softcap` & `suppress_ids` identically to runtime inference.
    pub fn forward_hidden_and_raw_logits(&self, tok_ids: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let tok_ids = if tok_ids.len() > self.ctx {
            &tok_ids[tok_ids.len() - self.ctx..]
        } else {
            tok_ids
        };
        let n_tok = tok_ids.len();
        if n_tok == 0 || self.inkling2.is_some() || self.nemochonk.is_some() || self.deepseek41.is_some() {
            return (Vec::new(), Vec::new());
        }
        let d = self.dim;
        let mut sess = NativeSession::new(self, KvQuant::F32);
        let poc = PocConfig::default();
        let mut dummy = Vec::new();
        self.forward_chunk_impl(
            &mut sess.kv,
            &mut sess.hybrid_states,
            tok_ids,
            0,
            false,
            false,
            0,
            &poc,
            &[],
            &mut dummy,
            &mut sess.scratch,
        );
        if sess.scratch.x.len() < n_tok * d {
            return (Vec::new(), Vec::new());
        }
        let mut hidden = vec![0.0f32; n_tok * d];
        for t in 0..n_tok {
            apply_norm(
                &sess.scratch.x[t * d..(t + 1) * d],
                &self.out_norm,
                self.out_norm_b.as_deref(),
                self.eps,
                self.ln_eps,
                &mut hidden[t * d..(t + 1) * d],
            );
        }
        let head = self.out_head.as_ref().unwrap_or(&self.emb);
        let mut raw_logits = vec![0.0f32; n_tok * self.vocab];
        self.matmul_batch(head, &hidden, n_tok, &mut raw_logits);
        if let Some(ref ob) = self.out_bias {
            for t in 0..n_tok {
                add_bias(&mut raw_logits[t * self.vocab..(t + 1) * self.vocab], ob);
            }
        }
        if (self.logit_scale - 1.0).abs() > 1e-6 {
            let ls = self.logit_scale;
            for v in &mut raw_logits {
                *v *= ls;
            }
        }
        (hidden, raw_logits)
    }

    /// Borrow the LM-Head base weight matrix (`output.weight` or tied `token_embd.weight`) + mmap slice.
    pub fn lm_head_qmat(&self) -> (QMat, &[u8]) {
        let h = *self.out_head.as_ref().unwrap_or(&self.emb);
        (h, self.mmap.shard_slice(h.shard as usize))
    }

    /// Validate a LoRA adapter against this model's layer/projection shapes; returns count of matching modules.
    pub fn validate_lora(&self, ad: &crate::native_lora::LoraAdapter) -> Result<usize, String> {
        let mut matched = 0usize;
        for m in &ad.modules {
            if let Some(w) = self.resolve_lora_base_mat(m.layer, m.proj) {
                if w.rows == m.rows && w.cols == m.cols {
                    matched += 1;
                }
            }
        }
        if matched == 0 {
            return Err(format!(
                "LoRA '{}' has 0 matching target modules for model '{}'",
                ad.name, self.name
            ));
        }
        Ok(matched)
    }

    fn resolve_lora_base_mat(&self, layer: i32, proj: crate::native_lora::LoraProj) -> Option<&QMat> {
        use crate::native_lora::LoraProj;
        if proj == LoraProj::LmHead {
            return Some(self.out_head.as_ref().unwrap_or(&self.emb));
        }
        if layer < 0 {
            return None;
        }
        let li = layer as usize;
        if let Some(ref im) = self.inkling2 {
            let ly = im.layers.get(li)?;
            return match proj {
                LoraProj::Q => Some(&ly.wq),
                LoraProj::K => Some(&ly.wk),
                LoraProj::V => Some(&ly.wv),
                LoraProj::O => Some(&ly.wo),
                _ => None,
            };
        }
        let b = self.blks.get(li)?;
        match proj {
            LoraProj::Q => match &b.attn { AttnProj::Split { wq, .. } if !b.q_gate_interleaved => Some(wq), _ => None },
            LoraProj::K => match &b.attn { AttnProj::Split { wk, .. } if b.shared_kv_src.is_none() => Some(wk), _ => None },
            LoraProj::V => match &b.attn { AttnProj::Split { wv: Some(wv), .. } => Some(wv), _ => None },
            LoraProj::O => b.wo.as_ref(),
            LoraProj::Gate => match &b.ffn {
                FfnKind::Dense { wg, .. } => Some(wg),
                FfnKind::Moe { sh_g, .. } => sh_g.as_ref(),
                _ => None,
            },
            LoraProj::Up => match &b.ffn {
                FfnKind::Dense { wu, .. } | FfnKind::DenseNoGate { wu, .. } => Some(wu),
                FfnKind::Moe { sh_u, .. } => sh_u.as_ref(),
                _ => None,
            },
            LoraProj::Down => match &b.ffn {
                FfnKind::Dense { wd, .. } | FfnKind::DenseFused { wd, .. } | FfnKind::DenseNoGate { wd, .. } => Some(wd),
                FfnKind::Moe { sh_d, .. } => sh_d.as_ref(),
                _ => None,
            },
            LoraProj::LmHead => Some(self.out_head.as_ref().unwrap_or(&self.emb)),
        }
    }

    fn ensure_dora_ratios(&self, sess: &mut NativeSession) {
        let sig = sess.lora_signature_u64();
        if sig == sess.scratch.dora_sig {
            return;
        }
        sess.scratch.dora_ratios.clear();
        sess.scratch.dora_sig = sig;
        if sig == 0 || !sess.loras.iter().any(|(a, s)| s.is_finite() && *s != 0.0 && a.is_dora) {
            return;
        }
        let mut keys: Vec<(i32, crate::native_lora::LoraProj, usize, usize)> = Vec::new();
        for (ad, sc) in &sess.loras {
            if !sc.is_finite() || *sc == 0.0 {
                continue;
            }
            for m in &ad.modules {
                if m.magnitude.is_some() && !keys.iter().any(|k| k.0 == m.layer && k.1 == m.proj) {
                    keys.push((m.layer, m.proj, m.rows, m.cols));
                }
            }
        }
        for (layer, proj, rows, cols) in keys {
            let Some(w0) = self.resolve_lora_base_mat(layer, proj) else { continue };
            if w0.rows != rows || w0.cols != cols {
                continue;
            }
            // Pick latest active DoRA magnitude vector for this target
            let mut mag_info: Option<(&[f32], f32)> = None;
            for (ad, sc) in &sess.loras {
                if !sc.is_finite() || *sc == 0.0 {
                    continue;
                }
                for m in &ad.modules {
                    if m.layer == layer && m.proj == proj {
                        if let Some(ref mag) = m.magnitude {
                            if mag.len() == rows {
                                mag_info = Some((mag.as_slice(), *sc));
                            }
                        }
                    }
                }
            }
            let Some((mag, mag_str)) = mag_info else { continue };
            let raw = w0.slice_shards(&self.mmap);
            let mut row_buf = vec![0.0f32; cols];
            let mut ratio = vec![1.0f32; rows];
            for r in 0..rows {
                simd_q8::dequant_row_ext(w0.dtype, raw, r, cols, &mut row_buf);
                let n0 = simd::dot_f32(&row_buf, &row_buf).sqrt();
                for (ad, sc) in &sess.loras {
                    if !sc.is_finite() || *sc == 0.0 {
                        continue;
                    }
                    for m in &ad.modules {
                        if m.layer != layer || m.proj != proj || m.rows != rows || m.cols != cols {
                            continue;
                        }
                        let eff_sc = m.scale * *sc;
                        let bo = r * m.rank;
                        for k in 0..m.rank {
                            let bk = m.b[bo + k] * eff_sc;
                            if bk != 0.0 {
                                simd::axpy_f32(&mut row_buf, &m.a[k * cols..(k + 1) * cols], bk);
                            }
                        }
                    }
                }
                let n1 = simd::dot_f32(&row_buf, &row_buf).sqrt();
                let eff_m = if (mag_str - 1.0).abs() < 1e-6 {
                    mag[r]
                } else {
                    n0 + (mag[r] - n0) * mag_str
                };
                ratio[r] = if n1 > 1e-12 { eff_m / n1 } else { 1.0 };
            }
            sess.scratch.dora_ratios.insert((layer, proj as u8), ratio);
        }
    }

    #[inline]
    fn per_layer_gpu_kvd(&self) -> Vec<usize> {
        let split_cap = self
            .cuda()
            .and_then(|c| c.resident.as_ref())
            .map(|r| r.layers.len())
            .unwrap_or(self.layers);
        self.blks
            .iter()
            .enumerate()
            .map(|(l, b)| {
                if l >= split_cap
                    || b.shared_kv_src.is_some()
                    || matches!(
                        b.attn,
                        AttnProj::None | AttnProj::Mamba2(_) | AttnProj::DeltaNet(_) | AttnProj::ShortConv(_)
                    )
                {
                    0
                } else {
                    b.l_kv_heads * b.l_hd
                }
            })
            .collect()
    }

    /// Execute Full GPU-Resident, Hybrid MoE GPU-Resident, OR Partial-Layer Split-Resident
    /// (`0..split_l` Zero-Sync GPU -> `split_l..self.layers` Multi-Core AVX2 CPU -> `out_norm + output.weight` GPU!)
    /// with zero steady-state heap allocations.
    fn exec_cuda_resident_batch(
        &self,
        sess: &mut NativeSession,
        tok_ids: &[usize],
        start_pos: usize,
        tap_layers: &[usize],
        mut tap_out: Option<&mut [f32]>,
        out_mode: cuda_gpu::ResidentOut<'_>,
    ) -> Result<Option<(usize, f32)>, String> {
        let n_tok = tok_ids.len();
        let d = self.dim;
        let cc = self.cuda().ok_or_else(|| "CUDA inactive".to_string())?;
        let res_m = cc.resident.as_ref().ok_or_else(|| "resident inactive".to_string())?;
        let split_l = res_m.layers.len();

        let mut x_in = std::mem::take(&mut sess.scratch.x);
        let mut ple_buf = std::mem::take(&mut sess.scratch.ple_flat);
        let mut ple_tok_t = std::mem::take(&mut sess.scratch.ple_tok_tmp);
        let mut ple_mod_t = std::mem::take(&mut sess.scratch.ple_mod_tmp);
        ensure_len(&mut x_in, n_tok * d);
        self.dequant_tokens_into(tok_ids, &mut x_in[..n_tok * d]);

        if split_l >= self.layers {
            let ple_stride = self.ple_global.as_ref().map_or(0, |pg| pg.layers * pg.ple_dim);
            let has_ple = if let Some(ref pg) = self.ple_global {
                let sdata = ShardData::Multi(&self.mmap);
                ensure_len(&mut ple_buf, n_tok * ple_stride);
                for (t, &tid) in tok_ids.iter().enumerate() {
                    pg.compute_token_ple_into(
                        sdata,
                        tid,
                        &x_in[t * d..(t + 1) * d],
                        self.eps,
                        &mut ple_tok_t,
                        &mut ple_mod_t,
                        &mut ple_buf[t * ple_stride..(t + 1) * ple_stride],
                    );
                }
                true
            } else {
                false
            };
            let ple_opt = if has_ple {
                Some(&ple_buf[..n_tok * ple_stride])
            } else {
                None
            };
            let gkv = sess.gpu_kv.as_ref().ok_or_else(|| "missing gpu_kv".to_string())?;
            let poc_loc = sess.poc;
            let res = cc.rt.resident_forward_batch_ext(
                res_m,
                gkv,
                &x_in[..n_tok * d],
                ple_opt,
                tap_layers,
                tap_out,
                n_tok,
                start_pos,
                out_mode,
                |li, h, ids, wts, out| {
                    self.eval_cpu_moe_experts_one(
                        li,
                        h,
                        ids,
                        wts,
                        out,
                        sess.moe_oracle.as_mut(),
                        &poc_loc,
                        &mut sess.scratch,
                    )
                },
                |li, eid| self.get_moe_expert_slices(li, eid),
            );
            sess.scratch.x = x_in;
            sess.scratch.ple_flat = ple_buf;
            sess.scratch.ple_tok_tmp = ple_tok_t;
            sess.scratch.ple_mod_tmp = ple_mod_t;
            return res;
        }

        // Partial-Layer Split-Resident Path:
        // 1) Prefix layers `0..split_l` in 1 Zero-Sync CUDA submission -> `x_mid`
        let mut x_mid = std::mem::take(&mut sess.scratch.tmp2);
        ensure_len(&mut x_mid, n_tok * d);
        let prefix_res = {
            let gkv = sess.gpu_kv.as_ref().ok_or_else(|| "missing gpu_kv".to_string())?;
            let poc_loc = sess.poc;
            let gpu_tap_opt = match tap_out.as_deref_mut() {
                Some(tb) if tap_layers.iter().any(|&tl| tl < split_l) => Some(tb),
                _ => None,
            };
            cc.rt.resident_forward_batch_ext(
                res_m,
                gkv,
                &x_in[..n_tok * d],
                None,
                tap_layers,
                gpu_tap_opt,
                n_tok,
                start_pos,
                cuda_gpu::ResidentOut::Hidden(&mut x_mid[..n_tok * d]),
                |li, h, ids, wts, out| {
                    self.eval_cpu_moe_experts_one(
                        li,
                        h,
                        ids,
                        wts,
                        out,
                        sess.moe_oracle.as_mut(),
                        &poc_loc,
                        &mut sess.scratch,
                    )
                },
                |li, eid| self.get_moe_expert_slices(li, eid),
            )
        };
        sess.scratch.x = x_in;
        sess.scratch.ple_flat = ple_buf;
        sess.scratch.ple_tok_tmp = ple_tok_t;
        sess.scratch.ple_mod_tmp = ple_mod_t;
        if let Err(e) = prefix_res {
            sess.scratch.tmp2 = x_mid;
            return Err(e);
        }

        // 2) Tail layers `split_l..self.layers` in pure Multi-Core AVX2 CPU (updating `sess.kv[split_l..]`)
        let chunk_cap = if !tap_layers.is_empty() { n_tok } else { 8 };
        let poc_loc = sess.poc;
        let basin_kvh = sess.basin_kv_heads;
        let basin_hd = sess.basin_head_dim;
        let rope_off = sess.rope_offset;
        let mut off = 0usize;
        while off < n_tok {
            let c = (n_tok - off).min(chunk_cap);
            ensure_len(&mut sess.scratch.x, c * d);
            sess.scratch.x[..c * d].copy_from_slice(&x_mid[off * d..(off + c) * d]);
            let cpu_tap_opt = match tap_out.as_deref_mut() {
                Some(tb) if tap_layers.iter().any(|&tl| tl >= split_l) => Some(tb),
                _ => None,
            };
            self.forward_chunk_impl_from_layer(
                split_l,
                &mut sess.kv,
                sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                rope_off,
                &mut sess.hybrid_states,
                sess.moe_oracle.as_mut(),
                &tok_ids[off..off + c],
                start_pos + off,
                false,
                false,
                0,
                &poc_loc,
                &sess.loras,
                tap_layers,
                cpu_tap_opt,
                &mut [],
                &mut sess.scratch,
            );
            x_mid[off * d..(off + c) * d].copy_from_slice(&sess.scratch.x[..c * d]);
            off += c;
        }

        // 3) `out_norm` + `output.weight` + `logit_scale` + `logit_softcap` + Argmax/Logits back on GPU
        // (with seamless zero-rollback CPU head fallback if GPU head scratch ever fails after Step 2 mutated CPU tail KV!)
        let mut head_norm_tmp = Vec::new();
        let mut head_row_tmp = Vec::new();
        let apply_head_post = |row: &mut [f32]| {
            if let Some(ref ob) = self.out_bias {
                for i in 0..self.vocab.min(ob.len()) {
                    row[i] += ob[i];
                }
            }
            if self.logit_scale != 1.0 {
                for v in row.iter_mut() {
                    *v *= self.logit_scale;
                }
            }
            if self.logit_softcap > 0.0 {
                let c = self.logit_softcap;
                for v in row.iter_mut() {
                    *v = (*v / c).tanh() * c;
                }
            }
        };
        let head_res = match out_mode {
            cuda_gpu::ResidentOut::None => Ok(None),
            cuda_gpu::ResidentOut::Hidden(dst) => {
                if dst.len() < n_tok * d {
                    sess.scratch.tmp2 = x_mid;
                    return Err("Hidden buffer too small".to_string());
                }
                dst[..n_tok * d].copy_from_slice(&x_mid[..n_tok * d]);
                Ok(None)
            }
            cuda_gpu::ResidentOut::Argmax => {
                match cc.rt.resident_head_only(res_m, &x_mid[..n_tok * d], n_tok, cuda_gpu::ResidentOut::Argmax) {
                    Ok(r) => Ok(r),
                    Err(_) => {
                        head_norm_tmp.resize(d, 0.0);
                        head_row_tmp.resize(self.vocab, 0.0);
                        let last = &x_mid[(n_tok - 1) * d..n_tok * d];
                        apply_norm(last, &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut head_norm_tmp);
                        let head_mat = self.out_head.as_ref().unwrap_or(&self.emb);
                        self.matmul_batch(head_mat, &head_norm_tmp, 1, &mut head_row_tmp);
                        apply_head_post(&mut head_row_tmp);
                        let best_id = simd::argmax_f32(&head_row_tmp[..self.vocab]);
                        Ok(Some((best_id, head_row_tmp[best_id])))
                    }
                }
            }
            cuda_gpu::ResidentOut::Logits(dst) => {
                if dst.len() < self.vocab {
                    sess.scratch.tmp2 = x_mid;
                    return Err("Logits buffer too small".to_string());
                }
                match cc.rt.resident_head_only(res_m, &x_mid[..n_tok * d], n_tok, cuda_gpu::ResidentOut::Logits(dst)) {
                    Ok(r) => Ok(r),
                    Err(_) => {
                        head_norm_tmp.resize(d, 0.0);
                        let last = &x_mid[(n_tok - 1) * d..n_tok * d];
                        apply_norm(last, &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut head_norm_tmp);
                        let head_mat = self.out_head.as_ref().unwrap_or(&self.emb);
                        self.matmul_batch(head_mat, &head_norm_tmp, 1, &mut dst[..self.vocab]);
                        apply_head_post(&mut dst[..self.vocab]);
                        Ok(None)
                    }
                }
            }
            cuda_gpu::ResidentOut::AllLogits(dst) => {
                if dst.len() < n_tok.saturating_mul(self.vocab) {
                    sess.scratch.tmp2 = x_mid;
                    return Err("AllLogits buffer too small".to_string());
                }
                match cc.rt.resident_head_only(res_m, &x_mid[..n_tok * d], n_tok, cuda_gpu::ResidentOut::AllLogits(dst)) {
                    Ok(r) => Ok(r),
                    Err(_) => {
                        head_norm_tmp.resize(n_tok * d, 0.0);
                        for t in 0..n_tok {
                            apply_norm(
                                &x_mid[t * d..(t + 1) * d],
                                &self.out_norm,
                                self.out_norm_b.as_deref(),
                                self.eps,
                                self.ln_eps,
                                &mut head_norm_tmp[t * d..(t + 1) * d],
                            );
                        }
                        let head_mat = self.out_head.as_ref().unwrap_or(&self.emb);
                        self.matmul_batch(head_mat, &head_norm_tmp, n_tok, &mut dst[..n_tok * self.vocab]);
                        for t in 0..n_tok {
                            apply_head_post(&mut dst[t * self.vocab..(t + 1) * self.vocab]);
                        }
                        Ok(None)
                    }
                }
            }
        };
        sess.scratch.tmp2 = x_mid;
        head_res
    }

    #[inline]
    fn alloc_gpu_kv_adaptive(
        &self,
        cc: &CudaModelCache,
        per_kvd: &[usize],
        preferred_cap: usize,
        min_needed: usize,
    ) -> Option<cuda_gpu::CudaKvCache> {
        if preferred_cap == 0 || min_needed > preferred_cap {
            return None;
        }
        let floor = min_needed.max(256.min(self.ctx)).min(preferred_cap);
        let mut cap = preferred_cap;
        while cap >= floor && cap > 0 {
            if let Ok(gkv) = cuda_gpu::CudaKvCache::alloc_hetero(
                Arc::clone(&cc.rt),
                per_kvd,
                cap,
                self.kv_heads,
                self.hd,
            ) {
                return Some(gkv);
            }
            if cap == floor {
                break;
            }
            cap = (cap / 2).max(floor);
        }
        None
    }

    /// Batched forward pass on `sess` capturing intermediate layer inputs `tap_layers` (`[n_tok * tap_layers.len() * dim]`)
    /// alongside output logits (`[n_tok * vocab]` if `all_logits` else `[vocab]`) for `DFlash` block-diffusion drafting!
    /// Uses 100% Zero-Sync GPU-Resident execution when `cuda.resident` is active, with exact CPU fallback.
    pub fn forward_chunk_with_taps(
        &self,
        sess: &mut NativeSession,
        tok_ids: &[usize],
        start_pos: usize,
        all_logits: bool,
        tap_layers: &[usize],
        tap_out: &mut [f32],
        logits_out: &mut [f32],
    ) {
        let n_tok = tok_ids.len();
        if n_tok == 0 {
            return;
        }
        let gpu_res_kv_cap = self
            .cuda()
            .and_then(|c| c.resident.as_ref())
            .map(|r| r.gpu_kv_ctx)
            .unwrap_or(0);
        let req_end = start_pos.saturating_add(n_tok);
        let can_gpu = sess.loras.is_empty()
            && sess.basin_kv.is_none()
            && sess.rope_offset == 0
            && self.tensor_scales.is_empty()
            && sess.poc.sketch_head_k == 0
            && sess.poc.moe_max_k == 0
            && sess.poc.moe_mass_tau <= 0.0
            && gpu_res_kv_cap > 0
            && req_end <= gpu_res_kv_cap;
        if can_gpu && sess.gpu_kv.is_none() {
            if let Some(cc) = self.cuda() {
                let per_kvd = self.per_layer_gpu_kvd();
                if let Some(gkv) = self.alloc_gpu_kv_adaptive(cc, &per_kvd, gpu_res_kv_cap, req_end) {
                    sess.gpu_kv = Some(gkv);
                    sess.gpu_kv_synced_pos = 0;
                }
            }
        }
        let has_gkv = can_gpu && sess.gpu_kv.as_ref().map_or(false, |g| req_end <= g.ctx);
        if has_gkv {
            if start_pos > 0 && sess.gpu_kv_synced_pos < start_pos {
                if !self.sync_cpu_kv_to_gpu(sess, start_pos) {
                    sess.gpu_kv = None;
                }
            }
        }
        if can_gpu && sess.gpu_kv.as_ref().map_or(false, |g| req_end <= g.ctx) {
            let out_mode = if all_logits {
                cuda_gpu::ResidentOut::AllLogits(logits_out)
            } else {
                cuda_gpu::ResidentOut::Logits(logits_out)
            };
            let tap_opt = if !tap_layers.is_empty() && !tap_out.is_empty() {
                Some(&mut *tap_out)
            } else {
                None
            };
            let res = self.exec_cuda_resident_batch(
                sess,
                tok_ids,
                start_pos,
                tap_layers,
                tap_opt,
                out_mode,
            );
            if res.is_ok() {
                let rows = if all_logits { n_tok } else { 1 };
                if !self.suppress_ids.is_empty() {
                    for r in 0..rows {
                        let row = &mut logits_out[r * self.vocab..(r + 1) * self.vocab];
                        for &sid in &self.suppress_ids {
                            if sid < self.vocab {
                                row[sid] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
                sess.gpu_kv_synced_pos = start_pos + n_tok;
                return;
            }
            sess.sync_gpu_kv_to_cpu();
            sess.gpu_kv = None;
            sess.gpu_kv_synced_pos = 0;
        } else if sess.gpu_kv.is_some() {
            sess.sync_gpu_kv_to_cpu();
            sess.gpu_kv = None;
            sess.gpu_kv_synced_pos = 0;
        }

        let poc = sess.poc;
        let tap_opt = if !tap_layers.is_empty() && !tap_out.is_empty() {
            Some(tap_out)
        } else {
            None
        };
        let basin_kvh = sess.basin_kv_heads;
        let basin_hd = sess.basin_head_dim;
        let rope_offset = sess.rope_offset;
        self.forward_chunk_impl_ext(
            &mut sess.kv,
            sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
            rope_offset,
            &mut sess.hybrid_states,
            sess.moe_oracle.as_mut(),
            tok_ids,
            start_pos,
            all_logits,
            true,
            0,
            &poc,
            &sess.loras,
            tap_layers,
            tap_opt,
            logits_out,
            &mut sess.scratch,
        );
    }

    fn forward_chunk_impl(
        &self,
        kv: &mut KvCache,
        hybrid_states: &mut [HybridLayerState],
        tok_ids: &[usize],
        start_pos: usize,
        all_logits: bool,
        compute_logits: bool,
        draft_top_k_cap: usize,
        poc: &PocConfig,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
        logits_out: &mut [f32],
        scratch: &mut ForwardScratch,
    ) {
        self.forward_chunk_impl_ext(
            kv,
            None,
            0,
            hybrid_states,
            None,
            tok_ids,
            start_pos,
            all_logits,
            compute_logits,
            draft_top_k_cap,
            poc,
            loras,
            &[],
            None,
            logits_out,
            scratch,
        );
    }

    #[inline]
    fn rope_cos_sin<'a>(
        &'a self,
        rope_pos: usize,
        use_swa: bool,
        half: usize,
        cos_buf: &'a mut Vec<f32>,
        sin_buf: &'a mut Vec<f32>,
    ) -> (&'a [f32], &'a [f32]) {
        let table_half = if use_swa {
            self.rope_dim_swa / 2
        } else {
            self.rope_dim / 2
        };
        let cos_tab = if use_swa { &self.cos_swa } else { &self.cos };
        let sin_tab = if use_swa { &self.sin_swa } else { &self.sin };
        if rope_pos < self.ctx && table_half >= half && (rope_pos + 1) * table_half <= cos_tab.len() {
            let ro = rope_pos * table_half;
            return (&cos_tab[ro..ro + half], &sin_tab[ro..ro + half]);
        }
        let freqs = if use_swa && !self.inv_freqs_swa.is_empty() {
            &self.inv_freqs_swa
        } else {
            &self.inv_freqs
        };
        cos_buf.resize(half, 1.0);
        sin_buf.resize(half, 0.0);
        let n = half.min(freqs.len());
        let pf = rope_pos as f64;
        for i in 0..n {
            let ang = pf * freqs[i];
            cos_buf[i] = ang.cos() as f32;
            sin_buf[i] = ang.sin() as f32;
        }
        (&cos_buf[..half], &sin_buf[..half])
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_impl_ext(
        &self,
        kv: &mut KvCache,
        basin_kv: Option<(&BasinKvTier, usize, usize)>,
        rope_offset: usize,
        hybrid_states: &mut [HybridLayerState],
        moe_oracle: Option<&mut CrossLayerRoutingOracle>,
        tok_ids: &[usize],
        start_pos: usize,
        all_logits: bool,
        compute_logits: bool,
        draft_top_k_cap: usize,
        poc: &PocConfig,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
        tap_layers: &[usize],
        tap_out: Option<&mut [f32]>,
        logits_out: &mut [f32],
        scratch: &mut ForwardScratch,
    ) {
        self.forward_chunk_impl_from_layer(
            0,
            kv,
            basin_kv,
            rope_offset,
            hybrid_states,
            moe_oracle,
            tok_ids,
            start_pos,
            all_logits,
            compute_logits,
            draft_top_k_cap,
            poc,
            loras,
            tap_layers,
            tap_out,
            logits_out,
            scratch,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk_impl_from_layer(
        &self,
        start_layer: usize,
        kv: &mut KvCache,
        basin_kv: Option<(&BasinKvTier, usize, usize)>,
        rope_offset: usize,
        hybrid_states: &mut [HybridLayerState],
        mut moe_oracle: Option<&mut CrossLayerRoutingOracle>,
        tok_ids: &[usize],
        start_pos: usize,
        all_logits: bool,
        compute_logits: bool,
        draft_top_k_cap: usize,
        poc: &PocConfig,
        loras: &[(Arc<crate::native_lora::LoraAdapter>, f32)],
        tap_layers: &[usize],
        mut tap_out: Option<&mut [f32]>,
        logits_out: &mut [f32],
        scratch: &mut ForwardScratch,
    ) {
        let n_tok = tok_ids.len();
        if n_tok == 0 {
            return;
        }
        let Some(end_pos) = start_pos.checked_add(n_tok) else {
            return;
        };
        let need_logits = if !compute_logits {
            0
        } else if all_logits {
            n_tok.saturating_mul(self.vocab)
        } else {
            self.vocab
        };
        if end_pos > kv.ctx
            || end_pos > self.ctx
            || kv.data.len() < self.layers
            || logits_out.len() < need_logits
        {
            return;
        }
        let d = self.dim;
        let max_qd = self.heads * self.hd;
        let max_kvd = self.kv_dim.max(max_qd);
        let sdata = ShardData::Multi(&self.mmap);
        let use_q8_multi = n_tok == 1 && self.dim > 256 && self.hadamard.is_none() && self.tensor_scales.is_empty();
        if n_tok == 1 && moe_oracle.is_some() {
            if scratch.oracle_prev_top1.len() < self.layers {
                scratch.oracle_prev_top1.resize(self.layers, usize::MAX);
            }
            scratch.oracle_prev_top1.fill(usize::MAX);
        }

        ensure_len(&mut scratch.x, n_tok * d);
        ensure_len(&mut scratch.h, n_tok * d);
        ensure_len(&mut scratch.q, n_tok * max_qd);
        ensure_len(&mut scratch.k, n_tok * max_kvd);
        ensure_len(&mut scratch.v, n_tok * max_kvd);
        ensure_len(&mut scratch.attn, n_tok * max_qd);
        ensure_len(&mut scratch.tmp, n_tok * d);
        ensure_len(&mut scratch.g_buf, n_tok * self.ff.max(1));
        ensure_len(&mut scratch.u_buf, n_tok * self.ff.max(1));

        if start_layer == 0 {
            self.dequant_tokens_into(tok_ids, &mut scratch.x[..n_tok * d]);
        }
        let ple_tot = self.ple_global.as_ref().map_or(0, |pg| pg.layers * pg.ple_dim);
        if start_layer == 0 {
            if let Some(ref pg) = self.ple_global {
                ensure_len(&mut scratch.ple_flat, n_tok * ple_tot);
                for (t, &tid) in tok_ids.iter().enumerate() {
                    pg.compute_token_ple_into(
                        sdata,
                        tid,
                        &scratch.x[t * d..(t + 1) * d],
                        self.eps,
                        &mut scratch.ple_tok_tmp,
                        &mut scratch.ple_mod_tmp,
                        &mut scratch.ple_flat[t * ple_tot..(t + 1) * ple_tot],
                    );
                }
            }
        }

        let parallel_attn = n_tok.saturating_mul(self.heads).saturating_mul(end_pos) >= 8192
            && simd::cpu_caps().threads > 1;

        for l in start_layer..self.layers {
            if let Some(ref mut tb) = tap_out {
                let ntaps = tap_layers.len();
                for (ti, &tl) in tap_layers.iter().enumerate() {
                    if tl == l {
                        for t in 0..n_tok {
                            let dst_off = (t * ntaps + ti) * d;
                            if dst_off + d <= tb.len() {
                                tb[dst_off..dst_off + d].copy_from_slice(&scratch.x[t * d..(t + 1) * d]);
                            }
                        }
                    }
                }
            }
            let b = &self.blks[l];
            let mut saved_par_h = false;
            if let Some(ref n1) = b.n1 {
                for t in 0..n_tok {
                    apply_norm(
                        &scratch.x[t * d..(t + 1) * d],
                        n1,
                        b.n1_b.as_deref(),
                        self.eps,
                        self.ln_eps,
                        &mut scratch.h[t * d..(t + 1) * d],
                    );
                }
                if b.is_parallel_block {
                    ensure_len(&mut scratch.h_par, n_tok * d);
                    scratch.h_par[..n_tok * d].copy_from_slice(&scratch.h[..n_tok * d]);
                    saved_par_h = true;
                }

                // Dispatch recurrent / hybrid mixer layers (Mamba-2 / Gated DeltaNet / ShortConv)
                let scales_opt = if self.tensor_scales.is_empty() {
                    None
                } else {
                    Some(&self.tensor_scales)
                };
                match &b.attn {
                    AttnProj::Mamba2(m2) => {
                        if let Some(HybridLayerState::Mamba2(st)) = hybrid_states.get_mut(l) {
                            for t in 0..n_tok {
                                m2.step(
                                    sdata,
                                    self.cuda(),
                                    scales_opt,
                                    &scratch.h[t * d..(t + 1) * d],
                                    st,
                                    &mut scratch.tmp[t * d..(t + 1) * d],
                                );
                            }
                            if let Some(ref pan) = b.post_attn_norm {
                                for t in 0..n_tok {
                                    apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pan, b.post_attn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                                }
                            }
                            scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
                        }
                    }
                    AttnProj::DeltaNet(dn) => {
                        if let Some(HybridLayerState::DeltaNet(st)) = hybrid_states.get_mut(l) {
                            for t in 0..n_tok {
                                dn.step(
                                    sdata,
                                    self.cuda(),
                                    scales_opt,
                                    &scratch.h[t * d..(t + 1) * d],
                                    self.hadamard.as_ref(),
                                    st,
                                    &mut scratch.tmp[t * d..(t + 1) * d],
                                );
                            }
                            if let Some(ref pan) = b.post_attn_norm {
                                for t in 0..n_tok {
                                    apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pan, b.post_attn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                                }
                            }
                            scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
                        }
                    }
                    AttnProj::ShortConv(sc) => {
                        if let Some(HybridLayerState::ShortConv(st)) = hybrid_states.get_mut(l) {
                            for t in 0..n_tok {
                                sc.step(
                                    sdata,
                                    self.cuda(),
                                    scales_opt,
                                    &scratch.h[t * d..(t + 1) * d],
                                    st,
                                    &mut scratch.tmp[t * d..(t + 1) * d],
                                );
                            }
                            if let Some(ref pan) = b.post_attn_norm {
                                for t in 0..n_tok {
                                    apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pan, b.post_attn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                                }
                            }
                            scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
                        }
                    }
                    AttnProj::Mla(mla) => {
                        let qk_dim = mla.qk_nope_dim + mla.qk_rope_dim;
                        let l_hd = qk_dim.max(mla.v_head_dim);
                        let q_len = mla.heads * qk_dim;
                        let v_len = mla.heads * mla.v_head_dim;
                        let kv_pad = mla.heads * l_hd;
                        ensure_len(&mut scratch.mla_q_tok, q_len);
                        ensure_len(&mut scratch.mla_k_tok, q_len);
                        ensure_len(&mut scratch.mla_v_tok, v_len);
                        ensure_len(&mut scratch.mla_k_pad, kv_pad);
                        ensure_len(&mut scratch.mla_v_pad, kv_pad);
                        ensure_len(&mut scratch.mla_q_pad, l_hd);
                        ensure_len(&mut scratch.mla_o_pad, l_hd);
                        ensure_len(&mut scratch.mla_attn_v, v_len);
                        let half = if b.l_no_rope { 0 } else { (mla.qk_rope_dim / 2).min(self.rope_dim / 2) };
                        let mla_scale = (self.yarn_mscale * self.yarn_mscale) / (qk_dim as f32).sqrt();
                        for t in 0..n_tok {
                            let pos = start_pos + t;
                            let rope_pos = pos.saturating_add(rope_offset);
                            let (cos_row, sin_row) = self.rope_cos_sin(rope_pos, false, half, &mut scratch.dyn_cos, &mut scratch.dyn_sin);
                            mla.project_qkv(
                                sdata,
                                scales_opt,
                                &scratch.h[t * d..(t + 1) * d],
                                cos_row,
                                sin_row,
                                self.rope_neox,
                                &mut scratch.mla_q_tok[..q_len],
                                &mut scratch.mla_k_tok[..q_len],
                                &mut scratch.mla_v_tok[..v_len],
                            );
                            for hi in 0..mla.heads {
                                scratch.mla_k_pad[hi * l_hd..hi * l_hd + qk_dim]
                                    .copy_from_slice(&scratch.mla_k_tok[hi * qk_dim..(hi + 1) * qk_dim]);
                                if qk_dim < l_hd {
                                    scratch.mla_k_pad[hi * l_hd + qk_dim..(hi + 1) * l_hd].fill(0.0);
                                }
                                scratch.mla_v_pad[hi * l_hd..hi * l_hd + mla.v_head_dim]
                                    .copy_from_slice(&scratch.mla_v_tok[hi * mla.v_head_dim..(hi + 1) * mla.v_head_dim]);
                                if mla.v_head_dim < l_hd {
                                    scratch.mla_v_pad[hi * l_hd + mla.v_head_dim..(hi + 1) * l_hd].fill(0.0);
                                }
                            }
                            kv.store(l, pos, &scratch.mla_k_pad[..kv_pad], &scratch.mla_v_pad[..kv_pad]);
                            let n_pos = pos + 1;
                            if qk_dim < l_hd {
                                scratch.mla_q_pad[qk_dim..l_hd].fill(0.0);
                            }
                            let mla_basin = match basin_kv {
                                Some((ref bk, bk_kvh, bk_hd))
                                    if bk_kvh == mla.heads
                                        && bk_hd == l_hd
                                        && bk.cold_blocks_layer(l) > 0 =>
                                {
                                    Some(bk)
                                }
                                _ => None,
                            };
                            for hi in 0..mla.heads {
                                scratch.mla_q_pad[..qk_dim].copy_from_slice(&scratch.mla_q_tok[hi * qk_dim..(hi + 1) * qk_dim]);
                                if let Some(bk) = mla_basin {
                                    let q_head = &scratch.mla_q_pad[..l_hd];
                                    let o_head = &mut scratch.mla_o_pad[..l_hd];
                                    let (mut m_acc, mut l_acc) = kv.flash_gqa_head_state(
                                        l, n_pos, hi, q_head, mla_scale, 0, self.attn_softcap, o_head,
                                    );
                                    bk.select_top_blocks(
                                        l,
                                        hi,
                                        q_head,
                                        32,
                                        &mut scratch.basin_blocks_tmp,
                                    );
                                    bk.attend_cold_selected(
                                        l,
                                        hi,
                                        q_head,
                                        mla_scale,
                                        self.attn_softcap,
                                        &scratch.basin_blocks_tmp,
                                        &mut m_acc,
                                        &mut l_acc,
                                        o_head,
                                    );
                                    if l_acc > 0.0 {
                                        let inv_l = 1.0f32 / l_acc;
                                        for v in o_head.iter_mut() {
                                            *v *= inv_l;
                                        }
                                    } else {
                                        o_head.fill(0.0);
                                    }
                                } else {
                                    kv.flash_gqa_head_ext(l, n_pos, hi, &scratch.mla_q_pad[..l_hd], mla_scale, 0, self.attn_softcap, &mut scratch.mla_o_pad[..l_hd]);
                                }
                                scratch.mla_attn_v[hi * mla.v_head_dim..(hi + 1) * mla.v_head_dim]
                                    .copy_from_slice(&scratch.mla_o_pad[..mla.v_head_dim]);
                            }
                            self.matvec_one(&mla.wo, &scratch.mla_attn_v[..v_len], &mut scratch.tmp[t * d..(t + 1) * d]);
                            if let Some(ref bwo) = b.b_wo {
                                add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bwo);
                            }
                        }
                        if let Some(ref pan) = b.post_attn_norm {
                            for t in 0..n_tok {
                                apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pan, b.post_attn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                            }
                        }
                        scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
                    }
                    AttnProj::None => {}
                    AttnProj::Split { .. } | AttnProj::Fused { .. } => {
                        let Some(ref wo) = b.wo else { continue; };
                        let l_heads = b.l_heads;
                        let l_hd = b.l_hd;
                        let l_kv_heads = b.l_kv_heads;
                        let l_kv_dim = b.l_kv_dim;
                        let qd = l_heads * l_hd;
                        let kvd = l_kv_dim;
                        let gqa = (l_heads / l_kv_heads).max(1);
                        ensure_len(&mut scratch.q, n_tok * qd);
                        ensure_len(&mut scratch.attn, n_tok * qd);
                        ensure_len(&mut scratch.k, n_tok * kvd);
                        ensure_len(&mut scratch.v, n_tok * kvd);
                        let l_rope_dim = if b.l_no_rope { 0 } else { b.l_rope_dim.min(l_hd) };
                        let use_swa_rope = b.is_swa && self.rope_dim_swa > 0 && !self.cos_swa.is_empty();
                        let half = if b.l_no_rope || l_rope_dim == 0 {
                            0
                        } else if use_swa_rope {
                            (self.rope_dim_swa / 2).min(l_rope_dim / 2)
                        } else {
                            (self.rope_dim / 2).min(l_rope_dim / 2)
                        };
                        let base_scale = if self.attn_scale > 0.0 {
                            self.attn_scale
                        } else {
                            1.0f32 / (l_hd as f32).sqrt()
                        };
                        let scale = if use_swa_rope {
                            base_scale
                        } else {
                            base_scale * self.yarn_mscale * self.yarn_mscale
                        };
                        let kv_layer = b.shared_kv_src.unwrap_or(l);
                        let swa_win = b.swa_window;
                        let softcap = self.attn_softcap;

                        let mut gate_done = false;
                        if b.attn_gate.is_some() || b.q_gate_interleaved {
                            ensure_len(&mut scratch.attn_gate, n_tok * qd);
                        }
                        match &b.attn {
                            AttnProj::Split {
                                wq,
                                wk,
                                wv,
                                bq,
                                bk,
                                bv,
                            } => {
                                if b.q_gate_interleaved {
                                    // Qwen 3.5 / Qwen 4 interleaved [Q_h, Gate_h] projection
                                    ensure_len(&mut scratch.qkv, n_tok * 2 * qd);
                                    self.matmul_batch(wq, &scratch.h[..n_tok * d], n_tok, &mut scratch.qkv[..n_tok * 2 * qd]);
                                    if let Some(bias) = bq {
                                        for t in 0..n_tok {
                                            add_bias(&mut scratch.qkv[t * 2 * qd..(t + 1) * 2 * qd], bias);
                                        }
                                    }
                                    for t in 0..n_tok {
                                        let src_t = &scratch.qkv[t * 2 * qd..(t + 1) * 2 * qd];
                                        let q_t = &mut scratch.q[t * qd..(t + 1) * qd];
                                        let g_t = &mut scratch.attn_gate[t * qd..(t + 1) * qd];
                                        for hi in 0..l_heads {
                                            let sb = hi * 2 * l_hd;
                                            let db = hi * l_hd;
                                            q_t[db..db + l_hd].copy_from_slice(&src_t[sb..sb + l_hd]);
                                            g_t[db..db + l_hd].copy_from_slice(&src_t[sb + l_hd..sb + 2 * l_hd]);
                                        }
                                    }
                                    gate_done = true;
                                    if b.shared_kv_src.is_none() {
                                        self.matmul_batch(wk, &scratch.h[..n_tok * d], n_tok, &mut scratch.k[..n_tok * kvd]);
                                        if let Some(wv_m) = wv.as_ref() {
                                            self.matmul_batch(wv_m, &scratch.h[..n_tok * d], n_tok, &mut scratch.v[..n_tok * kvd]);
                                        } else {
                                            scratch.v[..n_tok * kvd].copy_from_slice(&scratch.k[..n_tok * kvd]);
                                        }
                                        if let Some(bias) = bk {
                                            for t in 0..n_tok {
                                                add_bias(&mut scratch.k[t * kvd..(t + 1) * kvd], bias);
                                            }
                                            if wv.is_none() {
                                                for t in 0..n_tok {
                                                    add_bias(&mut scratch.v[t * kvd..(t + 1) * kvd], bias);
                                                }
                                            }
                                        }
                                        if let Some(bias) = bv {
                                            for t in 0..n_tok {
                                                add_bias(&mut scratch.v[t * kvd..(t + 1) * kvd], bias);
                                            }
                                        }
                                    }
                                } else if b.shared_kv_src.is_some() {
                                    self.matmul_batch(wq, &scratch.h[..n_tok * d], n_tok, &mut scratch.q[..n_tok * qd]);
                                    if let Some(bias) = bq {
                                        for t in 0..n_tok {
                                            add_bias(&mut scratch.q[t * qd..(t + 1) * qd], bias);
                                        }
                                    }
                                } else {
                                    let mut gpu_qkv = false;
                                    if n_tok == 1 && self.tensor_scales.is_empty() && !wq.hadamard_folded && !wk.hadamard_folded {
                                        if let (Some(cc), Some(wv_m)) = (self.cuda(), wv.as_ref()) {
                                            if !wv_m.hadamard_folded {
                                                if let Some((rt_q, dq, dk, dv)) = cc.get_triple_rt(
                                                    wq.cache_key(),
                                                    wk.cache_key(),
                                                    wv_m.cache_key(),
                                                ) {
                                                    if let Some(ref ag) = b.attn_gate {
                                                        if !ag.hadamard_folded {
                                                            if let Some((rt_ag, dag)) = cc.get_key_rt(ag.cache_key()) {
                                                                if rt_ag.info.device_ordinal == rt_q.info.device_ordinal {
                                                                    gpu_qkv = rt_q.matvec_multi_resident(&scratch.h[..d], d, &mut [
                                                                        (wq.dtype, dq, wq.rows, &mut scratch.q[..qd]),
                                                                        (wk.dtype, dk, wk.rows, &mut scratch.k[..kvd]),
                                                                        (wv_m.dtype, dv, wv_m.rows, &mut scratch.v[..kvd]),
                                                                        (ag.dtype, dag, ag.rows, &mut scratch.attn_gate[..qd]),
                                                                    ]);
                                                                    gate_done = gpu_qkv;
                                                                }
                                                            }
                                                        }
                                                    }
                                                    if !gpu_qkv {
                                                        gpu_qkv = rt_q.matvec_multi_resident(&scratch.h[..d], d, &mut [
                                                            (wq.dtype, dq, wq.rows, &mut scratch.q[..qd]),
                                                            (wk.dtype, dk, wk.rows, &mut scratch.k[..kvd]),
                                                            (wv_m.dtype, dv, wv_m.rows, &mut scratch.v[..kvd]),
                                                        ]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    if !gpu_qkv {
                                        if let Some(wv_m) = wv.as_ref() {
                                            let any_had = wq.hadamard_folded || wk.hadamard_folded || wv_m.hadamard_folded;
                                            if use_q8_multi && !any_had {
                                                if let Some(ref ag) = b.attn_gate {
                                                    if !ag.hadamard_folded {
                                                        simd_q8::matvec_multi_quant_q8_into(&scratch.h[..d], d, &mut [
                                                            (wq.dtype, wq.slice_shards(&self.mmap), wq.rows, &mut scratch.q[..qd]),
                                                            (wk.dtype, wk.slice_shards(&self.mmap), wk.rows, &mut scratch.k[..kvd]),
                                                            (wv_m.dtype, wv_m.slice_shards(&self.mmap), wv_m.rows, &mut scratch.v[..kvd]),
                                                            (ag.dtype, ag.slice_shards(&self.mmap), ag.rows, &mut scratch.attn_gate[..qd]),
                                                        ]);
                                                        gate_done = true;
                                                    } else {
                                                        simd_q8::matvec_multi_quant_q8_into(&scratch.h[..d], d, &mut [
                                                            (wq.dtype, wq.slice_shards(&self.mmap), wq.rows, &mut scratch.q[..qd]),
                                                            (wk.dtype, wk.slice_shards(&self.mmap), wk.rows, &mut scratch.k[..kvd]),
                                                            (wv_m.dtype, wv_m.slice_shards(&self.mmap), wv_m.rows, &mut scratch.v[..kvd]),
                                                        ]);
                                                    }
                                                } else {
                                                    simd_q8::matvec_multi_quant_q8_into(&scratch.h[..d], d, &mut [
                                                        (wq.dtype, wq.slice_shards(&self.mmap), wq.rows, &mut scratch.q[..qd]),
                                                        (wk.dtype, wk.slice_shards(&self.mmap), wk.rows, &mut scratch.k[..kvd]),
                                                        (wv_m.dtype, wv_m.slice_shards(&self.mmap), wv_m.rows, &mut scratch.v[..kvd]),
                                                    ]);
                                                }
                                            } else if n_tok > 1 && self.tensor_scales.is_empty() && self.dim > 256 && self.hadamard.is_none() && !any_had && self.cuda().map_or(true, |cc| !cc.has_key_any(wq.cache_key()) && !cc.has_key_any(wk.cache_key()) && !cc.has_key_any(wv_m.cache_key())) {
                                                let qfam = |dt: u32| match dt {
                                                    2 | 3 | 6 | 7 | 8 | 20 | 39 | 40 => 1u8,
                                                    10 | 11 | 12 | 13 | 14 => 2u8,
                                                    _ => 0u8,
                                                };
                                                let fq = qfam(wq.dtype);
                                                let acts: Vec<simd_q8::QuantAct<'_>> = (0..n_tok)
                                                    .map(|t| simd_q8::prepare_act(wq.dtype, &scratch.h[t * d..(t + 1) * d]))
                                                    .collect();
                                                let refs: Vec<&simd_q8::QuantAct<'_>> = acts.iter().collect();
                                                simd_q8::matmul_prepared_batch_into(wq.dtype, wq.slice_shards(&self.mmap), &refs, qd, d, &mut scratch.q[..n_tok * qd]);
                                                if qfam(wk.dtype) == fq {
                                                    simd_q8::matmul_prepared_batch_into(wk.dtype, wk.slice_shards(&self.mmap), &refs, kvd, d, &mut scratch.k[..n_tok * kvd]);
                                                } else {
                                                    self.matmul_batch(wk, &scratch.h[..n_tok * d], n_tok, &mut scratch.k[..n_tok * kvd]);
                                                }
                                                if qfam(wv_m.dtype) == fq {
                                                    simd_q8::matmul_prepared_batch_into(wv_m.dtype, wv_m.slice_shards(&self.mmap), &refs, kvd, d, &mut scratch.v[..n_tok * kvd]);
                                                } else {
                                                    self.matmul_batch(wv_m, &scratch.h[..n_tok * d], n_tok, &mut scratch.v[..n_tok * kvd]);
                                                }
                                                if let Some(ref ag) = b.attn_gate {
                                                    if !ag.hadamard_folded && qfam(ag.dtype) == fq && self.cuda().map_or(true, |cc| !cc.has_key_any(ag.cache_key())) {
                                                        simd_q8::matmul_prepared_batch_into(ag.dtype, ag.slice_shards(&self.mmap), &refs, ag.rows, d, &mut scratch.attn_gate[..n_tok * qd]);
                                                        gate_done = true;
                                                    }
                                                }
                                            } else {
                                                self.matmul_batch(wq, &scratch.h[..n_tok * d], n_tok, &mut scratch.q[..n_tok * qd]);
                                                self.matmul_batch(wk, &scratch.h[..n_tok * d], n_tok, &mut scratch.k[..n_tok * kvd]);
                                                self.matmul_batch(wv_m, &scratch.h[..n_tok * d], n_tok, &mut scratch.v[..n_tok * kvd]);
                                            }
                                        } else {
                                            // Tied K=V layer (Gemma-4 & general): copy raw K into V BEFORE k_norm/RoPE
                                            self.matmul_batch(wq, &scratch.h[..n_tok * d], n_tok, &mut scratch.q[..n_tok * qd]);
                                            self.matmul_batch(wk, &scratch.h[..n_tok * d], n_tok, &mut scratch.k[..n_tok * kvd]);
                                            scratch.v[..n_tok * kvd].copy_from_slice(&scratch.k[..n_tok * kvd]);
                                        }
                                    }
                                    if let Some(bias) = bq {
                                        for t in 0..n_tok {
                                            add_bias(&mut scratch.q[t * qd..(t + 1) * qd], bias);
                                        }
                                    }
                                    if let Some(bias) = bk {
                                        for t in 0..n_tok {
                                            add_bias(&mut scratch.k[t * kvd..(t + 1) * kvd], bias);
                                        }
                                        if wv.is_none() {
                                            for t in 0..n_tok {
                                                add_bias(&mut scratch.v[t * kvd..(t + 1) * kvd], bias);
                                            }
                                        }
                                    }
                                    if let Some(bias) = bv {
                                        for t in 0..n_tok {
                                            add_bias(&mut scratch.v[t * kvd..(t + 1) * kvd], bias);
                                        }
                                    }
                                }
                            }
                            AttnProj::Fused { wqkv, bqkv } => {
                                let tot = qd + 2 * kvd;
                                ensure_len(&mut scratch.qkv, n_tok * tot);
                                self.matmul_batch(wqkv, &scratch.h[..n_tok * d], n_tok, &mut scratch.qkv[..n_tok * tot]);
                                for t in 0..n_tok {
                                    let s = &mut scratch.qkv[t * tot..(t + 1) * tot];
                                    if let Some(bias) = bqkv {
                                        add_bias(s, bias);
                                    }
                                    scratch.q[t * qd..(t + 1) * qd].copy_from_slice(&s[0..qd]);
                                    scratch.k[t * kvd..(t + 1) * kvd].copy_from_slice(&s[qd..qd + kvd]);
                                    scratch.v[t * kvd..(t + 1) * kvd].copy_from_slice(&s[qd + kvd..tot]);
                                }
                            }
                            _ => unreachable!(),
                        }
                        if !loras.is_empty() {
                            use crate::native_lora::{apply_lora_stack_with_dora, LoraProj};
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::Q, &scratch.h[..n_tok * d], n_tok, &mut scratch.q[..n_tok * qd], &mut scratch.lora_tmp);
                            if b.shared_kv_src.is_none() {
                                apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::K, &scratch.h[..n_tok * d], n_tok, &mut scratch.k[..n_tok * kvd], &mut scratch.lora_tmp);
                                apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::V, &scratch.h[..n_tok * d], n_tok, &mut scratch.v[..n_tok * kvd], &mut scratch.lora_tmp);
                            }
                        }

                        // First pass per token: QK-norm + V-norm + RoPE (if not NoPE) + store K/V into KV cache
                        for t in 0..n_tok {
                            let pos = start_pos + t;
                            let rope_pos = pos.saturating_add(rope_offset);
                            let qt = &mut scratch.q[t * qd..(t + 1) * qd];
                            if let Some(ref qn) = b.qn {
                                norm_head(qt, l_heads, l_hd, qn, b.qn_b.as_deref(), self.eps, self.ln_eps);
                            }
                            if half > 0 {
                                let (cos_r, sin_r) = self.rope_cos_sin(rope_pos, use_swa_rope, half, &mut scratch.dyn_cos, &mut scratch.dyn_sin);
                                apply_rope(
                                    qt,
                                    l_heads,
                                    l_hd,
                                    half * 2,
                                    cos_r,
                                    sin_r,
                                    self.rope_neox,
                                );
                            }
                            if b.shared_kv_src.is_none() {
                                let kt = &mut scratch.k[t * kvd..(t + 1) * kvd];
                                let vt = &mut scratch.v[t * kvd..(t + 1) * kvd];
                                if let Some(ref kn) = b.kn {
                                    norm_head(kt, l_kv_heads, l_hd, kn, b.kn_b.as_deref(), self.eps, self.ln_eps);
                                }
                                if let Some(ref vn) = b.vn {
                                    norm_head(vt, l_kv_heads, l_hd, vn, None, self.eps, self.ln_eps);
                                } else if self.v_norm {
                                    rms_head_no_weight(vt, l_kv_heads, l_hd, self.eps);
                                }
                                if half > 0 {
                                    let (cos_r, sin_r) = self.rope_cos_sin(rope_pos, use_swa_rope, half, &mut scratch.dyn_cos, &mut scratch.dyn_sin);
                                    apply_rope(
                                        kt,
                                        l_kv_heads,
                                        l_hd,
                                        half * 2,
                                        cos_r,
                                        sin_r,
                                        self.rope_neox,
                                    );
                                }
                                kv.store(l, pos, kt, vt);
                            }
                        }

                        // Second pass: Single-Pass L1-Tiled FlashAttention-2 Online-Softmax GQA (with SWA + Softcap + TempScale + BasinKvTier cold merge)
                        let temp_sc = self.attn_temp_scale;
                        let use_basin_cold = swa_win == 0
                            && basin_kv.map_or(false, |(bk, bk_kvh, bk_hd)| {
                                l_kv_heads == bk_kvh
                                    && l_hd == bk_hd
                                    && l_kv_heads.saturating_mul(l_hd) == bk_kvh.saturating_mul(bk_hd)
                                    && bk.cold_blocks_layer(kv_layer) > 0
                            });
                        if parallel_attn && !use_basin_cold {
                            let kv_ref: &KvCache = kv;
                            let q_ref: &[f32] = &scratch.q[..n_tok * qd];
                            let attn_ptr = scratch.attn.as_mut_ptr() as usize;
                            simd::parallel_rows(l_heads, |h0, h1| {
                                for hi in h0..h1 {
                                    let kh = hi / gqa;
                                    let qb = hi * l_hd;
                                    for t in 0..n_tok {
                                        let pos = start_pos + t;
                                        let n_pos = pos + 1;
                                        let rope_pos = pos.saturating_add(rope_offset);
                                        let eff_scale = if temp_sc > 0.0 {
                                            scale * (1.0 + temp_sc * (((rope_pos / 512) + 1) as f32).ln())
                                        } else {
                                            scale
                                        };
                                        let q_head = &q_ref[t * qd + qb..t * qd + qb + l_hd];
                                        let o_head = unsafe {
                                            std::slice::from_raw_parts_mut(
                                                (attn_ptr as *mut f32).add(t * qd + qb),
                                                l_hd,
                                            )
                                        };
                                        kv_ref.flash_gqa_head_ext(kv_layer, n_pos, kh, q_head, eff_scale, swa_win, softcap, o_head);
                                    }
                                }
                            });
                        } else if use_basin_cold {
                            let (bk, _, _) = basin_kv.unwrap();
                            for t in 0..n_tok {
                                let pos = start_pos + t;
                                let n_pos = pos + 1;
                                let rope_pos = pos.saturating_add(rope_offset);
                                let eff_scale = if temp_sc > 0.0 {
                                    scale * (1.0 + temp_sc * (((rope_pos / 512) + 1) as f32).ln())
                                } else {
                                    scale
                                };
                                let qt = &scratch.q[t * qd..(t + 1) * qd];
                                let at = &mut scratch.attn[t * qd..(t + 1) * qd];
                                for hi in 0..l_heads {
                                    let kh = hi / gqa;
                                    let qb = hi * l_hd;
                                    let q_head = &qt[qb..qb + l_hd];
                                    let o_head = &mut at[qb..qb + l_hd];
                                    let (mut m_acc, mut l_acc) = kv.flash_gqa_head_state(
                                        kv_layer, n_pos, kh, q_head, eff_scale, 0, softcap, o_head,
                                    );
                                    bk.select_top_blocks(
                                        kv_layer,
                                        kh,
                                        q_head,
                                        32,
                                        &mut scratch.basin_blocks_tmp,
                                    );
                                    bk.attend_cold_selected(
                                        kv_layer,
                                        kh,
                                        q_head,
                                        eff_scale,
                                        softcap,
                                        &scratch.basin_blocks_tmp,
                                        &mut m_acc,
                                        &mut l_acc,
                                        o_head,
                                    );
                                    if l_acc > 0.0 {
                                        let inv_l = 1.0f32 / l_acc;
                                        for v in o_head.iter_mut() {
                                            *v *= inv_l;
                                        }
                                    }
                                }
                            }
                        } else {
                            for t in 0..n_tok {
                                let pos = start_pos + t;
                                let n_pos = pos + 1;
                                let rope_pos = pos.saturating_add(rope_offset);
                                let eff_scale = if temp_sc > 0.0 {
                                    scale * (1.0 + temp_sc * (((rope_pos / 512) + 1) as f32).ln())
                                } else {
                                    scale
                                };
                                let qt = &scratch.q[t * qd..(t + 1) * qd];
                                let at = &mut scratch.attn[t * qd..(t + 1) * qd];
                                for hi in 0..l_heads {
                                    let kh = hi / gqa;
                                    let qb = hi * l_hd;
                                    let q_head = &qt[qb..qb + l_hd];
                                    kv.flash_gqa_head_ext(kv_layer, n_pos, kh, q_head, eff_scale, swa_win, softcap, &mut at[qb..qb + l_hd]);
                                }
                            }
                        }

                        // MiniCPM5 / Qwen3-Next / Qwen3.5 Gated Attention: attn *= sigmoid(gate)
                        if b.attn_gate.is_some() || b.q_gate_interleaved {
                            if let Some(ref ag) = b.attn_gate {
                                if !gate_done {
                                    self.matmul_batch(ag, &scratch.h[..n_tok * d], n_tok, &mut scratch.attn_gate[..n_tok * qd]);
                                }
                            }
                            simd::sigmoid_mul_inplace(&mut scratch.attn[..n_tok * qd], &scratch.attn_gate[..n_tok * qd]);
                        }

                        self.matmul_batch(wo, &scratch.attn[..n_tok * qd], n_tok, &mut scratch.tmp[..n_tok * d]);
                        if let Some(ref bwo) = b.b_wo {
                            for t in 0..n_tok {
                                add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bwo);
                            }
                        }
                        if !loras.is_empty() {
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            crate::native_lora::apply_lora_stack_with_dora(
                                loras,
                                dr,
                                l as i32,
                                crate::native_lora::LoraProj::O,
                                &scratch.attn[..n_tok * qd],
                                n_tok,
                                &mut scratch.tmp[..n_tok * d],
                                &mut scratch.lora_tmp,
                            );
                        }
                        if let Some(ref pan) = b.post_attn_norm {
                            for t in 0..n_tok {
                                apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pan, b.post_attn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                            }
                        }
                        scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
                    }
                }
            }

            if let Some(ref n2) = b.n2 {
                if saved_par_h {
                    scratch.h[..n_tok * d].copy_from_slice(&scratch.h_par[..n_tok * d]);
                } else {
                    for t in 0..n_tok {
                        apply_norm(
                            &scratch.x[t * d..(t + 1) * d],
                            n2,
                            b.n2_b.as_deref(),
                            self.eps,
                            self.ln_eps,
                            &mut scratch.h[t * d..(t + 1) * d],
                        );
                    }
                }

                match &b.ffn {
                    FfnKind::None => {}
                    FfnKind::Dense { wg, wu, wd, bg, bu, bd } => {
                        let lff = wg.rows;
                        let mut gpu_gu = false;
                        if n_tok == 1 && self.tensor_scales.is_empty() && !wg.hadamard_folded && !wu.hadamard_folded {
                            if let Some(cc) = self.cuda() {
                                if let Some((rt_f, dg, du)) = cc.get_pair_rt(wg.cache_key(), wu.cache_key()) {
                                    gpu_gu = rt_f.matvec_multi_resident(&scratch.h[..d], d, &mut [
                                        (wg.dtype, dg, lff, &mut scratch.g_buf[..lff]),
                                        (wu.dtype, du, lff, &mut scratch.u_buf[..lff]),
                                    ]);
                                }
                            }
                        }
                        if !gpu_gu {
                            let gu_had = wg.hadamard_folded || wu.hadamard_folded;
                            if use_q8_multi && !gu_had {
                                simd_q8::matvec_multi_quant_q8_into(&scratch.h[..d], d, &mut [
                                    (wg.dtype, wg.slice_shards(&self.mmap), lff, &mut scratch.g_buf[..lff]),
                                    (wu.dtype, wu.slice_shards(&self.mmap), lff, &mut scratch.u_buf[..lff]),
                                ]);
                            } else if n_tok > 1 && self.tensor_scales.is_empty() && self.dim > 256 && self.hadamard.is_none() && !gu_had && self.cuda().map_or(true, |cc| !cc.has_key_any(wg.cache_key()) && !cc.has_key_any(wu.cache_key())) {
                                let qfam = |dt: u32| match dt {
                                    2 | 3 | 6 | 7 | 8 | 20 | 39 | 40 => 1u8,
                                    10 | 11 | 12 | 13 | 14 => 2u8,
                                    _ => 0u8,
                                };
                                let acts: Vec<simd_q8::QuantAct<'_>> = (0..n_tok)
                                    .map(|t| simd_q8::prepare_act(wg.dtype, &scratch.h[t * d..(t + 1) * d]))
                                    .collect();
                                let refs: Vec<&simd_q8::QuantAct<'_>> = acts.iter().collect();
                                simd_q8::matmul_prepared_batch_into(wg.dtype, wg.slice_shards(&self.mmap), &refs, lff, d, &mut scratch.g_buf[..n_tok * lff]);
                                if qfam(wu.dtype) == qfam(wg.dtype) {
                                    simd_q8::matmul_prepared_batch_into(wu.dtype, wu.slice_shards(&self.mmap), &refs, lff, d, &mut scratch.u_buf[..n_tok * lff]);
                                } else {
                                    self.matmul_batch(wu, &scratch.h[..n_tok * d], n_tok, &mut scratch.u_buf[..n_tok * lff]);
                                }
                            } else {
                                self.matmul_batch(wg, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff]);
                                self.matmul_batch(wu, &scratch.h[..n_tok * d], n_tok, &mut scratch.u_buf[..n_tok * lff]);
                            }
                        }
                        if let Some(bias) = bg {
                            for t in 0..n_tok { add_bias(&mut scratch.g_buf[t * lff..(t + 1) * lff], bias); }
                        }
                        if let Some(bias) = bu {
                            for t in 0..n_tok { add_bias(&mut scratch.u_buf[t * lff..(t + 1) * lff], bias); }
                        }
                        if !loras.is_empty() {
                            use crate::native_lora::{apply_lora_stack_with_dora, LoraProj};
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::Gate, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff], &mut scratch.lora_tmp);
                            apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::Up, &scratch.h[..n_tok * d], n_tok, &mut scratch.u_buf[..n_tok * lff], &mut scratch.lora_tmp);
                        }
                        apply_act_gated(self.act, &mut scratch.g_buf[..n_tok * lff], &scratch.u_buf[..n_tok * lff]);
                        self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                        if let Some(bias) = bd {
                            for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); }
                        }
                        if !loras.is_empty() {
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            crate::native_lora::apply_lora_stack_with_dora(loras, dr, l as i32, crate::native_lora::LoraProj::Down, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d], &mut scratch.lora_tmp);
                        }
                    }
                    FfnKind::DenseFused { wgu, wd, bgu, bd } => {
                        let lff = wd.cols;
                        ensure_len(&mut scratch.qkv, n_tok * 2 * lff);
                        self.matmul_batch(wgu, &scratch.h[..n_tok * d], n_tok, &mut scratch.qkv[..n_tok * 2 * lff]);
                        for t in 0..n_tok {
                            let base = t * 2 * lff;
                            if let Some(bias) = bgu {
                                add_bias(&mut scratch.qkv[base..base + 2 * lff], bias);
                            }
                            scratch.g_buf[t * lff..(t + 1) * lff].copy_from_slice(&scratch.qkv[base..base + lff]);
                            scratch.u_buf[t * lff..(t + 1) * lff].copy_from_slice(&scratch.qkv[base + lff..base + 2 * lff]);
                        }
                        if !loras.is_empty() {
                            use crate::native_lora::{apply_lora_stack_with_dora, LoraProj};
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::Gate, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff], &mut scratch.lora_tmp);
                            apply_lora_stack_with_dora(loras, dr, l as i32, LoraProj::Up, &scratch.h[..n_tok * d], n_tok, &mut scratch.u_buf[..n_tok * lff], &mut scratch.lora_tmp);
                        }
                        apply_act_gated(self.act, &mut scratch.g_buf[..n_tok * lff], &scratch.u_buf[..n_tok * lff]);
                        self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                        if let Some(bias) = bd {
                            for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); }
                        }
                        if !loras.is_empty() {
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            crate::native_lora::apply_lora_stack_with_dora(loras, dr, l as i32, crate::native_lora::LoraProj::Down, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d], &mut scratch.lora_tmp);
                        }
                    }
                    FfnKind::DenseNoGate { wu, wd, bu, bd } => {
                        let lff = wu.rows;
                        self.matmul_batch(wu, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff]);
                        if let Some(bias) = bu {
                            for t in 0..n_tok { add_bias(&mut scratch.g_buf[t * lff..(t + 1) * lff], bias); }
                        }
                        if !loras.is_empty() {
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            crate::native_lora::apply_lora_stack_with_dora(loras, dr, l as i32, crate::native_lora::LoraProj::Up, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff], &mut scratch.lora_tmp);
                        }
                        apply_act_nogate(self.act, &mut scratch.g_buf[..n_tok * lff]);
                        self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                        if let Some(bias) = bd {
                            for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); }
                        }
                        if !loras.is_empty() {
                            let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                            crate::native_lora::apply_lora_stack_with_dora(loras, dr, l as i32, crate::native_lora::LoraProj::Down, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d], &mut scratch.lora_tmp);
                        }
                    }
                    FfnKind::Moe {
                        router,
                        router_b,
                        exp_probs_b,
                        gate_exps,
                        up_exps,
                        gate_up_exps,
                        down_exps,
                        exp_gate_stride,
                        exp_up_stride,
                        exp_gu_stride,
                        exp_down_stride,
                        exp_ff,
                        n_exp,
                        top_k,
                        norm_weights,
                        use_sigmoid,
                        gating_func,
                        exp_scale,
                        sh_g,
                        sh_u,
                        sh_d,
                        sh_gate_inp,
                    } => {
                        let h_owned = std::mem::take(&mut scratch.h);
                        let mut tmp_owned = std::mem::take(&mut scratch.tmp);
                        self.run_moe_batch(
                            l as i32,
                            router,
                            router_b,
                            exp_probs_b,
                            gate_exps,
                            up_exps,
                            gate_up_exps,
                            down_exps,
                            *exp_gate_stride,
                            *exp_up_stride,
                            *exp_gu_stride,
                            *exp_down_stride,
                            *exp_ff,
                            *n_exp,
                            *top_k,
                            *norm_weights,
                            *use_sigmoid,
                            *gating_func,
                            *exp_scale,
                            sh_g,
                            sh_u,
                            sh_d,
                            sh_gate_inp,
                            &h_owned[..n_tok * d],
                            n_tok,
                            draft_top_k_cap,
                            poc,
                            loras,
                            moe_oracle.as_deref_mut(),
                            &mut tmp_owned[..n_tok * d],
                            scratch,
                        );
                        scratch.h = h_owned;
                        scratch.tmp = tmp_owned;
                    }
                }

                if let Some(ref pfn) = b.post_ffn_norm {
                    for t in 0..n_tok {
                        apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pfn, b.post_ffn_norm_b.as_deref(), self.post_norm_eps, self.ln_eps);
                    }
                }
                // Optional Dual-Branch Parallel Dense FFN alongside MoE (e.g. Gemma-4 26B-A4B)
                if let Some(ref dd) = b.dual_dense {
                    ensure_len(&mut scratch.tmp2, n_tok * d);
                    scratch.tmp2[..n_tok * d].copy_from_slice(&scratch.tmp[..n_tok * d]);
                    if let Some(ref pn) = dd.pre_norm {
                        for t in 0..n_tok {
                            apply_norm(
                                &scratch.x[t * d..(t + 1) * d],
                                pn,
                                dd.pre_norm_b.as_deref(),
                                self.eps,
                                self.ln_eps,
                                &mut scratch.h[t * d..(t + 1) * d],
                            );
                        }
                    }
                    match &dd.ffn {
                        FfnKind::Dense { wg, wu, wd, bg, bu, bd } => {
                            let lff = wg.rows;
                            self.matmul_batch(wg, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff]);
                            self.matmul_batch(wu, &scratch.h[..n_tok * d], n_tok, &mut scratch.u_buf[..n_tok * lff]);
                            if let Some(bias) = bg { for t in 0..n_tok { add_bias(&mut scratch.g_buf[t * lff..(t + 1) * lff], bias); } }
                            if let Some(bias) = bu { for t in 0..n_tok { add_bias(&mut scratch.u_buf[t * lff..(t + 1) * lff], bias); } }
                            apply_act_gated(self.act, &mut scratch.g_buf[..n_tok * lff], &scratch.u_buf[..n_tok * lff]);
                            self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                            if let Some(bias) = bd { for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); } }
                        }
                        FfnKind::DenseFused { wgu, wd, bgu, bd } => {
                            let lff = wd.cols;
                            ensure_len(&mut scratch.qkv, n_tok * 2 * lff);
                            self.matmul_batch(wgu, &scratch.h[..n_tok * d], n_tok, &mut scratch.qkv[..n_tok * 2 * lff]);
                            for t in 0..n_tok {
                                let base = t * 2 * lff;
                                if let Some(bias) = bgu { add_bias(&mut scratch.qkv[base..base + 2 * lff], bias); }
                                scratch.g_buf[t * lff..(t + 1) * lff].copy_from_slice(&scratch.qkv[base..base + lff]);
                                scratch.u_buf[t * lff..(t + 1) * lff].copy_from_slice(&scratch.qkv[base + lff..base + 2 * lff]);
                            }
                            apply_act_gated(self.act, &mut scratch.g_buf[..n_tok * lff], &scratch.u_buf[..n_tok * lff]);
                            self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                            if let Some(bias) = bd { for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); } }
                        }
                        FfnKind::DenseNoGate { wu, wd, bu, bd } => {
                            let lff = wu.rows;
                            self.matmul_batch(wu, &scratch.h[..n_tok * d], n_tok, &mut scratch.g_buf[..n_tok * lff]);
                            if let Some(bias) = bu { for t in 0..n_tok { add_bias(&mut scratch.g_buf[t * lff..(t + 1) * lff], bias); } }
                            apply_act_nogate(self.act, &mut scratch.g_buf[..n_tok * lff]);
                            self.matmul_batch(wd, &scratch.g_buf[..n_tok * lff], n_tok, &mut scratch.tmp[..n_tok * d]);
                            if let Some(bias) = bd { for t in 0..n_tok { add_bias(&mut scratch.tmp[t * d..(t + 1) * d], bias); } }
                        }
                        _ => { scratch.tmp[..n_tok * d].fill(0.0); }
                    }
                    if let Some(ref pfn1) = dd.post_norm {
                        for t in 0..n_tok {
                            apply_norm_inplace(&mut scratch.tmp[t * d..(t + 1) * d], pfn1, dd.post_norm_b.as_deref(), self.eps, self.ln_eps);
                        }
                    }
                    simd::add_inplace_f32(&mut scratch.tmp[..n_tok * d], &scratch.tmp2[..n_tok * d]);
                }
                scale_residual_add(&mut scratch.x[..n_tok * d], &mut scratch.tmp[..n_tok * d], self.residual_scale);
            }

            // Gemma-4 Per-Layer Embedding gated residual (E2B / E4B)
            if let (Some(ref ple_l), Some(ref pg)) = (&b.ple_layer, &self.ple_global) {
                let s0 = l * pg.ple_dim;
                let s1 = s0 + pg.ple_dim;
                for t in 0..n_tok {
                    let base = t * ple_tot;
                    ple_l.apply(
                        sdata,
                        &mut scratch.x[t * d..(t + 1) * d],
                        &scratch.ple_flat[base + s0..base + s1],
                        self.eps,
                        &mut scratch.ple_g_tmp,
                        &mut scratch.ple_d_tmp,
                    );
                }
            }
            // Per-layer residual output scale (scalar or per-channel LayerScale vector `[dim]`)
            if let Some(ref lv) = b.layer_out_scale_vec {
                for t in 0..n_tok {
                    let row = &mut scratch.x[t * d..(t + 1) * d];
                    for i in 0..d {
                        row[i] *= lv[i];
                    }
                }
            } else if (b.layer_out_scale - 1.0).abs() > 1e-6 {
                let ls = b.layer_out_scale;
                for v in &mut scratch.x[..n_tok * d] {
                    *v *= ls;
                }
            }
        }

        if !compute_logits {
            return;
        }
        let head = self.out_head.as_ref().unwrap_or(&self.emb);
        if all_logits {
            for t in 0..n_tok {
                apply_norm(
                    &scratch.x[t * d..(t + 1) * d],
                    &self.out_norm,
                    self.out_norm_b.as_deref(),
                    self.eps,
                    self.ln_eps,
                    &mut scratch.h[t * d..(t + 1) * d],
                );
            }
            self.matmul_batch(head, &scratch.h[..n_tok * d], n_tok, logits_out);
            if let Some(ref ob) = self.out_bias {
                for t in 0..n_tok {
                    add_bias(&mut logits_out[t * self.vocab..(t + 1) * self.vocab], ob);
                }
            }
            if !loras.is_empty() {
                let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                crate::native_lora::apply_lora_stack_with_dora(
                    loras,
                    dr,
                    -1,
                    crate::native_lora::LoraProj::LmHead,
                    &scratch.h[..n_tok * d],
                    n_tok,
                    &mut logits_out[..n_tok * self.vocab],
                    &mut scratch.lora_tmp,
                );
            }
            if (self.logit_scale - 1.0).abs() > 1e-6 {
                let ls = self.logit_scale;
                for v in &mut logits_out[..n_tok * self.vocab] {
                    *v *= ls;
                }
            }
            if self.logit_softcap > 0.0 {
                let cap = self.logit_softcap;
                let inv = 1.0 / cap;
                for v in &mut logits_out[..n_tok * self.vocab] {
                    if v.is_finite() {
                        *v = (*v * inv).tanh() * cap;
                    }
                }
            }
            if !self.suppress_ids.is_empty() {
                for t in 0..n_tok {
                    let row = &mut logits_out[t * self.vocab..(t + 1) * self.vocab];
                    for &sid in &self.suppress_ids {
                        if sid < self.vocab {
                            row[sid] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        } else {
            let last = n_tok - 1;
            apply_norm(
                &scratch.x[last * d..(last + 1) * d],
                &self.out_norm,
                self.out_norm_b.as_deref(),
                self.eps,
                self.ln_eps,
                &mut scratch.h[..d],
            );
            self.matvec_one(head, &scratch.h[..d], &mut logits_out[..self.vocab]);
            if let Some(ref ob) = self.out_bias {
                add_bias(&mut logits_out[..self.vocab], ob);
            }
            if !loras.is_empty() {
                let dr = if scratch.dora_ratios.is_empty() { None } else { Some(&scratch.dora_ratios) };
                crate::native_lora::apply_lora_stack_with_dora(
                    loras,
                    dr,
                    -1,
                    crate::native_lora::LoraProj::LmHead,
                    &scratch.h[..d],
                    1,
                    &mut logits_out[..self.vocab],
                    &mut scratch.lora_tmp,
                );
            }
            if (self.logit_scale - 1.0).abs() > 1e-6 {
                let ls = self.logit_scale;
                for v in &mut logits_out[..self.vocab] {
                    *v *= ls;
                }
            }
            if self.logit_softcap > 0.0 {
                let cap = self.logit_softcap;
                let inv = 1.0 / cap;
                for v in &mut logits_out[..self.vocab] {
                    if v.is_finite() {
                        *v = (*v * inv).tanh() * cap;
                    }
                }
            }
            if !self.suppress_ids.is_empty() {
                for &sid in &self.suppress_ids {
                    if sid < self.vocab {
                        logits_out[sid] = f32::NEG_INFINITY;
                    }
                }
            }
        }
    }

    /// Persistent Multi-Turn Generation with Prefix KV Reuse, Batched Prefill,
    /// Zero-Weight Suffix Speculative Verification, Attention Sink, and Canonical Sampling.
    pub fn generate_with_session(
        &self,
        sess: &mut NativeSession,
        prompt_ids: &[usize],
        max_tokens: usize,
        sample: &SampleParams,
        on_piece: impl FnMut(&str) -> bool,
    ) -> (String, Vec<f32>, NativeStats) {
        self.generate_with_session_constrained(sess, prompt_ids, max_tokens, sample, None, on_piece)
    }

    /// Constrained Generation supporting incremental Grammar / JSON-Schema Logit Masking + GPU LM-Head Argmax.
    pub fn generate_with_session_constrained(
        &self,
        sess: &mut NativeSession,
        prompt_ids: &[usize],
        max_tokens: usize,
        sample: &SampleParams,
        mut constraint: Option<&mut dyn TokenConstraint>,
        mut on_piece: impl FnMut(&str) -> bool,
    ) -> (String, Vec<f32>, NativeStats) {
        let max_pos = self.ctx;
        struct TelemetryReqGuard;
        impl Drop for TelemetryReqGuard {
            fn drop(&mut self) {
                crate::gpu_probe::global_telemetry().request_finished();
            }
        }
        crate::gpu_probe::global_telemetry().request_started();
        let _tel_guard = TelemetryReqGuard;
        self.ensure_dora_ratios(sess);
        if let Some(ref im) = self.inkling2 {
            let t_pf0 = Instant::now();
            let pf_ids = if prompt_ids.len() >= max_pos {
                &prompt_ids[prompt_ids.len() - (max_pos - 1)..]
            } else {
                prompt_ids
            };
            if let Some(ref mut g) = sess.reasoning_guard {
                self.init_reasoning_guard_for_prompt(pf_ids, g);
            }
            let mut lcp = 0usize;
            let max_lcp = sess.cached_ids.len().min(pf_ids.len());
            while lcp < max_lcp && sess.cached_ids[lcp] == pf_ids[lcp] {
                lcp += 1;
            }
            let isess = sess.ink.as_mut().unwrap();
            if lcp != isess.pos || lcp == pf_ids.len() {
                isess.reset();
                sess.cached_ids.clear();
                lcp = 0;
            }
            let new_slice = &pf_ids[lcp..];
            let has_constraint = constraint.is_some() || sess.reasoning_guard.is_some();
            let greedy_pure = !has_constraint
                && sample.temperature <= 0.0
                && (sample.repeat_penalty - 1.0).abs() < 1e-4;
            let mut cur_logits = vec![0.0f32; self.vocab];
            let mut precomputed_next_id: Option<usize> = None;
            for (idx, &tid) in new_slice.iter().enumerate() {
                let is_last = idx + 1 == new_slice.len();
                let pid = im.forward_one(
                    isess,
                    self.cuda(),
                    &sess.loras,
                    tid,
                    is_last,
                    greedy_pure && is_last,
                    &mut cur_logits,
                );
                if is_last {
                    precomputed_next_id = pid;
                }
            }
            sess.cached_ids.extend_from_slice(new_slice);
            sess.pos = isess.pos;
            let first_logits = cur_logits.clone();
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let mut out_text = String::new();
            let mut pending_utf8: Vec<u8> = Vec::new();
            let mut reply_ids: Vec<usize> = Vec::with_capacity(max_tokens.min(4096));
            let mut gen_tokens = 0usize;
            let mut step_counter = 0u64;
            let mut hit_stop = false;
            let mut cancelled = false;
            while gen_tokens < max_tokens && isess.pos < max_pos {
                let next_id = if let Some(pid) = precomputed_next_id.take() {
                    pid
                } else {
                    let mut allow_gr = true;
                    if let Some(ref mut guard) = sess.reasoning_guard {
                        if guard.state() == ReasoningGuardState::WaitingUtf8Boundary {
                            let cand_id = simd::argmax_f32(&cur_logits[..self.vocab]);
                            let cand_bytes = self.decode_token_bytes(cand_id);
                            guard.check_utf8_boundary(&cand_bytes);
                        }
                        if guard.mask_logits(&mut cur_logits[..self.vocab]).is_some() {
                            allow_gr = false;
                        } else if guard.state() != ReasoningGuardState::Closed {
                            allow_gr = false;
                        }
                    }
                    if allow_gr {
                        if let Some(ref mut gr) = constraint {
                            gr.mask_logits(self, &mut cur_logits);
                        }
                    }
                    sample_next(&cur_logits, &reply_ids, sample, step_counter)
                };
                step_counter += 1;
                if self.stop_ids.contains(&next_id) {
                    hit_stop = true;
                    break;
                }
                let tok_b = self.decode_token_bytes(next_id);
                let allow_accept = if let Some(ref mut guard) = sess.reasoning_guard {
                    let was_closed = guard.state() == ReasoningGuardState::Closed;
                    guard.on_token_emitted(next_id, &tok_b);
                    was_closed && guard.state() == ReasoningGuardState::Closed
                } else {
                    true
                };
                let grammar_done = if allow_accept {
                    if let Some(ref mut gr) = constraint {
                        gr.accept_token(self, next_id)
                    } else {
                        false
                    }
                } else {
                    false
                };
                reply_ids.push(next_id);
                pending_utf8.extend(tok_b);
                let piece = drain_valid_utf8(&mut pending_utf8);
                gen_tokens += 1;
                if !piece.is_empty() {
                    out_text.push_str(&piece);
                    if sample.stop_strings.iter().any(|s| !s.is_empty() && out_text.ends_with(s)) {
                        hit_stop = true;
                        break;
                    }
                    if !on_piece(&piece) {
                        cancelled = true;
                        break;
                    }
                }
                if grammar_done {
                    hit_stop = true;
                    break;
                }
                if gen_tokens >= max_tokens || isess.pos + 1 >= max_pos {
                    break;
                }
                precomputed_next_id = im.forward_one(
                    isess,
                    self.cuda(),
                    &sess.loras,
                    next_id,
                    true,
                    greedy_pure,
                    &mut cur_logits,
                );
                sess.cached_ids.push(next_id);
                sess.pos = isess.pos;
            }
            if !pending_utf8.is_empty() {
                let tail = String::from_utf8_lossy(&pending_utf8);
                out_text.push_str(&tail);
                let _ = on_piece(&tail);
            }
            let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
            let tok_per_sec = if decode_ms > 0.0 && gen_tokens > 0 {
                (gen_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            crate::gpu_probe::global_telemetry().record_request(
                pf_ids.len() as u64,
                lcp as u64,
                gen_tokens as u64,
                prefill_ms.round().max(0.0) as u64,
                decode_ms.round().max(0.0) as u64,
                false,
                if cancelled {
                    "cancelled"
                } else if hit_stop {
                    "stop"
                } else {
                    "length"
                },
            );
            return (
                out_text,
                first_logits,
                NativeStats {
                    prompt_tokens: pf_ids.len(),
                    cached_prefix_tokens: lcp,
                    gen_tokens,
                    spec_proposed: 0,
                    spec_accepted: 0,
                    prefill_ms,
                    decode_ms,
                    tok_per_sec,
                    ctx_used: isess.pos,
                    ctx_max: max_pos,
                    kv_quant: "f32-swa",
                    cs_head_skip_pct: 0.0,
                    avg_active_experts: im.top_k as f32,
                },
            );
        }
        if let Some(ref nm) = self.nemochonk {
            let t_pf0 = Instant::now();
            let pf_ids = if prompt_ids.len() >= max_pos {
                &prompt_ids[prompt_ids.len() - (max_pos - 1)..]
            } else {
                prompt_ids
            };
            if let Some(ref mut g) = sess.reasoning_guard {
                self.init_reasoning_guard_for_prompt(pf_ids, g);
            }
            let mut lcp = 0usize;
            let max_lcp = sess.cached_ids.len().min(pf_ids.len());
            while lcp < max_lcp && sess.cached_ids[lcp] == pf_ids[lcp] {
                lcp += 1;
            }
            let nsess = sess.nemo.as_mut().unwrap();
            if lcp != nsess.pos || lcp == pf_ids.len() {
                nsess.reset();
                sess.cached_ids.clear();
                lcp = 0;
            }
            let new_slice = &pf_ids[lcp..];
            let has_constraint = constraint.is_some() || sess.reasoning_guard.is_some();
            let greedy_pure = !has_constraint
                && sample.temperature <= 0.0
                && (sample.repeat_penalty - 1.0).abs() < 1e-4
                && self.suppress_ids.is_empty();
            let mut cur_logits = vec![0.0f32; self.vocab];
            let mut precomputed_next_id: Option<usize> = None;
            for (idx, &tid) in new_slice.iter().enumerate() {
                let is_last = idx + 1 == new_slice.len();
                let pid = nm.forward_one(
                    nsess,
                    self.cuda(),
                    tid,
                    is_last,
                    greedy_pure && is_last,
                    &mut cur_logits,
                );
                if is_last {
                    precomputed_next_id = pid;
                    if precomputed_next_id.is_none() {
                        for &sid in &self.suppress_ids {
                            if sid < self.vocab {
                                cur_logits[sid] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
            sess.cached_ids.extend_from_slice(new_slice);
            sess.pos = nsess.pos;
            let first_logits = cur_logits.clone();
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let mut out_text = String::new();
            let mut pending_utf8: Vec<u8> = Vec::new();
            let mut reply_ids: Vec<usize> = Vec::with_capacity(max_tokens.min(4096));
            let mut gen_tokens = 0usize;
            let mut step_counter = 0u64;
            let mut hit_stop = false;
            let mut cancelled = false;
            while gen_tokens < max_tokens && nsess.pos < max_pos {
                let next_id = if let Some(pid) = precomputed_next_id.take() {
                    pid
                } else {
                    let mut allow_gr = true;
                    if let Some(ref mut guard) = sess.reasoning_guard {
                        if guard.state() == ReasoningGuardState::WaitingUtf8Boundary {
                            let cand_id = simd::argmax_f32(&cur_logits[..self.vocab]);
                            let cand_bytes = self.decode_token_bytes(cand_id);
                            guard.check_utf8_boundary(&cand_bytes);
                        }
                        if guard.mask_logits(&mut cur_logits[..self.vocab]).is_some() {
                            allow_gr = false;
                        } else if guard.state() != ReasoningGuardState::Closed {
                            allow_gr = false;
                        }
                    }
                    if allow_gr {
                        if let Some(ref mut gr) = constraint {
                            gr.mask_logits(self, &mut cur_logits);
                        }
                    }
                    sample_next(&cur_logits, &reply_ids, sample, step_counter)
                };
                step_counter += 1;
                if self.stop_ids.contains(&next_id) {
                    hit_stop = true;
                    break;
                }
                let tok_b = self.decode_token_bytes(next_id);
                let allow_accept = if let Some(ref mut guard) = sess.reasoning_guard {
                    let was_closed = guard.state() == ReasoningGuardState::Closed;
                    guard.on_token_emitted(next_id, &tok_b);
                    was_closed && guard.state() == ReasoningGuardState::Closed
                } else {
                    true
                };
                let grammar_done = if allow_accept {
                    if let Some(ref mut gr) = constraint {
                        gr.accept_token(self, next_id)
                    } else {
                        false
                    }
                } else {
                    false
                };
                reply_ids.push(next_id);
                pending_utf8.extend(tok_b);
                let piece = drain_valid_utf8(&mut pending_utf8);
                gen_tokens += 1;
                if !piece.is_empty() {
                    out_text.push_str(&piece);
                    if sample.stop_strings.iter().any(|s| !s.is_empty() && out_text.ends_with(s)) {
                        hit_stop = true;
                        break;
                    }
                    if !on_piece(&piece) {
                        cancelled = true;
                        break;
                    }
                }
                if grammar_done {
                    hit_stop = true;
                    break;
                }
                if gen_tokens >= max_tokens || nsess.pos + 1 >= max_pos {
                    break;
                }
                precomputed_next_id = nm.forward_one(
                    nsess,
                    self.cuda(),
                    next_id,
                    true,
                    greedy_pure,
                    &mut cur_logits,
                );
                if precomputed_next_id.is_none() {
                    for &sid in &self.suppress_ids {
                        if sid < self.vocab {
                            cur_logits[sid] = f32::NEG_INFINITY;
                        }
                    }
                }
                sess.cached_ids.push(next_id);
                sess.pos = nsess.pos;
            }
            if !pending_utf8.is_empty() {
                let tail = String::from_utf8_lossy(&pending_utf8);
                out_text.push_str(&tail);
                let _ = on_piece(&tail);
            }
            let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
            let tok_per_sec = if decode_ms > 0.0 && gen_tokens > 0 {
                (gen_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            crate::gpu_probe::global_telemetry().record_request(
                pf_ids.len() as u64,
                lcp as u64,
                gen_tokens as u64,
                prefill_ms.round().max(0.0) as u64,
                decode_ms.round().max(0.0) as u64,
                false,
                if cancelled {
                    "cancelled"
                } else if hit_stop {
                    "stop"
                } else {
                    "length"
                },
            );
            return (
                out_text,
                first_logits,
                NativeStats {
                    prompt_tokens: pf_ids.len(),
                    cached_prefix_tokens: lcp,
                    gen_tokens,
                    spec_proposed: 0,
                    spec_accepted: 0,
                    prefill_ms,
                    decode_ms,
                    tok_per_sec,
                    ctx_used: nsess.pos,
                    ctx_max: max_pos,
                    kv_quant: "f16-mqa-gdp",
                    cs_head_skip_pct: 0.0,
                    avg_active_experts: nm.top_k as f32,
                },
            );
        }
        if let Some(ref dm) = self.deepseek41 {
            let t_pf0 = Instant::now();
            let pf_ids = if prompt_ids.len() >= max_pos {
                &prompt_ids[prompt_ids.len() - (max_pos - 1)..]
            } else {
                prompt_ids
            };
            if let Some(ref mut g) = sess.reasoning_guard {
                self.init_reasoning_guard_for_prompt(pf_ids, g);
            }
            let mut lcp = 0usize;
            let max_lcp = sess.cached_ids.len().min(pf_ids.len());
            while lcp < max_lcp && sess.cached_ids[lcp] == pf_ids[lcp] {
                lcp += 1;
            }
            let dsess = sess.ds41.as_mut().unwrap();
            if lcp != dsess.pos || lcp == pf_ids.len() {
                dsess.reset();
                sess.cached_ids.clear();
                lcp = 0;
            }
            let new_slice = &pf_ids[lcp..];
            let has_constraint = constraint.is_some() || sess.reasoning_guard.is_some();
            let greedy_pure = !has_constraint
                && sample.temperature <= 0.0
                && (sample.repeat_penalty - 1.0).abs() < 1e-4
                && self.suppress_ids.is_empty();
            let mut cur_logits = vec![0.0f32; self.vocab];
            let mut precomputed_next_id: Option<usize> = None;
            for (idx, &tid) in new_slice.iter().enumerate() {
                let is_last = idx + 1 == new_slice.len();
                let pid = dm.forward_one(
                    dsess,
                    self.cuda(),
                    tid,
                    is_last,
                    greedy_pure && is_last,
                    &mut cur_logits,
                );
                if is_last {
                    precomputed_next_id = pid;
                    if precomputed_next_id.is_none() {
                        for &sid in &self.suppress_ids {
                            if sid < self.vocab {
                                cur_logits[sid] = f32::NEG_INFINITY;
                            }
                        }
                    }
                }
            }
            sess.cached_ids.extend_from_slice(new_slice);
            sess.pos = dsess.pos;
            let first_logits = cur_logits.clone();
            let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

            let t_dec0 = Instant::now();
            let mut out_text = String::new();
            let mut pending_utf8: Vec<u8> = Vec::new();
            let mut reply_ids: Vec<usize> = Vec::with_capacity(max_tokens.min(4096));
            let mut gen_tokens = 0usize;
            let mut step_counter = 0u64;
            let mut hit_stop = false;
            let mut cancelled = false;
            while gen_tokens < max_tokens && dsess.pos < max_pos {
                let next_id = if let Some(pid) = precomputed_next_id.take() {
                    pid
                } else {
                    let mut allow_gr = true;
                    if let Some(ref mut guard) = sess.reasoning_guard {
                        if guard.state() == ReasoningGuardState::WaitingUtf8Boundary {
                            let cand_id = simd::argmax_f32(&cur_logits[..self.vocab]);
                            let cand_bytes = self.decode_token_bytes(cand_id);
                            guard.check_utf8_boundary(&cand_bytes);
                        }
                        if guard.mask_logits(&mut cur_logits[..self.vocab]).is_some() {
                            allow_gr = false;
                        } else if guard.state() != ReasoningGuardState::Closed {
                            allow_gr = false;
                        }
                    }
                    if allow_gr {
                        if let Some(ref mut gr) = constraint {
                            gr.mask_logits(self, &mut cur_logits);
                        }
                    }
                    sample_next(&cur_logits, &reply_ids, sample, step_counter)
                };
                step_counter += 1;
                if self.stop_ids.contains(&next_id) {
                    hit_stop = true;
                    break;
                }
                let tok_b = self.decode_token_bytes(next_id);
                let allow_accept = if let Some(ref mut guard) = sess.reasoning_guard {
                    let was_closed = guard.state() == ReasoningGuardState::Closed;
                    guard.on_token_emitted(next_id, &tok_b);
                    was_closed && guard.state() == ReasoningGuardState::Closed
                } else {
                    true
                };
                let grammar_done = if allow_accept {
                    if let Some(ref mut gr) = constraint {
                        gr.accept_token(self, next_id)
                    } else {
                        false
                    }
                } else {
                    false
                };
                reply_ids.push(next_id);
                pending_utf8.extend(tok_b);
                let piece = drain_valid_utf8(&mut pending_utf8);
                gen_tokens += 1;
                if !piece.is_empty() {
                    out_text.push_str(&piece);
                    if sample.stop_strings.iter().any(|s| !s.is_empty() && out_text.ends_with(s)) {
                        hit_stop = true;
                        break;
                    }
                    if !on_piece(&piece) {
                        cancelled = true;
                        break;
                    }
                }
                if grammar_done {
                    hit_stop = true;
                    break;
                }
                if gen_tokens >= max_tokens || dsess.pos + 1 >= max_pos {
                    break;
                }
                precomputed_next_id = dm.forward_one(
                    dsess,
                    self.cuda(),
                    next_id,
                    true,
                    greedy_pure,
                    &mut cur_logits,
                );
                if precomputed_next_id.is_none() {
                    for &sid in &self.suppress_ids {
                        if sid < self.vocab {
                            cur_logits[sid] = f32::NEG_INFINITY;
                        }
                    }
                }
                sess.cached_ids.push(next_id);
                sess.pos = dsess.pos;
            }
            if !pending_utf8.is_empty() {
                let tail = String::from_utf8_lossy(&pending_utf8);
                out_text.push_str(&tail);
                let _ = on_piece(&tail);
            }
            let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
            let tok_per_sec = if decode_ms > 0.0 && gen_tokens > 0 {
                (gen_tokens as f64) / (decode_ms / 1000.0)
            } else {
                0.0
            };
            crate::gpu_probe::global_telemetry().record_request(
                pf_ids.len() as u64,
                lcp as u64,
                gen_tokens as u64,
                prefill_ms.round().max(0.0) as u64,
                decode_ms.round().max(0.0) as u64,
                false,
                if cancelled {
                    "cancelled"
                } else if hit_stop {
                    "stop"
                } else {
                    "length"
                },
            );
            return (
                out_text,
                first_logits,
                NativeStats {
                    prompt_tokens: pf_ids.len(),
                    cached_prefix_tokens: lcp,
                    gen_tokens,
                    spec_proposed: 0,
                    spec_accepted: 0,
                    prefill_ms,
                    decode_ms,
                    tok_per_sec,
                    ctx_used: dsess.pos,
                    ctx_max: max_pos,
                    kv_quant: "f16-mla-dsa",
                    cs_head_skip_pct: 0.0,
                    avg_active_experts: dm.top_k as f32,
                },
            );
        }
        let poc = sess.poc;
        sess.scratch.moe_exp_sum = 0;
        sess.scratch.moe_exp_calls = 0;
        sess.scratch.oracle_prefetches_emitted = 0;
        let t_pf0 = Instant::now();

        // Compute exact LCP prefix reuse against persistent session KV cache
        let pf_ids = if prompt_ids.len() >= max_pos {
            &prompt_ids[prompt_ids.len() - (max_pos - 1)..]
        } else {
            prompt_ids
        };
        if let Some(ref mut g) = sess.reasoning_guard {
            self.init_reasoning_guard_for_prompt(pf_ids, g);
        }
        let mut lcp = 0usize;
        let max_lcp = sess.cached_ids.len().min(pf_ids.len());
        while lcp < max_lcp && sess.cached_ids[lcp] == pf_ids[lcp] {
            lcp += 1;
        }
        // Always compute at least the last prompt token if lcp == pf_ids.len() and we need fresh logits
        if lcp == pf_ids.len() && lcp > 0 {
            lcp -= 1;
        }
        let basin_has_cold = sess.basin_kv.as_ref().map_or(false, |b| b.cold_tokens() > 0);
        if basin_has_cold && (lcp == 0 || lcp < sess.pos) {
            sess.reset_basin_kv();
            sess.rope_offset = 0;
            lcp = 0;
        }
        if self.has_recurrent && lcp != sess.pos {
            sess.reset();
            lcp = 0;
        }
        sess.cached_ids.truncate(lcp);
        sess.pos = lcp;
        sess.gpu_kv_synced_pos = sess.gpu_kv_synced_pos.min(lcp);

        let has_constraint = constraint.is_some() || sess.reasoning_guard.is_some();
        let greedy_pure = !has_constraint
            && sample.temperature <= 0.0
            && (sample.repeat_penalty - 1.0).abs() < 1e-4;

        // Zero-PCIe-Sync GPU-Resident (or Hybrid Zero-Sync MoE) path: activates automatically
        // whenever Attention + Router + Shared Expert + LM-Head are pinned in VRAM and pos fits in `gpu_kv_ctx`!
        let gpu_res_kv_cap = self
            .cuda()
            .and_then(|c| c.resident.as_ref())
            .map(|r| r.gpu_kv_ctx)
            .unwrap_or(0);
        let pf_end = sess.pos + pf_ids.len().saturating_sub(lcp);
        let use_gpu_resident = sess.loras.is_empty()
            && sess.basin_kv.is_none()
            && sess.rope_offset == 0
            && self.tensor_scales.is_empty()
            && poc.sketch_head_k == 0
            && poc.moe_max_k == 0
            && poc.moe_mass_tau <= 0.0
            && gpu_res_kv_cap > 0
            && pf_end <= gpu_res_kv_cap;
        if use_gpu_resident && sess.gpu_kv.is_none() {
            if let Some(cc) = self.cuda() {
                let per_kvd = self.per_layer_gpu_kvd();
                if let Some(gkv) = self.alloc_gpu_kv_adaptive(cc, &per_kvd, gpu_res_kv_cap, pf_end) {
                    sess.gpu_kv = Some(gkv);
                    sess.gpu_kv_synced_pos = 0;
                }
            }
        }
        let mut gpu_res_active =
            use_gpu_resident && sess.gpu_kv.as_ref().map_or(false, |g| pf_end <= g.ctx);
        if !gpu_res_active && sess.gpu_kv_synced_pos > 0 {
            // Switching from GPU-resident to CPU path: sync GPU KV back to CPU first so CPU is authoritative!
            self.sync_gpu_kv_to_cpu(sess);
            sess.gpu_kv_synced_pos = 0;
        } else if gpu_res_active && lcp > 0 && sess.gpu_kv_synced_pos < lcp {
            // Hydrate GPU FP16 KV cache from CPU KV (e.g. after NVMe reload or Prefix-Fork!)
            if !self.sync_cpu_kv_to_gpu(sess, lcp) {
                sess.gpu_kv = None;
                gpu_res_active = false;
            }
        }

        let new_slice = &pf_ids[lcp..];
        let mut cur_logits = vec![0.0f32; self.vocab];
        let mut precomputed_next_id: Option<usize> = None;
        if !new_slice.is_empty() {
            if gpu_res_active {
                let use_gpu_am = greedy_pure && self.suppress_ids.is_empty();
                let out_mode = cuda_gpu::ResidentOut::Logits(&mut cur_logits);
                let start_pf_pos = sess.pos;
                let pf_res = self.exec_cuda_resident_batch(
                    sess,
                    new_slice,
                    start_pf_pos,
                    &[],
                    None,
                    out_mode,
                );
                if let Ok(_res_opt) = pf_res {
                    for &sid in &self.suppress_ids {
                        if sid < self.vocab {
                            cur_logits[sid] = f32::NEG_INFINITY;
                        }
                    }
                    if use_gpu_am {
                        precomputed_next_id = Some(simd::argmax_f32(&cur_logits[..self.vocab]));
                    }
                    sess.pos += new_slice.len();
                    sess.gpu_kv_synced_pos = sess.pos;
                    sess.cached_ids.extend_from_slice(new_slice);
                } else {
                    // Fallback cleanly to hybrid path: preserve existing GPU KV [0..lcp) into CPU BEFORE dropping GPU KV!
                    self.sync_gpu_kv_to_cpu(sess);
                    sess.gpu_kv = None;
                    sess.gpu_kv_synced_pos = 0;
                    let chunk_cap = if self.is_moe { 32 } else { 8 };
                    let mut off = 0usize;
                    while off < new_slice.len() {
                        let c = (new_slice.len() - off).min(chunk_cap);
                        let is_last = off + c == new_slice.len();
                        let basin_kvh = sess.basin_kv_heads;
                        let basin_hd = sess.basin_head_dim;
                        let rope_off = sess.rope_offset;
                        self.forward_chunk_impl_ext(
                            &mut sess.kv,
                            sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                            rope_off,
                            &mut sess.hybrid_states,
                            sess.moe_oracle.as_mut(),
                            &new_slice[off..off + c],
                            sess.pos,
                            false,
                            is_last,
                            0,
                            &poc,
                            &sess.loras,
                            &[],
                            None,
                            &mut cur_logits,
                            &mut sess.scratch,
                        );
                        sess.pos += c;
                        off += c;
                    }
                    sess.cached_ids.extend_from_slice(new_slice);
                }
            } else {
                // Batched Prefill GEMM in balanced chunks (32 for MoE expert-grouping, 8 for Dense L1 reuse)
                // Only compute expensive lm_head logits on the FINAL prefill chunk!
                let chunk_cap = if self.is_moe { 32 } else { 8 };
                let mut off = 0usize;
                while off < new_slice.len() {
                    let c = (new_slice.len() - off).min(chunk_cap);
                    let is_last = off + c == new_slice.len();
                    let basin_kvh = sess.basin_kv_heads;
                    let basin_hd = sess.basin_head_dim;
                    let rope_off = sess.rope_offset;
                    self.forward_chunk_impl_ext(
                        &mut sess.kv,
                        sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                        rope_off,
                        &mut sess.hybrid_states,
                        sess.moe_oracle.as_mut(),
                        &new_slice[off..off + c],
                        sess.pos,
                        false,
                        is_last,
                        0,
                        &poc,
                        &sess.loras,
                        &[],
                        None,
                        &mut cur_logits,
                        &mut sess.scratch,
                    );
                    sess.pos += c;
                    off += c;
                }
                sess.cached_ids.extend_from_slice(new_slice);
            }
        }
        gpu_res_active = use_gpu_resident && sess.gpu_kv.is_some();
        let first_logits = cur_logits.clone();
        sess.drafter.reset();
        sess.drafter.ingest(&sess.cached_ids);
        let prefill_ms = t_pf0.elapsed().as_secs_f64() * 1000.0;

        let t_dec0 = Instant::now();
        let mut out_text = String::new();
        let mut pending_utf8: Vec<u8> = Vec::new();
        let mut atem_norm = AtemStreamNormalizer::new(self, pf_ids);
        let mut reply_ids: Vec<usize> = Vec::with_capacity(max_tokens.min(4096));
        let mut gen_tokens = 0usize;
        let has_lm_lora = sess.has_lm_head_lora();
        let head_m = self.out_head.as_ref().unwrap_or(&self.emb);
        let head_has_scale = self.tensor_scale_meta(head_m).is_some();
        let head_is_had_ptq = (head_m.dtype == 143 || head_m.hadamard_folded) && self.hadamard.is_some();
        let head_gpu_ptr = if !has_lm_lora
            && !head_has_scale
            && !head_is_had_ptq
            && self.out_bias.is_none()
            && self.logit_scale > 0.0
            && greedy_pure
            && self.logit_softcap <= 0.0
            && self.suppress_ids.is_empty()
            && !gpu_res_active
        {
            self.cuda()
                .and_then(|cc| cc.get_key_rt(head_m.cache_key()).map(|(rt_h, p)| (rt_h, head_m.dtype, p)))
        } else {
            None
        };
        let allow_spec = greedy_pure && !gpu_res_active && !self.has_recurrent && max_tokens >= 8 && self.dim >= 512;
        let use_cs_head = !has_lm_lora
            && !head_has_scale
            && self.out_bias.is_none()
            && !head_is_had_ptq
            && self.suppress_ids.is_empty()
            && poc.exact_cs_head
            && greedy_pure
            && self.logit_softcap <= 0.0
            && !gpu_res_active
            && head_gpu_ptr.is_none()
            && self.dim > 256;
        // Pre-warm Centered Cauchy-Schwarz / 128-dim Sketch LM-Head Indexes before decode timer if enabled
        let cs_idx = if use_cs_head { self.get_cs_head_index() } else { None };
        let sk_idx = if !has_lm_lora
            && !head_has_scale
            && self.out_bias.is_none()
            && !head_is_had_ptq
            && self.suppress_ids.is_empty()
            && (poc.sketch_head_k > 0 || poc.moe_spec_shortlist)
            && greedy_pure
            && self.logit_softcap <= 0.0
            && !gpu_res_active
            && head_gpu_ptr.is_none()
            && self.dim >= 128
        {
            self.get_sketch_head_index()
        } else {
            None
        };
        let mut cs_eval_total = 0usize;
        let mut cs_rows_total = 0usize;

        // Build compact 4,096-row active shortlist for lossless `MoE-Spec` draft head when enabled
        let mut shortlist: Vec<usize> = Vec::new();
        let mut short_logits: Vec<f32> = Vec::new();
        if poc.moe_spec_shortlist && allow_spec && self.is_moe {
            let mut seen = vec![false; self.vocab];
            let base_cap = 2048.min(self.vocab);
            for id in 0..base_cap {
                seen[id] = true;
                shortlist.push(id);
            }
            for &id in &sess.cached_ids {
                if id < self.vocab && !seen[id] {
                    seen[id] = true;
                    shortlist.push(id);
                }
            }
            // Add top-1024 runner-ups from initial prefill logits for strong domain coverage
            let mut top_l: Vec<(usize, f32)> = cur_logits.iter().copied().enumerate().collect();
            let k_top = 1024.min(self.vocab);
            if k_top < top_l.len() {
                top_l.select_nth_unstable_by(k_top, |a, b| b.1.total_cmp(&a.1));
                top_l.truncate(k_top);
            }
            for (id, _) in top_l {
                if !seen[id] && shortlist.len() < 4096 {
                    seen[id] = true;
                    shortlist.push(id);
                }
            }
            short_logits.resize(shortlist.len(), 0.0);
        }

        let mut step_counter = 0u64;
        let mut finish_reason = "length";
        while gen_tokens < max_tokens {
            // H2O (Heavy-Hitter Oracle) + Attention-Sink eviction with exact per-delta inverse RoPE re-rotation
            // + optional non-destructive `BasinKvTier` NVFP4 cold archival!
            if sess.pos + 8 >= max_pos && max_pos > sess.sink + 32 {
                let drop_n = (max_pos - sess.sink) / 4;
                if drop_n > 0 && sess.sink + drop_n < sess.pos {
                    if gpu_res_active {
                        self.sync_gpu_kv_to_cpu(sess);
                    }
                    let recent_keep = ((max_pos - sess.sink) / 2).max(16);
                    let keep = sess.kv.compute_h2o_keep_plan(sess.sink, drop_n, sess.pos, recent_keep);
                    let basin_kvh = sess.basin_kv_heads;
                    let basin_hd = sess.basin_head_dim;
                    let basin_kvd = basin_kvh.saturating_mul(basin_hd);
                    let mut demoted_any_cold = false;
                    if let Some(ref mut basin) = sess.basin_kv {
                        let mut kept_mask = vec![false; sess.pos];
                        for &kp in &keep {
                            if kp < kept_mask.len() {
                                kept_mask[kp] = true;
                            }
                        }
                        let mut k_ev = Vec::new();
                        let mut v_ev = Vec::new();
                        for li in 0..self.layers {
                            let Some(blk) = self.blks.get(li) else {
                                continue;
                            };
                            // Skip SWA, shared-KV, or heterogeneous geometry layers so BasinKvTier never corrupts cold rows!
                            if blk.swa_window > 0 || blk.shared_kv_src.is_some() {
                                continue;
                            }
                            let (kvh, hd, kvd) = sess.kv.layer_geom(li);
                            if kvd == 0 || kvd != basin_kvd || kvh != basin_kvh || hd != basin_hd {
                                continue;
                            }
                            k_ev.clear();
                            v_ev.clear();
                            let mut kf = vec![0.0f32; kvd];
                            let mut vf = vec![0.0f32; kvd];
                            let mut cnt = 0usize;
                            for p in 0..sess.pos {
                                if !kept_mask[p] {
                                    sess.kv.load_f32(li, p, &mut kf, &mut vf);
                                    k_ev.extend_from_slice(&kf);
                                    v_ev.extend_from_slice(&vf);
                                    cnt += 1;
                                }
                            }
                            if cnt > 0 {
                                basin.demote_block(li, &k_ev, &v_ev, cnt);
                                demoted_any_cold = true;
                            }
                        }
                    }
                    let new_pos = keep.len();
                    if sess.basin_kv.is_some() && (demoted_any_cold || sess.basin_kv.as_ref().map_or(false, |b| b.cold_tokens() > 0)) {
                        // Preserve exact original monotonic RoPE rotations on both archived cold keys and kept hot keys,
                        // and advance `sess.rope_offset` so future queries always have `query_rope_pos > old_key_rope_pos`!
                        sess.kv.compact_kv_h2o(&keep, |_, _, _, _| {});
                        sess.rope_offset = sess.rope_offset.saturating_add(sess.pos.saturating_sub(new_pos));
                    } else {
                        let mut rot_cache: HashMap<(bool, usize), (Vec<f32>, Vec<f32>)> = HashMap::new();
                        sess.kv.compact_kv_h2o(&keep, |li, old_p, new_p, k_head| {
                            let Some(blk) = self.blks.get(li) else { return; };
                            let delta = old_p - new_p;
                            match &blk.attn {
                                AttnProj::Mla(mla) => {
                                    let half_g = self.inv_freqs.len();
                                    let (c_inv, s_inv) = rot_cache.entry((false, delta)).or_insert_with(|| {
                                        let mut c = vec![0.0f32; half_g];
                                        let mut s = vec![0.0f32; half_g];
                                        let neg_shift = -(delta as f64);
                                        for i in 0..half_g {
                                            let ang = neg_shift * self.inv_freqs[i];
                                            c[i] = ang.cos() as f32;
                                            s[i] = ang.sin() as f32;
                                        }
                                        (c, s)
                                    });
                                    let pe_s = mla.qk_nope_dim;
                                    let pe_e = pe_s + mla.qk_rope_dim;
                                    if pe_e <= k_head.len() {
                                        let rdim = mla.qk_rope_dim.min(half_g * 2);
                                        apply_rope(&mut k_head[pe_s..pe_e], 1, mla.qk_rope_dim, rdim, c_inv, s_inv, self.rope_neox);
                                    }
                                }
                                _ => {
                                    let use_swa = blk.is_swa && !self.inv_freqs_swa.is_empty();
                                    let freqs = if use_swa { &self.inv_freqs_swa } else { &self.inv_freqs };
                                    let half_f = freqs.len();
                                    let (c_inv, s_inv) = rot_cache.entry((use_swa, delta)).or_insert_with(|| {
                                        let mut c = vec![0.0f32; half_f];
                                        let mut s = vec![0.0f32; half_f];
                                        let neg_shift = -(delta as f64);
                                        for i in 0..half_f {
                                            let ang = neg_shift * freqs[i];
                                            c[i] = ang.cos() as f32;
                                            s[i] = ang.sin() as f32;
                                        }
                                        (c, s)
                                    });
                                    let l_hd = blk.l_hd.min(k_head.len());
                                    let rdim = blk.l_rope_dim.min(l_hd).min(half_f * 2);
                                    apply_rope(&mut k_head[..l_hd], 1, l_hd, rdim, c_inv, s_inv, self.rope_neox);
                                }
                            }
                        });
                    }
                    // Invalidate prefix reuse past sink since middle tokens were selectively evicted
                    sess.cached_ids.truncate(sess.sink);
                    sess.pos = new_pos;
                    if gpu_res_active {
                        if !self.sync_cpu_kv_to_gpu(sess, new_pos) {
                            sess.gpu_kv = None;
                            gpu_res_active = false;
                        }
                    }
                }
            }
            if sess.pos >= max_pos {
                break;
            }

            let next_id = if let Some(pid) = precomputed_next_id.take() {
                pid
            } else {
                let mut allow_grammar = true;
                if let Some(ref mut guard) = sess.reasoning_guard {
                    if guard.state() == ReasoningGuardState::WaitingUtf8Boundary {
                        let cand_id = simd::argmax_f32(&cur_logits[..self.vocab]);
                        let cand_bytes = self.decode_token_bytes(cand_id);
                        guard.check_utf8_boundary(&cand_bytes);
                    }
                    if guard.mask_logits(&mut cur_logits[..self.vocab]).is_some() {
                        allow_grammar = false;
                    } else if guard.state() != ReasoningGuardState::Closed {
                        allow_grammar = false;
                    }
                }
                if allow_grammar {
                    if let Some(ref mut gr) = constraint {
                        gr.mask_logits(self, &mut cur_logits);
                    }
                }
                sample_next(&cur_logits, &reply_ids, sample, step_counter)
            };
            step_counter += 1;
            if self.stop_ids.contains(&next_id) {
                finish_reason = "stop";
                break;
            }

            let tok_bytes = self.decode_token_bytes(next_id);
            let allow_grammar_accept = if let Some(ref mut guard) = sess.reasoning_guard {
                let was_closed = guard.state() == ReasoningGuardState::Closed;
                guard.on_token_emitted(next_id, &tok_bytes);
                was_closed && guard.state() == ReasoningGuardState::Closed
            } else {
                true
            };
            let grammar_done = if allow_grammar_accept {
                if let Some(ref mut gr) = constraint {
                    gr.accept_token(self, next_id)
                } else {
                    false
                }
            } else {
                false
            };

            reply_ids.push(next_id);
            sess.drafter.push_token(next_id);
            let piece = atem_norm.push_token(next_id, &tok_bytes, &mut pending_utf8);
            gen_tokens += 1;
            if !piece.is_empty() {
                out_text.push_str(&piece);
                if sample.stop_strings.iter().any(|s| !s.is_empty() && out_text.ends_with(s)) {
                    finish_reason = "stop";
                    break;
                }
                if !on_piece(&piece) {
                    finish_reason = "cancelled";
                    break;
                }
            }
            if grammar_done || gen_tokens >= max_tokens || sess.pos + 1 >= max_pos {
                if grammar_done {
                    finish_reason = "stop";
                }
                break;
            }

            // 1. Try Zero-Weight Suffix Speculative Verification (up to 8 tokens matching M<=8 AVX2 tile!)
            let t_prop0 = Instant::now();
            let mut used_moe_spec = false;
            let mut draft = if allow_spec && sess.pos + 10 < max_pos {
                sess.drafter.propose((max_tokens - gen_tokens).min(8))
            } else {
                Vec::new()
            };

            // 2. Lossless Self-Speculative MoE-Spec (Sub-Expert Top-2 Draft + 4K Shortlist Head -> Exact Full Verify):
            //    When `poc.moe_spec_shortlist` is enabled on large-vocab MoE, evaluates ONLY the 4K active shortlist
            //    during draft (48x smaller than 196K lm_head!), then verifies ALL tokens with exact full top_k & vocab!
            let try_moe_spec = draft.is_empty()
                && allow_spec
                && self.is_moe
                && sess.pos + 6 < max_pos
                && (poc.moe_spec_shortlist || self.vocab <= 32768);
            if try_moe_spec {
                if sess.moe_spec_cooldown > 0 {
                    sess.moe_spec_cooldown -= 1;
                } else {
                    let max_rem = max_tokens.saturating_sub(gen_tokens + 1);
                    let k_draft = if sess.moe_spec_ewma >= 0.65 { 3 } else { 2 }.min(max_rem);
                    if k_draft >= 2 {
                        used_moe_spec = true;
                        let head = self.out_head.as_ref().unwrap_or(&self.emb);
                        let head_raw = head.slice_shards(&self.mmap);
                        let use_short = !has_lm_lora && !head_has_scale && self.out_bias.is_none() && poc.moe_spec_shortlist && !shortlist.is_empty() && self.vocab > shortlist.len() * 2;
                        if use_short && !shortlist.contains(&next_id) && shortlist.len() < 4096 {
                            shortlist.push(next_id);
                            short_logits.push(0.0);
                        }
                        let mut d_logits = if use_short {
                            Vec::new()
                        } else {
                            let mut v = std::mem::take(&mut sess.scratch.draft_logits);
                            ensure_len(&mut v, self.vocab);
                            v
                        };
                        let mut prev_tok = next_id;
                        for di in 0..k_draft {
                            if use_short {
                                let basin_kvh = sess.basin_kv_heads;
                                let basin_hd = sess.basin_head_dim;
                                let rope_off = sess.rope_offset;
                                self.forward_chunk_impl_ext(
                                    &mut sess.kv,
                                    sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                                    rope_off,
                                    &mut sess.hybrid_states,
                                    sess.moe_oracle.as_mut(),
                                    &[prev_tok],
                                    sess.pos + di,
                                    false,
                                    false, // Skip 412 MB full lm_head during draft!
                                    2,     // Sub-expert Top-2 fast draft!
                                    &poc,
                                    &sess.loras,
                                    &[],
                                    None,
                                    &mut [],
                                    &mut sess.scratch,
                                );
                                let d = self.dim;
                                apply_norm(&sess.scratch.x[..d], &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut sess.scratch.h[..d]);
                                let d_tok = if let Some(sk) = sk_idx {
                                    // Full-196K coverage via 128-dim Int8 Sketch (24 MB -> ~1 ms) + exact Top-256 re-rank!
                                    sk.sketch_argmax(head.dtype, head_raw, &sess.scratch.h[..d], 256, &[]).0
                                } else {
                                    simd_q8::matvec_rows_selected_q8_into(
                                        head.dtype,
                                        head_raw,
                                        &sess.scratch.h[..d],
                                        self.vocab,
                                        d,
                                        &shortlist,
                                        &mut short_logits,
                                    );
                                    shortlist[simd::argmax_f32(&short_logits)]
                                };
                                draft.push(d_tok);
                                prev_tok = d_tok;
                                if self.stop_ids.contains(&d_tok) {
                                    break;
                                }
                            } else {
                                let basin_kvh = sess.basin_kv_heads;
                                let basin_hd = sess.basin_head_dim;
                                let rope_off = sess.rope_offset;
                                self.forward_chunk_impl_ext(
                                    &mut sess.kv,
                                    sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                                    rope_off,
                                    &mut sess.hybrid_states,
                                    sess.moe_oracle.as_mut(),
                                    &[prev_tok],
                                    sess.pos + di,
                                    false,
                                    true,
                                    2,
                                    &poc,
                                    &sess.loras,
                                    &[],
                                    None,
                                    &mut d_logits[..self.vocab],
                                    &mut sess.scratch,
                                );
                                let d_tok = sample_next(&d_logits[..self.vocab], &reply_ids, sample, step_counter + di as u64);
                                draft.push(d_tok);
                                prev_tok = d_tok;
                                if self.stop_ids.contains(&d_tok) {
                                    break;
                                }
                            }
                        }
                        if !use_short {
                            sess.scratch.draft_logits = d_logits;
                        }
                    }
                }
            }

            if !draft.is_empty() {
                let prop_ms = t_prop0.elapsed().as_millis() as u64;
                let t_ver0 = Instant::now();
                let d_n = draft.len().min(16);
                let mut verify_in_arr = [0usize; 17];
                verify_in_arr[0] = next_id;
                verify_in_arr[1..1 + d_n].copy_from_slice(&draft[..d_n]);
                let verify_in = &verify_in_arr[..1 + d_n];
                let vlen = verify_in.len();
                let mut all_l = std::mem::take(&mut sess.scratch.all_l);
                ensure_len(&mut all_l, vlen * self.vocab);
                let base_pos = sess.pos;
                let basin_kvh = sess.basin_kv_heads;
                let basin_hd = sess.basin_head_dim;
                let rope_off = sess.rope_offset;
                self.forward_chunk_impl_ext(
                    &mut sess.kv,
                    sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                    rope_off,
                    &mut sess.hybrid_states,
                    sess.moe_oracle.as_mut(),
                    verify_in,
                    base_pos,
                    true,
                    true,
                    0, // Exact full-top_k verification (overwrites any draft KV slots cleanly!)
                    &poc,
                    &sess.loras,
                    &[],
                    None,
                    &mut all_l[..vlen * self.vocab],
                    &mut sess.scratch,
                );
                let ver_ms = t_ver0.elapsed().as_millis() as u64;
                if sess.cached_ids.len() == base_pos {
                    sess.cached_ids.push(next_id);
                }

                let mut accepted = 0usize;
                let mut stopped = false;
                for i in 0..d_n {
                    let row_l = &all_l[i * self.vocab..(i + 1) * self.vocab];
                    let target_tok = sample_next(row_l, &reply_ids, sample, step_counter);
                    if target_tok == draft[i] {
                        if self.stop_ids.contains(&target_tok) {
                            finish_reason = "stop";
                            stopped = true;
                            break;
                        }
                        accepted += 1;
                        step_counter += 1;
                        reply_ids.push(target_tok);
                        if sess.cached_ids.len() == base_pos + accepted {
                            sess.cached_ids.push(target_tok);
                        }
                        sess.drafter.push_token(target_tok);
                        let acc_bytes = self.decode_token_bytes(target_tok);
                        let p = atem_norm.push_token(target_tok, &acc_bytes, &mut pending_utf8);
                        gen_tokens += 1;
                        if !p.is_empty() {
                            out_text.push_str(&p);
                            if sample.stop_strings.iter().any(|s| !s.is_empty() && out_text.ends_with(s)) {
                                finish_reason = "stop";
                                stopped = true;
                                break;
                            }
                            if !on_piece(&p) {
                                finish_reason = "cancelled";
                                stopped = true;
                                break;
                            }
                        }
                        if gen_tokens >= max_tokens {
                            stopped = true;
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if used_moe_spec {
                    let acc_rate = (accepted as f32) / (d_n.max(1) as f32);
                    sess.moe_spec_ewma = sess.moe_spec_ewma * 0.7 + acc_rate * 0.3;
                    if accepted == 0 {
                        sess.moe_spec_misses += 1;
                        if sess.moe_spec_misses >= 2 {
                            sess.moe_spec_cooldown = (8usize << (sess.moe_spec_misses - 2).min(2)).min(32);
                        }
                    } else {
                        sess.moe_spec_misses = 0;
                    }
                    sess.drafter.total_proposed += d_n;
                    sess.drafter.total_accepted += accepted;
                } else {
                    sess.drafter.observe(d_n, accepted);
                }
                crate::gpu_probe::global_telemetry().record_speculative_round(
                    d_n as u32,
                    d_n as u64,
                    accepted as u64,
                    prop_ms,
                    ver_ms,
                );
                sess.pos = base_pos + 1 + accepted;
                let next_row = accepted;
                cur_logits.copy_from_slice(&all_l[next_row * self.vocab..(next_row + 1) * self.vocab]);
                sess.scratch.all_l = all_l;
                if stopped {
                    break;
                }
            } else if gpu_res_active {
                // Zero-PCIe-Sync GPU-Resident, Hybrid Zero-Sync MoE, OR Partial-Layer Split-Resident Decode!
                let base_pos = sess.pos;
                let use_gpu_am = greedy_pure && self.suppress_ids.is_empty();
                let out_mode = if use_gpu_am {
                    cuda_gpu::ResidentOut::Argmax
                } else {
                    cuda_gpu::ResidentOut::Logits(&mut cur_logits)
                };
                let dec_res = self.exec_cuda_resident_batch(
                    sess,
                    &[next_id],
                    base_pos,
                    &[],
                    None,
                    out_mode,
                );
                if let Ok(res_opt) = dec_res {
                    if let Some((best_id, _)) = res_opt {
                        precomputed_next_id = Some(best_id);
                    } else {
                        for &sid in &self.suppress_ids {
                            if sid < self.vocab {
                                cur_logits[sid] = f32::NEG_INFINITY;
                            }
                        }
                    }
                } else {
                    // Preserve GPU KV [0..base_pos) into CPU BEFORE dropping GPU KV and switching to CPU decode!
                    self.sync_gpu_kv_to_cpu(sess);
                    sess.gpu_kv = None;
                    sess.gpu_kv_synced_pos = 0;
                    gpu_res_active = false;
                    let basin_kvh = sess.basin_kv_heads;
                    let basin_hd = sess.basin_head_dim;
                    let rope_off = sess.rope_offset;
                    self.forward_chunk_impl_ext(
                        &mut sess.kv,
                        sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                        rope_off,
                        &mut sess.hybrid_states,
                        sess.moe_oracle.as_mut(),
                        &[next_id],
                        base_pos,
                        false,
                        true,
                        0,
                        &poc,
                        &sess.loras,
                        &[],
                        None,
                        &mut cur_logits,
                        &mut sess.scratch,
                    );
                }
                if sess.cached_ids.len() == base_pos {
                    sess.cached_ids.push(next_id);
                }
                sess.pos = base_pos + 1;
                if gpu_res_active {
                    sess.gpu_kv_synced_pos = sess.pos;
                }
            } else {
                let base_pos = sess.pos;
                let basin_kvh = sess.basin_kv_heads;
                let basin_hd = sess.basin_head_dim;
                let rope_off = sess.rope_offset;
                if let Some((cc, h_dt, d_head)) = head_gpu_ptr {
                    // GPU-Resident LM-Head + Parallel Argmax (6 KB PCIe transfer instead of 786 KB logits!)
                    self.forward_chunk_impl_ext(
                        &mut sess.kv,
                        sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                        rope_off,
                        &mut sess.hybrid_states,
                        sess.moe_oracle.as_mut(),
                        &[next_id],
                        base_pos,
                        false,
                        false,
                        0,
                        &poc,
                        &sess.loras,
                        &[],
                        None,
                        &mut [],
                        &mut sess.scratch,
                    );
                    let d = self.dim;
                    apply_norm(&sess.scratch.x[..d], &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut sess.scratch.h[..d]);
                    if self.out_bias.is_none() {
                        if let Some((best_id, _)) = cc.head_argmax_resident(h_dt, d_head, &sess.scratch.h[..d], self.vocab, d) {
                            precomputed_next_id = Some(best_id);
                        }
                    }
                    if precomputed_next_id.is_none() {
                        let head = self.out_head.as_ref().unwrap_or(&self.emb);
                        self.matvec_one(head, &sess.scratch.h[..d], &mut cur_logits[..self.vocab]);
                        if let Some(ref ob) = self.out_bias {
                            add_bias(&mut cur_logits[..self.vocab], ob);
                        }
                    }
                } else if poc.sketch_head_k > 0 {
                    if let Some(sk) = sk_idx {
                        // 128-dim Top-Energy-Channel Int8 Coarse-to-Fine LM-Head (17x less LM-Head DRAM!)
                        self.forward_chunk_impl_ext(
                            &mut sess.kv,
                            sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                            rope_off,
                            &mut sess.hybrid_states,
                            sess.moe_oracle.as_mut(),
                            &[next_id],
                            base_pos,
                            false,
                            false,
                            0,
                            &poc,
                            &sess.loras,
                            &[],
                            None,
                            &mut [],
                            &mut sess.scratch,
                        );
                        let d = self.dim;
                        apply_norm(&sess.scratch.x[..d], &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut sess.scratch.h[..d]);
                        let head = self.out_head.as_ref().unwrap_or(&self.emb);
                        let mut seeds: Vec<usize> = Vec::with_capacity(64);
                        seeds.push(next_id);
                        for &id in reply_ids.iter().rev().take(32) {
                            seeds.push(id);
                        }
                        let (best_id, _) = sk.sketch_argmax(
                            head.dtype,
                            head.slice_shards(&self.mmap),
                            &sess.scratch.h[..d],
                            poc.sketch_head_k,
                            &seeds,
                        );
                        cs_eval_total += poc.sketch_head_k.min(self.vocab);
                        cs_rows_total += self.vocab;
                        precomputed_next_id = Some(best_id);
                    } else {
                        self.forward_chunk_impl_ext(
                            &mut sess.kv,
                            sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                            rope_off,
                            &mut sess.hybrid_states,
                            sess.moe_oracle.as_mut(),
                            &[next_id],
                            base_pos,
                            false,
                            true,
                            0,
                            &poc,
                            &sess.loras,
                            &[],
                            None,
                            &mut cur_logits,
                            &mut sess.scratch,
                        );
                    }
                } else if let Some(cs) = cs_idx {
                    // Exact Centered Cauchy-Schwarz Branch-and-Bound Greedy LM-Head Pruning (100% Exact!)
                    self.forward_chunk_impl_ext(
                        &mut sess.kv,
                        sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                        rope_off,
                        &mut sess.hybrid_states,
                        sess.moe_oracle.as_mut(),
                        &[next_id],
                        base_pos,
                        false,
                        false, // Skip full 196K matvec; run Exact CS Branch-and-Bound instead!
                        0,
                        &poc,
                        &sess.loras,
                        &[],
                        None,
                        &mut [],
                        &mut sess.scratch,
                    );
                    let d = self.dim;
                    apply_norm(&sess.scratch.x[..d], &self.out_norm, self.out_norm_b.as_deref(), self.eps, self.ln_eps, &mut sess.scratch.h[..d]);
                    let head = self.out_head.as_ref().unwrap_or(&self.emb);
                    let mut seeds: Vec<usize> = Vec::with_capacity(128);
                    seeds.push(next_id);
                    for &id in reply_ids.iter().rev().take(48) {
                        seeds.push(id);
                    }
                    for &id in sess.cached_ids.iter().rev().take(48) {
                        seeds.push(id);
                    }
                    let (best_id, _best_v, evals) = cs.exact_argmax_cs(
                        head.dtype,
                        head.slice_shards(&self.mmap),
                        &sess.scratch.h[..d],
                        &seeds,
                    );
                    cs_eval_total += evals;
                    cs_rows_total += self.vocab;
                    precomputed_next_id = Some(best_id);
                } else {
                    self.forward_chunk_impl_ext(
                        &mut sess.kv,
                        sess.basin_kv.as_ref().map(|b| (b, basin_kvh, basin_hd)),
                        rope_off,
                        &mut sess.hybrid_states,
                        sess.moe_oracle.as_mut(),
                        &[next_id],
                        base_pos,
                        false,
                        true,
                        0,
                        &poc,
                        &sess.loras,
                        &[],
                        None,
                        &mut cur_logits,
                        &mut sess.scratch,
                    );
                }
                if sess.cached_ids.len() == base_pos {
                    sess.cached_ids.push(next_id);
                }
                sess.pos += 1;
            }
        }
        sess.cached_ids.truncate(sess.pos);

        if !pending_utf8.is_empty() {
            let tail = String::from_utf8_lossy(&pending_utf8).to_string();
            if !tail.is_empty() {
                out_text.push_str(&tail);
                let _ = on_piece(&tail);
            }
        }
        let decode_ms = t_dec0.elapsed().as_secs_f64() * 1000.0;
        let tps = if decode_ms > 0.0 {
            (gen_tokens as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let cs_head_skip_pct = if cs_rows_total > 0 {
            (1.0 - (cs_eval_total as f64 / cs_rows_total as f64)).clamp(0.0, 1.0) as f32 * 100.0
        } else {
            0.0
        };
        let avg_active_experts = if sess.scratch.moe_exp_calls > 0 {
            (sess.scratch.moe_exp_sum as f32) / (sess.scratch.moe_exp_calls as f32)
        } else {
            0.0
        };
        let stats = NativeStats {
            prompt_tokens: pf_ids.len(),
            cached_prefix_tokens: lcp,
            gen_tokens,
            spec_proposed: sess.drafter.total_proposed,
            spec_accepted: sess.drafter.total_accepted,
            prefill_ms,
            decode_ms,
            tok_per_sec: tps,
            ctx_used: sess.pos,
            ctx_max: self.ctx,
            kv_quant: sess.kv.quant.as_str(),
            cs_head_skip_pct,
            avg_active_experts,
        };
        let tel = crate::gpu_probe::global_telemetry();
        tel.record_request(
            pf_ids.len() as u64,
            lcp as u64,
            gen_tokens as u64,
            prefill_ms.round() as u64,
            decode_ms.round() as u64,
            sess.drafter.total_proposed > 0,
            finish_reason,
        );
        let gpu_kv_bytes: u64 = sess
            .gpu_kv
            .as_ref()
            .map(|g| {
                (0..self.layers)
                    .map(|l| (g.layer_kvd(l) * g.ctx * 4) as u64)
                    .sum()
            })
            .unwrap_or(0);
        let host_kv_bytes = sess.kv.byte_size() as u64;
        let basin_cold_bytes = sess
            .basin_kv
            .as_ref()
            .map(|b| b.cold_bytes() as u64)
            .unwrap_or(0);
        let active_toks = sess.pos as u64
            + sess
                .basin_kv
                .as_ref()
                .map(|b| b.cold_tokens() as u64)
                .unwrap_or(0);
        tel.update_kv_cache(gpu_kv_bytes, host_kv_bytes, basin_cold_bytes, active_toks);
        if self.is_moe {
            let mut hits_delta = 0u64;
            let mut misses_delta = 0u64;
            if let Some(ec_mtx) = self
                .cuda()
                .and_then(|c| c.resident.as_ref())
                .and_then(|r| r.expert_cache.as_ref())
            {
                if let Ok(ec) = ec_mtx.try_lock() {
                    let st = ec.stats();
                    hits_delta = st.hits.saturating_sub(sess.last_moe_hits);
                    misses_delta = st.misses.saturating_sub(sess.last_moe_misses);
                    sess.last_moe_hits = st.hits;
                    sess.last_moe_misses = st.misses;
                }
            }
            tel.record_moe_stats(
                hits_delta,
                misses_delta,
                sess.scratch.oracle_prefetches_emitted,
            );
        }
        (out_text, first_logits, stats)
    }

    /// Backwards-compatible stateless `forward_ids` wrapper (exact F32 KV + greedy).
    pub fn forward_ids(
        &self,
        prompt_ids: &[usize],
        max_tokens: usize,
        on_piece: impl FnMut(&str) -> bool,
    ) -> (String, Vec<f32>, NativeStats) {
        let mut sess = NativeSession::new(self, KvQuant::F32);
        self.generate_with_session(&mut sess, prompt_ids, max_tokens, &SampleParams::default(), on_piece)
    }

    #[allow(dead_code)]
    pub fn generate_chat(
        &self,
        messages: &[(String, String)],
        max_tokens: usize,
        on_piece: impl FnMut(&str) -> bool,
    ) -> (String, NativeStats) {
        let ids = self.format_chat(messages);
        let (txt, _, st) = self.forward_ids(&ids, max_tokens, on_piece);
        (txt, st)
    }
}

#[inline]
fn apply_act_gated(act: ActKind, g: &mut [f32], u: &[f32]) {
    match act {
        ActKind::Silu => simd::silu_mul_inplace(g, u),
        ActKind::Gelu => simd::gelu_mul_inplace(g, u),
        ActKind::Relu2 => {
            simd::relu2_inplace(g);
            let n = g.len().min(u.len());
            for i in 0..n {
                g[i] *= u[i];
            }
        }
        ActKind::QuickGelu => {
            let n = g.len().min(u.len());
            for i in 0..n {
                let z = g[i];
                g[i] = (z / (1.0 + (-1.702 * z).exp())) * u[i];
            }
        }
    }
}

#[inline]
fn apply_act_nogate(act: ActKind, x: &mut [f32]) {
    match act {
        ActKind::Relu2 => simd::relu2_inplace(x),
        ActKind::Gelu => {
            for v in x.iter_mut() {
                let z = *v;
                *v = 0.5 * z * (1.0 + (0.797_884_56 * (z + 0.044_715 * z * z * z)).tanh());
            }
        }
        ActKind::Silu => {
            for v in x.iter_mut() {
                let z = *v;
                *v = z / (1.0 + (-z).exp());
            }
        }
        ActKind::QuickGelu => {
            for v in x.iter_mut() {
                let z = *v;
                *v = z / (1.0 + (-1.702 * z).exp());
            }
        }
    }
}

#[inline]
fn add_bias(dst: &mut [f32], bias: &[f32]) {
    simd::add_inplace_f32(dst, bias);
}

fn is_unicode_combining_mark(o: u32) -> bool {
    matches!(
        o,
        0x0300..=0x036F
            | 0x0483..=0x0489
            | 0x0591..=0x05BD
            | 0x05BF
            | 0x05C1..=0x05C2
            | 0x05C4..=0x05C5
            | 0x05C7
            | 0x0610..=0x061A
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x0900..=0x0903
            | 0x093A..=0x094F
            | 0x0951..=0x0957
            | 0x0962..=0x0963
            | 0x0E31
            | 0x0E34..=0x0E3A
            | 0x0E47..=0x0E4E
            | 0x1AB0..=0x1AFF
            | 0x1DC0..=0x1DFF
            | 0x20D0..=0x20FF
            | 0x3099..=0x309A
            | 0xFE20..=0xFE2F
    )
}

fn compact_ccls(c: char) -> u8 {
    let o = c as u32;
    if o == 10 || o == 13 {
        return b'N';
    }
    if c.is_whitespace() {
        return b'S';
    }
    if c.is_numeric() {
        return b'D';
    }
    if c.is_alphabetic() || is_unicode_combining_mark(o) {
        return b'L';
    }
    b'P'
}

fn match_en_contraction(cs: &[char], idx: usize) -> usize {
    if idx + 1 >= cs.len() || cs[idx] != '\'' {
        return 0;
    }
    let c1 = cs[idx + 1].to_ascii_lowercase();
    if idx + 2 < cs.len() {
        let c2 = cs[idx + 2].to_ascii_lowercase();
        if (c1 == 'r' && c2 == 'e')
            || (c1 == 'v' && c2 == 'e')
            || (c1 == 'l' && c2 == 'l')
        {
            return 3;
        }
    }
    if matches!(c1, 's' | 't' | 'm' | 'd') {
        return 2;
    }
    0
}

fn compact_pretok(s: &str, num3_mode: u8, is_gpt4o_pre: bool) -> Vec<String> {
    let cs: Vec<char> = s.chars().collect();
    let n = cs.len();
    let k: Vec<u8> = cs.iter().map(|&c| compact_ccls(c)).collect();
    let digit_end = |start: usize| -> usize {
        if num3_mode == 0 {
            let mut d_end = start + 1;
            while d_end < n && k[d_end] == b'D' {
                d_end += 1;
            }
            return d_end;
        }
        let mut d_end = start + 1;
        while d_end < n && k[d_end] == b'D' {
            d_end += 1;
        }
        if num3_mode == 1 {
            (start + 3).min(d_end)
        } else {
            let rem = (d_end - start) % 3;
            start + if rem == 0 { 3 } else { rem }
        }
    };
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = k[i];
        // 1. `\s*[\r\n]+` — horizontal whitespace + newline block OR pure newline block (keeps "\n\n" together!)
        if c == b'N' {
            let mut e = i + 1;
            while e < n && k[e] == b'N' {
                e += 1;
            }
            out.push(cs[i..e].iter().collect());
            i = e;
            continue;
        }
        if c == b'S' {
            let mut j = i;
            while j < n && k[j] == b'S' {
                j += 1;
            }
            if j < n && k[j] == b'N' {
                while j < n && k[j] == b'N' {
                    j += 1;
                }
                out.push(cs[i..j].iter().collect());
                i = j;
                continue;
            }
            // Single leading space attaches to following letter or punctuation piece (not digits when num3_mode > 0)
            if j < n && !(num3_mode > 0 && k[j] == b'D') {
                if j - i > 1 {
                    out.push(cs[i..j - 1].iter().collect());
                }
                let start = j - 1;
                if k[j] == b'L' {
                    let mut e = j + 1;
                    while e < n && k[e] == b'L' {
                        e += 1;
                    }
                    if is_gpt4o_pre {
                        e += match_en_contraction(&cs, e);
                    }
                    out.push(cs[start..e].iter().collect());
                    i = e;
                } else if k[j] == b'D' {
                    let e = digit_end(j);
                    out.push(cs[start..e].iter().collect());
                    i = e;
                } else {
                    // ` ?[^\s\p{L}\p{N}]+[\r\n]*` (unless standalone contraction in non-gpt4o mode)
                    let clen = if !is_gpt4o_pre && start == j - 1 { 0 } else { 0 };
                    let _ = clen;
                    let mut e = j + 1;
                    while e < n && k[e] == b'P' {
                        e += 1;
                    }
                    while e < n && k[e] == b'N' {
                        e += 1;
                    }
                    out.push(cs[start..e].iter().collect());
                    i = e;
                }
            } else {
                out.push(cs[i..j].iter().collect());
                i = j;
            }
            continue;
        }
        // 2. Standalone English contraction `'s|'t|'re|'ve|'m|'ll|'d`
        let clen = match_en_contraction(&cs, i);
        if clen > 0 {
            out.push(cs[i..i + clen].iter().collect());
            i += clen;
            continue;
        }
        // 3. GPT-4o / Llama-4 `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+(?:'s|...)?`: single punctuation prefix attached to letter run
        if is_gpt4o_pre && c == b'P' && i + 1 < n && k[i + 1] == b'L' {
            let mut e = i + 2;
            while e < n && k[e] == b'L' {
                e += 1;
            }
            e += match_en_contraction(&cs, e);
            out.push(cs[i..e].iter().collect());
            i = e;
            continue;
        }
        // 4. Letter run `[\p{L}\p{M}]+` (+ optional contraction in GPT-4o / Llama-4 mode)
        if c == b'L' {
            let mut e = i + 1;
            while e < n && k[e] == b'L' {
                e += 1;
            }
            if is_gpt4o_pre {
                e += match_en_contraction(&cs, e);
            }
            out.push(cs[i..e].iter().collect());
            i = e;
            continue;
        }
        // 5. Digit run (`\p{N}{1,3}` when `num3_mode > 0`, else `\p{N}+`)
        if c == b'D' {
            let e = digit_end(i);
            out.push(cs[i..e].iter().collect());
            i = e;
            continue;
        }
        // 6. Punctuation / symbol run `[^\s\p{L}\p{N}]+[\r\n]*`
        let mut e = i + 1;
        while e < n && k[e] == b'P' {
            if match_en_contraction(&cs, e) > 0 {
                break;
            }
            e += 1;
        }
        while e < n && k[e] == b'N' {
            e += 1;
        }
        out.push(cs[i..e].iter().collect());
        i = e;
    }
    out
}

fn drain_valid_utf8(buf: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(buf) {
            Ok(s) => {
                out.push_str(s);
                buf.clear();
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(&String::from_utf8_lossy(&buf[..valid]));
                    buf.drain(..valid);
                }
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    buf.drain(..err_len);
                } else {
                    break;
                }
            }
        }
    }
    out
}

#[inline]
fn scale_residual_add(dst: &mut [f32], src: &mut [f32], residual_scale: f32) {
    if (residual_scale - 1.0).abs() > 1e-6 {
        let n = dst.len().min(src.len());
        for i in 0..n {
            dst[i] += src[i] * residual_scale;
        }
    } else {
        simd::add_inplace_f32(dst, src);
    }
}

#[inline]
fn apply_norm(x: &[f32], w: &[f32], b: Option<&[f32]>, rms_eps: f32, ln_eps: f32, out: &mut [f32]) {
    if let Some(bias) = b {
        let n = x.len().min(w.len()).min(bias.len()).min(out.len());
        if n == 0 {
            return;
        }
        let inv_n = 1.0f32 / (n as f32);
        let mut mean = 0.0f32;
        for i in 0..n {
            mean += x[i];
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for i in 0..n {
            let d = x[i] - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var * inv_n + ln_eps).sqrt();
        for i in 0..n {
            out[i] = (x[i] - mean) * inv_std * w[i] + bias[i];
        }
    } else {
        simd::rms_norm_f32(out, x, w, rms_eps);
    }
}

#[inline]
fn apply_norm_inplace(x: &mut [f32], w: &[f32], b: Option<&[f32]>, rms_eps: f32, ln_eps: f32) {
    if let Some(bias) = b {
        let n = x.len().min(w.len()).min(bias.len());
        if n == 0 {
            return;
        }
        let inv_n = 1.0f32 / (n as f32);
        let mut mean = 0.0f32;
        for i in 0..n {
            mean += x[i];
        }
        mean *= inv_n;
        let mut var = 0.0f32;
        for i in 0..n {
            let d = x[i] - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var * inv_n + ln_eps).sqrt();
        for i in 0..n {
            x[i] = (x[i] - mean) * inv_std * w[i] + bias[i];
        }
    } else {
        simd::rms_norm_inplace_f32(x, w, rms_eps);
    }
}

/// Per-head OR full-width Q/K/V norm (automatically handles both `[hd]` shared weights and `[n_heads * hd]` full-width weights like OLMo-2/Cohere, plus optional LayerNorm bias!).
#[inline]
fn norm_head(vec: &mut [f32], n_heads: usize, hd: usize, w: &[f32], b: Option<&[f32]>, rms_eps: f32, ln_eps: f32) {
    if hd == 0 || w.len() < hd || vec.len() < n_heads.saturating_mul(hd) {
        return;
    }
    let full_w = w.len() >= n_heads * hd;
    let full_b = b.map_or(false, |bv| bv.len() >= n_heads * hd);
    for h in 0..n_heads {
        let sl = &mut vec[h * hd..(h + 1) * hd];
        let wh = if full_w { &w[h * hd..(h + 1) * hd] } else { &w[..hd] };
        let bh = b.map(|bv| if full_b { &bv[h * hd..(h + 1) * hd] } else { &bv[..hd] });
        apply_norm_inplace(sl, wh, bh, rms_eps, ln_eps);
    }
}

#[inline]
fn rms_head_no_weight(vec: &mut [f32], n_heads: usize, hd: usize, eps: f32) {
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

fn apply_rope(
    vec: &mut [f32],
    n_heads: usize,
    hd: usize,
    rope_dim: usize,
    cos: &[f32],
    sin: &[f32],
    neox: bool,
) {
    let half = rope_dim / 2;
    for h in 0..n_heads {
        let base = h * hd;
        if neox {
            for i in 0..half {
                let a = vec[base + i];
                let b = vec[base + i + half];
                vec[base + i] = a * cos[i] - b * sin[i];
                vec[base + i + half] = a * sin[i] + b * cos[i];
            }
        } else {
            for i in 0..half {
                let a = vec[base + i * 2];
                let b = vec[base + i * 2 + 1];
                vec[base + i * 2] = a * cos[i] - b * sin[i];
                vec[base + i * 2 + 1] = a * sin[i] + b * cos[i];
            }
        }
    }
}

fn run_interned_bpe(
    bytes: &[u8],
    byte_sym: &[u32; 256],
    pair_rank: &HashMap<u64, (usize, u32)>,
    sym_to_tok: &[Option<usize>],
    byte_fallback_ids: &[Option<usize>; 256],
) -> Vec<usize> {
    let mut syms: Vec<u32> = Vec::with_capacity(bytes.len());
    for &b in bytes {
        syms.push(byte_sym[b as usize]);
    }
    while syms.len() >= 2 && !pair_rank.is_empty() {
        let mut best_rank = usize::MAX;
        let mut best_idx = usize::MAX;
        let mut best_merged = 0u32;
        for i in 0..syms.len() - 1 {
            let key = ((syms[i] as u64) << 32) | (syms[i + 1] as u64);
            if let Some(&(r, m)) = pair_rank.get(&key) {
                if r < best_rank {
                    best_rank = r;
                    best_idx = i;
                    best_merged = m;
                }
            }
        }
        if best_idx == usize::MAX {
            break;
        }
        syms[best_idx] = best_merged;
        syms.remove(best_idx + 1);
    }
    let mut out = Vec::with_capacity(syms.len());
    for s in syms {
        if let Some(Some(tid)) = sym_to_tok.get(s as usize) {
            out.push(*tid);
        } else if (s as usize) < 256 {
            if let Some(fb) = byte_fallback_ids[s as usize] {
                out.push(fb);
            }
        }
    }
    out
}

fn compute_gpt2_byte_char(b: u8) -> char {
    let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    if printable {
        return b as char;
    }
    let mut idx = 0u32;
    for x in 0..b {
        let p = (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
        if !p {
            idx += 1;
        }
    }
    char::from_u32(256 + idx).unwrap_or('?')
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn native_rust_engine_runs_js_nano_gguf() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&path).expect("load js-nano.q4_0.gguf");
        assert_eq!(m.layers, 6);
        assert_eq!(m.dim, 256);
        // Exact parity check against js-nano model/ref.json case 0 ("Windowsで開いているポートを確認したい")
        let ref_ids = [1usize, 3, 494, 275, 625, 1553, 453, 320, 574, 4];
        let (txt, logits, stats) = m.forward_ids(&ref_ids, 12, |_| true);
        assert!(stats.gen_tokens > 0);
        assert!(txt.contains("PowerShell"), "expected PowerShell response, got: {}", txt);
        let mut best_id = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_id = i;
            }
        }
        assert_eq!(best_id, 412, "expected exact ref.json token 412, got {}", best_id);
        assert!(
            (logits[412] - 18.956352).abs() < 1e-2,
            "expected ref.json logit[412]=18.956352, got {}",
            logits[412]
        );

        // Multi-turn persistent session + K8V4 FWHT KV cache + prefix reuse check
        let mut sess = NativeSession::new(&m, KvQuant::K8V4);
        let (t1, _, s1) = m.generate_with_session(&mut sess, &ref_ids, 8, &SampleParams::default(), |_| true);
        assert!(!t1.is_empty() && s1.kv_quant == "k8v4");
        let mut follow = ref_ids.to_vec();
        follow.push(412);
        let (t2, _, s2) = m.generate_with_session(&mut sess, &follow, 6, &SampleParams::default(), |_| true);
        assert!(!t2.is_empty() && s2.cached_prefix_tokens >= 9, "expected prefix cache hit, got {}", s2.cached_prefix_tokens);
    }

    #[test]
    fn gpt2_bpe_interned_handles_intermediate_symbols() {
        // Verify interned u32 BPE merges through intermediate symbol ("ab") absent from tok_to_id -> "abc"
        let mut tok_to_id = HashMap::new();
        tok_to_id.insert("abc".to_string(), 100usize);
        tok_to_id.insert("\u{0120}x".to_string(), 101usize); // space ('Ġ') + 'x'
        let merges = ["a b", "ab c", "\u{0120} x"];
        let mut byte_sym = [0u32; 256];
        let mut sym_to_tok = Vec::new();
        let mut sym_intern = HashMap::new();
        let mut tmp_ch = [0u8; 4];
        for b in 0..256usize {
            let s = compute_gpt2_byte_char(b as u8).encode_utf8(&mut tmp_ch);
            let id = sym_to_tok.len() as u32;
            byte_sym[b] = id;
            sym_to_tok.push(tok_to_id.get(s).copied());
            sym_intern.insert(s.to_string(), id);
        }
        let mut pair_rank = HashMap::new();
        let mut intern = |s: &str| -> u32 {
            if let Some(&id) = sym_intern.get(s) {
                id
            } else {
                let id = sym_to_tok.len() as u32;
                sym_to_tok.push(tok_to_id.get(s).copied());
                sym_intern.insert(s.to_string(), id);
                id
            }
        };
        for (rank, line) in merges.iter().enumerate() {
            let (a, b) = line.split_once(' ').unwrap();
            let ia = intern(a);
            let ib = intern(b);
            let im = intern(&format!("{}{}", a, b));
            pair_rank.insert(((ia as u64) << 32) | (ib as u64), (rank, im));
        }
        let mut fb_ids = [None; 256];
        fb_ids[b'z' as usize] = Some(202);
        let out = run_interned_bpe(b"abc xz", &byte_sym, &pair_rank, &sym_to_tok, &fb_ids);
        assert_eq!(out, vec![100, 101, 202]);
    }

    #[test]
    fn cuda_resident_zero_sync_matches_cpu_js_nano() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&path).expect("load js-nano.q4_0.gguf");
        let ref_ids = [1usize, 3, 494, 275, 625, 1553, 453, 320, 574, 4];
        let (cpu_txt, cpu_logits, _) = m.forward_ids(&ref_ids, 12, |_| true);
        if m.enable_cuda(512).is_err() {
            return; // no CUDA GPU in this environment
        }
        assert!(m.cuda().and_then(|c| c.resident.as_ref()).is_some(), "expected 100% GPU-resident js-nano model");
        let mut sess = NativeSession::new(&m, KvQuant::F32);
        let (gpu_txt, gpu_logits, gpu_st) = m.generate_with_session(&mut sess, &ref_ids, 12, &SampleParams::default(), |_| true);
        assert_eq!(gpu_txt, cpu_txt, "Zero-Sync GPU-resident output must exactly match CPU oracle");
        assert!(gpu_st.gen_tokens > 0);
        // Verify GPU -> CPU KV sync preserves prefix reuse on follow-up turn
        m.sync_gpu_kv_to_cpu(&mut sess);
        assert_eq!(sess.gpu_kv_synced_pos, sess.pos);
        let mut max_diff = 0.0f32;
        for (a, b) in gpu_logits.iter().zip(cpu_logits.iter()) {
            max_diff = max_diff.max((a - b).abs());
        }
        assert!(max_diff < 0.08, "Zero-Sync GPU logits max diff too large: {}", max_diff);
    }

    #[test]
    fn alien_chimera_unknown_architecture_generalization() {
        // Synthesize a completely unseen architecture ("alien_chimera_v9") that omits `block_count` and
        // `attention.head_count` (verifying tensor-shape fallback) and combines:
        // - Layer 0: LayerNorm (norm biases), Parallel Attention+FFN (no ffn_norm), full-width QK-norm,
        //   weighted attn_v_norm, attn_output.bias, ffn_gate/up/down biases, NoPE (rope_dim=0), vector LayerScale!
        // - Layer 1: Tied K=V (no attn_v.weight), Dual-Branch FFN (MoE with router.bias + SOFTMAX_WEIGHT + parallel Dense FFN + post_ffw_norm_1/2), NeoX RoPE!
        // - Layer 2: Split MLA (attn_k_b + attn_v_b, no fused attn_kv_b) + ffn_gate_up.weight alias!
        // - Global: output_norm.bias, output.bias, logit_scale=0.5, residual_scale=0.9, activation="gelu",
        //   tokenizer.ggml.token_type with atomic special token `<|think|>`, and Phi-style chat_template (`<|user|>...<|end|>`)!
        let mut buf: Vec<u8> = Vec::new();
        let w_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let w_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let w_f32 = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let d: usize = 16;
        let ff: usize = 32;
        let vocab: usize = 16;
        let n_exp: usize = 2;
        let exp_ff: usize = 16;

        let toks: Vec<&str> = vec![
            "<pad>", "<s>", "</s>", "<|user|>", "<|assistant|>", "<|end|>", "<|think|>",
            "hello", "world", " ", "a", "b", "c", "d", "e", "\n",
        ];
        let ttypes: Vec<u32> = vec![3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
        let add_t = |ts: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, dims: Vec<usize>, seed: usize| {
            let n: usize = dims.iter().product();
            let mut v = Vec::with_capacity(n);
            for i in 0..n {
                let x = (((i.wrapping_mul(37).wrapping_add(seed * 17)) % 97) as f32 - 48.0) * 0.004;
                v.push(x);
            }
            ts.push((name.to_string(), dims, v));
        };
        let add_ones = |ts: &mut Vec<(String, Vec<usize>, Vec<f32>)>, name: &str, n: usize, val: f32| {
            ts.push((name.to_string(), vec![n], vec![val; n]));
        };

        add_t(&mut tensors, "token_embd.weight", vec![d, vocab], 1);
        add_ones(&mut tensors, "output_norm.weight", d, 1.0);
        add_ones(&mut tensors, "output_norm.bias", d, 0.01);
        add_t(&mut tensors, "output.weight", vec![d, vocab], 2);
        add_ones(&mut tensors, "output.bias", vocab, 0.02);

        // Layer 0: LayerNorm + Parallel Attn+FFN + Full-width QK-norm + weighted V-norm + biases + NoPE + vector LayerScale
        add_ones(&mut tensors, "blk.0.attn_norm.weight", d, 1.0);
        add_ones(&mut tensors, "blk.0.attn_norm.bias", d, 0.01);
        add_t(&mut tensors, "blk.0.attn_q.weight", vec![d, d], 10); // 2 heads x hd=8 (q_norm len = 16 -> full-width!)
        add_t(&mut tensors, "blk.0.attn_k.weight", vec![d, d], 11);
        add_t(&mut tensors, "blk.0.attn_v.weight", vec![d, d], 12);
        add_t(&mut tensors, "blk.0.attn_output.weight", vec![d, d], 13);
        add_ones(&mut tensors, "blk.0.attn_output.bias", d, 0.02);
        add_ones(&mut tensors, "blk.0.attn_q_norm.weight", d, 1.0); // full-width H*hd = 16!
        add_ones(&mut tensors, "blk.0.attn_q_norm.bias", d, 0.01);
        add_ones(&mut tensors, "blk.0.attn_k_norm.weight", 8, 1.0); // per-head hd = 8!
        add_ones(&mut tensors, "blk.0.attn_v_norm.weight", 8, 1.0); // weighted V-norm!
        // Note: NO blk.0.ffn_norm.weight -> auto-detected as Parallel Attention+FFN!
        add_t(&mut tensors, "blk.0.ffn_gate.weight", vec![d, ff], 14);
        add_ones(&mut tensors, "blk.0.ffn_gate.bias", ff, 0.01);
        add_t(&mut tensors, "blk.0.ffn_up.weight", vec![d, ff], 15);
        add_ones(&mut tensors, "blk.0.ffn_up.bias", ff, 0.02);
        add_t(&mut tensors, "blk.0.ffn_down.weight", vec![ff, d], 16);
        add_ones(&mut tensors, "blk.0.ffn_down.bias", d, 0.03);
        add_ones(&mut tensors, "blk.0.layer_output_scale.weight", d, 0.95); // vector LayerScale [dim]!

        // Layer 1: Tied K=V (no attn_v.weight!) + Dual-Branch FFN (MoE + parallel Dense FFN + post_ffw_norm_1/2)
        add_ones(&mut tensors, "blk.1.attn_norm.weight", d, 1.0);
        add_t(&mut tensors, "blk.1.attn_q.weight", vec![d, d], 20);
        add_t(&mut tensors, "blk.1.attn_k.weight", vec![d, d], 21);
        add_t(&mut tensors, "blk.1.attn_output.weight", vec![d, d], 22);
        add_ones(&mut tensors, "blk.1.ffn_norm.weight", d, 1.0);
        add_t(&mut tensors, "blk.1.ffn_gate_inp.weight", vec![d, n_exp], 23);
        add_ones(&mut tensors, "blk.1.ffn_gate_inp.bias", n_exp, 0.05);
        add_t(&mut tensors, "blk.1.ffn_gate_exps.weight", vec![d, exp_ff, n_exp], 24);
        add_t(&mut tensors, "blk.1.ffn_up_exps.weight", vec![d, exp_ff, n_exp], 25);
        add_t(&mut tensors, "blk.1.ffn_down_exps.weight", vec![exp_ff, d, n_exp], 26);
        add_t(&mut tensors, "blk.1.ffn_gate.weight", vec![d, ff], 27);
        add_t(&mut tensors, "blk.1.ffn_up.weight", vec![d, ff], 28);
        add_t(&mut tensors, "blk.1.ffn_down.weight", vec![ff, d], 29);
        add_ones(&mut tensors, "blk.1.post_ffw_norm_1.weight", d, 1.0);
        add_ones(&mut tensors, "blk.1.post_ffw_norm_2.weight", d, 1.0);

        // Layer 2: Split MLA (`attn_k_b` + `attn_v_b`, no fused `attn_kv_b`) + `ffn_gate_up.weight` alias
        // heads=2, kv_lora_rank=4, qk_rope_dim=4, qk_nope_dim=4 -> qk_total=8, v_head_dim=8
        add_ones(&mut tensors, "blk.2.attn_norm.weight", d, 1.0);
        add_t(&mut tensors, "blk.2.attn_q.weight", vec![d, 16], 30);
        add_t(&mut tensors, "blk.2.attn_kv_a_mqa.weight", vec![d, 8], 31);
        add_ones(&mut tensors, "blk.2.attn_kv_a_norm.weight", 4, 1.0);
        add_t(&mut tensors, "blk.2.attn_k_b.weight", vec![4, 8], 32);
        add_t(&mut tensors, "blk.2.attn_v_b.weight", vec![4, 16], 33);
        add_t(&mut tensors, "blk.2.attn_output.weight", vec![16, d], 34);
        add_ones(&mut tensors, "blk.2.ffn_norm.weight", d, 1.0);
        add_t(&mut tensors, "blk.2.ffn_gate_up.weight", vec![d, ff * 2], 35);
        add_t(&mut tensors, "blk.2.ffn_down.weight", vec![ff, d], 36);

        let n_kv: u64 = 17;
        buf.extend_from_slice(b"GGUF");
        w_u32(&mut buf, 3);
        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, n_kv);

        // KV pairs (intentionally omitting `block_count` and `attention.head_count`!)
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); w_u32(b, 8); w_str(b, v); };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); w_u32(b, 4); w_u32(b, v); };
        let kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| { w_str(b, k); w_u32(b, 6); w_f32(b, v); };
        kv_str(&mut buf, "general.architecture", "alien_chimera_v9");
        kv_str(&mut buf, "general.name", "AlienChimera-Test");
        kv_u32(&mut buf, "alien_chimera_v9.embedding_length", d as u32);
        kv_u32(&mut buf, "alien_chimera_v9.attention.key_length", 8);
        kv_u32(&mut buf, "alien_chimera_v9.context_length", 64);
        kv_str(&mut buf, "alien_chimera_v9.activation", "gelu");
        kv_f32(&mut buf, "alien_chimera_v9.logit_scale", 0.5);
        kv_f32(&mut buf, "alien_chimera_v9.residual_scale", 0.9);
        kv_u32(&mut buf, "alien_chimera_v9.expert_used_count", 1);
        kv_u32(&mut buf, "alien_chimera_v9.expert_gating_func", 3); // SOFTMAX_WEIGHT
        kv_u32(&mut buf, "alien_chimera_v9.attention.kv_lora_rank", 4);
        // Per-layer rope.dimension_count = [0, 4, 4] -> Layer 0 is NoPE!
        w_str(&mut buf, "alien_chimera_v9.rope.dimension_count");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, 3);
        w_u32(&mut buf, 0);
        w_u32(&mut buf, 4);
        w_u32(&mut buf, 4);
        kv_str(&mut buf, "tokenizer.chat_template", "{% for m in messages %}<|user|>\n{{ m.content }}<|end|>\n{% endfor %}<|assistant|>\n");
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        // tokens
        w_str(&mut buf, "tokenizer.ggml.tokens");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 8);
        w_u64(&mut buf, toks.len() as u64);
        for t in &toks { w_str(&mut buf, t); }
        // token_type
        w_str(&mut buf, "tokenizer.ggml.token_type");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, ttypes.len() as u64);
        for &tt in &ttypes { w_u32(&mut buf, tt); }

        // Tensor directory (F32, 32-byte aligned)
        let mut rel_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, data) in &tensors {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &dv in dims { w_u64(&mut buf, dv as u64); }
            w_u32(&mut buf, 0); // F32
            w_u64(&mut buf, rel_off);
            offsets.push(rel_off as usize);
            let nb = (data.len() * 4) as u64;
            rel_off = (rel_off + nb + 31) & !31;
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        let base = buf.len();
        buf.resize(base + rel_off as usize, 0);
        for (i, (_, _, data)) in tensors.iter().enumerate() {
            let off = base + offsets[i];
            for (j, &fv) in data.iter().enumerate() {
                buf[off + j * 4..off + j * 4 + 4].copy_from_slice(&fv.to_le_bytes());
            }
        }

        let tmp_path = std::env::temp_dir().join("nanojsllm_alien_chimera_v9.gguf");
        std::fs::write(&tmp_path, &buf).expect("write alien gguf");

        // 1. Preflight must classify as natively supported (no static arch blacklist!)
        let pre = crate::gguf_preflight::inspect_model(&tmp_path);
        assert!(pre.ok, "preflight blockers: {:?}", pre.blockers);
        assert!(pre.rust_native_supported, "alien_chimera_v9 must be natively supported: {}", pre.rust_native_reason);

        // 2. NativeModel auto-discovery verification
        let m = NativeModel::load_gguf(&tmp_path).expect("load alien_chimera_v9");
        assert_eq!(m.layers, 3, "must infer layers=3 from blk.N.* tensors");
        assert_eq!(m.heads, 2, "must infer heads=2 from attn_q shape / key_length");
        assert!(m.rope_neox, "unseen modern arch must default to NeoX RoPE");
        assert!(m.blks[0].l_no_rope, "layer 0 must be NoPE (rope.dimension_count[0] == 0)");
        assert!(!m.blks[1].l_no_rope && !m.blks[2].l_no_rope);
        assert!(m.blks[0].is_parallel_block, "layer 0 without ffn_norm must be Parallel Attn+FFN");
        assert!(m.blks[1].dual_dense.is_some(), "layer 1 must detect Dual-Branch MoE+Dense FFN");
        assert!(matches!(m.blks[2].attn, AttnProj::Mla(_)), "layer 2 must detect Split MLA");

        // 3. Atomic special-token splitting & template-first chat formatting
        let enc = m.encode("hello <|think|> world");
        assert!(enc.contains(&6), "atomic special token <|think|> (id=6) must not be shredded: {:?}", enc);
        let chat = m.format_chat(&[("user".to_string(), "hello".to_string())]);
        assert!(chat.contains(&3) && chat.contains(&5) && chat.contains(&4), "Phi-style chat_template must emit <|user|>, <|end|>, <|assistant|>: {:?}", chat);

        // 4. Batched prefill vs sequential 1-by-1 decode numerical parity
        let prompt = [1usize, 3, 7, 9, 8, 5, 4];
        let mut s_batch = NativeSession::new(&m, KvQuant::F32);
        let (_, l_batch, st_batch) = m.generate_with_session(&mut s_batch, &prompt, 3, &SampleParams::default(), |_| true);
        assert_eq!(st_batch.gen_tokens, 3);
        assert!(l_batch.iter().all(|v| v.is_finite()) && l_batch.iter().any(|v| v.abs() > 1e-6));

        let mut s_seq = NativeSession::new(&m, KvQuant::F32);
        let poc = PocConfig::default();
        let mut l_seq = vec![0.0f32; m.vocab];
        for (idx, &tid) in prompt.iter().enumerate() {
            m.forward_chunk_impl(
                &mut s_seq.kv,
                &mut s_seq.hybrid_states,
                &[tid],
                idx,
                false,
                idx + 1 == prompt.len(),
                0,
                &poc,
                &[],
                &mut l_seq,
                &mut s_seq.scratch,
            );
        }
        let max_d = l_batch.iter().zip(l_seq.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_d < 1e-4, "Batched prefill vs sequential decode logits max diff {} >= 1e-4", max_d);

        // 5. NativeSession with KvQuant::NvFp4 round-trip & finite logits
        let mut s_nvfp4 = NativeSession::new(&m, KvQuant::NvFp4);
        assert_eq!(s_nvfp4.kv.quant, KvQuant::NvFp4);
        let (_, l_nvfp4, st_nvfp4) = m.generate_with_session(&mut s_nvfp4, &prompt, 3, &SampleParams::default(), |_| true);
        assert_eq!(st_nvfp4.gen_tokens, 3);
        assert_eq!(st_nvfp4.kv_quant, "nvfp4");
        assert!(l_nvfp4.iter().all(|v| v.is_finite()) && l_nvfp4.iter().any(|v| v.abs() > 1e-6));

        // 6. MoE session automatically initializes zero-config CrossLayerRoutingOracle & BasinKvTier can be enabled
        assert!(s_nvfp4.moe_oracle.is_some());
        s_nvfp4.enable_basin_kv(&m, 1024 * 1024, None);
        assert!(s_nvfp4.basin_kv.is_some());

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn muse_glimmer_atem_reasoning_controls_and_think_prefill() {
        // Build minimal synthetic Muse-Glimmer ATEM GGUF to test exact `format_prompt_with_reasoning` behavior!
        let mut buf: Vec<u8> = Vec::new();
        let w_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let w_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); w_u32(b, 8); w_str(b, v); };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); w_u32(b, 4); w_u32(b, v); };

        // Character-level + special token vocab so any ASCII string encodes & decodes losslessly
        let mut toks: Vec<String> = vec![
            "<pad>".into(), "<s>".into(), "</s>".into(),
            "<|start|>".into(), "<|message|>".into(), "<|eot|>".into(), "<|eom|>".into(),
            "<think>".into(), "</think>".into(),
        ];
        let mut ttypes: Vec<u32> = vec![3; toks.len()];
        for c in 0x20u8..=0x7Eu8 {
            toks.push((c as char).to_string());
            ttypes.push(1);
        }
        toks.push("\n".into());
        ttypes.push(1);

        let d = 8usize;
        let vocab = toks.len();
        let tensors: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("token_embd.weight", vec![d, vocab], vec![0.01f32; d * vocab]),
            ("output_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.attn_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.attn_q.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_k.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_v.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.attn_output.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_norm.weight", vec![d], vec![1.0f32; d]),
            ("blk.0.ffn_gate.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_up.weight", vec![d, d], vec![0.01f32; d * d]),
            ("blk.0.ffn_down.weight", vec![d, d], vec![0.01f32; d * d]),
        ];

        buf.extend_from_slice(b"GGUF");
        w_u32(&mut buf, 3);
        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, 11);
        kv_str(&mut buf, "general.architecture", "muse-glimmer");
        kv_str(&mut buf, "general.name", "Muse-Glimmer-ATEM-Test");
        kv_u32(&mut buf, "muse-glimmer.block_count", 1);
        kv_u32(&mut buf, "muse-glimmer.embedding_length", d as u32);
        kv_u32(&mut buf, "muse-glimmer.attention.head_count", 2);
        kv_u32(&mut buf, "muse-glimmer.attention.head_count_kv", 2);
        kv_str(&mut buf, "tokenizer.chat_template", "<|start|>system<|message|>...<|eot|>");
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 8);
        w_u64(&mut buf, toks.len() as u64);
        for t in &toks { w_str(&mut buf, t); }
        w_str(&mut buf, "tokenizer.ggml.token_type");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, ttypes.len() as u64);
        for &tt in &ttypes { w_u32(&mut buf, tt); }

        let mut rel_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, data) in &tensors {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &dv in dims { w_u64(&mut buf, dv as u64); }
            w_u32(&mut buf, 0);
            w_u64(&mut buf, rel_off);
            offsets.push(rel_off as usize);
            let nb = (data.len() * 4) as u64;
            rel_off = (rel_off + nb + 31) & !31;
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        let base = buf.len();
        buf.resize(base + rel_off as usize, 0);
        for (i, (_, _, data)) in tensors.iter().enumerate() {
            let off = base + offsets[i];
            for (j, &fv) in data.iter().enumerate() {
                buf[off + j * 4..off + j * 4 + 4].copy_from_slice(&fv.to_le_bytes());
            }
        }

        let tmp_path = std::env::temp_dir().join("nanojsllm_atem_reasoning_test.gguf");
        std::fs::write(&tmp_path, &buf).expect("write atem gguf");
        let m = NativeModel::load_gguf(&tmp_path).expect("load atem gguf");
        let decode_all = |ids: &[usize]| -> String {
            let mut s = String::new();
            for &id in ids {
                s.push_str(&m.tokens[id]);
            }
            s
        };

        // 0. Default omitted reasoning_effort -> Reasoning strength: 8. + <|start|>assistant (matching Betelgeuse enable_thinking=true!)
        let s_def = decode_all(&m.format_prompt("Hi"));
        assert!(s_def.contains("Reasoning strength: 8."), "expected default strength 8: {}", s_def);
        assert!(s_def.ends_with("<|start|>assistant"), "expected default open assistant suffix: {}", s_def);

        // 1. reasoning_effort = Some("none"), has_tools = false -> Reasoning strength: 0. + <|start|>assistant to=user<|message|>
        let s_none = decode_all(&m.format_prompt_with_reasoning("Hi", Some("none"), false));
        assert!(s_none.contains("Reasoning strength: 0."), "expected strength 0: {}", s_none);
        assert!(s_none.ends_with("<|start|>assistant to=user<|message|>"), "expected to=user suffix: {}", s_none);

        // 2. reasoning_effort = Some("high"), has_tools = false -> Reasoning strength: 256. + <|start|>assistant
        let s_high = decode_all(&m.format_prompt_with_reasoning("Hi", Some("high"), false));
        assert!(s_high.contains("Reasoning strength: 256."), "expected strength 256: {}", s_high);
        assert!(s_high.ends_with("<|start|>assistant"), "expected open assistant suffix: {}", s_high);

        // 3. reasoning_effort = Some("none"), has_tools = true -> Reasoning strength: 0. + <|start|>assistant
        let s_tools = decode_all(&m.format_prompt_with_reasoning("Hi", Some("none"), true));
        assert!(s_tools.contains("Reasoning strength: 0."), "expected strength 0 with tools: {}", s_tools);
        assert!(s_tools.ends_with("<|start|>assistant"), "expected open assistant suffix with tools: {}", s_tools);

        // 3b. AtemStreamNormalizer converts ` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>...` into `<think>\n...\n</think>\n\n...`
        //     and `format_chat` strips `<think>...</think>` from prior assistant turns!
        let pf_open = m.format_prompt("Hi");
        let mut norm = AtemStreamNormalizer::new(&m, &pf_open);
        let mut pend = Vec::new();
        let mut streamed = String::new();
        let sim_reply = m.encode(" to=self<|message|>Check input.\n<|eom|><|start|>assistant to=user<|message|>Hello!");
        for tid in sim_reply {
            let tb = m.decode_token_bytes(tid);
            streamed.push_str(&norm.push_token(tid, &tb, &mut pend));
        }
        assert_eq!(streamed, "<think>\nCheck input.\n</think>\n\nHello!");
        let multi = m.format_chat(&[
            ("user".to_string(), "Hi".to_string()),
            ("assistant".to_string(), streamed),
            ("user".to_string(), "Next".to_string()),
        ]);
        let s_multi = decode_all(&multi);
        assert!(
            s_multi.contains("<|start|>assistant to=user<|message|>Hello!<|eot|>"),
            "multi-turn ATEM history must strip <think> span: {}",
            s_multi
        );
        assert!(!s_multi.contains("Check input."), "prior reasoning must not leak into history: {}", s_multi);

        // 4. ReasoningBudgetGuard wired cleanly via NativeSession::set_reasoning_budget
        let mut sess = NativeSession::new(&m, KvQuant::NvFp4);
        sess.set_reasoning_budget(&m, Some(4));
        assert!(sess.reasoning_guard.is_some());
        assert_eq!(sess.reasoning_guard.as_ref().unwrap().budget_remaining(), 4);

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn nvfp4_companion_scales_and_qwen4exp_metadata_loading() {
        // Synthesize a non-Inkling2 `qwen4exp` GGUF with:
        // - `qwen4exp.hyper_connection.{count, low_rank}`, `qwen4exp.attention.indexer.{head_count, key_length, top_k}`,
        //   `qwen4exp.attention.compress_ratios`,
        // - Layer 0 Gated DeltaNet (`use_sigmoid_gate == true` for qwen4exp!),
        // - NVFP4 (`dtype=40`) `blk.0.ffn_down.weight` with companion `.scale` (2.5) + `.input_scale` (0.5)!
        let mut buf: Vec<u8> = Vec::new();
        let w_u32 = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let w_u64 = |b: &mut Vec<u8>, v: u64| b.extend_from_slice(&v.to_le_bytes());
        let w_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let kv_str = |b: &mut Vec<u8>, k: &str, v: &str| { w_str(b, k); w_u32(b, 8); w_str(b, v); };
        let kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| { w_str(b, k); w_u32(b, 4); w_u32(b, v); };

        let d = 64usize; // NVFP4 block size = 64 (4 sub-blocks of 16, 36 bytes per 64 elements)
        let vocab = 16usize;
        let toks: Vec<&str> = vec![
            "<pad>", "<s>", "</s>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
            "hello", " ", "world", "a", "b", "c", "d", "e", "\n",
        ];
        let ttypes: Vec<u32> = vec![3, 3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1];

        // Build raw tensor records: (name, dims, dtype, raw_bytes)
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        let push_f32 = |ts: &mut Vec<(String, Vec<usize>, u32, Vec<u8>)>, name: &str, dims: Vec<usize>, vals: &[f32]| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
            ts.push((name.to_string(), dims, 0, b));
        };

        push_f32(&mut tensors, "token_embd.weight", vec![d, vocab], &vec![0.02f32; d * vocab]);
        push_f32(&mut tensors, "output_norm.weight", vec![d], &vec![1.0f32; d]);
        // Layer 0: Gated DeltaNet + Dense FFN with NVFP4 `ffn_down.weight` + `.scale` + `.input_scale`
        let conv_dim = 3 * d; // 2 * qk + v = 3 * 64 = 192
        push_f32(&mut tensors, "blk.0.attn_norm.weight", vec![d], &vec![1.0f32; d]);
        push_f32(&mut tensors, "blk.0.attn_qkv.weight", vec![d, conv_dim], &vec![0.01f32; d * conv_dim]);
        push_f32(&mut tensors, "blk.0.attn_gate.weight", vec![d, d], &vec![0.01f32; d * d]);
        push_f32(&mut tensors, "blk.0.ssm_alpha.weight", vec![d, 2], &vec![0.01f32; d * 2]);
        push_f32(&mut tensors, "blk.0.ssm_beta.weight", vec![d, 2], &vec![0.01f32; d * 2]);
        push_f32(&mut tensors, "blk.0.ssm_conv1d.weight", vec![3, conv_dim], &vec![0.1f32; 3 * conv_dim]);
        push_f32(&mut tensors, "blk.0.ssm_a", vec![2], &[-0.5f32, -0.5]);
        push_f32(&mut tensors, "blk.0.ssm_dt.bias", vec![2], &[0.0f32, 0.0]);
        push_f32(&mut tensors, "blk.0.ssm_norm.weight", vec![32], &vec![1.0f32; 32]);
        push_f32(&mut tensors, "blk.0.ssm_out.weight", vec![d, d], &vec![0.01f32; d * d]);
        push_f32(&mut tensors, "blk.0.ffn_norm.weight", vec![d], &vec![1.0f32; d]);
        push_f32(&mut tensors, "blk.0.ffn_gate.weight", vec![d, d], &vec![0.01f32; d * d]);
        push_f32(&mut tensors, "blk.0.ffn_up.weight", vec![d, d], &vec![0.01f32; d * d]);

        // NVFP4 (dtype 40): 64 elements per block = 36 bytes per row (4 UE4M3 scales + 32 packed nibble bytes)
        let nvfp4_rb = simd_q8::row_byte_size(40, d).expect("nvfp4 row_byte_size");
        let mut nvfp4_raw = vec![0u8; d * nvfp4_rb];
        for r in 0..d {
            let row = &mut nvfp4_raw[r * nvfp4_rb..(r + 1) * nvfp4_rb];
            // UE4M3 scale = 0x38 (1.0), nibble 0x22 (two +1.0 values in E2M1)
            for sb in 0..4 {
                row[sb] = 0x38;
            }
            for b in &mut row[4..36] {
                *b = 0x22;
            }
        }
        tensors.push(("blk.0.ffn_down.weight".to_string(), vec![d, d], 40, nvfp4_raw));
        push_f32(&mut tensors, "blk.0.ffn_down.scale", vec![1], &[2.5f32]);
        push_f32(&mut tensors, "blk.0.ffn_down.input_scale", vec![1], &[0.5f32]);

        buf.extend_from_slice(b"GGUF");
        w_u32(&mut buf, 3);
        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, 16);
        kv_str(&mut buf, "general.architecture", "qwen4exp");
        kv_str(&mut buf, "general.name", "Qwen4Exp-NVFP4-Test");
        kv_u32(&mut buf, "qwen4exp.block_count", 1);
        kv_u32(&mut buf, "qwen4exp.embedding_length", d as u32);
        kv_u32(&mut buf, "qwen4exp.ssm.state_size", 32);
        kv_u32(&mut buf, "qwen4exp.hyper_connection.count", 4);
        kv_u32(&mut buf, "qwen4exp.hyper_connection.low_rank", 16);
        kv_u32(&mut buf, "qwen4exp.attention.indexer.head_count", 8);
        kv_u32(&mut buf, "qwen4exp.attention.indexer.key_length", 64);
        kv_u32(&mut buf, "qwen4exp.attention.indexer.top_k", 128);
        w_str(&mut buf, "qwen4exp.attention.compress_ratios");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, 2);
        w_u32(&mut buf, 4);
        w_u32(&mut buf, 8);
        kv_str(&mut buf, "tokenizer.chat_template", "<|im_start|>user\n{{ msg }}<|im_end|>\n<|im_start|>assistant\n");
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 2);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 8);
        w_u64(&mut buf, toks.len() as u64);
        for t in &toks { w_str(&mut buf, t); }
        w_str(&mut buf, "tokenizer.ggml.token_type");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 4);
        w_u64(&mut buf, ttypes.len() as u64);
        for &tt in &ttypes { w_u32(&mut buf, tt); }

        let mut rel_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, dt, raw) in &tensors {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &dv in dims { w_u64(&mut buf, dv as u64); }
            w_u32(&mut buf, *dt);
            w_u64(&mut buf, rel_off);
            offsets.push(rel_off as usize);
            let nb = raw.len() as u64;
            rel_off = (rel_off + nb + 31) & !31;
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        let base = buf.len();
        buf.resize(base + rel_off as usize, 0);
        for (i, (_, _, _, raw)) in tensors.iter().enumerate() {
            let off = base + offsets[i];
            buf[off..off + raw.len()].copy_from_slice(raw);
        }

        let tmp_path = std::env::temp_dir().join("nanojsllm_qwen4exp_nvfp4_test.gguf");
        std::fs::write(&tmp_path, &buf).expect("write qwen4exp gguf");

        let m = NativeModel::load_gguf(&tmp_path).expect("non-Inkling2 NVFP4 .scale + qwen4exp GGUF must load cleanly");
        assert!(m.is_qwen4exp);
        let q4 = m.qwen4exp.as_ref().expect("qwen4exp metadata parsed");
        assert_eq!(q4.hc_count, 4);
        assert_eq!(q4.hc_low_rank, 16);
        assert_eq!(q4.indexer_head_count, 8);
        assert_eq!(q4.indexer_key_length, 64);
        assert_eq!(q4.indexer_top_k, 128);
        assert_eq!(q4.compress_ratios, vec![4, 8]);

        // GDN layer on qwen4exp must enable sigmoid gating (not silu)
        match &m.blks[0].attn {
            AttnProj::DeltaNet(dn) => assert!(dn.use_sigmoid_gate, "qwen4exp GDN must enable sigmoid gate"),
            _ => panic!("expected DeltaNet on layer 0"),
        }
        // Companion NVFP4 `.scale` & `.input_scale` must be loaded and applied during matvec
        let wd = match &m.blks[0].ffn {
            FfnKind::Dense { wd, .. } => wd,
            _ => panic!("expected Dense FFN on layer 0"),
        };
        let sc_meta = m.tensor_scale_meta(wd).expect("companion NVFP4 scale loaded");
        assert_eq!(sc_meta.scale.as_deref(), Some(&[2.5f32][..]));
        assert_eq!(sc_meta.input_scale.as_deref(), Some(&[0.5f32][..]));
        let x_ones = vec![1.0f32; d];
        let mut y_out = vec![0.0f32; d];
        m.matvec_one(wd, &x_ones, &mut y_out);
        // Each row has 64 weights of +1.0 * block_scale(1.0) = 64.0, multiplied by companion `.scale` (2.5) * `.input_scale` (0.5) = 80.0!
        assert!((y_out[0] - 80.0).abs() < 1e-2, "expected scaled NVFP4 output 80.0, got {}", y_out[0]);

        // Generic `<think>` model with `reasoning_effort = Some("none")` appends `<think>\n</think>\n`
        let ids_off = m.format_prompt_with_reasoning("hello", Some("none"), false);
        assert!(ids_off.contains(&5) && ids_off.contains(&6), "expected <think> (5) and </think> (6) prefill: {:?}", ids_off);

        // Verify BasinKvTier preserves `basin_spill_path` across `NativeSession::reset()`
        let spill = std::env::temp_dir().join(format!("nanojsllm_basin_reset_test_{}.bin", std::process::id()));
        let mut sess_b = NativeSession::new(&m, KvQuant::NvFp4);
        sess_b.enable_basin_kv(&m, 64, Some(&spill));
        sess_b.reset();
        assert_eq!(sess_b.basin_spill_path.as_deref(), Some(spill.as_path()));
        let _ = std::fs::remove_file(&spill);

        // Verify TensorScaleMeta::apply_output guards non-finite per-row scales, clamps length, & folds input_scale
        let meta = TensorScaleMeta {
            scale: Some(vec![2.0, f32::NAN, 3.0]),
            input_scale: Some(vec![0.5]),
        };
        let mut out_v = vec![10.0f32, 10.0, 10.0];
        meta.apply_output(3, &mut out_v, 4); // n_tok*rows > len must clamp without panic
        assert!((out_v[0] - 10.0).abs() < 1e-5); // 10 * 2.0 * 0.5
        assert!((out_v[1] - 5.0).abs() < 1e-5);  // NaN row skipped, input_scale 0.5 still applied
        assert!((out_v[2] - 15.0).abs() < 1e-5); // 10 * 3.0 * 0.5

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn muse_glimmer_llama4_bpe_and_split_resident_parity() {
        fn w_u32(b: &mut Vec<u8>, v: u32) { b.extend_from_slice(&v.to_le_bytes()); }
        fn w_u64(b: &mut Vec<u8>, v: u64) { b.extend_from_slice(&v.to_le_bytes()); }
        fn w_f32(b: &mut Vec<u8>, v: f32) { b.extend_from_slice(&v.to_le_bytes()); }
        fn w_str(b: &mut Vec<u8>, s: &str) {
            w_u64(b, s.len() as u64);
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            w_str(b, k); w_u32(b, 8); w_str(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            w_str(b, k); w_u32(b, 4); w_u32(b, v);
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            w_str(b, k); w_u32(b, 6); w_f32(b, v);
        }

        let d = 64usize;
        let ff = 128usize;
        let vocab = 16usize;
        let toks: Vec<&str> = vec![
            "<pad>", "<|bos|>", "<|eos|>", "<|role_start|>", "<|role_end|>", "<|turn_end|>",
            "user", "assistant", "123", "4", "1234", "hi", "a", "b", "c", "\n",
        ];
        let ttypes: Vec<u32> = vec![3, 3, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
        // Include a merge "123 4" -> "1234" so we prove `llama4` `ignore_merges` + `num3_mode=1` splits "1234" into ["123", "4"]!
        let merges: Vec<&str> = vec!["123 4"];

        let mk_vals = |n: usize, seed: usize| -> Vec<f32> {
            (0..n).map(|i| (((i.wrapping_mul(19).wrapping_add(seed * 37)) % 89) as f32 - 44.0) * 0.012).collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = Vec::new();
        let push_f32 = |ts: &mut Vec<(String, Vec<usize>, u32, Vec<u8>)>, name: &str, dims: Vec<usize>, vals: &[f32]| {
            let mut b = Vec::with_capacity(vals.len() * 4);
            for &v in vals { b.extend_from_slice(&v.to_le_bytes()); }
            ts.push((name.to_string(), dims, 0, b));
        };

        push_f32(&mut tensors, "token_embd.weight", vec![d, vocab], &mk_vals(d * vocab, 1));
        push_f32(&mut tensors, "output_norm.weight", vec![d], &vec![1.0f32; d]);
        push_f32(&mut tensors, "output.weight", vec![d, vocab], &mk_vals(d * vocab, 2));

        for l in 0..2usize {
            let pfx = format!("blk.{}", l);
            push_f32(&mut tensors, &format!("{}.attn_norm.weight", pfx), vec![d], &vec![1.0f32; d]);
            push_f32(&mut tensors, &format!("{}.attn_q.weight", pfx), vec![d, d], &mk_vals(d * d, 10 + l));
            push_f32(&mut tensors, &format!("{}.attn_k.weight", pfx), vec![d, 32], &mk_vals(d * 32, 20 + l));
            push_f32(&mut tensors, &format!("{}.attn_v.weight", pfx), vec![d, 32], &mk_vals(d * 32, 30 + l));
            push_f32(&mut tensors, &format!("{}.attn_q_norm.weight", pfx), vec![16], &vec![1.0f32; 16]);
            push_f32(&mut tensors, &format!("{}.attn_k_norm.weight", pfx), vec![16], &vec![1.0f32; 16]);
            push_f32(&mut tensors, &format!("{}.attn_gate.weight", pfx), vec![d, d], &mk_vals(d * d, 40 + l));
            push_f32(&mut tensors, &format!("{}.attn_output.weight", pfx), vec![d, d], &mk_vals(d * d, 50 + l));
            push_f32(&mut tensors, &format!("{}.post_attention_norm.weight", pfx), vec![d], &vec![1.1f32; d]);
            push_f32(&mut tensors, &format!("{}.ffn_norm.weight", pfx), vec![d], &vec![1.0f32; d]);
            push_f32(&mut tensors, &format!("{}.ffn_gate.weight", pfx), vec![d, ff], &mk_vals(d * ff, 60 + l));
            push_f32(&mut tensors, &format!("{}.ffn_up.weight", pfx), vec![d, ff], &mk_vals(d * ff, 70 + l));
            push_f32(&mut tensors, &format!("{}.ffn_down.weight", pfx), vec![ff, d], &mk_vals(ff * d, 80 + l));
            push_f32(&mut tensors, &format!("{}.post_ffw_norm.weight", pfx), vec![d], &vec![0.9f32; d]);
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        w_u32(&mut buf, 3);
        w_u64(&mut buf, tensors.len() as u64);
        w_u64(&mut buf, 18); // n_kv
        kv_str(&mut buf, "general.architecture", "muse-glimmer");
        kv_str(&mut buf, "general.name", "Muse-Glimmer-SplitRes-Test");
        kv_u32(&mut buf, "muse-glimmer.block_count", 2);
        kv_u32(&mut buf, "muse-glimmer.embedding_length", d as u32);
        kv_u32(&mut buf, "muse-glimmer.feed_forward_length", ff as u32);
        kv_u32(&mut buf, "muse-glimmer.attention.head_count", 4);
        kv_u32(&mut buf, "muse-glimmer.attention.head_count_kv", 2);
        kv_u32(&mut buf, "muse-glimmer.context_length", 64);
        kv_u32(&mut buf, "muse-glimmer.attention.sliding_window", 4);
        kv_f32(&mut buf, "muse-glimmer.logit_scale", 0.196116);
        // Bool array sliding_window_pattern = [true, false] (layer 0 = SWA+RoPE, layer 1 = Global+NoPE)
        w_str(&mut buf, "muse-glimmer.attention.sliding_window_pattern");
        w_u32(&mut buf, 9);
        w_u32(&mut buf, 7); // GGUF_TYPE_BOOL
        w_u64(&mut buf, 2);
        buf.push(1);
        buf.push(0);
        kv_str(&mut buf, "tokenizer.ggml.model", "gpt2");
        kv_str(&mut buf, "tokenizer.ggml.pre", "llama4");
        kv_u32(&mut buf, "tokenizer.ggml.bos_token_id", 1);
        kv_u32(&mut buf, "tokenizer.ggml.eos_token_id", 5);
        w_str(&mut buf, "tokenizer.ggml.tokens");
        w_u32(&mut buf, 9); w_u32(&mut buf, 8); w_u64(&mut buf, toks.len() as u64);
        for t in &toks { w_str(&mut buf, t); }
        w_str(&mut buf, "tokenizer.ggml.token_type");
        w_u32(&mut buf, 9); w_u32(&mut buf, 4); w_u64(&mut buf, ttypes.len() as u64);
        for &tt in &ttypes { w_u32(&mut buf, tt); }
        w_str(&mut buf, "tokenizer.ggml.merges");
        w_u32(&mut buf, 9); w_u32(&mut buf, 8); w_u64(&mut buf, merges.len() as u64);
        for mg in &merges { w_str(&mut buf, mg); }

        let mut rel_off = 0u64;
        let mut offsets = Vec::with_capacity(tensors.len());
        for (name, dims, dt, raw) in &tensors {
            w_str(&mut buf, name);
            w_u32(&mut buf, dims.len() as u32);
            for &dv in dims { w_u64(&mut buf, dv as u64); }
            w_u32(&mut buf, *dt);
            w_u64(&mut buf, rel_off);
            offsets.push(rel_off as usize);
            rel_off = (rel_off + raw.len() as u64 + 31) & !31;
        }
        while buf.len() % 32 != 0 { buf.push(0); }
        let base = buf.len();
        buf.resize(base + rel_off as usize, 0);
        for (i, (_, _, _, raw)) in tensors.iter().enumerate() {
            let off = base + offsets[i];
            buf[off..off + raw.len()].copy_from_slice(raw);
        }

        let tmp_path = std::env::temp_dir().join(format!("nanojsllm_muse_glimmer_split_test_{}.gguf", std::process::id()));
        std::fs::write(&tmp_path, &buf).expect("write muse-glimmer gguf");

        let m_cpu = NativeModel::load_gguf(&tmp_path).expect("load muse-glimmer gguf");
        assert!(m_cpu.embd_norm, "muse-glimmer must enable unweighted embd_norm");
        assert!((m_cpu.post_norm_eps - 1e-8).abs() < 1e-12, "post_norm_eps must be 1e-8");
        assert!((m_cpu.logit_scale - 0.196116).abs() < 1e-6, "logit_scale must stay 0.196116 (multiplied, not inverted)");
        assert!(!m_cpu.rope_neox, "muse-glimmer uses classic interleaved RoPE");
        assert!(m_cpu.blks[0].is_swa && !m_cpu.blks[0].l_no_rope, "layer 0 must be SWA with RoPE");
        assert!(!m_cpu.blks[1].is_swa && m_cpu.blks[1].l_no_rope, "layer 1 must be Global NoPE");

        // `llama4` pre-tokenizer: `num3_mode = 1` splits "1234" into "123" (id 8) + "4" (id 9) instead of "1234" (id 10)!
        let enc_1234 = m_cpu.encode("1234");
        assert_eq!(enc_1234, vec![8, 9], "llama4 pre-tokenizer must split 4 digits 3+1 and ignore merges");

        // CPU reference forward (3-token prefill + 1-token decode)
        let mut sess_cpu = NativeSession::new(&m_cpu, KvQuant::F32);
        let mut lg_pf_cpu = vec![0.0f32; vocab];
        let mut lg_dec_cpu = vec![0.0f32; vocab];
        m_cpu.forward_chunk_with_taps(&mut sess_cpu, &[1, 8, 9], 0, false, &[], &mut [], &mut lg_pf_cpu);
        m_cpu.forward_chunk_with_taps(&mut sess_cpu, &[11], 3, false, &[], &mut [], &mut lg_dec_cpu);
        assert!(lg_pf_cpu.iter().any(|&v| v != 0.0), "prefill logits must be non-zero");

        // Split-Resident GPU+CPU parity: pin ONLY Layer 0 + output.weight (leave Layer 1 on CPU!)
        if let Ok(rt) = crate::cuda_gpu::get_cuda_result() {
            let m_split = NativeModel::load_gguf(&tmp_path).expect("load muse-glimmer split");
            let mut cache = crate::cuda_gpu::CudaModelCache::new(rt, 512);
            let mut l0_mats = Vec::new();
            match &m_split.blks[0].attn {
                AttnProj::Split { wq, wk, wv, .. } => {
                    l0_mats.push(wq);
                    l0_mats.push(wk);
                    if let Some(wv) = wv { l0_mats.push(wv); }
                }
                _ => unreachable!(),
            }
            if let Some(ref ag) = m_split.blks[0].attn_gate { l0_mats.push(ag); }
            if let Some(ref wo) = m_split.blks[0].wo { l0_mats.push(wo); }
            if let FfnKind::Dense { wg, wu, wd, .. } = &m_split.blks[0].ffn {
                l0_mats.push(wg); l0_mats.push(wu); l0_mats.push(wd);
            }
            let out_mat = m_split.out_head.as_ref().unwrap_or(&m_split.emb);
            assert!(cache.try_pin_key(out_mat.cache_key(), out_mat.slice_shards(&m_split.mmap)));
            for mat in l0_mats {
                assert!(cache.try_pin_key(mat.cache_key(), mat.slice_shards(&m_split.mmap)));
            }
            m_split.try_build_cuda_resident(&mut cache, 64, &HashMap::new());
            {
                let res_ref = cache.resident.as_ref().expect("partial Split-Resident CudaResModel must build");
                assert_eq!(res_ref.layers.len(), 1, "only layer 0 pinned on GPU");
                assert_eq!(res_ref.total_layers, 2, "total_layers must be 2 (layer 1 runs on CPU, head runs on GPU)");
            }
            let _ = m_split.cuda_cache.set(Some(cache));

            let mut sess_split = NativeSession::new(&m_split, KvQuant::F32);
            let mut lg_pf_gpu = vec![0.0f32; vocab];
            let mut lg_dec_gpu = vec![0.0f32; vocab];
            m_split.forward_chunk_with_taps(&mut sess_split, &[1, 8, 9], 0, false, &[], &mut [], &mut lg_pf_gpu);
            assert!(sess_split.gpu_kv.is_some() && sess_split.gpu_kv_synced_pos == 3, "Split-Resident prefill must execute on GPU without CPU fallback");
            m_split.forward_chunk_with_taps(&mut sess_split, &[11], 3, false, &[], &mut [], &mut lg_dec_gpu);
            assert!(sess_split.gpu_kv.is_some() && sess_split.gpu_kv_synced_pos == 4, "Split-Resident decode must execute on GPU without CPU fallback");
            for i in 0..vocab {
                let d_pf = (lg_pf_cpu[i] - lg_pf_gpu[i]).abs();
                let d_dc = (lg_dec_cpu[i] - lg_dec_gpu[i]).abs();
                assert!(d_pf < 1e-3, "Split-Resident prefill logit[{i}] mismatch: cpu={} gpu={}", lg_pf_cpu[i], lg_pf_gpu[i]);
                assert!(d_dc < 1e-3, "Split-Resident decode logit[{i}] mismatch: cpu={} gpu={}", lg_dec_cpu[i], lg_dec_gpu[i]);
            }

            // Verify GPU->CPU KV export works even when `sess_split.pos == 0` (before caller updates `sess.pos`, e.g. DFlash chunked prefill!)
            assert_eq!(sess_split.pos, 0);
            assert_eq!(sess_split.kv.layer_alloc_tokens(0), 0);
            sess_split.sync_gpu_kv_to_cpu();
            assert!(
                sess_split.kv.layer_alloc_tokens(0) >= 4,
                "sync_gpu_kv_to_cpu must export all gpu_kv_synced_pos=4 tokens even when sess.pos==0"
            );
            // Force overflow past gkv.ctx=64 to verify seamless GPU->CPU fallback without KV loss
            let long_toks: Vec<usize> = (0..62).map(|i| 8 + (i % 4)).collect();
            let mut lg_over_cpu = vec![0.0f32; vocab];
            let mut lg_over_gpu = vec![0.0f32; vocab];
            m_cpu.forward_chunk_with_taps(&mut sess_cpu, &long_toks, 4, false, &[], &mut [], &mut lg_over_cpu);
            m_split.forward_chunk_with_taps(&mut sess_split, &long_toks, 4, false, &[], &mut [], &mut lg_over_gpu);
            assert!(sess_split.gpu_kv.is_none() && sess_split.gpu_kv_synced_pos == 0, "overflow past gkv.ctx must drop gpu_kv and switch cleanly to CPU");
            for i in 0..vocab {
                let d_ov = (lg_over_cpu[i] - lg_over_gpu[i]).abs();
                assert!(d_ov < 1e-3, "Split-Resident overflow fallback logit[{i}] mismatch: cpu={} gpu={}", lg_over_cpu[i], lg_over_gpu[i]);
            }
        }

        // Pre-tokenizer regression checks: "\n\n" stays 1 piece, contractions, `/path`, Kanji+Okurigana, Cyrillic, and 3-digit splits
        assert_eq!(compact_pretok("\n\n", 1, true), vec!["\n\n"]);
        assert_eq!(compact_pretok("   \n\n", 1, true), vec!["   \n\n"]);
        assert_eq!(compact_pretok("/path/to", 1, true), vec!["/path", "/to"]);
        assert_eq!(compact_pretok("don't /path 1234567", 1, true), vec!["don't", " /", "path", " ", "123", "456", "7"]);
        assert_eq!(compact_pretok("don't == ```", 1, false), vec!["don", "'t", " ==", " ```"]);
        assert_eq!(compact_pretok("食べる Привет", 1, true), vec!["食べる", " Привет"]);

        let _ = std::fs::remove_file(&tmp_path);
    }
}
