//! Pure-Rust Next-Gen & Hybrid Architecture Layers (Zero External Crates).
//!
//! Implements exact CPU/SIMD forward passes and persistent recurrent states for:
//! - Mamba-2 SSM (`Nemotron-3.5-Lightning`, `Granite 4/5`)
//! - Gated DeltaNet (`Qwen 3.5`, `Qwen 4`, `Ternary-Bonsai-2.5-27B`)
//! - ShortConv (`LFM2`, `LFM2.5`, `LFM3`)
//! - DeepSeek Multi-Head Latent Attention (`MLA`: `DeepSeek-V2/V3/R1`)
//! - Gemma-4 Per-Layer Embeddings (`PLE`: `Gemma-4-E2B/E4B`, `Nemotron-3.5-Bolt-E4B`)

use std::collections::HashMap;

use crate::cuda_gpu::CudaModelCache;
use crate::native_llm::{QMat, TensorScaleMeta};
use crate::nvme::MappedShardSet;
use crate::simd;
use crate::simd_q8;

#[derive(Clone, Copy)]
pub enum ShardData<'a> {
    Single(&'a [u8]),
    Multi(&'a MappedShardSet),
}

impl<'a> ShardData<'a> {
    #[inline]
    pub fn slice_mat(&self, m: &QMat) -> &'a [u8] {
        match *self {
            ShardData::Single(data) => m.slice(data),
            ShardData::Multi(mmap) => m.slice_shards(mmap),
        }
    }
}

#[inline]
fn apply_hybrid_scale(
    scales: Option<&HashMap<u64, TensorScaleMeta>>,
    mat: &QMat,
    out: &mut [f32],
) {
    if let Some(map) = scales {
        if let Some(meta) = map.get(&mat.cache_key()) {
            meta.apply_output(mat.rows, out, 1);
        }
    }
}

#[inline]
fn hybrid_matvec(
    cuda: Option<&CudaModelCache>,
    data: ShardData<'_>,
    scales: Option<&HashMap<u64, TensorScaleMeta>>,
    mat: &QMat,
    x: &[f32],
    out: &mut [f32],
) {
    if let Some(cc) = cuda {
        if let Some(d_w) = cc.get_key(mat.cache_key()) {
            if cc.rt.matmul_resident(mat.dtype, d_w, &x[..mat.cols], 1, mat.rows, mat.cols, &mut out[..mat.rows]) {
                apply_hybrid_scale(scales, mat, &mut out[..mat.rows]);
                return;
            }
        }
    }
    let raw = data.slice_mat(mat);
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
    apply_hybrid_scale(scales, mat, &mut out[..mat.rows]);
}

/// Fast softplus `ln(1 + exp(x))` with overflow guard.
#[inline]
pub(crate) fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else if x < -20.0 {
        x.exp()
    } else {
        (1.0 + x.exp()).ln()
    }
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Optional PrismML Sylvester-Walsh-Hadamard input sign-flip & FWHT transform
/// used by `Ternary-Bonsai-2.5-27B-PTQ1_0` and `Loyal-6GB` (`prism.hadamard.*` v1/v2, including `explicit-post` and `tied_output`!).
#[derive(Clone, Default)]
pub struct HadamardConfig {
    /// Metadata schema version (`1` or `2`).
    pub version: u32,
    pub block_size: usize,
    pub signs_by_width: Vec<(usize, Vec<f32>)>,
    pub inverse_emb: bool,
    pub gdn_v_grouped: bool,
    /// `explicit-post` (`W_f = W * H * D` -> activation transform `D * (H * x)`): multiply signs AFTER FWHT!
    pub signs_after: bool,
    /// `sign_mode == "identity"`: apply normalized FWHT without sign multiplication.
    pub identity_signs: bool,
    /// `prism.hadamard` v2 `tied_output`: apply input Hadamard transform cleanly to the tied LM-head input.
    pub tied_output: bool,
}

impl HadamardConfig {
    #[inline]
    pub fn is_v2(&self) -> bool {
        self.version >= 2
    }

    #[inline]
    pub fn should_transform_tied_output(&self) -> bool {
        self.tied_output || (self.version >= 2 && self.inverse_emb)
    }

    /// Apply input Hadamard transform when output weights are tied (`prism.hadamard` v2 `tied_output`).
    #[inline]
    pub fn apply_tied_output_if_needed(&self, src: &[f32], dst: &mut Vec<f32>) -> bool {
        if !self.should_transform_tied_output() {
            return false;
        }
        self.apply_if_matching(src, dst)
    }
    #[inline]
    pub fn apply_if_matching(&self, src: &[f32], dst: &mut Vec<f32>) -> bool {
        if self.block_size == 0 || !self.block_size.is_power_of_two() || src.len() % self.block_size != 0 {
            return false;
        }
        let signs_opt = if self.identity_signs {
            None
        } else {
            match self.signs_by_width.iter().find(|(w, _)| *w == src.len()) {
                Some((_, s)) if s.len() >= src.len() => Some(s.as_slice()),
                _ => return false,
            }
        };
        if dst.len() != src.len() {
            dst.resize(src.len(), 0.0);
        }
        if let Some(signs) = signs_opt.filter(|_| !self.signs_after) {
            for i in 0..src.len() {
                dst[i] = src[i] * signs[i];
            }
        } else {
            dst.copy_from_slice(src);
        }
        let bs = self.block_size;
        let inv_s = 1.0f32 / (bs as f32).sqrt();
        for blk in dst.chunks_exact_mut(bs) {
            fwht_pow2_inplace(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
        if let Some(signs) = signs_opt.filter(|_| self.signs_after) {
            for i in 0..src.len() {
                dst[i] *= signs[i];
            }
        }
        true
    }

    /// GatedDeltaNet `ssm_out` Hadamard with optional `gdn_v_grouped` transpose `[rep, nk, hd] -> [nk, rep, hd]`.
    #[inline]
    pub fn apply_gdn_out(&self, src: &[f32], n_k_heads: usize, n_v_heads: usize, head_v_dim: usize, dst: &mut Vec<f32>) -> bool {
        if !self.gdn_v_grouped
            || n_k_heads == 0
            || n_v_heads <= n_k_heads
            || n_v_heads % n_k_heads != 0
            || src.len() != n_v_heads * head_v_dim
        {
            return self.apply_if_matching(src, dst);
        }
        if self.block_size == 0 || !self.block_size.is_power_of_two() || src.len() % self.block_size != 0 {
            return false;
        }
        let signs_opt = if self.identity_signs {
            None
        } else {
            match self.signs_by_width.iter().find(|(w, _)| *w == src.len()) {
                Some((_, s)) if s.len() >= src.len() => Some(s.as_slice()),
                _ => return false,
            }
        };
        let rep = n_v_heads / n_k_heads;
        if dst.len() != src.len() {
            dst.resize(src.len(), 0.0);
        }
        if let Some(signs) = signs_opt.filter(|_| !self.signs_after) {
            for r2 in 0..rep {
                for k2 in 0..n_k_heads {
                    let s_off = (r2 * n_k_heads + k2) * head_v_dim;
                    let d_off = (k2 * rep + r2) * head_v_dim;
                    for d2 in 0..head_v_dim {
                        dst[d_off + d2] = src[s_off + d2] * signs[d_off + d2];
                    }
                }
            }
        } else {
            for r2 in 0..rep {
                for k2 in 0..n_k_heads {
                    let s_off = (r2 * n_k_heads + k2) * head_v_dim;
                    let d_off = (k2 * rep + r2) * head_v_dim;
                    dst[d_off..d_off + head_v_dim].copy_from_slice(&src[s_off..s_off + head_v_dim]);
                }
            }
        }
        let bs = self.block_size;
        let inv_s = 1.0f32 / (bs as f32).sqrt();
        for blk in dst.chunks_exact_mut(bs) {
            fwht_pow2_inplace(blk);
            for v in blk.iter_mut() {
                *v *= inv_s;
            }
        }
        if let Some(signs) = signs_opt.filter(|_| self.signs_after) {
            for i in 0..src.len() {
                dst[i] *= signs[i];
            }
        }
        true
    }

    /// Exact inverse transform for `prism.hadamard.inverse_weight_names` (e.g. `token_embd.weight`).
    #[inline]
    pub fn apply_inverse_inplace(&self, v: &mut [f32]) -> bool {
        if self.block_size == 0 || !self.block_size.is_power_of_two() || v.len() % self.block_size != 0 {
            return false;
        }
        let signs_opt = if self.identity_signs {
            None
        } else {
            match self.signs_by_width.iter().find(|(w, _)| *w == v.len()) {
                Some((_, s)) if s.len() >= v.len() => Some(s.as_slice()),
                _ => return false,
            }
        };
        if let Some(signs) = signs_opt.filter(|_| self.signs_after) {
            for i in 0..v.len() {
                v[i] *= signs[i];
            }
        }
        let bs = self.block_size;
        let inv_s = 1.0f32 / (bs as f32).sqrt();
        for blk in v.chunks_exact_mut(bs) {
            fwht_pow2_inplace(blk);
            for x in blk.iter_mut() {
                *x *= inv_s;
            }
        }
        if let Some(signs) = signs_opt.filter(|_| !self.signs_after) {
            for i in 0..v.len() {
                v[i] *= signs[i];
            }
        }
        true
    }
}

/// In-place unnormalized Sylvester-Walsh-Hadamard transform (power-of-two length).
#[inline]
pub fn fwht_pow2_inplace(buf: &mut [f32]) {
    let n = buf.len();
    if n <= 1 || (n & (n - 1)) != 0 {
        return;
    }
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in i..i + h {
                let x = buf[j];
                let y = buf[j + h];
                buf[j] = x + y;
                buf[j + h] = x - y;
            }
            i += step;
        }
        h = step;
    }
}

// ============================================================================
// 1. Mamba-2 SSM Layer (Nemotron-3.5-Lightning / Granite 4 & 5)
// ============================================================================

pub struct Mamba2Layer {
    pub ssm_in: QMat,
    pub ssm_in_b: Option<Vec<f32>>,
    pub ssm_conv1d: Vec<f32>, // [conv_dim, d_conv]
    pub ssm_conv1d_b: Option<Vec<f32>>,
    pub ssm_a: Vec<f32>,      // [n_heads] (stored as -exp(A_log) or A_log)
    pub ssm_d: Vec<f32>,      // [n_heads]
    pub ssm_dt_b: Vec<f32>,   // [n_heads]
    pub ssm_norm: Option<Vec<f32>>,
    pub ssm_out: QMat,
    pub ssm_out_b: Option<Vec<f32>>,
    pub d_inner: usize,
    pub d_state: usize,
    pub d_conv: usize,
    pub n_heads: usize,
    pub n_groups: usize,
    pub head_dim: usize,
    pub eps: f32,
}

#[derive(Clone, Default)]
pub struct Mamba2State {
    pub conv: Vec<f32>, // [d_conv, conv_dim]
    pub ssm: Vec<f32>,  // [n_heads, head_dim, d_state]
    pub conv_dim: usize,
    pub d_conv: usize,
    proj_buf: Vec<f32>,
    xbc_buf: Vec<f32>,
    y_buf: Vec<f32>,
}

impl Mamba2State {
    pub fn new(layer: &Mamba2Layer) -> Self {
        let conv_dim = layer.d_inner + 2 * layer.n_groups * layer.d_state;
        Self {
            conv: vec![0.0; layer.d_conv * conv_dim],
            ssm: vec![0.0; layer.n_heads * layer.head_dim * layer.d_state],
            conv_dim,
            d_conv: layer.d_conv,
            proj_buf: vec![0.0; layer.ssm_in.rows],
            xbc_buf: vec![0.0; conv_dim],
            y_buf: vec![0.0; layer.d_inner],
        }
    }
    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.ssm.fill(0.0);
    }
}

impl Mamba2Layer {
    pub fn step(
        &self,
        data: ShardData<'_>,
        cuda: Option<&CudaModelCache>,
        scales: Option<&HashMap<u64, TensorScaleMeta>>,
        x_norm: &[f32],
        state: &mut Mamba2State,
        out_d: &mut [f32],
    ) {
        let proj_rows = self.ssm_in.rows;
        if state.proj_buf.len() < proj_rows {
            state.proj_buf.resize(proj_rows, 0.0);
        }
        hybrid_matvec(cuda, data, scales, &self.ssm_in, x_norm, &mut state.proj_buf[..proj_rows]);
        if let Some(ref b) = self.ssm_in_b {
            for (y, &bv) in state.proj_buf[..proj_rows].iter_mut().zip(b.iter()) {
                *y += bv;
            }
        }
        let d_inner = self.d_inner;
        let ng_ds = self.n_groups * self.d_state;
        let conv_dim = d_inner + 2 * ng_ds;
        if proj_rows < d_inner + conv_dim + self.n_heads {
            out_d.fill(0.0);
            return;
        }
        let xbc_in = &state.proj_buf[d_inner..d_inner + conv_dim];

        // Shift conv state left by 1 and push new xbc_in
        let dc = self.d_conv.max(1);
        if state.conv.len() < dc * conv_dim {
            state.conv.resize(dc * conv_dim, 0.0);
        }
        if dc > 1 {
            state.conv.copy_within(conv_dim..dc * conv_dim, 0);
        }
        state.conv[(dc - 1) * conv_dim..dc * conv_dim].copy_from_slice(xbc_in);

        // Depthwise causal 1D conv + SiLU
        if state.xbc_buf.len() < conv_dim {
            state.xbc_buf.resize(conv_dim, 0.0);
        }
        for c in 0..conv_dim {
            let mut acc = self.ssm_conv1d_b.as_ref().and_then(|b| b.get(c)).copied().unwrap_or(0.0);
            let w_off = c * dc;
            for k in 0..dc {
                let w = self.ssm_conv1d.get(w_off + k).copied().unwrap_or(0.0);
                acc += state.conv[k * conv_dim + c] * w;
            }
            state.xbc_buf[c] = silu(acc);
        }

        let x_val = &state.xbc_buf[..d_inner];
        let b_val = &state.xbc_buf[d_inner..d_inner + ng_ds];
        let c_val = &state.xbc_buf[d_inner + ng_ds..d_inner + 2 * ng_ds];
        let z = &state.proj_buf[..d_inner];
        let dt_raw = &state.proj_buf[d_inner + conv_dim..d_inner + conv_dim + self.n_heads];

        let nh = self.n_heads;
        let hd = self.head_dim;
        let ds = self.d_state;
        if nh == 0 || hd == 0 || ds == 0 || self.n_groups == 0 || nh * hd > d_inner || dt_raw.len() < nh {
            out_d.fill(0.0);
            return;
        }
        let heads_per_grp = (nh / self.n_groups).max(1);
        if state.ssm.len() < nh * hd * ds {
            state.ssm.resize(nh * hd * ds, 0.0);
        }
        if state.y_buf.len() < d_inner {
            state.y_buf.resize(d_inner, 0.0);
        }
        let y_inner = &mut state.y_buf[..d_inner];
        let per_chan_d = self.ssm_d.len() == d_inner;
        for h in 0..nh {
            let g = (h / heads_per_grp).min(self.n_groups - 1);
            let dt = softplus(dt_raw[h] + self.ssm_dt_b.get(h).copied().unwrap_or(0.0));
            let a_raw = self.ssm_a.get(h).copied().unwrap_or(-1.0);
            let a_neg = if a_raw > 0.0 { -a_raw } else { a_raw };
            let decay = (dt * a_neg).exp();
            let d_skip_h = self.ssm_d.get(h).copied().unwrap_or(0.0);
            let b_g = &b_val[g * ds..(g + 1) * ds];
            let c_g = &c_val[g * ds..(g + 1) * ds];
            let x_h = &x_val[h * hd..(h + 1) * hd];
            let y_h = &mut y_inner[h * hd..(h + 1) * hd];
            let s_h = &mut state.ssm[h * hd * ds..(h + 1) * hd * ds];

            for p in 0..hd {
                let xp = x_h[p];
                let dtx = dt * xp;
                let row = &mut s_h[p * ds..(p + 1) * ds];
                let d_skip = if per_chan_d { self.ssm_d[h * hd + p] } else { d_skip_h };
                let mut acc = d_skip * xp;
                for n in 0..ds {
                    let s_new = row[n] * decay + dtx * b_g[n];
                    row[n] = s_new;
                    acc += s_new * c_g[n];
                }
                y_h[p] = acc;
            }
        }

        // Gated RMSNorm (per-group if norm.len() == d_inner / n_groups, else full d_inner)
        for i in 0..d_inner {
            y_inner[i] *= silu(z[i]);
        }
        if let Some(ref nw) = self.ssm_norm {
            let ng = self.n_groups;
            let grp_sz = d_inner / ng;
            if grp_sz > 0 && nw.len() == d_inner {
                for g in 0..ng {
                    let s0 = g * grp_sz;
                    let s1 = s0 + grp_sz;
                    let mut ss = 0.0f32;
                    for &v in &y_inner[s0..s1] {
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / (grp_sz as f32) + self.eps).sqrt();
                    for i in s0..s1 {
                        y_inner[i] = y_inner[i] * inv * nw[i];
                    }
                }
            } else if grp_sz > 0 && nw.len() == grp_sz {
                for g in 0..ng {
                    let s0 = g * grp_sz;
                    let s1 = s0 + grp_sz;
                    let mut ss = 0.0f32;
                    for &v in &y_inner[s0..s1] {
                        ss += v * v;
                    }
                    let inv = 1.0 / (ss / (grp_sz as f32) + self.eps).sqrt();
                    for j in 0..grp_sz {
                        y_inner[s0 + j] = y_inner[s0 + j] * inv * nw[j];
                    }
                }
            }
        }

        hybrid_matvec(cuda, data, scales, &self.ssm_out, y_inner, out_d);
        if let Some(ref b) = self.ssm_out_b {
            for (y, &bv) in out_d.iter_mut().zip(b.iter()) {
                *y += bv;
            }
        }
    }
}

// ============================================================================
// 2. Gated DeltaNet Layer (Qwen 3.5 / Qwen 4 / Ternary-Bonsai-2.5-27B)
// ============================================================================

pub struct GatedDeltaNetLayer {
    pub wqkv: QMat,
    pub wgate: Option<QMat>,
    pub w_alpha: QMat,
    pub w_beta: QMat,
    pub ssm_conv1d: Vec<f32>, // [conv_dim, d_conv]
    pub ssm_conv1d_b: Option<Vec<f32>>,
    pub ssm_a: Vec<f32>,      // [n_v_heads]
    pub ssm_dt_b: Vec<f32>,   // [n_v_heads]
    pub ssm_norm: Option<Vec<f32>>, // [head_v_dim]
    pub ssm_out: QMat,
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub d_conv: usize,
    pub eps: f32,
    /// Qwen4 experimental GDN uses `sigmoid(z_gate)` instead of `silu(z_gate)` after per-head RMSNorm.
    pub use_sigmoid_gate: bool,
}

#[derive(Clone, Default)]
pub struct DeltaNetState {
    pub conv: Vec<f32>, // [d_conv, conv_dim]
    pub mat: Vec<f32>,  // [n_v_heads, head_k_dim, head_v_dim]
    x_had: Vec<f32>,
    qkv_raw: Vec<f32>,
    qkv: Vec<f32>,
    gate_buf: Vec<f32>,
    alpha_raw: Vec<f32>,
    beta_raw: Vec<f32>,
    o_all: Vec<f32>,
    o_had: Vec<f32>,
    q_hat: Vec<f32>,
    k_hat: Vec<f32>,
    v_pred: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(layer: &GatedDeltaNetLayer) -> Self {
        let conv_dim = 2 * layer.n_qk_heads * layer.head_k_dim + layer.n_v_heads * layer.head_v_dim;
        let v_tot = layer.n_v_heads * layer.head_v_dim;
        Self {
            conv: vec![0.0; layer.d_conv.max(1) * conv_dim],
            mat: vec![0.0; layer.n_v_heads * layer.head_k_dim * layer.head_v_dim],
            x_had: Vec::new(),
            qkv_raw: vec![0.0; layer.wqkv.rows],
            qkv: vec![0.0; layer.wqkv.rows],
            gate_buf: vec![0.0; v_tot],
            alpha_raw: vec![0.0; layer.w_alpha.rows],
            beta_raw: vec![0.0; layer.w_beta.rows],
            o_all: vec![0.0; v_tot],
            o_had: Vec::new(),
            q_hat: vec![0.0; layer.head_k_dim.max(1)],
            k_hat: vec![0.0; layer.head_k_dim.max(1)],
            v_pred: vec![0.0; layer.head_v_dim.max(1)],
        }
    }
    pub fn reset(&mut self) {
        self.conv.fill(0.0);
        self.mat.fill(0.0);
    }
}

impl GatedDeltaNetLayer {
    pub fn step(
        &self,
        data: ShardData<'_>,
        cuda: Option<&CudaModelCache>,
        scales: Option<&HashMap<u64, TensorScaleMeta>>,
        x_norm: &[f32],
        hadamard: Option<&HadamardConfig>,
        state: &mut DeltaNetState,
        out_d: &mut [f32],
    ) {
        let any_x_had = self.wqkv.hadamard_folded
            || self.wqkv.dtype == 143
            || self.wgate.as_ref().map_or(false, |w| w.hadamard_folded || w.dtype == 143)
            || self.w_alpha.hadamard_folded
            || self.w_alpha.dtype == 143
            || self.w_beta.hadamard_folded
            || self.w_beta.dtype == 143;
        let x_had_ready = any_x_had
            && hadamard
                .map(|h| h.apply_if_matching(x_norm, &mut state.x_had))
                .unwrap_or(false);
        fn pick_x<'a>(w: &QMat, ready: bool, x_had_s: &'a [f32], x_norm_s: &'a [f32]) -> &'a [f32] {
            if (w.hadamard_folded || w.dtype == 143) && ready {
                x_had_s
            } else {
                x_norm_s
            }
        }

        let conv_dim = self.wqkv.rows;
        let v_total = self.n_v_heads * self.head_v_dim;
        if state.qkv_raw.len() < conv_dim {
            state.qkv_raw.resize(conv_dim, 0.0);
        }
        if state.qkv.len() < conv_dim {
            state.qkv.resize(conv_dim, 0.0);
        }
        if state.gate_buf.len() < v_total {
            state.gate_buf.resize(v_total, 0.0);
        }
        if state.alpha_raw.len() < self.w_alpha.rows {
            state.alpha_raw.resize(self.w_alpha.rows, 0.0);
        }
        if state.beta_raw.len() < self.w_beta.rows {
            state.beta_raw.resize(self.w_beta.rows, 0.0);
        }

        // Batch `wqkv` + `wgate` in 1 GPU launch when both share the same input vector and are VRAM-pinned!
        let mut qkv_gate_done = false;
        if let (Some(cc), Some(ref wg)) = (cuda, &self.wgate) {
            let same_in = (self.wqkv.hadamard_folded || self.wqkv.dtype == 143)
                == (wg.hadamard_folded || wg.dtype == 143);
            if same_in {
                if let (Some(dq), Some(dg)) = (cc.get_key(self.wqkv.cache_key()), cc.get_key(wg.cache_key())) {
                    let xin = if (self.wqkv.hadamard_folded || self.wqkv.dtype == 143) && x_had_ready {
                        &state.x_had[..]
                    } else {
                        x_norm
                    };
                    qkv_gate_done = cc.rt.matvec_multi_resident(
                        xin,
                        self.wqkv.cols,
                        &mut [
                            (self.wqkv.dtype, dq, conv_dim, &mut state.qkv_raw[..conv_dim]),
                            (wg.dtype, dg, wg.rows, &mut state.gate_buf[..wg.rows]),
                        ],
                    );
                    if qkv_gate_done {
                        apply_hybrid_scale(scales, &self.wqkv, &mut state.qkv_raw[..conv_dim]);
                        apply_hybrid_scale(scales, wg, &mut state.gate_buf[..wg.rows]);
                    }
                }
            }
        }
        if !qkv_gate_done {
            let x_qkv = pick_x(&self.wqkv, x_had_ready, &state.x_had, x_norm);
            hybrid_matvec(cuda, data, scales, &self.wqkv, x_qkv, &mut state.qkv_raw[..conv_dim]);
            if let Some(ref wg) = self.wgate {
                let x_g = pick_x(wg, x_had_ready, &state.x_had, x_norm);
                hybrid_matvec(cuda, data, scales, wg, x_g, &mut state.gate_buf[..wg.rows]);
            }
        }

        let x_a = pick_x(&self.w_alpha, x_had_ready, &state.x_had, x_norm);
        hybrid_matvec(None, data, scales, &self.w_alpha, x_a, &mut state.alpha_raw[..self.w_alpha.rows]);
        let x_b = pick_x(&self.w_beta, x_had_ready, &state.x_had, x_norm);
        hybrid_matvec(None, data, scales, &self.w_beta, x_b, &mut state.beta_raw[..self.w_beta.rows]);

        // Shift conv state & apply causal depthwise conv + SiLU
        let dc = self.d_conv.max(1);
        if state.conv.len() < dc * conv_dim {
            state.conv.resize(dc * conv_dim, 0.0);
        }
        if dc > 1 {
            state.conv.copy_within(conv_dim..dc * conv_dim, 0);
        }
        state.conv[(dc - 1) * conv_dim..dc * conv_dim].copy_from_slice(&state.qkv_raw[..conv_dim]);

        for c in 0..conv_dim {
            let mut acc = self.ssm_conv1d_b.as_ref().and_then(|b| b.get(c)).copied().unwrap_or(0.0);
            let w_off = c * dc;
            for k in 0..dc {
                acc += state.conv[k * conv_dim + c] * self.ssm_conv1d.get(w_off + k).copied().unwrap_or(0.0);
            }
            state.qkv[c] = silu(acc);
        }

        let qk_total = self.n_qk_heads * self.head_k_dim;
        if qk_total == 0
            || v_total == 0
            || self.n_qk_heads == 0
            || self.n_v_heads == 0
            || self.head_k_dim == 0
            || self.head_v_dim == 0
            || conv_dim < 2 * qk_total + v_total
        {
            out_d.fill(0.0);
            return;
        }
        let q_all = &state.qkv[..qk_total];
        let k_all = &state.qkv[qk_total..2 * qk_total];
        let v_all = &state.qkv[2 * qk_total..2 * qk_total + v_total];

        let dk = self.head_k_dim.max(1);
        let dv = self.head_v_dim.max(1);
        let nv = self.n_v_heads.max(1);
        let nqk = self.n_qk_heads.max(1);
        let q_scale = 1.0f32 / (dk as f32).sqrt();
        if state.mat.len() < nv * dk * dv {
            state.mat.resize(nv * dk * dv, 0.0);
        }
        if state.o_all.len() < v_total {
            state.o_all.resize(v_total, 0.0);
        }
        if state.q_hat.len() < dk {
            state.q_hat.resize(dk, 0.0);
        }
        if state.k_hat.len() < dk {
            state.k_hat.resize(dk, 0.0);
        }
        if state.v_pred.len() < dv {
            state.v_pred.resize(dv, 0.0);
        }

        for hv in 0..nv {
            let hq = hv % nqk;
            let qh = &q_all[hq * dk..(hq + 1) * dk];
            let kh = &k_all[hq * dk..(hq + 1) * dk];
            let vh = &v_all[hv * dv..(hv + 1) * dv];

            // L2-normalize q & k per head
            let q_inv = 1.0 / (qh.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            let k_inv = 1.0 / (kh.iter().map(|v| v * v).sum::<f32>() + 1e-6).sqrt();
            for i in 0..dk {
                state.q_hat[i] = qh[i] * q_inv * q_scale;
                state.k_hat[i] = kh[i] * k_inv;
            }

            let a_in = state.alpha_raw.get(hv).copied().unwrap_or(0.0) + self.ssm_dt_b.get(hv).copied().unwrap_or(0.0);
            let a_w = self.ssm_a.get(hv).copied().unwrap_or(-1.0);
            let a_neg = if a_w > 0.0 { -a_w } else { a_w };
            let decay = (softplus(a_in) * a_neg).exp();
            let beta = sigmoid(state.beta_raw.get(hv).copied().unwrap_or(0.0));

            let s_mat = &mut state.mat[hv * dk * dv..(hv + 1) * dk * dv];
            state.v_pred[..dv].fill(0.0);
            for i in 0..dk {
                let ki = state.k_hat[i];
                let row = &mut s_mat[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    let sv = row[j] * decay;
                    row[j] = sv;
                    state.v_pred[j] += sv * ki;
                }
            }
            let oh = &mut state.o_all[hv * dv..(hv + 1) * dv];
            oh.fill(0.0);
            for i in 0..dk {
                let ki = state.k_hat[i];
                let qi = state.q_hat[i];
                let row = &mut s_mat[i * dv..(i + 1) * dv];
                for j in 0..dv {
                    let delta = beta * (vh[j] - state.v_pred[j]);
                    let sv = row[j] + ki * delta;
                    row[j] = sv;
                    oh[j] += sv * qi;
                }
            }

            if !self.use_sigmoid_gate {
                if let Some(ref nw) = self.ssm_norm {
                    if nw.len() >= dv {
                        let ss: f32 = oh.iter().map(|v| v * v).sum();
                        let inv = 1.0 / (ss / (dv as f32) + self.eps).sqrt();
                        for j in 0..dv {
                            oh[j] = oh[j] * inv * nw[j];
                        }
                    }
                }
                if self.wgate.is_some() {
                    let gh = &state.gate_buf[hv * dv..(hv + 1) * dv];
                    for j in 0..dv {
                        oh[j] *= silu(gh[j]);
                    }
                }
            }
        }
        if self.use_sigmoid_gate {
            if self.wgate.is_some() {
                gdn_qwen4_sigmoid_gate_inplace(
                    &mut state.o_all[..v_total],
                    self.ssm_norm.as_deref().unwrap_or(&[]),
                    &state.gate_buf[..v_total],
                    nv,
                    dv,
                    self.eps,
                );
            } else if let Some(ref nw) = self.ssm_norm {
                if nw.len() >= dv {
                    for hv in 0..nv {
                        let oh = &mut state.o_all[hv * dv..(hv + 1) * dv];
                        let ss: f32 = oh.iter().map(|v| v * v).sum();
                        let inv = 1.0 / (ss / (dv as f32) + self.eps).sqrt();
                        for j in 0..dv {
                            oh[j] = oh[j] * inv * nw[j];
                        }
                    }
                }
            }
        }

        let use_o_had = (self.ssm_out.hadamard_folded || self.ssm_out.dtype == 143)
            && hadamard
                .map(|h| h.apply_gdn_out(&state.o_all[..v_total], nqk, nv, dv, &mut state.o_had))
                .unwrap_or(false);
        let o_in = if use_o_had {
            &state.o_had[..v_total]
        } else {
            &state.o_all[..v_total]
        };
        hybrid_matvec(cuda, data, scales, &self.ssm_out, o_in, out_d);
    }
}

// ============================================================================
// 3. ShortConv Layer (Liquid AI LFM2 / LFM2.5 / LFM3)
// ============================================================================

pub struct ShortConvLayer {
    pub in_proj: QMat,
    pub conv_w: Vec<f32>, // [dim, l_cache]
    pub conv_b: Option<Vec<f32>>,
    pub out_proj: QMat,
    pub dim: usize,
    pub l_cache: usize,
}

#[derive(Clone, Default)]
pub struct ShortConvState {
    pub buf: Vec<f32>, // [l_cache, dim]
    bcx_buf: Vec<f32>,
    y_buf: Vec<f32>,
}

impl ShortConvState {
    pub fn new(layer: &ShortConvLayer) -> Self {
        Self {
            buf: vec![0.0; layer.l_cache.max(1) * layer.dim],
            bcx_buf: vec![0.0; layer.in_proj.rows],
            y_buf: vec![0.0; layer.dim],
        }
    }
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
    }
}

impl ShortConvLayer {
    pub fn step(
        &self,
        data: ShardData<'_>,
        cuda: Option<&CudaModelCache>,
        scales: Option<&HashMap<u64, TensorScaleMeta>>,
        x_norm: &[f32],
        state: &mut ShortConvState,
        out_d: &mut [f32],
    ) {
        let d = self.dim;
        if state.bcx_buf.len() < self.in_proj.rows {
            state.bcx_buf.resize(self.in_proj.rows, 0.0);
        }
        hybrid_matvec(cuda, data, scales, &self.in_proj, x_norm, &mut state.bcx_buf[..self.in_proj.rows]);
        if state.bcx_buf.len() < 3 * d {
            out_d.fill(0.0);
            return;
        }
        let lc = self.l_cache.max(1);
        if state.buf.len() < lc * d {
            state.buf.resize(lc * d, 0.0);
        }
        if lc > 1 {
            state.buf.copy_within(d..lc * d, 0);
        }
        for i in 0..d {
            state.buf[(lc - 1) * d + i] = state.bcx_buf[i] * state.bcx_buf[2 * d + i];
        }

        if state.y_buf.len() < d {
            state.y_buf.resize(d, 0.0);
        }
        for i in 0..d {
            let mut acc = self.conv_b.as_ref().and_then(|b| b.get(i)).copied().unwrap_or(0.0);
            let w_off = i * lc;
            for k in 0..lc {
                acc += state.buf[k * d + i] * self.conv_w.get(w_off + k).copied().unwrap_or(0.0);
            }
            state.y_buf[i] = state.bcx_buf[d + i] * acc;
        }

        hybrid_matvec(cuda, data, scales, &self.out_proj, &state.y_buf[..d], out_d);
    }
}

// ============================================================================
// 4. DeepSeek MLA Attention Projection (DeepSeek-V2 / V3 / R1)
// ============================================================================

pub struct MlaAttnLayer {
    pub wq_a: Option<QMat>,
    pub q_a_norm: Option<Vec<f32>>,
    pub wq_b: QMat, // [H * (qk_nope + qk_rope), q_lora_rank or dim]
    pub wkv_a: QMat, // [kv_lora_rank + qk_rope, dim]
    pub kv_a_norm: Option<Vec<f32>>,
    pub wkv_b: Option<QMat>, // Fused [H * (qk_nope + v_head_dim), kv_lora_rank]
    pub wk_b: Option<QMat>,  // Split llama.cpp DeepSeek-V2/V3/R1: 2D [H * qk_nope, kv_lora_rank] OR 3D transposed [qk_nope, kv_lora_rank, H]
    pub wk_b_transposed: bool,
    pub wv_b: Option<QMat>,  // Split llama.cpp DeepSeek-V2/V3/R1 [H * v_head_dim, kv_lora_rank]
    pub wo: QMat,
    pub heads: usize,
    pub qk_nope_dim: usize,
    pub qk_rope_dim: usize,
    pub v_head_dim: usize,
    pub kv_lora_rank: usize,
    pub eps: f32,
}

impl MlaAttnLayer {
    /// Compute full Q (`[H, qk_nope + qk_rope]`), K (`[H, qk_nope + qk_rope]`), V (`[H, v_head_dim]`)
    /// with RoPE applied to `q_pe` and `k_pe` (supports both fused `attn_kv_b` and split `attn_k_b` + `attn_v_b`, plus NoPE `qk_rope_dim == 0`).
    pub fn project_qkv(
        &self,
        data: ShardData<'_>,
        scales: Option<&HashMap<u64, TensorScaleMeta>>,
        x_norm: &[f32],
        cos_row: &[f32],
        sin_row: &[f32],
        rope_neox: bool,
        q_out: &mut [f32],
        k_out: &mut [f32],
        v_out: &mut [f32],
    ) {
        let h = self.heads;
        let qk_dim = self.qk_nope_dim + self.qk_rope_dim;
        let r_kv = self.kv_lora_rank;
        let stride_up = self.qk_nope_dim + self.v_head_dim;
        let kv_b_ok = if let Some(ref wkv_b) = self.wkv_b {
            wkv_b.cols == r_kv && wkv_b.rows >= h * stride_up
        } else if let (Some(ref wk_b), Some(ref wv_b)) = (&self.wk_b, &self.wv_b) {
            let kb_ok = if self.wk_b_transposed {
                wk_b.cols == self.qk_nope_dim && wk_b.rows >= h * r_kv
            } else {
                wk_b.cols == r_kv && wk_b.rows >= h * self.qk_nope_dim
            };
            kb_ok && wv_b.cols == r_kv && wv_b.rows >= h * self.v_head_dim
        } else {
            false
        };
        if h == 0
            || qk_dim == 0
            || self.wq_b.rows < h * qk_dim
            || self.wkv_a.rows < r_kv + self.qk_rope_dim
            || !kv_b_ok
            || q_out.len() < h * qk_dim
            || k_out.len() < h * qk_dim
            || v_out.len() < h * self.v_head_dim
        {
            q_out.fill(0.0);
            k_out.fill(0.0);
            v_out.fill(0.0);
            return;
        }
        // 1. Q projection (with optional low-rank Q bottleneck)
        if let Some(ref wqa) = self.wq_a {
            let mut qa = vec![0.0f32; wqa.rows];
            simd_q8::matvec_quant_q8_into(wqa.dtype, data.slice_mat(wqa), x_norm, wqa.rows, wqa.cols, &mut qa);
            apply_hybrid_scale(scales, wqa, &mut qa);
            if let Some(ref qn) = self.q_a_norm {
                if qn.len() >= qa.len() {
                    let mut qan = vec![0.0f32; qa.len()];
                    simd::rms_norm_f32(&mut qan, &qa, &qn[..qa.len()], self.eps);
                    qa = qan;
                }
            }
            simd_q8::matvec_quant_q8_into(self.wq_b.dtype, data.slice_mat(&self.wq_b), &qa, self.wq_b.rows, self.wq_b.cols, q_out);
            apply_hybrid_scale(scales, &self.wq_b, q_out);
        } else {
            simd_q8::matvec_quant_q8_into(self.wq_b.dtype, data.slice_mat(&self.wq_b), x_norm, self.wq_b.rows, self.wq_b.cols, q_out);
            apply_hybrid_scale(scales, &self.wq_b, q_out);
        }

        // 2. KV latent compression: kv_a -> [c_kv (kv_lora_rank), k_pe (qk_rope_dim)]
        let mut kva = vec![0.0f32; self.wkv_a.rows];
        simd_q8::matvec_quant_q8_into(self.wkv_a.dtype, data.slice_mat(&self.wkv_a), x_norm, self.wkv_a.rows, self.wkv_a.cols, &mut kva);
        apply_hybrid_scale(scales, &self.wkv_a, &mut kva);
        let mut c_kv = kva[..r_kv].to_vec();
        let mut k_pe = kva[r_kv..r_kv + self.qk_rope_dim].to_vec();
        if let Some(ref kvn) = self.kv_a_norm {
            if kvn.len() >= r_kv {
                let mut tmp = vec![0.0f32; r_kv];
                simd::rms_norm_f32(&mut tmp, &c_kv, &kvn[..r_kv], self.eps);
                c_kv = tmp;
            }
        }
        if self.qk_rope_dim > 0 {
            apply_rope_vec(&mut k_pe, cos_row, sin_row, rope_neox);
        }

        // 3. Up-project c_kv -> K_nope and V (fused `wkv_b` OR split `wk_b` + `wv_b`)
        if let Some(ref wkv_b) = self.wkv_b {
            let mut kv_up = vec![0.0f32; wkv_b.rows];
            simd_q8::matvec_quant_q8_into(wkv_b.dtype, data.slice_mat(wkv_b), &c_kv, wkv_b.rows, wkv_b.cols, &mut kv_up);
            apply_hybrid_scale(scales, wkv_b, &mut kv_up);
            for hi in 0..h {
                if self.qk_rope_dim > 0 {
                    let q_pe = &mut q_out[hi * qk_dim + self.qk_nope_dim..(hi + 1) * qk_dim];
                    apply_rope_vec(q_pe, cos_row, sin_row, rope_neox);
                }
                let src = &kv_up[hi * stride_up..(hi + 1) * stride_up];
                let dst_k = &mut k_out[hi * qk_dim..(hi + 1) * qk_dim];
                dst_k[..self.qk_nope_dim].copy_from_slice(&src[..self.qk_nope_dim]);
                if self.qk_rope_dim > 0 {
                    dst_k[self.qk_nope_dim..].copy_from_slice(&k_pe);
                }
                let dst_v = &mut v_out[hi * self.v_head_dim..(hi + 1) * self.v_head_dim];
                dst_v.copy_from_slice(&src[self.qk_nope_dim..]);
            }
        } else if let (Some(ref wk_b), Some(ref wv_b)) = (&self.wk_b, &self.wv_b) {
            let mut v_all = vec![0.0f32; wv_b.rows];
            simd_q8::matvec_quant_q8_into(wv_b.dtype, data.slice_mat(wv_b), &c_kv, wv_b.rows, wv_b.cols, &mut v_all);
            apply_hybrid_scale(scales, wv_b, &mut v_all);
            if self.wk_b_transposed {
                let mut row_tmp = vec![0.0f32; self.qk_nope_dim];
                let raw_kb = data.slice_mat(wk_b);
                let kb_scalar = scales
                    .and_then(|m| m.get(&wk_b.cache_key()))
                    .map(|meta| meta.scalar_combined_scale())
                    .unwrap_or(1.0);
                for hi in 0..h {
                    if self.qk_rope_dim > 0 {
                        let q_pe = &mut q_out[hi * qk_dim + self.qk_nope_dim..(hi + 1) * qk_dim];
                        apply_rope_vec(q_pe, cos_row, sin_row, rope_neox);
                    }
                    let dst_k = &mut k_out[hi * qk_dim..(hi + 1) * qk_dim];
                    dst_k[..self.qk_nope_dim].fill(0.0);
                    for r in 0..r_kv {
                        let cr = c_kv[r];
                        if cr != 0.0 {
                            simd_q8::dequant_row_ext(wk_b.dtype, raw_kb, hi * r_kv + r, self.qk_nope_dim, &mut row_tmp);
                            simd::axpy_f32(&mut dst_k[..self.qk_nope_dim], &row_tmp, cr);
                        }
                    }
                    if (kb_scalar - 1.0).abs() > 1e-7 {
                        for v in &mut dst_k[..self.qk_nope_dim] {
                            *v *= kb_scalar;
                        }
                    }
                    if self.qk_rope_dim > 0 {
                        dst_k[self.qk_nope_dim..].copy_from_slice(&k_pe);
                    }
                    let dst_v = &mut v_out[hi * self.v_head_dim..(hi + 1) * self.v_head_dim];
                    dst_v.copy_from_slice(&v_all[hi * self.v_head_dim..(hi + 1) * self.v_head_dim]);
                }
            } else {
                let mut k_nope_all = vec![0.0f32; wk_b.rows];
                simd_q8::matvec_quant_q8_into(wk_b.dtype, data.slice_mat(wk_b), &c_kv, wk_b.rows, wk_b.cols, &mut k_nope_all);
                apply_hybrid_scale(scales, wk_b, &mut k_nope_all);
                for hi in 0..h {
                    if self.qk_rope_dim > 0 {
                        let q_pe = &mut q_out[hi * qk_dim + self.qk_nope_dim..(hi + 1) * qk_dim];
                        apply_rope_vec(q_pe, cos_row, sin_row, rope_neox);
                    }
                    let dst_k = &mut k_out[hi * qk_dim..(hi + 1) * qk_dim];
                    dst_k[..self.qk_nope_dim].copy_from_slice(&k_nope_all[hi * self.qk_nope_dim..(hi + 1) * self.qk_nope_dim]);
                    if self.qk_rope_dim > 0 {
                        dst_k[self.qk_nope_dim..].copy_from_slice(&k_pe);
                    }
                    let dst_v = &mut v_out[hi * self.v_head_dim..(hi + 1) * self.v_head_dim];
                    dst_v.copy_from_slice(&v_all[hi * self.v_head_dim..(hi + 1) * self.v_head_dim]);
                }
            }
        }
    }
}

#[inline]
fn apply_rope_vec(v: &mut [f32], cos_row: &[f32], sin_row: &[f32], neox: bool) {
    let half = (v.len() / 2).min(cos_row.len()).min(sin_row.len());
    if neox {
        for i in 0..half {
            let a = v[i];
            let b = v[i + half];
            let c = cos_row[i];
            let s = sin_row[i];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    } else {
        for i in 0..half {
            let a = v[2 * i];
            let b = v[2 * i + 1];
            let c = cos_row[i];
            let s = sin_row[i];
            v[2 * i] = a * c - b * s;
            v[2 * i + 1] = a * s + b * c;
        }
    }
}

// ============================================================================
// 5. Gemma-4 Per-Layer Embeddings (PLE)
// ============================================================================

pub struct Gemma4PleGlobal {
    pub tok_embd: QMat,   // [vocab, layers * ple_dim]
    pub model_proj: QMat, // [layers * ple_dim, dim]
    pub proj_norm: Vec<f32>, // [ple_dim]
    pub ple_dim: usize,
    pub layers: usize,
}

pub struct Gemma4PleLayer {
    pub inp_gate: QMat, // [ple_dim, dim]
    pub proj: QMat,     // [dim, ple_dim]
    pub post_norm: Option<Vec<f32>>, // [dim]
}

impl Gemma4PleGlobal {
    /// Compute per-layer input vectors `[layers * ple_dim]` for a single token into `out`.
    pub fn compute_token_ple_into(
        &self,
        data: ShardData<'_>,
        tok_id: usize,
        emb_scaled: &[f32],
        eps: f32,
        tok_ple: &mut Vec<f32>,
        mod_ple: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let tot = self.layers * self.ple_dim;
        if tok_ple.len() < tot {
            tok_ple.resize(tot, 0.0);
        }
        if mod_ple.len() < tot {
            mod_ple.resize(tot, 0.0);
        }
        let id = tok_id.min(self.tok_embd.rows.saturating_sub(1));
        simd_q8::dequant_row_ext(
            self.tok_embd.dtype,
            data.slice_mat(&self.tok_embd),
            id,
            tot,
            &mut tok_ple[..tot],
        );
        let sc = (self.ple_dim as f32).sqrt();
        for v in tok_ple[..tot].iter_mut() {
            *v *= sc;
        }
        simd_q8::matvec_quant_q8_into(
            self.model_proj.dtype,
            data.slice_mat(&self.model_proj),
            emb_scaled,
            self.model_proj.rows,
            self.model_proj.cols,
            &mut mod_ple[..tot],
        );
        let d_inv = 1.0f32 / (emb_scaled.len().max(1) as f32).sqrt();
        let mix_inv = std::f32::consts::FRAC_1_SQRT_2;
        let mut norm_m = [0.0f32; 512];
        let mut norm_heap = if self.ple_dim > 512 {
            vec![0.0f32; self.ple_dim]
        } else {
            Vec::new()
        };
        let nm: &mut [f32] = if self.ple_dim <= 512 {
            &mut norm_m[..self.ple_dim]
        } else {
            &mut norm_heap[..self.ple_dim]
        };
        for l in 0..self.layers {
            let s0 = l * self.ple_dim;
            let s1 = s0 + self.ple_dim;
            for j in 0..self.ple_dim {
                mod_ple[s0 + j] *= d_inv;
            }
            simd::rms_norm_f32(nm, &mod_ple[s0..s1], &self.proj_norm, eps);
            for j in 0..self.ple_dim {
                out[s0 + j] = (tok_ple[s0 + j] + nm[j]) * mix_inv;
            }
        }
    }

    pub fn compute_token_ple(&self, data: ShardData<'_>, tok_id: usize, emb_scaled: &[f32], eps: f32) -> Vec<f32> {
        let tot = self.layers * self.ple_dim;
        let mut tp = Vec::new();
        let mut mp = Vec::new();
        let mut out = vec![0.0f32; tot];
        self.compute_token_ple_into(data, tok_id, emb_scaled, eps, &mut tp, &mut mp, &mut out);
        out
    }
}

impl Gemma4PleLayer {
    /// Apply Gemma-4 per-layer gated residual: `x += post_norm(proj(gelu(inp_gate(x)) * ple_l))`.
    pub fn apply(
        &self,
        data: ShardData<'_>,
        x: &mut [f32],
        ple_l: &[f32],
        eps: f32,
        g_scratch: &mut Vec<f32>,
        delta_scratch: &mut Vec<f32>,
    ) {
        let p = self.inp_gate.rows;
        if g_scratch.len() < p {
            g_scratch.resize(p, 0.0);
        }
        let g = &mut g_scratch[..p];
        simd_q8::matvec_quant_q8_into(
            self.inp_gate.dtype,
            data.slice_mat(&self.inp_gate),
            x,
            p,
            self.inp_gate.cols,
            g,
        );
        for i in 0..p.min(ple_l.len()) {
            let z = g[i];
            let gelu = 0.5 * z * (1.0 + (0.79788456f32 * (z + 0.044715f32 * z * z * z)).tanh());
            g[i] = gelu * ple_l[i];
        }
        if delta_scratch.len() < x.len() {
            delta_scratch.resize(x.len(), 0.0);
        }
        let delta = &mut delta_scratch[..x.len()];
        simd_q8::matvec_quant_q8_into(
            self.proj.dtype,
            data.slice_mat(&self.proj),
            g,
            self.proj.rows,
            self.proj.cols,
            delta,
        );
        if let Some(ref pn) = self.post_norm {
            simd::rms_norm_inplace_f32(delta, pn, eps);
        }
        simd::add_inplace_f32(x, delta);
    }
}

// ============================================================================
// 6. Native `qwen4exp` Zero-Alloc Architecture Primitives
//    (Hyper-Connections, QSA kpool=4 Lightning Indexer, GDN Sigmoid Gate, PLE N-Gram Hasher)
// ============================================================================

/// Exact Qwen4 Gated DeltaNet output gate: `RMSNorm(delta_out, norm_w, eps) * sigmoid(z_gate)` (NOT `silu`!).
/// Supports both shared per-head `norm_w` (`len == head_dim`) and full-width `norm_w` (`len == n_heads * head_dim`).
#[inline]
pub fn gdn_qwen4_sigmoid_gate_inplace(
    delta_out: &mut [f32],
    norm_w: &[f32],
    z_gate: &[f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    let total = n_heads.saturating_mul(head_dim);
    if n_heads == 0 || head_dim == 0 || delta_out.len() < total || z_gate.len() < total {
        return;
    }
    let full_nw = norm_w.len() >= total;
    let shared_nw = !full_nw && norm_w.len() >= head_dim;
    let inv_hd = 1.0f32 / (head_dim as f32);
    for h in 0..n_heads {
        let base = h * head_dim;
        let oh = &mut delta_out[base..base + head_dim];
        let gh = &z_gate[base..base + head_dim];
        if full_nw || shared_nw {
            let mut ss = 0.0f32;
            for &v in oh.iter() {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss * inv_hd + eps).sqrt();
            let nw = if full_nw {
                &norm_w[base..base + head_dim]
            } else {
                &norm_w[..head_dim]
            };
            for j in 0..head_dim {
                oh[j] = oh[j] * inv * nw[j] * sigmoid(gh[j]);
            }
        } else {
            for j in 0..head_dim {
                oh[j] *= sigmoid(gh[j]);
            }
        }
    }
}

/// Apply QSA interleaved output gate in-place: `attn_out[h*hd + i] *= sigmoid(gate[h*hd + i])`.
/// Accepts either raw interleaved `[Q_0, G_0, ..., Q_{H-1}, G_{H-1}]` (`len >= 2 * n_heads * head_dim`)
/// or already-extracted `[G_0, ..., G_{H-1}]` (`len >= n_heads * head_dim`). Zero allocations.
#[inline]
pub fn apply_qsa_interleaved_gate_inplace(
    attn_out: &mut [f32],
    q_gate_interleaved: &[f32],
    n_heads: usize,
    head_dim: usize,
) {
    let total = n_heads.saturating_mul(head_dim);
    if n_heads == 0 || head_dim == 0 || attn_out.len() < total || q_gate_interleaved.len() < total {
        return;
    }
    let interleaved = q_gate_interleaved.len() >= 2 * total;
    for h in 0..n_heads {
        let dst = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        let gate = if interleaved {
            &q_gate_interleaved[h * 2 * head_dim + head_dim..h * 2 * head_dim + 2 * head_dim]
        } else {
            &q_gate_interleaved[h * head_dim..(h + 1) * head_dim]
        };
        for i in 0..head_dim {
            dst[i] *= sigmoid(gate[i]);
        }
    }
}

/// Native `qwen4exp` Multi-Stream Hyper-Connections (`hc_count` streams, low-rank gating bottleneck `hc_low_rank`).
#[derive(Clone, Copy, Debug)]
pub struct Qwen4HyperConnections {
    pub hc_count: usize,
    pub hc_low_rank: usize,
}

impl Qwen4HyperConnections {
    #[inline]
    pub const fn new(hc_count: usize, hc_low_rank: usize) -> Self {
        Self { hc_count, hc_low_rank }
    }

    /// Zero-alloc Hyper-Connections stream mix:
    /// 1. Per-stream RMSNorm: `h_tilde[:, s] = RMSNorm(H[:, s], eps) * norm_w[:, s]`
    /// 2. Low-rank + inject projection: `[lo ; inject] = (1/hc) * down_inject^T * flatten(h_tilde)`
    ///    where `down_inject_w` is row-major `[hc_lr + hc, hc * dim]`
    /// 3. Gate reconstruction: `G = up^T * SiLU(lo)` where `up_w` is row-major `[hc * dim, hc_lr]`
    /// 4. Mixed sublayer input: `out_x[i] = (1/hc) * sum_s h_tilde[s*dim + i] * sigmoid(G[s*dim + i])`
    #[allow(clippy::too_many_arguments)]
    pub fn hc_mix_into(
        h_streams: &[f32],
        norm_w: &[f32],
        down_inject_w: &[f32],
        up_w: &[f32],
        dim: usize,
        hc: usize,
        hc_lr: usize,
        eps: f32,
        scratch_norm: &mut [f32],
        scratch_lo: &mut [f32],
        out_inject: &mut [f32],
        out_x: &mut [f32],
    ) {
        let flat_len = hc.saturating_mul(dim);
        let di_rows = hc_lr.saturating_add(hc);
        if dim == 0
            || hc == 0
            || hc_lr == 0
            || h_streams.len() < flat_len
            || norm_w.len() < dim
            || down_inject_w.len() < di_rows.saturating_mul(flat_len)
            || up_w.len() < flat_len.saturating_mul(hc_lr)
            || scratch_norm.len() < flat_len
            || scratch_lo.len() < hc_lr
            || out_inject.len() < hc
            || out_x.len() < dim
        {
            return;
        }
        let inv_dim = 1.0f32 / (dim as f32);
        let inv_hc = 1.0f32 / (hc as f32);
        let per_stream_nw = norm_w.len() >= flat_len;

        // 1. Per-stream RMSNorm
        for s in 0..hc {
            let base = s * dim;
            let src = &h_streams[base..base + dim];
            let nw = if per_stream_nw {
                &norm_w[base..base + dim]
            } else {
                &norm_w[..dim]
            };
            let dst = &mut scratch_norm[base..base + dim];
            let mut ss = 0.0f32;
            for &v in src {
                ss += v * v;
            }
            let inv = 1.0f32 / (ss * inv_dim + eps).sqrt();
            for i in 0..dim {
                dst[i] = src[i] * inv * nw[i];
            }
        }

        // 2. [lo ; inject] = (1/hc) * down_inject^T * flatten(h_tilde)
        let h_tilde = &scratch_norm[..flat_len];
        for r in 0..hc_lr {
            let row = &down_inject_w[r * flat_len..(r + 1) * flat_len];
            scratch_lo[r] = silu(simd::dot_f32(row, h_tilde) * inv_hc);
        }
        for s in 0..hc {
            let row = &down_inject_w[(hc_lr + s) * flat_len..(hc_lr + s + 1) * flat_len];
            out_inject[s] = simd::dot_f32(row, h_tilde) * inv_hc;
        }

        // 3 & 4. Fused G = up^T * SiLU(lo) and out_x[i] = (1/hc) * sum_s h_tilde[s*dim + i] * sigmoid(G[s*dim + i])
        out_x[..dim].fill(0.0);
        let lo_act = &scratch_lo[..hc_lr];
        for s in 0..hc {
            let base = s * dim;
            for i in 0..dim {
                let idx = base + i;
                let row = &up_w[idx * hc_lr..(idx + 1) * hc_lr];
                let mut g = 0.0f32;
                for k in 0..hc_lr {
                    g += row[k] * lo_act[k];
                }
                out_x[i] += h_tilde[idx] * sigmoid(g);
            }
        }
        for v in &mut out_x[..dim] {
            *v *= inv_hc;
        }
    }

    /// Zero-alloc Hyper-Connections stream combine:
    /// `H[s*dim + i] += sublayer_y[i] * (2.0 * sigmoid(inject[s]))` (exact 2.0 scale centered at 1.0 when `inject == 0`).
    #[inline]
    pub fn hc_combine_inplace(
        h_streams: &mut [f32],
        sublayer_y: &[f32],
        inject: &[f32],
        dim: usize,
        hc: usize,
    ) {
        if dim == 0
            || hc == 0
            || h_streams.len() < hc.saturating_mul(dim)
            || sublayer_y.len() < dim
            || inject.len() < hc
        {
            return;
        }
        for s in 0..hc {
            let scale = 2.0f32 * sigmoid(inject[s]);
            let dst = &mut h_streams[s * dim..(s + 1) * dim];
            simd::axpy_f32(dst, &sublayer_y[..dim], scale);
        }
    }
}

/// Zero-alloc `qwen4exp` QSA `kpool = 4` Lightning Indexer with mean-pooled key cache,
/// IMRoPE rotation at first pool token `pos(kpool * p)`, rectified multi-head scoring
/// `S(t, p) = (1/sqrt(key_len)) * sum_{h=0..n_heads} max(0.0, q_h . k_bar_p)`,
/// and fast top-K pool selector reusing caller scratch buffers.
pub struct QsaLightningIndexer {
    pub n_heads: usize,
    pub key_len: usize,
    pub top_k: usize,
    pub kpool: usize,
    pub max_pools: usize,
    /// Mean-pooled (and IMRoPE-rotated at first pool token `pos(kpool * p)`) keys `[max_pools * key_len]`.
    pub pooled_k: Vec<f32>,
    /// Pre-rotation running sum of keys in the current pool `[key_len]`.
    staging_sum: Vec<f32>,
    /// Number of tokens currently accumulated in the active staging pool (`0..kpool`).
    staging_count: usize,
    /// Number of finalized pools in `pooled_k`.
    pub n_pools: usize,
    /// Total tokens pushed.
    pub n_tokens: usize,
}

impl QsaLightningIndexer {
    pub fn new(n_heads: usize, key_len: usize, top_k: usize, max_tokens: usize) -> Self {
        let kpool = 4usize;
        let max_pools = (max_tokens.saturating_add(kpool - 1)) / kpool;
        Self {
            n_heads: n_heads.max(1),
            key_len: key_len.max(1),
            top_k: top_k.max(1),
            kpool,
            max_pools: max_pools.max(1),
            pooled_k: vec![0.0f32; max_pools.max(1) * key_len.max(1)],
            staging_sum: vec![0.0f32; key_len.max(1)],
            staging_count: 0,
            n_pools: 0,
            n_tokens: 0,
        }
    }

    pub fn reset(&mut self) {
        self.staging_sum.fill(0.0);
        self.staging_count = 0;
        self.n_pools = 0;
        self.n_tokens = 0;
    }

    /// Number of pools currently queryable (finalized pools + optional partial tail pool).
    #[inline]
    pub fn active_pools(&self) -> usize {
        self.n_pools + usize::from(self.staging_count > 0 && self.n_pools < self.max_pools)
    }

    /// Push one unrotated indexer key vector `[key_len]`, updating the `kpool = 4` mean-pooled slot
    /// and applying IMRoPE rotation at the first token position of the pool `pos(kpool * p)`. Zero allocations.
    pub fn push_key(
        &mut self,
        k_vec: &[f32],
        cos_table: &[f32],
        sin_table: &[f32],
        rope_dim: usize,
        rope_neox: bool,
    ) {
        let p = self.n_pools;
        if p >= self.max_pools || k_vec.len() < self.key_len {
            return;
        }
        if self.staging_count == 0 {
            self.staging_sum.fill(0.0);
        }
        for i in 0..self.key_len {
            self.staging_sum[i] += k_vec[i];
        }
        self.staging_count += 1;
        self.n_tokens += 1;

        let inv_cnt = 1.0f32 / (self.staging_count as f32);
        let dst = &mut self.pooled_k[p * self.key_len..(p + 1) * self.key_len];
        for i in 0..self.key_len {
            dst[i] = self.staging_sum[i] * inv_cnt;
        }
        let rdim = rope_dim.min(self.key_len);
        let table_half = rope_dim / 2;
        if rdim >= 2 && table_half > 0 {
            let pool_pos = p * self.kpool;
            let row_off = pool_pos * table_half;
            if row_off + table_half <= cos_table.len() && row_off + table_half <= sin_table.len() {
                apply_rope_vec(
                    &mut dst[..rdim],
                    &cos_table[row_off..row_off + table_half],
                    &sin_table[row_off..row_off + table_half],
                    rope_neox,
                );
            }
        }
        if self.staging_count == self.kpool {
            self.n_pools += 1;
            self.staging_count = 0;
        }
    }

    /// Compute rectified Lightning Indexer score for pool `pool_idx`:
    /// `S(t, p) = (1 / sqrt(key_len)) * sum_{h=0..n_heads} max(0.0, q_h . k_bar_p)`.
    #[inline]
    pub fn score_pool(&self, q_heads: &[f32], pool_idx: usize) -> f32 {
        let kl = self.key_len;
        if pool_idx >= self.active_pools() || q_heads.len() < self.n_heads * kl {
            return 0.0;
        }
        let k_bar = &self.pooled_k[pool_idx * kl..(pool_idx + 1) * kl];
        let mut sum = 0.0f32;
        for h in 0..self.n_heads {
            let qh = &q_heads[h * kl..(h + 1) * kl];
            let dot = simd::dot_f32(qh, k_bar);
            if dot > 0.0 {
                sum += dot;
            }
        }
        sum / (kl as f32).sqrt()
    }

    /// Select top-K pools reusing caller scratch buffers (`scratch_scores`, `out_pools`). Zero allocations once sized.
    pub fn select_top_k_pools_into(
        &self,
        q_heads: &[f32],
        scratch_scores: &mut Vec<(usize, f32)>,
        out_pools: &mut Vec<usize>,
    ) -> usize {
        scratch_scores.clear();
        out_pools.clear();
        let np = self.active_pools();
        if np == 0 || q_heads.len() < self.n_heads * self.key_len {
            return 0;
        }
        for p in 0..np {
            scratch_scores.push((p, self.score_pool(q_heads, p)));
        }
        let k = self.top_k.min(np);
        if k < np {
            scratch_scores.select_nth_unstable_by(k, |a, b| {
                b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
            });
            scratch_scores.truncate(k);
        }
        scratch_scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(p, _) in scratch_scores.iter() {
            out_pools.push(p);
        }
        out_pools.len()
    }
}

/// Exact `qwen4exp` 64-bit XOR-multiply n-gram hash table indexer + signed-sqrt PLE gate.
#[derive(Clone, Debug)]
pub struct Qwen4PleNgramHasher {
    pub eos_token_id: u64,
    pub image_token_id: Option<u64>,
    pub multipliers: Vec<Vec<u64>>,
    pub head_offsets: Vec<usize>,
    pub head_vocab_sizes: Vec<usize>,
}

impl Qwen4PleNgramHasher {
    pub fn new(
        eos_token_id: u64,
        image_token_id: Option<u64>,
        multipliers: Vec<Vec<u64>>,
        head_offsets: Vec<usize>,
        head_vocab_sizes: Vec<usize>,
    ) -> Self {
        Self {
            eos_token_id,
            image_token_id,
            multipliers,
            head_offsets,
            head_vocab_sizes,
        }
    }

    /// Exact 64-bit XOR-multiply hash over token suffix `c_{0..n-1}` (zero allocations):
    /// - Clamps tokens appearing before `eos_token_id` (and missing left-padded prefix positions) to `eos_token_id`.
    /// - Replaces `image_token_id` with `0`.
    /// - `mixed = xor_{j=0..n-1} (u64(c_j).wrapping_mul(mult[j]))`
    /// - `row = offset + (mixed % head_vocab)`.
    #[inline]
    pub fn hash_suffix_row(
        tokens: &[usize],
        mult: &[u64],
        offset: usize,
        head_vocab: usize,
        eos_token_id: u64,
        image_token_id: Option<u64>,
    ) -> usize {
        let n = mult.len();
        if n == 0 || head_vocab == 0 {
            return offset;
        }
        let mut mixed = 0u64;
        let mut seen_eos = false;
        let len = tokens.len();
        for back in 0..n {
            let j = n - 1 - back;
            let c_j: u64 = if seen_eos || back >= len {
                seen_eos = true;
                eos_token_id
            } else {
                let raw = tokens[len - 1 - back] as u64;
                if raw == eos_token_id {
                    seen_eos = true;
                    eos_token_id
                } else if image_token_id == Some(raw) {
                    0
                } else {
                    raw
                }
            };
            mixed ^= c_j.wrapping_mul(mult[j]);
        }
        offset + (mixed % (head_vocab as u64)) as usize
    }

    /// Hash all configured PLE n-gram heads for token history `tokens` into `out_rows` (zero alloc).
    pub fn hash_heads_into(&self, tokens: &[usize], out_rows: &mut [usize]) -> usize {
        let n_heads = self
            .multipliers
            .len()
            .min(self.head_offsets.len())
            .min(self.head_vocab_sizes.len())
            .min(out_rows.len());
        for h in 0..n_heads {
            out_rows[h] = Self::hash_suffix_row(
                tokens,
                &self.multipliers[h],
                self.head_offsets[h],
                self.head_vocab_sizes[h],
                self.eos_token_id,
                self.image_token_id,
            );
        }
        n_heads
    }

    /// Exact `qwen4exp` signed-sqrt PLE gate across `hc` streams:
    /// `u_s = (k_s . q_s) / sqrt(dim)`,
    /// `g_s = sigmoid(u_s.signum() * u_s.abs().max(1e-6).sqrt())`,
    /// `out_gated[s] = v_ple * g_s`. Zero allocations.
    pub fn ple_signed_sqrt_gate(
        k_ple: &[f32],
        q_ple: &[f32],
        v_ple: &[f32],
        dim: usize,
        hc: usize,
        out_gated: &mut [f32],
    ) {
        let total = hc.saturating_mul(dim);
        if dim == 0
            || hc == 0
            || k_ple.len() < dim
            || q_ple.len() < dim
            || v_ple.len() < dim
            || out_gated.len() < total
        {
            return;
        }
        let inv_sqrt_d = 1.0f32 / (dim as f32).sqrt();
        let k_per_s = k_ple.len() >= total;
        let q_per_s = q_ple.len() >= total;
        let v_per_s = v_ple.len() >= total;
        for s in 0..hc {
            let base = s * dim;
            let ks = if k_per_s { &k_ple[base..base + dim] } else { &k_ple[..dim] };
            let qs = if q_per_s { &q_ple[base..base + dim] } else { &q_ple[..dim] };
            let vs = if v_per_s { &v_ple[base..base + dim] } else { &v_ple[..dim] };
            let u_s = simd::dot_f32(ks, qs) * inv_sqrt_d;
            let g_s = sigmoid(u_s.signum() * u_s.abs().max(1e-6).sqrt());
            let dst = &mut out_gated[base..base + dim];
            for i in 0..dim {
                dst[i] = vs[i] * g_s;
            }
        }
    }
}

// ============================================================================
// 7. Cross-Layer MoE Routing Oracle (`Q4O3` / `I2O2` INT8 Linear + Zero-Config Online Co-Activation)
// ============================================================================

/// Magic header for Betelgeuse `Q4O3` linear INT8 cross-layer routing predictor binaries (`"Q4O3"` LE).
pub const Q4O3_MAGIC: u32 = 0x334F_3451;
/// Magic header for Betelgeuse `I2O2` linear INT8 cross-layer routing predictor binaries (`"I2O2"` LE).
pub const I2O2_MAGIC: u32 = 0x324F_3249;
/// Fixed top-4 next-expert slots per `(layer, top1_expert)` in the zero-config online co-activation table.
pub const ORACLE_SLOTS: usize = 4;

#[derive(Clone)]
pub struct Q4O3LayerPredictor {
    pub src_layer: usize,
    pub dst_layer: usize,
    pub n_experts: usize,
    pub in_dim: usize,
    pub weight_scale: f32,
    pub biases: Vec<f32>,
    pub weights_i8: Vec<i8>,
    /// Precomputed `zp_i64[e] = 128 * sum_j w_i8[e, j]` in `i64` (zero `i32` overflow for large `in_dim`).
    pub zp_i64: Vec<i64>,
}

/// Cross-Layer MoE Routing Oracle combining:
/// 1. Optional offline Betelgeuse `Q4O3` / `I2O2` linear INT8 predictors (`lin_vnni` max-over-tokens with precomputed `zp_i32`), AND
/// 2. Zero-Config Online Cross-Layer Co-Activation Oracle (`[layers][experts][4]` fixed table updated via EMA `0.75 * old + 0.25 * 1.0`).
#[derive(Clone)]
pub struct CrossLayerRoutingOracle {
    pub n_layers: usize,
    pub n_experts: usize,
    pub lead_k: usize,
    /// Fixed zero-alloc table `[n_layers * n_experts][4]` of `(next_eid, ema_score)`.
    table: Vec<[(u16, f32); ORACLE_SLOTS]>,
    /// Optional per-source-layer `Q4O3` / `I2O2` INT8 linear predictors.
    q4o3_layers: Vec<Option<Q4O3LayerPredictor>>,
}

impl CrossLayerRoutingOracle {
    /// Create a zero-config online cross-layer co-activation oracle for any MoE model.
    pub fn new(n_layers: usize, n_experts: usize, lead_k: usize) -> Self {
        let nl = n_layers.max(1);
        let ne = n_experts.max(1);
        let lk = lead_k.max(1);
        let total = nl.saturating_mul(ne);
        Self {
            n_layers: nl,
            n_experts: ne,
            lead_k: lk,
            table: vec![[(u16::MAX, 0.0f32); ORACLE_SLOTS]; total],
            q4o3_layers: vec![None; nl],
        }
    }

    pub fn reset_online(&mut self) {
        self.table.fill([(u16::MAX, 0.0f32); ORACLE_SLOTS]);
    }

    #[inline]
    pub fn has_q4o3(&self) -> bool {
        self.q4o3_layers.iter().any(|l| l.is_some())
    }

    #[inline]
    pub fn q4o3_layer(&self, src_layer: usize) -> Option<&Q4O3LayerPredictor> {
        self.q4o3_layers.get(src_layer).and_then(|o| o.as_ref())
    }

    /// Parse a Betelgeuse `Q4O3` (`0x334F3451`) or `I2O2` (`0x324F3249`) linear INT8 predictor binary.
    ///
    /// Binary layout (little-endian):
    /// - Header (24 bytes): `magic: u32`, `version: u32`, `n_layers: u32`, `n_experts: u32`, `in_dim: u32`, `lead_k: u32`
    /// - `n_entries: u32` followed by `n_entries` layer records:
    ///   - `src_layer: u32`, `dst_layer: u32`, `weight_scale: f32`
    ///   - `biases: [f32; n_experts]`
    ///   - `weights_i8: [i8; n_experts * in_dim]`
    pub fn from_q4o3_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 {
            return Err("Q4O3/I2O2 buffer too short for header".to_string());
        }
        let rd_u32 = |off: usize| -> Result<u32, String> {
            let s = bytes
                .get(off..off + 4)
                .ok_or_else(|| "Q4O3/I2O2 unexpected EOF reading u32".to_string())?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let rd_f32 = |off: usize| -> Result<f32, String> {
            let s = bytes
                .get(off..off + 4)
                .ok_or_else(|| "Q4O3/I2O2 unexpected EOF reading f32".to_string())?;
            Ok(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        };
        let magic = rd_u32(0)?;
        if magic != Q4O3_MAGIC && magic != I2O2_MAGIC {
            return Err(format!("invalid Q4O3/I2O2 magic 0x{:08X}", magic));
        }
        let version = rd_u32(4)?;
        if version == 0 || version > 4 {
            return Err(format!("unsupported Q4O3/I2O2 version {}", version));
        }
        let n_layers = rd_u32(8)? as usize;
        let n_experts = rd_u32(12)? as usize;
        let in_dim = rd_u32(16)? as usize;
        let lead_k = (rd_u32(20)? as usize).max(1);
        let n_entries = rd_u32(24)? as usize;
        if n_layers == 0
            || n_experts == 0
            || in_dim == 0
            || n_layers > 4096
            || n_experts > 65535
            || in_dim > 65536
            || n_entries > n_layers.saturating_mul(2)
            || n_layers.checked_mul(n_experts).map_or(true, |p| p > 1_048_576)
        {
            return Err("invalid Q4O3/I2O2 dimensions".to_string());
        }

        let w_len = n_experts
            .checked_mul(in_dim)
            .ok_or_else(|| "Q4O3/I2O2 weight size overflow".to_string())?;
        let bias_bytes = n_experts
            .checked_mul(4)
            .ok_or_else(|| "Q4O3/I2O2 bias size overflow".to_string())?;
        let entry_bytes = 12usize
            .checked_add(bias_bytes)
            .and_then(|v| v.checked_add(w_len))
            .ok_or_else(|| "Q4O3/I2O2 entry size overflow".to_string())?;
        let total_entries_bytes = n_entries
            .checked_mul(entry_bytes)
            .ok_or_else(|| "Q4O3/I2O2 total entry size overflow".to_string())?;
        let need = 28usize
            .checked_add(total_entries_bytes)
            .ok_or_else(|| "Q4O3/I2O2 total size overflow".to_string())?;
        if bytes.len() < need {
            return Err(format!(
                "Q4O3/I2O2 truncated payload: need {} bytes, got {}",
                need,
                bytes.len()
            ));
        }

        let mut oracle = Self::new(n_layers, n_experts, lead_k);
        let mut pos = 28usize;
        for _ in 0..n_entries {
            let p4 = pos.checked_add(4).ok_or_else(|| "Q4O3/I2O2 offset overflow".to_string())?;
            let p8 = pos.checked_add(8).ok_or_else(|| "Q4O3/I2O2 offset overflow".to_string())?;
            let src_layer = rd_u32(pos)? as usize;
            let dst_layer = rd_u32(p4)? as usize;
            let weight_scale = rd_f32(p8)?;
            if !weight_scale.is_finite() {
                return Err("Q4O3/I2O2 non-finite weight_scale".to_string());
            }
            pos = pos.checked_add(12).ok_or_else(|| "Q4O3/I2O2 offset overflow".to_string())?;
            let mut biases = Vec::with_capacity(n_experts);
            for _ in 0..n_experts {
                let b = rd_f32(pos)?;
                if !b.is_finite() {
                    return Err("Q4O3/I2O2 non-finite bias".to_string());
                }
                biases.push(b);
                pos = pos.checked_add(4).ok_or_else(|| "Q4O3/I2O2 offset overflow".to_string())?;
            }
            let w_end = pos.checked_add(w_len).ok_or_else(|| "Q4O3/I2O2 offset overflow".to_string())?;
            let w_bytes = bytes
                .get(pos..w_end)
                .ok_or_else(|| "Q4O3/I2O2 truncated weights".to_string())?;
            pos = w_end;
            let mut weights_i8 = Vec::with_capacity(w_len);
            let mut zp_i64 = Vec::with_capacity(n_experts);
            for e in 0..n_experts {
                let mut sum_w = 0i64;
                let row_b = &w_bytes[e * in_dim..(e + 1) * in_dim];
                for &b in row_b {
                    let wi = b as i8;
                    weights_i8.push(wi);
                    sum_w += wi as i64;
                }
                zp_i64.push(128i64 * sum_w);
            }
            if src_layer < oracle.n_layers {
                oracle.q4o3_layers[src_layer] = Some(Q4O3LayerPredictor {
                    src_layer,
                    dst_layer,
                    n_experts,
                    in_dim,
                    weight_scale,
                    biases,
                    weights_i8,
                    zp_i64,
                });
            }
        }
        Ok(oracle)
    }

    /// Serialize an oracle's `Q4O3` predictor records to bytes (useful for offline export and unit tests).
    pub fn encode_q4o3_bytes(
        n_layers: usize,
        n_experts: usize,
        in_dim: usize,
        lead_k: usize,
        entries: &[(usize, usize, f32, &[f32], &[i8])],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&Q4O3_MAGIC.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(n_layers as u32).to_le_bytes());
        out.extend_from_slice(&(n_experts as u32).to_le_bytes());
        out.extend_from_slice(&(in_dim as u32).to_le_bytes());
        out.extend_from_slice(&(lead_k.max(1) as u32).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        for &(src_l, dst_l, scale, biases, weights) in entries {
            out.extend_from_slice(&(src_l as u32).to_le_bytes());
            out.extend_from_slice(&(dst_l as u32).to_le_bytes());
            out.extend_from_slice(&scale.to_le_bytes());
            for &b in biases {
                out.extend_from_slice(&b.to_le_bytes());
            }
            for &w in weights {
                out.push(w as u8);
            }
        }
        out
    }

    /// Evaluate `Q4O3` / `I2O2` linear INT8 predictor (`lin_vnni` max-over-tokens with precomputed `zp_i32 = 128 * sum(w_i8)`).
    /// Zero heap allocations once `scratch_u8` has capacity >= `in_dim`.
    pub fn predict_q4o3_lin_vnni_into(
        &self,
        src_layer: usize,
        x_tokens: &[f32],
        n_tok: usize,
        scratch_u8: &mut Vec<u8>,
        out_scores: &mut [f32],
    ) -> bool {
        let Some(Some(pred)) = self.q4o3_layers.get(src_layer) else {
            return false;
        };
        let d = pred.in_dim;
        let ne = pred.n_experts;
        let Some(need_x) = n_tok.checked_mul(d) else {
            return false;
        };
        let Some(need_w) = ne.checked_mul(d) else {
            return false;
        };
        if n_tok == 0
            || d == 0
            || ne == 0
            || x_tokens.len() < need_x
            || out_scores.len() < ne
            || pred.weights_i8.len() < need_w
            || pred.biases.len() < ne
            || pred.zp_i64.len() < ne
        {
            return false;
        }
        if scratch_u8.len() < d {
            scratch_u8.resize(d, 128);
        }
        out_scores[..ne].fill(f32::NEG_INFINITY);
        for t in 0..n_tok {
            let xt = &x_tokens[t * d..(t + 1) * d];
            let mut amax = 0.0f32;
            for &v in xt {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let act_scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
            let inv_scale = if amax > 1e-12 { 127.0 / amax } else { 0.0 };
            let xu = &mut scratch_u8[..d];
            for j in 0..d {
                let qi = (xt[j] * inv_scale).round().clamp(-127.0, 127.0) as i32;
                xu[j] = (qi + 128) as u8;
            }
            let comb_scale = act_scale * pred.weight_scale;
            for e in 0..ne {
                let w_row = &pred.weights_i8[e * d..(e + 1) * d];
                let mut acc = 0i64;
                for j in 0..d {
                    acc += (xu[j] as i64) * (w_row[j] as i64);
                }
                acc -= pred.zp_i64[e];
                let score = (acc as f32) * comb_scale + pred.biases[e];
                if score > out_scores[e] {
                    out_scores[e] = score;
                }
            }
        }
        true
    }

    /// Record an observed cross-layer expert transition from `(layer, top1_prev)` -> `active_eids`
    /// at `layer + lead_k`, updating the fixed 4-slot table via exact EMA (`0.75 * old + 0.25 * 1.0`). Zero allocations.
    pub fn observe_route(&mut self, layer: usize, top1_prev: usize, active_eids: &[usize]) {
        if layer >= self.n_layers || top1_prev >= self.n_experts || active_eids.is_empty() {
            return;
        }
        let row = &mut self.table[layer * self.n_experts + top1_prev];
        // 1. Decay all occupied slots by 0.75
        for slot in row.iter_mut() {
            if slot.0 != u16::MAX {
                slot.1 *= 0.75;
            }
        }
        // 2. Boost existing matching slots by +0.25 (so new = 0.75 * old + 0.25 * 1.0)
        let mut updated = [false; ORACLE_SLOTS];
        for &eid in active_eids {
            if eid >= self.n_experts || eid > (u16::MAX as usize - 1) {
                continue;
            }
            let eid16 = eid as u16;
            for si in 0..ORACLE_SLOTS {
                if row[si].0 == eid16 && !updated[si] {
                    row[si].1 += 0.25;
                    updated[si] = true;
                    break;
                }
            }
        }
        // 3. Insert newly observed active experts into empty slots or lowest non-updated slot
        for &eid in active_eids {
            if eid >= self.n_experts || eid > (u16::MAX as usize - 1) {
                continue;
            }
            let eid16 = eid as u16;
            if row.iter().any(|s| s.0 == eid16) {
                continue;
            }
            let mut target = None;
            for si in 0..ORACLE_SLOTS {
                if row[si].0 == u16::MAX {
                    target = Some(si);
                    break;
                }
            }
            if target.is_none() {
                let mut min_s = f32::INFINITY;
                let mut min_i = None;
                for si in 0..ORACLE_SLOTS {
                    if !updated[si] && row[si].1 < min_s {
                        min_s = row[si].1;
                        min_i = Some(si);
                    }
                }
                if let Some(mi) = min_i {
                    if min_s <= 0.25 {
                        target = Some(mi);
                    }
                }
            }
            if let Some(ti) = target {
                row[ti] = (eid16, 0.25);
                updated[ti] = true;
            }
        }
        // 4. Inline descending sort of the 4 fixed slots (zero alloc)
        for i in 1..ORACLE_SLOTS {
            let cur = row[i];
            let mut j = i;
            while j > 0 && (row[j - 1].0 == u16::MAX || (cur.0 != u16::MAX && cur.1 > row[j - 1].1)) {
                row[j] = row[j - 1];
                j -= 1;
            }
            row[j] = cur;
        }
    }

    /// Predict next-layer (`src_layer + lead_k`) experts to prefetch and eviction-protection bonuses
    /// for `ExpertCacheState::set_evict_bonus`. Zero heap allocation (reuses `out_eids` & `out_bonuses`).
    pub fn predict_prefetch_into(
        &self,
        src_layer: usize,
        top1_eid: usize,
        resident_mask: &[bool],
        tau: f32,
        max_k: usize,
        out_eids: &mut Vec<usize>,
        out_bonuses: &mut [f32],
    ) {
        out_eids.clear();
        out_bonuses.fill(0.0);
        if src_layer >= self.n_layers || top1_eid >= self.n_experts {
            return;
        }
        let row = &self.table[src_layer * self.n_experts + top1_eid];
        for &(next_eid, score) in row.iter() {
            if next_eid == u16::MAX || score < tau {
                continue;
            }
            let eid = next_eid as usize;
            if eid < out_bonuses.len() {
                out_bonuses[eid] = score * 8.0;
            }
            let is_res = resident_mask.get(eid).copied().unwrap_or(false);
            if !is_res && out_eids.len() < max_k {
                out_eids.push(eid);
            }
        }
    }
}

/// Unified per-layer recurrent state container stored inside `NativeSession`.
#[derive(Clone)]
pub enum HybridLayerState {
    None,
    Mamba2(Mamba2State),
    DeltaNet(DeltaNetState),
    ShortConv(ShortConvState),
}

impl HybridLayerState {
    pub fn reset(&mut self) {
        match self {
            HybridLayerState::None => {}
            HybridLayerState::Mamba2(s) => s.reset(),
            HybridLayerState::DeltaNet(s) => s.reset(),
            HybridLayerState::ShortConv(s) => s.reset(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_qmat_f32(rows: usize, cols: usize, vals: &[f32], buf: &mut Vec<u8>) -> QMat {
        let off = buf.len();
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        QMat {
            dtype: 0,
            rows,
            cols,
            off,
            nbytes: rows * cols * 4,
            shard: 0,
            hadamard_folded: false,
        }
    }

    #[test]
    fn hybrid_mamba2_deltanet_shortconv_mla_and_ple_finite_and_stateful() {
        let d = 8usize;
        let mut buf = Vec::<u8>::new();
        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.25).sin()).collect();

        // 1. Mamba-2
        let d_inner = 8;
        let d_state = 4;
        let n_heads = 2;
        let n_groups = 1;
        let d_conv = 3;
        let conv_dim = d_inner + 2 * n_groups * d_state;
        let proj_rows = d_inner + conv_dim + n_heads;
        let ssm_in = mk_qmat_f32(proj_rows, d, &(0..proj_rows * d).map(|i| ((i as f32) * 0.1).sin() * 0.2).collect::<Vec<_>>(), &mut buf);
        let ssm_out = mk_qmat_f32(d, d_inner, &(0..d * d_inner).map(|i| ((i as f32) * 0.13).cos() * 0.2).collect::<Vec<_>>(), &mut buf);
        let m2 = Mamba2Layer {
            ssm_in,
            ssm_in_b: None,
            ssm_conv1d: vec![0.25; conv_dim * d_conv],
            ssm_conv1d_b: None,
            ssm_a: vec![-0.5; n_heads],
            ssm_d: vec![1.0; n_heads],
            ssm_dt_b: vec![0.1; n_heads],
            ssm_norm: Some(vec![1.0; d_inner]),
            ssm_out,
            ssm_out_b: None,
            d_inner,
            d_state,
            d_conv,
            n_heads,
            n_groups,
            head_dim: d_inner / n_heads,
            eps: 1e-5,
        };
        let mut m2_st = Mamba2State::new(&m2);
        let mut y1 = vec![0.0f32; d];
        let mut y2 = vec![0.0f32; d];
        m2.step(ShardData::Single(&buf), None, None, &x, &mut m2_st, &mut y1);
        m2.step(ShardData::Single(&buf), None, None, &x, &mut m2_st, &mut y2);
        assert!(y1.iter().all(|v| v.is_finite()));
        assert!(y1.iter().zip(y2.iter()).any(|(a, b)| (a - b).abs() > 1e-6), "Mamba-2 state must evolve across steps");

        // 2. Gated DeltaNet
        let n_qk = 2;
        let n_v = 2;
        let dk = 4;
        let dv = 4;
        let dn_conv = 2 * n_qk * dk + n_v * dv;
        let wqkv = mk_qmat_f32(dn_conv, d, &(0..dn_conv * d).map(|i| ((i as f32) * 0.09).sin() * 0.2).collect::<Vec<_>>(), &mut buf);
        let wgate = mk_qmat_f32(n_v * dv, d, &(0..n_v * dv * d).map(|i| ((i as f32) * 0.11).cos() * 0.2).collect::<Vec<_>>(), &mut buf);
        let w_alpha = mk_qmat_f32(n_v, d, &vec![0.1; n_v * d], &mut buf);
        let w_beta = mk_qmat_f32(n_v, d, &vec![0.2; n_v * d], &mut buf);
        let dn_out = mk_qmat_f32(d, n_v * dv, &(0..d * n_v * dv).map(|i| ((i as f32) * 0.17).sin() * 0.2).collect::<Vec<_>>(), &mut buf);
        let dn = GatedDeltaNetLayer {
            wqkv,
            wgate: Some(wgate),
            w_alpha,
            w_beta,
            ssm_conv1d: vec![0.25; dn_conv * 3],
            ssm_conv1d_b: None,
            ssm_a: vec![-0.4; n_v],
            ssm_dt_b: vec![0.05; n_v],
            ssm_norm: Some(vec![1.0; dv]),
            ssm_out: dn_out,
            n_qk_heads: n_qk,
            n_v_heads: n_v,
            head_k_dim: dk,
            head_v_dim: dv,
            d_conv: 3,
            eps: 1e-5,
            use_sigmoid_gate: false,
        };
        let mut dn_st = DeltaNetState::new(&dn);
        dn.step(ShardData::Single(&buf), None, None, &x, None, &mut dn_st, &mut y1);
        dn.step(ShardData::Single(&buf), None, None, &x, None, &mut dn_st, &mut y2);
        assert!(y2.iter().all(|v| v.is_finite()));
        assert!(y1.iter().zip(y2.iter()).any(|(a, b)| (a - b).abs() > 1e-6), "DeltaNet state must evolve");

        // 3. ShortConv
        let sc_in = mk_qmat_f32(3 * d, d, &(0..3 * d * d).map(|i| ((i as f32) * 0.12).sin() * 0.25).collect::<Vec<_>>(), &mut buf);
        let sc_out = mk_qmat_f32(d, d, &(0..d * d).map(|i| ((i as f32) * 0.15).cos() * 0.25).collect::<Vec<_>>(), &mut buf);
        let sc = ShortConvLayer {
            in_proj: sc_in,
            conv_w: vec![0.3; d * 3],
            conv_b: None,
            out_proj: sc_out,
            dim: d,
            l_cache: 3,
        };
        let mut sc_st = ShortConvState::new(&sc);
        sc.step(ShardData::Single(&buf), None, None, &x, &mut sc_st, &mut y1);
        sc.step(ShardData::Single(&buf), None, None, &x, &mut sc_st, &mut y2);
        assert!(y2.iter().all(|v| v.is_finite()));
        assert!(y1.iter().zip(y2.iter()).any(|(a, b)| (a - b).abs() > 1e-6), "ShortConv state must evolve");

        // 4. MLA
        let mla = MlaAttnLayer {
            wq_a: Some(mk_qmat_f32(4, d, &vec![0.1; 4 * d], &mut buf)),
            q_a_norm: Some(vec![1.0; 4]),
            wq_b: mk_qmat_f32(2 * 6, 4, &vec![0.15; 12 * 4], &mut buf),
            wkv_a: mk_qmat_f32(4 + 2, d, &vec![0.12; 6 * d], &mut buf),
            kv_a_norm: Some(vec![1.0; 4]),
            wkv_b: Some(mk_qmat_f32(2 * (4 + 4), 4, &vec![0.1; 16 * 4], &mut buf)),
            wk_b: None,
            wk_b_transposed: false,
            wv_b: None,
            wo: mk_qmat_f32(d, 8, &vec![0.1; d * 8], &mut buf),
            heads: 2,
            qk_nope_dim: 4,
            qk_rope_dim: 2,
            v_head_dim: 4,
            kv_lora_rank: 4,
            eps: 1e-5,
        };
        let mut q = vec![0.0f32; 12];
        let mut k = vec![0.0f32; 12];
        let mut v = vec![0.0f32; 8];
        mla.project_qkv(ShardData::Single(&buf), None, &x, &[1.0], &[0.0], true, &mut q, &mut k, &mut v);
        assert!(q.iter().all(|z| z.is_finite()) && k.iter().all(|z| z.is_finite()) && v.iter().all(|z| z.is_finite()));

        // 5. FWHT orthogonality + `explicit-post` (`W_f = W*H*D`, `(W_f) * (D*H*x) == W*x`) check
        let mut wv = vec![1.0f32, 2.0, 3.0, 4.0, -1.0, 0.5, 2.5, -3.0];
        let orig = wv.clone();
        fwht_pow2_inplace(&mut wv);
        fwht_pow2_inplace(&mut wv);
        for (a, b) in orig.iter().zip(wv.iter()) {
            assert!((a - b / 8.0).abs() < 1e-5);
        }
        let signs = vec![1.0f32, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0];
        let mut wf_row = orig.clone();
        fwht_pow2_inplace(&mut wf_row);
        for (z, &s) in wf_row.iter_mut().zip(signs.iter()) {
            *z = (*z / 8.0f32.sqrt()) * s;
        }
        let hc_post = HadamardConfig {
            version: 2,
            block_size: 8,
            signs_by_width: vec![(8, signs)],
            inverse_emb: false,
            gdn_v_grouped: false,
            signs_after: true,
            identity_signs: false,
            tied_output: true,
        };
        let mut x_rot = Vec::new();
        assert!(hc_post.apply_if_matching(&x, &mut x_rot));
        let dot_ref: f32 = orig.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let dot_post: f32 = wf_row.iter().zip(x_rot.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_ref - dot_post).abs() < 1e-5, "explicit-post dot mismatch: {} vs {}", dot_ref, dot_post);
        let mut x_tied = Vec::new();
        assert!(hc_post.is_v2() && hc_post.apply_tied_output_if_needed(&x, &mut x_tied));
        assert_eq!(x_tied, x_rot);
    }

    #[test]
    fn qwen4_hyper_connections_mix_and_combine_identity() {
        let dim = 8usize;
        let hc = 4usize;
        let hc_lr = 3usize;
        let h_streams: Vec<f32> = (0..hc * dim).map(|i| ((i as f32) * 0.31).sin()).collect();
        let norm_w = vec![1.0f32; hc * dim];
        let down_inject_w: Vec<f32> = (0..(hc_lr + hc) * hc * dim)
            .map(|i| (((i * 19) % 29) as f32 - 14.0) * 0.02)
            .collect();
        let up_w: Vec<f32> = (0..hc * dim * hc_lr)
            .map(|i| (((i * 13) % 23) as f32 - 11.0) * 0.03)
            .collect();
        let mut scratch_norm = vec![0.0f32; hc * dim];
        let mut scratch_lo = vec![0.0f32; hc_lr];
        let mut out_inject = vec![0.0f32; hc];
        let mut out_x = vec![0.0f32; dim];

        Qwen4HyperConnections::hc_mix_into(
            &h_streams,
            &norm_w,
            &down_inject_w,
            &up_w,
            dim,
            hc,
            hc_lr,
            1e-6,
            &mut scratch_norm,
            &mut scratch_lo,
            &mut out_inject,
            &mut out_x,
        );
        assert!(out_x.iter().all(|v| v.is_finite()));
        assert!(out_inject.iter().all(|v| v.is_finite()));
        assert!(out_x.iter().any(|v| v.abs() > 1e-5));

        // Exact 2.0 * sigmoid(0.0) == 1.0 identity check on hc_combine_inplace
        let mut h_id = h_streams.clone();
        let sub_y = vec![0.5f32; dim];
        let zero_inject = vec![0.0f32; hc];
        Qwen4HyperConnections::hc_combine_inplace(&mut h_id, &sub_y, &zero_inject, dim, hc);
        for s in 0..hc {
            for i in 0..dim {
                let got = h_id[s * dim + i];
                let want = h_streams[s * dim + i] + sub_y[i];
                assert!((got - want).abs() < 1e-6, "2*sigmoid(0) identity failed: {} vs {}", got, want);
            }
        }
    }

    #[test]
    fn qsa_lightning_indexer_kpool4_and_top_k_needle_retrieval() {
        let n_heads = 2usize;
        let key_len = 8usize;
        let top_k = 2usize;
        let mut idx = QsaLightningIndexer::new(n_heads, key_len, top_k, 32);

        // Build trivial identity cos/sin table (cos=1, sin=0) so pooled mean is easy to verify
        let max_tok = 32usize;
        let half = key_len / 2;
        let cos_tab = vec![1.0f32; max_tok * half];
        let sin_tab = vec![0.0f32; max_tok * half];

        // Push 6 full pools (24 tokens); pool 4 (tokens 16..20) contains the strong needle direction
        for t in 0..24usize {
            let mut k = vec![0.05f32; key_len];
            if (16..20).contains(&t) {
                k[0] = 4.0;
                k[1] = 2.0;
            } else if (4..8).contains(&t) {
                k[0] = 1.5;
            }
            idx.push_key(&k, &cos_tab, &sin_tab, key_len, true);
        }
        assert_eq!(idx.n_pools, 6);
        assert_eq!(idx.active_pools(), 6);
        assert!((idx.pooled_k[4 * key_len] - 4.0).abs() < 1e-5);

        let mut q = vec![0.0f32; n_heads * key_len];
        q[0] = 1.0;
        q[1] = 0.5;
        q[key_len] = 1.0;

        let mut scratch_scores = Vec::with_capacity(16);
        let mut out_pools = Vec::with_capacity(top_k);
        let n_sel = idx.select_top_k_pools_into(&q, &mut scratch_scores, &mut out_pools);
        assert_eq!(n_sel, 2);
        assert_eq!(out_pools[0], 4, "needle pool 4 must rank #1, got {:?}", out_pools);
        assert_eq!(out_pools[1], 1, "runner-up pool 1 must rank #2, got {:?}", out_pools);

        // Verify interleaved QSA output gate
        let mut attn_out = vec![2.0f32; 4]; // 2 heads x hd=2
        let q_gate_interleaved = vec![
            99.0, 99.0, 0.0, 10.0, // head 0: Q=[99,99], G=[0, 10]
            88.0, 88.0, -10.0, 0.0, // head 1: Q=[88,88], G=[-10, 0]
        ];
        apply_qsa_interleaved_gate_inplace(&mut attn_out, &q_gate_interleaved, 2, 2);
        assert!((attn_out[0] - 1.0).abs() < 1e-5);
        assert!(attn_out[1] > 1.99);
        assert!(attn_out[2] < 0.001);
        assert!((attn_out[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn qwen4_gdn_sigmoid_vs_silu_and_ple_ngram_eos_clamping() {
        // 1. GDN sigmoid gate must differ from SiLU gate on negative/positive z_gate
        let norm_w = vec![1.0f32; 4];
        let z_gate = vec![-2.0f32, 0.0, 1.0, 2.0];
        let mut out_sig = vec![1.0f32, 1.0, 1.0, 1.0];
        gdn_qwen4_sigmoid_gate_inplace(&mut out_sig, &norm_w, &z_gate, 1, 4, 1e-6);
        // RMS of [1,1,1,1] is 1.0, so output equals sigmoid(z_gate), strictly positive even for z_gate=-2.0!
        assert!(out_sig[0] > 0.11 && out_sig[0] < 0.13, "sigmoid(-2) expected ~0.119, got {}", out_sig[0]);
        assert!((out_sig[1] - 0.5).abs() < 1e-5, "sigmoid(0) must be 0.5 (unlike silu(0)=0.0), got {}", out_sig[1]);
        assert!((out_sig[0] - silu(z_gate[0])).abs() > 0.3);

        // 2. PLE 64-bit XOR-multiply hash EOS clamping & image_token_id -> 0 replacement
        let mult = [0x9E37_79B9_7F4A_7C15u64, 0xBF58_476D_1CE4_E5B9u64, 0x94D0_49BB_1331_11EBu64, 0x517C_C1B7_2722_0A95u64];
        let eos = 2u64;
        let img = Some(999u64);
        let r_a = Qwen4PleNgramHasher::hash_suffix_row(&[12345, 2, 10, 20], &mult, 100, 4096, eos, img);
        let r_b = Qwen4PleNgramHasher::hash_suffix_row(&[67890, 2, 10, 20], &mult, 100, 4096, eos, img);
        let r_c = Qwen4PleNgramHasher::hash_suffix_row(&[2, 2, 10, 20], &mult, 100, 4096, eos, img);
        assert_eq!(r_a, r_b, "tokens before EOS must be clamped to EOS");
        assert_eq!(r_a, r_c, "clamped prefix must match explicit EOS padding");

        let r_img = Qwen4PleNgramHasher::hash_suffix_row(&[10, 999, 20], &mult[..3], 0, 4096, eos, img);
        let r_zero = Qwen4PleNgramHasher::hash_suffix_row(&[10, 0, 20], &mult[..3], 0, 4096, eos, img);
        assert_eq!(r_img, r_zero, "image_token_id must map identically to 0");

        // 3. PLE signed-sqrt gate
        let k_ple = vec![1.0f32, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0];
        let q_ple = vec![2.0f32, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        let v_ple = vec![1.0f32; 4];
        let mut gated = vec![0.0f32; 8];
        Qwen4PleNgramHasher::ple_signed_sqrt_gate(&k_ple, &q_ple, &v_ple, 4, 2, &mut gated);
        // stream 0: u = 8 / 2 = 4 -> sqrt(4) = 2 -> sigmoid(2) ~ 0.8808
        // stream 1: u = -8 / 2 = -4 -> -sqrt(4) = -2 -> sigmoid(-2) ~ 0.1192
        assert!((gated[0] - sigmoid(2.0)).abs() < 1e-5);
        assert!((gated[4] - sigmoid(-2.0)).abs() < 1e-5);
    }

    #[test]
    fn cross_layer_routing_oracle_q4o3_and_online_coactivation() {
        // 1. Q4O3 binary parse + lin_vnni max-over-tokens with precomputed zp_i32
        let biases = [0.0f32, 0.25, -0.5, 0.1];
        // 4 experts x 4 dims: expert 2 strongly aligns with +x, expert 0 aligns with -x
        let weights: [i8; 16] = [
            -64, -64, -64, -64,
            10, -10, 10, -10,
            100, 100, 100, 100,
            0, 0, 0, 0,
        ];
        let blob = CrossLayerRoutingOracle::encode_q4o3_bytes(
            2,
            4,
            4,
            1,
            &[(0, 1, 0.01, &biases, &weights)],
        );
        let mut oracle = CrossLayerRoutingOracle::from_q4o3_bytes(&blob).expect("parse Q4O3");
        assert!(oracle.has_q4o3());
        let l0 = oracle.q4o3_layer(0).expect("layer 0 predictor");
        assert_eq!(l0.zp_i64[0], 128 * (-256));
        assert_eq!(l0.zp_i64[2], 128 * 400);

        let x_toks = [
            0.1f32, 0.1, 0.1, 0.1,
            1.0, 1.0, 1.0, 1.0,
        ];
        let mut scratch_u8 = Vec::with_capacity(4);
        let mut scores = [0.0f32; 4];
        assert!(oracle.predict_q4o3_lin_vnni_into(0, &x_toks, 2, &mut scratch_u8, &mut scores));
        assert!(scores[2] > scores[1] && scores[2] > scores[0], "expert 2 must score highest: {:?}", scores);

        // 2. Zero-config online co-activation EMA & predict_prefetch_into + evict_bonus
        for _ in 0..5 {
            oracle.observe_route(0, 1, &[2, 3]);
        }
        let resident = [true, false, true, false]; // expert 2 is resident, expert 3 is NOT resident
        let mut out_eids = Vec::with_capacity(4);
        let mut out_bonuses = [0.0f32; 4];
        oracle.predict_prefetch_into(0, 1, &resident, 0.35, 2, &mut out_eids, &mut out_bonuses);
        // Expert 3 should be queued for prefetch (non-resident); expert 2 is resident so skipped from prefetch list
        assert_eq!(out_eids, vec![3], "only non-resident predicted expert 3 should be prefetched");
        // Both predicted experts 2 and 3 must receive positive eviction-protection bonuses!
        assert!(out_bonuses[2] > 3.0 && out_bonuses[3] > 3.0, "expected positive bonuses: {:?}", out_bonuses);
        assert_eq!(out_bonuses[0], 0.0);
    }

    #[test]
    fn q4o3_rejects_oom_headers_overflows_and_non_finite_values() {
        // 1. Forged 28-byte header requesting huge n_layers / n_experts / in_dim must fail BEFORE allocating
        let make_hdr = |nl: u32, ne: u32, dim: u32, n_ent: u32| -> Vec<u8> {
            let mut b = Vec::new();
            b.extend_from_slice(&Q4O3_MAGIC.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&nl.to_le_bytes());
            b.extend_from_slice(&ne.to_le_bytes());
            b.extend_from_slice(&dim.to_le_bytes());
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&n_ent.to_le_bytes());
            b
        };
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&make_hdr(5000, 8, 64, 1)).is_err());
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&make_hdr(4, 70_000, 64, 1)).is_err());
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&make_hdr(4, 8, 70_000, 1)).is_err());
        // Valid header caps but truncated payload (claims 1 entry, only 28 bytes total)
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&make_hdr(64, 256, 4096, 1)).is_err());
        // Valid header with n_entries=0 but excessive n_layers * n_experts product
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&make_hdr(4096, 65535, 1, 0)).is_err());

        // 2. Non-finite weight_scale or bias must be rejected
        let bad_scale = CrossLayerRoutingOracle::encode_q4o3_bytes(
            2,
            2,
            4,
            1,
            &[(0, 1, f32::NAN, &[0.0, 0.0], &[1i8; 8])],
        );
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&bad_scale).is_err());
        let bad_bias = CrossLayerRoutingOracle::encode_q4o3_bytes(
            2,
            2,
            4,
            1,
            &[(0, 1, 0.01, &[f32::INFINITY, 0.0], &[1i8; 8])],
        );
        assert!(CrossLayerRoutingOracle::from_q4o3_bytes(&bad_bias).is_err());

        // 3. Overflowing n_tok * d in predict_q4o3_lin_vnni_into returns false cleanly without panic
        let ok_blob = CrossLayerRoutingOracle::encode_q4o3_bytes(
            2,
            2,
            4,
            1,
            &[(0, 1, 0.01, &[0.0, 0.0], &[1i8; 8])],
        );
        let oracle = CrossLayerRoutingOracle::from_q4o3_bytes(&ok_blob).unwrap();
        let mut scratch = Vec::new();
        let mut scores = [0.0f32; 2];
        assert!(!oracle.predict_q4o3_lin_vnni_into(0, &[1.0; 4], usize::MAX, &mut scratch, &mut scores));

        // 4. i64 accumulation handles in_dim = 65_536 with extremal weights (-128) without i32 overflow
        let big_d = 65_536usize;
        let big_w = vec![127i8; big_d];
        let big_blob = CrossLayerRoutingOracle::encode_q4o3_bytes(
            1,
            1,
            big_d,
            1,
            &[(0, 0, 1e-4, &[0.0], &big_w)],
        );
        let big_oracle = CrossLayerRoutingOracle::from_q4o3_bytes(&big_blob).unwrap();
        assert_eq!(big_oracle.q4o3_layer(0).unwrap().zp_i64[0], 128i64 * 127i64 * (big_d as i64));
        let x_big = vec![1.0f32; big_d];
        let mut sc_big = [0.0f32; 1];
        assert!(big_oracle.predict_q4o3_lin_vnni_into(0, &x_big, 1, &mut scratch, &mut sc_big));
        assert!(sc_big[0].is_finite() && sc_big[0] > 0.0);
    }
}
