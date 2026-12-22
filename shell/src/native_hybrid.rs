//! Pure-Rust Next-Gen & Hybrid Architecture Layers (Zero External Crates).
//!
//! Implements exact CPU/SIMD forward passes and persistent recurrent states for:
//! - Mamba-2 SSM (`Nemotron-3.5-Lightning`, `Granite 4/5`)
//! - Gated DeltaNet (`Qwen 3.5`, `Qwen 4`, `Ternary-Bonsai-2.5-27B`)
//! - ShortConv (`LFM2`, `LFM2.5`, `LFM3`)
//! - DeepSeek Multi-Head Latent Attention (`MLA`: `DeepSeek-V2/V3/R1`)
//! - Gemma-4 Per-Layer Embeddings (`PLE`: `Gemma-4-E2B/E4B`, `Nemotron-3.5-Bolt-E4B`)

use crate::cuda_gpu::CudaModelCache;
use crate::native_llm::QMat;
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
fn hybrid_matvec(
    cuda: Option<&CudaModelCache>,
    data: ShardData<'_>,
    mat: &QMat,
    x: &[f32],
    out: &mut [f32],
) {
    if let Some(cc) = cuda {
        if let Some(d_w) = cc.get_key(mat.cache_key()) {
            if cc.rt.matmul_resident(mat.dtype, d_w, &x[..mat.cols], 1, mat.rows, mat.cols, &mut out[..mat.rows]) {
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
/// used by `Ternary-Bonsai-2.5-27B-PTQ1_0` and `Loyal-6GB` (`prism.hadamard.*`, including `explicit-post`!).
#[derive(Clone, Default)]
pub struct HadamardConfig {
    pub block_size: usize,
    pub signs_by_width: Vec<(usize, Vec<f32>)>,
    pub inverse_emb: bool,
    pub gdn_v_grouped: bool,
    /// `explicit-post` (`W_f = W * H * D` -> activation transform `D * (H * x)`): multiply signs AFTER FWHT!
    pub signs_after: bool,
    /// `sign_mode == "identity"`: apply normalized FWHT without sign multiplication.
    pub identity_signs: bool,
}

impl HadamardConfig {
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
        x_norm: &[f32],
        state: &mut Mamba2State,
        out_d: &mut [f32],
    ) {
        let proj_rows = self.ssm_in.rows;
        if state.proj_buf.len() < proj_rows {
            state.proj_buf.resize(proj_rows, 0.0);
        }
        hybrid_matvec(cuda, data, &self.ssm_in, x_norm, &mut state.proj_buf[..proj_rows]);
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

        hybrid_matvec(cuda, data, &self.ssm_out, y_inner, out_d);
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
                }
            }
        }
        if !qkv_gate_done {
            let x_qkv = pick_x(&self.wqkv, x_had_ready, &state.x_had, x_norm);
            hybrid_matvec(cuda, data, &self.wqkv, x_qkv, &mut state.qkv_raw[..conv_dim]);
            if let Some(ref wg) = self.wgate {
                let x_g = pick_x(wg, x_had_ready, &state.x_had, x_norm);
                hybrid_matvec(cuda, data, wg, x_g, &mut state.gate_buf[..wg.rows]);
            }
        }

        let x_a = pick_x(&self.w_alpha, x_had_ready, &state.x_had, x_norm);
        hybrid_matvec(None, data, &self.w_alpha, x_a, &mut state.alpha_raw[..self.w_alpha.rows]);
        let x_b = pick_x(&self.w_beta, x_had_ready, &state.x_had, x_norm);
        hybrid_matvec(None, data, &self.w_beta, x_b, &mut state.beta_raw[..self.w_beta.rows]);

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

        let use_o_had = (self.ssm_out.hadamard_folded || self.ssm_out.dtype == 143)
            && hadamard
                .map(|h| h.apply_gdn_out(&state.o_all[..v_total], nqk, nv, dv, &mut state.o_had))
                .unwrap_or(false);
        let o_in = if use_o_had {
            &state.o_had[..v_total]
        } else {
            &state.o_all[..v_total]
        };
        hybrid_matvec(cuda, data, &self.ssm_out, o_in, out_d);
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
        x_norm: &[f32],
        state: &mut ShortConvState,
        out_d: &mut [f32],
    ) {
        let d = self.dim;
        if state.bcx_buf.len() < self.in_proj.rows {
            state.bcx_buf.resize(self.in_proj.rows, 0.0);
        }
        hybrid_matvec(cuda, data, &self.in_proj, x_norm, &mut state.bcx_buf[..self.in_proj.rows]);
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

        hybrid_matvec(cuda, data, &self.out_proj, &state.y_buf[..d], out_d);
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
            if let Some(ref qn) = self.q_a_norm {
                if qn.len() >= qa.len() {
                    let mut qan = vec![0.0f32; qa.len()];
                    simd::rms_norm_f32(&mut qan, &qa, &qn[..qa.len()], self.eps);
                    qa = qan;
                }
            }
            simd_q8::matvec_quant_q8_into(self.wq_b.dtype, data.slice_mat(&self.wq_b), &qa, self.wq_b.rows, self.wq_b.cols, q_out);
        } else {
            simd_q8::matvec_quant_q8_into(self.wq_b.dtype, data.slice_mat(&self.wq_b), x_norm, self.wq_b.rows, self.wq_b.cols, q_out);
        }

        // 2. KV latent compression: kv_a -> [c_kv (kv_lora_rank), k_pe (qk_rope_dim)]
        let mut kva = vec![0.0f32; self.wkv_a.rows];
        simd_q8::matvec_quant_q8_into(self.wkv_a.dtype, data.slice_mat(&self.wkv_a), x_norm, self.wkv_a.rows, self.wkv_a.cols, &mut kva);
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
            if self.wk_b_transposed {
                let mut row_tmp = vec![0.0f32; self.qk_nope_dim];
                let raw_kb = data.slice_mat(wk_b);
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
                    if self.qk_rope_dim > 0 {
                        dst_k[self.qk_nope_dim..].copy_from_slice(&k_pe);
                    }
                    let dst_v = &mut v_out[hi * self.v_head_dim..(hi + 1) * self.v_head_dim];
                    dst_v.copy_from_slice(&v_all[hi * self.v_head_dim..(hi + 1) * self.v_head_dim]);
                }
            } else {
                let mut k_nope_all = vec![0.0f32; wk_b.rows];
                simd_q8::matvec_quant_q8_into(wk_b.dtype, data.slice_mat(wk_b), &c_kv, wk_b.rows, wk_b.cols, &mut k_nope_all);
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
        m2.step(ShardData::Single(&buf), None, &x, &mut m2_st, &mut y1);
        m2.step(ShardData::Single(&buf), None, &x, &mut m2_st, &mut y2);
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
        };
        let mut dn_st = DeltaNetState::new(&dn);
        dn.step(ShardData::Single(&buf), None, &x, None, &mut dn_st, &mut y1);
        dn.step(ShardData::Single(&buf), None, &x, None, &mut dn_st, &mut y2);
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
        sc.step(ShardData::Single(&buf), None, &x, &mut sc_st, &mut y1);
        sc.step(ShardData::Single(&buf), None, &x, &mut sc_st, &mut y2);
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
        mla.project_qkv(ShardData::Single(&buf), &x, &[1.0], &[0.0], true, &mut q, &mut k, &mut v);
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
            block_size: 8,
            signs_by_width: vec![(8, signs)],
            inverse_emb: false,
            gdn_v_grouped: false,
            signs_after: true,
            identity_signs: false,
        };
        let mut x_rot = Vec::new();
        assert!(hc_post.apply_if_matching(&x, &mut x_rot));
        let dot_ref: f32 = orig.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let dot_post: f32 = wf_row.iter().zip(x_rot.iter()).map(|(a, b)| a * b).sum();
        assert!((dot_ref - dot_post).abs() < 1e-5, "explicit-post dot mismatch: {} vs {}", dot_ref, dot_post);
    }
}
