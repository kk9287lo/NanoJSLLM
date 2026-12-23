//! Clean-Room Pure-Rust Quantized KV Cache (F32 / Q8 / FWHT-Rotated K8V4 + Attention Sink),
//! Zero-Weight Multi-Strategy Speculative Drafter (Dual 3-Gram + 6-Gram 8-Way Lookup + O(1) Cursor
//! + Dinkelbach Cost-Optimal Window Sizing), and Canonical Sampling Chain (Philox4x32 PRNG).

use crate::simd;
use crate::simd_q8;

// ============================================================================
// Quantized KV Cache (F32 | Q8_0 | FWHT-Rotated Hybrid K8V4) + Attention Sink
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvQuant {
    F32,
    Q8,
    K8V4,
    NvFp4,
}

impl KvQuant {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8" | "q8_0" | "f16" => Self::Q8,
            "k8v4" | "q4" | "k8v4_fwht" => Self::K8V4,
            "nvfp4" | "fp4" | "basin4" => Self::NvFp4,
            _ => Self::F32,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::K8V4 => "k8v4",
            Self::NvFp4 => "nvfp4",
        }
    }
}

pub enum KvLayer {
    Empty,
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    Q8 {
        /// Per-token per-kv_head INT8 K (`[ctx * kv_dim]`) and per-head scale (`[ctx * kv_heads]`)
        kq: Vec<i8>,
        ks: Vec<f32>,
        vq: Vec<i8>,
        vs: Vec<f32>,
    },
    K8V4 {
        /// INT8 K + Orthonormal FWHT-Rotated asymmetric 4-bit packed V (`[ctx * kv_dim / 2]`)
        kq: Vec<i8>,
        ks: Vec<f32>,
        vq4: Vec<u8>,
        vs: Vec<f32>,
        vm: Vec<f32>,
        use_fwht: bool,
    },
    NvFp4 {
        /// Packed vLLM/Betelgeuse QSA 4.5-bit NVFP4 K rows (`[ctx * kv_heads * row_bytes]`)
        k4: Vec<u8>,
        /// Packed vLLM/Betelgeuse QSA 4.5-bit NVFP4 V rows (`[ctx * kv_heads * row_bytes]`)
        v4: Vec<u8>,
        row_bytes: usize,
    },
}

pub struct KvCache {
    pub quant: KvQuant,
    pub ctx: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub kv_dim: usize,
    pub layer_dims: Vec<(usize, usize)>,
    pub data: Vec<KvLayer>,
}

impl KvCache {
    #[inline]
    pub fn layer_geom(&self, layer: usize) -> (usize, usize, usize) {
        if layer >= self.data.len() {
            return (0, 0, 0);
        }
        if let Some(&(kvh, hd)) = self.layer_dims.get(layer) {
            if kvh == 0 || hd == 0 {
                return (0, 0, 0);
            }
            return (kvh, hd, kvh * hd);
        }
        (self.kv_heads, self.head_dim, self.kv_dim)
    }

    pub fn new(quant: KvQuant, layers: usize, ctx: usize, kv_heads: usize, head_dim: usize) -> Self {
        let mask = vec![true; layers];
        Self::new_masked(quant, &mask, ctx, kv_heads, head_dim)
    }

    /// Allocate KV storage ONLY for layers where `attn_mask[l] == true` (saves 100% KV RAM on
    /// attention-less FFN/MoE/SSM layers in hybrid architectures like Nemotron-H).
    pub fn new_masked(
        quant: KvQuant,
        attn_mask: &[bool],
        ctx: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Self {
        let dims: Vec<(usize, usize)> = attn_mask
            .iter()
            .map(|&on| if on { (kv_heads, head_dim) } else { (0, 0) })
            .collect();
        Self::new_heterogeneous(quant, &dims, ctx, kv_heads, head_dim)
    }

    /// Lazy allocation slab granularity in tokens: large-context models (`ctx = 16K..1M`) allocate
    /// `<= 512` tokens initially (and `0` CPU tokens for GPU-resident layers) and double geometrically on demand.
    pub const SLAB_TOKENS: usize = 512;

    #[inline]
    pub fn layer_alloc_tokens(&self, layer: usize) -> usize {
        let (kvh, _hd, kvd) = self.layer_geom(layer);
        if kvd == 0 {
            return 0;
        }
        match self.data.get(layer) {
            None | Some(KvLayer::Empty) => 0,
            Some(KvLayer::F32 { k, .. }) => k.len() / kvd,
            Some(KvLayer::Q8 { kq, .. }) => kq.len() / kvd,
            Some(KvLayer::K8V4 { kq, .. }) => kq.len() / kvd,
            Some(KvLayer::NvFp4 { k4, row_bytes, .. }) => {
                let tok_b = kvh * (*row_bytes);
                if tok_b == 0 { 0 } else { k4.len() / tok_b }
            }
        }
    }

    /// Grow `self.data[layer]` geometrically in `SLAB_TOKENS` (`512 -> 1024 -> 2048 -> ... -> ctx`)
    /// so `needed_tokens` (clamped to `self.ctx`) fits with amortized O(1) zero-steady-state overhead.
    #[inline]
    pub fn ensure_layer_cap(&mut self, layer: usize, needed_tokens: usize) {
        let target = needed_tokens.min(self.ctx);
        let cur_cap = self.layer_alloc_tokens(layer);
        if target <= cur_cap {
            return;
        }
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || layer >= self.data.len() {
            return;
        }
        let slab_aligned = ((target + Self::SLAB_TOKENS - 1) / Self::SLAB_TOKENS) * Self::SLAB_TOKENS;
        let doubled = cur_cap.saturating_mul(2).max(Self::SLAB_TOKENS);
        let new_cap = slab_aligned.max(doubled).min(self.ctx);
        match &mut self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { k, v } => {
                k.resize(new_cap * kvd, 0.0);
                v.resize(new_cap * kvd, 0.0);
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                kq.resize(new_cap * kvd, 0);
                ks.resize(new_cap * kvh, 0.0);
                vq.resize(new_cap * kvd, 0);
                vs.resize(new_cap * kvh, 0.0);
            }
            KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                let tok_v4 = kvh * ((hd + 1) / 2);
                kq.resize(new_cap * kvd, 0);
                ks.resize(new_cap * kvh, 0.0);
                vq4.resize(new_cap * tok_v4, 0);
                vs.resize(new_cap * kvh, 0.0);
                vm.resize(new_cap * kvh, 0.0);
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let tok_b = kvh * (*row_bytes);
                k4.resize(new_cap * tok_b, 0);
                v4.resize(new_cap * tok_b, 0);
            }
        }
    }

    #[inline]
    fn truncate_layer_cap(&mut self, layer: usize, max_tokens: usize) {
        let cur_cap = self.layer_alloc_tokens(layer);
        if cur_cap <= max_tokens || layer >= self.data.len() {
            return;
        }
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 {
            return;
        }
        match &mut self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { k, v } => {
                k.truncate(max_tokens * kvd);
                v.truncate(max_tokens * kvd);
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                kq.truncate(max_tokens * kvd);
                ks.truncate(max_tokens * kvh);
                vq.truncate(max_tokens * kvd);
                vs.truncate(max_tokens * kvh);
            }
            KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                let tok_v4 = kvh * ((hd + 1) / 2);
                kq.truncate(max_tokens * kvd);
                ks.truncate(max_tokens * kvh);
                vq4.truncate(max_tokens * tok_v4);
                vs.truncate(max_tokens * kvh);
                vm.truncate(max_tokens * kvh);
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let tok_b = kvh * (*row_bytes);
                k4.truncate(max_tokens * tok_b);
                v4.truncate(max_tokens * tok_b);
            }
        }
    }

    /// Allocate heterogeneous per-layer KV storage (`(0, 0)` for attention-less or shared-KV layers,
    /// e.g. Gemma-4 alternating SWA `(8, 256)` and Global `(4, 512)` or DeepSeek MLA).
    /// Pre-allocates at most `SLAB_TOKENS` (`512`) tokens per layer initially and grows lazily up to `ctx`.
    pub fn new_heterogeneous(
        quant: KvQuant,
        layer_dims: &[(usize, usize)],
        ctx: usize,
        default_kv_heads: usize,
        default_head_dim: usize,
    ) -> Self {
        Self::new_heterogeneous_with_init(
            quant,
            layer_dims,
            &[],
            ctx,
            default_kv_heads,
            default_head_dim,
        )
    }

    /// Allocate heterogeneous per-layer KV storage with explicit per-layer initial token capacities
    /// (`0` for GPU-resident layers so CPU RAM commit is zero unless CPU sync/fallback writes to them).
    pub fn new_heterogeneous_with_init(
        quant: KvQuant,
        layer_dims: &[(usize, usize)],
        init_caps: &[usize],
        ctx: usize,
        default_kv_heads: usize,
        default_head_dim: usize,
    ) -> Self {
        let default_init = ctx.min(Self::SLAB_TOKENS);
        let mut data = Vec::with_capacity(layer_dims.len());
        for (li, &(kvh, hd)) in layer_dims.iter().enumerate() {
            if kvh == 0 || hd == 0 {
                data.push(KvLayer::Empty);
                continue;
            }
            let init_c = init_caps.get(li).copied().unwrap_or(default_init).min(ctx);
            let kvd = kvh * hd;
            let use_fwht = hd.is_power_of_two() && hd >= 16;
            match quant {
                KvQuant::F32 => data.push(KvLayer::F32 {
                    k: vec![0.0f32; init_c * kvd],
                    v: vec![0.0f32; init_c * kvd],
                }),
                KvQuant::Q8 => data.push(KvLayer::Q8 {
                    kq: vec![0i8; init_c * kvd],
                    ks: vec![0.0f32; init_c * kvh],
                    vq: vec![0i8; init_c * kvd],
                    vs: vec![0.0f32; init_c * kvh],
                }),
                KvQuant::K8V4 => {
                    let head_v4 = (hd + 1) / 2;
                    let tok_v4 = kvh * head_v4;
                    data.push(KvLayer::K8V4 {
                        kq: vec![0i8; init_c * kvd],
                        ks: vec![0.0f32; init_c * kvh],
                        vq4: vec![0u8; init_c * tok_v4],
                        vs: vec![0.0f32; init_c * kvh],
                        vm: vec![0.0f32; init_c * kvh],
                        use_fwht,
                    });
                }
                KvQuant::NvFp4 => {
                    let row_bytes = nvfp4_row_bytes(hd);
                    let tok_bytes = kvh * row_bytes;
                    data.push(KvLayer::NvFp4 {
                        k4: vec![0u8; init_c * tok_bytes],
                        v4: vec![0u8; init_c * tok_bytes],
                        row_bytes,
                    });
                }
            }
        }
        Self {
            quant,
            ctx,
            kv_heads: default_kv_heads,
            head_dim: default_head_dim,
            kv_dim: default_kv_heads * default_head_dim,
            layer_dims: layer_dims.to_vec(),
            data,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.data
            .iter()
            .map(|l| match l {
                KvLayer::Empty => 0,
                KvLayer::F32 { k, v } => (k.len() + v.len()) * 4,
                KvLayer::Q8 { kq, ks, vq, vs } => kq.len() + vq.len() + (ks.len() + vs.len()) * 4,
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    kq.len() + vq4.len() + (ks.len() + vs.len() + vm.len()) * 4
                }
                KvLayer::NvFp4 { k4, v4, .. } => k4.len() + v4.len(),
            })
            .sum()
    }

    /// Store K and V vectors `[kv_dim]` for `(layer, pos)`.
    pub fn store(&mut self, layer: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        if pos >= self.ctx {
            return;
        }
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || k_vec.len() < kvd || v_vec.len() < kvd {
            return;
        }
        self.ensure_layer_cap(layer, pos + 1);
        match &mut self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { k, v } => {
                k[pos * kvd..(pos + 1) * kvd].copy_from_slice(&k_vec[..kvd]);
                v[pos * kvd..(pos + 1) * kvd].copy_from_slice(&v_vec[..kvd]);
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                for kh in 0..kvh {
                    let src_k = &k_vec[kh * hd..(kh + 1) * hd];
                    let dst_k = &mut kq[pos * kvd + kh * hd..pos * kvd + (kh + 1) * hd];
                    ks[pos * kvh + kh] = quant_head_i8(src_k, dst_k);

                    let src_v = &v_vec[kh * hd..(kh + 1) * hd];
                    let dst_v = &mut vq[pos * kvd + kh * hd..pos * kvd + (kh + 1) * hd];
                    vs[pos * kvh + kh] = quant_head_i8(src_v, dst_v);
                }
            }
            KvLayer::K8V4 {
                kq,
                ks,
                vq4,
                vs,
                vm,
                use_fwht,
            } => {
                let mut rot_stack = [0.0f32; 256];
                let mut rot_heap = if hd > 256 { vec![0.0f32; hd] } else { Vec::new() };
                let rot: &mut [f32] = if hd <= 256 {
                    &mut rot_stack[..hd]
                } else {
                    &mut rot_heap[..hd]
                };
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                for kh in 0..kvh {
                    let src_k = &k_vec[kh * hd..(kh + 1) * hd];
                    let dst_k = &mut kq[pos * kvd + kh * hd..pos * kvd + (kh + 1) * hd];
                    ks[pos * kvh + kh] = quant_head_i8(src_k, dst_k);

                    rot.copy_from_slice(&v_vec[kh * hd..(kh + 1) * hd]);
                    if *use_fwht {
                        simd_q8::fwht_inplace(rot);
                    }
                    let dst_v4 =
                        &mut vq4[pos * tok_v4 + kh * head_v4..pos * tok_v4 + (kh + 1) * head_v4];
                    let (sc, mn) = quant_head_q4_asym(rot, dst_v4);
                    vs[pos * kvh + kh] = sc;
                    vm[pos * kvh + kh] = mn;
                }
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                for kh in 0..kvh {
                    let src_k = &k_vec[kh * hd..(kh + 1) * hd];
                    let dst_k = &mut k4[pos * tok_b + kh * rb..pos * tok_b + (kh + 1) * rb];
                    quantize_nvfp4_row(src_k, dst_k);

                    let src_v = &v_vec[kh * hd..(kh + 1) * hd];
                    let dst_v = &mut v4[pos * tok_b + kh * rb..pos * tok_b + (kh + 1) * rb];
                    quantize_nvfp4_row(src_v, dst_v);
                }
            }
        }
    }

    /// Dequantize K and V vectors `[kv_dim]` for `(layer, pos)` back into FP32 (for GPU KV sync / inspection).
    pub fn load_f32(&self, layer: usize, pos: usize, k_out: &mut [f32], v_out: &mut [f32]) {
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if pos >= self.ctx || kvd == 0 || k_out.len() < kvd || v_out.len() < kvd {
            return;
        }
        if pos >= self.layer_alloc_tokens(layer) {
            k_out[..kvd].fill(0.0);
            v_out[..kvd].fill(0.0);
            return;
        }
        match &self.data[layer] {
            KvLayer::Empty => {
                k_out[..kvd].fill(0.0);
                v_out[..kvd].fill(0.0);
            }
            KvLayer::F32 { k, v } => {
                k_out[..kvd].copy_from_slice(&k[pos * kvd..(pos + 1) * kvd]);
                v_out[..kvd].copy_from_slice(&v[pos * kvd..(pos + 1) * kvd]);
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                for kh in 0..kvh {
                    let sk = ks[pos * kvh + kh];
                    let sv = vs[pos * kvh + kh];
                    let base = pos * kvd + kh * hd;
                    for i in 0..hd {
                        k_out[kh * hd + i] = (kq[base + i] as f32) * sk;
                        v_out[kh * hd + i] = (vq[base + i] as f32) * sv;
                    }
                }
            }
            KvLayer::K8V4 { kq, ks, vq4, vs, vm, use_fwht } => {
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                for kh in 0..kvh {
                    let sk = ks[pos * kvh + kh];
                    let kbase = pos * kvd + kh * hd;
                    for i in 0..hd {
                        k_out[kh * hd + i] = (kq[kbase + i] as f32) * sk;
                    }
                    let sv = vs[pos * kvh + kh];
                    let mv = vm[pos * kvh + kh];
                    let vbase = pos * tok_v4 + kh * head_v4;
                    let vd = &mut v_out[kh * hd..(kh + 1) * hd];
                    for b in 0..head_v4 {
                        let byte = vq4[vbase + b];
                        let i0 = b * 2;
                        vd[i0] = (byte & 0x0f) as f32 * sv + mv;
                        if i0 + 1 < hd {
                            vd[i0 + 1] = ((byte >> 4) & 0x0f) as f32 * sv + mv;
                        }
                    }
                    if *use_fwht {
                        simd_q8::fwht_inplace(vd);
                    }
                }
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                for kh in 0..kvh {
                    let kbase = pos * tok_b + kh * rb;
                    dequantize_nvfp4_row(&k4[kbase..kbase + rb], &mut k_out[kh * hd..(kh + 1) * hd]);
                    dequantize_nvfp4_row(&v4[kbase..kbase + rb], &mut v_out[kh * hd..(kh + 1) * hd]);
                }
            }
        }
    }

    /// Zero-destruction Prefix-Fork: copies active `[0..n_pos)` KV prefix from `src` into `self` in O(n_pos) raw memcpy!
    pub fn copy_prefix_from(&mut self, src: &KvCache, n_pos: usize) -> bool {
        if self.quant != src.quant
            || self.kv_heads != src.kv_heads
            || self.head_dim != src.head_dim
            || self.layer_dims != src.layer_dims
            || self.data.len() != src.data.len()
            || n_pos > self.ctx
            || n_pos > src.ctx
        {
            return false;
        }
        for li in 0..self.data.len() {
            let valid_pair = match (&self.data[li], &src.data[li]) {
                (KvLayer::Empty, KvLayer::Empty)
                | (KvLayer::F32 { .. }, KvLayer::F32 { .. })
                | (KvLayer::Q8 { .. }, KvLayer::Q8 { .. })
                | (KvLayer::K8V4 { .. }, KvLayer::K8V4 { .. }) => true,
                (
                    KvLayer::NvFp4 { row_bytes: drb, .. },
                    KvLayer::NvFp4 { row_bytes: srb, .. },
                ) => *drb == *srb,
                _ => false,
            };
            if !valid_pair {
                return false;
            }
        }
        if n_pos == 0 {
            return true;
        }
        for li in 0..self.data.len() {
            let src_avail = src.layer_alloc_tokens(li).min(n_pos);
            if src_avail == 0 {
                self.truncate_layer_cap(li, 0);
                continue;
            }
            self.ensure_layer_cap(li, src_avail);
            if src_avail < n_pos && self.layer_alloc_tokens(li) > src_avail {
                self.truncate_layer_cap(li, src_avail);
            }
            let (kvh, hd, kvd) = src.layer_geom(li);
            let head_v4 = (hd + 1) / 2;
            let tok_v4 = kvh * head_v4;
            match (&mut self.data[li], &src.data[li]) {
                (KvLayer::Empty, KvLayer::Empty) => {}
                (KvLayer::F32 { k: dk, v: dv }, KvLayer::F32 { k: sk, v: sv }) => {
                    dk[..src_avail * kvd].copy_from_slice(&sk[..src_avail * kvd]);
                    dv[..src_avail * kvd].copy_from_slice(&sv[..src_avail * kvd]);
                }
                (
                    KvLayer::Q8 { kq: dkq, ks: dks, vq: dvq, vs: dvs },
                    KvLayer::Q8 { kq: skq, ks: sks, vq: svq, vs: svs },
                ) => {
                    dkq[..src_avail * kvd].copy_from_slice(&skq[..src_avail * kvd]);
                    dks[..src_avail * kvh].copy_from_slice(&sks[..src_avail * kvh]);
                    dvq[..src_avail * kvd].copy_from_slice(&svq[..src_avail * kvd]);
                    dvs[..src_avail * kvh].copy_from_slice(&svs[..src_avail * kvh]);
                }
                (
                    KvLayer::K8V4 { kq: dkq, ks: dks, vq4: dv4, vs: dvs, vm: dvm, .. },
                    KvLayer::K8V4 { kq: skq, ks: sks, vq4: sv4, vs: svs, vm: svm, .. },
                ) => {
                    dkq[..src_avail * kvd].copy_from_slice(&skq[..src_avail * kvd]);
                    dks[..src_avail * kvh].copy_from_slice(&sks[..src_avail * kvh]);
                    dv4[..src_avail * tok_v4].copy_from_slice(&sv4[..src_avail * tok_v4]);
                    dvs[..src_avail * kvh].copy_from_slice(&svs[..src_avail * kvh]);
                    dvm[..src_avail * kvh].copy_from_slice(&svm[..src_avail * kvh]);
                }
                (
                    KvLayer::NvFp4 { k4: dk4, v4: dv4, row_bytes: drb },
                    KvLayer::NvFp4 { k4: sk4, v4: sv4, .. },
                ) => {
                    let nb = src_avail * kvh * (*drb);
                    dk4[..nb].copy_from_slice(&sk4[..nb]);
                    dv4[..nb].copy_from_slice(&sv4[..nb]);
                }
                _ => return false,
            }
        }
        true
    }

    #[inline]
    fn njkv1_fnv1a64(bytes: &[u8]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    /// Compute exact byte length of the `NJKV1` header (including `cached_ids`) from the first `<=96` bytes.
    pub fn njkv1_header_end(prefix: &[u8]) -> Option<usize> {
        if prefix.len() < 12 || &prefix[..8] != b"NJKV1\n\0\0" {
            return None;
        }
        let fp_len = u16::from_le_bytes([prefix[8], prefix[9]]) as usize;
        let off = 10usize.checked_add(fp_len)?;
        if prefix.len() < off.checked_add(15)? {
            return None;
        }
        let n_ids = u32::from_le_bytes([prefix[off + 11], prefix[off + 12], prefix[off + 13], prefix[off + 14]]) as usize;
        off.checked_add(15)?.checked_add(n_ids.checked_mul(4)?)
    }

    /// Compact `NJKV1` binary serializer for NVMe spill-to-disk (writes ONLY active `[0..pos)` slices + 8-byte FNV-1a-64 integrity trailer!).
    pub fn serialize_njkv1(&self, model_fp: &str, cached_ids: &[usize], pos: usize) -> Vec<u8> {
        let p = pos.min(self.ctx);
        let eff_ids = if cached_ids.len() > p { &cached_ids[..p] } else { cached_ids };
        let fp_b = model_fp.as_bytes();
        let fp_len = fp_b.len().min(64);
        let kvh = self.kv_heads;
        let q_code: u8 = match self.quant {
            KvQuant::F32 => 0,
            KvQuant::Q8 => 1,
            KvQuant::K8V4 => 2,
            KvQuant::NvFp4 => 3,
        };
        // Exact pre-sized allocation (zero multi-hundred-MB reallocations!)
        let mut exact_cap = 10usize
            .saturating_add(fp_len)
            .saturating_add(15)
            .saturating_add(eff_ids.len().saturating_mul(4))
            .saturating_add(8);
        for (li, l) in self.data.iter().enumerate() {
            let (lkvh, lhd, lkvd) = self.layer_geom(li);
            let ltok_v4 = lkvh * ((lhd + 1) / 2);
            let lb = match l {
                KvLayer::Empty => 1usize,
                KvLayer::F32 { .. } => 1usize.saturating_add(p.saturating_mul(lkvd).saturating_mul(8)),
                KvLayer::Q8 { .. } => 1usize
                    .saturating_add(p.saturating_mul(lkvd).saturating_mul(2))
                    .saturating_add(p.saturating_mul(lkvh).saturating_mul(8)),
                KvLayer::K8V4 { .. } => 1usize
                    .saturating_add(p.saturating_mul(lkvd))
                    .saturating_add(p.saturating_mul(ltok_v4))
                    .saturating_add(p.saturating_mul(lkvh).saturating_mul(12)),
                KvLayer::NvFp4 { row_bytes, .. } => 1usize
                    .saturating_add(p.saturating_mul(lkvh).saturating_mul(*row_bytes).saturating_mul(2)),
            };
            exact_cap = exact_cap.saturating_add(lb);
        }
        let mut out = Vec::with_capacity(exact_cap);
        out.extend_from_slice(b"NJKV1\n\0\0");
        out.extend_from_slice(&(fp_len as u16).to_le_bytes());
        out.extend_from_slice(&fp_b[..fp_len]);
        out.push(q_code);
        out.extend_from_slice(&(self.data.len() as u16).to_le_bytes());
        out.extend_from_slice(&(kvh as u16).to_le_bytes());
        out.extend_from_slice(&(self.head_dim as u16).to_le_bytes());
        out.extend_from_slice(&(p as u32).to_le_bytes());
        out.extend_from_slice(&(eff_ids.len() as u32).to_le_bytes());
        for &id in eff_ids {
            out.extend_from_slice(&(id as u32).to_le_bytes());
        }
        let push_f32s = |dst: &mut Vec<u8>, s: &[f32], pad_elems: usize| {
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            dst.extend_from_slice(raw);
            if pad_elems > 0 {
                dst.resize(dst.len() + pad_elems * 4, 0);
            }
        };
        let push_i8s = |dst: &mut Vec<u8>, s: &[i8], pad_elems: usize| {
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()) };
            dst.extend_from_slice(raw);
            if pad_elems > 0 {
                dst.resize(dst.len() + pad_elems, 0);
            }
        };
        let push_u8s = |dst: &mut Vec<u8>, s: &[u8], pad_elems: usize| {
            dst.extend_from_slice(s);
            if pad_elems > 0 {
                dst.resize(dst.len() + pad_elems, 0);
            }
        };
        for (li, l) in self.data.iter().enumerate() {
            let (lkvh, lhd, lkvd) = self.layer_geom(li);
            let ltok_v4 = lkvh * ((lhd + 1) / 2);
            let avail = self.layer_alloc_tokens(li).min(p);
            let pad_t = p - avail;
            match l {
                KvLayer::Empty => out.push(0),
                KvLayer::F32 { k, v } => {
                    out.push(1);
                    push_f32s(&mut out, &k[..avail * lkvd], pad_t * lkvd);
                    push_f32s(&mut out, &v[..avail * lkvd], pad_t * lkvd);
                }
                KvLayer::Q8 { kq, ks, vq, vs } => {
                    out.push(2);
                    push_i8s(&mut out, &kq[..avail * lkvd], pad_t * lkvd);
                    push_f32s(&mut out, &ks[..avail * lkvh], pad_t * lkvh);
                    push_i8s(&mut out, &vq[..avail * lkvd], pad_t * lkvd);
                    push_f32s(&mut out, &vs[..avail * lkvh], pad_t * lkvh);
                }
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    out.push(3);
                    push_i8s(&mut out, &kq[..avail * lkvd], pad_t * lkvd);
                    push_f32s(&mut out, &ks[..avail * lkvh], pad_t * lkvh);
                    push_u8s(&mut out, &vq4[..avail * ltok_v4], pad_t * ltok_v4);
                    push_f32s(&mut out, &vs[..avail * lkvh], pad_t * lkvh);
                    push_f32s(&mut out, &vm[..avail * lkvh], pad_t * lkvh);
                }
                KvLayer::NvFp4 { k4, v4, row_bytes } => {
                    let tok_b = lkvh * (*row_bytes);
                    out.push(4);
                    push_u8s(&mut out, &k4[..avail * tok_b], pad_t * tok_b);
                    push_u8s(&mut out, &v4[..avail * tok_b], pad_t * tok_b);
                }
            }
        }
        let csum = Self::njkv1_fnv1a64(&out);
        out.extend_from_slice(&csum.to_le_bytes());
        out
    }

    /// Parse ONLY the `NJKV1` header (`cached_ids`, `pos`) from a prefix slice (for instant startup scan!).
    pub fn peek_njkv1_header(expected_fp: &str, blob: &[u8]) -> Option<(Vec<usize>, usize)> {
        if blob.len() < 12 || &blob[..8] != b"NJKV1\n\0\0" {
            return None;
        }
        let fp_len = u16::from_le_bytes([blob[8], blob[9]]) as usize;
        let off = 10usize.checked_add(fp_len)?;
        if blob.len() < off.checked_add(15)? {
            return None;
        }
        let exp_b = expected_fp.as_bytes();
        let exp_slice = &exp_b[..exp_b.len().min(64)];
        if &blob[10..off] != exp_slice {
            return None;
        }
        let pos = u32::from_le_bytes([blob[off + 7], blob[off + 8], blob[off + 9], blob[off + 10]]) as usize;
        let n_ids = u32::from_le_bytes([blob[off + 11], blob[off + 12], blob[off + 13], blob[off + 14]]) as usize;
        if n_ids > pos {
            return None;
        }
        let ids_start = off + 15;
        let ids_end = ids_start.checked_add(n_ids.checked_mul(4)?)?;
        if blob.len() < ids_end {
            return None;
        }
        let mut ids = Vec::with_capacity(n_ids);
        for i in 0..n_ids {
            let p = ids_start + i * 4;
            ids.push(u32::from_le_bytes([blob[p], blob[p + 1], blob[p + 2], blob[p + 3]]) as usize);
        }
        Some((ids, pos))
    }

    /// Restore active `[0..pos)` slices from an `NJKV1` binary blob into `self` (100% atomic + checksum-verified!).
    pub fn deserialize_njkv1(&mut self, expected_fp: &str, blob: &[u8]) -> Option<(Vec<usize>, usize)> {
        if blob.len() < 20 || &blob[..8] != b"NJKV1\n\0\0" {
            return None;
        }
        // Verify 8-byte FNV-1a-64 integrity checksum trailer BEFORE any parsing/copying
        let payload = &blob[..blob.len() - 8];
        let stored_csum = u64::from_le_bytes([
            blob[blob.len() - 8], blob[blob.len() - 7], blob[blob.len() - 6], blob[blob.len() - 5],
            blob[blob.len() - 4], blob[blob.len() - 3], blob[blob.len() - 2], blob[blob.len() - 1],
        ]);
        if Self::njkv1_fnv1a64(payload) != stored_csum {
            return None;
        }
        let fp_len = u16::from_le_bytes([payload[8], payload[9]]) as usize;
        let mut cur = 10usize.checked_add(fp_len)?;
        let exp_b = expected_fp.as_bytes();
        let exp_slice = &exp_b[..exp_b.len().min(64)];
        if payload.len() < cur.checked_add(15)? || &payload[10..cur] != exp_slice {
            return None;
        }
        let q_code = payload[cur];
        let expect_q: u8 = match self.quant {
            KvQuant::F32 => 0,
            KvQuant::Q8 => 1,
            KvQuant::K8V4 => 2,
            KvQuant::NvFp4 => 3,
        };
        let n_layers = u16::from_le_bytes([payload[cur + 1], payload[cur + 2]]) as usize;
        let kvh = u16::from_le_bytes([payload[cur + 3], payload[cur + 4]]) as usize;
        let hd = u16::from_le_bytes([payload[cur + 5], payload[cur + 6]]) as usize;
        let pos = u32::from_le_bytes([payload[cur + 7], payload[cur + 8], payload[cur + 9], payload[cur + 10]]) as usize;
        let n_ids = u32::from_le_bytes([payload[cur + 11], payload[cur + 12], payload[cur + 13], payload[cur + 14]]) as usize;
        cur += 15;
        if q_code != expect_q
            || n_layers != self.data.len()
            || kvh != self.kv_heads
            || hd != self.head_dim
            || pos > self.ctx
            || n_ids > pos
        {
            return None;
        }
        let ids_bytes = n_ids.checked_mul(4)?;
        let data_start = cur.checked_add(ids_bytes)?;
        if data_start > payload.len() {
            return None;
        }
        // Pass 1 (READ-ONLY): validate all layer kind tags & exact byte bounds BEFORE mutating `self.data`!
        let mut scan = data_start;
        for (li, l) in self.data.iter().enumerate() {
            let (lkvh, lhd, lkvd) = self.layer_geom(li);
            let ltok_v4 = lkvh * ((lhd + 1) / 2);
            if scan >= payload.len() {
                return None;
            }
            let kind = payload[scan];
            scan += 1;
            let need = match (kind, l) {
                (0, KvLayer::Empty) => 0usize,
                (1, KvLayer::F32 { .. }) => pos.checked_mul(lkvd)?.checked_mul(8)?,
                (2, KvLayer::Q8 { .. }) => pos.checked_mul(lkvd)?.checked_mul(2)?
                    .checked_add(pos.checked_mul(lkvh)?.checked_mul(8)?)?,
                (3, KvLayer::K8V4 { .. }) => pos.checked_mul(lkvd)?
                    .checked_add(pos.checked_mul(ltok_v4)?)?
                    .checked_add(pos.checked_mul(lkvh)?.checked_mul(12)?)?,
                (4, KvLayer::NvFp4 { row_bytes, .. }) => pos
                    .checked_mul(lkvh)?
                    .checked_mul(*row_bytes)?
                    .checked_mul(2)?,
                _ => return None,
            };
            scan = scan.checked_add(need)?;
            if scan > payload.len() {
                return None;
            }
        }
        if scan != payload.len() {
            return None;
        }

        // Pass 2 (COMMIT): ensure lazy layer capacity and perform guaranteed infallible copy into `self.data`
        if pos > 0 {
            for li in 0..self.data.len() {
                self.ensure_layer_cap(li, pos);
            }
        }
        let mut ids = Vec::with_capacity(n_ids);
        for i in 0..n_ids {
            let p = cur + i * 4;
            ids.push(u32::from_le_bytes([payload[p], payload[p + 1], payload[p + 2], payload[p + 3]]) as usize);
        }
        cur = data_start;
        let copy_f32s = |c: &mut usize, dst: &mut [f32]| {
            let nb = dst.len() * 4;
            unsafe {
                std::ptr::copy_nonoverlapping(payload[*c..*c + nb].as_ptr(), dst.as_mut_ptr() as *mut u8, nb);
            }
            *c += nb;
        };
        let copy_i8s = |c: &mut usize, dst: &mut [i8]| {
            let nb = dst.len();
            unsafe {
                std::ptr::copy_nonoverlapping(payload[*c..*c + nb].as_ptr(), dst.as_mut_ptr() as *mut u8, nb);
            }
            *c += nb;
        };
        for li in 0..self.data.len() {
            let (lkvh, lhd, lkvd) = self.layer_geom(li);
            let ltok_v4 = lkvh * ((lhd + 1) / 2);
            let kind = payload[cur];
            cur += 1;
            match (kind, &mut self.data[li]) {
                (0, KvLayer::Empty) => {}
                (1, KvLayer::F32 { k, v }) => {
                    copy_f32s(&mut cur, &mut k[..pos * lkvd]);
                    copy_f32s(&mut cur, &mut v[..pos * lkvd]);
                }
                (2, KvLayer::Q8 { kq, ks, vq, vs }) => {
                    copy_i8s(&mut cur, &mut kq[..pos * lkvd]);
                    copy_f32s(&mut cur, &mut ks[..pos * lkvh]);
                    copy_i8s(&mut cur, &mut vq[..pos * lkvd]);
                    copy_f32s(&mut cur, &mut vs[..pos * lkvh]);
                }
                (3, KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. }) => {
                    copy_i8s(&mut cur, &mut kq[..pos * lkvd]);
                    copy_f32s(&mut cur, &mut ks[..pos * lkvh]);
                    let v4b = pos * ltok_v4;
                    vq4[..v4b].copy_from_slice(&payload[cur..cur + v4b]);
                    cur += v4b;
                    copy_f32s(&mut cur, &mut vs[..pos * lkvh]);
                    copy_f32s(&mut cur, &mut vm[..pos * lkvh]);
                }
                (4, KvLayer::NvFp4 { k4, v4, row_bytes }) => {
                    let nb = pos * lkvh * (*row_bytes);
                    k4[..nb].copy_from_slice(&payload[cur..cur + nb]);
                    cur += nb;
                    v4[..nb].copy_from_slice(&payload[cur..cur + nb]);
                    cur += nb;
                }
                _ => unreachable!(),
            }
        }
        Some((ids, pos))
    }

    /// Compute `<q_head, K[layer, t, kh]>` directly against stored KV format using AVX2 SIMD.
    #[inline]
    pub fn dot_k(&self, layer: usize, t: usize, kh: usize, q_head: &[f32]) -> f32 {
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || t >= self.ctx || t >= self.layer_alloc_tokens(layer) || q_head.len() < hd {
            return 0.0;
        }
        match &self.data[layer] {
            KvLayer::Empty => 0.0,
            KvLayer::F32 { k, .. } => {
                let ko = t * kvd + kh * hd;
                simd::dot_f32(&q_head[..hd], &k[ko..ko + hd])
            }
            KvLayer::Q8 { kq, ks, .. } | KvLayer::K8V4 { kq, ks, .. } => {
                let ko = t * kvd + kh * hd;
                simd::dot_f32_i8(&q_head[..hd], &kq[ko..ko + hd]) * ks[t * kvh + kh]
            }
            KvLayer::NvFp4 { k4, row_bytes, .. } => {
                let rb = *row_bytes;
                let ko = (t * kvh + kh) * rb;
                dot_f32_nvfp4(&q_head[..hd], &k4[ko..ko + rb], hd)
            }
        }
    }

    /// Batch attention score pass for positions `0..n_pos` (hoists layer dispatch & uses AVX2 `dot_f32_i8`).
    #[inline]
    pub fn scores_k(
        &self,
        layer: usize,
        n_pos: usize,
        kh: usize,
        q_head: &[f32],
        scale: f32,
        scores_out: &mut [f32],
    ) {
        let n_pos = n_pos.min(self.ctx).min(scores_out.len());
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || q_head.len() < hd {
            scores_out[..n_pos].fill(0.0);
            return;
        }
        let avail = self.layer_alloc_tokens(layer).min(n_pos);
        if avail < n_pos {
            scores_out[avail..n_pos].fill(0.0);
        }
        let n_pos = avail;
        let kh_off = kh * hd;
        match &self.data[layer] {
            KvLayer::Empty => {
                scores_out[..n_pos].fill(0.0);
            }
            KvLayer::F32 { k, .. } => {
                for t in 0..n_pos {
                    let ko = t * kvd + kh_off;
                    scores_out[t] = simd::dot_f32(&q_head[..hd], &k[ko..ko + hd]) * scale;
                }
            }
            KvLayer::Q8 { kq, ks, .. } | KvLayer::K8V4 { kq, ks, .. } => {
                for t in 0..n_pos {
                    let ko = t * kvd + kh_off;
                    scores_out[t] = simd::dot_f32_i8(&q_head[..hd], &kq[ko..ko + hd]) * (ks[t * kvh + kh] * scale);
                }
            }
            KvLayer::NvFp4 { k4, row_bytes, .. } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                let kh_b = kh * rb;
                for t in 0..n_pos {
                    let ko = t * tok_b + kh_b;
                    scores_out[t] = dot_f32_nvfp4(&q_head[..hd], &k4[ko..ko + rb], hd) * scale;
                }
            }
        }
    }

    /// Accumulate `out_head += weight * V[layer, t, kh]`.
    #[inline]
    pub fn acc_v(&self, layer: usize, t: usize, kh: usize, weight: f32, out_head: &mut [f32]) {
        if weight == 0.0 {
            return;
        }
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || t >= self.ctx || t >= self.layer_alloc_tokens(layer) || out_head.len() < hd {
            return;
        }
        match &self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { v, .. } => {
                let vo = t * kvd + kh * hd;
                simd::axpy_f32(&mut out_head[..hd], &v[vo..vo + hd], weight);
            }
            KvLayer::Q8 { vq, vs, .. } => {
                let vo = t * kvd + kh * hd;
                simd::axpy_f32_i8(&mut out_head[..hd], &vq[vo..vo + hd], weight * vs[t * kvh + kh]);
            }
            KvLayer::K8V4 { vq4, vs, vm, .. } => {
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                let vo = t * tok_v4 + kh * head_v4;
                simd::axpy_f32_u4(&mut out_head[..hd], &vq4[vo..vo + head_v4], weight * vs[t * kvh + kh]);
                let wm = weight * vm[t * kvh + kh];
                if wm != 0.0 {
                    for d in 0..hd {
                        out_head[d] += wm;
                    }
                }
            }
            KvLayer::NvFp4 { v4, row_bytes, .. } => {
                let rb = *row_bytes;
                let vo = (t * kvh + kh) * rb;
                axpy_nvfp4(&mut out_head[..hd], weight, &v4[vo..vo + rb], hd);
            }
        }
    }

    /// Batch V-accumulation across `0..n_pos` + algebraic `K8V4` `vm` hoisting + inverse FWHT.
    #[inline]
    pub fn acc_v_range(
        &self,
        layer: usize,
        n_pos: usize,
        kh: usize,
        weights: &[f32],
        out_head: &mut [f32],
    ) {
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || out_head.len() < hd {
            return;
        }
        let n_pos = n_pos
            .min(self.ctx)
            .min(weights.len())
            .min(self.layer_alloc_tokens(layer));
        let kh_off = kh * hd;
        out_head[..hd].fill(0.0);
        match &self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { v, .. } => {
                for t in 0..n_pos {
                    let w = weights[t];
                    if w > 1e-12 {
                        let vo = t * kvd + kh_off;
                        simd::axpy_f32(&mut out_head[..hd], &v[vo..vo + hd], w);
                    }
                }
            }
            KvLayer::Q8 { vq, vs, .. } => {
                for t in 0..n_pos {
                    let w = weights[t];
                    if w > 1e-12 {
                        let vo = t * kvd + kh_off;
                        simd::axpy_f32_i8(&mut out_head[..hd], &vq[vo..vo + hd], w * vs[t * kvh + kh]);
                    }
                }
            }
            KvLayer::K8V4 { vq4, vs, vm, use_fwht, .. } => {
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                let kh_v4 = kh * head_v4;
                let mut bias_sum = 0.0f32;
                for t in 0..n_pos {
                    let w = weights[t];
                    if w > 1e-12 {
                        let vo = t * tok_v4 + kh_v4;
                        let s_idx = t * kvh + kh;
                        simd::axpy_f32_u4(&mut out_head[..hd], &vq4[vo..vo + head_v4], w * vs[s_idx]);
                        bias_sum += w * vm[s_idx];
                    }
                }
                if bias_sum != 0.0 {
                    for x in &mut out_head[..hd] {
                        *x += bias_sum;
                    }
                }
                if *use_fwht {
                    simd_q8::fwht_inplace(&mut out_head[..hd]);
                }
            }
            KvLayer::NvFp4 { v4, row_bytes, .. } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                let kh_b = kh * rb;
                for t in 0..n_pos {
                    let w = weights[t];
                    if w > 1e-12 {
                        let vo = t * tok_b + kh_b;
                        axpy_nvfp4(&mut out_head[..hd], w, &v4[vo..vo + rb], hd);
                    }
                }
            }
        }
    }

    /// Apply inverse FWHT on accumulated attention output head when `K8V4` FWHT is active.
    #[inline]
    pub fn finalize_v_head(&self, layer: usize, out_head: &mut [f32]) {
        let (_kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || out_head.len() < hd {
            return;
        }
        if let KvLayer::K8V4 { use_fwht: true, .. } = &self.data[layer] {
            simd_q8::fwht_inplace(&mut out_head[..hd]);
        }
    }

    /// Single-Pass L1-Tiled FlashAttention-2 Online-Softmax GQA (`TILE_T = 64`):
    /// Zero `scores` heap traffic, single pass over KV cache, AVX2 online `exp`,
    /// algebraic `K8V4` `vm` hoisting across tiles, and 1x inverse FWHT at completion!
    #[inline]
    pub fn flash_gqa_head(
        &self,
        layer: usize,
        n_pos: usize,
        kh: usize,
        q_head: &[f32],
        scale: f32,
        out_head: &mut [f32],
    ) {
        self.flash_gqa_head_ext(layer, n_pos, kh, q_head, scale, 0, 0.0, out_head);
    }

    /// Extended Single-Pass FlashAttention-2 with per-layer heterogeneous geometry,
    /// sliding-window attention (`swa_window > 0`), and Gemma-2/3 attention logit softcapping (`softcap > 0`).
    #[inline]
    pub fn flash_gqa_head_ext(
        &self,
        layer: usize,
        n_pos: usize,
        kh: usize,
        q_head: &[f32],
        scale: f32,
        swa_window: usize,
        softcap: f32,
        out_head: &mut [f32],
    ) {
        const TILE_T: usize = 64;
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || q_head.len() < hd || out_head.len() < hd {
            return;
        }
        let logical_n = n_pos.min(self.ctx);
        let kh_off = kh * hd;
        out_head[..hd].fill(0.0);
        if logical_n == 0 {
            return;
        }
        let t_start = if swa_window > 0 && logical_n > swa_window {
            logical_n - swa_window
        } else {
            0
        };
        let n_pos = logical_n.min(self.layer_alloc_tokens(layer));
        if t_start >= n_pos {
            return;
        }
        let mut tile_s = [0.0f32; TILE_T];
        let mut m = f32::NEG_INFINITY;
        let mut l_acc = 0.0f32;
        let mut vm_acc = 0.0f32;

        match &self.data[layer] {
            KvLayer::Empty => {}
            KvLayer::F32 { k, v } => {
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let ko = (t0 + j) * kvd + kh_off;
                        let mut s = simd::dot_f32(q_head, &k[ko..ko + hd]) * scale;
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let vo = (t0 + j) * kvd + kh_off;
                            simd::axpy_f32(&mut out_head[..hd], &v[vo..vo + hd], p);
                        }
                    }
                    t0 = t1;
                }
                if l_acc > 0.0 {
                    simd::scale_add_inplace_f32(&mut out_head[..hd], 1.0 / l_acc, 0.0);
                }
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let pos = t0 + j;
                        let ko = pos * kvd + kh_off;
                        let mut s = simd::dot_f32_i8(q_head, &kq[ko..ko + hd]) * (ks[pos * kvh + kh] * scale);
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let pos = t0 + j;
                            let vo = pos * kvd + kh_off;
                            simd::axpy_f32_i8(&mut out_head[..hd], &vq[vo..vo + hd], p * vs[pos * kvh + kh]);
                        }
                    }
                    t0 = t1;
                }
                if l_acc > 0.0 {
                    simd::scale_add_inplace_f32(&mut out_head[..hd], 1.0 / l_acc, 0.0);
                }
            }
            KvLayer::K8V4 { kq, ks, vq4, vs, vm, use_fwht } => {
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                let kh_v4 = kh * head_v4;
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let pos = t0 + j;
                        let ko = pos * kvd + kh_off;
                        let mut s = simd::dot_f32_i8(q_head, &kq[ko..ko + hd]) * (ks[pos * kvh + kh] * scale);
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        vm_acc *= alpha;
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let pos = t0 + j;
                            let vo = pos * tok_v4 + kh_v4;
                            let s_idx = pos * kvh + kh;
                            simd::axpy_f32_u4(&mut out_head[..hd], &vq4[vo..vo + head_v4], p * vs[s_idx]);
                            vm_acc += p * vm[s_idx];
                        }
                    }
                    t0 = t1;
                }
                if l_acc > 0.0 {
                    let inv_l = 1.0 / l_acc;
                    simd::scale_add_inplace_f32(&mut out_head[..hd], inv_l, vm_acc * inv_l);
                }
                if *use_fwht {
                    simd_q8::fwht_inplace(&mut out_head[..hd]);
                }
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                let kh_b = kh * rb;
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let ko = (t0 + j) * tok_b + kh_b;
                        let mut s = dot_f32_nvfp4(&q_head[..hd], &k4[ko..ko + rb], hd) * scale;
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let vo = (t0 + j) * tok_b + kh_b;
                            axpy_nvfp4(&mut out_head[..hd], p, &v4[vo..vo + rb], hd);
                        }
                    }
                    t0 = t1;
                }
                if l_acc > 0.0 {
                    simd::scale_add_inplace_f32(&mut out_head[..hd], 1.0 / l_acc, 0.0);
                }
            }
        }
    }

    /// Single-pass FlashAttention-2 returning UNNORMALIZED `(m, l)` state in `out_head`
    /// (`out_head = sum_t exp(s_t - m) * V_t`) for exact online-softmax merge with `BasinKvTier` cold blocks!
    #[inline]
    pub fn flash_gqa_head_state(
        &self,
        layer: usize,
        n_pos: usize,
        kh: usize,
        q_head: &[f32],
        scale: f32,
        swa_window: usize,
        softcap: f32,
        out_head: &mut [f32],
    ) -> (f32, f32) {
        const TILE_T: usize = 64;
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || q_head.len() < hd || out_head.len() < hd {
            return (f32::NEG_INFINITY, 0.0);
        }
        let logical_n = n_pos.min(self.ctx);
        let kh_off = kh * hd;
        out_head[..hd].fill(0.0);
        if logical_n == 0 {
            return (f32::NEG_INFINITY, 0.0);
        }
        let t_start = if swa_window > 0 && logical_n > swa_window {
            logical_n - swa_window
        } else {
            0
        };
        let n_pos = logical_n.min(self.layer_alloc_tokens(layer));
        if t_start >= n_pos {
            return (f32::NEG_INFINITY, 0.0);
        }
        let mut tile_s = [0.0f32; TILE_T];
        let mut m = f32::NEG_INFINITY;
        let mut l_acc = 0.0f32;
        let mut vm_acc = 0.0f32;

        match &self.data[layer] {
            KvLayer::Empty => return (f32::NEG_INFINITY, 0.0),
            KvLayer::F32 { k, v } => {
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let ko = (t0 + j) * kvd + kh_off;
                        let mut s = simd::dot_f32(&q_head[..hd], &k[ko..ko + hd]) * scale;
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let vo = (t0 + j) * kvd + kh_off;
                            simd::axpy_f32(&mut out_head[..hd], &v[vo..vo + hd], p);
                        }
                    }
                    t0 = t1;
                }
            }
            KvLayer::Q8 { kq, ks, vq, vs } => {
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let pos = t0 + j;
                        let ko = pos * kvd + kh_off;
                        let mut s = simd::dot_f32_i8(&q_head[..hd], &kq[ko..ko + hd]) * (ks[pos * kvh + kh] * scale);
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let pos = t0 + j;
                            let vo = pos * kvd + kh_off;
                            simd::axpy_f32_i8(&mut out_head[..hd], &vq[vo..vo + hd], p * vs[pos * kvh + kh]);
                        }
                    }
                    t0 = t1;
                }
            }
            KvLayer::K8V4 { kq, ks, vq4, vs, vm, use_fwht } => {
                let head_v4 = (hd + 1) / 2;
                let tok_v4 = kvh * head_v4;
                let kh_v4 = kh * head_v4;
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let pos = t0 + j;
                        let ko = pos * kvd + kh_off;
                        let mut s = simd::dot_f32_i8(&q_head[..hd], &kq[ko..ko + hd]) * (ks[pos * kvh + kh] * scale);
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        vm_acc *= alpha;
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let pos = t0 + j;
                            let vo = pos * tok_v4 + kh_v4;
                            let s_idx = pos * kvh + kh;
                            simd::axpy_f32_u4(&mut out_head[..hd], &vq4[vo..vo + head_v4], p * vs[s_idx]);
                            vm_acc += p * vm[s_idx];
                        }
                    }
                    t0 = t1;
                }
                if vm_acc != 0.0 {
                    simd::scale_add_inplace_f32(&mut out_head[..hd], 1.0, vm_acc);
                }
                if *use_fwht {
                    simd_q8::fwht_inplace(&mut out_head[..hd]);
                }
            }
            KvLayer::NvFp4 { k4, v4, row_bytes } => {
                let rb = *row_bytes;
                let tok_b = kvh * rb;
                let kh_b = kh * rb;
                let mut t0 = t_start;
                while t0 < n_pos {
                    let t1 = (t0 + TILE_T).min(n_pos);
                    let len = t1 - t0;
                    let mut m_tile = f32::NEG_INFINITY;
                    for j in 0..len {
                        let ko = (t0 + j) * tok_b + kh_b;
                        let mut s = dot_f32_nvfp4(&q_head[..hd], &k4[ko..ko + rb], hd) * scale;
                        if softcap > 0.0 {
                            s = (s / softcap).tanh() * softcap;
                        }
                        tile_s[j] = s;
                        if s > m_tile {
                            m_tile = s;
                        }
                    }
                    let m_new = m.max(m_tile);
                    if m_new > m && l_acc > 0.0 {
                        let alpha = (m - m_new).exp();
                        simd::scale_add_inplace_f32(&mut out_head[..hd], alpha, 0.0);
                        l_acc *= alpha;
                    }
                    m = m_new;
                    l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..len], m);
                    for j in 0..len {
                        let p = tile_s[j];
                        if p > 1e-12 {
                            let vo = (t0 + j) * tok_b + kh_b;
                            axpy_nvfp4(&mut out_head[..hd], p, &v4[vo..vo + rb], hd);
                        }
                    }
                    t0 = t1;
                }
            }
        }
        (m, l_acc)
    }

    /// H2O (Heavy-Hitter Oracle) KV Eviction Plan:
    /// Retains `[0..sink)` attention sinks + top salient middle tokens (ranked by cross-layer K-salience)
    /// + `[valid_len - recent_keep..valid_len)` local window in monotonic order.
    pub fn compute_h2o_keep_plan(
        &self,
        sink: usize,
        drop_n: usize,
        valid_len: usize,
        recent_keep: usize,
    ) -> Vec<usize> {
        let valid_len = valid_len.min(self.ctx);
        if drop_n == 0 || sink.saturating_add(drop_n) >= valid_len {
            return (0..valid_len).collect();
        }
        let target_len = valid_len - drop_n;
        let recent_start = valid_len.saturating_sub(recent_keep).max(sink);
        if recent_start <= sink || target_len <= sink + (valid_len - recent_start) {
            let mut keep = Vec::with_capacity(target_len);
            keep.extend(0..sink);
            keep.extend((sink + drop_n)..valid_len);
            return keep;
        }
        let mid_keep = target_len - sink - (valid_len - recent_start);
        let mid_len = recent_start - sink;
        let mut sal = vec![0.0f32; mid_len];
        // Cross-layer Heavy-Hitter salience: sample ONLY active CPU-allocated attention layers
        let active_layers: Vec<usize> = self
            .data
            .iter()
            .enumerate()
            .filter_map(|(l, kv_l)| {
                if matches!(kv_l, KvLayer::Empty) || self.layer_alloc_tokens(l) < recent_start {
                    None
                } else {
                    Some(l)
                }
            })
            .collect();
        let layer_step = (active_layers.len() / 8).max(1);
        for &l in active_layers.iter().step_by(layer_step) {
            let (kvh, hd, kvd) = self.layer_geom(l);
            if kvd == 0 {
                continue;
            }
            match &self.data[l] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, .. } => {
                    for (idx, p) in (sink..recent_start).enumerate() {
                        let base = p * kvd;
                        let mut e = 0.0f32;
                        for kh in 0..kvh {
                            let s = &k[base + kh * hd..base + (kh + 1) * hd];
                            e += simd::dot_f32(s, s).sqrt();
                        }
                        sal[idx] += e;
                    }
                }
                KvLayer::Q8 { ks, .. } | KvLayer::K8V4 { ks, .. } => {
                    for (idx, p) in (sink..recent_start).enumerate() {
                        let mut e = 0.0f32;
                        for kh in 0..kvh {
                            e += ks[p * kvh + kh];
                        }
                        sal[idx] += e;
                    }
                }
                KvLayer::NvFp4 { k4, row_bytes, .. } => {
                    let rb = *row_bytes;
                    let tok_b = kvh * rb;
                    let nib_b = (hd + 1) / 2;
                    let n_grp = (hd + 15) / 16;
                    for (idx, p) in (sink..recent_start).enumerate() {
                        let mut e = 0.0f32;
                        for kh in 0..kvh {
                            let sc_off = p * tok_b + kh * rb + nib_b;
                            for g in 0..n_grp {
                                let s = E4M3_DECODE_LUT[k4[sc_off + g] as usize];
                                if s.is_finite() {
                                    e += s;
                                }
                            }
                        }
                        sal[idx] += e;
                    }
                }
            }
        }
        let mut ranked: Vec<(usize, f32)> = sal
            .into_iter()
            .enumerate()
            .map(|(i, s)| (sink + i, s))
            .collect();
        ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(mid_keep);
        ranked.sort_unstable_by_key(|&(pos, _)| pos);

        let mut keep = Vec::with_capacity(target_len);
        keep.extend(0..sink);
        for (pos, _) in ranked {
            keep.push(pos);
        }
        keep.extend(recent_start..valid_len);
        keep
    }

    /// Compact KV cache in-place to the strictly increasing `keep_indices`, and invoke
    /// `rerotate_k(layer_idx, old_pos, new_pos, k_head)` whenever `old_pos != new_pos` so RoPE relative offsets stay exact!
    pub fn compact_kv_h2o(
        &mut self,
        keep_indices: &[usize],
        mut rerotate_k: impl FnMut(usize, usize, usize, &mut [f32]),
    ) {
        let mut tmp = Vec::<f32>::new();
        let n_layers = self.data.len();
        for li in 0..n_layers {
            let (kvh, hd, kvd) = self.layer_geom(li);
            let alloc_tok = self.layer_alloc_tokens(li);
            if kvd == 0 || alloc_tok == 0 {
                continue;
            }
            let tok_v4 = kvh * ((hd + 1) / 2);
            tmp.resize(hd, 0.0);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, v } => {
                    for (new_p, &old_p) in keep_indices.iter().enumerate() {
                        if old_p == new_p || old_p >= alloc_tok || new_p >= alloc_tok {
                            continue;
                        }
                        k.copy_within(old_p * kvd..(old_p + 1) * kvd, new_p * kvd);
                        v.copy_within(old_p * kvd..(old_p + 1) * kvd, new_p * kvd);
                        for kh in 0..kvh {
                            let off = new_p * kvd + kh * hd;
                            rerotate_k(li, old_p, new_p, &mut k[off..off + hd]);
                        }
                    }
                }
                KvLayer::Q8 { kq, ks, vq, vs } => {
                    for (new_p, &old_p) in keep_indices.iter().enumerate() {
                        if old_p == new_p || old_p >= alloc_tok || new_p >= alloc_tok {
                            continue;
                        }
                        kq.copy_within(old_p * kvd..(old_p + 1) * kvd, new_p * kvd);
                        ks.copy_within(old_p * kvh..(old_p + 1) * kvh, new_p * kvh);
                        vq.copy_within(old_p * kvd..(old_p + 1) * kvd, new_p * kvd);
                        vs.copy_within(old_p * kvh..(old_p + 1) * kvh, new_p * kvh);
                        for kh in 0..kvh {
                            let off = new_p * kvd + kh * hd;
                            let sc = ks[new_p * kvh + kh];
                            for d in 0..hd {
                                tmp[d] = (kq[off + d] as f32) * sc;
                            }
                            rerotate_k(li, old_p, new_p, &mut tmp[..hd]);
                            ks[new_p * kvh + kh] = quant_head_i8(&tmp[..hd], &mut kq[off..off + hd]);
                        }
                    }
                }
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    for (new_p, &old_p) in keep_indices.iter().enumerate() {
                        if old_p == new_p || old_p >= alloc_tok || new_p >= alloc_tok {
                            continue;
                        }
                        kq.copy_within(old_p * kvd..(old_p + 1) * kvd, new_p * kvd);
                        ks.copy_within(old_p * kvh..(old_p + 1) * kvh, new_p * kvh);
                        vq4.copy_within(old_p * tok_v4..(old_p + 1) * tok_v4, new_p * tok_v4);
                        vs.copy_within(old_p * kvh..(old_p + 1) * kvh, new_p * kvh);
                        vm.copy_within(old_p * kvh..(old_p + 1) * kvh, new_p * kvh);
                        for kh in 0..kvh {
                            let off = new_p * kvd + kh * hd;
                            let sc = ks[new_p * kvh + kh];
                            for d in 0..hd {
                                tmp[d] = (kq[off + d] as f32) * sc;
                            }
                            rerotate_k(li, old_p, new_p, &mut tmp[..hd]);
                            ks[new_p * kvh + kh] = quant_head_i8(&tmp[..hd], &mut kq[off..off + hd]);
                        }
                    }
                }
                KvLayer::NvFp4 { k4, v4, row_bytes } => {
                    let rb = *row_bytes;
                    let tok_b = kvh * rb;
                    for (new_p, &old_p) in keep_indices.iter().enumerate() {
                        if old_p == new_p || old_p >= alloc_tok || new_p >= alloc_tok {
                            continue;
                        }
                        k4.copy_within(old_p * tok_b..(old_p + 1) * tok_b, new_p * tok_b);
                        v4.copy_within(old_p * tok_b..(old_p + 1) * tok_b, new_p * tok_b);
                        for kh in 0..kvh {
                            let off = new_p * tok_b + kh * rb;
                            dequantize_nvfp4_row(&k4[off..off + rb], &mut tmp[..hd]);
                            rerotate_k(li, old_p, new_p, &mut tmp[..hd]);
                            quantize_nvfp4_row(&tmp[..hd], &mut k4[off..off + rb]);
                        }
                    }
                }
            }
        }
    }

    /// Attention-Sink shift: keep `[0..sink)`, drop `drop_n` oldest middle tokens, shift `[sink+drop_n..len)` down.
    pub fn shift_sink(&mut self, sink: usize, drop_n: usize, valid_len: usize) {
        let valid_len = valid_len.min(self.ctx);
        if drop_n == 0 || sink.saturating_add(drop_n) >= valid_len {
            return;
        }
        let src_start = sink + drop_n;
        let keep_tail = valid_len - src_start;
        let n_layers = self.data.len();
        for li in 0..n_layers {
            let (kvh, hd, kvd) = self.layer_geom(li);
            let alloc_tok = self.layer_alloc_tokens(li);
            if kvd == 0 || alloc_tok <= src_start {
                continue;
            }
            let eff_tail = keep_tail.min(alloc_tok - src_start);
            let tok_v4 = kvh * ((hd + 1) / 2);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, v } => {
                    k.copy_within(src_start * kvd..(src_start + eff_tail) * kvd, sink * kvd);
                    v.copy_within(src_start * kvd..(src_start + eff_tail) * kvd, sink * kvd);
                }
                KvLayer::Q8 { kq, ks, vq, vs } => {
                    kq.copy_within(src_start * kvd..(src_start + eff_tail) * kvd, sink * kvd);
                    ks.copy_within(src_start * kvh..(src_start + eff_tail) * kvh, sink * kvh);
                    vq.copy_within(src_start * kvd..(src_start + eff_tail) * kvd, sink * kvd);
                    vs.copy_within(src_start * kvh..(src_start + eff_tail) * kvh, sink * kvh);
                }
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    kq.copy_within(src_start * kvd..(src_start + eff_tail) * kvd, sink * kvd);
                    ks.copy_within(src_start * kvh..(src_start + eff_tail) * kvh, sink * kvh);
                    vq4.copy_within(
                        src_start * tok_v4..(src_start + eff_tail) * tok_v4,
                        sink * tok_v4,
                    );
                    vs.copy_within(src_start * kvh..(src_start + eff_tail) * kvh, sink * kvh);
                    vm.copy_within(src_start * kvh..(src_start + eff_tail) * kvh, sink * kvh);
                }
                KvLayer::NvFp4 { k4, v4, row_bytes } => {
                    let tok_b = kvh * (*row_bytes);
                    k4.copy_within(src_start * tok_b..(src_start + eff_tail) * tok_b, sink * tok_b);
                    v4.copy_within(src_start * tok_b..(src_start + eff_tail) * tok_b, sink * tok_b);
                }
            }
        }
    }

    /// Apply an in-place transform `f(layer_idx, &mut k_head)` to every stored K head in `[start_pos..end_pos)` across all layers
    /// (used to apply inverse RoPE `R(-drop_n)` after Attention Sink shift so relative positions stay exact).
    pub fn transform_k_range(&mut self, start_pos: usize, end_pos: usize, mut f: impl FnMut(usize, &mut [f32])) {
        let end_pos = end_pos.min(self.ctx);
        if start_pos >= end_pos {
            return;
        }
        let mut tmp = Vec::<f32>::new();
        let n_layers = self.data.len();
        for li in 0..n_layers {
            let (kvh, hd, kvd) = self.layer_geom(li);
            let alloc_tok = self.layer_alloc_tokens(li);
            if kvd == 0 || alloc_tok <= start_pos {
                continue;
            }
            let l_end = end_pos.min(alloc_tok);
            tmp.resize(hd, 0.0);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, .. } => {
                    for p in start_pos..l_end {
                        for kh in 0..kvh {
                            let off = p * kvd + kh * hd;
                            f(li, &mut k[off..off + hd]);
                        }
                    }
                }
                KvLayer::Q8 { kq, ks, .. } | KvLayer::K8V4 { kq, ks, .. } => {
                    for p in start_pos..l_end {
                        for kh in 0..kvh {
                            let off = p * kvd + kh * hd;
                            let sc = ks[p * kvh + kh];
                            for d in 0..hd {
                                tmp[d] = (kq[off + d] as f32) * sc;
                            }
                            f(li, &mut tmp[..hd]);
                            ks[p * kvh + kh] = quant_head_i8(&tmp[..hd], &mut kq[off..off + hd]);
                        }
                    }
                }
                KvLayer::NvFp4 { k4, row_bytes, .. } => {
                    let rb = *row_bytes;
                    let tok_b = kvh * rb;
                    for p in start_pos..l_end {
                        for kh in 0..kvh {
                            let off = p * tok_b + kh * rb;
                            dequantize_nvfp4_row(&k4[off..off + rb], &mut tmp[..hd]);
                            f(li, &mut tmp[..hd]);
                            quantize_nvfp4_row(&tmp[..hd], &mut k4[off..off + rb]);
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn quant_head_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    let mut amax = 0.0f32;
    for &v in src {
        if v.is_finite() {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
    }
    let sc = amax / 127.0;
    let isc = if amax > 0.0 { 127.0 / amax } else { 0.0 };
    for i in 0..src.len() {
        let v = if src[i].is_finite() { src[i] } else { 0.0 };
        dst[i] = (v * isc).round().clamp(-127.0, 127.0) as i8;
    }
    sc
}

#[inline]
fn quant_head_q4_asym(src: &[f32], dst: &mut [u8]) -> (f32, f32) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in src {
        if v.is_finite() {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
    }
    if !mn.is_finite() || !mx.is_finite() || src.is_empty() {
        dst.fill(0);
        return (0.0, 0.0);
    }
    let span = mx - mn;
    let sc = span / 15.0;
    let isc = if span > 1e-8 { 15.0 / span } else { 0.0 };
    for j in 0..dst.len() {
        let v0 = src.get(j * 2).copied().filter(|x| x.is_finite()).unwrap_or(mn);
        let v1 = src.get(j * 2 + 1).copied().filter(|x| x.is_finite()).unwrap_or(mn);
        let q0 = ((v0 - mn) * isc).round().clamp(0.0, 15.0) as u8;
        let q1 = ((v1 - mn) * isc).round().clamp(0.0, 15.0) as u8;
        dst[j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
    }
    (sc, mn)
}

// ============================================================================
// NVFP4 (vLLM / Betelgeuse Qwen4 QSA 4.5-bit E2M1 + E4M3fn Scale) Helpers
// ============================================================================
pub const NVFP4_GROUP_SIZE: usize = 16;

/// Signed E2M1 lookup table: bits `2:0` = magnitude `{0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}`,
/// bit `3` = sign (`8..15` negative).
pub const E2M1_F32: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

const fn build_e4m3_decode_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u32;
        let sign = (b >> 7) << 31;
        let exp = (b >> 3) & 0x0F;
        let mant = b & 0x07;
        let bits: u32 = if exp == 15 && mant == 7 {
            sign | 0x7FC0_0000 // NaN
        } else if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal: mant * 2^-9
                let mut m = mant;
                let mut e: u32 = 121; // 127 - 6
                while (m & 0x08) == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x07) << 20)
            }
        } else {
            // Normal: 2^(exp - 7) * (1 + mant / 8)
            sign | ((exp + 120) << 23) | (mant << 20)
        };
        lut[i] = f32::from_bits(bits);
        i += 1;
    }
    lut
}

/// Complete 256-entry OCP FP8 E4M3fn decode LUT (`0x00..=0xff`).
pub const E4M3_DECODE_LUT: [f32; 256] = build_e4m3_decode_lut();

/// Exact per-head row byte length for NVFP4 layout (`hd/2` packed E2M1 nibbles + `hd/16` E4M3fn scales).
/// For `hd = 256`: `128 + 16 = 144` bytes per head (4.5 bpw, 576 bytes per 2-head K+V cell).
#[inline]
pub const fn nvfp4_row_bytes(hd: usize) -> usize {
    (hd + 1) / 2 + (hd + NVFP4_GROUP_SIZE - 1) / NVFP4_GROUP_SIZE
}

/// Encode a non-negative `f32` scale into unsigned OCP FP8 E4M3fn using round-to-nearest-even.
#[inline]
pub fn nvfp4_e4m3_encode(x: f32) -> u8 {
    if !x.is_finite() {
        return 0x7F;
    }
    if x <= 0.0 {
        return 0x00;
    }
    if x >= 448.0 {
        return 0x7E;
    }
    let bits = x.to_bits();
    let f_exp = ((bits >> 23) & 0xFF) as i32;
    let f_mant = bits & 0x7F_FFFF;
    if f_exp >= 121 {
        let mut e_exp = (f_exp - 120) as u32;
        let mut mant = f_mant >> 20;
        let rem = f_mant & 0x0F_FFFF;
        if rem > 0x08_0000 || (rem == 0x08_0000 && (mant & 1) != 0) {
            mant += 1;
            if mant == 8 {
                mant = 0;
                e_exp += 1;
            }
        }
        if e_exp > 15 || (e_exp == 15 && mant >= 7) {
            return 0x7E;
        }
        ((e_exp << 3) | mant) as u8
    } else if f_exp >= 117 {
        let sig = 0x80_0000u32 | f_mant;
        let shift = (141 - f_exp) as u32;
        let mut q = sig >> shift;
        let half = 1u32 << (shift - 1);
        let rem = sig & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        if q >= 8 {
            0x08
        } else {
            q as u8
        }
    } else {
        0x00
    }
}

/// Decode an OCP FP8 E4M3fn byte to `f32` via the 256-entry `E4M3_DECODE_LUT`.
#[inline(always)]
pub fn nvfp4_e4m3_decode(b: u8) -> f32 {
    E4M3_DECODE_LUT[b as usize]
}

#[inline(always)]
fn quant_e2m1_elem(
    v: f32,
    t0: f32,
    t1: f32,
    t2: f32,
    t3: f32,
    t4: f32,
    t5: f32,
    t6: f32,
) -> u8 {
    let a = v.abs();
    let mag = (a > t0) as u8
        + (a >= t1) as u8
        + (a > t2) as u8
        + (a >= t3) as u8
        + (a > t4) as u8
        + (a >= t5) as u8
        + (a > t6) as u8;
    if v < 0.0 {
        mag | 8
    } else {
        mag
    }
}

/// Quantize a single FP32 head row `src[0..hd]` into packed NVFP4 layout in `dst[0..nvfp4_row_bytes(hd)]`:
/// `[0..hd/2)` consecutive packed E2M1 nibbles (`lo = dim 2*i`, `hi = dim 2*i+1`),
/// `[hd/2..hd/2+hd/16)` unsigned E4M3fn group scales (1 per 16 elements). Zero allocations.
#[inline]
pub fn quantize_nvfp4_row(src: &[f32], dst: &mut [u8]) {
    let hd = src.len();
    let nib_bytes = (hd + 1) / 2;
    let n_groups = (hd + NVFP4_GROUP_SIZE - 1) / NVFP4_GROUP_SIZE;
    if hd == 0 || dst.len() < nib_bytes + n_groups {
        return;
    }
    let (nibbles, scales_rest) = dst.split_at_mut(nib_bytes);
    let scales = &mut scales_rest[..n_groups];

    for g in 0..n_groups {
        let base = g * NVFP4_GROUP_SIZE;
        let end = (base + NVFP4_GROUP_SIZE).min(hd);
        let mut amax = 0.0f32;
        let mut finite = true;
        for &v in &src[base..end] {
            if !v.is_finite() {
                finite = false;
                break;
            }
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        if !finite || !amax.is_finite() {
            scales[g] = 0x7F;
            let nb0 = base / 2;
            let nb1 = (end + 1) / 2;
            nibbles[nb0..nb1].fill(0);
            continue;
        }
        let s_raw = (amax / 6.0).clamp(1.0 / 512.0, 448.0);
        let s_byte = nvfp4_e4m3_encode(s_raw);
        scales[g] = s_byte;
        let s = E4M3_DECODE_LUT[s_byte as usize];
        let t0 = 0.25 * s;
        let t1 = 0.75 * s;
        let t2 = 1.25 * s;
        let t3 = 1.75 * s;
        let t4 = 2.50 * s;
        let t5 = 3.50 * s;
        let t6 = 5.00 * s;

        let nb_base = base / 2;
        let pairs = (end - base + 1) / 2;
        for i in 0..pairs {
            let idx0 = base + i * 2;
            let lo = quant_e2m1_elem(src[idx0], t0, t1, t2, t3, t4, t5, t6);
            let hi = if idx0 + 1 < end {
                quant_e2m1_elem(src[idx0 + 1], t0, t1, t2, t3, t4, t5, t6)
            } else {
                0
            };
            nibbles[nb_base + i] = lo | (hi << 4);
        }
    }
}

/// Dequantize a packed NVFP4 head row `src` into FP32 `dst[0..hd]`. Zero allocations.
#[inline]
pub fn dequantize_nvfp4_row(src: &[u8], dst: &mut [f32]) {
    let hd = dst.len();
    let nib_bytes = (hd + 1) / 2;
    let n_groups = (hd + NVFP4_GROUP_SIZE - 1) / NVFP4_GROUP_SIZE;
    if hd == 0 || src.len() < nib_bytes + n_groups {
        return;
    }
    let nibbles = &src[..nib_bytes];
    let scales = &src[nib_bytes..nib_bytes + n_groups];

    for g in 0..n_groups {
        let s = E4M3_DECODE_LUT[scales[g] as usize];
        let base = g * NVFP4_GROUP_SIZE;
        let end = (base + NVFP4_GROUP_SIZE).min(hd);
        let nb_base = base / 2;
        let pairs = (end - base + 1) / 2;
        for i in 0..pairs {
            let b = nibbles[nb_base + i];
            let idx0 = base + i * 2;
            dst[idx0] = E2M1_F32[(b & 0x0F) as usize] * s;
            if idx0 + 1 < end {
                dst[idx0 + 1] = E2M1_F32[(b >> 4) as usize] * s;
            }
        }
    }
}

/// Compute `<q[0..hd], dequant(row)>` directly on packed NVFP4 without allocating or materializing F32.
#[inline]
pub fn dot_f32_nvfp4(q: &[f32], row: &[u8], hd: usize) -> f32 {
    let nib_bytes = (hd + 1) / 2;
    let n_groups = (hd + NVFP4_GROUP_SIZE - 1) / NVFP4_GROUP_SIZE;
    if hd == 0 || q.len() < hd || row.len() < nib_bytes + n_groups {
        return 0.0;
    }
    let nibbles = &row[..nib_bytes];
    let scales = &row[nib_bytes..nib_bytes + n_groups];
    let mut total = 0.0f32;
    let full_groups = hd / NVFP4_GROUP_SIZE;

    for g in 0..full_groups {
        let s = E4M3_DECODE_LUT[scales[g] as usize];
        let qb = &q[g * 16..g * 16 + 16];
        let nb = &nibbles[g * 8..g * 8 + 8];
        let mut acc = 0.0f32;
        for j in 0..8 {
            let b = nb[j];
            acc += qb[j * 2] * E2M1_F32[(b & 0x0F) as usize]
                + qb[j * 2 + 1] * E2M1_F32[(b >> 4) as usize];
        }
        total += acc * s;
    }

    if full_groups < n_groups {
        let g = full_groups;
        let s = E4M3_DECODE_LUT[scales[g] as usize];
        let base = g * NVFP4_GROUP_SIZE;
        let nb_base = base / 2;
        let pairs = (hd - base + 1) / 2;
        let mut acc = 0.0f32;
        for j in 0..pairs {
            let b = nibbles[nb_base + j];
            let idx0 = base + j * 2;
            acc += q[idx0] * E2M1_F32[(b & 0x0F) as usize];
            if idx0 + 1 < hd {
                acc += q[idx0 + 1] * E2M1_F32[(b >> 4) as usize];
            }
        }
        total += acc * s;
    }
    total
}

/// Accumulate `out[0..hd] += w * dequant(row)` directly from packed NVFP4 with zero allocations.
#[inline]
pub fn axpy_nvfp4(out: &mut [f32], w: f32, row: &[u8], hd: usize) {
    if w == 0.0 || hd == 0 {
        return;
    }
    let nib_bytes = (hd + 1) / 2;
    let n_groups = (hd + NVFP4_GROUP_SIZE - 1) / NVFP4_GROUP_SIZE;
    if out.len() < hd || row.len() < nib_bytes + n_groups {
        return;
    }
    let nibbles = &row[..nib_bytes];
    let scales = &row[nib_bytes..nib_bytes + n_groups];
    let full_groups = hd / NVFP4_GROUP_SIZE;

    for g in 0..full_groups {
        let ws = w * E4M3_DECODE_LUT[scales[g] as usize];
        let ob = &mut out[g * 16..g * 16 + 16];
        let nb = &nibbles[g * 8..g * 8 + 8];
        for j in 0..8 {
            let b = nb[j];
            ob[j * 2] += ws * E2M1_F32[(b & 0x0F) as usize];
            ob[j * 2 + 1] += ws * E2M1_F32[(b >> 4) as usize];
        }
    }

    if full_groups < n_groups {
        let g = full_groups;
        let ws = w * E4M3_DECODE_LUT[scales[g] as usize];
        let base = g * NVFP4_GROUP_SIZE;
        let nb_base = base / 2;
        let pairs = (hd - base + 1) / 2;
        for j in 0..pairs {
            let b = nibbles[nb_base + j];
            let idx0 = base + j * 2;
            out[idx0] += ws * E2M1_F32[(b & 0x0F) as usize];
            if idx0 + 1 < hd {
                out[idx0 + 1] += ws * E2M1_F32[(b >> 4) as usize];
            }
        }
    }
}

// ============================================================================
// BasinKvTier: Non-Destructive Paged NVFP4 Cold KV Store + SPHERE_INT4 Index
// ============================================================================
pub const BASIN_BLOCK_TOKENS: usize = 16;

/// Exact online-softmax merge of two unnormalized FlashAttention accumulators `(m_a, l_a, out_a)`
/// and `(m_b, l_b, out_b)`, storing the merged unnormalized result in `out_a` and returning `(m_new, l_new)`.
#[inline]
pub fn merge_flash_states(
    m_a: f32,
    l_a: f32,
    out_a: &mut [f32],
    m_b: f32,
    l_b: f32,
    out_b: &[f32],
) -> (f32, f32) {
    let n = out_a.len().min(out_b.len());
    if l_b <= 0.0 || !m_b.is_finite() {
        return (m_a, l_a);
    }
    if l_a <= 0.0 || !m_a.is_finite() {
        out_a[..n].copy_from_slice(&out_b[..n]);
        return (m_b, l_b);
    }
    let m_new = m_a.max(m_b);
    let wa = (m_a - m_new).exp();
    let wb = (m_b - m_new).exp();
    if wa != 1.0 {
        simd::scale_add_inplace_f32(&mut out_a[..n], wa, 0.0);
    }
    simd::axpy_f32(&mut out_a[..n], &out_b[..n], wb);
    (m_new, l_a * wa + l_b * wb)
}

/// Normalize an unnormalized online-softmax accumulator `out_acc /= l_acc`.
#[inline]
pub fn finalize_online_softmax(l_acc: f32, out_acc: &mut [f32]) {
    if l_acc > 0.0 && l_acc.is_finite() {
        simd::scale_add_inplace_f32(out_acc, 1.0 / l_acc, 0.0);
    }
}

#[derive(Clone, Copy, Debug)]
struct BasinBlockMeta {
    count: u8,
    is_spilled: bool,
    ram_slot: usize,
    file_off: u64,
}

struct BasinLayer {
    blocks: Vec<BasinBlockMeta>,
    /// Head-major packed NVFP4 cold K blocks in RAM: `[ram_blocks * kv_heads * 16 * row_bytes]`
    k_ram: Vec<u8>,
    /// Head-major packed NVFP4 cold V blocks in RAM: `[ram_blocks * kv_heads * 16 * row_bytes]`
    v_ram: Vec<u8>,
    ram_blocks: usize,
    total_tokens: usize,
    /// Packed signed 4-bit `[-7..7]` (biased +8 in `[1..15]`) normalized K centroids: `[blocks * kv_heads * centroid_bytes]`
    centroids_s4: Vec<u8>,
    /// L2 norm of block mean K vector per `(block, kv_head)`
    centroid_norms: Vec<f32>,
    /// Effective score scale `l2_norm / q_l2_norm` per `(block, kv_head)` so `<q, q_s4> * scale ≈ <q, mean_K>`
    centroid_score_scales: Vec<f32>,
    /// Speculative staging buffers (rejected tokens NEVER enter cold blocks or spherical index!)
    pending_k: Vec<f32>,
    pending_v: Vec<f32>,
    pending_count: usize,
}

impl BasinLayer {
    fn new() -> Self {
        Self {
            blocks: Vec::new(),
            k_ram: Vec::new(),
            v_ram: Vec::new(),
            ram_blocks: 0,
            total_tokens: 0,
            centroids_s4: Vec::new(),
            centroid_norms: Vec::new(),
            centroid_score_scales: Vec::new(),
            pending_k: Vec::new(),
            pending_v: Vec::new(),
            pending_count: 0,
        }
    }
}

/// Non-Destructive Paged NVFP4 Cold KV Store with `SPHERE_INT4` Block Index & Speculative Staging.
pub struct BasinKvTier {
    n_layers: usize,
    kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    row_bytes: usize,
    head_block_bytes: usize,
    block_bytes: usize,
    centroid_bytes: usize,
    ram_budget_bytes: usize,
    ram_bytes_used: usize,
    spilled_bytes_used: usize,
    spill_file: Option<std::sync::Mutex<std::fs::File>>,
    spill_next_off: u64,
    layers: Vec<BasinLayer>,
    /// Reusable per-head mean buffer (length `kv_dim`) to guarantee zero hot-path allocations.
    mean_scratch: Vec<f32>,
    /// Reusable disk spill write buffer (length `block_bytes`).
    spill_k_buf: Vec<u8>,
    spill_v_buf: Vec<u8>,
    total_queries: std::sync::atomic::AtomicU64,
    total_blocks_scanned: std::sync::atomic::AtomicU64,
}

impl BasinKvTier {
    pub fn new(layers: usize, kv_heads: usize, head_dim: usize, ram_budget_bytes: usize) -> Self {
        Self::with_spill_path(layers, kv_heads, head_dim, ram_budget_bytes, None)
    }

    pub fn with_spill_path(
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        ram_budget_bytes: usize,
        spill_path: Option<&std::path::Path>,
    ) -> Self {
        let kv_dim = kv_heads * head_dim;
        let row_bytes = nvfp4_row_bytes(head_dim);
        let head_block_bytes = BASIN_BLOCK_TOKENS * row_bytes;
        let block_bytes = kv_heads * head_block_bytes;
        let centroid_bytes = (head_dim + 1) / 2;
        let spill_file = spill_path.and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(p)
                .ok()
                .map(std::sync::Mutex::new)
        });
        let mut layer_vec = Vec::with_capacity(layers);
        for _ in 0..layers {
            layer_vec.push(BasinLayer::new());
        }
        Self {
            n_layers: layers,
            kv_heads,
            head_dim,
            kv_dim,
            row_bytes,
            head_block_bytes,
            block_bytes,
            centroid_bytes,
            ram_budget_bytes,
            ram_bytes_used: 0,
            spilled_bytes_used: 0,
            spill_file,
            spill_next_off: 0,
            layers: layer_vec,
            mean_scratch: vec![0.0f32; kv_dim],
            spill_k_buf: Vec::new(),
            spill_v_buf: Vec::new(),
            total_queries: std::sync::atomic::AtomicU64::new(0),
            total_blocks_scanned: std::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Pre-reserve RAM block, centroid, and staging capacity per layer so hot-path demotion
    /// and speculative staging perform zero reallocations.
    pub fn reserve_blocks(&mut self, blocks_per_layer: usize, pending_tokens_cap: usize) {
        for l in &mut self.layers {
            l.blocks.reserve(blocks_per_layer);
            l.k_ram.reserve(blocks_per_layer * self.block_bytes);
            l.v_ram.reserve(blocks_per_layer * self.block_bytes);
            l.centroids_s4
                .reserve(blocks_per_layer * self.kv_heads * self.centroid_bytes);
            l.centroid_norms.reserve(blocks_per_layer * self.kv_heads);
            l.centroid_score_scales
                .reserve(blocks_per_layer * self.kv_heads);
            l.pending_k.reserve(pending_tokens_cap * self.kv_dim);
            l.pending_v.reserve(pending_tokens_cap * self.kv_dim);
        }
    }

    /// Quantize a single `<= 16`-token chunk into NVFP4 + `SPHERE_INT4` centroid (zero-alloc once reserved).
    fn demote_single_chunk(&mut self, layer: usize, k_rows: &[f32], v_rows: &[f32], count: usize) {
        if layer >= self.n_layers || count == 0 || self.kv_dim == 0 {
            return;
        }
        let c = count.min(BASIN_BLOCK_TOKENS);
        let need_floats = c * self.kv_dim;
        if k_rows.len() < need_floats || v_rows.len() < need_floats {
            return;
        }

        // 1. Compute per-head mean K vector in pre-allocated `mean_scratch`
        self.mean_scratch.fill(0.0);
        for t in 0..c {
            let row = &k_rows[t * self.kv_dim..(t + 1) * self.kv_dim];
            for d in 0..self.kv_dim {
                let x = row[d];
                if x.is_finite() {
                    self.mean_scratch[d] += x;
                }
            }
        }
        let inv_c = 1.0 / (c as f32);
        for x in &mut self.mean_scratch {
            *x *= inv_c;
        }

        let need_spill = self.ram_budget_bytes > 0
            && self.spill_file.is_some()
            && self.ram_bytes_used.saturating_add(self.block_bytes * 2) > self.ram_budget_bytes;

        let l = &mut self.layers[layer];

        // 2. Append SPHERE_INT4 centroid (signed [-7..7] biased +8 nibbles + L2 norm + score scale)
        let cent_start = l.centroids_s4.len();
        l.centroids_s4
            .resize(cent_start + self.kv_heads * self.centroid_bytes, 0);
        for kh in 0..self.kv_heads {
            let mvec = &self.mean_scratch[kh * self.head_dim..(kh + 1) * self.head_dim];
            let mut amax = 0.0f32;
            for &v in mvec {
                let a = v.abs();
                if a.is_finite() && a > amax {
                    amax = a;
                }
            }
            let l2_norm = if amax > 0.0 && amax.is_finite() {
                let inv_a = 1.0 / amax;
                let mut l2_sq = 0.0f32;
                for &v in mvec {
                    if v.is_finite() {
                        let s = v * inv_a;
                        l2_sq += s * s;
                    }
                }
                let n = l2_sq.sqrt() * amax;
                if n.is_finite() { n } else { 0.0 }
            } else {
                0.0
            };
            let inv_amax = if amax > 1e-12 && amax.is_finite() { 7.0 / amax } else { 0.0 };
            let c_dst = &mut l.centroids_s4
                [cent_start + kh * self.centroid_bytes..cent_start + (kh + 1) * self.centroid_bytes];
            let mut q_l2_sq = 0.0f32;
            for j in 0..self.centroid_bytes {
                let d0 = j * 2;
                let q0 = (mvec[d0] * inv_amax).round().clamp(-7.0, 7.0) as i8;
                q_l2_sq += (q0 as f32) * (q0 as f32);
                let q1 = if d0 + 1 < self.head_dim {
                    let qv = (mvec[d0 + 1] * inv_amax).round().clamp(-7.0, 7.0) as i8;
                    q_l2_sq += (qv as f32) * (qv as f32);
                    qv
                } else {
                    0i8
                };
                c_dst[j] = ((q0 + 8) as u8 & 0x0F) | (((q1 + 8) as u8 & 0x0F) << 4);
            }
            let q_l2 = q_l2_sq.sqrt();
            let score_scale = if q_l2 > 1e-12 && l2_norm > 1e-12 && l2_norm.is_finite() {
                let ss = l2_norm / q_l2;
                if ss.is_finite() { ss } else { 0.0 }
            } else {
                0.0
            };
            l.centroid_norms.push(l2_norm);
            l.centroid_score_scales.push(score_scale);
        }

        // 3. Quantize K/V rows in head-major order into RAM or spill file
        if need_spill {
            self.spill_k_buf.resize(self.block_bytes, 0);
            self.spill_v_buf.resize(self.block_bytes, 0);
            for kh in 0..self.kv_heads {
                let h_off = kh * self.head_block_bytes;
                for t in 0..c {
                    let src_off = t * self.kv_dim + kh * self.head_dim;
                    let dst_off = h_off + t * self.row_bytes;
                    quantize_nvfp4_row(
                        &k_rows[src_off..src_off + self.head_dim],
                        &mut self.spill_k_buf[dst_off..dst_off + self.row_bytes],
                    );
                    quantize_nvfp4_row(
                        &v_rows[src_off..src_off + self.head_dim],
                        &mut self.spill_v_buf[dst_off..dst_off + self.row_bytes],
                    );
                }
            }
            let file_off = self.spill_next_off;
            let mut wrote = false;
            if let Some(ref mtx) = self.spill_file {
                if let Ok(mut f) = mtx.lock() {
                    use std::io::{Seek, SeekFrom, Write};
                    if f.seek(SeekFrom::Start(file_off)).is_ok()
                        && f.write_all(&self.spill_k_buf).is_ok()
                        && f.write_all(&self.spill_v_buf).is_ok()
                    {
                        wrote = true;
                    }
                }
            }
            if wrote {
                self.spill_next_off += (self.block_bytes * 2) as u64;
                self.spilled_bytes_used += self.block_bytes * 2;
                l.blocks.push(BasinBlockMeta {
                    count: c as u8,
                    is_spilled: true,
                    ram_slot: 0,
                    file_off,
                });
                l.total_tokens += c;
                return;
            }
        }

        let ram_slot = l.ram_blocks;
        let k_off = ram_slot * self.block_bytes;
        let v_off = ram_slot * self.block_bytes;
        l.k_ram.resize(k_off + self.block_bytes, 0);
        l.v_ram.resize(v_off + self.block_bytes, 0);
        for kh in 0..self.kv_heads {
            let h_off = kh * self.head_block_bytes;
            for t in 0..c {
                let src_off = t * self.kv_dim + kh * self.head_dim;
                let dst_off = h_off + t * self.row_bytes;
                quantize_nvfp4_row(
                    &k_rows[src_off..src_off + self.head_dim],
                    &mut l.k_ram[k_off + dst_off..k_off + dst_off + self.row_bytes],
                );
                quantize_nvfp4_row(
                    &v_rows[src_off..src_off + self.head_dim],
                    &mut l.v_ram[v_off + dst_off..v_off + dst_off + self.row_bytes],
                );
            }
        }
        l.ram_blocks += 1;
        l.blocks.push(BasinBlockMeta {
            count: c as u8,
            is_spilled: false,
            ram_slot,
            file_off: 0,
        });
        l.total_tokens += c;
        self.ram_bytes_used += self.block_bytes * 2;
    }

    /// Demote `count` contiguous K/V token rows (`[count * kv_dim]` each) into cold NVFP4 blocks
    /// (split into `BASIN_BLOCK_TOKENS = 16` blocks, supporting partial tail blocks).
    pub fn demote_block(&mut self, layer: usize, k_rows: &[f32], v_rows: &[f32], count: usize) {
        if layer >= self.n_layers || count == 0 || self.kv_dim == 0 {
            return;
        }
        let max_c = (k_rows.len() / self.kv_dim).min(v_rows.len() / self.kv_dim);
        let total = count.min(max_c);
        let mut off = 0usize;
        while off < total {
            let chunk = (total - off).min(BASIN_BLOCK_TOKENS);
            let f0 = off * self.kv_dim;
            let f1 = (off + chunk) * self.kv_dim;
            self.demote_single_chunk(layer, &k_rows[f0..f1], &v_rows[f0..f1], chunk);
            off += chunk;
        }
    }

    /// Stage speculative draft K/V rows (`[count * kv_dim]`) without modifying cold blocks or centroids.
    pub fn stage_pending(&mut self, layer: usize, k_rows: &[f32], v_rows: &[f32], count: usize) {
        if layer >= self.n_layers || count == 0 || self.kv_dim == 0 {
            return;
        }
        let max_c = (k_rows.len() / self.kv_dim).min(v_rows.len() / self.kv_dim);
        let c = count.min(max_c);
        if c == 0 {
            return;
        }
        let n_floats = c * self.kv_dim;
        let l = &mut self.layers[layer];
        l.pending_k.extend_from_slice(&k_rows[..n_floats]);
        l.pending_v.extend_from_slice(&v_rows[..n_floats]);
        l.pending_count += c;
    }

    /// Commit the first `accepted` staged speculative tokens across all layers into cold NVFP4 blocks,
    /// discarding all rejected draft tokens so they NEVER pollute the cold basin or spherical index.
    pub fn commit_pending(&mut self, accepted: usize) {
        for li in 0..self.n_layers {
            let take = accepted.min(self.layers[li].pending_count);
            if take > 0 {
                // Temporarily swap pending buffers out to avoid borrow conflict & zero allocation!
                let pk = std::mem::take(&mut self.layers[li].pending_k);
                let pv = std::mem::take(&mut self.layers[li].pending_v);
                self.layers[li].pending_count = 0;
                self.demote_block(li, &pk, &pv, take);
                // Put cleared buffers back with capacity intact
                let mut pk = pk;
                let mut pv = pv;
                pk.clear();
                pv.clear();
                self.layers[li].pending_k = pk;
                self.layers[li].pending_v = pv;
            } else {
                self.layers[li].pending_k.clear();
                self.layers[li].pending_v.clear();
                self.layers[li].pending_count = 0;
            }
        }
    }

    /// Roll back all staged speculative tokens across all layers in O(1) without deallocating.
    pub fn rollback_pending(&mut self) {
        for l in &mut self.layers {
            l.pending_k.clear();
            l.pending_v.clear();
            l.pending_count = 0;
        }
    }

    #[inline]
    pub fn pending_tokens(&self, layer: usize) -> usize {
        self.layers.get(layer).map(|l| l.pending_count).unwrap_or(0)
    }

    #[inline]
    fn score_sphere_int4(q: &[f32], cent_s4: &[u8], hd: usize, score_scale: f32) -> f32 {
        if score_scale == 0.0 {
            return 0.0;
        }
        let cb = (hd + 1) / 2;
        let mut acc = 0.0f32;
        let pairs = hd / 2;
        for j in 0..pairs {
            let b = cent_s4[j];
            let q0 = ((b & 0x0F) as i32 - 8) as f32;
            let q1 = ((b >> 4) as i32 - 8) as f32;
            acc += q[j * 2] * q0 + q[j * 2 + 1] * q1;
        }
        if pairs < cb {
            let b = cent_s4[pairs];
            let q0 = ((b & 0x0F) as i32 - 8) as f32;
            acc += q[pairs * 2] * q0;
        }
        acc * score_scale
    }

    /// Score all cold block `SPHERE_INT4` centroids for `(layer, kv_head)` against `q`,
    /// writing up to `top_k` block indices into caller's reusable `out_blocks` buffer (zero alloc for `top_k <= 128`!).
    /// Always retains anchor block `0` and orders selected blocks by descending centroid score.
    pub fn select_top_blocks(
        &self,
        layer: usize,
        kv_head: usize,
        q: &[f32],
        top_k: usize,
        out_blocks: &mut Vec<usize>,
    ) {
        out_blocks.clear();
        if layer >= self.n_layers || kv_head >= self.kv_heads || q.len() < self.head_dim || top_k == 0 {
            return;
        }
        let l = &self.layers[layer];
        let n_blocks = l.blocks.len();
        if n_blocks == 0 {
            return;
        }
        self.total_queries
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.total_blocks_scanned
            .fetch_add(n_blocks as u64, std::sync::atomic::Ordering::Relaxed);

        let k_keep = top_k.min(n_blocks);
        let blk_cent_stride = self.kv_heads * self.centroid_bytes;
        let kh_cent_off = kv_head * self.centroid_bytes;

        let score_block = |b: usize| -> f32 {
            let c0 = b * blk_cent_stride + kh_cent_off;
            let s = l.centroid_score_scales[b * self.kv_heads + kv_head];
            let sc = Self::score_sphere_int4(
                &q[..self.head_dim],
                &l.centroids_s4[c0..c0 + self.centroid_bytes],
                self.head_dim,
                s,
            );
            if sc.is_finite() { sc } else { f32::NEG_INFINITY }
        };

        let anchor_score = score_block(0);
        if k_keep == 1 {
            out_blocks.push(0);
            return;
        }

        // Stack-resident zero-allocation top-K selector for top_k <= 128
        const STACK_CAP: usize = 128;
        if k_keep <= STACK_CAP {
            let non_anchor_cap = k_keep - 1;
            let mut top: [(usize, f32); STACK_CAP] = [(0, f32::NEG_INFINITY); STACK_CAP];
            let mut len = 0usize;
            let mut min_idx = 0usize;
            let mut min_val = f32::INFINITY;

            for b in 1..n_blocks {
                let sc = score_block(b);
                if len < non_anchor_cap {
                    top[len] = (b, sc);
                    if sc < min_val {
                        min_val = sc;
                        min_idx = len;
                    }
                    len += 1;
                } else if sc > min_val {
                    top[min_idx] = (b, sc);
                    // Recompute minimum in small stack slice
                    min_idx = 0;
                    min_val = top[0].1;
                    for i in 1..len {
                        if top[i].1 < min_val {
                            min_val = top[i].1;
                            min_idx = i;
                        }
                    }
                }
            }
            // Append guaranteed anchor block 0
            top[len] = (0, anchor_score);
            len += 1;
            // Sort descending by score so highest-scoring (needle) blocks appear at rank 0
            top[..len].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(blk_idx, _) in &top[..len] {
                out_blocks.push(blk_idx);
            }
            return;
        }

        // Fallback for very large top_k > 128
        let mut all: Vec<(usize, f32)> = (1..n_blocks).map(|b| (b, score_block(b))).collect();
        let non_anchor = k_keep - 1;
        if all.len() > non_anchor {
            all.select_nth_unstable_by(non_anchor, |a, b| b.1.total_cmp(&a.1));
            all.truncate(non_anchor);
        }
        all.push((0, anchor_score));
        all.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        for (blk_idx, _) in all {
            out_blocks.push(blk_idx);
        }
    }

    /// Run exact FlashAttention online-softmax accumulation over `selected_blocks` of cold NVFP4 KV
    /// for `(layer, kv_head)`, seamlessly updating the caller's unnormalized `(m_acc, l_acc, out_acc)` state!
    /// Returns the total number of cold tokens attended. Zero heap allocations for RAM blocks (and for spilled
    /// blocks when `head_block_bytes <= 4096`, i.e., `head_dim <= 256`).
    pub fn attend_cold_selected(
        &self,
        layer: usize,
        kv_head: usize,
        q: &[f32],
        scale: f32,
        softcap: f32,
        selected_blocks: &[usize],
        m_acc: &mut f32,
        l_acc: &mut f32,
        out_acc: &mut [f32],
    ) -> usize {
        if layer >= self.n_layers
            || kv_head >= self.kv_heads
            || q.len() < self.head_dim
            || out_acc.len() < self.head_dim
        {
            return 0;
        }
        let l = &self.layers[layer];
        let hd = self.head_dim;
        let rb = self.row_bytes;
        let hb = self.head_block_bytes;
        let mut tile_s = [0.0f32; BASIN_BLOCK_TOKENS];
        let mut k_stack = [0u8; 4096];
        let mut v_stack = [0u8; 4096];
        let mut k_heap = Vec::<u8>::new();
        let mut v_heap = Vec::<u8>::new();
        let mut attended = 0usize;

        for &blk_idx in selected_blocks {
            let meta = match l.blocks.get(blk_idx) {
                Some(&m) => m,
                None => continue,
            };
            let count = meta.count as usize;
            if count == 0 {
                continue;
            }
            let (k_slice, v_slice): (&[u8], &[u8]) = if !meta.is_spilled {
                let base = meta.ram_slot * self.block_bytes + kv_head * hb;
                (&l.k_ram[base..base + count * rb], &l.v_ram[base..base + count * rb])
            } else {
                let need = count * rb;
                let (kb, vb): (&mut [u8], &mut [u8]) = if need <= k_stack.len() {
                    (&mut k_stack[..need], &mut v_stack[..need])
                } else {
                    k_heap.resize(need, 0);
                    v_heap.resize(need, 0);
                    (&mut k_heap[..need], &mut v_heap[..need])
                };
                let mut ok = false;
                if let Some(ref mtx) = self.spill_file {
                    if let Ok(mut f) = mtx.lock() {
                        use std::io::{Read, Seek, SeekFrom};
                        let k_off = meta.file_off + (kv_head * hb) as u64;
                        let v_off = meta.file_off + self.block_bytes as u64 + (kv_head * hb) as u64;
                        if f.seek(SeekFrom::Start(k_off)).is_ok()
                            && f.read_exact(kb).is_ok()
                            && f.seek(SeekFrom::Start(v_off)).is_ok()
                            && f.read_exact(vb).is_ok()
                        {
                            ok = true;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                (&*kb, &*vb)
            };

            let mut m_tile = f32::NEG_INFINITY;
            for j in 0..count {
                let mut s = dot_f32_nvfp4(&q[..hd], &k_slice[j * rb..(j + 1) * rb], hd) * scale;
                if softcap > 0.0 {
                    s = (s / softcap).tanh() * softcap;
                }
                tile_s[j] = s;
                if s > m_tile {
                    m_tile = s;
                }
            }
            let m_new = (*m_acc).max(m_tile);
            if m_new > *m_acc && *l_acc > 0.0 {
                let alpha = (*m_acc - m_new).exp();
                simd::scale_add_inplace_f32(&mut out_acc[..hd], alpha, 0.0);
                *l_acc *= alpha;
            }
            *m_acc = m_new;
            *l_acc += simd::exp_sub_max_sum_inplace(&mut tile_s[..count], *m_acc);
            for j in 0..count {
                let p = tile_s[j];
                if p > 1e-12 {
                    axpy_nvfp4(&mut out_acc[..hd], p, &v_slice[j * rb..(j + 1) * rb], hd);
                }
            }
            attended += count;
        }
        attended
    }

    /// Number of cold tokens archived (max across layers; equal to archived sequence length when balanced).
    #[inline]
    pub fn cold_tokens(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.total_tokens)
            .max()
            .unwrap_or(0)
    }

    #[inline]
    pub fn cold_tokens_layer(&self, layer: usize) -> usize {
        self.layers.get(layer).map(|l| l.total_tokens).unwrap_or(0)
    }

    #[inline]
    pub fn cold_blocks_layer(&self, layer: usize) -> usize {
        self.layers.get(layer).map(|l| l.blocks.len()).unwrap_or(0)
    }

    /// Total NVFP4 cold KV payload bytes (RAM + spilled).
    #[inline]
    pub fn cold_bytes(&self) -> usize {
        self.ram_bytes_used + self.spilled_bytes_used
    }

    #[inline]
    pub fn ram_bytes(&self) -> usize {
        self.ram_bytes_used
    }

    #[inline]
    pub fn spilled_bytes(&self) -> usize {
        self.spilled_bytes_used
    }

    /// Total `SPHERE_INT4` centroid index bytes across all layers.
    #[inline]
    pub fn index_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.centroids_s4.len()
                    + (l.centroid_norms.len() + l.centroid_score_scales.len()) * 4
            })
            .sum()
    }

    #[inline]
    pub fn total_queries(&self) -> u64 {
        self.total_queries
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    #[inline]
    pub fn total_blocks_scanned(&self) -> u64 {
        self.total_blocks_scanned
            .load(std::sync::atomic::Ordering::Relaxed)
    }
}

// ============================================================================
// Canonical Sampling Chain + Stateless Counter-Based Philox4x32 PRNG
// ============================================================================
#[derive(Clone, Debug)]
pub struct SampleParams {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
    pub stop_strings: Vec<String>,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            seed: 42,
            stop_strings: Vec::new(),
        }
    }
}

/// Stateless Philox-style counter PRNG returning uniform `f32` in `[0, 1)` keyed by `(seed, step)`.
#[inline]
pub fn philox_uniform(seed: u64, step: u64) -> f32 {
    let mut c0 = (step as u32).wrapping_mul(0x9E37_79B9);
    let mut c1 = ((step >> 32) as u32).wrapping_add(0xBB67_AE85);
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    for _ in 0..7 {
        let prod = (c0 as u64).wrapping_mul(0xD251_1F53);
        let hi = (prod >> 32) as u32;
        let lo = prod as u32;
        c0 = hi ^ k0 ^ c1;
        c1 = lo ^ k1;
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
    }
    let bits = c0 ^ c1;
    ((bits >> 8) as f32) * (1.0 / 16_777_216.0)
}

/// Sample next token from `logits` using canonical order:
/// `repeat_penalty (reply window) -> greedy OR (top_k -> min_p -> top_p -> temperature -> Philox)`.
pub fn sample_next(
    logits: &[f32],
    reply_history: &[usize],
    params: &SampleParams,
    step_idx: u64,
) -> usize {
    let v_len = logits.len();
    if v_len == 0 {
        return 0;
    }

    let temp_greedy = !params.temperature.is_finite() || params.temperature <= 0.0;
    let rp_active = params.repeat_last_n > 0
        && params.repeat_penalty.is_finite()
        && params.repeat_penalty > 0.0
        && (params.repeat_penalty - 1.0).abs() >= 1e-4
        && !reply_history.is_empty();

    // Fast path: pure greedy with no repeat penalty (zero allocation + AVX2 argmax)
    if temp_greedy && !rp_active {
        let idx = simd::argmax_f32(logits);
        if logits[idx].is_finite() {
            return idx;
        }
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &val) in logits.iter().enumerate() {
            if val.is_finite() && val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        return best_i;
    }

    // Zero-allocation thread-local scratch for `rp_ov` and `cands` (zero per-token heap churn!).
    thread_local! {
        static SAMPLE_SCRATCH: std::cell::RefCell<(Vec<(usize, f32)>, Vec<(usize, f32)>)> =
            const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
    }
    let (rp_ov, cands) = SAMPLE_SCRATCH.with(|cell| {
        if let Ok(mut b) = cell.try_borrow_mut() {
            let mut r = std::mem::take(&mut b.0);
            let mut c = std::mem::take(&mut b.1);
            r.clear();
            c.clear();
            (r, c)
        } else {
            (Vec::new(), Vec::new())
        }
    });
    struct SampleScratchReturn(Vec<(usize, f32)>, Vec<(usize, f32)>);
    impl Drop for SampleScratchReturn {
        fn drop(&mut self) {
            if self.0.capacity() > 4096 {
                self.0 = Vec::with_capacity(256);
            }
            if self.1.capacity() > 8192 {
                self.1 = Vec::with_capacity(1024);
            }
            SAMPLE_SCRATCH.with(|cell| {
                if let Ok(mut b) = cell.try_borrow_mut() {
                    if b.0.capacity() == 0 {
                        b.0 = std::mem::take(&mut self.0);
                    }
                    if b.1.capacity() == 0 {
                        b.1 = std::mem::take(&mut self.1);
                    }
                }
            });
        }
    }
    let mut scratch_guard = SampleScratchReturn(rp_ov, cands);
    let (rp_ov, cands) = (&mut scratch_guard.0, &mut scratch_guard.1);
    if rp_active {
        let start = reply_history.len().saturating_sub(params.repeat_last_n);
        let rp = params.repeat_penalty;
        rp_ov.reserve(reply_history.len() - start);
        for &tok in &reply_history[start..] {
            if tok < v_len {
                rp_ov.push((tok, 0.0));
            }
        }
        rp_ov.sort_unstable_by_key(|&(t, _)| t);
        rp_ov.dedup_by_key(|e| e.0);
        for entry in rp_ov.iter_mut() {
            let v = logits[entry.0];
            entry.1 = if v.is_finite() {
                if v > 0.0 { v / rp } else { v * rp }
            } else {
                v
            };
        }
    }

    // Helper: read effective logit with O(1) cursor over sorted `rp_ov`
    let eval_logit = |i: usize, raw: f32, ov: &[(usize, f32)], cur: &mut usize| -> f32 {
        while *cur < ov.len() && ov[*cur].0 < i {
            *cur += 1;
        }
        if *cur < ov.len() && ov[*cur].0 == i {
            ov[*cur].1
        } else {
            raw
        }
    };

    if temp_greedy {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        let mut cur = 0usize;
        for (i, &raw) in logits.iter().enumerate() {
            let val = eval_logit(i, raw, &rp_ov, &mut cur);
            if val.is_finite() && val > best_v {
                best_v = val;
                best_i = i;
            }
        }
        return best_i;
    }

    let temp = params.temperature.max(1e-4);
    let inv_t = 1.0 / temp;
    let min_p_active = params.min_p.is_finite() && params.min_p > 0.0;
    let mut best_finite = 0usize;
    let mut best_finite_v = f32::NEG_INFINITY;
    let min_p_cut = if min_p_active {
        let mut max_l = f32::NEG_INFINITY;
        if rp_ov.is_empty() {
            let idx = simd::argmax_f32(logits);
            if logits[idx].is_finite() {
                max_l = logits[idx];
                best_finite = idx;
                best_finite_v = max_l;
            } else {
                for (i, &v) in logits.iter().enumerate() {
                    if v.is_finite() && v > max_l {
                        max_l = v;
                        best_finite = i;
                        best_finite_v = v;
                    }
                }
            }
        } else {
            let mut cur = 0usize;
            for (i, &raw) in logits.iter().enumerate() {
                let v = eval_logit(i, raw, &rp_ov, &mut cur);
                if v.is_finite() && v > max_l {
                    max_l = v;
                    best_finite = i;
                    best_finite_v = v;
                }
            }
        }
        if !max_l.is_finite() {
            return 0;
        }
        if params.min_p >= 1.0 {
            max_l
        } else {
            max_l + params.min_p.ln() * temp
        }
    } else {
        f32::NEG_INFINITY
    };

    // Bounded single-pass top-k candidate scan (eliminates Pass-1 double-scan when min_p == 0!)
    let k = if params.top_k > 0 {
        params.top_k.min(v_len)
    } else {
        v_len
    };
    let cap_hi = if k < 1024 { (k * 2).max(64) } else { 1024 };
    if cands.capacity() < cap_hi {
        cands.reserve(cap_hi - cands.capacity());
    }
    let mut thresh = min_p_cut;
    let mut cur = 0usize;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if rp_ov.is_empty() {
            raw
        } else {
            eval_logit(i, raw, &rp_ov, &mut cur)
        };
        if v.is_finite() {
            if !min_p_active && v > best_finite_v {
                best_finite_v = v;
                best_finite = i;
            }
            if v >= thresh {
                cands.push((i, v));
                if k < 1024 && cands.len() >= cap_hi {
                    cands.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
                    cands.truncate(k);
                    let kth_min = cands.iter().map(|c| c.1).fold(f32::INFINITY, f32::min);
                    if kth_min > thresh {
                        thresh = kth_min;
                    }
                }
            }
        }
    }
    if cands.is_empty() {
        return best_finite;
    }
    if cands.len() > k {
        cands.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
        cands.truncate(k);
    }
    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    // Softmax over kept candidates
    let m = cands[0].1;
    let mut sum_p = 0.0f32;
    for c in cands.iter_mut() {
        let p = ((c.1 - m) * inv_t).exp();
        c.1 = p;
        sum_p += p;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return cands[0].0;
    }
    for c in cands.iter_mut() {
        c.1 /= sum_p;
    }

    // Top-p nucleus truncation (keeping at least 1 token)
    if params.top_p > 0.0 && params.top_p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = cands.len();
        for (idx, c) in cands.iter().enumerate() {
            cum += c.1;
            if cum >= params.top_p {
                keep = idx + 1;
                break;
            }
        }
        cands.truncate(keep.max(1));
        let renorm: f32 = cands.iter().map(|c| c.1).sum();
        if renorm > 0.0 {
            for c in cands.iter_mut() {
                c.1 /= renorm;
            }
        }
    }

    let u = philox_uniform(params.seed, step_idx);
    let mut acc = 0.0f32;
    for &(id, p) in cands.iter() {
        if p > 0.0 {
            acc += p;
            if u < acc {
                return id;
            }
        }
    }
    cands.last().map(|c| c.0).unwrap_or(0)
}

// ============================================================================
// Zero-Weight Multi-Strategy Speculative Drafter (3-Gram + 6-Gram + Cursor + Dinkelbach)
// ============================================================================
const NGRAM_TABLE_SZ: usize = 4096;
const NGRAM_WAYS: usize = 8;

#[derive(Clone)]
struct NgramSlot {
    keys: [u64; NGRAM_WAYS],
    pos: [u32; NGRAM_WAYS],
    write_idx: u8,
}

impl Default for NgramSlot {
    fn default() -> Self {
        Self {
            keys: [0; NGRAM_WAYS],
            pos: [0; NGRAM_WAYS],
            write_idx: 0,
        }
    }
}

pub struct SuffixDrafter {
    t3: Vec<NgramSlot>,
    t6: Vec<NgramSlot>,
    tokens: Vec<usize>,
    cursor_hint: Option<usize>,
    /// EMA acceptance rate for Dinkelbach window sizing
    ema_accept: f32,
    consecutive_misses: u32,
    cooldown: u32,
    pub total_proposed: usize,
    pub total_accepted: usize,
}

impl SuffixDrafter {
    pub fn new() -> Self {
        Self {
            t3: vec![NgramSlot::default(); NGRAM_TABLE_SZ],
            t6: vec![NgramSlot::default(); NGRAM_TABLE_SZ],
            tokens: Vec::with_capacity(4096),
            cursor_hint: None,
            ema_accept: 0.45,
            consecutive_misses: 0,
            cooldown: 0,
            total_proposed: 0,
            total_accepted: 0,
        }
    }

    /// Reset drafter state in-place without reallocating the ~850 KB n-gram tables.
    pub fn reset(&mut self) {
        self.t3.fill(NgramSlot::default());
        self.t6.fill(NgramSlot::default());
        self.tokens.clear();
        self.cursor_hint = None;
        self.ema_accept = 0.45;
        self.consecutive_misses = 0;
        self.cooldown = 0;
        self.total_proposed = 0;
        self.total_accepted = 0;
    }

    #[inline]
    fn hash3(a: usize, b: usize, c: usize) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27) ^ (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)).max(1)
    }

    #[inline]
    fn hash6(s: &[usize]) -> u64 {
        let mut h = 0x1234_5678_9ABC_DEF0u64;
        for &t in s {
            h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (t as u64);
            h ^= h >> 29;
        }
        h.max(1)
    }

    pub fn push_token(&mut self, tok: usize) {
        self.tokens.push(tok);
        let n = self.tokens.len();
        if n >= 3 {
            let h = Self::hash3(self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]);
            let slot = &mut self.t3[(h as usize) & (NGRAM_TABLE_SZ - 1)];
            let wi = (slot.write_idx as usize) & (NGRAM_WAYS - 1);
            slot.keys[wi] = h;
            slot.pos[wi] = n as u32; // index of NEXT token following the 3-gram
            slot.write_idx = slot.write_idx.wrapping_add(1);
        }
        if n >= 6 {
            let h = Self::hash6(&self.tokens[n - 6..n]);
            let slot = &mut self.t6[(h as usize) & (NGRAM_TABLE_SZ - 1)];
            let wi = (slot.write_idx as usize) & (NGRAM_WAYS - 1);
            slot.keys[wi] = h;
            slot.pos[wi] = n as u32;
            slot.write_idx = slot.write_idx.wrapping_add(1);
        }
    }

    pub fn ingest(&mut self, toks: &[usize]) {
        for &t in toks {
            self.push_token(t);
        }
    }

    /// Cost-optimal draft width `k` (0..=8) based on EMA acceptance (Dinkelbach renewal-reward),
    /// aligned with our M<=8 register-level AVX2 weight-reuse verification tile!
    fn optimal_window(&self) -> usize {
        if self.cooldown > 0 {
            return 0;
        }
        if self.ema_accept >= 0.85 {
            8
        } else if self.ema_accept >= 0.70 {
            6
        } else if self.ema_accept >= 0.45 {
            4
        } else if self.ema_accept >= 0.22 {
            2
        } else {
            0
        }
    }

    /// Propose up to `max_k` zero-cost speculative tokens from cursor hint, 6-gram, or 3-gram index.
    pub fn propose(&mut self, max_k: usize) -> Vec<usize> {
        if self.cooldown > 0 {
            self.cooldown -= 1;
            if self.cooldown == 0 {
                // Re-enable probing after cooldown so EMA can recover instead of staying disabled permanently
                self.ema_accept = self.ema_accept.max(0.25);
            }
            return Vec::new();
        }
        let cap = max_k.min(self.optimal_window());
        if cap == 0 || self.tokens.len() < 8 {
            return Vec::new();
        }
        let n = self.tokens.len();

        // 1. O(1) Cursor continuation hint from previous speculative hit (accounts for bonus token advance)
        if let Some(mut cp) = self.cursor_hint {
            if cp >= 2
                && cp + 1 < n.saturating_sub(1)
                && self.tokens[cp] == self.tokens[n - 1]
                && self.tokens[cp - 1] == self.tokens[n - 2]
            {
                cp += 1;
            }
            if cp >= 3 && cp < n.saturating_sub(2)
                && self.tokens[cp - 1] == self.tokens[n - 1]
                && self.tokens[cp - 2] == self.tokens[n - 2]
            {
                let avail = (n - 1 - cp).min(cap);
                if avail > 0 {
                    let out = self.tokens[cp..cp + avail].to_vec();
                    self.cursor_hint = Some(cp + avail);
                    return out;
                }
            }
            self.cursor_hint = None;
        }

        // 2. High-specificity 6-gram lookup (most recent matching occurrence)
        if n >= 10 {
            let tail6 = &self.tokens[n - 6..n];
            let h = Self::hash6(tail6);
            let slot = &self.t6[(h as usize) & (NGRAM_TABLE_SZ - 1)];
            let mut best_p = 0usize;
            for w in 0..NGRAM_WAYS {
                let p = slot.pos[w] as usize;
                if slot.keys[w] == h && p >= 6 && p < n - 1 && &self.tokens[p - 6..p] == tail6 {
                    if p > best_p {
                        best_p = p;
                    }
                }
            }
            if best_p > 0 {
                let avail = (n - 1 - best_p).min(cap);
                if avail > 0 {
                    self.cursor_hint = Some(best_p + avail);
                    return self.tokens[best_p..best_p + avail].to_vec();
                }
            }
        }

        // 3. Consensus 3-gram lookup (agreeing prefix across recent matches, or newest single match)
        let tail3 = &self.tokens[n - 3..n];
        let h = Self::hash3(tail3[0], tail3[1], tail3[2]);
        let slot = &self.t3[(h as usize) & (NGRAM_TABLE_SZ - 1)];
        let mut matches = [0usize; NGRAM_WAYS];
        let mut n_matches = 0usize;
        for w in 0..NGRAM_WAYS {
            let p = slot.pos[w] as usize;
            if slot.keys[w] == h && p >= 3 && p < n - 1 && &self.tokens[p - 3..p] == tail3 {
                matches[n_matches] = p;
                n_matches += 1;
            }
        }
        if n_matches == 0 {
            return Vec::new();
        }
        let mslice = &mut matches[..n_matches];
        mslice.sort_unstable();
        let newest = mslice[n_matches - 1];
        let avail = (n - 1 - newest).min(cap);
        if avail == 0 {
            return Vec::new();
        }
        if n_matches == 1 {
            self.cursor_hint = Some(newest + avail);
            return self.tokens[newest..newest + avail].to_vec();
        }
        // Consensus prefix across last 2 matches
        let prev = mslice[n_matches - 2];
        let mut agree = 0usize;
        while agree < avail && prev + agree < n - 1 && self.tokens[newest + agree] == self.tokens[prev + agree] {
            agree += 1;
        }
        if agree > 0 {
            self.cursor_hint = Some(newest + agree);
            self.tokens[newest..newest + agree].to_vec()
        } else {
            self.cursor_hint = Some(newest + 1);
            vec![self.tokens[newest]]
        }
    }

    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        if proposed == 0 {
            return;
        }
        self.total_proposed += proposed;
        self.total_accepted += accepted;
        let rate = accepted as f32 / proposed as f32;
        self.ema_accept = self.ema_accept * 0.8 + rate * 0.2;
        if accepted == 0 {
            self.cursor_hint = None;
            self.consecutive_misses += 1;
            if self.consecutive_misses >= 4 {
                self.cooldown = 8;
                self.consecutive_misses = 0;
            }
        } else {
            self.consecutive_misses = 0;
        }
    }
}

// ============================================================================
// NgramModPool + NgramMapK4V + CodePhaseGate (Betelgeuse Zero-Weight Drafter)
// ============================================================================
const NGRAM_MOD_EMPTY: u32 = u32::MAX;
const KNUTH_LCG_MUL: u64 = 6364136223846793005u64;
const NGRAM_MOD_DEFAULT_SIZE: usize = 1 << 20; // 4 MiB flat Vec<u32>
const NGRAM_MOD_MAX_KEY: usize = 16;
const NGRAM_MOD_CHUNK_SIZE: usize = 32;

/// Zero-allocation rolling-hash `ngram-mod` speculative drafter with autoregressive
/// self-chaining across disjoint historical spans and automatic load/streak resets.
pub struct NgramModPool {
    table: Vec<u32>,
    mask: usize,
    n_key: usize,
    n_min: usize,
    n_max: usize,
    used: usize,
    low_accept_streak: usize,
    reset_count: usize,
    pub total_drafted: usize,
    pub total_accepted: usize,
}

impl NgramModPool {
    /// Create a default `NgramModPool` (`size = 1 << 20` = 4 MiB, `n_key = 4`, `n_min = 2`, `n_max = 64`).
    pub fn new() -> Self {
        Self::with_config(NGRAM_MOD_DEFAULT_SIZE, 4, 2, 64)
    }

    /// Create an `NgramModPool` with custom power-of-2 table size and default `(n_key=4, n_min=2, n_max=64)`.
    pub fn with_size(size: usize) -> Self {
        Self::with_config(size, 4, 2, 64)
    }

    /// Create an `NgramModPool` with explicit `(size, n_key, n_min, n_max)` (power-of-2 `size`, zero allocs after construction).
    pub fn with_config(size: usize, n_key: usize, n_min: usize, n_max: usize) -> Self {
        let cap = size.max(64).next_power_of_two();
        let n_key = n_key.clamp(1, NGRAM_MOD_MAX_KEY);
        let n_max = n_max.max(1);
        let n_min = n_min.clamp(1, n_max);
        Self {
            table: vec![NGRAM_MOD_EMPTY; cap],
            mask: cap - 1,
            n_key,
            n_min,
            n_max,
            used: 0,
            low_accept_streak: 0,
            reset_count: 0,
            total_drafted: 0,
            total_accepted: 0,
        }
    }

    #[inline(always)]
    fn hash_window(&self, window: &[usize]) -> usize {
        let mut h: u64 = 0;
        for &tok in window {
            h = h.wrapping_mul(KNUTH_LCG_MUL).wrapping_add(tok as u64);
        }
        (h as usize) & self.mask
    }

    /// In-place zero-allocation table reset.
    pub fn reset(&mut self) {
        self.table.fill(NGRAM_MOD_EMPTY);
        self.used = 0;
        self.low_accept_streak = 0;
        self.reset_count += 1;
    }

    /// Directly ingest an entire historical token slice (e.g. prompt prefill) with zero allocations.
    pub fn ingest_span(&mut self, tokens: &[usize]) {
        if tokens.len() <= self.n_key {
            return;
        }
        for i in self.n_key..tokens.len() {
            let tok = tokens[i];
            if tok >= NGRAM_MOD_EMPTY as usize {
                continue;
            }
            let idx = self.hash_window(&tokens[i - self.n_key..i]);
            if self.table[idx] == NGRAM_MOD_EMPTY {
                self.used += 1;
            }
            self.table[idx] = tok as u32;
        }
    }

    /// Chunked ingestion: ingests complete 32-token chunks whenever `tokens.len() - *last_indexed > 32`,
    /// always leaving a non-empty active tail (`1..=32` tokens) unindexed. Zero allocations.
    pub fn ingest_chunked(&mut self, tokens: &[usize], last_indexed: &mut usize) -> usize {
        if tokens.len() < *last_indexed {
            *last_indexed = 0;
        }
        let avail = tokens.len() - *last_indexed;
        if avail <= NGRAM_MOD_CHUNK_SIZE {
            return 0;
        }
        let chunk_advance = ((avail - 1) / NGRAM_MOD_CHUNK_SIZE) * NGRAM_MOD_CHUNK_SIZE;
        let end = *last_indexed + chunk_advance;
        let start = (*last_indexed).max(self.n_key);
        let mut ingested = 0usize;
        for i in start..end {
            let tok = tokens[i];
            if tok >= NGRAM_MOD_EMPTY as usize {
                continue;
            }
            let idx = self.hash_window(&tokens[i - self.n_key..i]);
            if self.table[idx] == NGRAM_MOD_EMPTY {
                self.used += 1;
            }
            self.table[idx] = tok as u32;
            ingested += 1;
        }
        *last_indexed = end;
        ingested
    }

    /// Autoregressive self-chaining rollout up to `n_max` tokens (requiring `>= n_min`),
    /// writing into caller's pre-allocated `out` buffer (zero heap allocations).
    /// Stitches seamlessly across disjoint historical spans!
    pub fn propose_into(&self, context: &[usize], out: &mut Vec<usize>) -> usize {
        out.clear();
        if context.len() < self.n_key {
            return 0;
        }
        let mut win = [0usize; NGRAM_MOD_MAX_KEY];
        let tail_start = context.len() - self.n_key;
        win[..self.n_key].copy_from_slice(&context[tail_start..]);

        for _ in 0..self.n_max {
            let idx = self.hash_window(&win[..self.n_key]);
            let next = self.table[idx];
            if next == NGRAM_MOD_EMPTY {
                break;
            }
            let tok = next as usize;
            out.push(tok);
            for j in 0..self.n_key - 1 {
                win[j] = win[j + 1];
            }
            win[self.n_key - 1] = tok;
        }

        if out.len() < self.n_min {
            out.clear();
            return 0;
        }
        out.len()
    }

    /// Record verification results and auto-reset when occupancy exceeds 25% (`used * 4 > size`)
    /// OR `low_accept_streak >= 5` (`accepted * 4 < drafted`).
    pub fn record_round(&mut self, drafted: usize, accepted: usize) {
        if drafted > 0 {
            self.total_drafted += drafted;
            self.total_accepted += accepted;
            if accepted * 4 < drafted {
                self.low_accept_streak += 1;
            } else {
                self.low_accept_streak = 0;
            }
        }
        if self.used * 4 > self.table.len() || self.low_accept_streak >= 5 {
            self.reset();
        }
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.used
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.table.len()
    }

    #[inline]
    pub fn low_accept_streak(&self) -> usize {
        self.low_accept_streak
    }

    #[inline]
    pub fn reset_count(&self) -> usize {
        self.reset_count
    }
}

impl Default for NgramModPool {
    fn default() -> Self {
        Self::new()
    }
}

pub const K4V_MAX_VALS: usize = 4;
pub const K4V_MAX_DRAFT: usize = 16;
const K4V_MAX_PROBES: usize = 16;

#[derive(Clone, Copy, Debug)]
struct K4VVal {
    tokens: [u32; K4V_MAX_DRAFT],
    len: u8,
    hits: u32,
    learned_n_accepted: u8,
}

impl Default for K4VVal {
    fn default() -> Self {
        Self {
            tokens: [0; K4V_MAX_DRAFT],
            len: 0,
            hits: 0,
            learned_n_accepted: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct K4VEntry {
    key_hash: u64, // 0 == empty slot
    vals: [K4VVal; K4V_MAX_VALS],
    n_vals: u8,
    other_hits: u32,
}

impl Default for K4VEntry {
    fn default() -> Self {
        Self {
            key_hash: 0,
            vals: [K4VVal::default(); K4V_MAX_VALS],
            n_vals: 0,
            other_hits: 0,
        }
    }
}

/// Open-addressed k4v n-gram drafter tracking up to 4 candidate continuations per `n`-gram key
/// with dominance gating (`best.hits >= min_hits && best.hits >= 2 * sum_other_hits`)
/// and learned per-entry accepted-length truncation. Zero hot-path allocations.
pub struct NgramMapK4V {
    entries: Vec<K4VEntry>,
    mask: usize,
    n_key: usize,
    max_draft: usize,
    min_hits: u32,
}

impl NgramMapK4V {
    pub fn new() -> Self {
        Self::with_config(4096, 4, K4V_MAX_DRAFT, 2)
    }

    pub fn with_config(capacity: usize, n_key: usize, max_draft: usize, min_hits: u32) -> Self {
        let cap = capacity.max(64).next_power_of_two();
        Self {
            entries: vec![K4VEntry::default(); cap],
            mask: cap - 1,
            n_key: n_key.max(1),
            max_draft: max_draft.clamp(1, K4V_MAX_DRAFT),
            min_hits: min_hits.max(1),
        }
    }

    pub fn clear(&mut self) {
        self.entries.fill(K4VEntry::default());
    }

    #[inline(always)]
    fn hash_key(key: &[usize]) -> u64 {
        let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
        for &t in key {
            h = h.wrapping_mul(KNUTH_LCG_MUL).wrapping_add(t as u64);
            h ^= h >> 29;
        }
        h.max(1)
    }

    fn find_slot_mut(&mut self, kh: u64) -> usize {
        let base = (kh as usize) & self.mask;
        let mut best_evict = base;
        let mut lowest_hits = u32::MAX;
        for step in 0..K4V_MAX_PROBES {
            let idx = (base + step) & self.mask;
            let e = &self.entries[idx];
            if e.key_hash == kh || e.key_hash == 0 {
                return idx;
            }
            let total_h: u32 = e.vals[..e.n_vals as usize]
                .iter()
                .fold(0u32, |a, v| a.saturating_add(v.hits))
                .saturating_add(e.other_hits);
            if total_h < lowest_hits {
                lowest_hits = total_h;
                best_evict = idx;
            }
        }
        self.entries[best_evict] = K4VEntry::default();
        best_evict
    }

    fn find_slot(&self, kh: u64) -> Option<usize> {
        let base = (kh as usize) & self.mask;
        for step in 0..K4V_MAX_PROBES {
            let idx = (base + step) & self.mask;
            let e = &self.entries[idx];
            if e.key_hash == kh {
                return Some(idx);
            }
            if e.key_hash == 0 {
                return None;
            }
        }
        None
    }

    /// Observe `(key -> continuation)` occurrence in the open-addressed k4v map.
    pub fn insert(&mut self, key: &[usize], continuation: &[usize]) {
        if key.len() < self.n_key || continuation.is_empty() {
            return;
        }
        let k_slice = &key[key.len() - self.n_key..];
        let clen = continuation.len().min(self.max_draft);
        let kh = Self::hash_key(k_slice);
        let slot = self.find_slot_mut(kh);
        let entry = &mut self.entries[slot];
        if entry.key_hash == 0 {
            entry.key_hash = kh;
            entry.n_vals = 0;
            entry.other_hits = 0;
        }

        let nv = entry.n_vals as usize;
        for i in 0..nv {
            let v = &mut entry.vals[i];
            let cmp_len = (v.len as usize).min(clen);
            let mut matched = cmp_len > 0;
            for j in 0..cmp_len {
                if v.tokens[j] as usize != continuation[j] {
                    matched = false;
                    break;
                }
            }
            if matched && (v.len as usize) == clen {
                v.hits = v.hits.saturating_add(1);
                return;
            }
        }

        let mut new_v = K4VVal {
            tokens: [0; K4V_MAX_DRAFT],
            len: clen as u8,
            hits: 1,
            learned_n_accepted: clen as u8,
        };
        for j in 0..clen {
            new_v.tokens[j] = continuation[j] as u32;
        }

        if nv < K4V_MAX_VALS {
            entry.vals[nv] = new_v;
            entry.n_vals = (nv + 1) as u8;
        } else {
            let mut min_i = 0usize;
            for i in 1..K4V_MAX_VALS {
                if entry.vals[i].hits < entry.vals[min_i].hits {
                    min_i = i;
                }
            }
            if entry.vals[min_i].hits <= 1 {
                entry.vals[min_i] = new_v;
            } else {
                entry.other_hits = entry.other_hits.saturating_add(1);
            }
        }
    }

    /// Ingest a token stream into the k4v map.
    pub fn ingest(&mut self, tokens: &[usize]) {
        if tokens.len() <= self.n_key {
            return;
        }
        for i in 0..(tokens.len() - self.n_key) {
            let end = (i + self.n_key + self.max_draft).min(tokens.len());
            self.insert(&tokens[i..i + self.n_key], &tokens[i + self.n_key..end]);
        }
    }

    /// Propose a dominance-gated continuation into caller's pre-allocated `out` buffer,
    /// truncated to `best.learned_n_accepted`. Zero allocations.
    pub fn propose_into(&self, context: &[usize], out: &mut Vec<usize>) -> usize {
        out.clear();
        if context.len() < self.n_key {
            return 0;
        }
        let kh = Self::hash_key(&context[context.len() - self.n_key..]);
        let slot = match self.find_slot(kh) {
            Some(s) => s,
            None => return 0,
        };
        let entry = &self.entries[slot];
        let nv = entry.n_vals as usize;
        if nv == 0 {
            return 0;
        }
        let mut best_i = 0usize;
        let mut total_hits: u32 = 0;
        for i in 0..nv {
            let h = entry.vals[i].hits;
            total_hits = total_hits.saturating_add(h);
            if h > entry.vals[best_i].hits {
                best_i = i;
            }
        }
        let best = &entry.vals[best_i];
        let sum_other = total_hits
            .saturating_sub(best.hits)
            .saturating_add(entry.other_hits);
        if best.hits < self.min_hits || best.hits < sum_other.saturating_mul(2) {
            return 0;
        }
        let dlen = (best.len as usize)
            .min(best.learned_n_accepted as usize)
            .min(self.max_draft);
        for j in 0..dlen {
            out.push(best.tokens[j] as usize);
        }
        dlen
    }

    /// Update `learned_n_accepted` for the candidate matching `(key, drafted)`.
    pub fn record_accepted(&mut self, key: &[usize], drafted: &[usize], accepted: usize) {
        if key.len() < self.n_key {
            return;
        }
        let kh = Self::hash_key(&key[key.len() - self.n_key..]);
        let slot = match self.find_slot(kh) {
            Some(s) => s,
            None => return,
        };
        let entry = &mut self.entries[slot];
        let nv = entry.n_vals as usize;
        if nv == 0 {
            return;
        }
        let mut target_i = None;
        if !drafted.is_empty() {
            for i in 0..nv {
                let v = &entry.vals[i];
                if (v.len as usize) >= drafted.len() {
                    let mut ok = true;
                    for j in 0..drafted.len() {
                        if v.tokens[j] as usize != drafted[j] {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        target_i = Some(i);
                        break;
                    }
                }
            }
        }
        let idx = target_i.unwrap_or_else(|| {
            let mut bi = 0usize;
            for i in 1..nv {
                if entry.vals[i].hits > entry.vals[bi].hits {
                    bi = i;
                }
            }
            bi
        });
        let v = &mut entry.vals[idx];
        let max_len = v.len as usize;
        if max_len == 0 {
            return;
        }
        if accepted < drafted.len() {
            v.learned_n_accepted = accepted.clamp(1, max_len) as u8;
        } else if accepted == drafted.len() && (v.learned_n_accepted as usize) < max_len {
            v.learned_n_accepted = ((v.learned_n_accepted as usize) + 1).min(max_len) as u8;
        }
    }
}

impl Default for NgramMapK4V {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtemChannel {
    Unknown,
    SelfThought,
    User,
    Tool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenerationPhase {
    Prose,
    Reasoning,
    CodeFence,
    ToolCodeParam,
}

/// Zero-allocation streaming token/text classifier tracking ATEM channels (`to=self`, `to=user`,
/// `to=<tool>`), markdown ```` ``` ```` code fences, and `<atem:parameter name="content|newText">`,
/// enforcing Betelgeuse's `--glimmer-ngram` retry cooldown (`retry_cooldown = 4` on `< 8` commit).
pub struct CodePhaseGate {
    tail: [u8; 64],
    tail_len: usize,
    chan_buf: [u8; 32],
    chan_len: usize,
    capturing_chan: bool,
    backtick_run: u8,
    fence_backticks: u8,
    channel: AtemChannel,
    in_code_fence: bool,
    in_tool_code_param: bool,
    retry_cooldown: usize,
    min_code_commit: usize,
    cooldown_remaining: usize,
}

impl CodePhaseGate {
    pub const DEFAULT_RETRY_COOLDOWN: usize = 4;
    pub const DEFAULT_MIN_CODE_COMMIT: usize = 8;

    pub fn new() -> Self {
        Self::with_policy(Self::DEFAULT_RETRY_COOLDOWN, Self::DEFAULT_MIN_CODE_COMMIT)
    }

    pub fn with_policy(retry_cooldown: usize, min_code_commit: usize) -> Self {
        Self {
            tail: [0u8; 64],
            tail_len: 0,
            chan_buf: [0u8; 32],
            chan_len: 0,
            capturing_chan: false,
            backtick_run: 0,
            fence_backticks: 0,
            channel: AtemChannel::Unknown,
            in_code_fence: false,
            in_tool_code_param: false,
            retry_cooldown,
            min_code_commit,
            cooldown_remaining: 0,
        }
    }

    pub fn reset(&mut self) {
        self.tail_len = 0;
        self.chan_len = 0;
        self.capturing_chan = false;
        self.backtick_run = 0;
        self.fence_backticks = 0;
        self.channel = AtemChannel::Unknown;
        self.in_code_fence = false;
        self.in_tool_code_param = false;
        self.cooldown_remaining = 0;
    }

    #[inline]
    fn push_tail_byte(&mut self, b: u8) {
        if self.tail_len == self.tail.len() {
            self.tail.copy_within(1.., 0);
            self.tail[self.tail.len() - 1] = b;
        } else {
            self.tail[self.tail_len] = b;
            self.tail_len += 1;
        }
    }

    #[inline]
    fn tail_ends_with(&self, pat: &[u8]) -> bool {
        self.tail_len >= pat.len() && &self.tail[self.tail_len - pat.len()..self.tail_len] == pat
    }

    #[inline]
    fn classify_channel_buf(&mut self) {
        if self.chan_len == 0 {
            return;
        }
        let name = &self.chan_buf[..self.chan_len];
        if name == b"self" {
            self.channel = AtemChannel::SelfThought;
        } else if name == b"user" {
            self.channel = AtemChannel::User;
        } else {
            self.channel = AtemChannel::Tool;
        }
    }

    /// Stream an arbitrary UTF-8 token piece into the classifier (zero heap allocations).
    pub fn feed_text(&mut self, piece: &str) {
        for &b in piece.as_bytes() {
            // 1. Track consecutive backtick runs cleanly (toggle on transition to non-backtick
            //    when run >= 3 matching opening fence length; ignore backticks inside tool code params)
            if self.in_tool_code_param {
                self.backtick_run = 0;
            } else if b == b'`' {
                self.backtick_run = self.backtick_run.saturating_add(1);
            } else {
                if self.backtick_run >= 3 {
                    if !self.in_code_fence {
                        self.in_code_fence = true;
                        self.fence_backticks = self.backtick_run;
                        self.capturing_chan = false;
                        self.chan_len = 0;
                    } else if self.backtick_run >= self.fence_backticks {
                        self.in_code_fence = false;
                        self.fence_backticks = 0;
                    }
                }
                self.backtick_run = 0;
            }

            // 2. Track ATEM channel capture after `to=`
            if self.capturing_chan {
                let is_ident = b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b':';
                if is_ident {
                    if self.chan_len < self.chan_buf.len() {
                        self.chan_buf[self.chan_len] = b;
                        self.chan_len += 1;
                    }
                    let name = &self.chan_buf[..self.chan_len];
                    if name == b"self" {
                        self.channel = AtemChannel::SelfThought;
                    } else if name == b"user" {
                        self.channel = AtemChannel::User;
                    } else if !b"self".starts_with(name) && !b"user".starts_with(name) {
                        self.channel = AtemChannel::Tool;
                    }
                } else {
                    self.classify_channel_buf();
                    self.capturing_chan = false;
                    self.chan_len = 0;
                }
            }

            self.push_tail_byte(b);

            if !self.capturing_chan
                && !self.in_code_fence
                && !self.in_tool_code_param
                && self.tail_ends_with(b"to=")
            {
                let boundary_ok = if self.tail_len == 3 {
                    true
                } else {
                    let prev = self.tail[self.tail_len - 4];
                    !prev.is_ascii_alphanumeric() && prev != b'_'
                };
                if boundary_ok {
                    self.capturing_chan = true;
                    self.chan_len = 0;
                }
            }

            // 3. Track ATEM tool code parameter tags & message boundaries
            if self.tail_ends_with(b"<atem:parameter name=\"content\">")
                || self.tail_ends_with(b"<atem:parameter name='content'>")
                || self.tail_ends_with(b"<atem:parameter name=\"newText\">")
                || self.tail_ends_with(b"<atem:parameter name='newText'>")
            {
                self.in_tool_code_param = true;
                self.backtick_run = 0;
                self.capturing_chan = false;
                self.chan_len = 0;
                self.channel = AtemChannel::Tool;
            } else if self.tail_ends_with(b"</atem:parameter>") {
                self.in_tool_code_param = false;
                self.backtick_run = 0;
            } else if self.tail_ends_with(b"<|eom|>") || self.tail_ends_with(b"<|end|>") {
                self.in_tool_code_param = false;
                self.in_code_fence = false;
                self.fence_backticks = 0;
                self.backtick_run = 0;
                self.channel = AtemChannel::Unknown;
                self.capturing_chan = false;
                self.chan_len = 0;
            }
        }
    }

    #[inline]
    pub fn channel(&self) -> AtemChannel {
        self.channel
    }

    #[inline]
    pub fn is_code_phase(&self) -> bool {
        self.in_code_fence || self.in_tool_code_param
    }

    #[inline]
    pub fn phase(&self) -> GenerationPhase {
        if self.in_tool_code_param {
            GenerationPhase::ToolCodeParam
        } else if self.in_code_fence {
            GenerationPhase::CodeFence
        } else if self.channel == AtemChannel::SelfThought {
            GenerationPhase::Reasoning
        } else {
            GenerationPhase::Prose
        }
    }

    /// Whether speculative n-gram drafting is currently permitted under Betelgeuse's code-phase policy.
    #[inline]
    pub fn should_draft_ngram(&self) -> bool {
        self.is_code_phase() && self.cooldown_remaining == 0
    }

    /// Record how many tokens a code n-gram draft round committed.
    /// Triggers `retry_cooldown` (default 4) whenever a code draft commits `< 8` tokens.
    #[inline]
    pub fn record_draft_commit(&mut self, committed_tokens: usize) {
        if self.is_code_phase() && committed_tokens < self.min_code_commit {
            self.cooldown_remaining = self.retry_cooldown;
        } else if committed_tokens >= self.min_code_commit {
            self.cooldown_remaining = 0;
        }
    }

    /// Advance one non-draft decode step, decrementing any active retry cooldown.
    #[inline]
    pub fn step_cooldown(&mut self) {
        if self.cooldown_remaining > 0 {
            self.cooldown_remaining -= 1;
        }
    }

    #[inline]
    pub fn cooldown_remaining(&self) -> usize {
        self.cooldown_remaining
    }
}

impl Default for CodePhaseGate {
    fn default() -> Self {
        Self::new()
    }
}

// ============================================================================
// ReasoningBudgetGuard: UTF-8-Safe Zero-Alloc Reasoning Span Budget FSM
// ============================================================================
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningGuardState {
    Inactive,
    InReasoning,
    WaitingUtf8Boundary,
    ForcingClose,
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningSpanStyle {
    None,
    ThinkTag,
    AtemSelf,
}

/// Zero-allocation FSM tracking `<think>`/`</think>` and ATEM `to=self<|message|>`/`<|eom|>`
/// reasoning spans. When `budget_remaining == 0`, enters `WaitingUtf8Boundary` and waits for a
/// complete UTF-8 codepoint boundary (`(first_byte & 0xC0) != 0x80` and zero pending multi-byte
/// continuations) before masking logits to force-emit the configured close token sequence.
pub struct ReasoningBudgetGuard {
    state: ReasoningGuardState,
    span_style: ReasoningSpanStyle,
    budget_total: usize,
    budget_remaining: usize,
    close_tokens: [usize; 64],
    close_len: usize,
    close_cursor: usize,
    utf8_expected_cont: u8,
    tail: [u8; 32],
    tail_len: usize,
}

impl ReasoningBudgetGuard {
    pub fn new(budget: usize, close_tokens: &[usize]) -> Self {
        let mut g = Self {
            state: ReasoningGuardState::Inactive,
            span_style: ReasoningSpanStyle::None,
            budget_total: budget,
            budget_remaining: budget,
            close_tokens: [0; 64],
            close_len: 0,
            close_cursor: 0,
            utf8_expected_cont: 0,
            tail: [0u8; 32],
            tail_len: 0,
        };
        g.set_close_tokens(close_tokens);
        g
    }

    pub fn set_close_tokens(&mut self, close_tokens: &[usize]) {
        let n = close_tokens.len().min(self.close_tokens.len());
        self.close_tokens[..n].copy_from_slice(&close_tokens[..n]);
        self.close_len = n;
        self.close_cursor = 0;
    }

    pub fn reset(&mut self) {
        self.state = ReasoningGuardState::Inactive;
        self.span_style = ReasoningSpanStyle::None;
        self.budget_remaining = self.budget_total;
        self.close_cursor = 0;
        self.utf8_expected_cont = 0;
        self.tail_len = 0;
    }

    /// Manually enter a reasoning span (e.g., when open tag is detected by special token ID or prompt prefill).
    pub fn enter_reasoning(&mut self, style: ReasoningSpanStyle) {
        self.span_style = style;
        self.budget_remaining = self.budget_total;
        self.close_cursor = 0;
        self.state = if self.budget_remaining == 0 {
            ReasoningGuardState::WaitingUtf8Boundary
        } else {
            ReasoningGuardState::InReasoning
        };
    }

    #[inline]
    pub fn is_utf8_boundary_byte(first_byte: u8) -> bool {
        (first_byte & 0xC0) != 0x80
    }

    #[inline]
    fn push_tail_byte(&mut self, b: u8) {
        if self.tail_len == self.tail.len() {
            self.tail.copy_within(1.., 0);
            self.tail[self.tail.len() - 1] = b;
        } else {
            self.tail[self.tail_len] = b;
            self.tail_len += 1;
        }
    }

    #[inline]
    fn tail_ends_with(&self, pat: &[u8]) -> bool {
        self.tail_len >= pat.len() && &self.tail[self.tail_len - pat.len()..self.tail_len] == pat
    }

    #[inline]
    fn update_utf8_state(&mut self, bytes: &[u8]) {
        for &b in bytes {
            if (b & 0x80) == 0 {
                self.utf8_expected_cont = 0;
            } else if (b & 0xC0) == 0x80 {
                if self.utf8_expected_cont > 0 {
                    self.utf8_expected_cont -= 1;
                }
            } else if (b & 0xE0) == 0xC0 {
                self.utf8_expected_cont = 1;
            } else if (b & 0xF0) == 0xE0 {
                self.utf8_expected_cont = 2;
            } else if (b & 0xF8) == 0xF0 {
                self.utf8_expected_cont = 3;
            } else {
                self.utf8_expected_cont = 0;
            }
        }
    }

    #[inline]
    fn start_forcing_close(&mut self) {
        self.close_cursor = 0;
        if self.close_len == 0 {
            self.state = ReasoningGuardState::Closed;
        } else {
            self.state = ReasoningGuardState::ForcingClose;
        }
    }

    /// Check whether a candidate next token begins on a valid UTF-8 codepoint boundary
    /// (`(first_byte & 0xC0) != 0x80` and zero pending continuation bytes).
    /// When in `WaitingUtf8Boundary` and boundary holds, transitions to `ForcingClose` and returns `true`.
    pub fn check_utf8_boundary(&mut self, candidate_bytes: &[u8]) -> bool {
        match self.state {
            ReasoningGuardState::ForcingClose => true,
            ReasoningGuardState::WaitingUtf8Boundary => {
                if self.utf8_expected_cont > 0 {
                    return false;
                }
                if let Some(&first) = candidate_bytes.first() {
                    if !Self::is_utf8_boundary_byte(first) {
                        return false;
                    }
                }
                self.start_forcing_close();
                self.state == ReasoningGuardState::ForcingClose
            }
            _ => false,
        }
    }

    /// Apply forced-close logit mask (`-inf` everywhere except the next forced close token ID).
    /// Returns `Some(forced_token_id)` when masking was applied, or `None` otherwise. Zero allocations.
    pub fn mask_logits(&self, logits: &mut [f32]) -> Option<usize> {
        if self.state != ReasoningGuardState::ForcingClose || self.close_cursor >= self.close_len {
            return None;
        }
        let forced_id = self.close_tokens[self.close_cursor];
        if forced_id >= logits.len() {
            return None;
        }
        let keep_val = logits[forced_id];
        let keep_val = if keep_val.is_finite() { keep_val } else { 0.0 };
        logits.fill(f32::NEG_INFINITY);
        logits[forced_id] = keep_val;
        Some(forced_id)
    }

    /// Notify the guard that `token_id` with raw UTF-8/byte piece `token_bytes` was emitted.
    /// Tracks `<think>`/`</think>` and ATEM `to=self<|message|>`/`<|eom|>` transitions, decrements
    /// reasoning budget, tracks multi-byte UTF-8 completeness, and advances forced-close cursor.
    pub fn on_token_emitted(&mut self, token_id: usize, token_bytes: &[u8]) {
        let prev_utf8_pending = self.utf8_expected_cont;
        self.update_utf8_state(token_bytes);

        let mut opened_now = false;
        let mut closed_now = false;
        for &b in token_bytes {
            self.push_tail_byte(b);
            if self.state == ReasoningGuardState::Inactive || self.state == ReasoningGuardState::Closed {
                if self.tail_ends_with(b"<think>") {
                    self.enter_reasoning(ReasoningSpanStyle::ThinkTag);
                    opened_now = true;
                } else if self.tail_ends_with(b"to=self<|message|>") {
                    self.enter_reasoning(ReasoningSpanStyle::AtemSelf);
                    opened_now = true;
                }
            } else {
                let is_close = (self.span_style == ReasoningSpanStyle::ThinkTag
                    && self.tail_ends_with(b"</think>"))
                    || (self.span_style == ReasoningSpanStyle::AtemSelf
                        && self.tail_ends_with(b"<|eom|>"));
                if is_close {
                    closed_now = true;
                }
            }
        }

        if opened_now {
            if closed_now {
                self.state = ReasoningGuardState::Closed;
            }
            return;
        }

        match self.state {
            ReasoningGuardState::Inactive | ReasoningGuardState::Closed => {}
            ReasoningGuardState::InReasoning => {
                if closed_now {
                    self.state = ReasoningGuardState::Closed;
                    return;
                }
                if self.budget_remaining > 0 {
                    self.budget_remaining -= 1;
                }
                if self.budget_remaining == 0 {
                    if self.utf8_expected_cont == 0 {
                        self.start_forcing_close();
                    } else {
                        self.state = ReasoningGuardState::WaitingUtf8Boundary;
                    }
                }
            }
            ReasoningGuardState::WaitingUtf8Boundary => {
                if closed_now {
                    self.state = ReasoningGuardState::Closed;
                    return;
                }
                // If an incomplete multi-byte UTF-8 codepoint just completed on this emitted token,
                // immediately arm ForcingClose so the very next token is forced without extra drift.
                if prev_utf8_pending > 0 && self.utf8_expected_cont == 0 {
                    self.start_forcing_close();
                } else if self.utf8_expected_cont == 0 {
                    if let Some(&first) = token_bytes.first() {
                        if Self::is_utf8_boundary_byte(first) {
                            self.start_forcing_close();
                        }
                    }
                }
            }
            ReasoningGuardState::ForcingClose => {
                if self.close_cursor < self.close_len && token_id == self.close_tokens[self.close_cursor] {
                    self.close_cursor += 1;
                    if self.close_cursor >= self.close_len {
                        self.state = ReasoningGuardState::Closed;
                    }
                } else if closed_now {
                    self.state = ReasoningGuardState::Closed;
                }
            }
        }
    }

    #[inline]
    pub fn state(&self) -> ReasoningGuardState {
        self.state
    }

    #[inline]
    pub fn span_style(&self) -> ReasoningSpanStyle {
        self.span_style
    }

    #[inline]
    pub fn budget_remaining(&self) -> usize {
        self.budget_remaining
    }

    #[inline]
    pub fn utf8_pending_bytes(&self) -> u8 {
        self.utf8_expected_cont
    }

    #[inline]
    pub fn next_forced_token(&self) -> Option<usize> {
        if self.state == ReasoningGuardState::ForcingClose && self.close_cursor < self.close_len {
            Some(self.close_tokens[self.close_cursor])
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_q8_and_k8v4_fwht_match_f32_attention() {
        let hd = 64;
        let kvh = 2;
        let mut kv_f32 = KvCache::new(KvQuant::F32, 1, 16, kvh, hd);
        let mut kv_q8 = KvCache::new(KvQuant::Q8, 1, 16, kvh, hd);
        let mut kv_k8v4 = KvCache::new(KvQuant::K8V4, 1, 16, kvh, hd);

        let k: Vec<f32> = (0..kvh * hd).map(|i| ((i as f32) * 0.11).sin()).collect();
        let v: Vec<f32> = (0..kvh * hd).map(|i| ((i as f32) * 0.07).cos() + if i == 5 { 3.0 } else { 0.0 }).collect();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.13).cos()).collect();

        kv_f32.store(0, 0, &k, &v);
        kv_q8.store(0, 0, &k, &v);
        kv_k8v4.store(0, 0, &k, &v);

        let d_f32 = kv_f32.dot_k(0, 0, 0, &q);
        let d_q8 = kv_q8.dot_k(0, 0, 0, &q);
        let d_k8v4 = kv_k8v4.dot_k(0, 0, 0, &q);
        assert!((d_f32 - d_q8).abs() < 0.08);
        assert!((d_f32 - d_k8v4).abs() < 0.08);

        let mut o_f32 = vec![0.0f32; hd];
        let mut o_q8 = vec![0.0f32; hd];
        let mut o_k8v4 = vec![0.0f32; hd];
        kv_f32.acc_v(0, 0, 0, 1.0, &mut o_f32);
        kv_q8.acc_v(0, 0, 0, 1.0, &mut o_q8);
        kv_k8v4.acc_v(0, 0, 0, 1.0, &mut o_k8v4);
        kv_k8v4.finalize_v_head(0, &mut o_k8v4);

        let err_q8: f32 = o_f32.iter().zip(o_q8.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / hd as f32;
        let err_k8v4: f32 = o_f32.iter().zip(o_k8v4.iter()).map(|(a, b)| (a - b).abs()).sum::<f32>() / hd as f32;
        assert!(err_q8 < 0.02, "Q8 V err={err_q8}");
        assert!(err_k8v4 < 0.12, "K8V4 FWHT V err={err_k8v4}");
        assert!(kv_k8v4.byte_size() < kv_f32.byte_size() / 2);
    }

    #[test]
    fn suffix_drafter_and_philox_sampler_work_deterministically() {
        let mut dr = SuffixDrafter::new();
        dr.ingest(&[10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30]);
        let prop = dr.propose(4);
        assert!(prop.len() >= 2 && prop[0] == 40 && prop[1] == 50, "prop={:?}", prop);

        let logits = vec![-1.0, 2.5, 2.4, 0.1, -3.0];
        let p = SampleParams {
            temperature: 0.7,
            top_k: 3,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.15,
            repeat_last_n: 8,
            seed: 12345,
            stop_strings: vec![],
        };
        let a = sample_next(&logits, &[1], &p, 7);
        let b = sample_next(&logits, &[1], &p, 7);
        assert_eq!(a, b);
    }

    #[test]
    fn sampler_nan_safety_min_p_dedup_odd_k8v4_and_drafter_recovery() {
        // 1. NaN logit must NEVER beat finite logits
        let nan_logits = vec![f32::NAN, -5.0, 10.0, 1.0];
        let p = SampleParams {
            temperature: 0.8,
            top_k: 0,
            top_p: 0.95,
            min_p: 0.2,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 99,
            stop_strings: vec![],
        };
        assert_eq!(sample_next(&nan_logits, &[], &p, 0), 2);

        // 2. min_p must NOT leak tokens 0..3 when far below cutoff
        let strict_logits = vec![-100.0, -100.0, -100.0, -100.0, 10.0];
        let p2 = SampleParams {
            temperature: 1.0,
            top_k: 40,
            top_p: 1.0,
            min_p: 0.5,
            ..Default::default()
        };
        for step in 0..20 {
            assert_eq!(sample_next(&strict_logits, &[], &p2, step), 4);
        }

        // 3. Repeat penalty applies once per unique token (not rp^count)
        let rp_logits = vec![1.0, 2.0, 1.8];
        let p_rp = SampleParams {
            temperature: 0.0,
            repeat_penalty: 1.2,
            repeat_last_n: 8,
            ..Default::default()
        };
        // Token 1 repeated 5 times -> penalized once (2.0 / 1.2 = 1.667 < 1.8 -> picks 2);
        // Token 2 repeated once -> 1.8 / 1.2 = 1.5 < 1.667 -> picks 1!
        assert_eq!(sample_next(&rp_logits, &[1, 1, 1, 1, 1, 2], &p_rp, 0), 1);

        // 4. K8V4 odd head_dim preserves last element
        let hd = 63;
        let mut kv = KvCache::new(KvQuant::K8V4, 1, 8, 2, hd);
        let k = vec![0.2f32; 2 * hd];
        let mut v = vec![0.0f32; 2 * hd];
        v[hd - 1] = 3.0;
        kv.store(0, 0, &k, &v);
        let mut out = vec![0.0f32; hd];
        kv.acc_v(0, 0, 0, 1.0, &mut out);
        assert!((out[hd - 1] - 3.0).abs() < 0.25, "odd last elem lost: {}", out[hd - 1]);

        // 5. SuffixDrafter recovers after 4 consecutive misses + cooldown
        let mut dr = SuffixDrafter::new();
        dr.ingest(&[1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3]);
        for _ in 0..4 {
            dr.observe(2, 0);
        }
        for _ in 0..8 {
            assert!(dr.propose(4).is_empty());
        }
        let recovered = dr.propose(4);
        assert!(!recovered.is_empty(), "drafter must recover after cooldown");
    }

    #[test]
    fn flash_gqa_head_matches_two_pass_and_h2o_preserves_heavy_hitters() {
        let hd = 64;
        let kvh = 2;
        let n_pos = 150; // spans 3 FlashAttention-2 tiles (64 + 64 + 22)
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.21).cos() * 0.6).collect();
        for quant in [KvQuant::F32, KvQuant::Q8, KvQuant::K8V4] {
            let mut kv = KvCache::new(quant, 1, 256, kvh, hd);
            for t in 0..n_pos {
                let mut k = vec![0.0f32; kvh * hd];
                let mut v = vec![0.0f32; kvh * hd];
                for i in 0..kvh * hd {
                    k[i] = (((t * 17 + i) as f32) * 0.13).sin() * 0.7;
                    v[i] = (((t * 23 + i) as f32) * 0.11).cos() * 0.8;
                }
                // Make pos 42 a strong Heavy-Hitter anchor
                if t == 42 {
                    for x in &mut k {
                        *x *= 8.0;
                    }
                }
                kv.store(0, t, &k, &v);
            }
            let mut scores = vec![0.0f32; n_pos];
            let mut ref_out = vec![0.0f32; hd];
            let mut flash_out = vec![0.0f32; hd];
            kv.scores_k(0, n_pos, 1, &q, scale, &mut scores);
            simd::softmax_inplace(&mut scores);
            kv.acc_v_range(0, n_pos, 1, &scores, &mut ref_out);
            kv.flash_gqa_head(0, n_pos, 1, &q, scale, &mut flash_out);
            let max_err = ref_out
                .iter()
                .zip(flash_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "flash_gqa_head mismatch for {:?}: max_err={}", quant, max_err);

            // H2O eviction plan MUST keep sink [0..4), heavy-hitter pos 42, and recent window [118..150)
            let keep = kv.compute_h2o_keep_plan(4, 32, n_pos, 32);
            assert_eq!(keep.len(), n_pos - 32);
            assert!(keep.contains(&42), "H2O must retain heavy-hitter token 42");
            assert!(keep.windows(2).all(|w| w[0] < w[1]), "H2O keep indices must be strictly monotonic");
        }
    }

    #[test]
    fn njkv1_deserialize_is_atomic_and_rejects_tamper_or_truncation() {
        let hd = 32;
        let kvh = 2;
        let kvd = kvh * hd;
        let mut src = KvCache::new(KvQuant::Q8, 2, 16, kvh, hd);
        let k0 = vec![0.5f32; kvd];
        let v0 = vec![-0.25f32; kvd];
        for l in 0..2 {
            for p in 0..4 {
                src.store(l, p, &k0, &v0);
            }
        }
        let ids = vec![10usize, 20, 30, 40];
        let blob = src.serialize_njkv1("model-fp-v1", &ids, 4);

        // Pre-populate destination with distinct sentinel values
        let mut dst = KvCache::new(KvQuant::Q8, 2, 16, kvh, hd);
        let ks_sent = vec![1.25f32; kvd];
        let vs_sent = vec![2.5f32; kvd];
        for l in 0..2 {
            dst.store(l, 0, &ks_sent, &vs_sent);
        }
        let before_snap = dst.serialize_njkv1("model-fp-v1", &[99], 1);

        // 1. Tampered payload byte must fail checksum & leave `dst` completely untouched
        let mut tampered = blob.clone();
        let mid = tampered.len() - 24;
        tampered[mid] ^= 0x5A;
        assert!(dst.deserialize_njkv1("model-fp-v1", &tampered).is_none());
        assert_eq!(dst.serialize_njkv1("model-fp-v1", &[99], 1), before_snap);

        // 2. Truncated blob must fail validation & leave `dst` completely untouched
        let truncated = &blob[..blob.len() - 12];
        assert!(dst.deserialize_njkv1("model-fp-v1", truncated).is_none());
        assert_eq!(dst.serialize_njkv1("model-fp-v1", &[99], 1), before_snap);

        // 3. Valid blob restores cleanly
        let (out_ids, pos) = dst.deserialize_njkv1("model-fp-v1", &blob).expect("valid njkv1");
        assert_eq!(pos, 4);
        assert_eq!(out_ids, ids);
    }

    #[test]
    fn heterogeneous_kv_cache_geometry_h2o_and_shift_never_panic() {
        // Layer 0: SWA (4 heads x 32 hd = 128), Layer 1: Empty (0, 0), Layer 2: Global (2 heads x 64 hd = 128)
        let dims = vec![(4usize, 32usize), (0, 0), (2, 64)];
        for quant in [KvQuant::F32, KvQuant::Q8, KvQuant::K8V4] {
            let mut kv = KvCache::new_heterogeneous(quant, &dims, 64, 4, 64);
            assert_eq!(kv.layer_geom(0), (4, 32, 128));
            assert_eq!(kv.layer_geom(1), (0, 0, 0));
            assert_eq!(kv.layer_geom(2), (2, 64, 128));
            for t in 0..40 {
                let k0: Vec<f32> = (0..128).map(|i| ((t + i) as f32 * 0.07).sin()).collect();
                let v0: Vec<f32> = (0..128).map(|i| ((t + i) as f32 * 0.11).cos()).collect();
                kv.store(0, t, &k0, &v0);
                kv.store(2, t, &k0, &v0);
            }
            let q0 = vec![0.2f32; 32];
            let q2 = vec![0.2f32; 64];
            assert!(kv.dot_k(0, 5, 3, &q0).is_finite());
            assert_eq!(kv.dot_k(1, 5, 0, &q0), 0.0);
            assert!(kv.dot_k(2, 5, 1, &q2).is_finite());
            let mut sc = vec![0.0f32; 40];
            kv.scores_k(0, 40, 3, &q0, 0.1, &mut sc);
            kv.scores_k(2, 40, 1, &q2, 0.1, &mut sc);
            let mut out0 = vec![0.0f32; 32];
            let mut out2 = vec![0.0f32; 64];
            kv.flash_gqa_head_ext(0, 40, 3, &q0, 0.1, 16, 0.0, &mut out0);
            kv.flash_gqa_head_ext(2, 40, 1, &q2, 0.1, 0, 0.0, &mut out2);
            assert!(out0.iter().all(|v| v.is_finite()));
            assert!(out2.iter().all(|v| v.is_finite()));
            let keep = kv.compute_h2o_keep_plan(4, 10, 40, 12);
            assert_eq!(keep.len(), 30);
            kv.compact_kv_h2o(&keep, |li, _old_p, _new_p, k_head| {
                let (_, hd, _) = (dims[li].0, dims[li].1, dims[li].0 * dims[li].1);
                assert_eq!(k_head.len(), hd);
            });
            kv.shift_sink(4, 4, 30);
            kv.transform_k_range(4, 26, |li, k_head| {
                assert_eq!(k_head.len(), dims[li].1);
            });
        }
    }

    #[test]
    fn nvfp4_layout_accuracy_flash_parity_and_njkv1_roundtrip() {
        // 1. Parse / display / exact vLLM & Betelgeuse QSA byte sizing
        assert_eq!(KvQuant::parse("nvfp4"), KvQuant::NvFp4);
        assert_eq!(KvQuant::parse("fp4"), KvQuant::NvFp4);
        assert_eq!(KvQuant::parse("basin4"), KvQuant::NvFp4);
        assert_eq!(KvQuant::NvFp4.as_str(), "nvfp4");
        assert_eq!(nvfp4_row_bytes(256), 144);
        // 2-head K+V cell at hd=256 => 2 * 2 * 144 = 576 bytes (4.5 bpw)
        let kv_qsa = KvCache::new(KvQuant::NvFp4, 1, 1, 2, 256);
        assert_eq!(kv_qsa.byte_size(), 576);

        // 2. E4M3fn exact encode/decode & NaN sentinel handling
        assert_eq!(nvfp4_e4m3_encode(1.0 / 512.0), 0x01);
        assert!((nvfp4_e4m3_decode(0x01) - 1.0 / 512.0).abs() < 1e-9);
        assert_eq!(nvfp4_e4m3_encode(1.0), 0x38);
        assert_eq!(nvfp4_e4m3_decode(0x38), 1.0);
        assert_eq!(nvfp4_e4m3_encode(448.0), 0x7E);
        assert_eq!(nvfp4_e4m3_decode(0x7E), 448.0);

        let mut nan_src = vec![1.0f32; 32];
        nan_src[3] = f32::NAN;
        let mut nan_dst = vec![0xFFu8; nvfp4_row_bytes(32)];
        quantize_nvfp4_row(&nan_src, &mut nan_dst);
        assert_eq!(nan_dst[16], 0x7F, "NaN group must store E4M3fn 0x7F scale");
        assert!(nan_dst[0..8].iter().all(|&b| b == 0), "NaN group must zero nibbles");
        assert_ne!(nan_dst[17], 0x7F, "Finite second group must encode normally");

        // 3. Quantization accuracy & dot/axpy parity vs dequantized row & F32 oracle
        let hd = 128;
        let kvh = 2;
        let n_pos = 140; // spans 3 FlashAttention tiles (64 + 64 + 12)
        let scale = 1.0 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.19).cos() * 0.65).collect();
        let mut kv_f32 = KvCache::new(KvQuant::F32, 2, 160, kvh, hd);
        let mut kv_nv = KvCache::new(KvQuant::NvFp4, 2, 160, kvh, hd);

        for t in 0..n_pos {
            let mut k = vec![0.0f32; kvh * hd];
            let mut v = vec![0.0f32; kvh * hd];
            for i in 0..kvh * hd {
                k[i] = (((t * 13 + i) as f32) * 0.17).sin() * 0.9;
                v[i] = (((t * 29 + i) as f32) * 0.11).cos() * 0.85;
            }
            if t == 55 {
                for x in &mut k {
                    *x *= 7.5; // Heavy-hitter anchor
                }
            }
            kv_f32.store(0, t, &k, &v);
            kv_nv.store(0, t, &k, &v);
            kv_f32.store(1, t, &k, &v);
            kv_nv.store(1, t, &k, &v);
        }

        // Verify dot_f32_nvfp4 matches exact dot with dequantized row
        let mut k_deq = vec![0.0f32; kvh * hd];
        let mut v_deq = vec![0.0f32; kvh * hd];
        kv_nv.load_f32(0, 17, &mut k_deq, &mut v_deq);
        let d_direct = kv_nv.dot_k(0, 17, 1, &q);
        let d_deq = simd::dot_f32(&q, &k_deq[hd..2 * hd]);
        assert!((d_direct - d_deq).abs() < 1e-5, "direct={d_direct} vs deq={d_deq}");

        // Verify flash_gqa_head matches two-pass NvFp4 exactly & stays close to F32 oracle
        let mut scores = vec![0.0f32; n_pos];
        let mut two_pass_nv = vec![0.0f32; hd];
        let mut flash_nv = vec![0.0f32; hd];
        let mut flash_f32 = vec![0.0f32; hd];
        kv_nv.scores_k(0, n_pos, 1, &q, scale, &mut scores);
        simd::softmax_inplace(&mut scores);
        kv_nv.acc_v_range(0, n_pos, 1, &scores, &mut two_pass_nv);
        kv_nv.flash_gqa_head(0, n_pos, 1, &q, scale, &mut flash_nv);
        kv_f32.flash_gqa_head(0, n_pos, 1, &q, scale, &mut flash_f32);

        let flash_vs_twopass = two_pass_nv
            .iter()
            .zip(flash_nv.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(flash_vs_twopass < 1e-5, "flash vs two-pass err={flash_vs_twopass}");

        let nv_vs_f32_mae: f32 = flash_f32
            .iter()
            .zip(flash_nv.iter())
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / hd as f32;
        assert!(nv_vs_f32_mae < 0.06, "NvFp4 vs F32 flash MAE={nv_vs_f32_mae}");

        // Verify H2O retains heavy-hitter token 55 + compact/shift work cleanly
        let keep = kv_nv.compute_h2o_keep_plan(4, 24, n_pos, 32);
        assert!(keep.contains(&55), "NvFp4 H2O must keep heavy-hitter 55");

        // 4. NJKV1 serialize/deserialize roundtrip + tag byte 3u8 verification
        let ids: Vec<usize> = (100..100 + n_pos).collect();
        let fp = "qwen4-nvfp4-test";
        let blob = kv_nv.serialize_njkv1(fp, &ids, n_pos);
        // Header: 8 magic + 2 fp_len + fp_len bytes + q_code byte
        let q_code_off = 10 + fp.len();
        assert_eq!(blob[q_code_off], 3u8, "NJKV1 q_code tag byte for NvFp4 must be 3u8");

        let mut restored = KvCache::new(KvQuant::NvFp4, 2, 160, kvh, hd);
        let (r_ids, r_pos) = restored
            .deserialize_njkv1(fp, &blob)
            .expect("NvFp4 NJKV1 deserialize must succeed");
        assert_eq!(r_pos, n_pos);
        assert_eq!(r_ids, ids);

        let mut flash_restored = vec![0.0f32; hd];
        restored.flash_gqa_head(0, n_pos, 1, &q, scale, &mut flash_restored);
        assert_eq!(flash_nv, flash_restored, "Restored NvFp4 KV must be bit-identical");

        // Verify shift_sink & compact_kv_h2o on NvFp4
        restored.compact_kv_h2o(&keep, |_li, _old_p, _new_p, k_head| {
            k_head[0] *= 1.0;
        });
        restored.shift_sink(4, 4, keep.len());
    }

    #[test]
    fn basin_kv_tier_sphere_int4_needle_retrieval_staging_and_exact_online_merge() {
        let layers = 2;
        let kvh = 2;
        let hd = 64;
        let kvd = kvh * hd;
        let n_blocks = 120usize; // 120 * 16 = 1920 cold tokens (> 100 blocks!)
        let needle_block = 73usize;

        let mut basin = BasinKvTier::new(layers, kvh, hd, 0);
        basin.reserve_blocks(n_blocks + 4, 32);

        // Construct a distinct unit-ish needle query direction
        let mut q_needle = vec![0.0f32; hd];
        for d in 0..hd {
            q_needle[d] = if d % 4 == 0 { 1.0 } else if d % 4 == 2 { -1.0 } else { 0.0 };
        }

        // Populate 120 cold blocks with pseudo-random background + strong needle in block 73
        let mut blk_k = vec![0.0f32; BASIN_BLOCK_TOKENS * kvd];
        let mut blk_v = vec![0.0f32; BASIN_BLOCK_TOKENS * kvd];
        for b in 0..n_blocks {
            for t in 0..BASIN_BLOCK_TOKENS {
                let gpos = b * BASIN_BLOCK_TOKENS + t;
                for kh in 0..kvh {
                    for d in 0..hd {
                        let base = t * kvd + kh * hd + d;
                        // Background keys orthogonal-ish / zero-mean noise
                        blk_k[base] = (((gpos * 31 + kh * 17 + d * 7) as f32) * 0.37).sin() * 0.25;
                        blk_v[base] = (((gpos * 19 + kh * 13 + d * 5) as f32) * 0.29).cos() * 0.5;
                    }
                    if b == needle_block && kh == 1 {
                        // Embed needle in block 73 head 1
                        for d in 0..hd {
                            blk_k[t * kvd + kh * hd + d] += q_needle[d] * 1.4;
                            blk_v[t * kvd + kh * hd + d] = if d == 7 { 5.0 } else { 0.0 };
                        }
                    }
                }
            }
            basin.demote_block(0, &blk_k, &blk_v, BASIN_BLOCK_TOKENS);
            basin.demote_block(1, &blk_k, &blk_v, BASIN_BLOCK_TOKENS);
        }

        assert_eq!(basin.cold_tokens(), n_blocks * BASIN_BLOCK_TOKENS);
        assert!(basin.cold_bytes() > 0);
        assert!(basin.index_bytes() > 0);

        // 1. SPHERE_INT4 top-K needle retrieval: needle block 73 must rank #0 and anchor block 0 must be kept!
        let mut selected = Vec::with_capacity(16);
        basin.select_top_blocks(0, 1, &q_needle, 8, &mut selected);
        assert_eq!(selected.len(), 8);
        assert!(selected.contains(&0), "Anchor block 0 must always be retained");
        assert_eq!(
            selected[0], needle_block,
            "Needle block {needle_block} must be retrieved at rank 0 (got {:?})",
            selected
        );
        assert_eq!(basin.total_queries(), 1);
        assert_eq!(basin.total_blocks_scanned(), n_blocks as u64);

        // 2. Speculative staging isolation: rollback MUST leave cold store completely untouched!
        let cold_toks_before = basin.cold_tokens();
        let cold_bytes_before = basin.cold_bytes();
        let idx_bytes_before = basin.index_bytes();
        let draft_k = vec![9.0f32; 8 * kvd];
        let draft_v = vec![9.0f32; 8 * kvd];
        basin.stage_pending(0, &draft_k, &draft_v, 8);
        basin.stage_pending(1, &draft_k, &draft_v, 8);
        assert_eq!(basin.pending_tokens(0), 8);
        assert_eq!(basin.cold_tokens(), cold_toks_before, "Staged tokens must not enter cold basin yet");

        basin.rollback_pending();
        assert_eq!(basin.pending_tokens(0), 0);
        assert_eq!(basin.cold_tokens(), cold_toks_before);
        assert_eq!(basin.cold_bytes(), cold_bytes_before);
        assert_eq!(basin.index_bytes(), idx_bytes_before);

        // Partial commit: stage 10 tokens, accept only 5 -> ONLY 5 enter cold basin!
        let draft10_k = vec![0.3f32; 10 * kvd];
        let draft10_v = vec![-0.2f32; 10 * kvd];
        basin.stage_pending(0, &draft10_k, &draft10_v, 10);
        basin.stage_pending(1, &draft10_k, &draft10_v, 10);
        basin.commit_pending(5);
        assert_eq!(basin.pending_tokens(0), 0);
        assert_eq!(basin.cold_tokens(), cold_toks_before + 5);

        // 3. Exact FlashAttention online-softmax merge (Cold NVFP4 blocks + Hot NVFP4 window == Unified NVFP4)
        let cold_n = 48usize; // 3 blocks of 16
        let hot_n = 20usize;
        let total_n = cold_n + hot_n;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut unified = KvCache::new(KvQuant::NvFp4, 1, total_n, kvh, hd);
        let mut hot = KvCache::new(KvQuant::NvFp4, 1, hot_n, kvh, hd);
        let mut cold_only = BasinKvTier::new(1, kvh, hd, 0);

        let mut all_k = vec![0.0f32; total_n * kvd];
        let mut all_v = vec![0.0f32; total_n * kvd];
        for t in 0..total_n {
            for i in 0..kvd {
                all_k[t * kvd + i] = (((t * 23 + i) as f32) * 0.13).sin() * 1.1;
                all_v[t * kvd + i] = (((t * 17 + i) as f32) * 0.09).cos() * 0.9;
            }
            unified.store(0, t, &all_k[t * kvd..(t + 1) * kvd], &all_v[t * kvd..(t + 1) * kvd]);
            if t >= cold_n {
                hot.store(
                    0,
                    t - cold_n,
                    &all_k[t * kvd..(t + 1) * kvd],
                    &all_v[t * kvd..(t + 1) * kvd],
                );
            }
        }
        cold_only.demote_block(0, &all_k[..cold_n * kvd], &all_v[..cold_n * kvd], cold_n);

        let q_test: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.17).sin() * 0.8).collect();
        let mut ref_out = vec![0.0f32; hd];
        unified.flash_gqa_head(0, total_n, 0, &q_test, scale, &mut ref_out);

        let mut merged_out = vec![0.0f32; hd];
        let (mut m_acc, mut l_acc) = hot.flash_gqa_head_state(0, hot_n, 0, &q_test, scale, 0, 0.0, &mut merged_out);
        let attended = cold_only.attend_cold_selected(
            0,
            0,
            &q_test,
            scale,
            0.0,
            &[0, 1, 2],
            &mut m_acc,
            &mut l_acc,
            &mut merged_out,
        );
        assert_eq!(attended, cold_n);
        finalize_online_softmax(l_acc, &mut merged_out);

        let max_err = ref_out
            .iter()
            .zip(merged_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "Hot+Cold online-softmax merge max_err={max_err}");

        // 4. Optional file-backed spill when exceeding ram_budget_bytes
        let spill_path = std::env::temp_dir().join(format!(
            "nanojsllm_basin_spill_{}.bin",
            std::process::id()
        ));
        // Budget allows only 1 block in RAM, forcing blocks 1 & 2 to spill to disk
        let one_block_kv_bytes = 2 * BASIN_BLOCK_TOKENS * kvh * nvfp4_row_bytes(hd);
        let mut spilled = BasinKvTier::with_spill_path(1, kvh, hd, one_block_kv_bytes, Some(&spill_path));
        spilled.demote_block(0, &all_k[..cold_n * kvd], &all_v[..cold_n * kvd], cold_n);
        assert!(spilled.spilled_bytes() > 0, "Excess blocks must spill to file");
        assert!(spilled.ram_bytes() <= one_block_kv_bytes);

        let mut spill_out = vec![0.0f32; hd];
        let (mut sm, mut sl) = hot.flash_gqa_head_state(0, hot_n, 0, &q_test, scale, 0, 0.0, &mut spill_out);
        spilled.attend_cold_selected(0, 0, &q_test, scale, 0.0, &[0, 1, 2], &mut sm, &mut sl, &mut spill_out);
        finalize_online_softmax(sl, &mut spill_out);
        let spill_err = ref_out
            .iter()
            .zip(spill_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let _ = std::fs::remove_file(&spill_path);
        assert!(spill_err < 1e-5, "Spilled cold attend must match RAM exactly: err={spill_err}");
    }

    #[test]
    fn ngram_mod_pool_k4v_and_code_phase_gate_policies() {
        // 1. NgramModPool self-chaining across 3 disjoint historical spans
        let mut pool = NgramModPool::with_config(1 << 12, 3, 2, 64);
        // Span A: [10, 20, 30, 40, 50, 60]
        // Span B: [40, 50, 60, 70, 80, 90] (disjoint, overlaps on 3-gram [40,50,60])
        // Span C: [70, 80, 90, 100, 110]   (disjoint, overlaps on 3-gram [70,80,90])
        pool.ingest_span(&[10, 20, 30, 40, 50, 60]);
        pool.ingest_span(&[40, 50, 60, 70, 80, 90]);
        pool.ingest_span(&[70, 80, 90, 100, 110]);

        let mut draft = Vec::with_capacity(64);
        let n = pool.propose_into(&[10, 20, 30], &mut draft);
        assert_eq!(n, 8);
        assert_eq!(draft, vec![40, 50, 60, 70, 80, 90, 100, 110]);

        // Chunked ingestion requires > 32 unindexed tokens and leaves active tail unindexed
        let mut pool_c = NgramModPool::with_config(1 << 12, 3, 2, 64);
        let toks_32: Vec<usize> = (1..=32).collect();
        let mut last_idx = 0usize;
        assert_eq!(pool_c.ingest_chunked(&toks_32, &mut last_idx), 0);
        assert_eq!(last_idx, 0);
        let toks_65: Vec<usize> = (1..=65).collect();
        let ingested = pool_c.ingest_chunked(&toks_65, &mut last_idx);
        assert!(ingested > 0);
        assert_eq!(last_idx, 64, "Must leave active tail unindexed");

        // 5-low-round auto-reset (`accepted * 4 < drafted`)
        let r0 = pool.reset_count();
        for _ in 0..4 {
            pool.record_round(8, 1); // 1 * 4 < 8
            assert_eq!(pool.reset_count(), r0);
        }
        pool.record_round(8, 1); // 5th consecutive low round triggers reset!
        assert_eq!(pool.reset_count(), r0 + 1);
        assert_eq!(pool.used(), 0);

        // 25% load-factor auto-reset (`used * 4 > size`)
        let mut small = NgramModPool::with_config(64, 3, 2, 16);
        let big_span: Vec<usize> = (1000..1120).collect();
        small.ingest_span(&big_span);
        assert!(small.used() * 4 > small.capacity());
        small.record_round(4, 4); // even with 100% accept, >25% load triggers reset!
        assert_eq!(small.reset_count(), 1);
        assert_eq!(small.used(), 0);

        // 2. NgramMapK4V dominance gating & learned truncation
        let mut k4v = NgramMapK4V::with_config(256, 3, 12, 2);
        let key = [7, 8, 9];
        k4v.insert(&key, &[101, 102, 103, 104, 105, 106]);
        // Only 1 hit < min_hits(2) -> must NOT draft
        assert_eq!(k4v.propose_into(&key, &mut draft), 0);
        k4v.insert(&key, &[201, 202, 203, 204, 205, 206]);
        k4v.insert(&key, &[101, 102, 103, 104, 105, 106]);
        // best.hits = 2, sum_other = 1 -> 2 >= 2 * 1 -> DOMINANT!
        assert_eq!(k4v.propose_into(&key, &mut draft), 6);
        assert_eq!(draft, vec![101, 102, 103, 104, 105, 106]);

        // Competing alternative breaks dominance (best=2 < 2 * (1+1)=4)
        k4v.insert(&key, &[301, 302, 303, 304, 305, 306]);
        assert_eq!(k4v.propose_into(&key, &mut draft), 0);

        // Restore dominance (best=4 >= 2 * 2) & verify learned truncation via record_accepted
        k4v.insert(&key, &[101, 102, 103, 104, 105, 106]);
        k4v.insert(&key, &[101, 102, 103, 104, 105, 106]);
        assert_eq!(k4v.propose_into(&key, &mut draft), 6);
        k4v.record_accepted(&key, &draft, 3);
        assert_eq!(k4v.propose_into(&key, &mut draft), 3);
        assert_eq!(draft, vec![101, 102, 103]);

        // 3. CodePhaseGate ATEM channels, split fences, tool params, & retry cooldown=4
        let mut gate = CodePhaseGate::new();
        gate.feed_text("<|channel|>to=self<|message|>thinking...");
        assert_eq!(gate.channel(), AtemChannel::SelfThought);
        assert_eq!(gate.phase(), GenerationPhase::Reasoning);
        assert!(!gate.should_draft_ngram());

        gate.feed_text("<|eom|><|channel|>to=user<|message|>Here is code:\n`");
        assert_eq!(gate.channel(), AtemChannel::User);
        assert!(!gate.is_code_phase());
        gate.feed_text("``rust\nfn main() {}");
        assert!(gate.is_code_phase());
        assert_eq!(gate.phase(), GenerationPhase::CodeFence);
        assert!(gate.should_draft_ngram());

        // Commit < 8 tokens in code phase triggers retry_cooldown = 4
        gate.record_draft_commit(5);
        assert_eq!(gate.cooldown_remaining(), 4);
        assert!(!gate.should_draft_ngram());
        for rem in (1..=3).rev() {
            gate.step_cooldown();
            assert_eq!(gate.cooldown_remaining(), rem);
            assert!(!gate.should_draft_ngram());
        }
        gate.step_cooldown();
        assert_eq!(gate.cooldown_remaining(), 0);
        assert!(gate.should_draft_ngram());

        // Closing fence exits code phase; ATEM tool parameter re-enters code phase
        gate.feed_text("\n```done.<|eom|><|channel|>to=edit_file<|message|>");
        assert_eq!(gate.channel(), AtemChannel::Tool);
        assert!(!gate.is_code_phase());
        gate.feed_text("<atem:parameter name=\"new");
        assert!(!gate.is_code_phase());
        gate.feed_text("Text\">let x = 1;");
        assert!(gate.is_code_phase());
        assert_eq!(gate.phase(), GenerationPhase::ToolCodeParam);
        gate.feed_text("</atem:parameter>");
        assert!(!gate.is_code_phase());
    }

    #[test]
    fn reasoning_budget_guard_preserves_multibyte_utf8_boundaries() {
        // 1. `<think>...</think>` with 3-byte Japanese `'あ'` = [0xE3, 0x81, 0x82] split across tokens
        let close_seq = [500usize, 501usize]; // e.g. ["\n", "</think>"]
        let mut guard = ReasoningBudgetGuard::new(2, &close_seq);
        assert_eq!(guard.state(), ReasoningGuardState::Inactive);

        guard.on_token_emitted(10, b"<think>");
        assert_eq!(guard.state(), ReasoningGuardState::InReasoning);
        assert_eq!(guard.span_style(), ReasoningSpanStyle::ThinkTag);
        assert_eq!(guard.budget_remaining(), 2);

        // Reasoning token 1 (ASCII): budget 2 -> 1
        let mut emitted_bytes = Vec::<u8>::new();
        guard.on_token_emitted(20, b"ok ");
        emitted_bytes.extend_from_slice(b"ok ");
        assert_eq!(guard.budget_remaining(), 1);
        assert_eq!(guard.state(), ReasoningGuardState::InReasoning);

        // Reasoning token 2 is ONLY the leading byte 0xE3 of 3-byte Japanese 'あ'!
        // Budget hits 0 -> MUST enter WaitingUtf8Boundary, NOT ForcingClose!
        guard.on_token_emitted(21, &[0xE3]);
        emitted_bytes.push(0xE3);
        assert_eq!(guard.budget_remaining(), 0);
        assert_eq!(guard.state(), ReasoningGuardState::WaitingUtf8Boundary);
        assert_eq!(guard.utf8_pending_bytes(), 2);

        // Candidate continuation byte 0x81 MUST NOT trigger forced close!
        assert!(!guard.check_utf8_boundary(&[0x81]));
        let mut logits = vec![1.0f32; 512];
        assert_eq!(guard.mask_logits(&mut logits), None, "Must NOT force close mid-Japanese char");
        guard.on_token_emitted(22, &[0x81]);
        emitted_bytes.push(0x81);
        assert_eq!(guard.state(), ReasoningGuardState::WaitingUtf8Boundary);
        assert_eq!(guard.utf8_pending_bytes(), 1);

        // Candidate final continuation byte 0x82 MUST NOT trigger forced close yet!
        assert!(!guard.check_utf8_boundary(&[0x82]));
        assert_eq!(guard.mask_logits(&mut logits), None);
        guard.on_token_emitted(23, &[0x82]);
        emitted_bytes.push(0x82);

        // Now 'あ' is 100% complete -> guard transitions to ForcingClose!
        assert_eq!(guard.utf8_pending_bytes(), 0);
        assert_eq!(guard.state(), ReasoningGuardState::ForcingClose);
        assert_eq!(std::str::from_utf8(&emitted_bytes).unwrap(), "ok あ");

        // Mask logits for close token 0 (500)
        let mut logits1 = vec![2.5f32; 512];
        assert_eq!(guard.mask_logits(&mut logits1), Some(500));
        assert!(logits1[500].is_finite());
        assert_eq!(logits1[0], f32::NEG_INFINITY);
        assert_eq!(logits1[501], f32::NEG_INFINITY);
        guard.on_token_emitted(500, b"\n");
        assert_eq!(guard.state(), ReasoningGuardState::ForcingClose);

        // Mask logits for close token 1 (501)
        let mut logits2 = vec![-1.0f32; 512];
        assert_eq!(guard.mask_logits(&mut logits2), Some(501));
        assert!(logits2[501].is_finite());
        assert_eq!(logits2[500], f32::NEG_INFINITY);
        guard.on_token_emitted(501, b"</think>");
        assert_eq!(guard.state(), ReasoningGuardState::Closed);
        assert_eq!(guard.mask_logits(&mut logits2), None);

        // 2. ATEM `to=self<|message|>` + 4-byte emoji '🚀' = [0xF0, 0x9F, 0x9A, 0x80]
        let mut atem_guard = ReasoningBudgetGuard::new(1, &[600]);
        atem_guard.on_token_emitted(1, b"to=self");
        atem_guard.on_token_emitted(2, b"<|message|>");
        assert_eq!(atem_guard.span_style(), ReasoningSpanStyle::AtemSelf);
        assert_eq!(atem_guard.state(), ReasoningGuardState::InReasoning);

        // Emit first 2 bytes of 🚀 -> budget hits 0, enters WaitingUtf8Boundary
        let mut emoji_buf = Vec::new();
        atem_guard.on_token_emitted(3, &[0xF0, 0x9F]);
        emoji_buf.extend_from_slice(&[0xF0, 0x9F]);
        assert_eq!(atem_guard.state(), ReasoningGuardState::WaitingUtf8Boundary);
        assert!(!atem_guard.check_utf8_boundary(&[0x9A, 0x80]));

        // Emit remaining 2 bytes of 🚀 -> completes UTF-8 codepoint -> ForcingClose
        atem_guard.on_token_emitted(4, &[0x9A, 0x80]);
        emoji_buf.extend_from_slice(&[0x9A, 0x80]);
        assert_eq!(std::str::from_utf8(&emoji_buf).unwrap(), "🚀");
        assert_eq!(atem_guard.state(), ReasoningGuardState::ForcingClose);
        let mut lg = vec![0.5f32; 610];
        assert_eq!(atem_guard.mask_logits(&mut lg), Some(600));
        atem_guard.on_token_emitted(600, b"<|eom|>");
        assert_eq!(atem_guard.state(), ReasoningGuardState::Closed);
    }

    #[test]
    fn red_team_spec_regressions() {
        // SPEC-1 & SPEC-2: large finite K values avoid L2 overflow; NaN query never breaks top-K selection
        let mut basin = BasinKvTier::new(1, 1, 16, 0);
        let k_big = vec![1e24f32; 16 * 16];
        let v_big = vec![1.0f32; 16 * 16];
        basin.demote_block(0, &k_big, &v_big, 16);
        let k_ok = vec![1.0f32; 16 * 16];
        basin.demote_block(0, &k_ok, &v_big, 16);
        basin.demote_block(0, &k_ok, &v_big, 16);
        assert!(basin.layers[0].centroid_score_scales[0].is_finite() && basin.layers[0].centroid_score_scales[0] > 0.0);
        let mut q_nan = vec![1.0f32; 16];
        q_nan[0] = f32::NAN;
        let mut sel = Vec::new();
        basin.select_top_blocks(0, 0, &q_nan, 2, &mut sel);
        assert_eq!(sel.len(), 2);
        assert!(sel.contains(&0));

        // SPEC-3 & SPEC-4: record_accepted(0) never bricks K4V entry; 5th candidate increments other_hits
        let mut k4v = NgramMapK4V::with_config(128, 3, 8, 2);
        let key = [1usize, 2, 3];
        for _ in 0..4 {
            k4v.insert(&key, &[10, 11, 12, 13]);
        }
        let mut d = Vec::new();
        assert_eq!(k4v.propose_into(&key, &mut d), 4);
        k4v.record_accepted(&key, &d, 0);
        assert_eq!(k4v.propose_into(&key, &mut d), 1, "SPEC-3: accepted=0 must clamp learned_n_accepted to 1");
        // Fill remaining 3 slots with hits=2 each, then insert 5th distinct candidates -> other_hits breaks dominance
        for alt in [20usize, 30, 40] {
            k4v.insert(&key, &[alt, alt + 1]);
            k4v.insert(&key, &[alt, alt + 1]);
        }
        // Boost primary so it would dominate 3 slots (hits=14 >= 2*6=12)
        for _ in 0..10 {
            k4v.insert(&key, &[10, 11, 12, 13]);
        }
        assert_eq!(k4v.propose_into(&key, &mut d), 1);
        // Now 2 unstored 5th candidates push sum_other from 6 to 8 -> 14 < 2*8=16 -> dominance broken!
        k4v.insert(&key, &[50, 51]);
        k4v.insert(&key, &[60, 61]);
        assert_eq!(k4v.propose_into(&key, &mut d), 0, "SPEC-4: overflow other_hits must count in sum_other");

        // SPEC-5: NgramModPool handles >= 0x8000_0000 without sign-extension and ignores u32::MAX
        let mut pool = NgramModPool::with_config(256, 2, 1, 8);
        let hi_tok = 0x8000_0005usize;
        pool.ingest_span(&[1, 2, hi_tok, 7]);
        pool.ingest_span(&[9, 10, u32::MAX as usize]);
        let mut out = Vec::new();
        assert_eq!(pool.propose_into(&[1, 2], &mut out), 2);
        assert_eq!(out, vec![hi_tok, 7]);
        assert_eq!(pool.propose_into(&[9, 10], &mut out), 0);

        // SPEC-6 & SPEC-7: CodePhaseGate `to=` boundary, 4-backtick fence matching, tool-param backtick ignore, eom reset
        let mut gate = CodePhaseGate::new();
        gate.feed_text("<|channel|>to=user<|message|>auto=self goto=self into=tool proto=self ");
        assert_eq!(gate.channel(), AtemChannel::User, "SPEC-6: identifier suffixes must not hijack channel");
        gate.feed_text("````md\n```rust\nlet x = 1;\n```\nstill inside 4-tick fence\n");
        assert!(gate.is_code_phase(), "SPEC-7: 3-tick fence must not close 4-tick fence");
        gate.feed_text("````\noutside now");
        assert!(!gate.is_code_phase(), "SPEC-7: matching 4-tick fence closes code phase");
        gate.feed_text("<|eom|>");
        assert_eq!(gate.channel(), AtemChannel::Unknown, "SPEC-7: <|eom|> must reset channel");
        gate.feed_text("<atem:parameter name=\"content\">```rust\nfn f() {}\n```");
        assert!(gate.is_code_phase());
        gate.feed_text("</atem:parameter>prose");
        assert!(!gate.is_code_phase(), "SPEC-7: backticks inside tool param must not leave fence open");

        // SPEC-8: mask_logits with forced_id >= logits.len() must NOT wipe logits to -inf
        let mut g8 = ReasoningBudgetGuard::new(1, &[999]);
        g8.on_token_emitted(1, b"<think>");
        g8.on_token_emitted(2, b"a");
        assert_eq!(g8.state(), ReasoningGuardState::ForcingClose, "SPEC-9: ASCII budget=0 forces close immediately");
        let mut small_logits = vec![1.0f32, 2.0, 3.0];
        assert_eq!(g8.mask_logits(&mut small_logits), None, "SPEC-8: OOB forced_id must return None");
        assert_eq!(small_logits, vec![1.0, 2.0, 3.0], "SPEC-8: logits must remain intact on OOB forced_id");

        // SPEC-9: open + close in same piece transitions directly to Closed
        let mut g9 = ReasoningBudgetGuard::new(4, &[500]);
        g9.on_token_emitted(1, b"<think>brief</think>");
        assert_eq!(g9.state(), ReasoningGuardState::Closed);

        // SPEC-10: 24-token ATEM forced-close sequence (>16 tokens) must NOT truncate mid-header
        let close24: Vec<usize> = (100..124).collect();
        let mut g10 = ReasoningBudgetGuard::new(1, &close24);
        g10.on_token_emitted(1, b"to=self<|message|>");
        g10.on_token_emitted(2, b"x");
        assert_eq!(g10.state(), ReasoningGuardState::ForcingClose);
        let mut lg24 = vec![0.0f32; 256];
        for &exp_id in &close24 {
            assert_eq!(g10.mask_logits(&mut lg24), Some(exp_id));
            g10.on_token_emitted(exp_id, b"c");
        }
        assert_eq!(g10.state(), ReasoningGuardState::Closed);
    }

    #[test]
    fn lazy_slab_kv_cache_zero_init_growth_njkv1_and_split_fork() {
        let dims = [(2usize, 32usize), (2usize, 32usize), (0usize, 0usize)];
        let init_caps = [0usize, KvCache::SLAB_TOKENS, 0usize];
        for quant in [KvQuant::F32, KvQuant::Q8, KvQuant::K8V4, KvQuant::NvFp4] {
            let mut kv = KvCache::new_heterogeneous_with_init(quant, &dims, &init_caps, 16384, 2, 32);
            assert_eq!(kv.layer_alloc_tokens(0), 0, "GPU-resident layer 0 must commit 0 CPU tokens upfront");
            assert_eq!(kv.layer_alloc_tokens(1), 512, "CPU tail layer 1 must pre-allocate SLAB_TOKENS=512");
            assert_eq!(kv.layer_alloc_tokens(2), 0);

            let k_in: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.125).collect();
            let v_in: Vec<f32> = (0..64).map(|i| ((63 - i) as f32) * 0.0625).collect();
            // Write across slab boundaries on layer 1 (512 -> 1024 -> 2048), leaving layer 0 at 0 tokens
            for p in [0usize, 1, 511, 512, 1025] {
                kv.store(1, p, &k_in, &v_in);
            }
            assert_eq!(kv.layer_alloc_tokens(0), 0);
            assert_eq!(kv.layer_alloc_tokens(1), 2048);

            // Split-Resident maintenance & prefix-fork must never panic when layer 0 has 0 CPU tokens
            let mut ko = [0.0f32; 64];
            let mut vo = [0.0f32; 64];
            kv.load_f32(0, 10, &mut ko, &mut vo);
            assert!(ko.iter().all(|&x| x == 0.0));
            let mut fork = KvCache::new_heterogeneous_with_init(quant, &dims, &init_caps, 16384, 2, 32);
            assert!(fork.copy_prefix_from(&kv, 1026));
            assert_eq!(fork.layer_alloc_tokens(0), 0);
            assert!(fork.layer_alloc_tokens(1) >= 1026);

            let keep = fork.compute_h2o_keep_plan(2, 10, 64, 16);
            assert_eq!(keep.len(), 54);
            fork.compact_kv_h2o(&keep, |_, _, _, _| {});
            fork.shift_sink(2, 4, 54);
            fork.transform_k_range(0, 32, |_, _| {});

            // NJKV1 serialize/deserialize into a 0-init cache grows capacity on demand
            let ids = vec![11usize, 22, 33, 44];
            let blob = kv.serialize_njkv1("muse-30b-fp", &ids, 1026);
            let mut restored = KvCache::new_heterogeneous_with_init(quant, &dims, &[0, 0, 0], 16384, 2, 32);
            let (r_ids, r_pos) = restored.deserialize_njkv1("muse-30b-fp", &blob).expect("njkv1 lazy restore");
            assert_eq!(r_ids, ids);
            assert_eq!(r_pos, 1026);
            assert!(restored.layer_alloc_tokens(0) >= 1026);
            assert!(restored.layer_alloc_tokens(1) >= 1026);

            // Stale destination KV on layer 0 (`restored` has >=1026 tokens) MUST be truncated to 0 when forking from `kv` (`layer 0 == 0` tokens)!
            assert!(restored.copy_prefix_from(&kv, 64));
            assert_eq!(restored.layer_alloc_tokens(0), 0, "copy_prefix_from must wipe stale destination KV when src layer has 0 tokens");
            restored.load_f32(0, 0, &mut ko, &mut vo);
            assert!(ko.iter().all(|&x| x == 0.0));

            // Out-of-bounds layer index & oversized finalize_v_head slice must never panic
            restored.store(99, 0, &k_in, &v_in);
            assert_eq!(restored.dot_k(99, 0, 0, &k_in[..32]), 0.0);
            let mut sc_oob = [1.0f32; 4];
            restored.scores_k(99, 4, 0, &k_in[..32], 1.0, &mut sc_oob);
            assert_eq!(sc_oob, [0.0; 4]);
            let mut oversized_v = [0.0f32; 40];
            restored.acc_v_range(99, 4, 0, &[0.25; 4], &mut oversized_v);
            restored.finalize_v_head(1, &mut oversized_v);
            restored.finalize_v_head(99, &mut oversized_v);
        }
    }
}
