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
}

impl KvQuant {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "q8" | "q8_0" | "f16" => Self::Q8,
            "k8v4" | "q4" | "k8v4_fwht" => Self::K8V4,
            _ => Self::F32,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::K8V4 => "k8v4",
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

    /// Allocate heterogeneous per-layer KV storage (`(0, 0)` for attention-less or shared-KV layers,
    /// e.g. Gemma-4 alternating SWA `(8, 256)` and Global `(4, 512)` or DeepSeek MLA).
    pub fn new_heterogeneous(
        quant: KvQuant,
        layer_dims: &[(usize, usize)],
        ctx: usize,
        default_kv_heads: usize,
        default_head_dim: usize,
    ) -> Self {
        let mut data = Vec::with_capacity(layer_dims.len());
        for &(kvh, hd) in layer_dims {
            if kvh == 0 || hd == 0 {
                data.push(KvLayer::Empty);
                continue;
            }
            let kvd = kvh * hd;
            let use_fwht = hd.is_power_of_two() && hd >= 16;
            match quant {
                KvQuant::F32 => data.push(KvLayer::F32 {
                    k: vec![0.0f32; ctx * kvd],
                    v: vec![0.0f32; ctx * kvd],
                }),
                KvQuant::Q8 => data.push(KvLayer::Q8 {
                    kq: vec![0i8; ctx * kvd],
                    ks: vec![0.0f32; ctx * kvh],
                    vq: vec![0i8; ctx * kvd],
                    vs: vec![0.0f32; ctx * kvh],
                }),
                KvQuant::K8V4 => {
                    let head_v4 = (hd + 1) / 2;
                    let tok_v4 = kvh * head_v4;
                    data.push(KvLayer::K8V4 {
                        kq: vec![0i8; ctx * kvd],
                        ks: vec![0.0f32; ctx * kvh],
                        vq4: vec![0u8; ctx * tok_v4],
                        vs: vec![0.0f32; ctx * kvh],
                        vm: vec![0.0f32; ctx * kvh],
                        use_fwht,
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
        }
    }

    /// Dequantize K and V vectors `[kv_dim]` for `(layer, pos)` back into FP32 (for GPU KV sync / inspection).
    pub fn load_f32(&self, layer: usize, pos: usize, k_out: &mut [f32], v_out: &mut [f32]) {
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if pos >= self.ctx || kvd == 0 || k_out.len() < kvd || v_out.len() < kvd {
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
        if n_pos == 0 {
            return true;
        }
        for (li, (dst_l, src_l)) in self.data.iter_mut().zip(src.data.iter()).enumerate() {
            let (kvh, hd, kvd) = src.layer_geom(li);
            let head_v4 = (hd + 1) / 2;
            let tok_v4 = kvh * head_v4;
            match (dst_l, src_l) {
                (KvLayer::Empty, KvLayer::Empty) => {}
                (KvLayer::F32 { k: dk, v: dv }, KvLayer::F32 { k: sk, v: sv }) => {
                    dk[..n_pos * kvd].copy_from_slice(&sk[..n_pos * kvd]);
                    dv[..n_pos * kvd].copy_from_slice(&sv[..n_pos * kvd]);
                }
                (
                    KvLayer::Q8 { kq: dkq, ks: dks, vq: dvq, vs: dvs },
                    KvLayer::Q8 { kq: skq, ks: sks, vq: svq, vs: svs },
                ) => {
                    dkq[..n_pos * kvd].copy_from_slice(&skq[..n_pos * kvd]);
                    dks[..n_pos * kvh].copy_from_slice(&sks[..n_pos * kvh]);
                    dvq[..n_pos * kvd].copy_from_slice(&svq[..n_pos * kvd]);
                    dvs[..n_pos * kvh].copy_from_slice(&svs[..n_pos * kvh]);
                }
                (
                    KvLayer::K8V4 { kq: dkq, ks: dks, vq4: dv4, vs: dvs, vm: dvm, .. },
                    KvLayer::K8V4 { kq: skq, ks: sks, vq4: sv4, vs: svs, vm: svm, .. },
                ) => {
                    dkq[..n_pos * kvd].copy_from_slice(&skq[..n_pos * kvd]);
                    dks[..n_pos * kvh].copy_from_slice(&sks[..n_pos * kvh]);
                    dv4[..n_pos * tok_v4].copy_from_slice(&sv4[..n_pos * tok_v4]);
                    dvs[..n_pos * kvh].copy_from_slice(&svs[..n_pos * kvh]);
                    dvm[..n_pos * kvh].copy_from_slice(&svm[..n_pos * kvh]);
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
        let push_f32s = |dst: &mut Vec<u8>, s: &[f32]| {
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4) };
            dst.extend_from_slice(raw);
        };
        let push_i8s = |dst: &mut Vec<u8>, s: &[i8]| {
            let raw = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len()) };
            dst.extend_from_slice(raw);
        };
        for (li, l) in self.data.iter().enumerate() {
            let (lkvh, lhd, lkvd) = self.layer_geom(li);
            let ltok_v4 = lkvh * ((lhd + 1) / 2);
            match l {
                KvLayer::Empty => out.push(0),
                KvLayer::F32 { k, v } => {
                    out.push(1);
                    push_f32s(&mut out, &k[..p * lkvd]);
                    push_f32s(&mut out, &v[..p * lkvd]);
                }
                KvLayer::Q8 { kq, ks, vq, vs } => {
                    out.push(2);
                    push_i8s(&mut out, &kq[..p * lkvd]);
                    push_f32s(&mut out, &ks[..p * lkvh]);
                    push_i8s(&mut out, &vq[..p * lkvd]);
                    push_f32s(&mut out, &vs[..p * lkvh]);
                }
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    out.push(3);
                    push_i8s(&mut out, &kq[..p * lkvd]);
                    push_f32s(&mut out, &ks[..p * lkvh]);
                    out.extend_from_slice(&vq4[..p * ltok_v4]);
                    push_f32s(&mut out, &vs[..p * lkvh]);
                    push_f32s(&mut out, &vm[..p * lkvh]);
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

        // Pass 2 (COMMIT): guaranteed infallible copy into `self.data`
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
                _ => unreachable!(),
            }
        }
        Some((ids, pos))
    }

    /// Compute `<q_head, K[layer, t, kh]>` directly against stored KV format using AVX2 SIMD.
    #[inline]
    pub fn dot_k(&self, layer: usize, t: usize, kh: usize, q_head: &[f32]) -> f32 {
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || t >= self.ctx || q_head.len() < hd {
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
        }
    }

    /// Accumulate `out_head += weight * V[layer, t, kh]`.
    #[inline]
    pub fn acc_v(&self, layer: usize, t: usize, kh: usize, weight: f32, out_head: &mut [f32]) {
        if weight == 0.0 {
            return;
        }
        let (kvh, hd, kvd) = self.layer_geom(layer);
        if kvd == 0 || kh >= kvh || t >= self.ctx || out_head.len() < hd {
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
        let n_pos = n_pos.min(self.ctx).min(weights.len());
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
        }
    }

    /// Apply inverse FWHT on accumulated attention output head when `K8V4` FWHT is active.
    #[inline]
    pub fn finalize_v_head(&self, layer: usize, out_head: &mut [f32]) {
        if let KvLayer::K8V4 { use_fwht: true, .. } = &self.data[layer] {
            simd_q8::fwht_inplace(out_head);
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
        let n_pos = n_pos.min(self.ctx);
        let kh_off = kh * hd;
        out_head[..hd].fill(0.0);
        if n_pos == 0 {
            return;
        }
        let t_start = if swa_window > 0 && n_pos > swa_window {
            n_pos - swa_window
        } else {
            0
        };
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
        }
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
        // Cross-layer Heavy-Hitter salience: sample ONLY active attention layers (skip KvLayer::Empty)
        let active_layers: Vec<usize> = self
            .data
            .iter()
            .enumerate()
            .filter_map(|(l, kv_l)| if matches!(kv_l, KvLayer::Empty) { None } else { Some(l) })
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
            if kvd == 0 {
                continue;
            }
            let tok_v4 = kvh * ((hd + 1) / 2);
            tmp.resize(hd, 0.0);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, v } => {
                    for (new_p, &old_p) in keep_indices.iter().enumerate() {
                        if old_p == new_p {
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
                        if old_p == new_p {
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
                        if old_p == new_p {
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
            if kvd == 0 {
                continue;
            }
            let tok_v4 = kvh * ((hd + 1) / 2);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, v } => {
                    k.copy_within(src_start * kvd..(src_start + keep_tail) * kvd, sink * kvd);
                    v.copy_within(src_start * kvd..(src_start + keep_tail) * kvd, sink * kvd);
                }
                KvLayer::Q8 { kq, ks, vq, vs } => {
                    kq.copy_within(src_start * kvd..(src_start + keep_tail) * kvd, sink * kvd);
                    ks.copy_within(src_start * kvh..(src_start + keep_tail) * kvh, sink * kvh);
                    vq.copy_within(src_start * kvd..(src_start + keep_tail) * kvd, sink * kvd);
                    vs.copy_within(src_start * kvh..(src_start + keep_tail) * kvh, sink * kvh);
                }
                KvLayer::K8V4 { kq, ks, vq4, vs, vm, .. } => {
                    kq.copy_within(src_start * kvd..(src_start + keep_tail) * kvd, sink * kvd);
                    ks.copy_within(src_start * kvh..(src_start + keep_tail) * kvh, sink * kvh);
                    vq4.copy_within(
                        src_start * tok_v4..(src_start + keep_tail) * tok_v4,
                        sink * tok_v4,
                    );
                    vs.copy_within(src_start * kvh..(src_start + keep_tail) * kvh, sink * kvh);
                    vm.copy_within(src_start * kvh..(src_start + keep_tail) * kvh, sink * kvh);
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
            if kvd == 0 {
                continue;
            }
            tmp.resize(hd, 0.0);
            match &mut self.data[li] {
                KvLayer::Empty => {}
                KvLayer::F32 { k, .. } => {
                    for p in start_pos..end_pos {
                        for kh in 0..kvh {
                            let off = p * kvd + kh * hd;
                            f(li, &mut k[off..off + hd]);
                        }
                    }
                }
                KvLayer::Q8 { kq, ks, .. } | KvLayer::K8V4 { kq, ks, .. } => {
                    for p in start_pos..end_pos {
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

    // Zero-copy repeat penalty table: avoid cloning 600KB-1MB logits Vec!
    // Stores sorted unique `(tok_id, penalized_logit)` pairs (typically <= 64 entries).
    let mut rp_ov: Vec<(usize, f32)> = Vec::new();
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
        for entry in &mut rp_ov {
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
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(cap_hi);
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
    for c in &mut cands {
        let p = ((c.1 - m) * inv_t).exp();
        c.1 = p;
        sum_p += p;
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return cands[0].0;
    }
    for c in &mut cands {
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
            for c in &mut cands {
                c.1 /= renorm;
            }
        }
    }

    let u = philox_uniform(params.seed, step_idx);
    let mut acc = 0.0f32;
    for &(id, p) in &cands {
        acc += p;
        if u <= acc {
            return id;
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
}
