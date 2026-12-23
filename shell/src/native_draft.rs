//! Pure-Rust Real Speculative Decoding (Betelgeuse Speculation Suite):
//! 1. Standalone Small Draft GGUF Model (`NativeDrafter::Standalone`) with lossless batched verification & KV rollback
//! 2. Gemma-4 `nextn` Multi-Token Prediction (`MtpDrafter` — loads real `mtp-gemma-4-12B-it.gguf`!)
//! 3. `DFlash` & `DFlash-2` Non-Causal Block-Diffusion Drafter (`DFlashDrafter` — dynamic 2-stage block-local
//!    depthwise causal conv, bilinear top-K selector lattice, 2304-cell sliding draft KV ring)
//! 4. `DSpark` Semi-Autoregressive Markov / Gated-RNN + Confidence Early-Halt Head (`DSparkMarkovHead`)
//! 5. Adaptive Verification Width Controllers (`Da2WidthController` `{7, 15}` snap, `DaRenewalController` renewal-reward EMA)
//! 6. Exact Temperature Rejection Sampling (`speculative_verify_probabilistic`, Leviathan-Kalmanovitch)
//! 7. `SoloSpec` Single-Pass `3D + 2` Split-Tail Self-Speculation (`SoloSpecPlan`)
//! 8. `ChainedSpecDrafter` (`NgramModPool` + `CodePhaseGate` -> neural drafter fallthrough + telemetry)
//!
//! Zero external Cargo crates. Zero hot-path heap allocations.

use crate::cuda_gpu::{self, CudaRuntime};
use crate::gpu_probe::global_telemetry;
use crate::native_llm::{NativeModel, NativeSession, NativeStats, QMat};
use crate::native_spec::{
    sample_next, CodePhaseGate, KvCache, KvQuant, NgramMapK4V, NgramModPool, SampleParams,
};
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

/// Bounded DFlash draft KV ring limits (~11 MiB even at 1M target context).
pub const DFLASH_KV_RING_MAX: usize = 2304;
pub const DFLASH_KV_RING_KEEP: usize = 2048;

/// Default SoloSpec mask token ID.
pub const SOLOSPEC_DEFAULT_MASK_TOK: usize = 201_818;

/// Deterministic Philox4x32-7 uniform PRNG returning `[0.0, 1.0)` (zero allocations).
#[inline]
fn philox_u01(seed: u64, step: u64) -> f32 {
    let mut c0 = step as u32;
    let mut c1 = (step >> 32) as u32;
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

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn apply_softcap_scalar(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        (x / cap).tanh() * cap
    } else {
        x
    }
}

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
        let mut out = vec![0.0f32; self.target_dim];
        let mut scratch = MtpScratch::new(self);
        self.propose_hidden_into(tok_emb, target_hidden, &mut scratch, &mut out);
        out
    }

    /// Zero-allocation hidden-state projection using caller-owned `MtpScratch`.
    pub fn propose_hidden_into(
        &self,
        tok_emb: &[f32],
        target_hidden: &[f32],
        scratch: &mut MtpScratch,
        out: &mut [f32],
    ) {
        let data = self.mmap.as_slice();
        let td = self.target_dim;
        if out.len() < td {
            return;
        }
        scratch.ensure(self);
        scratch.e_buf[..td].fill(0.0);
        scratch.h_buf[..td].fill(0.0);
        let ne = td.min(tok_emb.len());
        let nh = td.min(target_hidden.len());
        scratch.e_buf[..ne].copy_from_slice(&tok_emb[..ne]);
        scratch.h_buf[..nh].copy_from_slice(&target_hidden[..nh]);
        if let Some(ref en) = self.enorm {
            if en.len() >= td {
                simd::rms_norm_inplace_f32(&mut scratch.e_buf[..td], &en[..td], self.eps);
            }
        }
        if let Some(ref hn) = self.hnorm {
            if hn.len() >= td {
                simd::rms_norm_inplace_f32(&mut scratch.h_buf[..td], &hn[..td], self.eps);
            }
        }
        let cols = self.pre_proj.cols;
        scratch.cat[..cols].fill(0.0);
        let c1 = td.min(cols);
        scratch.cat[..c1].copy_from_slice(&scratch.e_buf[..c1]);
        let c2 = td.min(cols.saturating_sub(td));
        if c2 > 0 {
            scratch.cat[td..td + c2].copy_from_slice(&scratch.h_buf[..c2]);
        }

        simd_q8::matvec_quant_q8_into(
            self.pre_proj.dtype,
            self.pre_proj.slice(data),
            &scratch.cat[..cols],
            self.pre_proj.rows,
            cols,
            &mut scratch.mid[..self.hidden_dim],
        );
        if let Some(ref on) = self.out_norm {
            let mlen = self.hidden_dim;
            if on.len() >= mlen {
                simd::rms_norm_inplace_f32(&mut scratch.mid[..mlen], &on[..mlen], self.eps);
            }
        }
        if self.post_proj.cols == self.hidden_dim && self.post_proj.rows == td {
            simd_q8::matvec_quant_q8_into(
                self.post_proj.dtype,
                self.post_proj.slice(data),
                &scratch.mid[..self.hidden_dim],
                self.post_proj.rows,
                self.post_proj.cols,
                &mut out[..td],
            );
        } else {
            out[..td].fill(0.0);
            let n = td.min(self.hidden_dim);
            out[..n].copy_from_slice(&scratch.mid[..n]);
        }
    }

    /// Zero-allocation multi-step autoregressive MTP proposal (writes draft tokens & calibrated probabilities).
    #[allow(clippy::too_many_arguments)]
    pub fn propose_tokens_with_probs(
        &self,
        target: &NativeModel,
        anchor_tok: usize,
        anchor_hidden: &[f32],
        k_steps: usize,
        reply_hist: &[usize],
        sample: &SampleParams,
        step_counter: u64,
        scratch: &mut MtpScratch,
        out_toks: &mut Vec<usize>,
        out_probs: &mut Vec<f32>,
        mut out_q_dists: Option<&mut [f32]>,
    ) {
        out_toks.clear();
        out_probs.clear();
        let vocab = target.vocab;
        let td = self.target_dim;
        if k_steps == 0 || vocab == 0 || target.dim != td || anchor_hidden.len() < td {
            return;
        }
        scratch.ensure_with_vocab(self, vocab);
        scratch.cur_hidden[..td].copy_from_slice(&anchor_hidden[..td]);
        scratch.hist_buf.clear();
        scratch.hist_buf.extend_from_slice(reply_hist);

        let (th, th_shard) = target.lm_head_qmat();
        let raw_head = th.slice(th_shard);
        let mut cur_tok = anchor_tok;
        for step in 0..k_steps {
            target.dequant_raw_tokens_into(&[cur_tok], 1.0, &mut scratch.tok_emb[..td]);
            let data = self.mmap.as_slice();
            scratch.e_buf[..td].copy_from_slice(&scratch.tok_emb[..td]);
            scratch.h_buf[..td].copy_from_slice(&scratch.cur_hidden[..td]);
            if let Some(ref en) = self.enorm {
                if en.len() >= td {
                    simd::rms_norm_inplace_f32(&mut scratch.e_buf[..td], &en[..td], self.eps);
                }
            }
            if let Some(ref hn) = self.hnorm {
                if hn.len() >= td {
                    simd::rms_norm_inplace_f32(&mut scratch.h_buf[..td], &hn[..td], self.eps);
                }
            }
            let cols = self.pre_proj.cols;
            scratch.cat[..cols].fill(0.0);
            let c1 = td.min(cols);
            scratch.cat[..c1].copy_from_slice(&scratch.e_buf[..c1]);
            let c2 = td.min(cols.saturating_sub(td));
            if c2 > 0 {
                scratch.cat[td..td + c2].copy_from_slice(&scratch.h_buf[..c2]);
            }
            simd_q8::matvec_quant_q8_into(
                self.pre_proj.dtype,
                self.pre_proj.slice(data),
                &scratch.cat[..cols],
                self.pre_proj.rows,
                cols,
                &mut scratch.mid[..self.hidden_dim],
            );
            if let Some(ref on) = self.out_norm {
                let mlen = self.hidden_dim;
                if on.len() >= mlen {
                    simd::rms_norm_inplace_f32(&mut scratch.mid[..mlen], &on[..mlen], self.eps);
                }
            }
            if self.post_proj.cols == self.hidden_dim && self.post_proj.rows == td {
                simd_q8::matvec_quant_q8_into(
                    self.post_proj.dtype,
                    self.post_proj.slice(data),
                    &scratch.mid[..self.hidden_dim],
                    self.post_proj.rows,
                    self.post_proj.cols,
                    &mut scratch.next_hidden[..td],
                );
            } else {
                scratch.next_hidden[..td].fill(0.0);
                let n = td.min(self.hidden_dim);
                scratch.next_hidden[..n].copy_from_slice(&scratch.mid[..n]);
            }
            scratch.cur_hidden[..td].copy_from_slice(&scratch.next_hidden[..td]);

            // Project predicted hidden state through target LM head
            let mut head_done = false;
            if !th.hadamard_folded {
                if let Some(cc) = target.cuda() {
                    if let Some(d_head) = cc.get_key(th.cache_key()) {
                        if cc.rt.matmul_resident(
                            th.dtype,
                            d_head,
                            &scratch.cur_hidden[..td],
                            1,
                            vocab,
                            td,
                            &mut scratch.logits[..vocab],
                        ) {
                            head_done = true;
                        }
                    }
                }
            }
            if !head_done {
                simd_q8::matvec_quant_q8_into(
                    th.dtype,
                    raw_head,
                    &scratch.cur_hidden[..td],
                    vocab,
                    td,
                    &mut scratch.logits[..vocab],
                );
            }
            apply_target_logit_transforms(target, &mut scratch.logits[..vocab], sample);

            let (d_tok, q_prob) = sample_token_and_dist(
                &scratch.logits[..vocab],
                &scratch.hist_buf,
                sample,
                step_counter + step as u64,
                &mut scratch.p_buf[..vocab],
                &mut scratch.res_buf[..vocab],
            );
            if d_tok >= vocab {
                break;
            }
            if let Some(ref mut qd) = out_q_dists {
                if (step + 1) * vocab <= qd.len() {
                    qd[step * vocab..(step + 1) * vocab].copy_from_slice(&scratch.p_buf[..vocab]);
                }
            }
            out_toks.push(d_tok);
            out_probs.push(q_prob);
            scratch.hist_buf.push(d_tok);
            cur_tok = d_tok;
            if target.stop_ids.contains(&d_tok) {
                break;
            }
        }
    }
}

/// Reusable zero-allocation scratch workspace for `MtpDrafter`.
pub struct MtpScratch {
    e_buf: Vec<f32>,
    h_buf: Vec<f32>,
    cat: Vec<f32>,
    mid: Vec<f32>,
    tok_emb: Vec<f32>,
    cur_hidden: Vec<f32>,
    next_hidden: Vec<f32>,
    logits: Vec<f32>,
    p_buf: Vec<f32>,
    res_buf: Vec<f32>,
    hist_buf: Vec<usize>,
}

impl MtpScratch {
    pub fn new(mtp: &MtpDrafter) -> Self {
        Self {
            e_buf: vec![0.0f32; mtp.target_dim],
            h_buf: vec![0.0f32; mtp.target_dim],
            cat: vec![0.0f32; mtp.pre_proj.cols],
            mid: vec![0.0f32; mtp.hidden_dim],
            tok_emb: vec![0.0f32; mtp.target_dim],
            cur_hidden: vec![0.0f32; mtp.target_dim],
            next_hidden: vec![0.0f32; mtp.target_dim],
            logits: Vec::new(),
            p_buf: Vec::new(),
            res_buf: Vec::new(),
            hist_buf: Vec::with_capacity(512),
        }
    }

    fn ensure(&mut self, mtp: &MtpDrafter) {
        if self.e_buf.len() < mtp.target_dim {
            self.e_buf.resize(mtp.target_dim, 0.0);
        }
        if self.h_buf.len() < mtp.target_dim {
            self.h_buf.resize(mtp.target_dim, 0.0);
        }
        if self.cat.len() < mtp.pre_proj.cols {
            self.cat.resize(mtp.pre_proj.cols, 0.0);
        }
        if self.mid.len() < mtp.hidden_dim {
            self.mid.resize(mtp.hidden_dim, 0.0);
        }
        if self.tok_emb.len() < mtp.target_dim {
            self.tok_emb.resize(mtp.target_dim, 0.0);
        }
        if self.cur_hidden.len() < mtp.target_dim {
            self.cur_hidden.resize(mtp.target_dim, 0.0);
        }
        if self.next_hidden.len() < mtp.target_dim {
            self.next_hidden.resize(mtp.target_dim, 0.0);
        }
    }

    fn ensure_with_vocab(&mut self, mtp: &MtpDrafter, vocab: usize) {
        self.ensure(mtp);
        if self.logits.len() < vocab {
            self.logits.resize(vocab, 0.0);
        }
        if self.p_buf.len() < vocab {
            self.p_buf.resize(vocab, 0.0);
        }
        if self.res_buf.len() < vocab {
            self.res_buf.resize(vocab, 0.0);
        }
    }
}

// ============================================================================
// DFlash-2 Zero-Alloc Dynamic 2-Stage Block-Local Causal Conv & Selector Lattice
// ============================================================================

/// Zero-allocation DFlash-2 2-stage dynamic block-local depthwise causal convolution.
///
/// Computes dynamic weights `W = dyn_broadcast + conv_base` with logical layout
/// `[dim, conv_k, 2, seq_len]` (where `dim` is the innermost stride-1 axis):
/// - `conv_base`: `[dim, conv_k, 2]` (length `2 * conv_k * dim`, indexed `((side * conv_k) + k) * dim + c`)
/// - `conv_proj_out`: `[n_groups, conv_k, 2, seq_len]` where `n_groups = (dim + group_size - 1) / group_size`,
///   indexed `t * (2 * conv_k * n_groups) + ((side * conv_k) + k) * n_groups + (c / group_size)`
/// - `cur`: `[seq_len, dim]` in/out activation buffer
/// - `scratch`: caller-owned scratch buffer of length `>= seq_len * dim`
///
/// Executes `side = 0` (`cur -> scratch`) then `side = 1` (`scratch -> cur`) as two cascaded
/// block-local depthwise causal convolutions with zero left-padding (strictly zero cross-block leakage).
#[allow(clippy::too_many_arguments)]
pub fn apply_dflash2_conv_2stage(
    cur: &mut [f32],
    scratch: &mut [f32],
    seq_len: usize,
    dim: usize,
    conv_k: usize,
    group_size: usize,
    conv_base: &[f32],
    conv_proj_out: &[f32],
) {
    if seq_len == 0 || dim == 0 || conv_k == 0 {
        return;
    }
    let total = match seq_len.checked_mul(dim) {
        Some(n) => n,
        None => return,
    };
    if cur.len() < total || scratch.len() < total {
        return;
    }
    let gs = group_size.max(1);
    let n_groups = (dim + gs - 1) / gs;
    let tok_dyn_stride = 2 * conv_k * n_groups;
    let has_base = conv_base.len() >= 2 * conv_k * dim;
    let has_dyn = conv_proj_out.len() >= seq_len * tok_dyn_stride;
    if !has_base && !has_dyn {
        return;
    }

    // Stage 0 (`side = 0`): cur -> scratch (block-local causal depthwise conv, zero left-pad)
    for t in 0..seq_len {
        let dst = &mut scratch[t * dim..(t + 1) * dim];
        dst.fill(0.0);
        let dyn_t = if has_dyn { t * tok_dyn_stride } else { 0 };
        for k in 0..conv_k {
            // Causal tap with zero left-padding: k = conv_k - 1 is lag 0 (current token t),
            // k = 0 is lag (conv_k - 1). Positions < 0 are strictly zero-padded (zero cross-block leakage).
            let lag = (conv_k - 1) - k;
            if t < lag {
                continue;
            }
            let src = &cur[(t - lag) * dim..(t - lag + 1) * dim];
            let base_off = k * dim;
            let dyn_off = dyn_t + k * n_groups;
            for c in 0..dim {
                let mut w = if has_base { conv_base[base_off + c] } else { 0.0 };
                if has_dyn {
                    w += conv_proj_out[dyn_off + c / gs];
                }
                dst[c] += w * src[c];
            }
        }
    }

    // Stage 1 (`side = 1`): scratch -> cur (second cascaded block-local causal conv, zero left-pad)
    let side1_base = conv_k * dim;
    let side1_dyn = conv_k * n_groups;
    for t in 0..seq_len {
        let dst = &mut cur[t * dim..(t + 1) * dim];
        dst.fill(0.0);
        let dyn_t = if has_dyn { t * tok_dyn_stride + side1_dyn } else { 0 };
        for k in 0..conv_k {
            let lag = (conv_k - 1) - k;
            if t < lag {
                continue;
            }
            let src = &scratch[(t - lag) * dim..(t - lag + 1) * dim];
            let base_off = side1_base + k * dim;
            let dyn_off = dyn_t + k * n_groups;
            for c in 0..dim {
                let mut w = if has_base { conv_base[base_off + c] } else { 0.0 };
                if has_dyn {
                    w += conv_proj_out[dyn_off + c / gs];
                }
                dst[c] += w * src[c];
            }
        }
    }
}

/// Pre-allocated zero-allocation scratch workspace for `run_dflash2_selector_lattice`.
pub struct DFlash2SelectorScratch {
    cand_ids: Vec<usize>,
    cand_unary: Vec<f32>,
    gates: Vec<f32>,
    gated_pred: Vec<f32>,
    scores: Vec<f32>,
    probs: Vec<f32>,
}

impl DFlash2SelectorScratch {
    pub fn new(max_slots: usize, top_k: usize, rank: usize) -> Self {
        let k = top_k.max(1);
        let s = max_slots.max(1);
        let r = rank.max(1);
        Self {
            cand_ids: vec![0usize; s * k],
            cand_unary: vec![0.0f32; s * k],
            gates: vec![0.0f32; s * r],
            gated_pred: vec![0.0f32; r],
            scores: vec![0.0f32; k],
            probs: vec![0.0f32; k],
        }
    }

    pub fn ensure(&mut self, n_slots: usize, top_k: usize, rank: usize) {
        let sk = n_slots.saturating_mul(top_k);
        if self.cand_ids.len() < sk {
            self.cand_ids.resize(sk, 0);
        }
        if self.cand_unary.len() < sk {
            self.cand_unary.resize(sk, 0.0);
        }
        let sr = n_slots.saturating_mul(rank);
        if self.gates.len() < sr {
            self.gates.resize(sr, 0.0);
        }
        if self.gated_pred.len() < rank {
            self.gated_pred.resize(rank, 0.0);
        }
        if self.scores.len() < top_k {
            self.scores.resize(top_k, 0.0);
        }
        if self.probs.len() < top_k {
            self.probs.resize(top_k, 0.0);
        }
    }
}

/// Pick top-`k` candidate `(id, logit)` pairs from `logits` into pre-allocated slices in descending order (zero alloc).
fn select_top_k_into(logits: &[f32], k: usize, out_ids: &mut [usize], out_vals: &mut [f32]) -> usize {
    let vocab = logits.len();
    let cap = k.min(vocab).min(out_ids.len()).min(out_vals.len());
    if cap == 0 {
        return 0;
    }
    let mut len = 0usize;
    let mut min_val = f32::NEG_INFINITY;
    for (v, &raw) in logits.iter().enumerate() {
        let val = if raw.is_finite() { raw } else { f32::NEG_INFINITY };
        if len < cap {
            // Insert into sorted descending prefix [0..len]
            let mut pos = len;
            while pos > 0 && val > out_vals[pos - 1] {
                out_vals[pos] = out_vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
                pos -= 1;
            }
            out_vals[pos] = val;
            out_ids[pos] = v;
            len += 1;
            min_val = out_vals[len - 1];
        } else if val > min_val {
            let mut pos = cap - 1;
            while pos > 0 && val > out_vals[pos - 1] {
                out_vals[pos] = out_vals[pos - 1];
                out_ids[pos] = out_ids[pos - 1];
                pos -= 1;
            }
            out_vals[pos] = val;
            out_ids[pos] = v;
            min_val = out_vals[cap - 1];
        }
    }
    len
}

/// Zero-allocation DFlash-2 Bilinear Top-K Selector Lattice.
///
/// Given:
/// - `base_logits`: `[n_slots * vocab]` unary logits `u_b` for positions `b = 1..B-1` (`n_slots = B - 1`)
/// - `hidden_states`: `[n_slots * dim]` draft hidden states `h_b`
/// - `anchor_tok`: anchor token `t_0`
/// - `selector_predecessor`: `[vocab * rank]` (`P`, row `t` is `R`-dim predecessor embedding)
/// - `selector_successor`: `[vocab * rank]` (`S`, row `t` is `R`-dim successor embedding)
/// - `selector_hidden`: `[rank * dim]` (`W_sel_hid^T`, row `r` dots `h_b` to produce `g_b[r]`)
///
/// Computes context gate `g_b = W_sel_hid^T h_b`, picks top-`K` candidates `C_b`, scores:
/// - `score_1[k] = S_1[:, k]^T (P_0 * g_1) + u_1[C_1[k]]`
/// - `score_b[k, j] = S_b[:, k]^T (P_{b-1}[:, j] * g_b) + u_b[C_b[k]]`
/// with optional softcap either before or after the bilinear correction, selects the chain path
/// greedily (`temp <= 0`) or via temperature softmax (`temp > 0`), and writes both draft token IDs
/// and calibrated conditional probabilities `q_probs[b]` with zero hot-path allocations.
#[allow(clippy::too_many_arguments)]
pub fn run_dflash2_selector_lattice(
    base_logits: &[f32],
    hidden_states: &[f32],
    anchor_tok: usize,
    n_slots: usize,
    vocab: usize,
    dim: usize,
    rank: usize,
    top_k: usize,
    selector_predecessor: &[f32],
    selector_successor: &[f32],
    selector_hidden: &[f32],
    softcap: f32,
    softcap_after_correction: bool,
    temp: f32,
    seed: u64,
    step: u64,
    scratch: &mut DFlash2SelectorScratch,
    out_toks: &mut Vec<usize>,
    out_probs: &mut Vec<f32>,
) {
    out_toks.clear();
    out_probs.clear();
    if n_slots == 0 || vocab == 0 || dim == 0 || rank == 0 {
        return;
    }
    let k = top_k.clamp(1, vocab);
    if base_logits.len() < n_slots * vocab
        || hidden_states.len() < n_slots * dim
        || selector_predecessor.len() < vocab * rank
        || selector_successor.len() < vocab * rank
        || selector_hidden.len() < rank * dim
    {
        return;
    }
    scratch.ensure(n_slots, k, rank);

    // 1. Pre-select top-K candidates C_b and context gates g_b = W_sel_hid^T h_b for all slots b = 1..B-1
    for s in 0..n_slots {
        let u_row = &base_logits[s * vocab..(s + 1) * vocab];
        let c_ids = &mut scratch.cand_ids[s * k..(s + 1) * k];
        let c_vals = &mut scratch.cand_unary[s * k..(s + 1) * k];
        let actual_k = select_top_k_into(u_row, k, c_ids, c_vals);
        if actual_k < k {
            for j in actual_k..k {
                c_ids[j] = 0;
                c_vals[j] = f32::NEG_INFINITY;
            }
        }
        let h_row = &hidden_states[s * dim..(s + 1) * dim];
        let g_row = &mut scratch.gates[s * rank..(s + 1) * rank];
        for r in 0..rank {
            let w_row = &selector_hidden[r * dim..(r + 1) * dim];
            g_row[r] = simd::dot_f32(w_row, h_row);
        }
    }

    // 2. Chain bilinear selection across slots s = 0..n_slots (b = 1..B-1)
    let mut prev_tok = anchor_tok.min(vocab - 1);
    let eff_t = if temp.is_finite() && temp > 0.0 {
        temp.max(1e-4)
    } else {
        1.0
    };
    let inv_t = 1.0 / eff_t;
    let stochastic = temp.is_finite() && temp > 0.0;

    for s in 0..n_slots {
        let p_prev = &selector_predecessor[prev_tok * rank..(prev_tok + 1) * rank];
        let g_b = &scratch.gates[s * rank..(s + 1) * rank];
        for r in 0..rank {
            scratch.gated_pred[r] = p_prev[r] * g_b[r];
        }

        let c_ids = &scratch.cand_ids[s * k..(s + 1) * k];
        let c_vals = &scratch.cand_unary[s * k..(s + 1) * k];
        let mut max_sc = f32::NEG_INFINITY;
        let mut best_idx = 0usize;
        for ci in 0..k {
            let tid = c_ids[ci];
            let s_vec = &selector_successor[tid * rank..(tid + 1) * rank];
            let bilin = simd::dot_f32(s_vec, &scratch.gated_pred[..rank]);
            let u_raw = c_vals[ci];
            let sc = if !u_raw.is_finite() || !bilin.is_finite() {
                f32::NEG_INFINITY
            } else if softcap > 0.0 {
                if softcap_after_correction {
                    apply_softcap_scalar(u_raw + bilin, softcap)
                } else {
                    apply_softcap_scalar(u_raw, softcap) + bilin
                }
            } else {
                u_raw + bilin
            };
            scratch.scores[ci] = sc;
            if sc.is_finite() && sc > max_sc {
                max_sc = sc;
                best_idx = ci;
            }
        }

        // Calibrated conditional probabilities over top-K candidates
        let mut sum_p = 0.0f32;
        if max_sc.is_finite() {
            for ci in 0..k {
                let sc = scratch.scores[ci];
                let p = if sc.is_finite() {
                    ((sc - max_sc) * inv_t).exp()
                } else {
                    0.0
                };
                scratch.probs[ci] = p;
                sum_p += p;
            }
        }
        if sum_p > 0.0 && sum_p.is_finite() {
            let inv_sum = 1.0 / sum_p;
            for ci in 0..k {
                scratch.probs[ci] *= inv_sum;
            }
        } else {
            scratch.probs[..k].fill(0.0);
            scratch.probs[best_idx] = 1.0;
        }

        let chosen_idx = if stochastic {
            let u = philox_u01(seed, step.wrapping_add(s as u64));
            let mut acc = 0.0f32;
            let mut picked = best_idx;
            for ci in 0..k {
                let p = scratch.probs[ci];
                if p > 0.0 {
                    acc += p;
                    if u < acc {
                        picked = ci;
                        break;
                    }
                }
            }
            picked
        } else {
            best_idx
        };

        let chosen_tok = c_ids[chosen_idx];
        let chosen_prob = scratch.probs[chosen_idx].clamp(1e-12, 1.0);
        out_toks.push(chosen_tok);
        out_probs.push(chosen_prob);
        prev_tok = chosen_tok;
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
    attn_conv_base: Option<Vec<f32>>,
    attn_conv_proj: Option<QMat>,
    ffn_norm: Vec<f32>,
    wg: QMat,
    wu: QMat,
    wd: QMat,
    ffn_post_norm: Option<Vec<f32>>,
    ffn_conv_base: Option<Vec<f32>>,
    ffn_conv_proj: Option<QMat>,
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
    d_attn_conv_proj: CuDevicePtr,
    d_ffn_conv_proj: CuDevicePtr,
}

struct DFlashCudaWeights {
    rt: Arc<CudaRuntime>,
    d_fc: CuDevicePtr,
    d_sel_hid: CuDevicePtr,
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
/// supporting both DFlash v1 and full DFlash-2 with 2-stage dynamic conv, bilinear top-K
/// selector lattice, and 2304-cell sliding draft KV ring).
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
    // DFlash-2 optional metadata
    pub conv_k: usize,
    pub conv_group: usize,
    pub sel_rank: usize,
    pub sel_top_k: usize,
    pub sel_softcap_after: bool,
    pub tap_attn_input: bool,
    mmap: Arc<MappedFile>,
    fc: QMat,
    fc_norm: Option<Vec<f32>>,
    enc_out_norm: Vec<f32>,
    tok_norm: Option<Vec<f32>>,
    out_norm: Vec<f32>,
    own_emb: Option<QMat>,
    own_head: Option<QMat>,
    selector_predecessor: Option<QMat>,
    selector_successor: Option<QMat>,
    selector_hidden: Option<QMat>,
    layers: Vec<DFlashLayer>,
    cos: Vec<f32>,
    sin: Vec<f32>,
    inv_freqs: Vec<f64>,
    cuda_w: OnceLock<Option<DFlashCudaWeights>>,
}

pub struct DFlashSession {
    pub pos: usize,
    pub kv_origin: usize,
    pub kv_len: usize,
    pub ring_max: usize,
    pub ring_keep: usize,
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
    conv_scratch: Vec<f32>,
    conv_proj_b: Vec<f32>,
    sel_scratch: DFlash2SelectorScratch,
    sel_pred_row: Vec<f32>,
    sel_succ_rows: Vec<f32>,
    hist_buf: Vec<usize>,
    prob_buf: Vec<f32>,
    prob_res_buf: Vec<f32>,
    probs_discard: Vec<f32>,
}

impl DFlashSession {
    pub fn new(d: &DFlashDrafter, kv_quant: KvQuant, max_ctx: usize) -> Self {
        let bs = d.block_size.max(2);
        // Bound draft KV cache to 2304-cell sliding ring + block tail (~11 MiB even at 1M target context!)
        let ring_cap = DFLASH_KV_RING_MAX + bs.max(32);
        let eff_ctx = max_ctx.min(d.ctx).min(ring_cap).max(bs + 16).max(64);
        let ring_max = DFLASH_KV_RING_MAX.min(eff_ctx.saturating_sub(bs));
        let ring_keep = if ring_max > 1 {
            DFLASH_KV_RING_KEEP.min(ring_max.saturating_sub((ring_max / 8).max(1)))
        } else {
            0
        };
        let kvd = d.kv_heads * d.hd;
        let qd = d.heads * d.hd;
        let tap_w = d.target_layers.len() * d.dim;
        let conv_gs = d.conv_group.max(1);
        let conv_ng = if d.conv_k > 0 {
            (d.dim + conv_gs - 1) / conv_gs
        } else {
            0
        };
        let conv_proj_len = if d.conv_k > 0 {
            bs * 2 * d.conv_k * conv_ng
        } else {
            0
        };
        let sel_r = d.sel_rank;
        let sel_k = d.sel_top_k.max(1);
        Self {
            pos: 0,
            kv_origin: 0,
            kv_len: 0,
            ring_max,
            ring_keep,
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
            conv_scratch: if d.conv_k > 0 { vec![0.0f32; bs * d.dim] } else { Vec::new() },
            conv_proj_b: vec![0.0f32; conv_proj_len],
            sel_scratch: DFlash2SelectorScratch::new(bs, sel_k, sel_r.max(1)),
            sel_pred_row: vec![0.0f32; sel_r],
            sel_succ_rows: vec![0.0f32; sel_k * sel_r],
            hist_buf: Vec::with_capacity(512),
            prob_buf: Vec::new(),
            prob_res_buf: Vec::new(),
            probs_discard: Vec::with_capacity(bs),
        }
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.kv_origin = 0;
        self.kv_len = 0;
    }

    /// Sliding 2304-cell draft KV ring eviction: when `kv_len > ring_max` (default 2304),
    /// shifts/evicts `pos < draft_pos - ring_keep` (default 2048) in-place with zero allocations.
    #[inline]
    pub fn compact_ring_if_needed(&mut self) -> usize {
        if self.kv_len > self.ring_max && self.kv_len > self.ring_keep {
            let drop_n = self.kv_len - self.ring_keep;
            self.kv.shift_sink(0, drop_n, self.kv_len);
            self.kv_origin = self.kv_origin.saturating_add(drop_n);
            self.kv_len -= drop_n;
            drop_n
        } else {
            0
        }
    }

    /// Ensure at least `extra` contiguous tail slots fit inside `self.kv.ctx` by sliding the ring if needed.
    #[inline]
    fn ensure_ring_room(&mut self, write_slot: usize, extra: usize) -> usize {
        if write_slot + extra <= self.kv.ctx {
            return write_slot;
        }
        let target_keep = self.kv.ctx.saturating_sub(extra).min(self.ring_keep);
        if write_slot > target_keep {
            let drop_n = write_slot - target_keep;
            let valid = self.kv_len.max(write_slot).min(self.kv.ctx);
            self.kv.shift_sink(0, drop_n, valid);
            self.kv_origin = self.kv_origin.saturating_add(drop_n);
            self.kv_len = self.kv_len.saturating_sub(drop_n);
            return write_slot - drop_n;
        }
        write_slot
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
        let read_bool_scalar = |p: &mut usize, ty: u32| -> Result<Option<bool>, String> {
            match ty {
                0 | 1 | 7 => {
                    if *p >= data.len() {
                        return Err("EOF".into());
                    }
                    let b = data[*p] != 0;
                    *p += 1;
                    Ok(Some(b))
                }
                4 | 5 => Ok(Some(ru32(p)? != 0)),
                10 | 11 => Ok(Some(ru64(p)? != 0)),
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
        let mut conv_k = 0usize;
        let mut conv_group = 0usize;
        let mut sel_rank = 0usize;
        let mut sel_top_k = 16usize;
        let mut sel_softcap_after = false;
        let mut tap_attn_input = false;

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
            } else if k == "dflash.conv_kernel_size" || k.ends_with(".conv_kernel_size") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    conv_k = v.min(32);
                }
            } else if k == "dflash.conv_group_size" || k.ends_with(".conv_group_size") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    conv_group = v;
                }
            } else if k == "dflash.selector_rank" || k.ends_with(".selector_rank") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    sel_rank = v;
                }
            } else if k == "dflash.selector_top_k" || k.ends_with(".selector_top_k") {
                if let Some(v) = read_usize_scalar(&mut p, ty)? {
                    sel_top_k = v.clamp(1, 256);
                }
            } else if k == "dflash.selector_softcap_after_correction"
                || k.ends_with(".selector_softcap_after_correction")
            {
                if let Some(v) = read_bool_scalar(&mut p, ty)? {
                    sel_softcap_after = v;
                }
            } else if k == "dflash.embeddings_layer_inp_attn"
                || k.ends_with(".embeddings_layer_inp_attn")
            {
                if let Some(v) = read_bool_scalar(&mut p, ty)? {
                    tap_attn_input = v;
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
        let selector_predecessor = bind("selector_predecessor.weight").ok();
        let selector_successor = bind("selector_successor.weight").ok();
        let selector_hidden = bind("selector_hidden.weight").ok();
        if sel_rank == 0 {
            if let Some(ref sp) = selector_predecessor {
                sel_rank = sp.cols;
            }
        }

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
            let attn_conv_base = read_vec(&format!("blk.{}.attn_conv_base", l))
                .or_else(|| read_vec(&format!("blk.{}.attn_conv_base.weight", l)));
            let attn_conv_proj = bind(&format!("blk.{}.attn_conv_proj.weight", l)).ok();
            let ffn_norm = read_vec(&format!("blk.{}.ffn_norm.weight", l))
                .ok_or_else(|| format!("missing blk.{}.ffn_norm.weight", l))?;
            let wg = bind(&format!("blk.{}.ffn_gate.weight", l))?;
            let wu = bind(&format!("blk.{}.ffn_up.weight", l))?;
            let wd = bind(&format!("blk.{}.ffn_down.weight", l))?;
            if ff == 0 {
                ff = wg.rows;
            }
            let ffn_post_norm = read_vec(&format!("blk.{}.post_ffw_norm.weight", l));
            let ffn_conv_base = read_vec(&format!("blk.{}.ffn_conv_base", l))
                .or_else(|| read_vec(&format!("blk.{}.ffn_conv_base.weight", l)));
            let ffn_conv_proj = bind(&format!("blk.{}.ffn_conv_proj.weight", l)).ok();
            if conv_k > 0 && conv_group == 0 {
                if let Some(ref cp) = attn_conv_proj {
                    let denom = 2 * conv_k;
                    if denom > 0 && cp.rows >= denom {
                        let ng = (cp.rows / denom).max(1);
                        conv_group = dim.div_ceil(ng).max(1);
                    }
                }
            }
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
                attn_conv_base,
                attn_conv_proj,
                ffn_norm,
                wg,
                wu,
                wd,
                ffn_post_norm,
                ffn_conv_base,
                ffn_conv_proj,
                out_scale,
                is_swa,
            });
        }
        if conv_k > 0 && conv_group == 0 {
            conv_group = 1;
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
            conv_k,
            conv_group,
            sel_rank,
            sel_top_k,
            sel_softcap_after,
            tap_attn_input,
            mmap,
            fc,
            fc_norm,
            enc_out_norm,
            tok_norm,
            out_norm,
            own_emb,
            own_head,
            selector_predecessor,
            selector_successor,
            selector_hidden,
            layers,
            cos,
            sin,
            inv_freqs,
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
                    if let Some(ref cp) = ly.attn_conv_proj {
                        if gpu_dt(cp.dtype) {
                            total_b = total_b.saturating_add(cp.nbytes);
                        }
                    }
                    if let Some(ref cp) = ly.ffn_conv_proj {
                        if gpu_dt(cp.dtype) {
                            total_b = total_b.saturating_add(cp.nbytes);
                        }
                    }
                }
                if let Some(ref sh) = self.selector_hidden {
                    if gpu_dt(sh.dtype) {
                        total_b = total_b.saturating_add(sh.nbytes);
                    }
                }
                if total_b.saturating_add(384 * 1_048_576) > rt.free_vram_bytes() {
                    return None;
                }
                let data = self.mmap.as_slice();
                let mut owned: Vec<CuDevicePtr> = Vec::with_capacity(2 + self.layers.len() * 9);
                let mut up = |m: &QMat| -> Option<CuDevicePtr> {
                    let p = rt.upload_bytes(m.slice(data)).ok()?;
                    owned.push(p);
                    Some(p)
                };
                let d_fc = up(&self.fc)?;
                let d_sel_hid = if let Some(ref sh) = self.selector_hidden {
                    if gpu_dt(sh.dtype) { up(sh).unwrap_or(0) } else { 0 }
                } else {
                    0
                };
                let mut clayers = Vec::with_capacity(self.layers.len());
                for ly in &self.layers {
                    let d_wq = up(&ly.wq)?;
                    let d_wk = up(&ly.wk)?;
                    let d_wv = if let Some(ref wv) = ly.wv { up(wv)? } else { 0 };
                    let d_wo = up(&ly.wo)?;
                    let d_wg = up(&ly.wg)?;
                    let d_wu = up(&ly.wu)?;
                    let d_wd = up(&ly.wd)?;
                    let d_attn_conv_proj = if let Some(ref cp) = ly.attn_conv_proj {
                        if gpu_dt(cp.dtype) { up(cp).unwrap_or(0) } else { 0 }
                    } else {
                        0
                    };
                    let d_ffn_conv_proj = if let Some(ref cp) = ly.ffn_conv_proj {
                        if gpu_dt(cp.dtype) { up(cp).unwrap_or(0) } else { 0 }
                    } else {
                        0
                    };
                    clayers.push(DFlashCudaLayer {
                        d_wq,
                        d_wk,
                        d_wv,
                        d_wo,
                        d_wg,
                        d_wu,
                        d_wd,
                        d_attn_conv_proj,
                        d_ffn_conv_proj,
                    });
                }
                rt.flush_uploads();
                Some(DFlashCudaWeights {
                    rt,
                    d_fc,
                    d_sel_hid,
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
        if pos < self.ctx {
            let ro = pos * half;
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
        } else {
            // Exact unbounded-context RoPE past precomputed `self.ctx` (e.g., 1M context with 2304-cell sliding ring)
            let pf = pos as f64;
            for i in 0..half {
                let (s64, c64) = (pf * self.inv_freqs[i]).sin_cos();
                let c = c64 as f32;
                let s = s64 as f32;
                for h in 0..n_heads {
                    let base = h * self.hd;
                    let a = vec[base + i];
                    let b = vec[base + i + half];
                    vec[base + i] = a * c - b * s;
                    vec[base + i + half] = a * s + b * c;
                }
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
    /// into every DFlash layer's 2304-cell sliding KV ring at logical `[start_pos .. start_pos + n_tok)`!
    pub fn inject_kv(&self, sess: &mut DFlashSession, feats: &[f32], start_pos: usize, n_tok: usize) {
        if n_tok == 0 {
            return;
        }
        let d = self.dim;
        let ntaps = self.target_layers.len();
        let tap_w = ntaps * d;
        if feats.len() < n_tok * tap_w {
            return;
        }
        if start_pos < sess.kv_origin {
            // Rollback before ring origin: reset ring cleanly to start_pos
            sess.kv_origin = start_pos;
            sess.kv_len = 0;
        }
        // Process in sub-chunks if `n_tok` ever exceeds ring capacity
        let max_step = sess.kv.ctx.max(1);
        let mut done = 0usize;
        while done < n_tok {
            let chunk = (n_tok - done).min(max_step);
            let cur_pos = start_pos + done;
            let raw_slot = cur_pos.saturating_sub(sess.kv_origin);
            let write_slot = sess.ensure_ring_room(raw_slot, chunk);
            let sub_feats = &feats[done * tap_w..(done + chunk) * tap_w];

            if sess.inp_g.len() < chunk * d {
                sess.inp_g.resize(chunk * d, 0.0);
            }
            let d_fc = self.cuda_w.get().and_then(|o| o.as_ref()).map_or(0, |c| c.d_fc);
            if let Some(ref fcn) = self.fc_norm {
                if sess.fc_in.len() < chunk * tap_w {
                    sess.fc_in.resize(chunk * tap_w, 0.0);
                }
                sess.fc_in[..chunk * tap_w].copy_from_slice(sub_feats);
                for t in 0..chunk {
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
                self.matmul_batch(&self.fc, d_fc, &sess.fc_in[..chunk * tap_w], chunk, &mut sess.inp_g[..chunk * d]);
            } else {
                self.matmul_batch(&self.fc, d_fc, sub_feats, chunk, &mut sess.inp_g[..chunk * d]);
            }
            for t in 0..chunk {
                simd::rms_norm_inplace_f32(
                    &mut sess.inp_g[t * d..(t + 1) * d],
                    &self.enc_out_norm[..d],
                    self.eps,
                );
            }

            let kvd = self.kv_heads * self.hd;
            if sess.k_b.len() < chunk * kvd {
                sess.k_b.resize(chunk * kvd, 0.0);
            }
            if sess.v_b.len() < chunk * kvd {
                sess.v_b.resize(chunk * kvd, 0.0);
            }

            for (il, ly) in self.layers.iter().enumerate() {
                let (d_wk, d_wv) = self
                    .cuda_w
                    .get()
                    .and_then(|o| o.as_ref())
                    .map_or((0, 0), |c| (c.layers[il].d_wk, c.layers[il].d_wv));
                self.matmul_batch(&ly.wk, d_wk, &sess.inp_g[..chunk * d], chunk, &mut sess.k_b[..chunk * kvd]);
                if let Some(ref b) = ly.wk_b {
                    for t in 0..chunk {
                        simd::add_inplace_f32(&mut sess.k_b[t * kvd..(t + 1) * kvd], b);
                    }
                }
                if let Some(ref wv) = ly.wv {
                    self.matmul_batch(wv, d_wv, &sess.inp_g[..chunk * d], chunk, &mut sess.v_b[..chunk * kvd]);
                    if let Some(ref b) = ly.wv_b {
                        for t in 0..chunk {
                            simd::add_inplace_f32(&mut sess.v_b[t * kvd..(t + 1) * kvd], b);
                        }
                    }
                } else {
                    sess.v_b[..chunk * kvd].copy_from_slice(&sess.k_b[..chunk * kvd]);
                }
                for t in 0..chunk {
                    let kt = &mut sess.k_b[t * kvd..(t + 1) * kvd];
                    let vt = &mut sess.v_b[t * kvd..(t + 1) * kvd];
                    if let Some(ref kn) = ly.k_norm {
                        Self::rms_per_head(kt, self.kv_heads, self.hd, Some(kn), self.eps);
                    }
                    if ly.wv.is_none() {
                        Self::rms_per_head(vt, self.kv_heads, self.hd, None, self.eps);
                    }
                    self.apply_neox_rope(kt, self.kv_heads, cur_pos + t);
                    sess.kv.store(il, write_slot + t, kt, vt);
                }
            }
            sess.kv_len = write_slot + chunk;
            sess.pos = cur_pos + chunk;
            sess.compact_ring_if_needed();
            done += chunk;
        }
    }

    /// Mode 2 (`build_layers` + `build_logits` in `ref_dflash.cpp`): backward-compatible wrapper
    /// delegating to `propose_block_with_probs`.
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
        let mut probs_discard = std::mem::take(&mut sess.probs_discard);
        self.propose_block_with_probs(
            target,
            sess,
            anchor_tok,
            anchor_pos,
            k_cur,
            reply_hist,
            sample,
            step_counter,
            proposed_out,
            &mut probs_discard,
            None,
        );
        sess.probs_discard = probs_discard;
    }

    /// Full DFlash / DFlash-2 parallel non-causal block-diffusion forward pass over
    /// `[anchor_tok @ anchor_pos, MASK @ anchor_pos+1 .. MASK @ anchor_pos+k_cur]`,
    /// running optional DFlash-2 2-stage dynamic conv and bilinear top-K selector lattice,
    /// outputting draft tokens, calibrated proposal probabilities `q_probs`, and optional full
    /// proposal distributions `[k * vocab]` for exact probabilistic rejection sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn propose_block_with_probs(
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
        probs_out: &mut Vec<f32>,
        mut full_q_out: Option<&mut [f32]>,
    ) {
        proposed_out.clear();
        probs_out.clear();
        let k = k_cur.min(self.block_size.saturating_sub(1));
        let b_len = 1 + k;
        if k == 0 || b_len > sess.kv.ctx {
            return;
        }
        sess.compact_ring_if_needed();
        if anchor_pos < sess.kv_origin {
            return;
        }
        let raw_anchor_slot = anchor_pos - sess.kv_origin;
        let anchor_slot = sess.ensure_ring_room(raw_anchor_slot, b_len);
        if anchor_slot + b_len > sess.kv.ctx {
            return;
        }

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

        // 2. Non-Causal Block-Diffusion Transformer (+ optional DFlash-2 2-stage dynamic conv)
        let total_kv_end = anchor_slot + b_len;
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

            // Per-head QK-norm + NeoX RoPE (at true logical pos) + write noise-block K/V into tail ring slots
            for bi in 0..b_len {
                let logical_pos = anchor_pos + bi;
                let phys_slot = anchor_slot + bi;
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
                self.apply_neox_rope(qt, self.heads, logical_pos);
                self.apply_neox_rope(kt, self.kv_heads, logical_pos);
                sess.kv.store(il, phys_slot, kt, vt);
            }

            // Non-causal bidirectional block attention over `[0..total_kv_end)` (with optional SWA `swa_win`!)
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
            // Optional DFlash-2 2-stage dynamic block-local depthwise causal conv on attention sublayer
            if self.conv_k > 0 {
                if let (Some(ref cb), Some(ref cp)) = (&ly.attn_conv_base, &ly.attn_conv_proj) {
                    let gs = self.conv_group.max(1);
                    let n_groups = d.div_ceil(gs);
                    if cp.cols == d && cp.rows == 2 * self.conv_k * n_groups {
                        let need_p = b_len * cp.rows;
                        if sess.conv_proj_b.len() < need_p {
                            sess.conv_proj_b.resize(need_p, 0.0);
                        }
                        if sess.conv_scratch.len() < b_len * d {
                            sess.conv_scratch.resize(b_len * d, 0.0);
                        }
                        self.matmul_batch(
                            cp,
                            cw_l.map_or(0, |c| c.d_attn_conv_proj),
                            &sess.proj_b[..b_len * d],
                            b_len,
                            &mut sess.conv_proj_b[..need_p],
                        );
                        apply_dflash2_conv_2stage(
                            &mut sess.proj_b[..b_len * d],
                            &mut sess.conv_scratch[..b_len * d],
                            b_len,
                            d,
                            self.conv_k,
                            self.conv_group,
                            cb,
                            &sess.conv_proj_b[..need_p],
                        );
                    }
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
            // Optional DFlash-2 2-stage dynamic block-local depthwise causal conv on FFN sublayer
            if self.conv_k > 0 {
                if let (Some(ref cb), Some(ref cp)) = (&ly.ffn_conv_base, &ly.ffn_conv_proj) {
                    let gs = self.conv_group.max(1);
                    let n_groups = d.div_ceil(gs);
                    if cp.cols == d && cp.rows == 2 * self.conv_k * n_groups {
                        let need_p = b_len * cp.rows;
                        if sess.conv_proj_b.len() < need_p {
                            sess.conv_proj_b.resize(need_p, 0.0);
                        }
                        if sess.conv_scratch.len() < b_len * d {
                            sess.conv_scratch.resize(b_len * d, 0.0);
                        }
                        self.matmul_batch(
                            cp,
                            cw_l.map_or(0, |c| c.d_ffn_conv_proj),
                            &sess.proj_b[..b_len * d],
                            b_len,
                            &mut sess.conv_proj_b[..need_p],
                        );
                        apply_dflash2_conv_2stage(
                            &mut sess.proj_b[..b_len * d],
                            &mut sess.conv_scratch[..b_len * d],
                            b_len,
                            d,
                            self.conv_k,
                            self.conv_group,
                            cb,
                            &sess.conv_proj_b[..need_p],
                        );
                    }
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
            let oh_v = oh.rows.min(vocab);
            simd_q8::matmul_quant_batch_into(
                oh.dtype,
                raw,
                &sess.head_in[..k * d],
                k,
                oh_v,
                d,
                &mut sess.logits_b[..k * oh_v],
            );
            if oh_v < vocab {
                for slot in (0..k).rev() {
                    let src_start = slot * oh_v;
                    let dst_start = slot * vocab;
                    sess.logits_b.copy_within(src_start..src_start + oh_v, dst_start);
                    sess.logits_b[dst_start + oh_v..dst_start + vocab].fill(f32::NEG_INFINITY);
                }
            }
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

        // 5. Optional DFlash-2 Bilinear Top-K Selector Lattice (zero-alloc on QMat rows!)
        if self.sel_rank > 0 {
            if let (Some(ref sp), Some(ref ss), Some(ref sh)) = (
                &self.selector_predecessor,
                &self.selector_successor,
                &self.selector_hidden,
            ) {
                let r = self.sel_rank;
                if sp.cols == r && ss.cols == r && sh.cols == d && sh.rows == r {
                    if (target.logit_scale - 1.0).abs() > 1e-6 {
                        let ls = target.logit_scale;
                        for v in &mut sess.logits_b[..k * vocab] {
                            *v *= ls;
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
                    self.run_qmat_selector_lattice(
                        sess,
                        anchor_tok,
                        k,
                        vocab,
                        target.logit_softcap,
                        sample.temperature,
                        sample.seed,
                        step_counter,
                        sp,
                        ss,
                        sh,
                        proposed_out,
                        probs_out,
                        full_q_out.as_deref_mut(),
                    );
                    // Truncate at first stop token if any
                    if let Some(stop_pos) = proposed_out.iter().position(|t| target.stop_ids.contains(t)) {
                        proposed_out.truncate(stop_pos + 1);
                        probs_out.truncate(stop_pos + 1);
                    }
                    return;
                }
            }
        }

        // Apply target's logit_scale / logit_softcap / suppress_ids when sampling non-greedily
        let apply_transforms = sample.temperature > 0.0
            || (sample.repeat_penalty - 1.0).abs() > 1e-4
            || !target.suppress_ids.is_empty();
        if apply_transforms {
            for slot in 0..k {
                apply_target_logit_transforms(
                    target,
                    &mut sess.logits_b[slot * vocab..(slot + 1) * vocab],
                    sample,
                );
            }
        }

        sess.hist_buf.clear();
        sess.hist_buf.extend_from_slice(reply_hist);
        if sess.prob_buf.len() < vocab {
            sess.prob_buf.resize(vocab, 0.0);
        }
        if sess.prob_res_buf.len() < vocab {
            sess.prob_res_buf.resize(vocab, 0.0);
        }
        for slot in 0..k {
            let row = &sess.logits_b[slot * vocab..(slot + 1) * vocab];
            let (d_tok, q_prob) = sample_token_and_dist(
                row,
                &sess.hist_buf,
                sample,
                step_counter + slot as u64,
                &mut sess.prob_buf[..vocab],
                &mut sess.prob_res_buf[..vocab],
            );
            if d_tok >= vocab {
                break;
            }
            if let Some(ref mut qd) = full_q_out {
                if (slot + 1) * vocab <= qd.len() {
                    qd[slot * vocab..(slot + 1) * vocab].copy_from_slice(&sess.prob_buf[..vocab]);
                }
            }
            proposed_out.push(d_tok);
            probs_out.push(q_prob);
            sess.hist_buf.push(d_tok);
            if target.stop_ids.contains(&d_tok) {
                break;
            }
        }
    }

    /// Zero-allocation QMat-backed DFlash-2 bilinear top-K selector lattice (dequantizes only the
    /// active predecessor + top-K successor rows rather than the full `[V, R]` matrix).
    #[allow(clippy::too_many_arguments)]
    fn run_qmat_selector_lattice(
        &self,
        sess: &mut DFlashSession,
        anchor_tok: usize,
        n_slots: usize,
        vocab: usize,
        softcap: f32,
        temp: f32,
        seed: u64,
        step: u64,
        sp: &QMat,
        ss: &QMat,
        sh: &QMat,
        out_toks: &mut Vec<usize>,
        out_probs: &mut Vec<f32>,
        mut full_q_out: Option<&mut [f32]>,
    ) {
        out_toks.clear();
        out_probs.clear();
        if let Some(ref mut qd) = full_q_out {
            let fill_n = n_slots.saturating_mul(vocab).min(qd.len());
            qd[..fill_n].fill(0.0);
        }
        let rank = self.sel_rank;
        let top_k = self.sel_top_k.clamp(1, vocab);
        let d = self.dim;
        sess.sel_scratch.ensure(n_slots, top_k, rank);
        if sess.sel_pred_row.len() < rank {
            sess.sel_pred_row.resize(rank, 0.0);
        }
        if sess.sel_succ_rows.len() < top_k * rank {
            sess.sel_succ_rows.resize(top_k * rank, 0.0);
        }

        // Compute context gates g_b = W_sel_hid^T h_b for all slots b = 1..B-1 in one batched matmul
        let d_sh = self.cuda_w.get().and_then(|o| o.as_ref()).map_or(0, |c| c.d_sel_hid);
        self.matmul_batch(
            sh,
            d_sh,
            &sess.head_in[..n_slots * d],
            n_slots,
            &mut sess.sel_scratch.gates[..n_slots * rank],
        );

        for s in 0..n_slots {
            let u_row = &sess.logits_b[s * vocab..(s + 1) * vocab];
            let c_ids = &mut sess.sel_scratch.cand_ids[s * top_k..(s + 1) * top_k];
            let c_vals = &mut sess.sel_scratch.cand_unary[s * top_k..(s + 1) * top_k];
            let actual_k = select_top_k_into(u_row, top_k, c_ids, c_vals);
            if actual_k < top_k {
                for j in actual_k..top_k {
                    c_ids[j] = 0;
                    c_vals[j] = f32::NEG_INFINITY;
                }
            }
        }

        let data = self.mmap.as_slice();
        let sp_raw = sp.slice(data);
        let ss_raw = ss.slice(data);
        let eff_t = if temp.is_finite() && temp > 0.0 {
            temp.max(1e-4)
        } else {
            1.0
        };
        let inv_t = 1.0 / eff_t;
        let stochastic = temp.is_finite() && temp > 0.0;
        let mut prev_tok = anchor_tok.min(sp.rows.saturating_sub(1));

        for s in 0..n_slots {
            simd_q8::dequant_row_ext(
                sp.dtype,
                sp_raw,
                prev_tok.min(sp.rows - 1),
                rank,
                &mut sess.sel_pred_row[..rank],
            );
            let g_b = &sess.sel_scratch.gates[s * rank..(s + 1) * rank];
            for r in 0..rank {
                sess.sel_scratch.gated_pred[r] = sess.sel_pred_row[r] * g_b[r];
            }

            let c_ids = &sess.sel_scratch.cand_ids[s * top_k..(s + 1) * top_k];
            let c_vals = &sess.sel_scratch.cand_unary[s * top_k..(s + 1) * top_k];
            let mut max_sc = f32::NEG_INFINITY;
            let mut best_idx = 0usize;
            for ci in 0..top_k {
                let tid = c_ids[ci];
                let s_dst = &mut sess.sel_succ_rows[ci * rank..(ci + 1) * rank];
                simd_q8::dequant_row_ext(ss.dtype, ss_raw, tid.min(ss.rows - 1), rank, s_dst);
                let bilin = simd::dot_f32(s_dst, &sess.sel_scratch.gated_pred[..rank]);
                let u_raw = c_vals[ci];
                let sc = if !u_raw.is_finite() || !bilin.is_finite() {
                    f32::NEG_INFINITY
                } else if softcap > 0.0 {
                    if self.sel_softcap_after {
                        apply_softcap_scalar(u_raw + bilin, softcap)
                    } else {
                        apply_softcap_scalar(u_raw, softcap) + bilin
                    }
                } else {
                    u_raw + bilin
                };
                sess.sel_scratch.scores[ci] = sc;
                if sc.is_finite() && sc > max_sc {
                    max_sc = sc;
                    best_idx = ci;
                }
            }

            let mut sum_p = 0.0f32;
            if max_sc.is_finite() {
                for ci in 0..top_k {
                    let sc = sess.sel_scratch.scores[ci];
                    let p = if sc.is_finite() {
                        ((sc - max_sc) * inv_t).exp()
                    } else {
                        0.0
                    };
                    sess.sel_scratch.probs[ci] = p;
                    sum_p += p;
                }
            }
            if sum_p > 0.0 && sum_p.is_finite() {
                let inv_sum = 1.0 / sum_p;
                for ci in 0..top_k {
                    sess.sel_scratch.probs[ci] *= inv_sum;
                }
            } else {
                sess.sel_scratch.probs[..top_k].fill(0.0);
                sess.sel_scratch.probs[best_idx] = 1.0;
            }

            if let Some(ref mut qd) = full_q_out {
                if (s + 1) * vocab <= qd.len() {
                    let q_row = &mut qd[s * vocab..(s + 1) * vocab];
                    for ci in 0..top_k {
                        let tid = c_ids[ci];
                        let p = sess.sel_scratch.probs[ci];
                        if tid < vocab && p > 0.0 && p.is_finite() {
                            q_row[tid] += p;
                        }
                    }
                }
            }

            let chosen_idx = if stochastic {
                let u = philox_u01(seed, step.wrapping_add(s as u64));
                let mut acc = 0.0f32;
                let mut picked = best_idx;
                for ci in 0..top_k {
                    let p = sess.sel_scratch.probs[ci];
                    if p > 0.0 {
                        acc += p;
                        if u < acc {
                            picked = ci;
                            break;
                        }
                    }
                }
                picked
            } else {
                best_idx
            };

            let chosen_tok = c_ids[chosen_idx];
            let chosen_prob = sess.sel_scratch.probs[chosen_idx].clamp(1e-12, 1.0);
            out_toks.push(chosen_tok);
            out_probs.push(chosen_prob);
            prev_tok = chosen_tok;
        }
    }
}

// ============================================================================
// 2. DSpark Semi-Autoregressive Markov / Gated-RNN + Confidence Head
// ============================================================================

/// Zero-allocation DSpark semi-autoregressive Markov / Gated-RNN + confidence head.
///
/// Supports optional:
/// - `markov_w1`: `[V, R]` token embedding matrix (row `t` is `W1[:, t]` of length `R`)
/// - `markov_w2`: `[V_draft, R]` output logit bias projection (row `v` dot `m_i`)
/// - `markov_b2`: `[V_draft]` additive logit bias
/// - `joint_proj_w` / `joint_proj_b`: `[3 * R, in_dim]` & `[3 * R]` producing `[z_g ; z_c ; z_m]`
/// - `conf_w` / `conf_b`: confidence head over `[h_i ; m_i]` -> `sigmoid(conf_w . [h_i; m_i] + conf_b)`
#[derive(Clone, Debug)]
pub struct DSparkMarkovHead {
    pub rank: usize,
    pub hidden_dim: usize,
    pub vocab: usize,
    pub draft_vocab: usize,
    pub markov_w1: Option<Vec<f32>>,
    pub markov_w2: Option<Vec<f32>>,
    pub markov_b2: Option<Vec<f32>>,
    pub joint_proj_w: Option<Vec<f32>>,
    pub joint_proj_b: Option<Vec<f32>>,
    pub conf_w: Option<Vec<f32>>,
    pub conf_b: f32,
}

impl DSparkMarkovHead {
    pub fn new(rank: usize, hidden_dim: usize, vocab: usize, draft_vocab: usize) -> Self {
        Self {
            rank,
            hidden_dim,
            vocab,
            draft_vocab: if draft_vocab == 0 { vocab } else { draft_vocab },
            markov_w1: None,
            markov_w2: None,
            markov_b2: None,
            joint_proj_w: None,
            joint_proj_b: None,
            conf_w: None,
            conf_b: 0.0,
        }
    }

    /// Chain across `i = 1..block_len` with zero hot-path allocations (for `rank <= 256`):
    /// - Embeds `e_prev = W1[:, t_{i-1}]`
    /// - Updates optional gated RNN state:
    ///   `g = sigmoid(z_g)`, `s_i = g * s_{i-1} + (1 - g) * tanh(z_c)`, `m_i = tanh(z_m)`
    /// - Adds Markov bias `W2 * m_i + b2` to unary logits `u_i`
    /// - Tracks cumulative confidence `prod_c *= sigmoid(conf_w . [h_i; m_i] + conf_b)`
    /// - Halts early as soon as `prod_c < conf_threshold`!
    #[allow(clippy::too_many_arguments)]
    pub fn chain_block(
        &self,
        base_logits: &[f32],
        h_block: &[f32],
        anchor_tok: usize,
        block_len: usize,
        vocab: usize,
        conf_threshold: f32,
        temp: f32,
        out_toks: &mut Vec<usize>,
        out_probs: &mut Vec<f32>,
    ) {
        self.chain_block_seeded(
            base_logits,
            h_block,
            anchor_tok,
            block_len,
            vocab,
            conf_threshold,
            temp,
            0xD5A2_C0DE_1234_5678,
            anchor_tok as u64,
            out_toks,
            out_probs,
        );
    }

    /// Deterministic seeded variant of `DSparkMarkovHead::chain_block`.
    #[allow(clippy::too_many_arguments)]
    pub fn chain_block_seeded(
        &self,
        base_logits: &[f32],
        h_block: &[f32],
        anchor_tok: usize,
        block_len: usize,
        vocab: usize,
        conf_threshold: f32,
        temp: f32,
        seed: u64,
        step: u64,
        out_toks: &mut Vec<usize>,
        out_probs: &mut Vec<f32>,
    ) {
        out_toks.clear();
        out_probs.clear();
        if block_len <= 1 || vocab == 0 {
            return;
        }
        let n_draft = block_len - 1;
        let logits_has_anchor = base_logits.len() >= block_len * vocab;
        if !logits_has_anchor && base_logits.len() < n_draft * vocab {
            return;
        }
        let d = self.hidden_dim;
        let h_has_anchor = d > 0 && h_block.len() >= block_len * d;
        let h_has_draft = d > 0 && h_block.len() >= n_draft * d;

        let r = self.rank;
        const STACK_R: usize = 256;
        let mut s_stack = [0.0f32; STACK_R];
        let mut m_stack = [0.0f32; STACK_R];
        let mut e_stack = [0.0f32; STACK_R];
        let mut z_stack = [0.0f32; STACK_R * 3];
        let mut s_heap = if r > STACK_R { vec![0.0f32; r] } else { Vec::new() };
        let mut m_heap = if r > STACK_R { vec![0.0f32; r] } else { Vec::new() };
        let mut e_heap = if r > STACK_R { vec![0.0f32; r] } else { Vec::new() };
        let mut z_heap = if r > STACK_R { vec![0.0f32; r * 3] } else { Vec::new() };

        let s_state: &mut [f32] = if r <= STACK_R { &mut s_stack[..r] } else { &mut s_heap[..r] };
        let m_vec: &mut [f32] = if r <= STACK_R { &mut m_stack[..r] } else { &mut m_heap[..r] };
        let e_prev: &mut [f32] = if r <= STACK_R { &mut e_stack[..r] } else { &mut e_heap[..r] };
        let z_buf: &mut [f32] = if r <= STACK_R {
            &mut z_stack[..r * 3]
        } else {
            &mut z_heap[..r * 3]
        };

        let v_draft = self.draft_vocab.min(vocab);
        let eff_t = if temp.is_finite() && temp > 0.0 {
            temp.max(1e-4)
        } else {
            1.0
        };
        let inv_t = 1.0 / eff_t;
        let stochastic = temp.is_finite() && temp > 0.0;

        let mut prev_tok = anchor_tok;
        let mut prod_c = 1.0f32;

        for i in 1..block_len {
            let l_slot = if logits_has_anchor { i } else { i - 1 };
            let u_row = &base_logits[l_slot * vocab..(l_slot + 1) * vocab];
            let h_row: &[f32] = if h_has_anchor {
                &h_block[i * d..(i + 1) * d]
            } else if h_has_draft {
                &h_block[(i - 1) * d..i * d]
            } else {
                &[]
            };

            // 1. Embed predecessor token: e_prev = W1[:, t_{i-1}]
            e_prev.fill(0.0);
            if r > 0 {
                if let Some(ref w1) = self.markov_w1 {
                    let row_start = prev_tok.saturating_mul(r);
                    if row_start + r <= w1.len() {
                        e_prev.copy_from_slice(&w1[row_start..row_start + r]);
                    }
                }
            }

            // 2. Optional gated RNN joint projection [z_g ; z_c ; z_m] = joint_proj_w * x + joint_proj_b
            if r > 0 {
                if let Some(ref jw) = self.joint_proj_w {
                    let n_out = 3 * r;
                    let in_dim = if n_out > 0 { jw.len() / n_out } else { 0 };
                    if in_dim > 0 && jw.len() >= n_out * in_dim {
                        for row in 0..n_out {
                            let w_row = &jw[row * in_dim..(row + 1) * in_dim];
                            let mut acc = self
                                .joint_proj_b
                                .as_ref()
                                .and_then(|b| b.get(row).copied())
                                .unwrap_or(0.0);
                            if !h_row.is_empty() && in_dim >= d + 2 * r {
                                acc += simd::dot_f32(&w_row[..d], h_row);
                                acc += simd::dot_f32(&w_row[d..d + r], e_prev);
                                acc += simd::dot_f32(&w_row[d + r..d + 2 * r], s_state);
                            } else if !h_row.is_empty() && in_dim == d + r {
                                acc += simd::dot_f32(&w_row[..d], h_row);
                                acc += simd::dot_f32(&w_row[d..d + r], e_prev);
                            } else if in_dim == 2 * r {
                                acc += simd::dot_f32(&w_row[..r], e_prev);
                                acc += simd::dot_f32(&w_row[r..2 * r], s_state);
                            } else {
                                let ne = in_dim.min(r);
                                acc += simd::dot_f32(&w_row[..ne], &e_prev[..ne]);
                            }
                            z_buf[row] = acc;
                        }
                        for j in 0..r {
                            let g = sigmoid_f32(z_buf[j]);
                            let c = z_buf[r + j].tanh();
                            s_state[j] = g * s_state[j] + (1.0 - g) * c;
                            m_vec[j] = z_buf[2 * r + j].tanh();
                        }
                    } else {
                        m_vec.copy_from_slice(e_prev);
                    }
                } else {
                    m_vec.copy_from_slice(e_prev);
                }
            }

            // 3. Evaluate confidence head: prod_c *= sigmoid(conf_w . [h_i ; m_i] + conf_b)
            let explicit_conf = if let Some(ref cw) = self.conf_w {
                let mut acc = self.conf_b;
                if !h_row.is_empty() && cw.len() >= d + r {
                    acc += simd::dot_f32(&cw[..d], h_row);
                    if r > 0 {
                        acc += simd::dot_f32(&cw[d..d + r], m_vec);
                    }
                } else if r > 0 && cw.len() >= r {
                    acc += simd::dot_f32(&cw[..r], m_vec);
                } else if !h_row.is_empty() && cw.len() >= d {
                    acc += simd::dot_f32(&cw[..d], h_row);
                }
                Some(sigmoid_f32(acc))
            } else {
                None
            };

            // 4. Zero-alloc logit evaluation: score(v) = u_i[v] + W2[v] . m_i + b2[v]
            let w2_ref = self.markov_w2.as_deref();
            let b2_ref = self.markov_b2.as_deref();
            let eval_score = |v: usize| -> f32 {
                let mut sc = u_row[v];
                if !sc.is_finite() {
                    return f32::NEG_INFINITY;
                }
                if v < v_draft {
                    if r > 0 {
                        if let Some(w2) = w2_ref {
                            let off = v * r;
                            if off + r <= w2.len() {
                                sc += simd::dot_f32(&w2[off..off + r], m_vec);
                            }
                        }
                    }
                    if let Some(b2) = b2_ref {
                        if v < b2.len() {
                            sc += b2[v];
                        }
                    }
                }
                sc
            };

            let mut max_sc = f32::NEG_INFINITY;
            let mut best_v = 0usize;
            for v in 0..vocab {
                let sc = eval_score(v);
                if sc.is_finite() && sc > max_sc {
                    max_sc = sc;
                    best_v = v;
                }
            }
            if !max_sc.is_finite() {
                break;
            }

            let mut sum_exp = 0.0f32;
            for v in 0..vocab {
                let sc = eval_score(v);
                if sc.is_finite() {
                    sum_exp += ((sc - max_sc) * inv_t).exp();
                }
            }
            if sum_exp <= 0.0 || !sum_exp.is_finite() {
                break;
            }
            let inv_sum = 1.0 / sum_exp;

            let (chosen_v, chosen_prob) = if stochastic {
                let u = philox_u01(seed, step.wrapping_add((i - 1) as u64));
                let mut acc = 0.0f32;
                let mut picked = best_v;
                let mut picked_p = inv_sum;
                for v in 0..vocab {
                    let sc = eval_score(v);
                    if sc.is_finite() {
                        let p = ((sc - max_sc) * inv_t).exp() * inv_sum;
                        if p > 0.0 {
                            acc += p;
                            if u < acc {
                                picked = v;
                                picked_p = p;
                                break;
                            }
                        }
                    }
                }
                (picked, picked_p.clamp(1e-12, 1.0))
            } else {
                (best_v, inv_sum.clamp(1e-12, 1.0))
            };

            let step_c = explicit_conf.unwrap_or(chosen_prob);
            if !step_c.is_finite() {
                break;
            }
            prod_c *= step_c;
            if conf_threshold > 0.0 && !(prod_c >= conf_threshold) {
                break;
            }

            out_toks.push(chosen_v);
            out_probs.push(chosen_prob);
            prev_tok = chosen_v;
        }
    }
}

// ============================================================================
// 3. Adaptive Verification Width Controllers (da2 & da Renewal-Reward)
// ============================================================================

/// Fixed-bucket `{7, 15}` adaptive width controller (`da2`):
/// Finds the last `keep` where `prod_{j<=b} p_j >= threshold` (default `0.25`), then snaps to
/// two fixed widths `{7, 15}` (`if keep <= 7 { 7 } else { 15 }`, clamped to `max_w`) so GPU
/// graphs and workspace allocations never thrash.
#[derive(Clone, Copy, Debug)]
pub struct Da2WidthController {
    pub threshold: f32,
    pub low_width: usize,
    pub high_width: usize,
}

impl Default for Da2WidthController {
    fn default() -> Self {
        Self::new()
    }
}

impl Da2WidthController {
    pub const DEFAULT_THRESHOLD: f32 = 0.25;
    pub const DEFAULT_LOW_WIDTH: usize = 7;
    pub const DEFAULT_HIGH_WIDTH: usize = 15;

    pub fn new() -> Self {
        Self {
            threshold: Self::DEFAULT_THRESHOLD,
            low_width: Self::DEFAULT_LOW_WIDTH,
            high_width: Self::DEFAULT_HIGH_WIDTH,
        }
    }

    pub fn with_threshold(threshold: f32) -> Self {
        Self {
            threshold: if threshold.is_finite() {
                threshold.clamp(0.0, 1.0)
            } else {
                Self::DEFAULT_THRESHOLD
            },
            low_width: Self::DEFAULT_LOW_WIDTH,
            high_width: Self::DEFAULT_HIGH_WIDTH,
        }
    }

    /// Choose verification width snapped to `{low_width, high_width}` (`{7, 15}`), clamped to `max_w`.
    #[inline]
    pub fn choose_width(&self, confidences: &[f32], max_w: usize) -> usize {
        if max_w == 0 {
            return 0;
        }
        let mut keep = 0usize;
        let mut prod = 1.0f32;
        for (idx, &p) in confidences.iter().take(max_w).enumerate() {
            let pc = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 };
            prod *= pc;
            if prod >= self.threshold {
                keep = idx + 1;
            } else {
                break;
            }
        }
        let snapped = if keep <= self.low_width {
            self.low_width
        } else {
            self.high_width
        };
        snapped.min(max_w).max(1)
    }
}

pub const DA_RENEWAL_MAX_W: usize = 32;

/// Cost-optimal renewal-reward adaptive verification width controller (`da`):
/// Tracks EMA `cost_ms[w] = 0.92 * cost_ms[w] + 0.08 * ms` and `switch_ms`, selecting
/// `w in 1..=max_w` maximizing:
/// `(1.0 + sum_{b=1..w} prod_{j=1..b} p_j) / (cost_ms[w] + 0.8 * switch_indicator * switch_ms)`.
#[derive(Clone, Debug)]
pub struct DaRenewalController {
    cost_ms: [f32; DA_RENEWAL_MAX_W + 1],
    seen: [bool; DA_RENEWAL_MAX_W + 1],
    pub switch_ms: f32,
    switch_seen: bool,
    pub last_width: usize,
    pub ema_alpha: f32,
    pub switch_weight: f32,
}

impl Default for DaRenewalController {
    fn default() -> Self {
        Self::new()
    }
}

impl DaRenewalController {
    pub fn new() -> Self {
        let mut cost_ms = [0.0f32; DA_RENEWAL_MAX_W + 1];
        for (w, slot) in cost_ms.iter_mut().enumerate() {
            *slot = 1.0 + 0.04 * (w as f32);
        }
        Self {
            cost_ms,
            seen: [false; DA_RENEWAL_MAX_W + 1],
            switch_ms: 0.0,
            switch_seen: false,
            last_width: 0,
            ema_alpha: 0.08,
            switch_weight: 0.8,
        }
    }

    /// Observe verification step latency for width `w`, updating EMA `0.92 * old + 0.08 * ms`.
    #[inline]
    pub fn observe_cost(&mut self, w: usize, ms: f32) {
        if w == 0 || w > DA_RENEWAL_MAX_W || !ms.is_finite() || ms <= 0.0 {
            return;
        }
        if !self.seen[w] {
            self.cost_ms[w] = ms;
            self.seen[w] = true;
        } else {
            self.cost_ms[w] = (1.0 - self.ema_alpha) * self.cost_ms[w] + self.ema_alpha * ms;
        }
    }

    /// Observe width-switching overhead in milliseconds (e.g. CUDA graph switch / workspace resize).
    #[inline]
    pub fn observe_switch(&mut self, ms: f32) {
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        if !self.switch_seen {
            self.switch_ms = ms;
            self.switch_seen = true;
        } else {
            self.switch_ms = (1.0 - self.ema_alpha) * self.switch_ms + self.ema_alpha * ms;
        }
    }

    #[inline]
    pub fn cost_ms(&self, w: usize) -> f32 {
        self.cost_ms[w.min(DA_RENEWAL_MAX_W)]
    }

    /// Compute cost-optimal width `w in 1..=max_w` without mutating `last_width`.
    #[inline]
    pub fn peek_width(&self, confidences: &[f32], max_w: usize) -> usize {
        let lim = max_w.min(DA_RENEWAL_MAX_W).min(confidences.len());
        if lim == 0 {
            return 0;
        }
        let mut best_w = 1usize;
        let mut best_rate = f32::NEG_INFINITY;
        let mut prod = 1.0f32;
        let mut expected_toks = 1.0f32;
        for w in 1..=lim {
            let p = confidences[w - 1];
            let pc = if p.is_finite() { p.clamp(0.0, 1.0) } else { 0.0 };
            prod *= pc;
            expected_toks += prod;
            let sw = if self.last_width != 0 && self.last_width != w {
                1.0f32
            } else {
                0.0f32
            };
            let denom = (self.cost_ms[w] + self.switch_weight * sw * self.switch_ms).max(1e-6);
            let rate = expected_toks / denom;
            if rate > best_rate {
                best_rate = rate;
                best_w = w;
            }
        }
        best_w
    }

    /// Select and commit cost-optimal width `w in 1..=max_w`.
    #[inline]
    pub fn choose_width(&mut self, confidences: &[f32], max_w: usize) -> usize {
        let w = self.peek_width(confidences, max_w);
        if w > 0 {
            self.last_width = w;
        }
        w
    }
}

// ============================================================================
// 4. Exact Temperature Rejection Sampling (Leviathan-Kalmanovitch)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecVerifyResult {
    /// Number of draft tokens accepted (`0..=draft_tokens.len()`).
    pub accepted: usize,
    /// Exact bonus or residual-corrected token sampled at position `accepted`.
    pub bonus_token: Option<usize>,
}

/// Apply target model's `logit_scale`, `logit_softcap`, and `suppress_ids` in-place.
#[inline]
fn apply_target_logit_transforms(target: &NativeModel, row: &mut [f32], sample: &SampleParams) {
    let apply = sample.temperature > 0.0
        || (sample.repeat_penalty - 1.0).abs() > 1e-4
        || !target.suppress_ids.is_empty();
    if !apply {
        return;
    }
    if (target.logit_scale - 1.0).abs() > 1e-6 {
        let ls = target.logit_scale;
        for v in row.iter_mut() {
            *v *= ls;
        }
    }
    if target.logit_softcap > 0.0 {
        let cap = target.logit_softcap;
        let inv = 1.0 / cap;
        for v in row.iter_mut() {
            if v.is_finite() {
                *v = (*v * inv).tanh() * cap;
            }
        }
    }
    if !target.suppress_ids.is_empty() {
        let vlen = row.len();
        for &sid in &target.suppress_ids {
            if sid < vlen {
                row[sid] = f32::NEG_INFINITY;
            }
        }
    }
}

/// Zero-allocation filtered temperature softmax `p_buf[..vocab] = softmax(logits / temp)`
/// with canonical `repeat_penalty -> min_p -> top_k -> top_p` filtering using `res_buf` as scratch.
pub fn softmax_filtered_into(
    logits: &[f32],
    reply_history: &[usize],
    params: &SampleParams,
    p_buf: &mut [f32],
    res_buf: &mut [f32],
) {
    softmax_filtered_with_extra_into(logits, reply_history, &[], params, p_buf, res_buf);
}

fn softmax_filtered_with_extra_into(
    logits: &[f32],
    reply_history: &[usize],
    extra_history: &[usize],
    params: &SampleParams,
    p_buf: &mut [f32],
    res_buf: &mut [f32],
) {
    let vocab = logits.len().min(p_buf.len()).min(res_buf.len());
    if vocab == 0 {
        return;
    }
    let p_sl = &mut p_buf[..vocab];
    let r_sl = &mut res_buf[..vocab];
    p_sl.copy_from_slice(&logits[..vocab]);

    // 1. Repeat penalty (applied once per unique token in reply ++ extra tail window, zero heap alloc)
    let total_hist = reply_history.len().saturating_add(extra_history.len());
    let rp_active = params.repeat_last_n > 0
        && params.repeat_penalty.is_finite()
        && params.repeat_penalty > 0.0
        && (params.repeat_penalty - 1.0).abs() >= 1e-4
        && total_hist > 0;
    if rp_active {
        let win_len = total_hist.min(params.repeat_last_n);
        let start = total_hist - win_len;
        let win1 = if start < reply_history.len() {
            &reply_history[start..]
        } else {
            &[]
        };
        let win2 = if start <= reply_history.len() {
            extra_history
        } else {
            &extra_history[start - reply_history.len()..]
        };
        let rp = params.repeat_penalty;
        if win_len <= 128 {
            for (idx, &tok) in win1.iter().enumerate() {
                if tok < vocab && !win1[..idx].contains(&tok) {
                    let v = p_sl[tok];
                    if v.is_finite() {
                        p_sl[tok] = if v > 0.0 { v / rp } else { v * rp };
                    }
                }
            }
            for (idx, &tok) in win2.iter().enumerate() {
                if tok < vocab && !win1.contains(&tok) && !win2[..idx].contains(&tok) {
                    let v = p_sl[tok];
                    if v.is_finite() {
                        p_sl[tok] = if v > 0.0 { v / rp } else { v * rp };
                    }
                }
            }
        } else {
            r_sl.fill(0.0);
            for &tok in win1.iter().chain(win2.iter()) {
                if tok < vocab && r_sl[tok] == 0.0 {
                    r_sl[tok] = 1.0;
                    let v = p_sl[tok];
                    if v.is_finite() {
                        p_sl[tok] = if v > 0.0 { v / rp } else { v * rp };
                    }
                }
            }
        }
    }

    // 2. Max finite logit
    let mut max_l = f32::NEG_INFINITY;
    let mut best_i = 0usize;
    for (i, &v) in p_sl.iter().enumerate() {
        if v.is_finite() && v > max_l {
            max_l = v;
            best_i = i;
        }
    }
    if !max_l.is_finite() {
        p_sl.fill(0.0);
        p_sl[0] = 1.0;
        return;
    }

    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        p_sl.fill(0.0);
        p_sl[best_i] = 1.0;
        return;
    }

    let temp = params.temperature.max(1e-4);
    let inv_t = 1.0 / temp;
    let min_p_cut = if params.min_p.is_finite() && params.min_p > 0.0 {
        if params.min_p >= 1.0 {
            max_l
        } else {
            max_l + params.min_p.ln() * temp
        }
    } else {
        f32::NEG_INFINITY
    };

    // 3. Softmax with min_p threshold
    let mut sum_p = 0.0f32;
    for v in p_sl.iter_mut() {
        let l = *v;
        if l.is_finite() && l >= min_p_cut {
            let e = ((l - max_l) * inv_t).exp();
            *v = e;
            sum_p += e;
        } else {
            *v = 0.0;
        }
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        p_sl.fill(0.0);
        p_sl[best_i] = 1.0;
        return;
    }
    let inv_sum = 1.0 / sum_p;
    for v in p_sl.iter_mut() {
        *v *= inv_sum;
    }

    // 4. Optional zero-alloc top_k truncation (in-place select_nth on r_sl)
    if params.top_k > 0 && params.top_k < vocab {
        let mut nnz = 0usize;
        for &val in p_sl.iter() {
            if val > 0.0 {
                r_sl[nnz] = val;
                nnz += 1;
            }
        }
        if nnz > params.top_k {
            let k = params.top_k;
            r_sl[..nnz].select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
            let kth = r_sl[k - 1];
            let mut gt_cnt = 0usize;
            for &val in p_sl.iter() {
                if val > kth {
                    gt_cnt += 1;
                }
            }
            let mut eq_budget = k.saturating_sub(gt_cnt);
            let mut renorm = 0.0f32;
            for v in p_sl.iter_mut() {
                if *v > kth {
                    renorm += *v;
                } else if *v == kth && eq_budget > 0 {
                    eq_budget -= 1;
                    renorm += *v;
                } else {
                    *v = 0.0;
                }
            }
            if renorm > 0.0 {
                let inv_r = 1.0 / renorm;
                for v in p_sl.iter_mut() {
                    *v *= inv_r;
                }
            }
        }
    }

    // 5. Optional zero-alloc top_p nucleus truncation
    if params.top_p.is_finite() && params.top_p > 0.0 && params.top_p < 1.0 {
        let mut nnz = 0usize;
        for &val in p_sl.iter() {
            if val > 0.0 {
                r_sl[nnz] = val;
                nnz += 1;
            }
        }
        if nnz > 1 {
            r_sl[..nnz].sort_unstable_by(|a, b| b.total_cmp(a));
            let mut cum = 0.0f32;
            let mut keep = nnz;
            for (idx, &val) in r_sl[..nnz].iter().enumerate() {
                cum += val;
                if cum >= params.top_p {
                    keep = idx + 1;
                    break;
                }
            }
            keep = keep.max(1);
            if keep < nnz {
                let cut = r_sl[keep - 1];
                let mut gt_cnt = 0usize;
                for &val in p_sl.iter() {
                    if val > cut {
                        gt_cnt += 1;
                    }
                }
                let mut eq_budget = keep.saturating_sub(gt_cnt);
                let mut renorm = 0.0f32;
                for v in p_sl.iter_mut() {
                    if *v > cut {
                        renorm += *v;
                    } else if *v == cut && eq_budget > 0 {
                        eq_budget -= 1;
                        renorm += *v;
                    } else {
                        *v = 0.0;
                    }
                }
                if renorm > 0.0 {
                    let inv_r = 1.0 / renorm;
                    for v in p_sl.iter_mut() {
                        *v *= inv_r;
                    }
                }
            }
        }
    }
}

/// Sample token index from a normalized probability distribution `probs` using `u in [0, 1)`.
#[inline]
fn sample_from_probs(probs: &[f32], u: f32) -> usize {
    let mut acc = 0.0f32;
    let mut last_nz = 0usize;
    for (i, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nz = i;
            acc += p;
            if u < acc {
                return i;
            }
        }
    }
    last_nz
}

/// Sample next token AND fill `p_buf[..vocab]` with its normalized distribution (zero hot-path alloc).
fn sample_token_and_dist(
    logits: &[f32],
    reply_history: &[usize],
    params: &SampleParams,
    step_idx: u64,
    p_buf: &mut [f32],
    res_buf: &mut [f32],
) -> (usize, f32) {
    let vocab = logits.len();
    if vocab == 0 {
        return (0, 1.0);
    }
    if !params.temperature.is_finite() || params.temperature <= 0.0 {
        let tok = sample_next(logits, reply_history, params, step_idx);
        // Compute calibrated softmax(logits) probability of the greedy token without heap allocation
        let max_l = logits.get(tok).copied().unwrap_or(0.0);
        let mut sum_e = 0.0f32;
        if max_l.is_finite() {
            for &v in logits {
                if v.is_finite() {
                    sum_e += (v - max_l).exp();
                }
            }
        }
        let prob = if sum_e > 0.0 && sum_e.is_finite() {
            (1.0 / sum_e).clamp(1e-12, 1.0)
        } else {
            1.0
        };
        if p_buf.len() >= vocab {
            p_buf[..vocab].fill(0.0);
            if tok < vocab {
                p_buf[tok] = 1.0;
            }
        }
        return (tok, prob);
    }
    softmax_filtered_into(logits, reply_history, params, p_buf, res_buf);
    let u = philox_u01(params.seed, step_idx);
    let tok = sample_from_probs(&p_buf[..vocab], u);
    let q_p = p_buf[tok].clamp(1e-12, 1.0);
    (tok, q_p)
}

/// Exact Leviathan-Kalmanovitch speculative verification for `temperature > 0.0` (zero hot-path allocation).
///
/// - Computes target probabilities `p_t = softmax(target_logits / temp)` (with `min_p`/`top_k`/`top_p`
///   filtering consistent with `params`) into caller-supplied `p_buf[..vocab]`.
/// - Accepts draft token `d_b` with exact probability `min(1.0, p_t[d_b] / q_b.max(1e-12))` using
///   deterministic Philox4x32 RNG `(params.seed, step + 2 * b)`.
/// - On first rejection at `b`, samples the corrected bonus token from exact normalized residual
///   `max(0.0, p_t[v] - q_dist[v])` when full `draft_dists` is provided, or from
///   `res[d_b] = max(0.0, p_t[d_b] - q_b)`, `res[v != d_b] = p_t[v]` (normalized) when only scalar `q_b` is given!
/// - If all `n_draft` tokens are accepted and `target_logits_rows` contains row `n_draft`, samples
///   the exact bonus token from `p_t` of row `n_draft`.
#[allow(clippy::too_many_arguments)]
pub fn speculative_verify_probabilistic(
    target_logits_rows: &[f32],
    vocab: usize,
    draft_tokens: &[usize],
    draft_probs: &[f32],
    draft_dists: Option<&[f32]>,
    reply_history: &[usize],
    params: &SampleParams,
    step: u64,
    p_buf: &mut [f32],
    res_buf: &mut [f32],
) -> SpecVerifyResult {
    let n_draft = draft_tokens.len();
    if vocab == 0 || p_buf.len() < vocab || res_buf.len() < vocab {
        return SpecVerifyResult {
            accepted: 0,
            bonus_token: None,
        };
    }

    const VERIFY_ACC_SALT: u64 = 0xA5A5_5A5A_1337_BEEF;
    const VERIFY_RES_SALT: u64 = 0x5A5A_A5A5_DEAD_C0DE;

    for b in 0..n_draft {
        if (b + 1) * vocab > target_logits_rows.len() {
            return SpecVerifyResult {
                accepted: b,
                bonus_token: None,
            };
        }
        let d_tok = draft_tokens[b];
        if d_tok >= vocab {
            return SpecVerifyResult {
                accepted: b,
                bonus_token: None,
            };
        }
        let row = &target_logits_rows[b * vocab..(b + 1) * vocab];
        softmax_filtered_with_extra_into(row, reply_history, &draft_tokens[..b], params, p_buf, res_buf);

        let q_raw = draft_probs.get(b).copied().unwrap_or(1.0);
        let q_b = if q_raw.is_finite() && q_raw > 0.0 {
            q_raw.max(1e-12)
        } else {
            1.0
        };
        let p_d = p_buf[d_tok];
        let ratio = if p_d.is_finite() && p_d > 0.0 { p_d / q_b } else { 0.0 };
        let accept_prob = if ratio.is_finite() { ratio.clamp(0.0, 1.0) } else { 0.0 };
        let u_acc = philox_u01(params.seed ^ VERIFY_ACC_SALT, step.wrapping_add((b as u64) * 2));

        if u_acc < accept_prob {
            continue;
        }

        // Rejected at position `b`: build exact normalized residual distribution into `res_buf[..vocab]`
        let mut sum_res = 0.0f32;
        if let Some(qd_all) = draft_dists {
            if (b + 1) * vocab <= qd_all.len() {
                let q_row = &qd_all[b * vocab..(b + 1) * vocab];
                for v in 0..vocab {
                    let q_v = if q_row[v].is_finite() && q_row[v] > 0.0 { q_row[v] } else { 0.0 };
                    let r = (p_buf[v] - q_v).max(0.0);
                    res_buf[v] = r;
                    sum_res += r;
                }
            } else {
                for v in 0..vocab {
                    let r = if v == d_tok {
                        (p_buf[v] - q_b).max(0.0)
                    } else {
                        p_buf[v]
                    };
                    res_buf[v] = r;
                    sum_res += r;
                }
            }
        } else {
            for v in 0..vocab {
                let r = if v == d_tok {
                    (p_buf[v] - q_b).max(0.0)
                } else {
                    p_buf[v]
                };
                res_buf[v] = r;
                sum_res += r;
            }
        }

        let u_res = philox_u01(params.seed ^ VERIFY_RES_SALT, step.wrapping_add((b as u64) * 2 + 1));
        let bonus = if sum_res > 1e-12 && sum_res.is_finite() {
            let inv_r = 1.0 / sum_res;
            for v in &mut res_buf[..vocab] {
                *v *= inv_r;
            }
            sample_from_probs(&res_buf[..vocab], u_res)
        } else {
            sample_from_probs(&p_buf[..vocab], u_res)
        };
        return SpecVerifyResult {
            accepted: b,
            bonus_token: Some(bonus),
        };
    }

    // All `n_draft` draft tokens accepted: sample bonus token from row `n_draft` if available
    if (n_draft + 1) * vocab <= target_logits_rows.len() {
        let row = &target_logits_rows[n_draft * vocab..(n_draft + 1) * vocab];
        softmax_filtered_with_extra_into(row, reply_history, &draft_tokens[..n_draft], params, p_buf, res_buf);
        let u_bon = philox_u01(
            params.seed ^ VERIFY_RES_SALT,
            step.wrapping_add((n_draft as u64) * 2 + 1),
        );
        let bonus = sample_from_probs(&p_buf[..vocab], u_bon);
        SpecVerifyResult {
            accepted: n_draft,
            bonus_token: Some(bonus),
        }
    } else {
        SpecVerifyResult {
            accepted: n_draft,
            bonus_token: None,
        }
    }
}

// ============================================================================
// 5. SoloSpec Single-Pass `3D + 2` Split-Tail Self-Speculation
// ============================================================================

/// `SoloSpec` Single-Pass `3D + 2` Split-Tail Self-Speculation Plan.
///
/// For depth `d` (default `4` -> `total_rows = 3*d + 2 = 14`):
/// - Verify rows `0..=d` (`d + 1` rows): pure base weights (no LoRA), causal over verify prefix only,
///   100% blind to all mask rows!
/// - Mask rows `d + 1 .. 3*d + 2` (`2*d + 1` rows): filled with `mask_tok_id` (default `201818`),
///   tail-only LoRA delta, attending to verify prefix `< logical_offset(q)` + causal mask prefix!
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoloSpecPlan {
    pub depth: usize,
    pub mask_tok_id: usize,
}

impl Default for SoloSpecPlan {
    fn default() -> Self {
        Self::new(4, SOLOSPEC_DEFAULT_MASK_TOK)
    }
}

impl SoloSpecPlan {
    pub fn new(depth: usize, mask_tok_id: usize) -> Self {
        Self {
            depth: depth.max(1),
            mask_tok_id,
        }
    }

    /// Number of verify rows (`d + 1`, indices `0..=d`).
    #[inline]
    pub fn verify_rows(&self) -> usize {
        self.depth + 1
    }

    /// Number of split-tail mask rows (`2*d + 1`, indices `d + 1 .. 3*d + 2`).
    #[inline]
    pub fn mask_rows(&self) -> usize {
        2 * self.depth + 1
    }

    /// Total batch rows in one unified SoloSpec pass (`3*d + 2`, default `14` for `d = 4`).
    #[inline]
    pub fn total_rows(&self) -> usize {
        3 * self.depth + 2
    }

    #[inline]
    pub fn is_verify_row(&self, row: usize) -> bool {
        row <= self.depth
    }

    #[inline]
    pub fn is_mask_row(&self, row: usize) -> bool {
        row > self.depth && row < self.total_rows()
    }

    /// Tail-only LoRA delta: `false` on verify rows (pure base weights), `true` on mask rows.
    #[inline]
    pub fn uses_lora(&self, row: usize) -> bool {
        self.is_mask_row(row)
    }

    /// Logical RoPE/position offset for batch row `row`:
    /// `if row <= d { row } else { row - d }`.
    #[inline]
    pub fn logical_offset(&self, row: usize) -> usize {
        if row <= self.depth {
            row
        } else {
            row - self.depth
        }
    }

    /// Exact `3D + 2` attention visibility rule (with optional SWA `swa_window > 0` on logical offsets):
    /// - Verify query (`q_row <= d`): `k_row <= q_row` (strictly blind to all mask rows!).
    /// - Draft mask query (`q_row > d`): `(k_row <= d && k_row < logical_offset(q_row)) || (k_row > d && k_row <= q_row)`
    ///   AND within `swa_window` on logical offsets (`logical_offset(q_row) - logical_offset(k_row) < swa_window`).
    #[inline]
    pub fn attention_allowed(&self, q_row: usize, k_row: usize, swa_window: usize) -> bool {
        let total = self.total_rows();
        if q_row >= total || k_row >= total {
            return false;
        }
        let d = self.depth;
        let q_off = self.logical_offset(q_row);
        let k_off = self.logical_offset(k_row);
        let base_ok = if q_row <= d {
            k_row <= q_row
        } else {
            (k_row <= d && k_row < q_off) || (k_row > d && k_row <= q_row)
        };
        if !base_ok {
            return false;
        }
        if swa_window > 0 {
            q_off >= k_off && (q_off - k_off) < swa_window
        } else {
            true
        }
    }

    /// Build the `3D + 2` input token sequence into `out_tokens` (zero reallocations if capacity >= `3D + 2`).
    pub fn build_input_tokens(
        &self,
        anchor_tok: usize,
        draft_tokens: &[usize],
        out_tokens: &mut Vec<usize>,
    ) {
        out_tokens.clear();
        out_tokens.push(anchor_tok);
        for i in 0..self.depth {
            let tok = draft_tokens.get(i).copied().unwrap_or(self.mask_tok_id);
            out_tokens.push(tok);
        }
        for _ in 0..self.mask_rows() {
            out_tokens.push(self.mask_tok_id);
        }
    }

    /// Materialize the `[total_rows, total_rows]` boolean attention mask into caller-supplied `out_mask`.
    pub fn build_attention_mask(&self, swa_window: usize, out_mask: &mut [bool]) {
        let total = self.total_rows();
        if out_mask.len() < total * total {
            return;
        }
        for q in 0..total {
            for k in 0..total {
                out_mask[q * total + k] = self.attention_allowed(q, k, swa_window);
            }
        }
    }

    /// Extract next `d` draft proposals from mask rows starting at `d + 1 + committed`
    /// (supports either full `[total_rows * vocab]` logits or mask-only `[mask_rows * vocab]` logits),
    /// skipping `mask_tok_id` by falling back to top-2 whenever top-1 == `mask_tok_id`,
    /// and returning exact KV rollback position `rollback_pos = base_pos + committed`.
    pub fn extract_next_proposals(
        &self,
        mask_logits: &[f32],
        base_pos: usize,
        committed: usize,
        vocab: usize,
        out_drafts: &mut Vec<usize>,
    ) -> usize {
        out_drafts.clear();
        let d = self.depth;
        let c = committed.min(d + 1);
        let rollback_pos = base_pos.saturating_add(c);
        if vocab == 0 {
            return rollback_pos;
        }
        let total = self.total_rows();
        let row_base = if mask_logits.len() >= total * vocab {
            d + 1 + c
        } else if mask_logits.len() >= self.mask_rows() * vocab {
            c
        } else {
            return rollback_pos;
        };

        for i in 0..d {
            let r_idx = row_base + i;
            let start = r_idx * vocab;
            if start + vocab > mask_logits.len() {
                break;
            }
            let row = &mask_logits[start..start + vocab];
            let mut best1_id = 0usize;
            let mut best1_v = f32::NEG_INFINITY;
            let mut best2_id = 0usize;
            let mut best2_v = f32::NEG_INFINITY;
            for (v, &val) in row.iter().enumerate() {
                if !val.is_finite() {
                    continue;
                }
                if val > best1_v {
                    best2_v = best1_v;
                    best2_id = best1_id;
                    best1_v = val;
                    best1_id = v;
                } else if val > best2_v {
                    best2_v = val;
                    best2_id = v;
                }
            }
            let chosen = if best1_id == self.mask_tok_id && vocab > 1 && best2_v.is_finite() {
                best2_id
            } else {
                best1_id
            };
            out_drafts.push(chosen);
        }
        rollback_pos
    }
}

// ============================================================================
// 6. Drafter Chaining (`ChainedSpecDrafter`: NgramModPool + CodePhaseGate -> Neural)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftSource {
    None,
    NgramMod,
    NgramK4V,
    DFlash,
    Mtp,
    Standalone,
}

pub enum SecondaryDrafter {
    None,
    DFlash {
        drafter: Arc<DFlashDrafter>,
        session: DFlashSession,
    },
    Mtp {
        drafter: MtpDrafter,
        scratch: MtpScratch,
    },
    Standalone {
        model: Arc<NativeModel>,
        session: NativeSession,
        draft_k: usize,
        logits: Vec<f32>,
        p_buf: Vec<f32>,
        res_buf: Vec<f32>,
        hist_buf: Vec<usize>,
    },
}

/// Zero-overhead speculative drafter chain placing `NgramModPool` (+ optional `NgramMapK4V`)
/// gated by `CodePhaseGate` (~2 us) in front of `DFlashDrafter` / `MtpDrafter` / `Standalone`,
/// falling through seamlessly on n-gram miss or cooldown and reporting live telemetry to
/// `crate::gpu_probe::global_telemetry()`.
pub struct ChainedSpecDrafter {
    pub ngram_mod: NgramModPool,
    pub ngram_k4v: Option<NgramMapK4V>,
    pub phase_gate: CodePhaseGate,
    pub enforce_code_phase: bool,
    pub secondary: SecondaryDrafter,
    pub da2: Da2WidthController,
    pub da_renewal: DaRenewalController,
    last_indexed: usize,
    cooldown_stepped_this_round: bool,
    pub last_source: DraftSource,
    pub ngram_rounds: u64,
    pub secondary_rounds: u64,
}

impl ChainedSpecDrafter {
    pub fn new(secondary: SecondaryDrafter) -> Self {
        Self::with_ngram_config(NgramModPool::new(), None, secondary, true)
    }

    pub fn with_ngram_config(
        ngram_mod: NgramModPool,
        ngram_k4v: Option<NgramMapK4V>,
        secondary: SecondaryDrafter,
        enforce_code_phase: bool,
    ) -> Self {
        let method = match &secondary {
            SecondaryDrafter::DFlash { drafter, .. } => {
                if drafter.conv_k > 0 || drafter.sel_rank > 0 {
                    "dflash2"
                } else {
                    "dflash"
                }
            }
            SecondaryDrafter::Mtp { .. } => "mtp",
            SecondaryDrafter::Standalone { .. } => "standalone",
            SecondaryDrafter::None => {
                if ngram_k4v.is_some() {
                    "ngram-k4v"
                } else {
                    "ngram-mod"
                }
            }
        };
        let tel = global_telemetry();
        tel.set_spec_method(method);
        tel.set_ngram_cache_bytes((ngram_mod.capacity() * std::mem::size_of::<u32>()) as u64);
        Self {
            ngram_mod,
            ngram_k4v,
            phase_gate: CodePhaseGate::new(),
            enforce_code_phase,
            secondary,
            da2: Da2WidthController::new(),
            da_renewal: DaRenewalController::new(),
            last_indexed: 0,
            cooldown_stepped_this_round: false,
            last_source: DraftSource::None,
            ngram_rounds: 0,
            secondary_rounds: 0,
        }
    }

    pub fn reset(&mut self) {
        self.ngram_mod.reset();
        if let Some(ref mut k4v) = self.ngram_k4v {
            k4v.clear();
        }
        self.phase_gate.reset();
        self.last_indexed = 0;
        self.cooldown_stepped_this_round = false;
        self.last_source = DraftSource::None;
        match &mut self.secondary {
            SecondaryDrafter::DFlash { session, .. } => session.reset(),
            SecondaryDrafter::Standalone { session, .. } => session.reset(),
            SecondaryDrafter::Mtp { .. } | SecondaryDrafter::None => {}
        }
    }

    /// Ingest initial prompt tokens into the zero-weight n-gram pool(s).
    pub fn ingest_prompt(&mut self, prompt_ids: &[usize]) {
        self.ngram_mod.ingest_span(prompt_ids);
        if let Some(ref mut k4v) = self.ngram_k4v {
            k4v.ingest(prompt_ids);
        }
        self.last_indexed = prompt_ids.len();
        global_telemetry()
            .set_ngram_cache_bytes((self.ngram_mod.capacity() * std::mem::size_of::<u32>()) as u64);
    }

    /// Stream emitted UTF-8 piece into `CodePhaseGate`.
    #[inline]
    pub fn on_emitted_text(&mut self, piece: &str) {
        self.phase_gate.feed_text(piece);
    }

    /// Chunked ingestion of committed token history (zero alloc).
    #[inline]
    pub fn on_committed_tokens(&mut self, all_tokens: &[usize]) {
        let prev = self.last_indexed;
        let eff_prev = if prev > all_tokens.len() { 0 } else { prev };
        let added = self.ngram_mod.ingest_chunked(all_tokens, &mut self.last_indexed);
        if added > 0 {
            if let Some(ref mut k4v) = self.ngram_k4v {
                let start = eff_prev.saturating_sub(4);
                let end = self.last_indexed.min(all_tokens.len());
                if start < end {
                    k4v.ingest(&all_tokens[start..end]);
                }
            }
        }
    }

    /// Fast zero-weight n-gram front-end (~2 us). Returns `DraftSource::None` when gated,
    /// in cooldown, or on n-gram miss so caller falls through seamlessly to the neural drafter.
    pub fn propose_ngram_only(
        &mut self,
        context: &[usize],
        max_k: usize,
        out_tokens: &mut Vec<usize>,
    ) -> DraftSource {
        out_tokens.clear();
        self.cooldown_stepped_this_round = false;
        if max_k == 0 {
            self.last_source = DraftSource::None;
            return DraftSource::None;
        }
        if self.enforce_code_phase && !self.phase_gate.should_draft_ngram() {
            if self.phase_gate.cooldown_remaining() > 0 {
                self.phase_gate.step_cooldown();
                self.cooldown_stepped_this_round = true;
            }
            self.last_source = DraftSource::None;
            return DraftSource::None;
        }
        let n = self.ngram_mod.propose_into(context, out_tokens);
        if n > 0 {
            if out_tokens.len() > max_k {
                out_tokens.truncate(max_k);
            }
            self.last_source = DraftSource::NgramMod;
            self.ngram_rounds += 1;
            return DraftSource::NgramMod;
        }
        if let Some(ref k4v) = self.ngram_k4v {
            let n4 = k4v.propose_into(context, out_tokens);
            if n4 > 0 {
                if out_tokens.len() > max_k {
                    out_tokens.truncate(max_k);
                }
                self.last_source = DraftSource::NgramK4V;
                self.ngram_rounds += 1;
                return DraftSource::NgramK4V;
            }
        }
        self.last_source = DraftSource::None;
        DraftSource::None
    }

    /// Unified chained proposal: tries zero-weight `NgramModPool` + `CodePhaseGate` first,
    /// then seamlessly falls through to `DFlashDrafter` / `MtpDrafter` / `Standalone`.
    #[allow(clippy::too_many_arguments)]
    pub fn propose(
        &mut self,
        target: &NativeModel,
        context: &[usize],
        anchor_tok: usize,
        anchor_pos: usize,
        anchor_hidden: Option<&[f32]>,
        max_k: usize,
        reply_hist: &[usize],
        sample: &SampleParams,
        step_counter: u64,
        out_tokens: &mut Vec<usize>,
        out_probs: &mut Vec<f32>,
        out_q_dists: Option<&mut [f32]>,
    ) -> DraftSource {
        out_tokens.clear();
        out_probs.clear();
        self.cooldown_stepped_this_round = false;

        // 1. Fast zero-weight n-gram path (greedy mode only — n-gram has no full q distribution)
        if !sample.temperature.is_finite() || sample.temperature <= 0.0 {
            let ng_src = self.propose_ngram_only(context, max_k, out_tokens);
            if ng_src != DraftSource::None {
                for _ in 0..out_tokens.len() {
                    out_probs.push(1.0);
                }
                return ng_src;
            }
        }

        // 2. Seamless fallthrough to neural secondary drafter
        match &mut self.secondary {
            SecondaryDrafter::DFlash { drafter, session } => {
                drafter.propose_block_with_probs(
                    target,
                    session,
                    anchor_tok,
                    anchor_pos,
                    max_k,
                    reply_hist,
                    sample,
                    step_counter,
                    out_tokens,
                    out_probs,
                    out_q_dists,
                );
                if !out_tokens.is_empty() {
                    self.last_source = DraftSource::DFlash;
                    self.secondary_rounds += 1;
                    return DraftSource::DFlash;
                }
            }
            SecondaryDrafter::Mtp { drafter, scratch } => {
                if let Some(hid) = anchor_hidden {
                    drafter.propose_tokens_with_probs(
                        target,
                        anchor_tok,
                        hid,
                        max_k,
                        reply_hist,
                        sample,
                        step_counter,
                        scratch,
                        out_tokens,
                        out_probs,
                        out_q_dists,
                    );
                    if !out_tokens.is_empty() {
                        self.last_source = DraftSource::Mtp;
                        self.secondary_rounds += 1;
                        return DraftSource::Mtp;
                    }
                }
            }
            SecondaryDrafter::Standalone {
                model,
                session,
                draft_k,
                logits,
                p_buf,
                res_buf,
                hist_buf,
            } => {
                let vocab = model.vocab;
                let k = max_k.min(*draft_k);
                if vocab > 0 && k > 0 && anchor_pos + k < model.ctx {
                    if logits.len() < vocab {
                        logits.resize(vocab, 0.0);
                    }
                    if p_buf.len() < vocab {
                        p_buf.resize(vocab, 0.0);
                    }
                    if res_buf.len() < vocab {
                        res_buf.resize(vocab, 0.0);
                    }
                    hist_buf.clear();
                    hist_buf.extend_from_slice(reply_hist);
                    let mut d_in = anchor_tok;
                    let mut qd_opt = out_q_dists;
                    for di in 0..k {
                        model.forward_chunk(&mut session.kv, &[d_in], anchor_pos + di, false, &mut logits[..vocab]);
                        let (d_tok, q_prob) = sample_token_and_dist(
                            &logits[..vocab],
                            hist_buf,
                            sample,
                            step_counter + di as u64,
                            &mut p_buf[..vocab],
                            &mut res_buf[..vocab],
                        );
                        if d_tok >= vocab {
                            break;
                        }
                        if let Some(ref mut qd) = qd_opt {
                            if (di + 1) * vocab <= qd.len() {
                                qd[di * vocab..(di + 1) * vocab].copy_from_slice(&p_buf[..vocab]);
                            }
                        }
                        out_tokens.push(d_tok);
                        out_probs.push(q_prob);
                        hist_buf.push(d_tok);
                        d_in = d_tok;
                        if target.stop_ids.contains(&d_tok) || model.stop_ids.contains(&d_tok) {
                            break;
                        }
                    }
                    if !out_tokens.is_empty() {
                        self.last_source = DraftSource::Standalone;
                        self.secondary_rounds += 1;
                        return DraftSource::Standalone;
                    }
                }
            }
            SecondaryDrafter::None => {}
        }

        self.last_source = DraftSource::None;
        DraftSource::None
    }

    /// Record verification outcome, update n-gram/gate/renewal state, and emit live round telemetry.
    pub fn record_round(
        &mut self,
        source: DraftSource,
        context: &[usize],
        drafted: &[usize],
        accepted: usize,
        proposal_ms: u64,
        verify_ms: u64,
    ) {
        let dlen = drafted.len();
        match source {
            DraftSource::NgramMod => {
                self.ngram_mod.record_round(dlen, accepted);
                self.phase_gate.record_draft_commit(accepted);
            }
            DraftSource::NgramK4V => {
                if let Some(ref mut k4v) = self.ngram_k4v {
                    k4v.record_accepted(context, drafted, accepted);
                }
                self.phase_gate.record_draft_commit(accepted);
            }
            DraftSource::DFlash | DraftSource::Mtp | DraftSource::Standalone => {
                if !self.cooldown_stepped_this_round && self.phase_gate.cooldown_remaining() > 0 {
                    self.phase_gate.step_cooldown();
                }
            }
            DraftSource::None => {}
        }
        self.cooldown_stepped_this_round = false;
        if dlen > 0 && verify_ms > 0 {
            self.da_renewal.observe_cost(dlen, verify_ms as f32);
        }
        let tel = global_telemetry();
        tel.record_speculative_round(
            dlen as u32,
            dlen as u64,
            accepted as u64,
            proposal_ms,
            verify_ms,
        );
        tel.set_ngram_cache_bytes((self.ngram_mod.capacity() * std::mem::size_of::<u32>()) as u64);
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
/// 3. Exact greedy verification (`temp <= 0`) OR exact Leviathan-Kalmanovitch temperature rejection
///    sampling (`temp > 0`) guarantees 100% distribution-exact output while rolling back both
///    target and draft KV positions cleanly on the first mismatch!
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
    // Guard: standalone speculation requires compatible vocabularies, non-recurrent/non-inkling2
    // models, and no attached LoRAs (temperature > 0.0 is handled via exact probabilistic rejection sampling!).
    if target.vocab == 0
        || target.vocab != draft.vocab
        || !target.supports_standalone_spec_draft()
        || !draft.supports_standalone_spec_draft()
        || !target_sess.loras.is_empty()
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
    let k_step = draft_k.clamp(1, 16);
    let max_verify_len = 1 + k_step;
    let Some(all_l_cap) = max_verify_len.checked_mul(target.vocab) else {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    };

    struct TelemetryReqGuard;
    impl Drop for TelemetryReqGuard {
        fn drop(&mut self) {
            global_telemetry().request_finished();
        }
    }
    global_telemetry().request_started();
    let _tel_guard = TelemetryReqGuard;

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
    let mut hit_stop = false;
    let mut cancelled = false;
    let probabilistic = sample.temperature.is_finite() && sample.temperature > 0.0;

    // Pre-allocate all verification & probabilistic rejection scratch buffers ONCE outside decode loop
    let mut all_l = vec![0.0f32; all_l_cap];
    let mut draft_hist = Vec::<usize>::with_capacity(max_tokens.min(4096) + k_step);
    let mut proposed = Vec::<usize>::with_capacity(k_step);
    let mut draft_probs = Vec::<f32>::with_capacity(k_step);
    let mut verify_in = Vec::<usize>::with_capacity(max_verify_len);
    let mut p_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut res_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut q_dists = if probabilistic {
        vec![0.0f32; k_step * target.vocab]
    } else {
        Vec::new()
    };
    let mut pending_next_tok: Option<usize> = None;

    let max_stop_len = sample.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);

    let emit_tok = |tid: usize,
                    out_text: &mut String,
                    pending_utf8: &mut Vec<u8>,
                    reply_ids: &mut Vec<usize>,
                    gen_tokens: &mut usize,
                    hit_stop: &mut bool,
                    cancelled: &mut bool,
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
                    *hit_stop = true;
                    return false;
                }
            }
            if !on_piece(&piece) {
                *cancelled = true;
                return false;
            }
        }
        true
    };

    while gen_tokens < max_tokens && target_sess.pos + 1 < max_pos {
        let next_id = if let Some(tok) = pending_next_tok.take() {
            step_counter += 1;
            tok
        } else {
            let tid = sample_next(&target_logits, &reply_ids, sample, step_counter);
            step_counter += 1;
            tid
        };
        if target.stop_ids.contains(&next_id) {
            hit_stop = true;
            break;
        }
        if !emit_tok(
            next_id,
            &mut out_text,
            &mut pending_utf8,
            &mut reply_ids,
            &mut gen_tokens,
            &mut hit_stop,
            &mut cancelled,
            &mut on_piece,
        ) {
            break;
        }
        if gen_tokens >= max_tokens || target_sess.pos + 2 >= max_pos {
            break;
        }

        // 1. Propose up to `k_step` draft tokens on the fast draft model (zero hot-path alloc)
        let t_prop0 = Instant::now();
        let rem = (max_tokens - gen_tokens).min(max_pos.saturating_sub(target_sess.pos + 2));
        let k_cur = k_step.min(rem);
        proposed.clear();
        draft_probs.clear();
        draft_hist.clear();
        draft_hist.extend_from_slice(&reply_ids);
        let mut d_in = next_id;
        let draft_base = target_sess.pos;
        for di in 0..k_cur {
            draft.forward_chunk(&mut draft_sess.kv, &[d_in], draft_base + di, false, &mut draft_logits);
            let (d_tok, q_prob) = if probabilistic {
                let (tok, qp) = sample_token_and_dist(
                    &draft_logits,
                    &draft_hist,
                    sample,
                    step_counter + di as u64,
                    &mut p_buf,
                    &mut res_buf,
                );
                q_dists[di * target.vocab..(di + 1) * target.vocab].copy_from_slice(&p_buf);
                (tok, qp)
            } else {
                (sample_next(&draft_logits, &draft_hist, sample, step_counter + di as u64), 1.0)
            };
            if d_tok >= target.vocab {
                break;
            }
            proposed.push(d_tok);
            draft_probs.push(q_prob);
            draft_hist.push(d_tok);
            d_in = d_tok;
            if target.stop_ids.contains(&d_tok) || draft.stop_ids.contains(&d_tok) {
                break;
            }
        }
        let prop_ms = t_prop0.elapsed().as_millis() as u64;
        spec_proposed += proposed.len();

        // 2. Verify `[next_id, proposed...]` in ONE batched target forward pass
        let t_ver0 = Instant::now();
        verify_in.clear();
        verify_in.push(next_id);
        verify_in.extend_from_slice(&proposed);
        let vlen = verify_in.len();
        let all_l_slice = &mut all_l[..vlen * target.vocab];
        let base_pos = target_sess.pos;
        target.forward_chunk(&mut target_sess.kv, &verify_in, base_pos, true, all_l_slice);
        let ver_ms = t_ver0.elapsed().as_millis() as u64;

        let mut accepted = 0usize;
        let mut stopped = false;
        if probabilistic {
            let vres = speculative_verify_probabilistic(
                all_l_slice,
                target.vocab,
                &proposed,
                &draft_probs,
                Some(&q_dists[..proposed.len() * target.vocab]),
                &reply_ids,
                sample,
                step_counter,
                &mut p_buf,
                &mut res_buf,
            );
            for &cand in &proposed[..vres.accepted] {
                if target.stop_ids.contains(&cand) {
                    hit_stop = true;
                    stopped = true;
                    break;
                }
                accepted += 1;
                spec_accepted += 1;
                step_counter += 1;
                if !emit_tok(
                    cand,
                    &mut out_text,
                    &mut pending_utf8,
                    &mut reply_ids,
                    &mut gen_tokens,
                    &mut hit_stop,
                    &mut cancelled,
                    &mut on_piece,
                ) || gen_tokens >= max_tokens
                {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                pending_next_tok = vres.bonus_token;
            }
        } else {
            for (i, &cand) in proposed.iter().enumerate() {
                let row = &all_l_slice[i * target.vocab..(i + 1) * target.vocab];
                let target_tok = sample_next(row, &reply_ids, sample, step_counter);
                if target_tok == cand {
                    if target.stop_ids.contains(&target_tok) {
                        hit_stop = true;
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
                        &mut hit_stop,
                        &mut cancelled,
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
        }
        global_telemetry().record_speculative_round(
            proposed.len() as u32,
            proposed.len() as u64,
            accepted as u64,
            prop_ms,
            ver_ms,
        );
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
    let finish_reason = if cancelled {
        "cancelled"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    };
    global_telemetry().record_request(
        pf_ids.len() as u64,
        0,
        gen_tokens as u64,
        prefill_ms.round().max(0.0) as u64,
        decode_ms.round().max(0.0) as u64,
        spec_proposed > 0,
        finish_reason,
    );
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

/// Lossless Block-Diffusion Speculative Decoding with a `DFlash` / `DFlash-2` Drafter:
/// 1. Prefills `target` while tapping `dflash.target_layers` and injects into DFlash's 2304-cell sliding KV ring.
/// 2. Each step, DFlash runs ONE parallel non-causal block-diffusion pass (with optional DFlash-2 2-stage conv
///    and bilinear top-K selector lattice) to propose up to `block_size - 1` tokens with calibrated probabilities!
/// 3. Target verifies `[anchor_tok, d_0..d_{k-1}]` in ONE Zero-Sync GPU-Resident `forward_chunk_with_taps` call,
///    using exact greedy verification (`temp <= 0`) OR exact Leviathan-Kalmanovitch temperature rejection sampling
///    (`temp > 0`), injecting the `1 + accepted` committed taps and reporting round telemetry!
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
    {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }

    let t_pf0 = Instant::now();
    target_sess.reset();
    df_sess.reset();
    // Target context is NOT capped by `df_sess.kv.ctx` because DFlash uses the 2304-cell sliding KV ring!
    let max_pos = target.ctx;
    if max_pos < dflash.block_size + 2 || prompt_ids.is_empty() || max_tokens == 0 {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }
    let pf_ids = if prompt_ids.len() + dflash.block_size >= max_pos {
        &prompt_ids[prompt_ids.len() - (max_pos - dflash.block_size - 1)..]
    } else {
        prompt_ids
    };

    struct TelemetryReqGuard;
    impl Drop for TelemetryReqGuard {
        fn drop(&mut self) {
            global_telemetry().request_finished();
        }
    }
    global_telemetry().request_started();
    let _tel_guard = TelemetryReqGuard;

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
        target_sess.pos = off;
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
    let mut hit_stop = false;
    let mut cancelled = false;
    let k_max = dflash.block_size.saturating_sub(1).max(1);
    let max_vlen = 1 + k_max;
    let probabilistic = sample.temperature.is_finite() && sample.temperature > 0.0;
    let has_selector = dflash.sel_rank > 0
        && dflash.selector_predecessor.is_some()
        && dflash.selector_successor.is_some()
        && dflash.selector_hidden.is_some();

    let mut all_l = vec![0.0f32; max_vlen * target.vocab];
    let mut tap_verify = vec![0.0f32; max_vlen * tap_stride];
    let mut proposed = Vec::<usize>::with_capacity(k_max);
    let mut draft_probs = Vec::<f32>::with_capacity(k_max);
    let mut verify_in = Vec::<usize>::with_capacity(max_vlen);
    let mut p_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut res_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut q_dists = if probabilistic && !has_selector {
        vec![0.0f32; k_max * target.vocab]
    } else {
        Vec::new()
    };
    let mut pending_next_tok: Option<usize> = None;
    let max_stop_len = sample.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);

    let emit_tok = |tid: usize,
                    out_text: &mut String,
                    pending_utf8: &mut Vec<u8>,
                    reply_ids: &mut Vec<usize>,
                    gen_tokens: &mut usize,
                    hit_stop: &mut bool,
                    cancelled: &mut bool,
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
                    *hit_stop = true;
                    return false;
                }
            }
            if !on_piece(&piece) {
                *cancelled = true;
                return false;
            }
        }
        true
    };

    while gen_tokens < max_tokens && target_sess.pos + 1 < max_pos {
        let next_id = if let Some(tok) = pending_next_tok.take() {
            step_counter += 1;
            tok
        } else {
            let tid = sample_next(&target_logits, &reply_ids, sample, step_counter);
            step_counter += 1;
            tid
        };
        if target.stop_ids.contains(&next_id) {
            hit_stop = true;
            break;
        }
        if !emit_tok(
            next_id,
            &mut out_text,
            &mut pending_utf8,
            &mut reply_ids,
            &mut gen_tokens,
            &mut hit_stop,
            &mut cancelled,
            &mut on_piece,
        ) {
            break;
        }
        if gen_tokens >= max_tokens || target_sess.pos + 2 >= max_pos {
            break;
        }

        let t_prop0 = Instant::now();
        let base_pos = target_sess.pos;
        let rem = (max_tokens - gen_tokens).min(max_pos.saturating_sub(base_pos + 2));
        let k_cur = k_max.min(rem);
        let q_slice_opt = if !q_dists.is_empty() {
            Some(&mut q_dists[..k_cur * target.vocab])
        } else {
            None
        };
        dflash.propose_block_with_probs(
            target,
            df_sess,
            next_id,
            base_pos,
            k_cur,
            &reply_ids,
            sample,
            step_counter,
            &mut proposed,
            &mut draft_probs,
            q_slice_opt,
        );
        let prop_ms = t_prop0.elapsed().as_millis() as u64;
        spec_proposed += proposed.len();

        let t_ver0 = Instant::now();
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
        let ver_ms = t_ver0.elapsed().as_millis() as u64;

        let mut accepted = 0usize;
        let mut stopped = false;
        if probabilistic {
            let qd_ref = if !q_dists.is_empty() {
                Some(&q_dists[..proposed.len() * target.vocab])
            } else {
                None
            };
            let vres = speculative_verify_probabilistic(
                &all_l[..vlen * target.vocab],
                target.vocab,
                &proposed,
                &draft_probs,
                qd_ref,
                &reply_ids,
                sample,
                step_counter,
                &mut p_buf,
                &mut res_buf,
            );
            for &cand in &proposed[..vres.accepted] {
                if target.stop_ids.contains(&cand) {
                    hit_stop = true;
                    stopped = true;
                    break;
                }
                accepted += 1;
                spec_accepted += 1;
                step_counter += 1;
                if !emit_tok(
                    cand,
                    &mut out_text,
                    &mut pending_utf8,
                    &mut reply_ids,
                    &mut gen_tokens,
                    &mut hit_stop,
                    &mut cancelled,
                    &mut on_piece,
                ) || gen_tokens >= max_tokens
                {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                pending_next_tok = vres.bonus_token;
            }
        } else {
            for (i, &cand) in proposed.iter().enumerate() {
                let row = &all_l[i * target.vocab..(i + 1) * target.vocab];
                let target_tok = sample_next(row, &reply_ids, sample, step_counter);
                if target_tok == cand {
                    if target.stop_ids.contains(&target_tok) {
                        hit_stop = true;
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
                        &mut hit_stop,
                        &mut cancelled,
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
        }
        global_telemetry().record_speculative_round(
            proposed.len() as u32,
            proposed.len() as u64,
            accepted as u64,
            prop_ms,
            ver_ms,
        );

        let committed = 1 + accepted;
        dflash.inject_kv(df_sess, &tap_verify[..committed * tap_stride], base_pos, committed);
        target_sess.pos = base_pos + committed;
        if target_sess.gpu_kv.is_some() && target_sess.gpu_kv_synced_pos > 0 {
            target_sess.gpu_kv_synced_pos = target_sess.gpu_kv_synced_pos.min(target_sess.pos);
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
    let finish_reason = if cancelled {
        "cancelled"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    };
    global_telemetry().record_request(
        pf_ids.len() as u64,
        0,
        gen_tokens as u64,
        prefill_ms.round().max(0.0) as u64,
        decode_ms.round().max(0.0) as u64,
        spec_proposed > 0,
        finish_reason,
    );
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

/// Lossless Speculative Decoding with a Gemma-4 `nextn` Multi-Token Prediction (`MtpDrafter`),
/// supporting both exact greedy verification (`temp <= 0`) and exact Leviathan-Kalmanovitch
/// probabilistic temperature rejection sampling (`temp > 0`).
#[allow(clippy::too_many_arguments)]
pub fn generate_with_mtp_draft(
    target: &NativeModel,
    target_sess: &mut NativeSession,
    mtp: &MtpDrafter,
    prompt_ids: &[usize],
    max_tokens: usize,
    draft_k: usize,
    sample: &SampleParams,
    mut on_piece: impl FnMut(&str) -> bool,
) -> (String, NativeStats) {
    if target.vocab == 0
        || target.dim != mtp.target_dim
        || target.layers == 0
        || !target.supports_standalone_spec_draft()
        || !target_sess.loras.is_empty()
    {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }

    let t_pf0 = Instant::now();
    target_sess.reset();
    let max_pos = target.ctx;
    let k_step = draft_k.clamp(1, 8);
    if max_pos < k_step + 2 || prompt_ids.is_empty() || max_tokens == 0 {
        let (txt, _, st) = target.generate_with_session(target_sess, prompt_ids, max_tokens, sample, on_piece);
        return (txt, st);
    }
    let pf_ids = if prompt_ids.len() + k_step >= max_pos {
        &prompt_ids[prompt_ids.len() - (max_pos - k_step - 1)..]
    } else {
        prompt_ids
    };

    struct TelemetryReqGuard;
    impl Drop for TelemetryReqGuard {
        fn drop(&mut self) {
            global_telemetry().request_finished();
        }
    }
    global_telemetry().request_started();
    let _tel_guard = TelemetryReqGuard;

    let tap_layers = [target.layers - 1];
    let mut target_logits = vec![0.0f32; target.vocab];
    let pf_chunk = 64usize;
    let mut tap_pf = vec![0.0f32; pf_ids.len().min(pf_chunk) * target.dim];
    let mut last_hidden = vec![0.0f32; target.dim];
    let mut off = 0usize;
    while off < pf_ids.len() {
        let c = (pf_ids.len() - off).min(pf_chunk);
        target.forward_chunk_with_taps(
            target_sess,
            &pf_ids[off..off + c],
            off,
            false,
            &tap_layers,
            &mut tap_pf[..c * target.dim],
            &mut target_logits,
        );
        last_hidden.copy_from_slice(&tap_pf[(c - 1) * target.dim..c * target.dim]);
        off += c;
        target_sess.pos = off;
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
    let mut hit_stop = false;
    let mut cancelled = false;
    let probabilistic = sample.temperature.is_finite() && sample.temperature > 0.0;

    let max_vlen = 1 + k_step;
    let mut all_l = vec![0.0f32; max_vlen * target.vocab];
    let mut tap_verify = vec![0.0f32; max_vlen * target.dim];
    let mut mtp_scratch = MtpScratch::new(mtp);
    let mut proposed = Vec::<usize>::with_capacity(k_step);
    let mut draft_probs = Vec::<f32>::with_capacity(k_step);
    let mut verify_in = Vec::<usize>::with_capacity(max_vlen);
    let mut p_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut res_buf = if probabilistic { vec![0.0f32; target.vocab] } else { Vec::new() };
    let mut q_dists = if probabilistic {
        vec![0.0f32; k_step * target.vocab]
    } else {
        Vec::new()
    };
    let mut pending_next_tok: Option<usize> = None;
    let max_stop_len = sample.stop_strings.iter().map(|s| s.len()).max().unwrap_or(0);

    let emit_tok = |tid: usize,
                    out_text: &mut String,
                    pending_utf8: &mut Vec<u8>,
                    reply_ids: &mut Vec<usize>,
                    gen_tokens: &mut usize,
                    hit_stop: &mut bool,
                    cancelled: &mut bool,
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
                    *hit_stop = true;
                    return false;
                }
            }
            if !on_piece(&piece) {
                *cancelled = true;
                return false;
            }
        }
        true
    };

    while gen_tokens < max_tokens && target_sess.pos + 1 < max_pos {
        let next_id = if let Some(tok) = pending_next_tok.take() {
            step_counter += 1;
            tok
        } else {
            let tid = sample_next(&target_logits, &reply_ids, sample, step_counter);
            step_counter += 1;
            tid
        };
        if target.stop_ids.contains(&next_id) {
            hit_stop = true;
            break;
        }
        if !emit_tok(
            next_id,
            &mut out_text,
            &mut pending_utf8,
            &mut reply_ids,
            &mut gen_tokens,
            &mut hit_stop,
            &mut cancelled,
            &mut on_piece,
        ) {
            break;
        }
        if gen_tokens >= max_tokens || target_sess.pos + 2 >= max_pos {
            break;
        }

        let t_prop0 = Instant::now();
        let base_pos = target_sess.pos;
        let rem = (max_tokens - gen_tokens).min(max_pos.saturating_sub(base_pos + 2));
        let k_cur = k_step.min(rem);
        let q_opt = if probabilistic {
            Some(&mut q_dists[..k_cur * target.vocab])
        } else {
            None
        };
        mtp.propose_tokens_with_probs(
            target,
            next_id,
            &last_hidden,
            k_cur,
            &reply_ids,
            sample,
            step_counter,
            &mut mtp_scratch,
            &mut proposed,
            &mut draft_probs,
            q_opt,
        );
        let prop_ms = t_prop0.elapsed().as_millis() as u64;
        spec_proposed += proposed.len();

        let t_ver0 = Instant::now();
        verify_in.clear();
        verify_in.push(next_id);
        verify_in.extend_from_slice(&proposed);
        let vlen = verify_in.len();
        target.forward_chunk_with_taps(
            target_sess,
            &verify_in,
            base_pos,
            true,
            &tap_layers,
            &mut tap_verify[..vlen * target.dim],
            &mut all_l[..vlen * target.vocab],
        );
        let ver_ms = t_ver0.elapsed().as_millis() as u64;

        let mut accepted = 0usize;
        let mut stopped = false;
        if probabilistic {
            let vres = speculative_verify_probabilistic(
                &all_l[..vlen * target.vocab],
                target.vocab,
                &proposed,
                &draft_probs,
                Some(&q_dists[..proposed.len() * target.vocab]),
                &reply_ids,
                sample,
                step_counter,
                &mut p_buf,
                &mut res_buf,
            );
            for &cand in &proposed[..vres.accepted] {
                if target.stop_ids.contains(&cand) {
                    hit_stop = true;
                    stopped = true;
                    break;
                }
                accepted += 1;
                spec_accepted += 1;
                step_counter += 1;
                if !emit_tok(
                    cand,
                    &mut out_text,
                    &mut pending_utf8,
                    &mut reply_ids,
                    &mut gen_tokens,
                    &mut hit_stop,
                    &mut cancelled,
                    &mut on_piece,
                ) || gen_tokens >= max_tokens
                {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                pending_next_tok = vres.bonus_token;
            }
        } else {
            for (i, &cand) in proposed.iter().enumerate() {
                let row = &all_l[i * target.vocab..(i + 1) * target.vocab];
                let target_tok = sample_next(row, &reply_ids, sample, step_counter);
                if target_tok == cand {
                    if target.stop_ids.contains(&target_tok) {
                        hit_stop = true;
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
                        &mut hit_stop,
                        &mut cancelled,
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
        }
        global_telemetry().record_speculative_round(
            proposed.len() as u32,
            proposed.len() as u64,
            accepted as u64,
            prop_ms,
            ver_ms,
        );

        let committed = 1 + accepted;
        last_hidden.copy_from_slice(&tap_verify[accepted * target.dim..(accepted + 1) * target.dim]);
        target_sess.pos = base_pos + committed;
        if target_sess.gpu_kv.is_some() && target_sess.gpu_kv_synced_pos > 0 {
            target_sess.gpu_kv_synced_pos = target_sess.gpu_kv_synced_pos.min(target_sess.pos);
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
    let finish_reason = if cancelled {
        "cancelled"
    } else if hit_stop {
        "stop"
    } else {
        "length"
    };
    global_telemetry().record_request(
        pf_ids.len() as u64,
        0,
        gen_tokens as u64,
        prefill_ms.round().max(0.0) as u64,
        decode_ms.round().max(0.0) as u64,
        spec_proposed > 0,
        finish_reason,
    );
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

    #[test]
    fn dflash2_conv_2stage_exact_causal_and_zero_cross_block_leakage() {
        let seq_len = 4;
        let dim = 4;
        let conv_k = 3;
        let group_size = 2; // n_groups = 2
        let n_groups = dim / group_size;

        // Static conv_base: [dim, conv_k, 2] => idx = (side * conv_k + k) * dim + c
        let mut conv_base = vec![0.0f32; 2 * conv_k * dim];
        // Side 0: identity + 0.5 * lag1 on all channels
        for c in 0..dim {
            conv_base[(0 * conv_k + 2) * dim + c] = 1.0; // lag 0 (k = conv_k - 1)
            conv_base[(0 * conv_k + 1) * dim + c] = 0.5; // lag 1
            conv_base[(0 * conv_k + 0) * dim + c] = 0.25; // lag 2
            // Side 1: 0.75 * lag0 + 0.25 * lag1
            conv_base[(1 * conv_k + 2) * dim + c] = 0.75;
            conv_base[(1 * conv_k + 1) * dim + c] = 0.25;
            conv_base[(1 * conv_k + 0) * dim + c] = 0.0;
        }
        // Dynamic conv_proj_out: [n_groups, conv_k, 2, seq_len]
        let tok_stride = 2 * conv_k * n_groups;
        let mut conv_proj = vec![0.0f32; seq_len * tok_stride];
        for t in 0..seq_len {
            for side in 0..2 {
                for k in 0..conv_k {
                    for g in 0..n_groups {
                        conv_proj[t * tok_stride + (side * conv_k + k) * n_groups + g] =
                            0.1 * ((t + 1) as f32) * ((g + 1) as f32) * if k == conv_k - 1 { 1.0 } else { -0.5 };
                    }
                }
            }
        }

        let input: Vec<f32> = (0..seq_len * dim).map(|i| (i as f32 + 1.0) * 0.5).collect();
        let mut cur = input.clone();
        // Pre-poison scratch with NaNs/huge values to prove zero leakage from scratch
        let mut scratch = vec![1e9f32; seq_len * dim];
        apply_dflash2_conv_2stage(
            &mut cur,
            &mut scratch,
            seq_len,
            dim,
            conv_k,
            group_size,
            &conv_base,
            &conv_proj,
        );

        // Reference 2-stage causal convolution with zero left-padding
        let mut ref_stage0 = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            for c in 0..dim {
                let g = c / group_size;
                let mut acc = 0.0f32;
                for k in 0..conv_k {
                    let lag = (conv_k - 1) - k;
                    if t >= lag {
                        let w = conv_base[k * dim + c]
                            + conv_proj[t * tok_stride + k * n_groups + g];
                        acc += w * input[(t - lag) * dim + c];
                    }
                }
                ref_stage0[t * dim + c] = acc;
            }
        }
        let mut ref_stage1 = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            for c in 0..dim {
                let g = c / group_size;
                let mut acc = 0.0f32;
                for k in 0..conv_k {
                    let lag = (conv_k - 1) - k;
                    if t >= lag {
                        let w = conv_base[(conv_k + k) * dim + c]
                            + conv_proj[t * tok_stride + (conv_k + k) * n_groups + g];
                        acc += w * ref_stage0[(t - lag) * dim + c];
                    }
                }
                ref_stage1[t * dim + c] = acc;
            }
        }

        for i in 0..seq_len * dim {
            assert!(
                (cur[i] - ref_stage1[i]).abs() < 1e-5,
                "idx {i}: got {} expected {}",
                cur[i],
                ref_stage1[i]
            );
        }

        // Strict causality / zero cross-block leakage check: changing t=3 MUST NOT alter t=0..2!
        let mut input_perturbed = input.clone();
        for c in 0..dim {
            input_perturbed[3 * dim + c] += 999.0;
        }
        let mut cur2 = input_perturbed;
        let mut scratch2 = vec![-1e9f32; seq_len * dim];
        apply_dflash2_conv_2stage(
            &mut cur2,
            &mut scratch2,
            seq_len,
            dim,
            conv_k,
            group_size,
            &conv_base,
            &conv_proj,
        );
        for t in 0..3 {
            for c in 0..dim {
                assert_eq!(
                    cur[t * dim + c],
                    cur2[t * dim + c],
                    "Future token leaked into causal position t={t}!"
                );
            }
        }
        // And t=0 depends strictly on input[0] with zero left-padding:
        // zeroing input[0] forces output[0] == 0 regardless of t=1..3!
        let mut input_zero0 = input.clone();
        for c in 0..dim {
            input_zero0[c] = 0.0;
        }
        let mut cur3 = input_zero0;
        apply_dflash2_conv_2stage(
            &mut cur3,
            &mut scratch2,
            seq_len,
            dim,
            conv_k,
            group_size,
            &conv_base,
            &conv_proj,
        );
        for c in 0..dim {
            assert_eq!(cur3[c], 0.0, "Zero left-padding violated at t=0, c={c}");
        }
    }

    #[test]
    fn dflash2_selector_lattice_bilinear_chain_and_calibrated_probs() {
        let vocab = 6;
        let dim = 2;
        let rank = 2;
        let n_slots = 2; // b = 1, 2
        let top_k = 4;
        let anchor_tok = 0usize;

        // Unary logits slightly favor token 1 at slot 0 and token 2 at slot 1
        let base_logits = vec![
            // slot 0 (b=1): top-4 are 1(1.2), 3(1.0), 2(0.5), 0(0.1)
            0.1, 1.2, 0.5, 1.0, -2.0, -3.0,
            // slot 1 (b=2): top-4 are 2(1.1), 4(0.9), 1(0.4), 0(0.0)
            0.0, 0.4, 1.1, -1.0, 0.9, -2.0,
        ];
        // Hidden states h_1 = [1, 0], h_2 = [0, 1]; W_sel_hid = identity => g_1 = [1, 0], g_2 = [0, 1]
        let hidden_states = vec![1.0, 0.0, 0.0, 1.0];
        let sel_hidden = vec![1.0, 0.0, 0.0, 1.0];

        // Predecessor embeddings P[v, r]
        let mut sel_pred = vec![0.0f32; vocab * rank];
        sel_pred[0 * rank + 0] = 2.0; // P_0 = [2, 0] -> P_0 * g_1 = [2, 0]
        sel_pred[3 * rank + 1] = 2.5; // P_3 = [0, 2.5] -> P_3 * g_2 = [0, 2.5]

        // Successor embeddings S[v, r]: strongly prefer transition 0 -> 3 at slot 0 and 3 -> 4 at slot 1!
        let mut sel_succ = vec![0.0f32; vocab * rank];
        sel_succ[3 * rank + 0] = 1.5; // bilin(0 -> 3) = 1.5 * 2.0 = 3.0 -> score = 1.0 + 3.0 = 4.0 > 1.2!
        sel_succ[4 * rank + 1] = 1.2; // bilin(3 -> 4) = 1.2 * 2.5 = 3.0 -> score = 0.9 + 3.0 = 3.9 > 1.1!

        let mut scratch = DFlash2SelectorScratch::new(n_slots, top_k, rank);
        let mut out_toks = Vec::with_capacity(n_slots);
        let mut out_probs = Vec::with_capacity(n_slots);

        // 1. Greedy chain selection (temp <= 0)
        run_dflash2_selector_lattice(
            &base_logits,
            &hidden_states,
            anchor_tok,
            n_slots,
            vocab,
            dim,
            rank,
            top_k,
            &sel_pred,
            &sel_succ,
            &sel_hidden,
            0.0,
            false,
            0.0,
            42,
            0,
            &mut scratch,
            &mut out_toks,
            &mut out_probs,
        );
        assert_eq!(out_toks, vec![3, 4], "Bilinear lattice must select chain 0 -> 3 -> 4");
        // Verify exact calibrated softmax probability at slot 0 over top-4 scores [1.2, 4.0, 0.5, 0.1]
        let s0 = [1.2f32, 4.0, 0.5, 0.1];
        let m0 = 4.0f32;
        let z0: f32 = s0.iter().map(|&x| (x - m0).exp()).sum();
        let exp_p0 = 1.0 / z0;
        assert!(
            (out_probs[0] - exp_p0).abs() < 1e-5,
            "slot 0 prob {} != expected {}",
            out_probs[0],
            exp_p0
        );
        assert!(out_probs[1] > 0.85 && out_probs[1] <= 1.0);

        // 2. Softcap-after-correction compresses huge score (4.0 -> tanh(4/2)*2 = 1.928), lowering peak prob
        let mut toks_cap = Vec::new();
        let mut probs_cap = Vec::new();
        run_dflash2_selector_lattice(
            &base_logits,
            &hidden_states,
            anchor_tok,
            n_slots,
            vocab,
            dim,
            rank,
            top_k,
            &sel_pred,
            &sel_succ,
            &sel_hidden,
            2.0,
            true,
            0.0,
            42,
            0,
            &mut scratch,
            &mut toks_cap,
            &mut probs_cap,
        );
        assert_eq!(toks_cap, vec![3, 4]);
        assert!(probs_cap[0] < out_probs[0], "Softcap after correction must damp score peak");

        // 3. Temperature > 0 stochastic sampling is deterministic and yields valid calibrated probs
        let mut toks_t1 = Vec::new();
        let mut probs_t1 = Vec::new();
        let mut toks_t2 = Vec::new();
        let mut probs_t2 = Vec::new();
        run_dflash2_selector_lattice(
            &base_logits,
            &hidden_states,
            anchor_tok,
            n_slots,
            vocab,
            dim,
            rank,
            top_k,
            &sel_pred,
            &sel_succ,
            &sel_hidden,
            0.0,
            false,
            0.8,
            777,
            11,
            &mut scratch,
            &mut toks_t1,
            &mut probs_t1,
        );
        run_dflash2_selector_lattice(
            &base_logits,
            &hidden_states,
            anchor_tok,
            n_slots,
            vocab,
            dim,
            rank,
            top_k,
            &sel_pred,
            &sel_succ,
            &sel_hidden,
            0.0,
            false,
            0.8,
            777,
            11,
            &mut scratch,
            &mut toks_t2,
            &mut probs_t2,
        );
        assert_eq!(toks_t1, toks_t2);
        assert_eq!(probs_t1, probs_t2);
        assert!(probs_t1.iter().all(|&p| p > 0.0 && p <= 1.0));
    }

    #[test]
    fn dflash2_sliding_kv_ring_evicts_past_2304_to_2048() {
        let mut sess = DFlashSession {
            pos: 0,
            kv_origin: 0,
            kv_len: 0,
            ring_max: DFLASH_KV_RING_MAX,
            ring_keep: DFLASH_KV_RING_KEEP,
            kv: KvCache::new(KvQuant::F32, 1, DFLASH_KV_RING_MAX + 16, 1, 4),
            inp_g: Vec::new(),
            fc_in: Vec::new(),
            inp_l: Vec::new(),
            norm_b: Vec::new(),
            q_b: Vec::new(),
            k_b: Vec::new(),
            v_b: Vec::new(),
            attn_b: Vec::new(),
            proj_b: Vec::new(),
            g_b: Vec::new(),
            u_b: Vec::new(),
            head_in: Vec::new(),
            logits_b: Vec::new(),
            conv_scratch: Vec::new(),
            conv_proj_b: Vec::new(),
            sel_scratch: DFlash2SelectorScratch::new(1, 1, 1),
            sel_pred_row: Vec::new(),
            sel_succ_rows: Vec::new(),
            hist_buf: Vec::new(),
            prob_buf: Vec::new(),
            prob_res_buf: Vec::new(),
            probs_discard: Vec::new(),
        };

        // Fill 2305 logical positions (triggering 2304 -> 2048 eviction on position 2304!)
        for pos in 0..2305usize {
            let slot = pos - sess.kv_origin;
            let k = [pos as f32, 1.0, 2.0, 3.0];
            let v = [pos as f32 * 2.0, 0.0, 0.0, 0.0];
            sess.kv.store(0, slot, &k, &v);
            sess.kv_len = slot + 1;
            sess.pos = pos + 1;
            sess.compact_ring_if_needed();
        }
        assert_eq!(sess.pos, 2305);
        assert_eq!(sess.kv_len, DFLASH_KV_RING_KEEP, "Ring must shrink to 2048 kept cells");
        assert_eq!(sess.kv_origin, 2305 - DFLASH_KV_RING_KEEP, "Origin must advance to draft_pos - 2048");

        // Verify cell 0 now holds logical pos 257 and cell 2047 holds logical pos 2304!
        let mut ko = [0.0f32; 4];
        let mut vo = [0.0f32; 4];
        sess.kv.load_f32(0, 0, &mut ko, &mut vo);
        assert_eq!(ko[0], 257.0);
        assert_eq!(vo[0], 514.0);
        sess.kv.load_f32(0, DFLASH_KV_RING_KEEP - 1, &mut ko, &mut vo);
        assert_eq!(ko[0], 2304.0);
        assert_eq!(vo[0], 4608.0);
    }

    #[test]
    fn dspark_markov_head_rnn_bias_and_confidence_early_halt() {
        let rank = 2;
        let dim = 2;
        let vocab = 5;
        let block_len = 5; // 4 draft positions (i = 1..5)

        let mut head = DSparkMarkovHead::new(rank, dim, vocab, vocab);
        // W1[tok, :] = token embedding
        let mut w1 = vec![0.0f32; vocab * rank];
        w1[0 * rank + 0] = 1.0; // anchor 0 -> [1, 0]
        w1[2 * rank + 1] = 1.0; // tok 2 -> [0, 1]
        w1[3 * rank + 0] = -1.0; // tok 3 -> [-1, 0]
        head.markov_w1 = Some(w1);

        // joint_proj_w [3*R, D + 2*R] = [6, 6]
        // Row 0..2 (z_g), Row 2..4 (z_c), Row 4..6 (z_m)
        let in_dim = dim + 2 * rank;
        let mut jw = vec![0.0f32; 3 * rank * in_dim];
        // z_g = 0 (g = 0.5), z_c = e_prev, z_m = 2.0 * e_prev + 0.5 * s_{i-1}
        jw[(rank + 0) * in_dim + dim + 0] = 1.0;
        jw[(rank + 1) * in_dim + dim + 1] = 1.0;
        jw[(2 * rank + 0) * in_dim + dim + 0] = 2.0;
        jw[(2 * rank + 1) * in_dim + dim + 1] = 2.0;
        jw[(2 * rank + 0) * in_dim + dim + rank + 0] = 0.5;
        jw[(2 * rank + 1) * in_dim + dim + rank + 1] = 0.5;
        head.joint_proj_w = Some(jw);
        head.joint_proj_b = Some(vec![0.0; 3 * rank]);

        // W2[v, :] strongly boosts tok 2 when m[0] > 0, tok 3 when m[1] > 0, tok 4 when m[0] < 0
        let mut w2 = vec![0.0f32; vocab * rank];
        w2[2 * rank + 0] = 4.0;
        w2[3 * rank + 1] = 4.0;
        w2[4 * rank + 0] = -4.0;
        head.markov_w2 = Some(w2);
        head.markov_b2 = Some(vec![0.0, 0.1, 0.0, 0.0, 0.0]);

        // Confidence head over [h_i ; m_i]: positive on h[0], negative on h[1]
        // Slot 1,2 have h=[2, 0] (high conf ~0.95); slot 3 has h=[0, 5] (low conf ~0.007) -> early halt!
        head.conf_w = Some(vec![1.5, -1.5, 0.0, 0.0]);
        head.conf_b = 0.0;

        // Flat unary logits (all 0.0) so Markov/RNN head completely determines chain 0 -> 2 -> 3 -> 4
        let base_logits = vec![0.0f32; block_len * vocab];
        let h_block = vec![
            0.0, 0.0, // slot 0 (anchor)
            2.0, 0.0, // i=1: high confidence
            2.0, 0.0, // i=2: high confidence
            0.0, 5.0, // i=3: confidence drops sharply -> halt!
            2.0, 0.0, // i=4: never reached
        ];

        let mut out_toks = Vec::with_capacity(4);
        let mut out_probs = Vec::with_capacity(4);
        head.chain_block(
            &base_logits,
            &h_block,
            0,
            block_len,
            vocab,
            0.5, // conf_threshold
            0.0, // greedy
            &mut out_toks,
            &mut out_probs,
        );
        assert_eq!(out_toks, vec![2, 3], "Markov/RNN chain must emit [2, 3] and halt early at i=3");
        assert_eq!(out_probs.len(), 2);
        assert!(out_probs.iter().all(|&p| p > 0.5 && p <= 1.0));

        // With conf_threshold = 0.0 (disabled), full 4-token chain completes!
        head.chain_block(
            &base_logits,
            &h_block,
            0,
            block_len,
            vocab,
            0.0,
            0.0,
            &mut out_toks,
            &mut out_probs,
        );
        assert_eq!(out_toks.len(), 4);
        assert_eq!(out_toks[0], 2);
        assert_eq!(out_toks[1], 3);
        assert_eq!(out_toks[2], 4);
    }

    #[test]
    fn da2_and_da_renewal_width_controllers() {
        // 1. Da2WidthController snaps strictly to {7, 15} (clamped to max_w)
        let da2 = Da2WidthController::new();
        // Low confidence: drops below 0.25 after 3 tokens (0.7^3 = 0.343, 0.7^4 = 0.2401 < 0.25) -> keep=3 <= 7 -> 7
        let low_p = [0.7f32; 15];
        assert_eq!(da2.choose_width(&low_p, 15), 7);
        // Boundary: keep == 7 -> still 7
        let mut b7 = [0.95f32; 15];
        b7[7] = 0.01;
        assert_eq!(da2.choose_width(&b7, 15), 7);
        // High confidence: 0.95^8 = 0.663 >= 0.25 -> keep >= 8 -> snaps to 15!
        let high_p = [0.95f32; 15];
        assert_eq!(da2.choose_width(&high_p, 15), 15);
        // Clamped to max_w
        assert_eq!(da2.choose_width(&high_p, 12), 12);
        assert_eq!(da2.choose_width(&low_p, 5), 5);

        // 2. DaRenewalController EMA cost tracking & cost-optimal width selection
        let mut da = DaRenewalController::new();
        // First observation initializes exact cost; second applies 0.92 * old + 0.08 * new
        da.observe_cost(4, 10.0);
        assert!((da.cost_ms(4) - 10.0).abs() < 1e-5);
        da.observe_cost(4, 20.0);
        let expected_ema = 0.92 * 10.0 + 0.08 * 20.0;
        assert!((da.cost_ms(4) - expected_ema).abs() < 1e-4);

        // Configure synthetic latency curve: width 1..=8 costs 10ms, width 9..=16 costs 25ms (cliff!)
        let mut da_opt = DaRenewalController::new();
        for w in 1..=8 {
            da_opt.observe_cost(w, 10.0 + 0.1 * w as f32);
        }
        for w in 9..=16 {
            da_opt.observe_cost(w, 25.0 + 0.5 * w as f32);
        }
        let conf = [0.9f32; 16];
        // At w=8: expected_toks = 1 + sum_{b=1..8} 0.9^b = 6.126 / 10.8 = 0.567 tok/ms
        // At w=9: expected_toks = 6.513 / 29.5 = 0.221 tok/ms -> MUST pick w=8!
        let w_best = da_opt.choose_width(&conf, 16);
        assert_eq!(w_best, 8, "Renewal controller must stop before latency cliff at w=8");

        // Switch cost hysteresis: with huge switch_ms, keeps last_width=8 even when w=7 is marginally cheaper
        da_opt.observe_switch(50.0);
        let conf_drop = [0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.05];
        assert_eq!(
            da_opt.choose_width(&conf_drop, 8),
            8,
            "High switch_ms must prevent thrashing away from last_width"
        );
    }

    #[test]
    fn speculative_verify_probabilistic_exact_distribution_and_residual() {
        let vocab = 5;
        let target_logits = vec![1.4f32, 0.8, 0.1, -0.5, -1.2];
        let draft_logits = vec![0.2f32, 1.6, 0.5, 0.3, -0.8];
        let params = SampleParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 2026_1222,
            stop_strings: vec![],
        };

        let mut p_true = vec![0.0f32; vocab];
        let mut q_true = vec![0.0f32; vocab];
        let mut tmp = vec![0.0f32; vocab];
        softmax_filtered_into(&target_logits, &[], &params, &mut p_true, &mut tmp);
        softmax_filtered_into(&draft_logits, &[], &params, &mut q_true, &mut tmp);

        let theoretical_accept: f32 = p_true
            .iter()
            .zip(q_true.iter())
            .map(|(&p, &q)| p.min(q))
            .sum();

        let trials = 25_000usize;
        let mut counts = vec![0usize; vocab];
        let mut accepted_cnt = 0usize;
        let mut p_buf = vec![0.0f32; vocab];
        let mut res_buf = vec![0.0f32; vocab];

        for t in 0..trials {
            // Sample draft token d ~ q_true using independent RNG stream
            let u_d = philox_u01(params.seed ^ 0xA5A5_5A5A_1234_5678, t as u64);
            let d_tok = sample_from_probs(&q_true, u_d);
            let vres = speculative_verify_probabilistic(
                &target_logits,
                vocab,
                &[d_tok],
                &[q_true[d_tok]],
                Some(&q_true),
                &[],
                &params,
                (t as u64) * 4,
                &mut p_buf,
                &mut res_buf,
            );
            let emitted = if vres.accepted == 1 {
                accepted_cnt += 1;
                d_tok
            } else {
                vres.bonus_token.expect("rejection must emit residual bonus token")
            };
            counts[emitted] += 1;
        }

        let emp_accept = accepted_cnt as f32 / trials as f32;
        assert!(
            (emp_accept - theoretical_accept).abs() < 0.015,
            "Acceptance rate {} diverged from theoretical {}",
            emp_accept,
            theoretical_accept
        );
        let mut l1_err = 0.0f32;
        for v in 0..vocab {
            let emp_p = counts[v] as f32 / trials as f32;
            l1_err += (emp_p - p_true[v]).abs();
        }
        assert!(
            l1_err < 0.025,
            "Exact Leviathan-Kalmanovitch distribution mismatch: L1={l1_err} (p_true={p_true:?}, counts={counts:?})"
        );

        // Verify scalar-q_b residual mode (when full draft_dists is None) builds valid normalized residual!
        let d_forced = 4usize; // p_true[4] is small (~0.025), force q_b = 0.99 to guarantee rejection
        let mut found_reject = false;
        for step in 0..64u64 {
            let vres = speculative_verify_probabilistic(
                &target_logits,
                vocab,
                &[d_forced],
                &[0.99],
                None,
                &[],
                &params,
                step * 4,
                &mut p_buf,
                &mut res_buf,
            );
            if vres.accepted == 0 {
                found_reject = true;
                assert!(vres.bonus_token.is_some());
                assert_eq!(res_buf[d_forced], 0.0, "max(0, p[d] - q_b) must be 0 when p[d] < q_b");
                let sum_r: f32 = res_buf.iter().sum();
                assert!((sum_r - 1.0).abs() < 1e-5, "Scalar residual must normalize to 1.0, got {sum_r}");
                break;
            }
        }
        assert!(found_reject, "Expected rejection for overconfident q_b=0.99");
    }

    #[test]
    fn solospec_plan_3d_plus_2_mask_top2_fallback_and_rollback() {
        let plan = SoloSpecPlan::default();
        assert_eq!(plan.depth, 4);
        assert_eq!(plan.mask_tok_id, 201_818);
        assert_eq!(plan.verify_rows(), 5);
        assert_eq!(plan.mask_rows(), 9);
        assert_eq!(plan.total_rows(), 14);

        // Verify LoRA split & logical offsets
        for r in 0..14 {
            if r <= 4 {
                assert!(plan.is_verify_row(r));
                assert!(!plan.uses_lora(r), "Verify row {r} must use pure base weights");
                assert_eq!(plan.logical_offset(r), r);
            } else {
                assert!(plan.is_mask_row(r));
                assert!(plan.uses_lora(r), "Mask row {r} must use tail-only LoRA");
                assert_eq!(plan.logical_offset(r), r - 4);
            }
        }

        // Verify 14x14 attention mask (no SWA)
        let mut mask = vec![false; 14 * 14];
        plan.build_attention_mask(0, &mut mask);
        for q in 0..=4 {
            for k in 0..=4 {
                assert_eq!(mask[q * 14 + k], k <= q, "Verify causal mismatch at ({q}, {k})");
            }
            for k in 5..14 {
                assert!(!mask[q * 14 + k], "Verify row {q} MUST be 100% blind to mask row {k}!");
            }
        }
        for q in 5..14 {
            let q_off = q - 4;
            for k in 0..=4 {
                assert_eq!(
                    mask[q * 14 + k],
                    k < q_off,
                    "Mask row {q} (off={q_off}) verify visibility wrong at k={k}"
                );
            }
            for k in 5..14 {
                assert_eq!(
                    mask[q * 14 + k],
                    k <= q,
                    "Mask row {q} causal mask visibility wrong at k={k}"
                );
            }
        }

        // Verify SWA window on logical offsets (window = 3): row 9 (off=5) sees off in {3, 4, 5}, NOT off <= 2!
        assert!(!plan.attention_allowed(9, 2, 3)); // k_off = 2, dist = 3 >= 3 -> blocked
        assert!(plan.attention_allowed(9, 3, 3));  // k_off = 3, dist = 2 < 3 -> allowed
        assert!(plan.attention_allowed(9, 4, 3));  // k_off = 4, dist = 1 < 3 -> allowed
        assert!(!plan.attention_allowed(9, 6, 3)); // k_off = 2, dist = 3 >= 3 -> blocked
        assert!(plan.attention_allowed(9, 7, 3));  // k_off = 3, dist = 2 < 3 -> allowed
        assert!(plan.attention_allowed(9, 9, 3));  // k_off = 5, dist = 0 < 3 -> allowed

        // Test extract_next_proposals with `mask_tok_id` top-2 fallback & exact rollback_pos
        let small_plan = SoloSpecPlan::new(4, 3); // mask_tok_id = 3 in vocab=8
        let vocab = 8;
        let mut all_logits = vec![-5.0f32; small_plan.total_rows() * vocab];
        // For committed = 1 -> reads rows 6, 7, 8, 9
        // Row 6: top-1 is mask_tok_id (3) -> MUST fall back to top-2 (5)!
        all_logits[6 * vocab + 3] = 10.0;
        all_logits[6 * vocab + 5] = 7.0;
        all_logits[6 * vocab + 1] = 2.0;
        // Row 7: normal top-1 = 2
        all_logits[7 * vocab + 2] = 6.0;
        // Row 8: normal top-1 = 7
        all_logits[8 * vocab + 7] = 8.0;
        // Row 9: top-1 is mask_tok_id (3) -> fallback to top-2 = 4
        all_logits[9 * vocab + 3] = 9.0;
        all_logits[9 * vocab + 4] = 3.0;
        // For committed = 5 (all 4 drafts + anchor) -> reads rows 10, 11, 12, 13
        all_logits[10 * vocab + 1] = 5.0;
        all_logits[11 * vocab + 2] = 5.0;
        all_logits[12 * vocab + 6] = 5.0;
        all_logits[13 * vocab + 0] = 5.0;

        let mut drafts = Vec::with_capacity(4);
        let rb1 = small_plan.extract_next_proposals(&all_logits, 100, 1, vocab, &mut drafts);
        assert_eq!(rb1, 101);
        assert_eq!(drafts, vec![5, 2, 7, 4], "Must skip mask_tok_id via top-2 fallback");

        let rb5 = small_plan.extract_next_proposals(&all_logits, 100, 5, vocab, &mut drafts);
        assert_eq!(rb5, 105);
        assert_eq!(drafts, vec![1, 2, 6, 0]);

        // Also test default mask_tok_id = 201818 directly with a 201820-entry row
        let mut big_row_logits = vec![0.0f32; plan.mask_rows() * 201_820];
        let v_big = 201_820;
        big_row_logits[1 * v_big + SOLOSPEC_DEFAULT_MASK_TOK] = 12.0;
        big_row_logits[1 * v_big + 42] = 9.5;
        big_row_logits[2 * v_big + 77] = 8.0;
        big_row_logits[3 * v_big + 88] = 8.0;
        big_row_logits[4 * v_big + 99] = 8.0;
        let rb_big = plan.extract_next_proposals(&big_row_logits, 50, 1, v_big, &mut drafts);
        assert_eq!(rb_big, 51);
        assert_eq!(drafts, vec![42, 77, 88, 99], "Must fall back from 201818 to top-2 (42)");
    }

    #[test]
    fn chained_spec_drafter_ngram_gate_fallthrough_and_telemetry() {
        let pool = NgramModPool::with_config(1 << 12, 3, 2, 16);
        let mut chain = ChainedSpecDrafter::with_ngram_config(pool, None, SecondaryDrafter::None, true);
        chain.ingest_prompt(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);

        let mut out = Vec::with_capacity(16);
        // Outside code phase (prose): n-gram must NOT fire -> returns DraftSource::None (fallthrough!)
        assert_eq!(chain.propose_ngram_only(&[10, 20, 30], 8, &mut out), DraftSource::None);
        assert!(out.is_empty());

        // Enter markdown code fence -> n-gram fires immediately!
        chain.on_emitted_text("```rust\n");
        let src = chain.propose_ngram_only(&[10, 20, 30], 8, &mut out);
        assert_eq!(src, DraftSource::NgramMod);
        assert_eq!(out, vec![40, 50, 60, 70, 80, 90, 100]);

        // Record round with < 8 accepted -> triggers 4-step retry cooldown AND updates global_telemetry()!
        chain.record_round(src, &[10, 20, 30], &out, 3, 0, 2);
        assert_eq!(chain.phase_gate.cooldown_remaining(), 4);
        for _ in 0..4 {
            assert_eq!(
                chain.propose_ngram_only(&[10, 20, 30], 8, &mut out),
                DraftSource::None,
                "Must fall through to secondary drafter during cooldown"
            );
        }
        // Cooldown expired -> n-gram resumes cleanly!
        assert_eq!(chain.propose_ngram_only(&[10, 20, 30], 8, &mut out), DraftSource::NgramMod);
        assert!(!out.is_empty());

        let json = global_telemetry().to_betelgeuse_json();
        assert!(json.contains("\"speculative\""));
    }

    #[test]
    fn red_team_draft_regressions() {
        // DRAFT-1: Same (seed, step) for draft sampling and verification must remain unbiased (domain-separated RNG)
        let vocab = 4;
        let target_logits = vec![1.2f32, 0.7, 0.2, -0.4];
        let draft_logits = vec![0.1f32, 1.3, 0.4, -0.3];
        let params = SampleParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 0,
            seed: 42,
            stop_strings: vec![],
        };
        let mut p_true = vec![0.0f32; vocab];
        let mut q_true = vec![0.0f32; vocab];
        let mut tmp = vec![0.0f32; vocab];
        softmax_filtered_into(&target_logits, &[], &params, &mut p_true, &mut tmp);
        softmax_filtered_into(&draft_logits, &[], &params, &mut q_true, &mut tmp);
        let theo_acc: f32 = p_true.iter().zip(q_true.iter()).map(|(&p, &q)| p.min(q)).sum();

        let trials = 16_000usize;
        let mut acc_cnt = 0usize;
        let mut counts = vec![0usize; vocab];
        let mut p_buf = vec![0.0f32; vocab];
        let mut res_buf = vec![0.0f32; vocab];
        for t in 0..trials {
            let step = t as u64;
            // Intentionally use the EXACT SAME (params.seed, step) as draft sampling!
            let u_d = philox_u01(params.seed, step);
            let d_tok = sample_from_probs(&q_true, u_d);
            let vres = speculative_verify_probabilistic(
                &target_logits,
                vocab,
                &[d_tok],
                &[q_true[d_tok]],
                Some(&q_true),
                &[],
                &params,
                step,
                &mut p_buf,
                &mut res_buf,
            );
            let tok = if vres.accepted == 1 {
                acc_cnt += 1;
                d_tok
            } else {
                vres.bonus_token.unwrap()
            };
            counts[tok] += 1;
        }
        let emp_acc = acc_cnt as f32 / trials as f32;
        assert!(
            (emp_acc - theo_acc).abs() < 0.02,
            "DRAFT-1: correlated RNG bias detected: emp_acc={emp_acc} vs theo_acc={theo_acc}"
        );
        let l1: f32 = (0..vocab).map(|v| (counts[v] as f32 / trials as f32 - p_true[v]).abs()).sum();
        assert!(l1 < 0.03, "DRAFT-1: target distribution bias L1={l1}");

        // DRAFT-2: Repeat penalty covers already-accepted draft tokens 0..b
        let rp_params = SampleParams {
            temperature: 0.0,
            repeat_penalty: 10.0,
            repeat_last_n: 8,
            ..params.clone()
        };
        // Row 0 prefers tok 0 (logit 5.0 vs 3.0); Row 1 has tok 0 at 5.0 vs tok 1 at 3.0.
        // After accepting tok 0 at b=0, tok 0 gets penalized 5.0/10.0=0.5 < 3.0, so row 1 MUST reject tok 0 and pick tok 1!
        let two_rows = vec![5.0f32, 3.0, 0.0, 0.0, 5.0, 3.0, 0.0, 0.0];
        let v_rp = speculative_verify_probabilistic(
            &two_rows,
            vocab,
            &[0, 0],
            &[1.0, 1.0],
            None,
            &[],
            &rp_params,
            100,
            &mut p_buf,
            &mut res_buf,
        );
        assert_eq!(v_rp.accepted, 1, "DRAFT-2: repeat penalty must cover accepted draft token 0 at b=1");
        assert_eq!(v_rp.bonus_token, Some(1));

        // DRAFT-3: NaN draft_prob must NOT unconditionally accept an impossible token
        let sharp_logits = vec![f32::NEG_INFINITY, 10.0, -10.0, -10.0];
        let v_nan = speculative_verify_probabilistic(
            &sharp_logits,
            vocab,
            &[0],
            &[f32::NAN],
            None,
            &[],
            &params,
            7,
            &mut p_buf,
            &mut res_buf,
        );
        assert_eq!(v_nan.accepted, 0, "DRAFT-3: NaN draft prob must not accept p=0 token");

        // DRAFT-4 & DRAFT-5: selector lattice never resurrects -inf under softcap and never samples p=0
        let mut sel_scratch = DFlash2SelectorScratch::new(1, 2, 2);
        let base_l = vec![f32::NEG_INFINITY, 1.0];
        let hid = vec![1.0f32, 1.0];
        let pred_m = vec![1.0f32; 4];
        let succ_m = vec![1.0f32; 4];
        let sh_m = vec![1.0f32; 4];
        let mut s_toks = Vec::new();
        let mut s_probs = Vec::new();
        run_dflash2_selector_lattice(
            &base_l,
            &hid,
            1,
            1,
            2,
            2,
            2,
            2,
            &pred_m,
            &succ_m,
            &sh_m,
            30.0,
            true,
            1.0,
            0,
            0,
            &mut sel_scratch,
            &mut s_toks,
            &mut s_probs,
        );
        assert_eq!(s_toks, vec![1], "DRAFT-4/5: suppressed -inf token must never be resurrected or sampled");
        assert!((s_probs[0] - 1.0).abs() < 1e-6);

        // DRAFT-7: apply_dflash2_conv_2stage returns early without zeroing cur when both base & dyn are absent
        let mut cur = vec![1.5f32, -2.5, 3.0, 4.0];
        let mut cscr = vec![0.0f32; 4];
        apply_dflash2_conv_2stage(&mut cur, &mut cscr, 2, 2, 2, 1, &[], &[]);
        assert_eq!(cur, vec![1.5, -2.5, 3.0, 4.0]);

        // DRAFT-9: DSparkMarkovHead breaks on NaN confidence
        let mut dspark = DSparkMarkovHead::new(2, 2, 3, 3);
        dspark.conf_w = Some(vec![0.0; 4]);
        dspark.conf_b = f32::NAN;
        dspark.chain_block(&[0.0; 9], &[0.0; 6], 0, 3, 3, 0.5, 0.0, &mut s_toks, &mut s_probs);
        assert!(s_toks.is_empty(), "DRAFT-9: NaN confidence must halt immediately");

        // DRAFT-10: Da2WidthController::with_threshold(NaN) falls back to DEFAULT_THRESHOLD
        let da2_nan = Da2WidthController::with_threshold(f32::NAN);
        assert_eq!(da2_nan.threshold, Da2WidthController::DEFAULT_THRESHOLD);

        // DRAFT-11 & DRAFT-12: ChainedSpecDrafter single cooldown decrement & safe shrink on_committed_tokens
        let pool = NgramModPool::with_config(256, 3, 2, 8);
        let k4v = NgramMapK4V::with_config(128, 3, 8, 2);
        let mut chain = ChainedSpecDrafter::with_ngram_config(pool, Some(k4v), SecondaryDrafter::None, true);
        chain.on_emitted_text("```rust\n");
        chain.phase_gate.record_draft_commit(2); // cooldown = 4
        let mut dummy = Vec::new();
        assert_eq!(chain.propose_ngram_only(&[1, 2, 3], 4, &mut dummy), DraftSource::None);
        assert_eq!(chain.phase_gate.cooldown_remaining(), 3);
        chain.record_round(DraftSource::DFlash, &[1, 2, 3], &[4], 1, 0, 1);
        assert_eq!(
            chain.phase_gate.cooldown_remaining(),
            3,
            "DRAFT-11: record_round must not double-decrement cooldown stepped during propose"
        );
        // Simulate history shrink after ingest_prompt
        let long_hist: Vec<usize> = (0..80).collect();
        chain.ingest_prompt(&long_hist);
        let short_hist: Vec<usize> = (0..40).collect();
        chain.on_committed_tokens(&short_hist);
    }
}
