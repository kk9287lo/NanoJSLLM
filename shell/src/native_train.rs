//! Zero-Crate Pure-Rust QLoRA / DoRA Trainer (AdamW + Cosine LR + RSLoRA + LoRA+ + Exact DoRA Magnitude).
//!
//! Exports standard HuggingFace PEFT `.safetensors` (+ `adapter_config.json`) AND GGUF v3 LoRA (`.gguf`),
//! both 100% hot-loadable via `LoraAdapter::load_from_file` and `NativeSession::attach_lora`!

use crate::native_llm::NativeModel;
use crate::openai_api::parse_json_str_at;
use crate::simd;
use crate::simd_q8;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct TrainConfig {
    pub rank: usize,
    pub alpha: f32,
    pub rslora: bool,
    pub dora: bool,
    pub lr: f32,
    pub lora_plus_ratio: f32,
    pub weight_decay: f32,
    pub epochs: usize,
    pub grad_clip: f32,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            rank: 8,
            alpha: 16.0,
            rslora: true,
            dora: true,
            lr: 5e-3,
            lora_plus_ratio: 4.0,
            weight_decay: 0.01,
            epochs: 20,
            grad_clip: 2.0,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TrainSample {
    pub prompt: String,
    pub completion: String,
}

#[derive(Clone, Debug)]
pub struct TrainReport {
    pub samples: usize,
    pub target_tokens: usize,
    pub epochs: usize,
    pub initial_loss: f32,
    pub final_loss: f32,
    pub rank: usize,
    pub alpha: f32,
    pub rslora: bool,
    pub dora: bool,
    pub elapsed_ms: f64,
}

pub struct TrainedLora {
    pub rank: usize,
    pub alpha: f32,
    pub rslora: bool,
    pub dora: bool,
    pub rows: usize,
    pub cols: usize,
    pub a: Vec<f32>,             // [rank, cols]
    pub b: Vec<f32>,             // [rows, rank]
    pub magnitude: Option<Vec<f32>>, // [rows] for DoRA
    pub report: TrainReport,
}

/// Parse JSONL (`{"prompt":"...","completion":"..."}`) or plain text lines into `TrainSample`s.
pub fn parse_training_data(text: &str) -> Vec<TrainSample> {
    let mut out = Vec::new();
    for line in text.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.starts_with('{') {
            let p = extract_json_field(l, "prompt")
                .or_else(|| extract_json_field(l, "input"))
                .or_else(|| extract_json_field(l, "instruction"));
            let c = extract_json_field(l, "completion")
                .or_else(|| extract_json_field(l, "output"))
                .or_else(|| extract_json_field(l, "response"));
            if let Some(comp) = c {
                if !comp.is_empty() {
                    out.push(TrainSample {
                        prompt: p.unwrap_or_default(),
                        completion: comp,
                    });
                }
            } else if p.is_none() {
                // Plain text line starting with '{' (e.g. code snippet) rather than JSONL record
                out.push(TrainSample {
                    prompt: String::new(),
                    completion: l.to_string(),
                });
            }
        } else if let Some((p, c)) = l.split_once('\t') {
            out.push(TrainSample {
                prompt: p.to_string(),
                completion: c.to_string(),
            });
        } else {
            out.push(TrainSample {
                prompt: String::new(),
                completion: l.to_string(),
            });
        }
    }
    out
}

fn extract_json_field(json: &str, key: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() || bytes[i] != b'{' {
        return None;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'{' || b == b'[' {
            depth += 1;
            i += 1;
            continue;
        }
        if b == b'}' || b == b']' {
            depth -= 1;
            if depth <= 0 {
                return None;
            }
            i += 1;
            continue;
        }
        if depth == 1 && b == b'"' {
            if let Some((k, next_i)) = parse_json_str_at(json, i) {
                let mut j = next_i;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b':' {
                    j += 1;
                    while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if k == key {
                        return parse_json_str_at(json, j).map(|(val, _)| val);
                    }
                    i = j;
                    continue;
                }
                i = next_i;
                continue;
            }
            in_str = true;
        }
        i += 1;
    }
    None
}

struct AdamWBuf {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl AdamWBuf {
    fn new(n: usize) -> Self {
        Self {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
    fn step(&mut self, w: &mut [f32], g: &[f32], lr: f32, wd: f32, t: usize) {
        let b1 = 0.9f32;
        let b2 = 0.999f32;
        let eps = 1e-8f32;
        let t_i32 = t.clamp(1, i32::MAX as usize) as i32;
        let bc1 = (1.0 - b1.powi(t_i32)).max(1e-8);
        let bc2 = (1.0 - b2.powi(t_i32)).max(1e-8);
        for i in 0..w.len() {
            let gi = g[i];
            if !gi.is_finite() {
                continue;
            }
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi;
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi;
            let mh = self.m[i] / bc1;
            let vh = self.v[i] / bc2;
            w[i] -= lr * (mh / (vh.sqrt() + eps) + wd * w[i]);
        }
    }
}

/// Train a QLoRA / DoRA adapter on `model` using exact AdamW + Cosine LR + RSLoRA + LoRA+!
pub fn train_qlora_dora(
    model: &NativeModel,
    samples: &[TrainSample],
    cfg: &TrainConfig,
) -> Result<TrainedLora, String> {
    if samples.is_empty() {
        return Err("Training dataset is empty".to_string());
    }
    if model.dim == 0 || model.vocab == 0 {
        return Err("Model has zero dim or vocab".to_string());
    }
    if !model.supports_standalone_spec_draft() && model.is_inkling2() {
        return Err("QLoRA/DoRA training is not supported on Inkling2 models".to_string());
    }
    if !cfg.lr.is_finite() || cfg.lr < 0.0 {
        return Err("TrainConfig::lr must be finite and >= 0".to_string());
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 {
        return Err("TrainConfig::alpha must be finite and > 0".to_string());
    }
    if !cfg.lora_plus_ratio.is_finite() || cfg.lora_plus_ratio < 0.0 {
        return Err("TrainConfig::lora_plus_ratio must be finite and >= 0".to_string());
    }
    if !cfg.weight_decay.is_finite() || cfg.weight_decay < 0.0 {
        return Err("TrainConfig::weight_decay must be finite and >= 0".to_string());
    }
    if !cfg.grad_clip.is_finite() || cfg.grad_clip < 0.0 {
        return Err("TrainConfig::grad_clip must be finite and >= 0".to_string());
    }
    let t0 = std::time::Instant::now();
    let d = model.dim;
    let v = model.vocab;
    let r = cfg.rank.clamp(1, 64).min(d).min(v);
    let scale = if cfg.rslora {
        cfg.alpha / (r as f32).sqrt()
    } else {
        cfg.alpha / (r as f32)
    };
    let softcap = model.logit_softcap;
    let mut suppressed = vec![false; v];
    for &sid in &model.suppress_ids {
        if sid < v {
            suppressed[sid] = true;
        }
    }

    // Extract frozen base hidden states & raw pre-softcap base logits once via fast NativeModel forward pass
    let mut xs: Vec<Vec<f32>> = Vec::new();
    let mut base_logits_list: Vec<Vec<f32>> = Vec::new();
    let mut targets: Vec<usize> = Vec::new();

    for s in samples {
        let p_ids = if s.prompt.is_empty() {
            vec![model.bos_id]
        } else {
            model.format_prompt(&s.prompt)
        };
        let mut c_ids = model.encode(&s.completion);
        c_ids.push(model.eos_id);
        let mut full = Vec::with_capacity(p_ids.len() + c_ids.len());
        full.extend_from_slice(&p_ids);
        full.extend_from_slice(&c_ids);
        if full.len() > model.ctx {
            full.truncate(model.ctx);
        }
        if full.len() < 2 {
            continue;
        }
        let (h_all, l_all) = model.forward_hidden_and_raw_logits(&full[..full.len() - 1]);
        let start_t = p_ids.len().saturating_sub(1);
        for t in start_t..full.len() - 1 {
            let tgt = full[t + 1];
            if tgt < v && !suppressed[tgt] && (t + 1) * d <= h_all.len() && (t + 1) * v <= l_all.len() {
                xs.push(h_all[t * d..(t + 1) * d].to_vec());
                base_logits_list.push(l_all[t * v..(t + 1) * v].to_vec());
                targets.push(tgt);
            }
        }
    }
    if targets.is_empty() {
        return Err("No valid target tokens in training dataset".to_string());
    }

    // Initialize A with deterministic Kaiming uniform (xorshift64) and B = 0 (exact zero-init!)
    let mut rng = cfg.seed.max(1);
    let mut next_f = || -> f32 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * (1.0 / (d as f32).sqrt())
    };
    let mut a = vec![0.0f32; r * d];
    for val in a.iter_mut() {
        *val = next_f();
    }
    let mut b = vec![0.0f32; v * r];

    // Exact DoRA: compute ||W0[row]||_2^2 once and update ||W0[row] + s * (B[row] @ A)||_2 each epoch
    // via the exact algebraic identity: ||W0_i + s B_i A||^2 = ||W0_i||^2 + 2s B_i·(A W0_i^T) + s^2 B_i (A A^T) B_i^T
    let (hm_opt, w0_norm_sq) = if cfg.dora {
        let (hm, data) = model.lm_head_qmat();
        let raw = hm.slice(data);
        let mut row_tmp = vec![0.0f32; d];
        let mut nsq = vec![1.0f32; v];
        for row in 0..v {
            simd_q8::dequant_row_ext(hm.dtype, raw, row, d, &mut row_tmp);
            nsq[row] = simd::dot_f32(&row_tmp, &row_tmp).max(1e-12);
        }
        (Some((hm, data)), nsq)
    } else {
        (None, Vec::new())
    };
    let mut v_norms: Vec<f32> = if cfg.dora {
        w0_norm_sq.iter().map(|&sq| sq.sqrt().max(1e-6)).collect()
    } else {
        Vec::new()
    };
    let mut mag: Vec<f32> = if cfg.dora { v_norms.clone() } else { Vec::new() };
    let mut aw0_buf: Vec<f32> = if cfg.dora { vec![0.0f32; r * v] } else { Vec::new() };
    let mut aat_buf: Vec<f32> = if cfg.dora { vec![0.0f32; r * r] } else { Vec::new() };

    let mut opt_a = AdamWBuf::new(a.len());
    let mut opt_b = AdamWBuf::new(b.len());
    let mut opt_m = if cfg.dora { AdamWBuf::new(v) } else { AdamWBuf::new(0) };

    let mut grad_a = vec![0.0f32; a.len()];
    let mut grad_b = vec![0.0f32; b.len()];
    let mut grad_m = if cfg.dora { vec![0.0f32; v] } else { Vec::new() };
    let mut pre_buf = vec![0.0f32; v];
    let mut tanh_buf = if softcap > 0.0 { vec![0.0f32; v] } else { Vec::new() };
    let mut z = vec![0.0f32; v];
    let mut probs = vec![0.0f32; v];
    let mut h_low = vec![0.0f32; r];
    let mut dh_low = vec![0.0f32; r];

    let n_tok = targets.len();
    let inv_n = 1.0f32 / (n_tok as f32);
    let epochs = cfg.epochs.max(1);
    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;

    for ep in 0..epochs {
        // Recompute exact directional row norms ||W0 + scale * (B @ A)||_2 for DoRA parity with inference!
        if let Some((hm, data)) = hm_opt {
            if ep > 0 {
                let raw = hm.slice(data);
                // aw0_buf[k * v + row] = A[k] · W0[row]
                simd_q8::matmul_quant_batch_into(hm.dtype, raw, &a, r, v, d, &mut aw0_buf);
                for j in 0..r {
                    for k in 0..r {
                        aat_buf[j * r + k] = simd::dot_f32(&a[j * d..(j + 1) * d], &a[k * d..(k + 1) * d]);
                    }
                }
                let s2 = scale * scale;
                for row in 0..v {
                    let bo = row * r;
                    let mut cross = 0.0f32;
                    let mut quad = 0.0f32;
                    for j in 0..r {
                        let bj = b[bo + j];
                        if bj == 0.0 {
                            continue;
                        }
                        cross += bj * aw0_buf[j * v + row];
                        let mut inner = 0.0f32;
                        for k in 0..r {
                            inner += b[bo + k] * aat_buf[j * r + k];
                        }
                        quad += bj * inner;
                    }
                    let nsq = (w0_norm_sq[row] + 2.0 * scale * cross + s2 * quad).max(1e-12);
                    v_norms[row] = nsq.sqrt().max(1e-6);
                }
            }
        }

        grad_a.fill(0.0);
        grad_b.fill(0.0);
        if cfg.dora {
            grad_m.fill(0.0);
        }
        let mut ep_loss = 0.0f32;

        for idx in 0..n_tok {
            let x = &xs[idx];
            let bl = &base_logits_list[idx];
            let tgt = targets[idx];

            // h_low = A @ x ([r])
            for k in 0..r {
                h_low[k] = simd::dot_f32(&a[k * d..(k + 1) * d], x);
            }
            // z = softcap(ratio * (base_logits + scale * (B @ h_low)))
            let mut mx = f32::NEG_INFINITY;
            for row in 0..v {
                if suppressed[row] || !bl[row].is_finite() {
                    pre_buf[row] = 0.0;
                    z[row] = f32::NEG_INFINITY;
                    continue;
                }
                let mut delta = 0.0f32;
                let bo = row * r;
                for k in 0..r {
                    delta += b[bo + k] * h_low[k];
                }
                let pre = bl[row] + scale * delta;
                pre_buf[row] = pre;
                let mut zv = if cfg.dora {
                    pre * (mag[row] / v_norms[row])
                } else {
                    pre
                };
                if softcap > 0.0 {
                    let th = (zv / softcap).tanh();
                    tanh_buf[row] = th;
                    zv = th * softcap;
                }
                z[row] = zv;
                if zv > mx {
                    mx = zv;
                }
            }
            if !mx.is_finite() {
                return Err("Non-finite logits encountered during QLoRA/DoRA training".to_string());
            }
            // Softmax & cross-entropy loss
            let mut sum_e = 0.0f32;
            for row in 0..v {
                if suppressed[row] || !z[row].is_finite() {
                    probs[row] = 0.0;
                    continue;
                }
                let e = (z[row] - mx).exp();
                probs[row] = e;
                sum_e += e;
            }
            let inv_s = 1.0 / sum_e.max(1e-12);
            let p_tgt = (probs[tgt] * inv_s).max(1e-12);
            ep_loss += -p_tgt.ln();

            // Backprop dL/dz = (probs - one_hot(tgt)) / n_tok
            dh_low.fill(0.0);
            for row in 0..v {
                if suppressed[row] || !z[row].is_finite() {
                    continue;
                }
                let mut dz = probs[row] * inv_s;
                if row == tgt {
                    dz -= 1.0;
                }
                dz *= inv_n;
                if softcap > 0.0 {
                    let th = tanh_buf[row];
                    dz *= 1.0 - th * th;
                }
                let ratio = if cfg.dora {
                    let vn = v_norms[row];
                    grad_m[row] += dz * (pre_buf[row] / vn);
                    mag[row] / vn
                } else {
                    1.0
                };
                let d_delta = dz * ratio * scale;
                let bo = row * r;
                for k in 0..r {
                    grad_b[bo + k] += d_delta * h_low[k];
                    dh_low[k] += d_delta * b[bo + k];
                }
            }
            for k in 0..r {
                let g_k = dh_low[k];
                if g_k != 0.0 && g_k.is_finite() {
                    simd::axpy_f32(&mut grad_a[k * d..(k + 1) * d], x, g_k);
                }
            }
        }
        let loss = ep_loss * inv_n;
        if ep == 0 {
            initial_loss = loss;
        }
        final_loss = loss;

        // Global L2 gradient clipping (guard against NaN/Inf overflow!)
        let gnorm_sq = simd::dot_f32(&grad_a, &grad_a)
            + simd::dot_f32(&grad_b, &grad_b)
            + if cfg.dora { simd::dot_f32(&grad_m, &grad_m) } else { 0.0 };
        let gnorm = gnorm_sq.sqrt();
        if !gnorm.is_finite() {
            return Err("Gradient norm overflowed to NaN/Inf during QLoRA/DoRA training".to_string());
        }
        if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip {
            let s = cfg.grad_clip / gnorm;
            for g in grad_a.iter_mut() { *g *= s; }
            for g in grad_b.iter_mut() { *g *= s; }
            for g in grad_m.iter_mut() { *g *= s; }
        }

        // Cosine LR schedule + LoRA+ differential LR for B
        let prog = (ep as f32) / (epochs.max(1) as f32);
        let lr_cur = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        opt_a.step(&mut a, &grad_a, lr_cur, cfg.weight_decay, ep + 1);
        opt_b.step(&mut b, &grad_b, lr_cur * cfg.lora_plus_ratio, cfg.weight_decay, ep + 1);
        if cfg.dora {
            opt_m.step(&mut mag, &grad_m, lr_cur * 0.5, 0.0, ep + 1);
            for mv in mag.iter_mut() {
                if !mv.is_finite() {
                    *mv = 1.0;
                } else {
                    *mv = mv.max(1e-4);
                }
            }
        }
    }

    Ok(TrainedLora {
        rank: r,
        alpha: cfg.alpha,
        rslora: cfg.rslora,
        dora: cfg.dora,
        rows: v,
        cols: d,
        a,
        b,
        magnitude: if cfg.dora { Some(mag) } else { None },
        report: TrainReport {
            samples: samples.len(),
            target_tokens: n_tok,
            epochs,
            initial_loss,
            final_loss,
            rank: r,
            alpha: cfg.alpha,
            rslora: cfg.rslora,
            dora: cfg.dora,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        },
    })
}

impl TrainedLora {
    fn validate_shapes(&self) -> Result<(usize, usize, Option<usize>), String> {
        if self.rank == 0 || self.rows == 0 || self.cols == 0 {
            return Err("TrainedLora has zero dimensions".to_string());
        }
        if !self.alpha.is_finite() || self.alpha <= 0.0 {
            return Err("TrainedLora alpha must be finite and > 0".to_string());
        }
        let exp_a = self.rank.checked_mul(self.cols).ok_or("a shape overflow")?;
        let exp_b = self.rows.checked_mul(self.rank).ok_or("b shape overflow")?;
        if self.a.len() != exp_a || self.b.len() != exp_b {
            return Err(format!(
                "TrainedLora tensor length mismatch: a={} (exp {}), b={} (exp {})",
                self.a.len(), exp_a, self.b.len(), exp_b
            ));
        }
        let a_bytes = exp_a.checked_mul(4).ok_or("a byte overflow")?;
        let b_bytes = exp_b.checked_mul(4).ok_or("b byte overflow")?;
        let m_bytes = if let Some(ref m) = self.magnitude {
            if m.len() != self.rows {
                return Err(format!(
                    "TrainedLora magnitude length mismatch: {} (exp {})",
                    m.len(), self.rows
                ));
            }
            Some(self.rows.checked_mul(4).ok_or("m byte overflow")?)
        } else {
            None
        };
        Ok((a_bytes, b_bytes, m_bytes))
    }

    /// Export to standard HuggingFace PEFT `.safetensors` (+ sibling `adapter_config.json` when appropriate).
    pub fn save_safetensors(&self, path: &Path) -> Result<(), String> {
        let (a_bytes, b_bytes, m_bytes_opt) = self.validate_shapes()?;
        let ab_end = a_bytes.checked_add(b_bytes).ok_or("offset overflow")?;
        let mut entries = vec![
            format!(
                "\"base_model.model.lm_head.lora_A.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[0,{}]}}",
                self.rank, self.cols, a_bytes
            ),
            format!(
                "\"base_model.model.lm_head.lora_B.weight\":{{\"dtype\":\"F32\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
                self.rows, self.rank, a_bytes, ab_end
            ),
        ];
        let total_data = if let Some(m_bytes) = m_bytes_opt {
            let m_end = ab_end.checked_add(m_bytes).ok_or("offset overflow")?;
            entries.push(format!(
                "\"base_model.model.lm_head.lora_magnitude_vector\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                self.rows, ab_end, m_end
            ));
            m_end
        } else {
            ab_end
        };
        let meta = format!(
            "\"__metadata__\":{{\"format\":\"pt\",\"lora_alpha\":\"{}\",\"use_rslora\":\"{}\",\"use_dora\":\"{}\"}}",
            self.alpha, self.rslora, self.dora
        );
        let hdr = format!("{{{},{}}}", meta, entries.join(","));
        let hdr_b = hdr.as_bytes();
        let cap = 8usize
            .checked_add(hdr_b.len())
            .and_then(|v| v.checked_add(total_data))
            .ok_or("safetensors size overflow")?;
        let mut out = Vec::with_capacity(cap);
        out.extend_from_slice(&(hdr_b.len() as u64).to_le_bytes());
        out.extend_from_slice(hdr_b);
        for &v in &self.a { out.extend_from_slice(&v.to_le_bytes()); }
        for &v in &self.b { out.extend_from_slice(&v.to_le_bytes()); }
        if let Some(ref m) = self.magnitude {
            for &v in m { out.extend_from_slice(&v.to_le_bytes()); }
        }
        std::fs::write(path, &out).map_err(|e| format!("write safetensors failed: {}", e))?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty()
                && path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.eq_ignore_ascii_case("adapter_model.safetensors"))
                    .unwrap_or(false)
            {
                let cfg_json = format!(
                    "{{\"peft_type\":\"LORA\",\"r\":{},\"lora_alpha\":{},\"use_rslora\":{},\"use_dora\":{},\"target_modules\":[\"lm_head\"]}}\n",
                    self.rank, self.alpha, self.rslora, self.dora
                );
                std::fs::write(parent.join("adapter_config.json"), cfg_json)
                    .map_err(|e| format!("write adapter_config.json failed: {}", e))?;
            }
        }
        Ok(())
    }

    /// Export to standard llama.cpp / NanoJSLLM GGUF v3 LoRA adapter (`.gguf`).
    pub fn save_gguf(&self, path: &Path) -> Result<(), String> {
        let (a_bytes, b_bytes, _m_bytes_opt) = self.validate_shapes()?;
        let mut out = Vec::<u8>::new();
        let push_str = |dst: &mut Vec<u8>, s: &str| {
            dst.extend_from_slice(&(s.len() as u64).to_le_bytes());
            dst.extend_from_slice(s.as_bytes());
        };
        let n_tensors: u64 = if self.magnitude.is_some() { 3 } else { 2 };
        let n_kv: u64 = 5;
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&n_tensors.to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        // KV 1: general.type = "adapter"
        push_str(&mut out, "general.type");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "adapter");
        // KV 2: adapter.type = "lora"
        push_str(&mut out, "adapter.type");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "lora");
        // KV 3: adapter.lora.alpha
        push_str(&mut out, "adapter.lora.alpha");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&self.alpha.to_le_bytes());
        // KV 4: adapter.lora.rslora
        push_str(&mut out, "adapter.lora.rslora");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(if self.rslora { 1 } else { 0 });
        // KV 5: adapter.lora.dora
        push_str(&mut out, "adapter.lora.dora");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(if self.dora { 1 } else { 0 });

        let align = 32usize;
        let a_off = 0u64;
        let b_off = a_bytes
            .checked_add(align - 1)
            .map(|v| (v & !(align - 1)) as u64)
            .ok_or("gguf b_off overflow")?;
        let m_off = (b_off as usize)
            .checked_add(b_bytes)
            .and_then(|v| v.checked_add(align - 1))
            .map(|v| (v & !(align - 1)) as u64)
            .ok_or("gguf m_off overflow")?;

        // Tensor 1: output.weight.lora_a [cols, rank]
        push_str(&mut out, "output.weight.lora_a");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(self.cols as u64).to_le_bytes());
        out.extend_from_slice(&(self.rank as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&a_off.to_le_bytes());

        // Tensor 2: output.weight.lora_b [rank, rows]
        push_str(&mut out, "output.weight.lora_b");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(self.rank as u64).to_le_bytes());
        out.extend_from_slice(&(self.rows as u64).to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&b_off.to_le_bytes());

        if self.magnitude.is_some() {
            push_str(&mut out, "output.weight.dora_scale");
            out.extend_from_slice(&1u32.to_le_bytes());
            out.extend_from_slice(&(self.rows as u64).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&m_off.to_le_bytes());
        }

        // Pad header to 32-byte alignment
        while out.len() % align != 0 { out.push(0); }
        let base = out.len();
        for &v in &self.a { out.extend_from_slice(&v.to_le_bytes()); }
        while out.len() - base < b_off as usize { out.push(0); }
        for &v in &self.b { out.extend_from_slice(&v.to_le_bytes()); }
        if let Some(ref m) = self.magnitude {
            while out.len() - base < m_off as usize { out.push(0); }
            for &v in m { out.extend_from_slice(&v.to_le_bytes()); }
        }
        std::fs::write(path, &out).map_err(|e| format!("write gguf lora failed: {}", e))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_lora::LoraAdapter;
    use std::path::PathBuf;

    #[test]
    fn native_train_dora_converges_and_roundtrips_peft_and_gguf() {
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if !model_path.exists() {
            return;
        }
        let m = NativeModel::load_gguf(&model_path).expect("load js-nano");
        let samples = vec![
            TrainSample {
                prompt: "ping".to_string(),
                completion: "pong".to_string(),
            },
            TrainSample {
                prompt: "hello".to_string(),
                completion: "world".to_string(),
            },
        ];
        let cfg = TrainConfig {
            rank: 4,
            alpha: 8.0,
            rslora: true,
            dora: true,
            lr: 2e-2,
            lora_plus_ratio: 4.0,
            epochs: 25,
            ..TrainConfig::default()
        };
        let trained = train_qlora_dora(&m, &samples, &cfg).expect("train DoRA");
        assert!(
            trained.report.final_loss < trained.report.initial_loss * 0.5,
            "DoRA loss must drop strongly: init={} final={}",
            trained.report.initial_loss,
            trained.report.final_loss
        );

        let tmp = std::env::temp_dir().join(format!("nanojsllm_train_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp);
        let st_path = tmp.join("adapter_model.safetensors");
        let gg_path = tmp.join("adapter_model.gguf");
        trained.save_safetensors(&st_path).expect("save PEFT safetensors");
        trained.save_gguf(&gg_path).expect("save GGUF LoRA");

        let ad_st = LoraAdapter::load_from_file(&st_path).expect("reload PEFT safetensors");
        assert!(ad_st.is_dora && ad_st.rslora && ad_st.rank == 4);
        assert_eq!(m.validate_lora(&ad_st).expect("validate PEFT"), 1);

        let ad_gg = LoraAdapter::load_from_file(&gg_path).expect("reload GGUF LoRA");
        assert!(ad_gg.is_dora && ad_gg.rank == 4);
        assert_eq!(m.validate_lora(&ad_gg).expect("validate GGUF"), 1);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn train_parser_and_config_validation_edge_cases() {
        // Key-in-value trap + \uXXXX Japanese decoding
        let jsonl = "{\"a\":\"prompt\",\"b\":\"WRONG\",\"prompt\":\"RIGHT\",\"completion\":\"\\u3042\\u3044\"}\n";
        let samples = parse_training_data(jsonl);
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].prompt, "RIGHT");
        assert_eq!(samples[0].completion, "あい");

        // Reject invalid hyperparameters cleanly
        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("model")
            .join("js-nano.q4_0.gguf");
        if model_path.exists() {
            let m = NativeModel::load_gguf(&model_path).expect("load js-nano");
            let mut bad_cfg = TrainConfig::default();
            bad_cfg.lr = -0.1;
            assert!(train_qlora_dora(&m, &samples, &bad_cfg).is_err());
            bad_cfg.lr = 1e-3;
            bad_cfg.alpha = f32::NAN;
            assert!(train_qlora_dora(&m, &samples, &bad_cfg).is_err());
        }
    }
}
