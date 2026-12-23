  /* ---- O(N) 反復 3-way Dutch National Flag Quickselect (重複値・スパース配列にも強固で必ず停止) ---- */
  const _quickselect = (arr, k) => {
    let lo = 0, hi = arr.length - 1;
    if (hi <= 0) return arr[0] || 0;
    if (k <= 0) { let mn = arr[0]; for (let i = 1; i <= hi; i++) if (arr[i] < mn) mn = arr[i]; return mn; }
    if (k >= hi) { let mx = arr[0]; for (let i = 1; i <= hi; i++) if (arr[i] > mx) mx = arr[i]; return mx; }
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      const a = arr[lo], b = arr[mid], c = arr[hi];
      const pivot = (a < b) ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
      let lt = lo, i = lo, gt = hi;
      while (i <= gt) {
        const v = arr[i];
        if (v < pivot) { arr[i] = arr[lt]; arr[lt] = v; lt++; i++; }
        else if (v > pivot) { arr[i] = arr[gt]; arr[gt] = v; gt--; }
        else i++;
      }
      if (k < lt) hi = lt - 1;
      else if (k > gt) lo = gt + 1;
      else return pivot;
    }
    return arr[lo];
  };

  /* ---- ゼロ依存 ランダム化切断 SVD / QR / ヤコビ固有値分解 (LoRA抽出・ランク変換・合成用) ---- */
  const _jacobiSymEig = (G, k) => {
    const A = Float64Array.from(G);
    const V = new Float64Array(k * k);
    for (let i = 0; i < k; i++) V[i * k + i] = 1;
    const maxSweeps = Math.min(40, Math.max(12, k * 3));
    let diagScale = 0;
    for (let i = 0; i < k; i++) diagScale = Math.max(diagScale, Math.abs(A[i * k + i]));
    const tolSq = Math.max(1e-30, diagScale * diagScale * 1e-24);
    const tolEl = Math.max(1e-18, diagScale * 1e-13);
    for (let sw = 0; sw < maxSweeps; sw++) {
      let offNorm = 0;
      for (let p = 0; p < k; p++) for (let q = p + 1; q < k; q++) offNorm += A[p * k + q] * A[p * k + q];
      if (offNorm <= tolSq) break;
      for (let p = 0; p < k; p++) {
        for (let q = p + 1; q < k; q++) {
          const apq = A[p * k + q];
          if (Math.abs(apq) <= tolEl) continue;
          const app = A[p * k + p], aqq = A[q * k + q];
          const tau = (aqq - app) / (2 * apq);
          const at = Math.abs(tau);
          const t = at > 1e8 ? (0.5 / tau) : (tau >= 0 ? (1 / (tau + Math.sqrt(1 + tau * tau))) : (-1 / (-tau + Math.sqrt(1 + tau * tau))));
          const c = 1 / Math.sqrt(1 + t * t), s = t * c;
          A[p * k + p] = app - t * apq;
          A[q * k + q] = aqq + t * apq;
          A[p * k + q] = 0; A[q * k + p] = 0;
          for (let r = 0; r < k; r++) {
            if (r === p || r === q) continue;
            const arp = A[r * k + p], arq = A[r * k + q];
            const nrp = c * arp - s * arq, nrq = s * arp + c * arq;
            A[r * k + p] = nrp; A[p * k + r] = nrp;
            A[r * k + q] = nrq; A[q * k + r] = nrq;
          }
          for (let r = 0; r < k; r++) {
            const vrp = V[r * k + p], vrq = V[r * k + q];
            V[r * k + p] = c * vrp - s * vrq;
            V[r * k + q] = s * vrp + c * vrq;
          }
        }
      }
    }
    const vals = new Float64Array(k);
    for (let i = 0; i < k; i++) vals[i] = Math.max(0, A[i * k + i]);
    return { vals: vals, vecs: V };
  };
  /* Modified Gram-Schmidt QR (列優先ではなく行優先 M[rows x cols] に対し Q[rows x cols], R[cols x cols]) */
  const _mgsQR = (M, rows, cols) => {
    const Q = Float64Array.from(M);
    const R = new Float64Array(cols * cols);
    for (let j = 0; j < cols; j++) {
      for (let i = 0; i < j; i++) {
        let dot = 0;
        for (let r = 0; r < rows; r++) dot += Q[r * cols + i] * Q[r * cols + j];
        R[i * cols + j] = dot;
        for (let r = 0; r < rows; r++) Q[r * cols + j] -= dot * Q[r * cols + i];
      }
      // Re-orthogonalize once for numerical stability
      for (let i = 0; i < j; i++) {
        let dot = 0;
        for (let r = 0; r < rows; r++) dot += Q[r * cols + i] * Q[r * cols + j];
        R[i * cols + j] += dot;
        for (let r = 0; r < rows; r++) Q[r * cols + j] -= dot * Q[r * cols + i];
      }
      let nSq = 0;
      for (let r = 0; r < rows; r++) { const v = Q[r * cols + j]; nSq += v * v; }
      const nrm = Math.sqrt(nSq);
      R[j * cols + j] = nrm;
      if (nrm > 1e-18) { const inv = 1 / nrm; for (let r = 0; r < rows; r++) Q[r * cols + j] *= inv; }
      else { for (let r = 0; r < rows; r++) Q[r * cols + j] = 0; }
    }
    return { Q: Q, R: R };
  };
  /* Randomized Truncated SVD: M[rows x cols] ~= B[rows x r] @ A[r x cols] (rank <= min(rows, cols)) */
  const _truncatedSvd = (mat, rows, cols, rank, powerIters, seed) => {
    const r = Math.max(1, Math.min(rank | 0, rows, cols));
    const k = Math.min(rows, cols, r + Math.min(6, Math.max(2, r)));
    const rng = rng32(seed || 1337);
    // Y = M @ Omega  ([rows x k])
    const Om = new Float64Array(cols * k);
    for (let i = 0; i < Om.length; i++) {
      const u1 = Math.max(1e-12, rng()), u2 = rng();
      Om[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(6.283185307179586 * u2);
    }
    let Y = new Float64Array(rows * k);
    for (let i = 0; i < rows; i++) {
      const mo = i * cols, yo = i * k;
      for (let c = 0; c < cols; c++) {
        const mv = mat[mo + c];
        if (mv === 0) continue;
        const oo = c * k;
        for (let j = 0; j < k; j++) Y[yo + j] += mv * Om[oo + j];
      }
    }
    let Q = _mgsQR(Y, rows, k).Q;
    const iters = Math.max(0, Math.min(4, powerIters === undefined ? 2 : (powerIters | 0)));
    const Z = new Float64Array(cols * k);
    for (let it = 0; it < iters; it++) {
      Z.fill(0);
      for (let i = 0; i < rows; i++) {
        const mo = i * cols, qo = i * k;
        for (let c = 0; c < cols; c++) {
          const mv = mat[mo + c];
          if (mv === 0) continue;
          const zo = c * k;
          for (let j = 0; j < k; j++) Z[zo + j] += mv * Q[qo + j];
        }
      }
      const Qz = _mgsQR(Z, cols, k).Q;
      Y.fill(0);
      for (let i = 0; i < rows; i++) {
        const mo = i * cols, yo = i * k;
        for (let c = 0; c < cols; c++) {
          const mv = mat[mo + c];
          if (mv === 0) continue;
          const zo = c * k;
          for (let j = 0; j < k; j++) Y[yo + j] += mv * Qz[zo + j];
        }
      }
      Q = _mgsQR(Y, rows, k).Q;
    }
    // C = Q^T @ M  ([k x cols])
    const C = new Float64Array(k * cols);
    for (let i = 0; i < rows; i++) {
      const mo = i * cols, qo = i * k;
      for (let j = 0; j < k; j++) {
        const qv = Q[qo + j];
        if (qv === 0) continue;
        const co = j * cols;
        for (let c = 0; c < cols; c++) C[co + c] += qv * mat[mo + c];
      }
    }
    // G = C @ C^T  ([k x k])
    const G = new Float64Array(k * k);
    for (let a = 0; a < k; a++) {
      for (let b = a; b < k; b++) {
        let s = 0, oa = a * cols, ob = b * cols;
        for (let c = 0; c < cols; c++) s += C[oa + c] * C[ob + c];
        G[a * k + b] = s; G[b * k + a] = s;
      }
    }
    const eig = _jacobiSymEig(G, k);
    const ord = Array.from({ length: k }, (_, i) => i).sort((a, b) => eig.vals[b] - eig.vals[a]);
    let totSq = 0;
    for (let i = 0; i < mat.length; i++) totSq += mat[i] * mat[i];
    let capSq = 0;
    const B = new Float32Array(rows * r);
    const A = new Float32Array(r * cols);
    const sigmas = new Float32Array(r);
    for (let j = 0; j < r; j++) {
      const idx = ord[j];
      const lam = eig.vals[idx];
      const sig = Math.sqrt(lam);
      sigmas[j] = sig;
      capSq += lam;
      if (!(sig >= 1e-15)) continue;
      const sqS = Math.sqrt(sig), invSqS = 1 / sqS;
      // U_j = Q @ V[:, idx], B[:, j] = U_j * sqrt(sig)
      for (let row = 0; row < rows; row++) {
        let u = 0, qo = row * k;
        for (let t = 0; t < k; t++) u += Q[qo + t] * eig.vecs[t * k + idx];
        B[row * r + j] = u * sqS;
      }
      // V_j = (C^T @ V[:, idx]) / sig, A[j, :] = V_j * sqrt(sig) = (C^T @ V[:, idx]) / sqrt(sig)
      const ao = j * cols;
      for (let c = 0; c < cols; c++) {
        let v = 0;
        for (let t = 0; t < k; t++) v += C[t * cols + c] * eig.vecs[t * k + idx];
        A[ao + c] = v * invSqS;
      }
    }
    return { A: A, B: B, rank: r, sigmas: sigmas, explainedEnergy: totSq > 1e-24 ? Math.min(1, capSq / totSq) : 1 };
  };
  /* O((rows+cols) * r^2) 正確な低ランク再分解: B[rows x rIn] @ A[rIn x cols] -> B'[rows x rOut] @ A'[rOut x cols] */
  const _refactorLowRank = (B, A, rows, cols, rIn, rOut) => {
    const k = Math.min(rIn, rows, cols);
    const r = Math.max(1, Math.min(rOut | 0, rows, cols));
    const qrB = _mgsQR(B, rows, rIn); // Q_B [rows x rIn], R_B [rIn x rIn]
    const AT = new Float64Array(cols * rIn);
    for (let j = 0; j < rIn; j++) for (let c = 0; c < cols; c++) AT[c * rIn + j] = A[j * cols + c];
    const qrA = _mgsQR(AT, cols, rIn); // Q_A [cols x rIn], R_A [rIn x rIn]
    // M_small = R_B @ R_A^T  ([rIn x rIn])
    const Ms = new Float64Array(rIn * rIn);
    for (let i = 0; i < rIn; i++) {
      for (let j = 0; j < rIn; j++) {
        let s = 0;
        for (let t = 0; t < rIn; t++) s += qrB.R[i * rIn + t] * qrA.R[j * rIn + t];
        Ms[i * rIn + j] = s;
      }
    }
    // Exact SVD of tiny rIn x rIn matrix via Jacobi on Ms @ Ms^T
    const G = new Float64Array(rIn * rIn);
    for (let i = 0; i < rIn; i++) {
      for (let j = i; j < rIn; j++) {
        let s = 0;
        for (let t = 0; t < rIn; t++) s += Ms[i * rIn + t] * Ms[j * rIn + t];
        G[i * rIn + j] = s; G[j * rIn + i] = s;
      }
    }
    const eig = _jacobiSymEig(G, rIn);
    const ord = Array.from({ length: rIn }, (_, i) => i).sort((a, b) => eig.vals[b] - eig.vals[a]);
    const useR = Math.min(r, k);
    const Bout = new Float32Array(rows * r);
    const Aout = new Float32Array(r * cols);
    for (let j = 0; j < useR; j++) {
      const idx = ord[j], sig = Math.sqrt(eig.vals[idx]);
      if (!(sig >= 1e-15)) continue;
      const sqS = Math.sqrt(sig), invSqS = 1 / sqS;
      for (let row = 0; row < rows; row++) {
        let u = 0, qo = row * rIn;
        for (let t = 0; t < rIn; t++) u += qrB.Q[qo + t] * eig.vecs[t * rIn + idx];
        Bout[row * r + j] = u * sqS;
      }
      // v_small = Ms^T @ u_small / sig -> v = Q_A @ v_small
      const vs = new Float64Array(rIn);
      for (let t = 0; t < rIn; t++) {
        let s = 0;
        for (let i = 0; i < rIn; i++) s += Ms[i * rIn + t] * eig.vecs[i * rIn + idx];
        vs[t] = s * invSqS;
      }
      const ao = j * cols;
      for (let c = 0; c < cols; c++) {
        let v = 0, qo = c * rIn;
        for (let t = 0; t < rIn; t++) v += qrA.Q[qo + t] * vs[t];
        Aout[ao + c] = v;
      }
    }
    return { A: Aout, B: Bout, rank: r };
  };

  /* ---- 汎用マルチレイヤ LoRA / DoRA 名前マッピング & パーサ / シリアライザ ---- */
  const _PEFT_TO_GGUF_PROJ = {
    'self_attn.q_proj': 'attn_q', 'self_attn.k_proj': 'attn_k', 'self_attn.v_proj': 'attn_v', 'self_attn.o_proj': 'attn_output',
    'self_attn.qkv_proj': 'attn_qkv', 'attn.qkv_proj': 'attn_qkv', 'qkv_proj': 'attn_qkv',
    'attention.wq': 'attn_q', 'attention.wk': 'attn_k', 'attention.wv': 'attn_v', 'attention.wo': 'attn_output',
    'attn.q_proj': 'attn_q', 'attn.k_proj': 'attn_k', 'attn.v_proj': 'attn_v', 'attn.o_proj': 'attn_output',
    'attn.c_attn': 'attn_qkv', 'attn.c_proj': 'attn_output', 'mlp.c_fc': 'ffn_up', 'mlp.c_proj': 'ffn_down',
    'mlp.gate_proj': 'ffn_gate', 'mlp.up_proj': 'ffn_up', 'mlp.down_proj': 'ffn_down', 'mlp.gate_up_proj': 'ffn_gate_up',
    'feed_forward.w1': 'ffn_gate', 'feed_forward.w3': 'ffn_up', 'feed_forward.w2': 'ffn_down',
    'q_proj': 'attn_q', 'k_proj': 'attn_k', 'v_proj': 'attn_v', 'o_proj': 'attn_output',
    'gate_proj': 'ffn_gate', 'up_proj': 'ffn_up', 'down_proj': 'ffn_down', 'gate_up_proj': 'ffn_gate_up',
  };
  const _GGUF_TO_PEFT_PROJ = {
    attn_q: 'self_attn.q_proj', attn_k: 'self_attn.k_proj', attn_v: 'self_attn.v_proj', attn_output: 'self_attn.o_proj',
    attn_qkv: 'self_attn.qkv_proj',
    ffn_gate: 'mlp.gate_proj', ffn_up: 'mlp.up_proj', ffn_down: 'mlp.down_proj', ffn_gate_up: 'mlp.gate_up_proj',
  };
  const _ggufNameToPeft = (gn) => {
    if (gn === 'output.weight') return 'base_model.model.lm_head';
    if (gn === 'token_embd.weight') return 'base_model.model.model.embed_tokens';
    const m = /^blk\.(\d+)\.([^.]+)\.weight$/.exec(gn);
    if (m && _GGUF_TO_PEFT_PROJ[m[2]]) return 'base_model.model.model.layers.' + m[1] + '.' + _GGUF_TO_PEFT_PROJ[m[2]];
    return 'base_model.model.' + gn.replace(/\.weight$/, '');
  };
  const _peftStemToGguf = (stem) => {
    let s = String(stem || '').replace(/^base_model\.model\./, '').replace(/^language_model\./, '').replace(/^model\./, '').replace(/^transformer\./, '').replace(/\.default$/, '');
    if (s === 'lm_head' || s === 'output' || s === 'output.weight') return 'output.weight';
    if (s === 'embed_tokens' || s === 'token_embd' || s === 'token_embd.weight' || s === 'wte') return 'token_embd.weight';
    const mG = /^blk\.(\d+)\.(.+?)(?:\.weight)?$/.exec(s);
    if (mG) return 'blk.' + mG[1] + '.' + mG[2] + '.weight';
    const mH = /^(?:layers|h|blocks)\.(\d+)\.(.+?)(?:\.weight)?$/.exec(s);
    if (mH) {
      const proj = _PEFT_TO_GGUF_PROJ[mH[2]] || mH[2];
      return 'blk.' + mH[1] + '.' + proj + '.weight';
    }
    return s.endsWith('.weight') ? s : (s + '.weight');
  };
  const _resolveTargetInBy = (ggufName, peftStem, byMap) => {
    if (!byMap) return ggufName;
    if (byMap[ggufName]) return ggufName;
    if (peftStem) {
      const clean = String(peftStem).replace(/^base_model\.model\./, '');
      if (byMap[clean + '.weight']) return clean + '.weight';
      if (byMap[clean]) return clean;
      if (byMap['model.' + clean + '.weight']) return 'model.' + clean + '.weight';
    }
    if (ggufName === 'output.weight' && byMap['token_embd.weight']) return 'token_embd.weight';
    if (ggufName === 'output.weight' && byMap['lm_head.weight']) return 'lm_head.weight';
    if (ggufName === 'token_embd.weight' && byMap['model.embed_tokens.weight']) return 'model.embed_tokens.weight';
    const m = /^blk\.(\d+)\.([^.]+)\.weight$/.exec(ggufName);
    if (m) {
      const peftP = _GGUF_TO_PEFT_PROJ[m[2]];
      if (peftP) {
        const c1 = 'model.layers.' + m[1] + '.' + peftP + '.weight';
        if (byMap[c1]) return c1;
        const c2 = 'layers.' + m[1] + '.' + peftP + '.weight';
        if (byMap[c2]) return c2;
      }
    }
    return null;
  };
  const _loraScale = (alpha, rank, rslora) => rslora ? (alpha / Math.sqrt(Math.max(1, rank))) : (alpha / Math.max(1, rank));

  /* 汎用マルチレイヤ LoRA / DoRA パーサ: JSON v1/v2, PEFT Safetensors (+adapter_config.json), llama.cpp GGUF v3 LoRA 全対応 */
  const parseLoRA = (adapterSrc, opt) => {
    opt = opt || {};
    let cfg = opt.adapterConfig || null;
    if (typeof cfg === 'string') { try { cfg = JSON.parse(cfg); } catch (e) { cfg = null; } }
    let ad = adapterSrc;
    try {
      if (ad instanceof Uint8Array || ad instanceof ArrayBuffer || ArrayBuffer.isView(ad)) {
        const u8 = ad instanceof Uint8Array ? ad : (ad instanceof ArrayBuffer ? new Uint8Array(ad) : new Uint8Array(ad.buffer, ad.byteOffset, ad.byteLength));
        const sn = sniff(u8);
        const isGguf = sn === 'gguf';
        const isBin = isGguf || sn === 'ppuf' || sn === 'safepensor';
        const isJson = !isBin && u8.length > 0 && (u8[0] === 0x7b || u8[0] === 0x20 || u8[0] === 0x0a || u8[0] === 0x0d || u8[0] === 0x09);
        if (isJson) {
          ad = JSON.parse(utf8Soft(u8).s);
        } else {
          const ap = parse(u8);
          if (!ap || !ap.ok) return bad('adapter_parse');
          const aMeta = ap.meta || {};
          const gAlphaRaw = Number((cfg && cfg.lora_alpha) || aMeta['adapter.lora.alpha'] || aMeta.lora_alpha || 0);
          const gAlpha = Number.isFinite(gAlphaRaw) && gAlphaRaw > 0 ? gAlphaRaw : 0;
          const useRslora = Boolean((cfg && cfg.use_rslora) || aMeta['adapter.lora.rslora'] || aMeta.use_rslora === 'true' || opt.rslora);
          const alphaPat = (cfg && cfg.alpha_pattern && typeof cfg.alpha_pattern === 'object') ? cfg.alpha_pattern : null;
          const pairs = Object.create(null);
          const ensureSlot = (stem) => {
            if (!pairs[stem]) pairs[stem] = { stem: stem, tA: null, tB: null, tM: null };
            return pairs[stem];
          };
          for (const t of ap.tensors) {
            const nm = t.name;
            let m;
            if ((m = /^(.+)\.lora_a(?:\.weight)?$/.exec(nm)) || (m = /^(.+)\.lora_A(?:\.[^.]+)?\.weight$/.exec(nm)) || (m = /^(.+)\.lora_A$/.exec(nm))) {
              ensureSlot(m[1]).tA = t;
            } else if ((m = /^(.+)\.lora_b(?:\.weight)?$/.exec(nm)) || (m = /^(.+)\.lora_B(?:\.[^.]+)?\.weight$/.exec(nm)) || (m = /^(.+)\.lora_B$/.exec(nm))) {
              ensureSlot(m[1]).tB = t;
            } else if ((m = /^(.+)\.lora_magnitude_vector(?:\.[^.]+)?(?:\.weight)?$/.exec(nm))) {
              ensureSlot(m[1]).tM = t;
            }
          }
          const modules = [];
          let globalRank = 0, anyDora = false;
          for (const stem of Object.keys(pairs)) {
            const sl = pairs[stem];
            if (!sl.tA || !sl.tB) continue;
            const aS = sl.tA.shape, bS = sl.tB.shape;
            if (!aS || !bS || aS.length !== 2 || bS.length !== 2) continue;
            const ar = aS[0] | 0, ac = aS[1] | 0, br = bS[0] | 0, bc = bS[1] | 0;
            if (ar <= 0 || ac <= 0 || br <= 0 || bc <= 0) continue;
            const A = toF32(ap, sl.tA), B = toF32(ap, sl.tB);
            if (!A || !B) continue;
            // Auto-detect normal (A=[r, in], B=[out, r]) vs transposed (A=[in, r], B=[r, out]) including square matrices (rows === cols)!
            const normalOk = (bc === ar);
            const transOk = (ac === br);
            let r, cols, rows, Af = A, Bf = B;
            if (normalOk && (!transOk || ar <= ac)) {
              r = ar; cols = ac; rows = br;
            } else if (transOk) {
              cols = ar; r = ac; rows = bc;
              const At = new Float32Array(r * cols);
              for (let c = 0; c < cols; c++) for (let k = 0; k < r; k++) At[k * cols + c] = A[c * r + k];
              const Bt = new Float32Array(rows * r);
              for (let k = 0; k < r; k++) for (let o = 0; o < rows; o++) Bt[o * r + k] = B[k * rows + o];
              Af = At; Bf = Bt;
            } else continue;
            const ggufName = _peftStemToGguf(stem);
            const peftName = stem.startsWith('base_model.') ? stem : _ggufNameToPeft(ggufName);
            const lm = /^blk\.(\d+)\.([^.]+)\.weight$/.exec(ggufName);
            const layer = lm ? Number(lm[1]) : -1;
            const proj = lm ? lm[2] : (ggufName === 'output.weight' ? 'lm_head' : ggufName === 'token_embd.weight' ? 'embed' : ggufName);
            let mAlpha = gAlpha > 0 ? gAlpha : r * 2;
            if (alphaPat) {
              // Longest-key-first match for specific PEFT alpha_pattern entries
              let bestLen = -1;
              for (const pk of Object.keys(alphaPat)) {
                if (pk.length > bestLen && (stem.includes(pk) || ggufName.includes(pk))) {
                  const av = Number(alphaPat[pk]);
                  if (Number.isFinite(av) && av > 0) { mAlpha = av; bestLen = pk.length; }
                }
              }
            }
            const mag = sl.tM ? toF32(ap, sl.tM) : null;
            if (mag && mag.length === rows) anyDora = true;
            if (!globalRank) globalRank = r;
            modules.push({
              target: ggufName, ggufName: ggufName, peftName: peftName, stem: stem,
              layer: layer, proj: proj, rank: r, alpha: mAlpha,
              scale: _loraScale(mAlpha, r, useRslora), rows: rows, cols: cols,
              A: Af, B: Bf, mag: (mag && mag.length === rows) ? mag : null
            });
          }
          if (!modules.length) return bad('adapter_tensors');
          modules.sort((a, b) => (a.layer - b.layer) || a.ggufName.localeCompare(b.ggufName));
          return {
            ok: true, format: 'nanojsllm-lora-v2',
            name: String(aMeta['general.name'] || aMeta.lora_name || (isGguf ? 'gguf-lora' : 'peft-lora')),
            sourceFormat: isGguf ? 'gguf' : 'safetensors',
            rank: globalRank, alpha: gAlpha > 0 ? gAlpha : globalRank * 2,
            rslora: useRslora, dora: anyDora, modules: modules
          };
        }
      } else if (typeof ad === 'string') {
        ad = JSON.parse(ad);
      }
      if (!ad || typeof ad !== 'object') return bad('adapter_format');
      if (ad.format === 'nanojsllm-lora-v2' && Array.isArray(ad.modules) && ad.modules.length) {
        const useRs = !!ad.rslora;
        const mods = [];
        for (const m of ad.modules) {
          if (!m || typeof m !== 'object' || !m.A || !m.B) return bad('adapter_tensors');
          const r = m.rank | 0, rows = m.rows | 0, cols = m.cols | 0;
          if (r <= 0 || rows <= 0 || cols <= 0) return bad('adapter_shape');
          const Af = m.A instanceof Float32Array ? m.A : Float32Array.from(m.A);
          const Bf = m.B instanceof Float32Array ? m.B : Float32Array.from(m.B);
          if (Af.length !== r * cols || Bf.length !== rows * r) return bad('adapter_shape');
          const mag = m.mag ? (m.mag instanceof Float32Array ? m.mag : Float32Array.from(m.mag)) : null;
          if (mag && mag.length !== rows) return bad('adapter_shape');
          const al = (typeof m.alpha === 'number' && Number.isFinite(m.alpha) && m.alpha > 0) ? m.alpha : r * 2;
          const sc = (typeof m.scale === 'number' && Number.isFinite(m.scale)) ? m.scale : _loraScale(al, r, useRs);
          mods.push({
            target: m.target || m.ggufName, ggufName: m.ggufName || m.target,
            peftName: m.peftName || _ggufNameToPeft(m.ggufName || m.target),
            stem: m.stem || m.peftName || m.ggufName || m.target,
            layer: typeof m.layer === 'number' ? m.layer : -1, proj: m.proj || '',
            rank: r, alpha: al, scale: sc, rows: rows, cols: cols, A: Af, B: Bf, mag: mag
          });
        }
        return {
          ok: true, format: 'nanojsllm-lora-v2', name: String(ad.name || 'adapter'),
          sourceFormat: 'json', rank: ad.rank || mods[0].rank, alpha: ad.alpha || mods[0].alpha,
          rslora: useRs, dora: !!ad.dora || mods.some((m) => !!m.mag), modules: mods
        };
      }
      if (ad.format === 'nanojsllm-lora-v1') {
        const r = ad.rank | 0, D = ad.D | 0, FF = ad.FF | 0, V = ad.V | 0;
        if (r <= 0 || D <= 0 || FF <= 0 || V <= 0 || !ad.Ad || !ad.Bd || !ad.Ao || !ad.Bo) return bad('adapter_shape');
        const al = (typeof ad.alpha === 'number' && Number.isFinite(ad.alpha) && ad.alpha > 0) ? ad.alpha : r * 2;
        const useRs = !!ad.rslora;
        const sc = (typeof ad.scale === 'number' && Number.isFinite(ad.scale)) ? ad.scale : _loraScale(al, r, useRs);
        const downName = String(ad.downName || ('blk.' + (ad.layer | 0) + '.ffn_down.weight'));
        const outName = String(ad.outName || 'output.weight');
        const AdF = ad.Ad instanceof Float32Array ? ad.Ad : Float32Array.from(ad.Ad);
        const BdF = ad.Bd instanceof Float32Array ? ad.Bd : Float32Array.from(ad.Bd);
        const AoF = ad.Ao instanceof Float32Array ? ad.Ao : Float32Array.from(ad.Ao);
        const BoF = ad.Bo instanceof Float32Array ? ad.Bo : Float32Array.from(ad.Bo);
        const MdF = ad.Md ? (ad.Md instanceof Float32Array ? ad.Md : Float32Array.from(ad.Md)) : null;
        if (AdF.length !== r * FF || BdF.length !== D * r || AoF.length !== r * D || BoF.length !== V * r || (MdF && MdF.length !== D)) return bad('adapter_shape');
        const modules = [
          {
            target: downName, ggufName: downName, peftName: _ggufNameToPeft(downName), stem: downName,
            layer: ad.layer | 0, proj: 'ffn_down', rank: r, alpha: al, scale: sc,
            rows: D, cols: FF, A: AdF, B: BdF, mag: MdF
          },
          {
            target: outName, ggufName: outName, peftName: _ggufNameToPeft(outName), stem: outName,
            layer: -1, proj: 'lm_head', rank: r, alpha: al, scale: sc,
            rows: V, cols: D, A: AoF, B: BoF, mag: null
          }
        ];
        return {
          ok: true, format: 'nanojsllm-lora-v2', name: String(ad.name || 'adapter'),
          sourceFormat: 'json-v1', rank: r, alpha: al, rslora: useRs, dora: !!ad.dora || !!MdF,
          legacyV1: ad, modules: modules
        };
      }
      return bad('adapter_format');
    } catch (e) { return bad('adapter_json'); }
  };

  /* 汎用マルチレイヤ LoRA シリアライザ (PEFT Safetensors + adapter_config.json / GGUF v3 LoRA / JSON) */
  const serializeLoRA = (adapterIn, eopt) => {
    eopt = eopt || {};
    const parsed = parseLoRA(adapterIn, eopt);
    if (!parsed || !parsed.ok) return parsed || bad('no_adapter');
    const fmt = eopt.format || 'json';
    const utf8Enc = (s) => (typeof TextEncoder === 'function') ? new TextEncoder().encode(String(s)) : new Uint8Array(u8of(String(s)));
    const mods = parsed.modules;
    const targetMods = Array.from(new Set(mods.map((m) => {
      if (m.proj === 'lm_head') return 'lm_head';
      if (m.proj === 'embed') return 'embed_tokens';
      const p = _GGUF_TO_PEFT_PROJ[m.proj];
      return p ? p.split('.').pop() : (m.proj || m.target);
    })));
    const adapterConfigObj = {
      peft_type: 'LORA',
      task_type: 'CAUSAL_LM',
      r: parsed.rank,
      lora_alpha: parsed.alpha,
      lora_dropout: 0.0,
      use_rslora: !!parsed.rslora,
      use_dora: !!parsed.dora,
      bias: 'none',
      target_modules: targetMods
    };
    const adapterConfig = JSON.stringify(adapterConfigObj, null, 2);
    if (fmt === 'safetensors' || fmt === 'peft') {
      const entries = [];
      for (const m of mods) {
        const base = m.peftName || _ggufNameToPeft(m.ggufName);
        entries.push({ name: base + '.lora_A.weight', shape: [m.rank, m.cols], data: m.A });
        entries.push({ name: base + '.lora_B.weight', shape: [m.rows, m.rank], data: m.B });
        if (m.mag) entries.push({ name: base + '.lora_magnitude_vector', shape: [m.rows], data: m.mag });
      }
      const hdr = Object.create(null);
      hdr.__metadata__ = {
        format: 'pt',
        lora_rank: String(parsed.rank),
        lora_alpha: String(parsed.alpha),
        lora_name: String(parsed.name || 'adapter'),
        use_rslora: String(!!parsed.rslora),
        use_dora: String(!!parsed.dora)
      };
      if (parsed.legacyV1) {
        hdr.__metadata__.nanojsllm_down = String(parsed.legacyV1.downName || '');
        hdr.__metadata__.nanojsllm_layer = String(parsed.legacyV1.layer | 0);
      }
      let off = 0;
      for (const e of entries) { const nb = e.data.byteLength; hdr[e.name] = { dtype: 'F32', shape: e.shape, data_offsets: [off, off + nb] }; off += nb; }
      const mb = utf8Enc(JSON.stringify(hdr)), base = 8 + mb.length, out = new Uint8Array(base + off);
      const dv = new DataView(out.buffer);
      dv.setUint32(0, mb.length >>> 0, true); dv.setUint32(4, 0, true);
      out.set(mb, 8);
      let cur = base;
      for (const e of entries) { encodeTensorTo('F32', e.data, out, cur); cur += e.data.byteLength; }
      return { ok: true, format: 'safetensors', u8: out, bytes: out.length, name: parsed.name, rank: parsed.rank, modules: mods.length, adapterConfig: adapterConfig };
    }
    if (fmt === 'gguf') {
      const entries = [];
      for (const m of mods) {
        const gn = m.ggufName || m.target;
        entries.push({ name: gn + '.lora_a', shape: [m.rank, m.cols], data: m.A });
        entries.push({ name: gn + '.lora_b', shape: [m.rows, m.rank], data: m.B });
        if (m.mag) entries.push({ name: gn + '.lora_magnitude_vector', shape: [m.rows], data: m.mag });
      }
      const kvList = [
        ['general.type', 8, 'adapter'],
        ['general.architecture', 8, String(eopt.arch || 'llama')],
        ['general.name', 8, String(parsed.name || 'adapter')],
        ['adapter.type', 8, 'lora'],
        ['adapter.lora.alpha', 6, Number(parsed.alpha)]
      ];
      if (parsed.rslora) kvList.push(['adapter.lora.rslora', 7, true]);
      const al = 32;
      let headLen = 24;
      const kvB = kvList.map(([k, t, v]) => {
        const kb = utf8Enc(k), vb = t === 8 ? utf8Enc(v) : null;
        headLen += 8 + kb.length + 4 + (t === 8 ? 8 + vb.length : (t === 7 ? 1 : 4));
        return { kb: kb, t: t, v: v, vb: vb };
      });
      let dataOff = 0;
      const tB = entries.map((e) => {
        const nb = utf8Enc(e.name), off = dataOff;
        headLen += 8 + nb.length + 4 + e.shape.length * 8 + 4 + 8;
        dataOff += Math.ceil(e.data.byteLength / al) * al;
        return { e: e, nb: nb, off: off };
      });
      const base = Math.ceil(headLen / al) * al, out = new Uint8Array(base + dataOff), dv = new DataView(out.buffer);
      let p = 0;
      const wU32 = (v) => { dv.setUint32(p, v >>> 0, true); p += 4; };
      const wF32 = (v) => { dv.setFloat32(p, v, true); p += 4; };
      const wU64 = (v) => { dv.setUint32(p, v >>> 0, true); dv.setUint32(p + 4, Math.floor(v / 4294967296) >>> 0, true); p += 8; };
      out[0] = 0x47; out[1] = 0x47; out[2] = 0x55; out[3] = 0x46; p = 4;
      wU32(3); wU64(tB.length); wU64(kvB.length);
      for (const kv of kvB) {
        wU64(kv.kb.length); out.set(kv.kb, p); p += kv.kb.length; wU32(kv.t);
        if (kv.t === 8) { wU64(kv.vb.length); out.set(kv.vb, p); p += kv.vb.length; }
        else if (kv.t === 7) out[p++] = kv.v ? 1 : 0;
        else wF32(kv.v);
      }
      for (const tb of tB) {
        wU64(tb.nb.length); out.set(tb.nb, p); p += tb.nb.length;
        wU32(tb.e.shape.length);
        for (let d = tb.e.shape.length - 1; d >= 0; d--) wU64(tb.e.shape[d]);
        wU32(0); wU64(tb.off);
        encodeTensorTo('F32', tb.e.data, out, base + tb.off);
      }
      return { ok: true, format: 'gguf', u8: out, bytes: out.length, name: parsed.name, rank: parsed.rank, modules: mods.length };
    }
    const plain = parsed.legacyV1 && !eopt.v2 ? parsed.legacyV1 : {
      format: 'nanojsllm-lora-v2', name: parsed.name, rank: parsed.rank, alpha: parsed.alpha,
      rslora: !!parsed.rslora, dora: !!parsed.dora,
      modules: mods.map((m) => ({
        target: m.target, ggufName: m.ggufName, peftName: m.peftName, layer: m.layer, proj: m.proj,
        rank: m.rank, alpha: m.alpha, scale: m.scale, rows: m.rows, cols: m.cols,
        A: Array.from(m.A), B: Array.from(m.B), mag: m.mag ? Array.from(m.mag) : null
      }))
    };
    const json = JSON.stringify(plain);
    const u8 = utf8Enc(json);
    return { ok: true, format: 'json', u8: u8, json: json, bytes: u8.length, name: parsed.name, rank: parsed.rank, modules: mods.length, adapterConfig: adapterConfig };
  };

  /* SVD による LoRA ランク圧縮 / 拡張 (ベースモデル不要・O((rows+cols)r^2)) */
  const resizeLoRA = (adapterSrc, newRank, opt) => {
    opt = opt || {};
    const parsed = parseLoRA(adapterSrc, opt);
    if (!parsed || !parsed.ok) return parsed || bad('adapter_parse');
    const rNew = Math.max(1, Math.min(256, newRank | 0));
    const useRs = opt.rslora !== undefined ? !!opt.rslora : !!parsed.rslora;
    const mods = [];
    for (const m of parsed.modules) {
      // Absorb m.scale into B before re-factoring so output delta scale is preserved exactly!
      const Bscaled = new Float64Array(m.B.length);
      for (let i = 0; i < m.B.length; i++) Bscaled[i] = m.B[i] * m.scale;
      const rf = _refactorLowRank(Bscaled, m.A, m.rows, m.cols, m.rank, rNew);
      const newAlpha = typeof opt.alpha === 'number' ? opt.alpha : rf.rank;
      const newScale = _loraScale(newAlpha, rf.rank, useRs);
      const invSc = newScale !== 0 ? (1 / newScale) : 1;
      for (let i = 0; i < rf.B.length; i++) rf.B[i] *= invSc;
      mods.push({
        target: m.target, ggufName: m.ggufName, peftName: m.peftName, stem: m.stem,
        layer: m.layer, proj: m.proj, rank: rf.rank, alpha: newAlpha, scale: newScale,
        rows: m.rows, cols: m.cols, A: rf.A, B: rf.B, mag: m.mag ? Float32Array.from(m.mag) : null
      });
    }
    return {
      ok: true, format: 'nanojsllm-lora-v2', name: String(opt.name || (parsed.name + '-r' + rNew)),
      rank: rNew, alpha: typeof opt.alpha === 'number' ? opt.alpha : rNew,
      rslora: useRs, dora: parsed.dora, modules: mods
    };
  };

  /* ベースモデル不要の複数 LoRA 算術合成 (linear / ties / orthogonal -> 任意ランクへ SVD 圧縮) */
  const mergeLoRAs = (adapterList, opt) => {
    opt = opt || {};
    if (!Array.isArray(adapterList) || !adapterList.length) return bad('adapters');
    const parsedList = [];
    for (const a of adapterList) {
      const p = parseLoRA(a, opt);
      if (!p || !p.ok) return p || bad('adapter_parse');
      parsedList.push(p);
    }
    const nA = parsedList.length;
    const weights = Array.isArray(opt.weights) && opt.weights.length === nA ? opt.weights.slice() : parsedList.map(() => 1 / nA);
    const mode = (opt.mode === 'ties' || opt.mode === 'orthogonal') ? opt.mode : 'linear';
    const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
    const targetRank = Math.max(1, (opt.rank | 0) || Math.max(...parsedList.map((p) => p.rank)));
    const useRs = !!opt.rslora;
    const byKey = Object.create(null);
    for (let ai = 0; ai < nA; ai++) {
      for (const m of parsedList[ai].modules) {
        if (!byKey[m.ggufName]) byKey[m.ggufName] = [];
        byKey[m.ggufName].push({ mod: m, w: weights[ai] });
      }
    }
    const outMods = [];
    for (const gn of Object.keys(byKey)) {
      const list = byKey[gn];
      const ref = list[0].mod;
      const rows = ref.rows, cols = ref.cols;
      let rf;
      if (mode === 'linear' || mode === 'orthogonal') {
        // Concatenate scaled low-rank factors [w_0 s_0 B_0, w_1 s_1 B_1, ...] and [A_0; A_1; ...] -> exact O((rows+cols)*rTot^2) QR+SVD!
        let rTot = 0;
        for (const it of list) if (it.mod.rows === rows && it.mod.cols === cols) rTot += it.mod.rank;
        const Bcat = new Float64Array(rows * rTot);
        const Acat = new Float64Array(rTot * cols);
        // Orthonormalized basis rows for exact orthogonal Gram-Schmidt projection
        const Aorth = mode === 'orthogonal' ? new Float64Array(rTot * cols) : null;
        let orthCount = 0;
        let rOff = 0;
        for (const it of list) {
          const m = it.mod;
          if (m.rows !== rows || m.cols !== cols) continue;
          let sc = it.w * m.scale;
          if (mode === 'orthogonal') {
            const Aproj = Float64Array.from(m.A);
            if (orthCount > 0) {
              for (let k = 0; k < m.rank; k++) {
                const ko = k * cols;
                for (let p = 0; p < orthCount; p++) {
                  const po = p * cols;
                  let dot = 0;
                  for (let c = 0; c < cols; c++) dot += Aproj[ko + c] * Aorth[po + c];
                  for (let c = 0; c < cols; c++) Aproj[ko + c] -= dot * Aorth[po + c];
                }
              }
            }
            for (let k = 0; k < m.rank; k++) {
              const ko = k * cols;
              for (let c = 0; c < cols; c++) Acat[(rOff + k) * cols + c] = Aproj[ko + c];
              // Add orthonormalized copy to Aorth basis (Modified Gram-Schmidt)
              const qRow = Aproj.subarray(ko, ko + cols).slice();
              for (let p = 0; p < orthCount; p++) {
                const po = p * cols;
                let dot = 0;
                for (let c = 0; c < cols; c++) dot += qRow[c] * Aorth[po + c];
                for (let c = 0; c < cols; c++) qRow[c] -= dot * Aorth[po + c];
              }
              let nSq = 0;
              for (let c = 0; c < cols; c++) nSq += qRow[c] * qRow[c];
              const nrm = Math.sqrt(nSq);
              if (nrm > 1e-12) {
                const inv = 1 / nrm, po = orthCount * cols;
                for (let c = 0; c < cols; c++) Aorth[po + c] = qRow[c] * inv;
                orthCount++;
              }
            }
          } else {
            for (let k = 0; k < m.rank; k++) for (let c = 0; c < cols; c++) Acat[(rOff + k) * cols + c] = m.A[k * cols + c];
          }
          for (let i = 0; i < rows; i++) for (let k = 0; k < m.rank; k++) Bcat[i * rTot + rOff + k] = m.B[i * m.rank + k] * sc;
          rOff += m.rank;
        }
        rf = _refactorLowRank(Bcat, Acat, rows, cols, rTot, targetRank);
      } else {
        // TIES merge in dense delta space + randomized SVD compression (filter matching shape + signed weight election)
        const mList = list.filter((it) => it.mod.rows === rows && it.mod.cols === cols);
        const nM = mList.length, nEl = rows * cols;
        const deltas = new Array(nM), ths = new Float32Array(nM), magTmp = new Float32Array(nEl);
        const cutIdx = Math.min(nEl - 1, Math.floor(nEl * (1 - density)));
        for (let mi = 0; mi < nM; mi++) {
          const m = mList[mi].mod, dM = new Float32Array(nEl), sc = m.scale;
          for (let i = 0; i < rows; i++) {
            const io = i * cols, bo = i * m.rank;
            for (let k = 0; k < m.rank; k++) {
              const bv = m.B[bo + k] * sc, ao = k * cols;
              for (let c = 0; c < cols; c++) dM[io + c] += bv * m.A[ao + c];
            }
          }
          deltas[mi] = dM;
          if (density < 1) { for (let i = 0; i < nEl; i++) magTmp[i] = Math.abs(dM[i]); ths[mi] = _quickselect(magTmp, cutIdx); }
        }
        const comb = new Float32Array(nEl);
        for (let i = 0; i < nEl; i++) {
          let sSum = 0;
          for (let mi = 0; mi < nM; mi++) { const v = deltas[mi][i]; if (Math.abs(v) >= ths[mi]) sSum += v * mList[mi].w; }
          const el = sSum >= 0 ? 1 : -1;
          let num = 0, den = 0;
          for (let mi = 0; mi < nM; mi++) {
            const v = deltas[mi][i], vw = v * mList[mi].w;
            if (vw !== 0 && Math.abs(v) >= ths[mi] && (vw > 0 ? 1 : -1) === el) { num += vw; den += Math.abs(mList[mi].w); }
          }
          comb[i] = den > 0 ? (num / den) : 0;
        }
        rf = _truncatedSvd(comb, rows, cols, targetRank, 2, opt.seed || 1337);
      }
      const newAlpha = typeof opt.alpha === 'number' ? opt.alpha : rf.rank;
      const newScale = _loraScale(newAlpha, rf.rank, useRs);
      const invSc = newScale !== 0 ? (1 / newScale) : 1;
      for (let i = 0; i < rf.B.length; i++) rf.B[i] *= invSc;
      outMods.push({
        target: ref.target, ggufName: ref.ggufName, peftName: ref.peftName, stem: ref.stem,
        layer: ref.layer, proj: ref.proj, rank: rf.rank, alpha: newAlpha, scale: newScale,
        rows: rows, cols: cols, A: rf.A, B: rf.B, mag: null
      });
    }
    return {
      ok: true, format: 'nanojsllm-lora-v2', name: String(opt.name || ('merged-' + mode + '-lora')),
      mode: mode, rank: targetRank, alpha: typeof opt.alpha === 'number' ? opt.alpha : targetRank,
      rslora: useRs, dora: false, modules: outMods
    };
  };

  /* LoRA アダプタの構造・ノルム・ターゲット互換性診断 */
  const inspectLoRA = (adapterSrc, opt) => {
    opt = opt || {};
    const parsed = parseLoRA(adapterSrc, opt);
    if (!parsed || !parsed.ok) return parsed || bad('adapter_parse');
    const targetBy = opt.model ? (opt.model.by || null) : null;
    let totalParams = 0, doraModules = 0, matched = 0, mismatched = 0;
    const ranks = new Set(), layers = new Set(), projs = new Set();
    const details = [];
    for (const m of parsed.modules) {
      const pCount = m.A.length + m.B.length + (m.mag ? m.mag.length : 0);
      totalParams += pCount;
      if (m.mag) doraModules++;
      ranks.add(m.rank);
      if (m.layer >= 0) layers.add(m.layer);
      if (m.proj) projs.add(m.proj);
      // Fast O(r * (rows + cols)) Frobenius norm upper bound & exact low-rank ||s B A||_F = |s| * sqrt(tr((B^T B)(A A^T)))
      const r = m.rank;
      const BtB = new Float64Array(r * r), AAt = new Float64Array(r * r);
      for (let i = 0; i < r; i++) {
        for (let j = i; j < r; j++) {
          let sb = 0, sa = 0;
          for (let row = 0; row < m.rows; row++) sb += m.B[row * r + i] * m.B[row * r + j];
          for (let col = 0; col < m.cols; col++) sa += m.A[i * m.cols + col] * m.A[j * m.cols + col];
          BtB[i * r + j] = sb; BtB[j * r + i] = sb;
          AAt[i * r + j] = sa; AAt[j * r + i] = sa;
        }
      }
      let tr = 0;
      for (let i = 0; i < r * r; i++) tr += BtB[i] * AAt[i];
      const deltaFrob = Math.abs(m.scale) * Math.sqrt(Math.max(0, tr));
      let compatible = null;
      if (targetBy) {
        const tn = _resolveTargetInBy(m.ggufName, m.stem, targetBy);
        const tt = tn ? targetBy[tn] : null;
        compatible = !!(tt && tt.shape && tt.shape.length === 2 && tt.shape[0] === m.rows && tt.shape[1] === m.cols);
        if (compatible) matched++; else mismatched++;
      }
      details.push({
        target: m.ggufName, peftName: m.peftName, layer: m.layer, proj: m.proj,
        shape: [m.rows, m.cols], rank: m.rank, alpha: m.alpha, scale: +m.scale.toFixed(6),
        dora: !!m.mag, params: pCount, deltaFrob: +deltaFrob.toFixed(6), compatible: compatible
      });
    }
    return {
      ok: true, name: parsed.name, sourceFormat: parsed.sourceFormat,
      rank: parsed.rank, ranks: Array.from(ranks).sort((a, b) => a - b),
      alpha: parsed.alpha, rslora: !!parsed.rslora, dora: !!parsed.dora,
      moduleCount: parsed.modules.length, doraModules: doraModules,
      layerCount: layers.size, projections: Array.from(projs),
      totalParams: totalParams, approxBytesF32: totalParams * 4,
      compatibility: targetBy ? { matched: matched, mismatched: mismatched, ok: matched > 0 && mismatched === 0 } : null,
      modules: details
    };
  };

  /* 2モデル間のテンソル・メタデータ精密差分診断 (GGUF / Safetensors 相互比較対応) */
  const diffModels = (srcA, srcB, opt) => {
    opt = opt || {};
    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const pA = (srcA && srcA.ok && srcA.by && srcA.u8) ? srcA : parse(srcA);
    const pB = (srcB && srcB.ok && srcB.by && srcB.u8) ? srcB : parse(srcB);
    if (!pA || !pA.ok) return bad('parse_a');
    if (!pB || !pB.ok) return bad('parse_b');
    const maxTensors = Math.max(1, (opt.maxTensors | 0) || pA.tensors.length);
    const only2D = !!opt.only2D;
    const onlyA = [], onlyB = [], shapeMismatch = [], diffs = [];
    const seenB = new Set();
    let sumCos = 0, sumRms = 0, changedCount = 0;
    for (let i = 0; i < pA.tensors.length && diffs.length < maxTensors; i++) {
      const ta = pA.tensors[i];
      if (only2D && ta.shape.length < 2) continue;
      const gn = _peftStemToGguf(ta.name);
      const bKey = pB.by[ta.name] ? ta.name : _resolveTargetInBy(gn, ta.name, pB.by);
      if (!bKey || !pB.by[bKey]) { onlyA.push(ta.name); continue; }
      seenB.add(bKey);
      const tb = pB.by[bKey];
      if (ta.n !== tb.n || ta.shape.length !== tb.shape.length || !ta.shape.every((v, k) => v === tb.shape[k])) {
        shapeMismatch.push({ name: ta.name, shapeA: ta.shape.slice(), shapeB: tb.shape.slice() });
        continue;
      }
      const fa = toF32(pA, ta), fb = toF32(pB, tb);
      if (!fa || !fb) continue;
      let dot = 0, sqA = 0, sqB = 0, sqD = 0, maxAbs = 0;
      for (let k = 0; k < fa.length; k++) {
        const a = fa[k], b = fb[k], d = b - a, ad = Math.abs(d);
        dot += a * b; sqA += a * a; sqB += b * b; sqD += d * d;
        if (ad > maxAbs) maxAbs = ad;
      }
      const denom = Math.sqrt(sqA * sqB);
      const cosSim = denom > 1e-18 ? (dot / denom) : (sqD < 1e-18 ? 1 : 0);
      const rmsDelta = Math.sqrt(sqD / Math.max(1, fa.length));
      const sqnrDb = sqD > 1e-20 ? (10 * Math.log10(Math.max(sqA, 1e-20) / sqD)) : 99.99;
      if (rmsDelta > 1e-7) changedCount++;
      sumCos += cosSim; sumRms += rmsDelta;
      diffs.push({
        name: ta.name, matchedB: bKey, dtypeA: ta.dtype, dtypeB: tb.dtype, shape: ta.shape.slice(),
        cosSim: +cosSim.toFixed(6), rmsDelta: +rmsDelta.toFixed(6), maxAbsDelta: +maxAbs.toFixed(6), sqnrDb: +sqnrDb.toFixed(2)
      });
    }
    for (const tb of pB.tensors) { if (!seenB.has(tb.name) && (!only2D || tb.shape.length >= 2)) onlyB.push(tb.name); }
    const metaDiff = [];
    const mKeys = new Set(Object.keys(pA.meta || {}).concat(Object.keys(pB.meta || {})));
    for (const mk of mKeys) {
      const va = pA.meta ? pA.meta[mk] : undefined, vb = pB.meta ? pB.meta[mk] : undefined;
      if (Array.isArray(va) || ArrayBuffer.isView(va) || Array.isArray(vb) || ArrayBuffer.isView(vb)) {
        const la = va ? va.length : -1, lb = vb ? vb.length : -1;
        if (la !== lb) metaDiff.push({ key: mk, lenA: la, lenB: lb });
      } else if (va !== vb) {
        metaDiff.push({ key: mk, a: va, b: vb });
      }
    }
    const nC = Math.max(1, diffs.length);
    return {
      ok: true, compared: diffs.length, changed: changedCount,
      meanCosSim: +(sumCos / nC).toFixed(6), meanRmsDelta: +(sumRms / nC).toFixed(6),
      onlyA: onlyA, onlyB: onlyB, shapeMismatch: shapeMismatch, metaDiff: metaDiff,
      tensors: diffs, ms: +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1)
    };
  };

  /* 共有 GGUF v3 ヘッダビルダー (openEditor / openEditorStream 共用: 全 TypedArray / int64 / float64 / 配列対応) */
  const _buildGGUFHeader = (metaIn, tensorsIn, kind, al) => {
    al = al || 32;
    const utf8 = (s) => (typeof TextEncoder === 'function') ? new TextEncoder().encode(String(s)) : new Uint8Array(u8of(String(s)));
    const md = Object.create(null);
    for (const k of Object.keys(metaIn || {})) {
      const v = metaIn[k];
      if (Array.isArray(v)) md[k] = v.slice();
      else if (ArrayBuffer.isView(v)) md[k] = new v.constructor(v);
      else md[k] = v;
    }
    if (kind === 'safepensor') {
      let arch = null, merges = null;
      try { arch = md.arch ? JSON.parse(md.arch) : null; } catch (e) { arch = null; }
      try { merges = md.merges ? JSON.parse(md.merges) : null; } catch (e) { merges = null; }
      if (!('general.architecture' in md)) md['general.architecture'] = 'llama';
      if (md.name && !('general.name' in md)) md['general.name'] = md.name;
      if (arch) {
        if (arch.heads && !('llama.attention.head_count' in md)) md['llama.attention.head_count'] = arch.heads >>> 0;
        if (arch.kvHeads && !('llama.attention.head_count_kv' in md)) md['llama.attention.head_count_kv'] = arch.kvHeads >>> 0;
        if (arch.ctx && !('llama.context_length' in md)) md['llama.context_length'] = arch.ctx >>> 0;
        if (arch.theta && !('llama.rope.freq_base' in md)) md['llama.rope.freq_base'] = Number(arch.theta);
        if (arch.eps && !('llama.attention.layer_norm_rms_epsilon' in md)) md['llama.attention.layer_norm_rms_epsilon'] = Number(arch.eps);
      }
      if (Array.isArray(merges) && !('tokenizer.ggml.merges' in md)) {
        if (merges.length > 0 && typeof merges[0] === 'string') {
          md['tokenizer.ggml.merges'] = merges.slice();
        } else {
          const flat = new Uint32Array(merges.length * 2);
          for (let i = 0; i < merges.length; i++) { flat[i * 2] = (merges[i] && merges[i][0]) >>> 0; flat[i * 2 + 1] = (merges[i] && merges[i][1]) >>> 0; }
          md['tokenizer.ggml.merges'] = flat;
        }
      }
      delete md.arch; delete md.merges; delete md.name;
    }
    md['general.alignment'] = al;
    if (!('general.maker' in md)) md['general.maker'] = 'NanoJSLLM (kk9287lo / Phoenix_APT)';
    const kvEnc = [];
    let headLen = 24;
    const encKvVal = (v) => {
      if (typeof v === 'boolean') return { t: 7, b: 1, v: v };
      if (typeof v === 'string') { const sb = utf8(v); return { t: 8, b: 8 + sb.length, sb: sb }; }
      if (Array.isArray(v)) {
        if (v.length > 0 && v.every((x) => typeof x === 'boolean')) {
          return { t: 9, at: 7, b: 12 + v.length, arr: Uint8Array.from(v, (x) => x ? 1 : 0) };
        }
        if (v.every((x) => typeof x === 'string')) {
          const items = v.map((s) => utf8(s));
          let b = 12; for (const it of items) b += 8 + it.length;
          return { t: 9, at: 8, b: b, items: items };
        }
        if (v.every((x) => typeof x === 'number')) {
          const allInt = v.every((x) => Number.isInteger(x));
          const allU32 = allInt && v.every((x) => x >= 0 && x <= 0xffffffff);
          const allI32 = allInt && v.every((x) => x >= -0x80000000 && x <= 0x7fffffff);
          if (allU32) return { t: 9, at: 4, b: 12 + v.length * 4, arr: Uint32Array.from(v) };
          if (allI32) return { t: 9, at: 5, b: 12 + v.length * 4, arr: Int32Array.from(v) };
          return { t: 9, at: 6, b: 12 + v.length * 4, arr: Float32Array.from(v) };
        }
        const items = v.map((x) => utf8(String(x)));
        let b = 12; for (const it of items) b += 8 + it.length;
        return { t: 9, at: 8, b: b, items: items };
      }
      if (v instanceof Uint8Array) return { t: 9, at: 0, b: 12 + v.length, arr: v };
      if (v instanceof Int8Array) return { t: 9, at: 1, b: 12 + v.length, arr: v };
      if (v instanceof Uint16Array) return { t: 9, at: 2, b: 12 + v.length * 2, arr: v };
      if (v instanceof Int16Array) return { t: 9, at: 3, b: 12 + v.length * 2, arr: v };
      if (v instanceof Uint32Array) return { t: 9, at: 4, b: 12 + v.length * 4, arr: v };
      if (v instanceof Int32Array) return { t: 9, at: 5, b: 12 + v.length * 4, arr: v };
      if (v instanceof Float32Array) return { t: 9, at: 6, b: 12 + v.length * 4, arr: v };
      if (v instanceof Float64Array) return { t: 9, at: 12, b: 12 + v.length * 8, arr: v };
      if (typeof BigUint64Array === 'function' && v instanceof BigUint64Array) return { t: 9, at: 10, b: 12 + v.length * 8, arr: v };
      if (typeof BigInt64Array === 'function' && v instanceof BigInt64Array) return { t: 9, at: 11, b: 12 + v.length * 8, arr: v };
      if (typeof v === 'bigint') return v >= 0n ? { t: 10, b: 8, v: v } : { t: 11, b: 8, v: v };
      if (typeof v === 'number') {
        if (Number.isInteger(v)) {
          if (v >= 0 && v <= 0xffffffff) return { t: 4, b: 4, v: v >>> 0 };
          if (v >= -0x80000000 && v <= 0x7fffffff) return { t: 5, b: 4, v: v | 0 };
          return v >= 0 ? { t: 10, b: 8, v: v } : { t: 11, b: 8, v: v };
        }
        return { t: 6, b: 4, v: v };
      }
      const sb = utf8(String(v));
      return { t: 8, b: 8 + sb.length, sb: sb };
    };
    for (const k of Object.keys(md)) {
      const kb = utf8(k), ev = encKvVal(md[k]);
      kvEnc.push({ kb: kb, ev: ev });
      headLen += 8 + kb.length + 4 + ev.b;
    }
    const tEnc = [];
    let dataOff = 0;
    for (const t of tensorsIn) {
      let outTy = t.dtype, outNb = t.nbytes, needTrans = false;
      if (!(outTy in PP_NUM)) { outTy = 'F16'; outNb = t.n * 2; needTrans = true; }
      const nb = utf8(t.name), nd = t.shape.length;
      const padLen = Math.ceil(outNb / al) * al - outNb;
      tEnc.push({ t: t, nb: nb, tc: PP_NUM[outTy], outTy: outTy, outNb: outNb, needTrans: needTrans, off: dataOff, pad: padLen });
      headLen += 8 + nb.length + 4 + nd * 8 + 4 + 8;
      dataOff += outNb + padLen;
    }
    const base = Math.ceil(headLen / al) * al;
    const hdr = new Uint8Array(base), dv = new DataView(hdr.buffer);
    let p = 0;
    const wU32 = (v) => { dv.setUint32(p, v >>> 0, true); p += 4; };
    const wI32 = (v) => { dv.setInt32(p, v | 0, true); p += 4; };
    const wF32 = (v) => { dv.setFloat32(p, v, true); p += 4; };
    const wF64 = (v) => { dv.setFloat64(p, v, true); p += 8; };
    const wU64 = (v) => {
      if (typeof v === 'bigint') { dv.setBigUint64(p, v, true); p += 8; return; }
      dv.setUint32(p, v >>> 0, true); dv.setUint32(p + 4, Math.floor(v / 4294967296) >>> 0, true); p += 8;
    };
    const wI64 = (v) => {
      if (typeof v === 'bigint') { dv.setBigInt64(p, v, true); p += 8; return; }
      const hi = Math.floor(v / 4294967296);
      dv.setUint32(p, (v - hi * 4294967296) >>> 0, true); dv.setInt32(p + 4, hi | 0, true); p += 8;
    };
    const wBytes = (b) => { hdr.set(b, p); p += b.length; };
    hdr[0] = 0x47; hdr[1] = 0x47; hdr[2] = 0x55; hdr[3] = 0x46; p = 4;
    wU32(3); wU64(tEnc.length); wU64(kvEnc.length);
    for (const kv of kvEnc) {
      wU64(kv.kb.length); wBytes(kv.kb); wU32(kv.ev.t);
      const ev = kv.ev;
      if (ev.t === 7) hdr[p++] = ev.v ? 1 : 0;
      else if (ev.t === 8) { wU64(ev.sb.length); wBytes(ev.sb); }
      else if (ev.t === 4) wU32(ev.v);
      else if (ev.t === 5) wI32(ev.v);
      else if (ev.t === 6) wF32(ev.v);
      else if (ev.t === 10) wU64(ev.v);
      else if (ev.t === 11) wI64(ev.v);
      else if (ev.t === 12) wF64(ev.v);
      else if (ev.t === 9 && ev.at === 8) { wU32(8); wU64(ev.items.length); for (const it of ev.items) { wU64(it.length); wBytes(it); } }
      else if (ev.t === 9) {
        wU32(ev.at); wU64(ev.arr.length);
        if (LE && ArrayBuffer.isView(ev.arr)) wBytes(new Uint8Array(ev.arr.buffer, ev.arr.byteOffset, ev.arr.byteLength));
        else {
          for (let i = 0; i < ev.arr.length; i++) {
            if (ev.at === 7) hdr[p++] = ev.arr[i] ? 1 : 0;
            else if (ev.at === 0 || ev.at === 1) hdr[p++] = ev.arr[i] & 0xff;
            else if (ev.at === 2 || ev.at === 3) { dv.setUint16(p, ev.arr[i] & 0xffff, true); p += 2; }
            else if (ev.at === 5) wI32(ev.arr[i]);
            else if (ev.at === 6) wF32(ev.arr[i]);
            else if (ev.at === 10) wU64(Number(ev.arr[i]));
            else if (ev.at === 11) wI64(Number(ev.arr[i]));
            else if (ev.at === 12) wF64(ev.arr[i]);
            else wU32(ev.arr[i]);
          }
        }
      }
    }
    for (const te of tEnc) {
      const t = te.t;
      wU64(te.nb.length); wBytes(te.nb); wU32(t.shape.length);
      for (let d = t.shape.length - 1; d >= 0; d--) wU64(t.shape[d]);
      wU32(te.tc); wU64(te.off);
    }
    return { ok: true, hdr: hdr, tEnc: tEnc, base: base, dataOff: dataOff, totalBytes: base + dataOff, al: al };
  };

  /* ---- 二重走査なし・絶対バックアップ・ストリーミング書出し対応モデル編集エンジン ---- */
  const openEditor = (src, edOpt) => {
    edOpt = edOpt || {};
    if (src && typeof src === 'object' && src.streaming) return bad('streaming_unsupported');
    const parsed = (src && typeof src === 'object' && src.ok === true && src.by && src.u8) ? src : parse(src);
    if (!parsed || !parsed.ok) return bad((parsed && parsed.why) || 'parse');
    const origU8 = parsed.u8;
    const origCrc = crc32(origU8);
    const undoBudgetBytes = Math.max(4 * 1024 * 1024, Math.floor(Number(edOpt.undoBudgetBytes)) || (256 * 1024 * 1024));
    const cloneMeta = (md) => {
      const o = Object.create(null);
      for (const k of Object.keys(md || {})) {
        const v = md[k];
        if (Array.isArray(v)) o[k] = v.slice();
        else if (ArrayBuffer.isView(v)) o[k] = new v.constructor(v);
        else o[k] = v;
      }
      return o;
    };
    const cloneEntry = (e) => ({ name: e.name, dtype: e.dtype, shape: e.shape.slice(), n: e.n, off: e.off, nbytes: e.nbytes, run: e.run, srcOff: e.srcOff, _u8: e._u8, f32: e.f32, raw: e.raw, dirty: e.dirty });
    const makeOrigState = () => {
      const ts = parsed.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, off: t.off, nbytes: t.nbytes, run: t.run, srcOff: t.off, _u8: t._u8 || origU8, f32: null, raw: null, dirty: false }));
      const by = Object.create(null);
      for (let i = 0; i < ts.length; i++) by[ts[i].name] = ts[i];
      return { kind: parsed.kind, meta: cloneMeta(parsed.meta), tensors: ts, by: by };
    };
    let st = makeOrigState();
    const undoStack = [], redoStack = [];
    const snapBytes = (sn) => {
      if (sn.kind === 'delta') return 256;
      let b = 4096;
      const seen = new Set();
      for (let i = 0; i < sn.tensors.length; i++) {
        const t = sn.tensors[i];
        if (t.f32 && !seen.has(t.f32.buffer)) { seen.add(t.f32.buffer); b += t.f32.byteLength; }
        if (t.raw && !seen.has(t.raw.buffer)) { seen.add(t.raw.buffer); b += t.raw.byteLength; }
      }
      return b;
    };
    const snap = () => {
      const s = { kind: 'snap', stKind: st.kind, meta: cloneMeta(st.meta), tensors: st.tensors.map(cloneEntry), bytes: 0 };
      s.bytes = snapBytes(s);
      return s;
    };
    const restoreSnap = (sn) => {
      const ts = sn.tensors.map(cloneEntry), by = Object.create(null);
      for (let i = 0; i < ts.length; i++) by[ts[i].name] = ts[i];
      st = { kind: sn.stKind || sn.kind, meta: cloneMeta(sn.meta), tensors: ts, by: by };
    };
    const trimUndoBudget = () => {
      let tot = 0;
      for (let i = 0; i < undoStack.length; i++) tot += undoStack[i].bytes || 256;
      while (undoStack.length > 1 && (undoStack.length > 32 || tot > undoBudgetBytes)) {
        const dropped = undoStack.shift();
        tot -= dropped.bytes || 256;
      }
    };
    const pushUndo = () => { undoStack.push(snap()); trimUndoBudget(); redoStack.length = 0; };
    const pushDelta = (undoFn, redoFn) => {
      undoStack.push({ kind: 'delta', undo: undoFn, redo: redoFn, bytes: 256 });
      trimUndoBudget();
      redoStack.length = 0;
    };
    const checkAborted = (sig) => !!(sig && sig.aborted);
    const getF32 = (t) => {
      if (t.f32) return t.f32;
      if (t.raw) return toF32({ u8: t.raw, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: 0, nbytes: t.raw.length, run: !!(TY[t.dtype] && TY[t.dtype].run) } } }, 'x');
      if (t.srcOff >= 0) return toF32({ u8: t._u8 || origU8, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: t.srcOff, nbytes: t.nbytes, run: t.run } } }, 'x');
      return null;
    };
    /* オンザフライ即時量子化格納 (t.f32 を残さず t.raw へ圧縮しヒープ爆発を防止) */
    const commitEncoded = (t, targetTy, f32, imatrix) => {
      const nb = bytesOf(targetTy, t.shape, t.n);
      if (nb < 0) return false;
      const raw = new Uint8Array(nb);
      const written = encodeTensorTo(targetTy, f32, raw, 0, imatrix);
      if (written < 0) return false;
      t.dtype = targetTy;
      t.nbytes = nb;
      t.raw = raw;
      t.f32 = null;
      t.run = true;
      t.dirty = true;
      return true;
    };
    /* 大語彙対応チャンク出力 LoRA / DoRA マージ (全体 [V, D] F32 展開を回避し直接圧縮バイトへ書込; GGUF & HF Safetensors 対応) */
    const mergeOutputChunked = (tOutSrc, BoW, AoW, rank, sc, V, D, chunkRows, magVec, strength) => {
      const outKey = st.by['output.weight'] ? 'output.weight' : (st.by['lm_head.weight'] ? 'lm_head.weight' : null);
      const targetRef = (outKey ? st.by[outKey] : null) || st.by['token_embd.weight'] || st.by['model.embed_tokens.weight'] || tOutSrc;
      if (!targetRef) return false;
      const oTy = encodeCheck(targetRef.dtype, [V, D]) ? targetRef.dtype : 'F32';
      const outTotalBytes = bytesOf(oTy, [V, D], V * D);
      const outRowBytes = bytesOf(oTy, [1, D], D);
      const srcRowBytes = bytesOf(tOutSrc.dtype, [1, D], D);
      if (outTotalBytes < 0 || outRowBytes < 0 || srcRowBytes < 0) return false;
      const outRaw = new Uint8Array(outTotalBytes);
      const cRows = Math.max(1, Math.min(V, chunkRows || 4096));
      const chunkBuf = new Float32Array(cRows * D);
      const srcU8 = tOutSrc.raw || (tOutSrc._u8 || origU8);
      const srcBaseOff = tOutSrc.raw ? 0 : tOutSrc.srcOff;
      const hasMag = !!(magVec && magVec.length === V && strength !== 0);
      const str = typeof strength === 'number' ? strength : 1.0;
      for (let v0 = 0; v0 < V; v0 += cRows) {
        const vc = Math.min(cRows, V - v0);
        const sub = chunkBuf.subarray(0, vc * D);
        if (tOutSrc.f32) {
          sub.set(tOutSrc.f32.subarray(v0 * D, (v0 + vc) * D));
        } else {
          const dec = toF32({ u8: srcU8, by: { c: { name: 'c', dtype: tOutSrc.dtype, shape: [vc, D], n: vc * D, off: srcBaseOff + v0 * srcRowBytes, nbytes: vc * srcRowBytes, run: true } } }, 'c');
          if (!dec) return false;
          sub.set(dec);
        }
        for (let i = 0; i < vc; i++) {
          const vIdx = v0 + i, ob = vIdx * rank, ow = i * D;
          let bSq = 0;
          if (hasMag) { for (let d = 0; d < D; d++) { const bv = sub[ow + d]; bSq += bv * bv; } }
          for (let k = 0; k < rank; k++) {
            const bVal = sc * BoW[ob + k], oa = k * D;
            for (let d = 0; d < D; d++) sub[ow + d] += bVal * AoW[oa + d];
          }
          if (hasMag) {
            let nSq = 0;
            for (let d = 0; d < D; d++) { const v = sub[ow + d]; nSq += v * v; }
            const baseN = Math.sqrt(bSq + 1e-12);
            const effMag = baseN + (magVec[vIdx] - baseN) * str;
            const ratio = effMag / Math.sqrt(nSq + 1e-12);
            for (let d = 0; d < D; d++) sub[ow + d] *= ratio;
          }
        }
        if (encodeTensorTo(oTy, sub, outRaw, v0 * outRowBytes) < 0) return false;
      }
      if (outKey) {
        const tOut = st.by[outKey];
        tOut.dtype = oTy; tOut.nbytes = outRaw.length; tOut.raw = outRaw; tOut.f32 = null; tOut.run = true; tOut.dirty = true;
      } else {
        const dstName = st.kind === 'safepensor' ? 'lm_head.weight' : 'output.weight';
        const newOut = { name: dstName, dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: outRaw.length, run: true, srcOff: 0, f32: null, raw: outRaw, dirty: true };
        st.tensors.push(newOut);
        st.by[dstName] = newOut;
      }
      return true;
    };
    const getOrigF32 = (name) => {
      const ot = parsed.by[name];
      if (!ot) return null;
      return toF32({ u8: ot._u8 || origU8, by: { x: { name: 'x', dtype: ot.dtype, shape: ot.shape, n: ot.n, off: ot.off, nbytes: ot.nbytes, run: ot.run } } }, 'x');
    };
    /* ゼロ再シリアライズ: st のテンソルビューから直接モデルをロード (exportGGUF + parse 撤廃) */
    const loadModelFromState = () => {
      const virtBy = Object.create(null);
      const virtTensors = new Array(st.tensors.length);
      for (let i = 0; i < st.tensors.length; i++) {
        const t = st.tensors[i];
        let u8View = t._u8 || origU8, off = t.srcOff;
        if (t.raw) { u8View = t.raw; off = 0; }
        else if (t.f32) {
          const nb = bytesOf(t.dtype, t.shape, t.n);
          const tmp = new Uint8Array(nb);
          encodeTensorTo(t.dtype, t.f32, tmp, 0);
          u8View = tmp; off = 0;
        }
        const vt = { name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, off: off, nbytes: t.nbytes, run: t.run, _u8: u8View };
        virtTensors[i] = vt;
        virtBy[t.name] = vt;
      }
      return load({ ok: true, kind: st.kind, meta: cloneMeta(st.meta), u8: origU8, tensors: virtTensors, by: virtBy });
    };
    /* アーキテクチャ非依存の層名検出 (blk.N. / model.layers.N. / layers.N. / transformer.h.N.) */
    const LAYER_RE = /^(blk\.|model\.layers\.|layers\.|transformer\.h\.)(\d+)\.(.+)$/;
    const detectLayerPrefix = (tensors) => {
      for (let i = 0; i < tensors.length; i++) {
        const m = LAYER_RE.exec(tensors[i].name);
        if (m) return m[1];
      }
      return 'blk.';
    };
    const updateBlockCountMeta = (count) => {
      const arch = String(st.meta['general.architecture'] || '').trim();
      const archKey = arch ? (arch + '.block_count') : '';
      if (archKey && (archKey in st.meta)) st.meta[archKey] = count;
      if ('llama.block_count' in st.meta) st.meta['llama.block_count'] = count;
      if (archKey && !(archKey in st.meta) && !('llama.block_count' in st.meta)) st.meta[archKey] = count;
    };
    let TE = null;
    try { if (typeof TextEncoder === 'function') TE = new TextEncoder(); } catch (e) { TE = null; }
    const utf8BytesOf = (s) => TE ? TE.encode(String(s)) : new Uint8Array(u8of(String(s)));

    /* 共通 GGUF / Safetensors ヘッダ生成ビルダー (共有 _buildGGUFHeader を利用) */
    const buildGGUFPlan = () => _buildGGUFHeader(st.meta, st.tensors, st.kind, 32);
    const buildSafetensorsPlan = (sopt) => {
      sopt = sopt || {};
      const prefTy = (sopt.dtype === 'F16' || sopt.dtype === 'BF16' || sopt.dtype === 'F32' || sopt.dtype === 'F8_E4M3') ? sopt.dtype : null;
      const header = Object.create(null);
      const mdOut = Object.create(null);
      if (st.kind === 'safepensor') {
        for (const k of Object.keys(st.meta)) mdOut[k] = String(st.meta[k]);
      } else {
        const mt = metaOf({ kind: st.kind, meta: st.meta });
        if (st.meta['general.name']) mdOut.name = String(st.meta['general.name']);
        if (mt.cfg) {
          const aOut = { heads: mt.cfg.heads, ctx: mt.cfg.ctx, theta: mt.cfg.theta, eps: mt.cfg.eps };
          if (mt.cfg.kvHeads) aOut.kvHeads = mt.cfg.kvHeads;
          mdOut.arch = JSON.stringify(aOut);
        }
        if (mt.merges) mdOut.merges = JSON.stringify(mt.merges);
      }
      if (!('maker' in mdOut)) mdOut.maker = 'NanoJSLLM (kk9287lo / Phoenix_APT)';
      if (Object.keys(mdOut).length) header.__metadata__ = mdOut;
      let dataOff = 0;
      const plan = [];
      for (const t of st.tensors) {
        let outTy = t.dtype, outNb = t.nbytes, needTrans = false;
        if (!ST_TY[t.dtype]) {
          outTy = prefTy || 'F32';
          outNb = bytesOf(outTy, t.shape, t.n);
          needTrans = true;
        } else if (prefTy && prefTy !== t.dtype && t.run && t.shape.length >= 2 && encodeCheck(prefTy, t.shape)) {
          outTy = prefTy;
          outNb = bytesOf(outTy, t.shape, t.n);
          needTrans = true;
        }
        header[t.name] = { dtype: outTy, shape: t.shape.slice(), data_offsets: [dataOff, dataOff + outNb] };
        plan.push({ t: t, outTy: outTy, outNb: outNb, off: dataOff, needTrans: needTrans });
        dataOff += outNb;
      }
      const metaBytes = utf8BytesOf(JSON.stringify(header));
      const hdr = new Uint8Array(8 + metaBytes.length);
      const dv = new DataView(hdr.buffer);
      dv.setUint32(0, metaBytes.length >>> 0, true); dv.setUint32(4, 0, true);
      hdr.set(metaBytes, 8);
      return { ok: true, hdr: hdr, mdOut: mdOut, plan: plan, base: hdr.length, dataOff: dataOff, totalBytes: hdr.length + dataOff };
    };

    const isSafeKey = (k) => typeof k === 'string' && k.length > 0 && k.length <= LIM.name && k !== '__proto__' && k !== 'constructor' && k !== 'prototype';
    let lastLoRAAdapter = null;
    const ed = {
      ok: true,
      loadModel: () => loadModelFromState(),
      verifyBackup: () => { const cur = crc32(origU8); return { ok: cur === origCrc, crc32: cur, expected: origCrc, bytes: origU8.length }; },
      backup: () => ({ u8: origU8.slice(), crc32: origCrc, bytes: origU8.length, kind: parsed.kind }),
      restoreBackup: () => { if (crc32(origU8) !== origCrc) return false; pushUndo(); st = makeOrigState(); return true; },
      canUndo: () => undoStack.length > 0,
      canRedo: () => redoStack.length > 0,
      undoStats: () => {
        let bytes = 0;
        for (let i = 0; i < undoStack.length; i++) bytes += undoStack[i].bytes || 256;
        return { count: undoStack.length, redoCount: redoStack.length, bytes: bytes, budgetBytes: undoBudgetBytes };
      },
      undo: () => {
        if (!undoStack.length) return false;
        const ent = undoStack.pop();
        if (ent.kind === 'delta') { ent.undo(); redoStack.push(ent); return true; }
        redoStack.push(snap());
        restoreSnap(ent);
        return true;
      },
      redo: () => {
        if (!redoStack.length) return false;
        const ent = redoStack.pop();
        if (ent.kind === 'delta') { ent.redo(); undoStack.push(ent); trimUndoBudget(); return true; }
        undoStack.push(snap());
        trimUndoBudget();
        restoreSnap(ent);
        return true;
      },
      state: () => ({ kind: st.kind, meta: st.meta, tensors: st.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, nbytes: t.nbytes, run: t.run, dirty: t.dirty })), dirtyCount: st.tensors.filter((t) => t.dirty).length, origCrc: origCrc, origBytes: origU8.length }),
      stats: (name) => {
        const t = st.by[name]; if (!t) return null;
        const f = getF32(t); if (!f) return null;
        let mn = Infinity, mx = -Infinity, sum = 0, sq = 0, zeros = 0, nans = 0, infs = 0;
        for (let i = 0; i < f.length; i++) {
          const v = f[i];
          if (Number.isNaN(v)) { nans++; continue; }
          if (!isFinite(v)) { infs++; continue; }
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          if (v === 0) zeros++;
          sum += v; sq += v * v;
        }
        const valid = f.length - nans - infs;
        const hist = new Array(16).fill(0);
        if (valid > 0 && mx > mn) {
          const inv = 15.9999 / (mx - mn);
          for (let i = 0; i < f.length; i++) { const v = f[i]; if (isFinite(v)) hist[(v - mn) * inv | 0]++; }
        } else if (valid > 0) hist[0] = valid;
        return { n: f.length, dtype: t.dtype, shape: t.shape.slice(), min: valid ? mn : 0, max: valid ? mx : 0, mean: valid ? sum / valid : 0, rms: valid ? Math.sqrt(sq / valid) : 0, l2: Math.sqrt(sq), sparsity: f.length ? zeros / f.length : 0, nanCount: nans, infCount: infs, hist: hist };
      },
      setMeta: (k, v) => {
        if (!isSafeKey(k)) return false;
        const had = k in st.meta, prev = st.meta[k];
        pushDelta(() => { if (had) st.meta[k] = prev; else delete st.meta[k]; }, () => { st.meta[k] = v; });
        st.meta[k] = v;
        return true;
      },
      deleteMeta: (k) => {
        if (!isSafeKey(k) || !(k in st.meta)) return false;
        const prev = st.meta[k];
        pushDelta(() => { st.meta[k] = prev; }, () => { delete st.meta[k]; });
        delete st.meta[k];
        return true;
      },
      renameTensor: (oldName, newName) => {
        if (!isSafeKey(oldName) || !isSafeKey(newName) || oldName === newName || !st.by[oldName] || st.by[newName]) return false;
        const t0 = st.by[oldName], prevDirty = t0.dirty;
        pushDelta(() => {
          const cur = st.by[newName];
          if (!cur) return;
          delete st.by[newName]; cur.name = oldName; cur.dirty = prevDirty; st.by[oldName] = cur;
        }, () => {
          const cur = st.by[oldName];
          if (!cur) return;
          delete st.by[oldName]; cur.name = newName; cur.dirty = true; st.by[newName] = cur;
        });
        delete st.by[oldName]; t0.name = newName; t0.dirty = true; st.by[newName] = t0;
        return true;
      },
      deleteTensor: (name) => {
        const t = st.by[name]; if (!t) return false;
        pushUndo(); delete st.by[name];
        st.tensors = st.tensors.filter((x) => x.name !== name);
        return true;
      },
      cloneTensor: (srcName, dstName) => {
        const t = st.by[srcName]; if (!t || !isSafeKey(dstName) || st.by[dstName]) return false;
        pushUndo();
        const cp = cloneEntry(t); cp.name = dstName; cp.dirty = true;
        if (t.f32) cp.f32 = Float32Array.from(t.f32);
        else if (t.raw) cp.raw = Uint8Array.from(t.raw);
        else cp.raw = (t._u8 || origU8).slice(t.srcOff, t.srcOff + t.nbytes);
        st.tensors.push(cp); st.by[dstName] = cp;
        return true;
      },
      stripLayer: (idx) => {
        const lPfx = detectLayerPrefix(st.tensors);
        let prevMaxL = 0;
        for (const t of st.tensors) {
          const m = LAYER_RE.exec(t.name);
          if (m && m[1] === lPfx) prevMaxL = Math.max(prevMaxL, Number(m[2]) + 1);
        }
        const targetIdx = idx < 0 ? (prevMaxL + idx) : idx;
        if (targetIdx < 0 || targetIdx >= prevMaxL) return 0;
        const pfx = lPfx + targetIdx + '.';
        const rem = st.tensors.filter((t) => !t.name.startsWith(pfx));
        if (rem.length === st.tensors.length) return 0;
        const removed = st.tensors.length - rem.length;
        pushUndo();
        st.tensors = rem; st.by = Object.create(null);
        let maxL = 0;
        for (const t of st.tensors) {
          const m = LAYER_RE.exec(t.name);
          if (m && m[1] === lPfx) {
            const bi = Number(m[2]);
            const nbi = bi > targetIdx ? (bi - 1) : bi;
            if (bi > targetIdx) { t.name = lPfx + nbi + '.' + m[3]; t.dirty = true; }
            if (nbi + 1 > maxL) maxL = nbi + 1;
          }
          st.by[t.name] = t;
        }
        // Splice per-layer metadata arrays (e.g. head_count, feed_forward_length, sliding_window_pattern)
        if (prevMaxL > 1) {
          for (const mk of Object.keys(st.meta)) {
            if (/^tokenizer\./.test(mk)) continue;
            const mv = st.meta[mk];
            if (Array.isArray(mv) && mv.length === prevMaxL) {
              const cp = mv.slice(); cp.splice(targetIdx, 1); st.meta[mk] = cp;
            } else if (ArrayBuffer.isView(mv) && mv.length === prevMaxL) {
              const cp = new mv.constructor(prevMaxL - 1);
              cp.set(mv.subarray(0, targetIdx), 0);
              cp.set(mv.subarray(targetIdx + 1), targetIdx);
              st.meta[mk] = cp;
            }
          }
        }
        updateBlockCountMeta(maxL);
        return removed;
      },
      transformTensor: (name, op) => {
        const t = st.by[name]; if (!t) return bad('missing');
        const srcF = getF32(t); if (!srcF) return bad('dtype');
        pushUndo();
        const out = Float32Array.from(srcF);
        op = op || {};
        if (op.sanitize) {
          let sum = 0, vc = 0;
          for (let i = 0; i < out.length; i++) if (isFinite(out[i])) { sum += out[i]; vc++; }
          const fill = op.sanitize === 'mean' && vc ? sum / vc : 0;
          for (let i = 0; i < out.length; i++) if (!isFinite(out[i])) out[i] = fill;
        }
        if (typeof op.scale === 'number' && op.scale !== 1) for (let i = 0; i < out.length; i++) out[i] *= op.scale;
        if (typeof op.bias === 'number' && op.bias !== 0) for (let i = 0; i < out.length; i++) out[i] += op.bias;
        if (typeof op.clampMin === 'number' || typeof op.clampMax === 'number') {
          const lo = typeof op.clampMin === 'number' ? op.clampMin : -Infinity;
          const hi = typeof op.clampMax === 'number' ? op.clampMax : Infinity;
          for (let i = 0; i < out.length; i++) { if (out[i] < lo) out[i] = lo; else if (out[i] > hi) out[i] = hi; }
        }
        if (typeof op.pruneThreshold === 'number' && op.pruneThreshold > 0) {
          const th = op.pruneThreshold;
          for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) < th) out[i] = 0;
        }
        if (typeof op.prunePercent === 'number' && op.prunePercent > 0 && op.prunePercent < 100) {
          const mags = new Float32Array(out.length);
          for (let i = 0; i < out.length; i++) mags[i] = Math.abs(out[i]);
          const cutK = Math.min(out.length - 1, Math.floor((out.length * op.prunePercent) / 100));
          const th = _quickselect(mags, cutK);
          for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) <= th) out[i] = 0;
        }
        if (typeof op.noise === 'number' && op.noise > 0) {
          const rng = rng32(op.seed || 42), ep = op.noise;
          for (let i = 0; i < out.length; i++) out[i] += (rng() * 2 - 1) * ep;
        }
        const targetTy = op.dtype && encodeCheck(op.dtype, t.shape) ? op.dtype : (TY[t.dtype] && encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32');
        if (!commitEncoded(t, targetTy, out, op.imatrix)) return bad('encode');
        return { ok: true, name: name, dtype: t.dtype, nbytes: t.nbytes };
      },
      /* キャリブレーション文から各層別フック経由で真のチャネル別活性二乗和 (imatrix) を算出 */
      computeImatrix: (texts, opt) => {
        opt = opt || {};
        const list = Array.isArray(texts) && texts.length ? texts : [String(texts || 'Hello world. The quick brown fox jumps over the lazy dog.')];
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const M = loadModelFromState();
        if (!M || !M.ok) return bad((M && M.why) || 'load');
        const maxTokens = Math.max(8, (opt.maxTokens | 0) || 128);
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const lPfx = detectLayerPrefix(st.tensors);
        const imatrix = Object.create(null);
        const accVec = (name, vec) => {
          let dst = imatrix[name];
          if (!dst) { dst = new Float32Array(vec.length); imatrix[name] = dst; }
          for (let i = 0; i < vec.length; i++) { const v = vec[i]; dst[i] += v * v; }
        };
        const accIf = (name, vec) => { if (st.by[name]) accVec(name, vec); };
        let totalTok = 0;
        const S = session(M);
        S._onLayerAct = (l, kind, vec) => {
          if (!vec || !vec.length) return;
          if (kind === 'attn_in') {
            const p = lPfx + l + '.';
            accIf(p + 'attn_q.weight', vec); accIf(p + 'attn_k.weight', vec); accIf(p + 'attn_v.weight', vec); accIf(p + 'attn_qkv.weight', vec);
            accIf(p + 'self_attn.q_proj.weight', vec); accIf(p + 'self_attn.k_proj.weight', vec); accIf(p + 'self_attn.v_proj.weight', vec); accIf(p + 'self_attn.qkv_proj.weight', vec);
          } else if (kind === 'attn_out') {
            accIf(lPfx + l + '.attn_output.weight', vec);
            accIf(lPfx + l + '.self_attn.o_proj.weight', vec);
          } else if (kind === 'ffn_in') {
            const p = lPfx + l + '.';
            accIf(p + 'ffn_gate.weight', vec); accIf(p + 'ffn_up.weight', vec);
            accIf(p + 'mlp.gate_proj.weight', vec); accIf(p + 'mlp.up_proj.weight', vec);
          } else if (kind === 'ffn_down_in') {
            accIf(lPfx + l + '.ffn_down.weight', vec);
            accIf(lPfx + l + '.mlp.down_proj.weight', vec);
          } else if (kind === 'out_in') {
            if (st.by['output.weight']) accVec('output.weight', vec);
            else if (st.by['lm_head.weight']) accVec('lm_head.weight', vec);
            else if (st.by['token_embd.weight']) accVec('token_embd.weight', vec);
            else if (st.by['model.embed_tokens.weight']) accVec('model.embed_tokens.weight', vec);
          }
        };
        try {
          for (let ti = 0; ti < list.length && totalTok < maxTokens; ti++) {
            if (checkAborted(opt.signal)) return bad('aborted');
            const ids = M.tok ? M.tok.encode(String(list[ti] || '')) : [];
            if (!ids.length) continue;
            S.pos = 0;
            if (S.rec) {
              for (let rl = 0; rl < S.rec.length; rl++) {
                const stR = S.rec[rl];
                if (!stR) continue;
                for (const rk of Object.keys(stR)) { if (ArrayBuffer.isView(stR[rk])) stR[rk].fill(0); }
              }
            }
            if (S.ink) { for (const ik of Object.keys(S.ink)) { if (ArrayBuffer.isView(S.ink[ik])) S.ink[ik].fill(0); } }
            for (let p = 0; p < ids.length && totalTok < maxTokens && S.pos < M.ctx; p++) {
              if (checkAborted(opt.signal)) return bad('aborted');
              step(S, ids[p], false);
              totalTok++;
              if (onProgress && (totalTok % 8 === 0)) onProgress({ done: totalTok, total: maxTokens });
            }
          }
        } finally {
          S._onLayerAct = null;
          zeroizeSession(S);
        }
        const inv = totalTok > 0 ? (1 / totalTok) : 1;
        for (const k of Object.keys(imatrix)) {
          const a = imatrix[k];
          for (let i = 0; i < a.length; i++) a[i] = Math.max(1e-6, a[i] * inv);
        }
        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        return { ok: true, imatrix: imatrix, tokens: totalTok, tensors: Object.keys(imatrix).length, ms: +ms.toFixed(1) };
      },
      requantize: (dtype, opt) => {
        opt = opt || {};
        const isRecipe = !!(QUANT_RECIPES && QUANT_RECIPES[dtype]);
        if (!isRecipe && !encodeCheck(dtype, [256])) return bad('dtype');
        const only2D = opt.only2D !== false;
        const nameSet = Array.isArray(opt.names) ? new Set(opt.names) : null;
        const imMap = (opt.imatrix && typeof opt.imatrix === 'object') ? (opt.imatrix.imatrix || opt.imatrix) : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        let totalLayers = 0;
        for (const t of st.tensors) { const m = LAYER_RE.exec(t.name); if (m) totalLayers = Math.max(totalLayers, Number(m[2]) + 1); }
        let changed = 0;
        const dtypeCounts = Object.create(null);
        pushUndo();
        for (let ti = 0; ti < st.tensors.length; ti++) {
          if (checkAborted(opt.signal)) { restoreSnap(undoStack.pop()); return bad('aborted'); }
          const t = st.tensors[ti];
          if (nameSet && !nameSet.has(t.name)) continue;
          if (!nameSet && only2D && t.shape.length < 2) continue;
          const lm = LAYER_RE.exec(t.name);
          const targetTy = isRecipe ? resolveQuantRecipe(dtype, t.name, t.shape, lm ? Number(lm[2]) : -1, totalLayers) : dtype;
          if (!encodeCheck(targetTy, t.shape)) continue;
          const f = getF32(t); if (!f) continue;
          const imp = imMap ? (imMap[t.name] || (imMap instanceof Float32Array ? imMap : null)) : null;
          if (!commitEncoded(t, targetTy, f, imp)) continue;
          changed++;
          dtypeCounts[targetTy] = (dtypeCounts[targetTy] || 0) + 1;
          if (onProgress) onProgress({ done: ti + 1, total: st.tensors.length, name: t.name, changed: changed, dtype: targetTy });
        }
        if (!changed) { undoStack.pop(); return { ok: true, changed: 0 }; }
        return { ok: true, changed: changed, dtype: dtype, recipe: isRecipe, dtypeCounts: dtypeCounts };
      },
      mergeWith: (otherSrcOrList, opt) => {
        opt = opt || {};
        const rawList = Array.isArray(otherSrcOrList) ? otherSrcOrList : [otherSrcOrList];
        if (!rawList.length) return bad('other');
        const others = [];
        for (const item of rawList) {
          if (item && typeof item === 'object' && item.streaming) return bad('streaming_unsupported');
          const p = (item && item.ok && item.by && item.u8) ? item : parse(item);
          if (!p || !p.ok) return bad('other');
          others.push(p);
        }
        if (opt.base && typeof opt.base === 'object' && opt.base.streaming) return bad('streaming_unsupported');
        const baseParsed = opt.base ? ((opt.base.ok && opt.base.by && opt.base.u8) ? opt.base : parse(opt.base)) : null;
        if (opt.base && (!baseParsed || !baseParsed.ok)) return bad('base');
        const alpha = typeof opt.alpha === 'number' ? Math.max(0, Math.min(1, opt.alpha)) : 0.5;
        const VALID_MODES = { linear: 1, slerp: 1, ties: 1, dare: 1, model_stock: 1, della: 1 };
        const mode = VALID_MODES[opt.mode] ? opt.mode : 'linear';
        const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
        const dellaEps = typeof opt.epsilon === 'number' ? Math.max(0, Math.min(0.49, opt.epsilon)) : Math.min(0.15, Math.min(density - 0.05, 1 - density));
        const skip1D = !!opt.skip1D;
        const mergeRng = (mode === 'dare' || mode === 'della') ? rng32(opt.seed || 42) : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const layerAlphas = opt.layerAlphas || null;
        let maxLayers = 1;
        for (const t of st.tensors) { const m = LAYER_RE.exec(t.name); if (m) maxLayers = Math.max(maxLayers, Number(m[2]) + 1); }
        const interpCurve = (arr, lIdx) => {
          if (!Array.isArray(arr) || !arr.length) return alpha;
          if (lIdx < 0) return typeof arr[0] === 'number' ? Math.max(0, Math.min(1, arr[0])) : alpha;
          if (arr.length === 1) return Math.max(0, Math.min(1, arr[0]));
          if (lIdx < arr.length && arr.length >= maxLayers) return Math.max(0, Math.min(1, arr[lIdx]));
          const pos = (lIdx / Math.max(1, maxLayers - 1)) * (arr.length - 1);
          const i0 = Math.floor(pos), i1 = Math.min(arr.length - 1, i0 + 1), fr = pos - i0;
          return Math.max(0, Math.min(1, arr[i0] * (1 - fr) + arr[i1] * fr));
        };
        const getAlphaFor = (tName) => {
          if (!layerAlphas) return alpha;
          const m = LAYER_RE.exec(tName);
          const lIdx = m ? Number(m[2]) : -1;
          if (typeof layerAlphas === 'function') {
            const v = layerAlphas(lIdx, tName);
            return typeof v === 'number' ? Math.max(0, Math.min(1, v)) : alpha;
          }
          if (Array.isArray(layerAlphas)) return interpCurve(layerAlphas, lIdx);
          if (typeof layerAlphas === 'object') {
            const isAttn = /attn_|self_attn|q_proj|k_proj|v_proj|o_proj/.test(tName);
            const isMlp = /ffn_|mlp\.|gate_proj|up_proj|down_proj/.test(tName);
            const curve = isAttn ? layerAlphas.self_attn : (isMlp ? layerAlphas.mlp : layerAlphas.other);
            if (typeof curve === 'number') return Math.max(0, Math.min(1, curve));
            if (Array.isArray(curve)) return interpCurve(curve, lIdx);
          }
          return alpha;
        };
        // Unified weight normalizer across ALL merge modes (respecting per-tensor matched model subset!)
        const resolveWeights = (matchedIdxs, aLoc) => {
          const nFbs = matchedIdxs.length, nM = nFbs + 1;
          if (Array.isArray(opt.weights)) {
            if (opt.weights.length === others.length + 1) {
              const outW = [opt.weights[0]];
              for (let i = 0; i < nFbs; i++) outW.push(opt.weights[matchedIdxs[i] + 1]);
              return outW;
            }
            if (opt.weights.length === others.length) {
              const picked = [];
              let sumO = 0;
              for (let i = 0; i < nFbs; i++) { const w = opt.weights[matchedIdxs[i]]; picked.push(w); sumO += w; }
              return [Math.max(0, 1 - sumO)].concat(picked);
            }
          }
          return nM === 2 ? [1 - aLoc, aLoc] : [1 - aLoc].concat(new Array(nFbs).fill(aLoc / nFbs));
        };
        pushUndo();
        let merged = 0;
        const shapeEq = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
        for (let ti = 0; ti < st.tensors.length; ti++) {
          if (checkAborted(opt.signal)) { restoreSnap(undoStack.pop()); return bad('aborted'); }
          const t = st.tensors[ti];
          if (skip1D && t.shape.length < 2) continue;
          const fa = getF32(t);
          if (!fa) continue;
          const fbs = [], matchedIdxs = [];
          for (let mi = 0; mi < others.length; mi++) {
            const ob = others[mi].by[t.name];
            if (!ob || ob.n !== t.n || !shapeEq(t.shape, ob.shape)) continue;
            const fb = toF32(others[mi], ob);
            if (fb) { fbs.push(fb); matchedIdxs.push(mi); }
          }
          if (!fbs.length) continue;
          const aLoc = getAlphaFor(t.name);
          const out = new Float32Array(t.n);
          const baseT = baseParsed && baseParsed.by[t.name];
          const fBase = baseT && baseT.n === t.n && shapeEq(t.shape, baseT.shape) ? toF32(baseParsed, baseT) : null;
          if (mode === 'slerp') {
            const fb = fbs[0];
            let na = 0, nb = 0, dot = 0;
            for (let i = 0; i < t.n; i++) { na += fa[i] * fa[i]; nb += fb[i] * fb[i]; dot += fa[i] * fb[i]; }
            na = Math.sqrt(na); nb = Math.sqrt(nb);
            if (na > 1e-12 && nb > 1e-12) {
              const cosT = Math.max(-1, Math.min(1, dot / (na * nb)));
              if (Math.abs(cosT) > 0.9995) {
                for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - aLoc) + fb[i] * aLoc;
              } else {
                const theta = Math.acos(cosT), sinT = Math.sin(theta);
                const w0 = Math.sin((1 - aLoc) * theta) / sinT, w1 = Math.sin(aLoc * theta) / sinT;
                const mag = na * (1 - aLoc) + nb * aLoc;
                for (let i = 0; i < t.n; i++) out[i] = (fa[i] / na * w0 + fb[i] / nb * w1) * mag;
              }
            } else {
              for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - aLoc) + fb[i] * aLoc;
            }
          } else if (mode === 'model_stock') {
            /* Model Stock (Jang et al. 2024): geometric anchor interpolation toward base via mean pairwise cosine of task vectors */
            const anchor = fBase || fa;
            const cands = fBase ? [fa].concat(fbs) : fbs;
            const nC = cands.length;
            if (nC < 2) {
              for (let i = 0; i < t.n; i++) out[i] = anchor[i] * (1 - aLoc) + cands[0][i] * aLoc;
            } else {
              const ds = new Array(nC), norms = new Float64Array(nC);
              for (let m = 0; m < nC; m++) {
                const d = new Float32Array(t.n);
                let sq = 0;
                for (let i = 0; i < t.n; i++) { const v = cands[m][i] - anchor[i]; d[i] = v; sq += v * v; }
                ds[m] = d; norms[m] = Math.sqrt(sq);
              }
              let cosSum = 0, cosCnt = 0;
              for (let a = 0; a < nC; a++) {
                for (let b = a + 1; b < nC; b++) {
                  if (norms[a] > 1e-12 && norms[b] > 1e-12) {
                    let dot = 0;
                    for (let i = 0; i < t.n; i++) dot += ds[a][i] * ds[b][i];
                    cosSum += Math.max(-0.99, Math.min(0.9999, dot / (norms[a] * norms[b])));
                    cosCnt++;
                  }
                }
              }
              const cosMean = cosCnt > 0 ? Math.max(0, cosSum / cosCnt) : -1;
              const tOpt = cosCnt > 0 ? Math.max(0, Math.min(1, (nC * cosMean) / ((nC - 1) * cosMean + 1))) : aLoc;
              const invN = tOpt / nC;
              for (let i = 0; i < t.n; i++) {
                let avgD = 0;
                for (let m = 0; m < nC; m++) avgD += ds[m][i];
                out[i] = anchor[i] + invN * avgD;
              }
            }
          } else if (mode === 'della') {
            /* DELLA-Mag (Deep et al. 2024): outlier-resilient log-scale histogram magnitude rank + rescale + signed election + disjoint fuse */
            const models = [fa].concat(fbs), nM = models.length;
            const ws = resolveWeights(matchedIdxs, aLoc);
            const scaled = new Array(nM);
            const magTmp = new Float32Array(t.n);
            const eps = dellaEps;
            for (let m = 0; m < nM; m++) {
              const dm = new Float32Array(t.n);
              let maxMag = 0, meanMag = 0;
              for (let i = 0; i < t.n; i++) {
                const v = fBase ? (models[m][i] - fBase[i]) : models[m][i];
                const am = Math.abs(v);
                dm[i] = v; magTmp[i] = am; meanMag += am;
                if (am > maxMag) maxMag = am;
              }
              meanMag /= Math.max(1, t.n);
              const scaleM = Math.max(meanMag, 1e-8);
              const invLogMax = maxMag > 1e-12 ? (255 / Math.log1p(maxMag / scaleM)) : 0;
              const hist = new Uint32Array(256);
              for (let i = 0; i < t.n; i++) hist[Math.min(255, (Math.log1p(magTmp[i] / scaleM) * invLogMax) | 0)]++;
              const cdf = new Float32Array(256);
              let acc = 0, invN = 1 / Math.max(1, t.n);
              for (let b = 0; b < 256; b++) { cdf[b] = (acc + hist[b] * 0.5) * invN; acc += hist[b]; }
              for (let i = 0; i < t.n; i++) {
                const rk = cdf[Math.min(255, (Math.log1p(magTmp[i] / scaleM) * invLogMax) | 0)];
                const keepP = Math.max(0.05, Math.min(1.0, density + eps * (2 * rk - 1)));
                dm[i] = mergeRng() < keepP ? (dm[i] / keepP) : 0;
              }
              scaled[m] = dm;
            }
            for (let i = 0; i < t.n; i++) {
              let sSum = 0;
              for (let m = 0; m < nM; m++) sSum += scaled[m][i] * ws[m];
              const elected = sSum >= 0 ? 1 : -1;
              let num = 0, den = 0;
              for (let m = 0; m < nM; m++) {
                const vw = scaled[m][i] * ws[m];
                if (vw !== 0 && (vw > 0 ? 1 : -1) === elected) { num += vw; den += Math.abs(ws[m]); }
              }
              const val = den > 0 ? (num / den) : 0;
              out[i] = fBase ? (fBase[i] + val) : val;
            }
          } else if (mode === 'ties') {
            /* Task-Vector TIES: ベースモデル差分 (または直接重み) に対し O(N) Quickselect トリム + 符号多数決 + 選択的平均 (3モデル以上対応) */
            const models = [fa].concat(fbs);
            const nM = models.length;
            const ws = resolveWeights(matchedIdxs, aLoc);
            const deltas = new Array(nM), ths = new Float32Array(nM);
            const cutIdx = Math.min(t.n - 1, Math.floor(t.n * (1 - density)));
            const magTmp = new Float32Array(t.n);
            for (let m = 0; m < nM; m++) {
              const dm = fBase ? new Float32Array(t.n) : models[m];
              if (fBase) { for (let i = 0; i < t.n; i++) dm[i] = models[m][i] - fBase[i]; }
              deltas[m] = dm;
              if (density < 1) {
                for (let i = 0; i < t.n; i++) magTmp[i] = Math.abs(dm[i]);
                ths[m] = _quickselect(magTmp, cutIdx);
              }
            }
            for (let i = 0; i < t.n; i++) {
              let signSum = 0;
              for (let m = 0; m < nM; m++) {
                const v = deltas[m][i];
                if (Math.abs(v) >= ths[m]) signSum += v * ws[m];
              }
              const elected = signSum >= 0 ? 1 : -1;
              let num = 0, den = 0;
              for (let m = 0; m < nM; m++) {
                const v = deltas[m][i], vw = v * ws[m];
                if (vw !== 0 && Math.abs(v) >= ths[m] && (vw > 0 ? 1 : -1) === elected) { num += vw; den += Math.abs(ws[m]); }
              }
              let val;
              if (den > 0) val = num / den;
              else if (fBase) val = 0;
              else {
                let lin = 0, wSum = 0;
                for (let m = 0; m < nM; m++) { lin += deltas[m][i] * ws[m]; wSum += Math.abs(ws[m]); }
                val = wSum > 0 ? (lin / wSum) : 0;
              }
              out[i] = fBase ? (fBase[i] + val) : val;
            }
          } else if (mode === 'dare') {
            /* Task-Vector DARE: 統一 weights 対応 + 確率 (1-density) ドロップ & 1/density 再スケール */
            const invD = 1 / density;
            const ws = resolveWeights(matchedIdxs, aLoc);
            if (fBase) {
              for (let i = 0; i < t.n; i++) {
                let acc = fBase[i];
                if (mergeRng() < density) acc += ws[0] * (fa[i] - fBase[i]) * invD;
                for (let m = 0; m < fbs.length; m++) {
                  if (mergeRng() < density) acc += ws[m + 1] * (fbs[m][i] - fBase[i]) * invD;
                }
                out[i] = acc;
              }
            } else {
              for (let i = 0; i < t.n; i++) {
                let acc = fa[i];
                for (let m = 0; m < fbs.length; m++) {
                  if (mergeRng() < density) acc += ws[m + 1] * (fbs[m][i] - fa[i]) * invD;
                }
                out[i] = acc;
              }
            }
          } else {
            const nM = fbs.length + 1;
            const ws = resolveWeights(matchedIdxs, aLoc);
            let wTot = 0; for (let m = 0; m < nM; m++) wTot += ws[m];
            const invW = wTot > 1e-12 ? (1 / wTot) : 1;
            for (let i = 0; i < t.n; i++) {
              let acc = fa[i] * ws[0];
              for (let m = 0; m < fbs.length; m++) acc += fbs[m][i] * ws[m + 1];
              out[i] = acc * invW;
            }
          }
          const targetTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          if (!commitEncoded(t, targetTy, out)) continue;
          merged++;
          if (onProgress) onProgress({ done: ti + 1, total: st.tensors.length, name: t.name, merged: merged });
        }
        if (!merged) undoStack.pop();
        return { ok: true, merged: merged, mode: mode, alpha: alpha, density: density, models: others.length + 1, hasBase: !!baseParsed };
      },
      appendLayersFrom: (otherSrc, layerIndices) => {
        if (otherSrc && typeof otherSrc === 'object' && otherSrc.streaming) return bad('streaming_unsupported');
        const other = (otherSrc && otherSrc.ok && otherSrc.by && otherSrc.u8) ? otherSrc : parse(otherSrc);
        if (!other || !other.ok) return bad('other');
        const idxs = Array.isArray(layerIndices) && layerIndices.length ? layerIndices : [0];
        const dstPfx = detectLayerPrefix(st.tensors);
        const srcPfx = detectLayerPrefix(other.tensors);
        let curL = 0;
        for (const t of st.tensors) {
          const m = LAYER_RE.exec(t.name);
          if (m && m[1] === dstPfx) curL = Math.max(curL, Number(m[2]) + 1);
        }
        pushUndo();
        let addedLayers = 0;
        for (const srcIdx of idxs) {
          const pfx = srcPfx + srcIdx + '.';
          const srcTensors = other.tensors.filter((t) => t.name.startsWith(pfx));
          if (!srcTensors.length) continue;
          const dstIdx = curL + addedLayers;
          for (const ot of srcTensors) {
            const dstName = dstPfx + dstIdx + '.' + ot.name.slice(pfx.length);
            if (st.by[dstName]) continue;
            const srcU8 = ot._u8 || other.u8;
            const rawCopy = srcU8.slice(ot.off, ot.off + ot.nbytes);
            const ent = { name: dstName, dtype: ot.dtype, shape: ot.shape.slice(), n: ot.n, off: 0, nbytes: ot.nbytes, run: ot.run, srcOff: 0, f32: null, raw: rawCopy, dirty: true };
            st.tensors.push(ent);
            st.by[dstName] = ent;
          }
          addedLayers++;
        }
        if (!addedLayers) { undoStack.pop(); return bad('nolayers'); }
        const totalL = curL + addedLayers;
        updateBlockCountMeta(totalL);
        return { ok: true, addedLayers: addedLayers, totalLayers: totalL };
      },
      /* MergeKit スタイル Passthrough Frankenmerge: 複数モデルから任意レイヤスライス配列 [{ src, start, end }, ...] を再構築 */
      frankenmerge: (extraSources, recipe) => {
        if (!Array.isArray(recipe) || !recipe.length) return bad('recipe');
        const extras = Array.isArray(extraSources) ? extraSources : (extraSources ? [extraSources] : []);
        const srcList = [{ isSelf: true, tensors: st.tensors, pfx: detectLayerPrefix(st.tensors) }];
        for (const s of extras) {
          if (s && typeof s === 'object' && s.streaming) return bad('streaming_unsupported');
          const p = (s && s.ok && s.by && s.u8) ? s : parse(s);
          if (!p || !p.ok) return bad('source');
          srcList.push({ isSelf: false, parsed: p, tensors: p.tensors, pfx: detectLayerPrefix(p.tensors) });
        }
        const dstPfx = srcList[0].pfx;
        const nonLayer = st.tensors.filter((t) => !LAYER_RE.test(t.name)).map(cloneEntry);
        const selfSnap = st.tensors.map(cloneEntry);
        const newLayers = [];
        let dstL = 0;
        for (const seg of recipe) {
          const si = (seg && typeof seg.src === 'number') ? (seg.src | 0) : 0;
          if (si < 0 || si >= srcList.length) return bad('recipe_src');
          const srcObj = srcList[si];
          const sStart = Math.max(0, (seg.start | 0));
          const sEnd = Math.max(sStart, (seg.end | 0));
          const pool = srcObj.isSelf ? selfSnap : srcObj.tensors;
          for (let li = sStart; li < sEnd; li++) {
            const pfx = srcObj.pfx + li + '.';
            const match = pool.filter((t) => t.name.startsWith(pfx));
            if (!match.length) continue;
            for (const ot of match) {
              const dstName = dstPfx + dstL + '.' + ot.name.slice(pfx.length);
              let rawCopy;
              if (srcObj.isSelf) {
                if (ot.raw) rawCopy = ot.raw.slice();
                else if (ot.f32) { rawCopy = new Uint8Array(ot.nbytes); encodeTensorTo(ot.dtype, ot.f32, rawCopy, 0); }
                else rawCopy = (ot._u8 || origU8).slice(ot.srcOff, ot.srcOff + ot.nbytes);
              } else {
                rawCopy = (ot._u8 || srcObj.parsed.u8).slice(ot.off, ot.off + ot.nbytes);
              }
              newLayers.push({ name: dstName, dtype: ot.dtype, shape: ot.shape.slice(), n: ot.n, off: 0, nbytes: ot.nbytes, run: ot.run, srcOff: 0, f32: null, raw: rawCopy, dirty: true });
            }
            dstL++;
          }
        }
        if (!dstL) return bad('nolayers');
        pushUndo();
        st.tensors = nonLayer.concat(newLayers);
        st.by = Object.create(null);
        for (const t of st.tensors) st.by[t.name] = t;
        updateBlockCountMeta(dstL);
        return { ok: true, totalLayers: dstL, layers: dstL, tensors: st.tensors.length };
      },
      /* SVD 差分抽出: 現在の重みとベースモデルの差分 (W_cur - W_base) からコンパクトなマルチレイヤ LoRA を抽出 */
      extractLoRA: (baseSrc, opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        if (baseSrc && typeof baseSrc === 'object' && baseSrc.streaming) return bad('streaming_unsupported');
        const baseParsed = (baseSrc && baseSrc.ok && baseSrc.by && baseSrc.u8) ? baseSrc : parse(baseSrc);
        if (!baseParsed || !baseParsed.ok) return bad('base');
        const rank = Math.max(1, Math.min(128, (opt.rank | 0) || 8));
        const alpha = typeof opt.alpha === 'number' ? opt.alpha : rank;
        const useRs = !!opt.rslora;
        const scale = _loraScale(alpha, rank, useRs);
        const invSc = scale !== 0 ? (1 / scale) : 1;
        const powerIters = opt.powerIters !== undefined ? (opt.powerIters | 0) : 2;
        const minDeltaRms = typeof opt.minDeltaRms === 'number' ? opt.minDeltaRms : 1e-6;
        const targetSet = Array.isArray(opt.targetNames) && opt.targetNames.length ? new Set(opt.targetNames) : null;
        let targetRe = null;
        if (opt.targetPattern instanceof RegExp) targetRe = opt.targetPattern;
        else if (typeof opt.targetPattern === 'string' && opt.targetPattern) {
          try { targetRe = new RegExp(opt.targetPattern); } catch (e) { return bad('pattern'); }
        }
        const includeEmbed = !!opt.includeEmbed;
        const includeHead = opt.includeHead !== false;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const modules = [];
        let energySum = 0;
        for (let ti = 0; ti < st.tensors.length; ti++) {
          if (checkAborted(opt.signal)) return bad('aborted');
          const t = st.tensors[ti];
          if (t.shape.length !== 2) continue;
          if (!includeEmbed && /token_embd|embed_tokens|wte/.test(t.name)) continue;
          if (!includeHead && /^output\.weight$|lm_head/.test(t.name)) continue;
          if (targetSet && !targetSet.has(t.name)) continue;
          if (targetRe && !targetRe.test(t.name)) continue;
          const ggufName = _peftStemToGguf(t.name);
          const obKey = baseParsed.by[t.name] ? t.name : _resolveTargetInBy(ggufName, t.name, baseParsed.by);
          const ob = obKey ? baseParsed.by[obKey] : null;
          if (!ob || ob.n !== t.n || ob.shape.length !== 2 || ob.shape[0] !== t.shape[0] || ob.shape[1] !== t.shape[1]) continue;
          const fa = getF32(t), fb = toF32(baseParsed, ob);
          if (!fa || !fb) continue;
          const diff = new Float32Array(t.n);
          let sq = 0;
          for (let i = 0; i < t.n; i++) { const d = fa[i] - fb[i]; diff[i] = d; sq += d * d; }
          if (Math.sqrt(sq / t.n) < minDeltaRms) continue;
          const rows = t.shape[0], cols = t.shape[1];
          const svd = _truncatedSvd(diff, rows, cols, rank, powerIters, (opt.seed || 1337) + ti);
          for (let i = 0; i < svd.B.length; i++) svd.B[i] *= invSc;
          const lm = /^blk\.(\d+)\.([^.]+)\.weight$/.exec(ggufName);
          modules.push({
            target: t.name, ggufName: ggufName, peftName: _ggufNameToPeft(ggufName), stem: t.name,
            layer: lm ? Number(lm[1]) : -1, proj: lm ? lm[2] : (ggufName === 'output.weight' ? 'lm_head' : (ggufName === 'token_embd.weight' ? 'embed' : ggufName)),
            rank: svd.rank, alpha: alpha, scale: scale, rows: rows, cols: cols,
            A: svd.A, B: svd.B, mag: null, explainedEnergy: +svd.explainedEnergy.toFixed(4)
          });
          energySum += svd.explainedEnergy;
          if (onProgress) onProgress({ done: ti + 1, total: st.tensors.length, name: t.name, extracted: modules.length });
        }
        if (!modules.length) return bad('no_delta');
        const adapter = {
          ok: true, format: 'nanojsllm-lora-v2',
          name: String(opt.name || 'extracted-svd-lora'),
          baseModel: String(baseParsed.meta && (baseParsed.meta['general.name'] || baseParsed.meta.name) || ''),
          rank: rank, alpha: alpha, rslora: useRs, dora: false,
          modules: modules, extracted: modules.length,
          meanExplainedEnergy: +(energySum / modules.length).toFixed(4),
          ms: +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1)
        };
        lastLoRAAdapter = adapter;
        return adapter;
      },
      /* Abliteration / 重み直交化 (Arditi et al. 2024): 対照プロンプトから拒否/概念方向 r を抽出し W' = W - alpha * r (r^T W) でゼロ学習除去 */
      abliterate: (posPrompts, negPrompts, opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const pos = Array.isArray(posPrompts) ? posPrompts.filter(Boolean) : [String(posPrompts || '')].filter(Boolean);
        const neg = Array.isArray(negPrompts) ? negPrompts.filter(Boolean) : [String(negPrompts || '')].filter(Boolean);
        if (!pos.length || !neg.length) return bad('prompts');
        const M = loadModelFromState();
        if (!M || !M.ok) return bad((M && M.why) || 'load');
        const D = M.D, L = M.L;
        const strength = typeof opt.strength === 'number' ? opt.strength : 1.0;
        const meanPos = Array.from({ length: L }, () => new Float64Array(D));
        const meanNeg = Array.from({ length: L }, () => new Float64Array(D));
        const cntPos = new Int32Array(L), cntNeg = new Int32Array(L);
        const collect = (list, acc, cnt) => {
          for (const txt of list) {
            if (checkAborted(opt.signal)) return false;
            const ids = M.tok ? formatChat(M, [{ role: 'user', content: String(txt) }]) : [];
            if (!ids.length) continue;
            const S = session(M);
            let isLastTok = false;
            S._onLayerAct = (l, kind, vec) => {
              if (isLastTok && l >= 0 && l < L && kind === 'attn_in' && S.x && S.x.length === D) {
                const dst = acc[l];
                for (let i = 0; i < D; i++) dst[i] += S.x[i];
                cnt[l]++;
              }
            };
            try {
              const lim = Math.min(ids.length, M.ctx);
              for (let p = 0; p < lim; p++) {
                isLastTok = (p === lim - 1);
                step(S, ids[p], false);
              }
            } finally {
              S._onLayerAct = null;
              zeroizeSession(S);
            }
          }
          return true;
        };
        if (!collect(pos, meanPos, cntPos) || !collect(neg, meanNeg, cntNeg)) return bad('aborted');
        // Compute normalized direction r_l per layer and pick best layer (max L2 separation) if opt.perLayer !== true
        const dirs = new Array(L);
        let bestL = -1, bestNorm = 0;
        for (let l = 0; l < L; l++) {
          if (!cntPos[l] || !cntNeg[l]) continue;
          const r = new Float32Array(D);
          const ip = 1 / cntPos[l], ineg = 1 / cntNeg[l];
          let sq = 0;
          for (let i = 0; i < D; i++) { const v = meanPos[l][i] * ip - meanNeg[l][i] * ineg; r[i] = v; sq += v * v; }
          const nrm = Math.sqrt(sq);
          if (nrm > 1e-8) {
            const inv = 1 / nrm;
            for (let i = 0; i < D; i++) r[i] *= inv;
            dirs[l] = r;
            if (nrm > bestNorm) { bestNorm = nrm; bestL = l; }
          }
        }
        if (bestL < 0) return bad('no_direction');
        const targetLayers = Array.isArray(opt.layers) && opt.layers.length ? new Set(opt.layers.map((x) => x | 0)) : null;
        const perLayer = !!opt.perLayer;
        const lPfx = detectLayerPrefix(st.tensors);
        const orthMat = (t, rVec, isEmbed) => {
          const rows = t.shape[0], cols = t.shape[1];
          if ((!isEmbed && rows !== D) || (isEmbed && cols !== D)) return false;
          const f = getF32(t); if (!f) return false;
          const out = Float32Array.from(f);
          if (!isEmbed) {
            // W' = W - strength * r (r^T W): W is [D x cols]
            for (let c = 0; c < cols; c++) {
              let dot = 0;
              for (let d = 0; d < D; d++) dot += rVec[d] * out[d * cols + c];
              const s = strength * dot;
              for (let d = 0; d < D; d++) out[d * cols + c] -= s * rVec[d];
            }
          } else {
            // W is [V x D] (token_embd): W' = W - strength * (W r) r^T
            for (let row = 0; row < rows; row++) {
              const o = row * D;
              let dot = 0;
              for (let d = 0; d < D; d++) dot += out[o + d] * rVec[d];
              const s = strength * dot;
              for (let d = 0; d < D; d++) out[o + d] -= s * rVec[d];
            }
          }
          const targetTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          return commitEncoded(t, targetTy, out);
        };
        pushUndo();
        let modified = 0;
        for (let l = 0; l < L; l++) {
          if (targetLayers && !targetLayers.has(l)) continue;
          const rVec = (perLayer && dirs[l]) ? dirs[l] : dirs[bestL];
          if (!rVec) continue;
          const names = [lPfx + l + '.attn_output.weight', lPfx + l + '.ffn_down.weight', 'model.layers.' + l + '.self_attn.o_proj.weight', 'model.layers.' + l + '.mlp.down_proj.weight'];
          for (const nm of names) {
            const t = st.by[nm];
            if (t && t.shape.length === 2 && orthMat(t, rVec, false)) modified++;
          }
        }
        if (opt.includeEmbed) {
          const te = st.by['token_embd.weight'] || st.by['model.embed_tokens.weight'];
          if (te && te.shape.length === 2 && orthMat(te, dirs[bestL], true)) modified++;
        }
        if (!modified) { undoStack.pop(); return bad('no_targets'); }
        const ms = +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1);
        return { ok: true, modified: modified, bestLayer: bestL, layer: bestL, directionNorm: +bestNorm.toFixed(4), dirNorm: +bestNorm.toFixed(4), strength: strength, perLayer: perLayer, ms: ms };
      },
      /* モデル診断 (Model Doctor): 編集前 origU8 との SQNR / コサイン類似度 / 外れ値 / 死んだニューロン / PPL 差分を算出 */
      diagnose: (opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const maxTensors = Math.max(1, (opt.maxTensors | 0) || st.tensors.length);
        const report = [];
        let sumSqnr = 0, sqnrCount = 0, sumCos = 0, cosCount = 0, totalNans = 0, totalInfs = 0, totalOutliers = 0, totalElems = 0, totalDeadRows = 0, totalRows = 0;
        const nCheck = Math.min(st.tensors.length, maxTensors);
        for (let ti = 0; ti < nCheck; ti++) {
          if (checkAborted(opt.signal)) return bad('aborted');
          const t = st.tensors[ti];
          const fCur = getF32(t);
          if (!fCur) continue;
          const fOrig = getOrigF32(t.name);
          let sqCur = 0, nans = 0, infs = 0;
          for (let i = 0; i < fCur.length; i++) {
            const v = fCur[i];
            if (Number.isNaN(v)) { nans++; continue; }
            if (!isFinite(v)) { infs++; continue; }
            sqCur += v * v;
          }
          const valid = Math.max(1, fCur.length - nans - infs);
          const rms = Math.sqrt(sqCur / valid);
          const outTh = rms * 6;
          let outliers = 0;
          if (outTh > 0) {
            for (let i = 0; i < fCur.length; i++) { const v = fCur[i]; if (isFinite(v) && Math.abs(v) > outTh) outliers++; }
          }
          let deadRows = 0, rows = 0;
          if (t.shape.length === 2 && t.shape[0] > 0 && t.shape[1] > 0) {
            rows = t.shape[0];
            const cols = t.shape[1];
            for (let r = 0; r < rows; r++) {
              let rSq = 0, ro = r * cols;
              for (let c = 0; c < cols; c++) { const v = fCur[ro + c]; rSq += v * v; }
              if (rSq < 1e-14) deadRows++;
            }
          }
          let sqnrDb = null, cosSim = null;
          if (fOrig && fOrig.length === fCur.length) {
            let sigP = 0, errP = 0, dot = 0;
            for (let i = 0; i < fCur.length; i++) {
              const a = fOrig[i], b = fCur[i];
              if (!isFinite(a) || !isFinite(b)) continue;
              sigP += a * a;
              const d = a - b;
              errP += d * d;
              dot += a * b;
            }
            sqnrDb = errP > 1e-20 ? +(10 * Math.log10(Math.max(sigP, 1e-20) / errP)).toFixed(2) : 99.99;
            const denom = Math.sqrt(sigP * sqCur);
            cosSim = denom > 1e-18 ? +(dot / denom).toFixed(6) : 1;
            sumSqnr += sqnrDb; sqnrCount++;
            sumCos += cosSim; cosCount++;
          }
          totalNans += nans; totalInfs += infs; totalOutliers += outliers; totalElems += fCur.length;
          totalDeadRows += deadRows; totalRows += rows;
          report.push({
            name: t.name, dtype: t.dtype, dirty: t.dirty,
            sqnrDb: sqnrDb, cosSim: cosSim,
            outlierRatio: +(outliers / Math.max(1, fCur.length)).toFixed(6),
            deadRowRatio: rows ? +(deadRows / rows).toFixed(6) : 0,
            nanCount: nans, infCount: infs
          });
        }
        let pplOrig = null, pplCur = null, pplDelta = null;
        if (Array.isArray(opt.evalTexts) && opt.evalTexts.length) {
          const calcPpl = (M) => {
            if (!M || !M.ok || !M.tok) return null;
            const S = session(M);
            let nll = 0, cnt = 0;
            try {
              for (const txt of opt.evalTexts) {
                const ids = M.tok.encode(String(txt || ''));
                if (ids.length < 2) continue;
                S.pos = 0;
                const lim = Math.min(ids.length - 1, M.ctx - 1);
                for (let p = 0; p < lim; p++) {
                  step(S, ids[p], true);
                  const lg = S.logits;
                  let mx = -Infinity;
                  for (let v = 0; v < lg.length; v++) if (lg[v] > mx) mx = lg[v];
                  let z = 0;
                  for (let v = 0; v < lg.length; v++) z += Math.exp(lg[v] - mx);
                  const tgt = ids[p + 1];
                  if (tgt >= 0 && tgt < lg.length) { nll -= (lg[tgt] - mx - Math.log(z)); cnt++; }
                }
              }
            } finally { zeroizeSession(S); }
            return cnt > 0 ? +Math.exp(nll / cnt).toFixed(4) : null;
          };
          pplOrig = calcPpl(load(parsed));
          pplCur = calcPpl(loadModelFromState());
          if (pplOrig !== null && pplCur !== null) pplDelta = +(pplCur - pplOrig).toFixed(4);
        }
        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        const healthy = totalNans === 0 && totalInfs === 0 && (cosCount === 0 || (sumCos / cosCount) > 0.9);
        return {
          ok: true, healthy: healthy,
          summary: {
            tensorsChecked: report.length,
            avgSqnrDb: sqnrCount ? +(sumSqnr / sqnrCount).toFixed(2) : null,
            avgCosSim: cosCount ? +(sumCos / cosCount).toFixed(6) : null,
            outlierRatio: totalElems ? +(totalOutliers / totalElems).toFixed(6) : 0,
            deadRowRatio: totalRows ? +(totalDeadRows / totalRows).toFixed(6) : 0,
            nanCount: totalNans, infCount: totalInfs,
            pplOrig: pplOrig, pplCur: pplCur, pplDelta: pplDelta
          },
          tensors: report,
          ms: +ms.toFixed(1)
        };
      },
      finetuneLoRA: async (pairs, opt) => {
        opt = opt || {};
        if (!Array.isArray(pairs) || !pairs.length) return bad('pairs');
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        /* ゼロ再シリアライズ: st のテンソルビューから直接モデルをロード (exportGGUF + parse 撤廃) */
        const M = loadModelFromState();
        if (!M || !M.ok) return bad((M && M.why) || 'load');

        const D = M.D, V = M.V, L = M.L;
        const BLast = M.blk[L - 1];
        if (!BLast || !BLast.d) return bad('weights');
        const FF = BLast.d.c;
        const rank = Math.max(1, Math.min(64, opt.rank || 4));
        const alpha = typeof opt.alpha === 'number' ? opt.alpha : rank * 2;
        const useRslora = !!opt.rslora;
        const scale = _loraScale(alpha, rank, useRslora);
        const baseLr = typeof opt.lr === 'number' ? opt.lr : 0.02;
        const loraPlusRatio = typeof opt.loraPlusRatio === 'number' && opt.loraPlusRatio > 0 ? Math.min(32, opt.loraPlusRatio) : 1.0;
        const minLrRatio = typeof opt.minLrRatio === 'number' ? Math.max(0, Math.min(1, opt.minLrRatio)) : 0.1;
        const weightDecay = typeof opt.weightDecay === 'number' ? opt.weightDecay : 0.01;
        const gradClip = typeof opt.gradClip === 'number' ? Math.max(0, opt.gradClip) : 1.0;
        const useDoRA = !!opt.dora;
        const epochs = Math.max(1, Math.min(200, opt.epochs || 35));
        const warmupEpochs = typeof opt.warmupEpochs === 'number' ? Math.max(0, opt.warmupEpochs | 0) : (epochs >= 6 ? Math.max(1, Math.floor(epochs * 0.1)) : 0);
        const batchSize = Math.max(0, (opt.batchSize | 0) || 0);
        const vocabChunk = Math.max(256, (opt.vocabChunk | 0) || 4096);
        const onStep = typeof opt.onStep === 'function' ? opt.onStep : null;
        const allPairs = Array.isArray(opt.replayPairs) && opt.replayPairs.length ? pairs.concat(opt.replayPairs) : pairs;

        /* Step A: 汎用エンジン step() + _onLayerAct フックで最終層 ffn_down 直前の実活性を全アーキテクチャ共通捕捉 */
        const capturePairs = (pairList) => {
          const outList = [];
          const eosId = (M.tok.sp && M.tok.sp.EOS !== undefined) ? M.tok.sp.EOS : 2;
          const tmpDown = new Float64Array(D);
          for (const item of pairList) {
            if (checkAborted(opt.signal)) return null;
            const uTxt = String((item && (item.user !== undefined ? item.user : item.q !== undefined ? item.q : item.prompt)) || '');
            const aTxt = String((item && (item.assistant !== undefined ? item.assistant : item.a !== undefined ? item.a : item.completion)) || '');
            if (!aTxt) continue;
            const uIds = formatChat(M, [{ role: 'user', content: uTxt }]);
            const aIds = M.tok.encode(aTxt).concat([eosId]);
            const seq = uIds.concat(aIds);
            if (seq.length > M.ctx) seq.length = M.ctx;
            const startTargetPos = uIds.length - 1;
            if (startTargetPos < 0 || startTargetPos >= seq.length - 1) continue;
            const S = session(M);
            let curPos = -1, capXPre = null, capFfIn = null;
            S._onLayerAct = (l, kind, vec) => {
              if (l === L - 1 && kind === 'ffn_down_in' && curPos >= startTargetPos && vec.length === FF) {
                capXPre = Float32Array.from(S.x);
                capFfIn = Float32Array.from(vec);
              }
            };
            try {
              for (let pos = 0; pos < seq.length - 1; pos++) {
                if (checkAborted(opt.signal)) return null;
                curPos = pos; capXPre = null; capFfIn = null;
                step(S, seq[pos], false);
                if (capXPre && capFfIn) {
                  mv(BLast.d, capFfIn, tmpDown);
                  outList.push({
                    xPre: capXPre,
                    ffIn: capFfIn,
                    baseDown: Float32Array.from(tmpDown),
                    target: seq[pos + 1]
                  });
                }
              }
            } finally {
              S._onLayerAct = null;
              zeroizeSession(S);
            }
          }
          return outList;
        };

        let trainPairs = allPairs, valPairsIn = Array.isArray(opt.valPairs) ? opt.valPairs : null;
        if (!valPairsIn && typeof opt.valSplit === 'number' && opt.valSplit > 0 && opt.valSplit < 0.5 && allPairs.length >= 2) {
          const nVal = Math.max(1, Math.floor(allPairs.length * opt.valSplit));
          valPairsIn = allPairs.slice(allPairs.length - nVal);
          trainPairs = allPairs.slice(0, allPairs.length - nVal);
        }
        const cached = capturePairs(trainPairs);
        if (cached === null) return bad('aborted');
        if (!cached.length) return bad('notokens');
        const valCached = valPairsIn && valPairsIn.length ? capturePairs(valPairsIn) : [];
        if (valCached === null) return bad('aborted');

        const lPfx = detectLayerPrefix(st.tensors);
        const outName = st.by['output.weight'] ? 'output.weight' : (st.by['lm_head.weight'] ? 'lm_head.weight' : (st.by['token_embd.weight'] ? 'token_embd.weight' : 'model.embed_tokens.weight'));
        const downName = st.by[lPfx + (L - 1) + '.ffn_down.weight'] ? (lPfx + (L - 1) + '.ffn_down.weight')
          : (st.by[lPfx + (L - 1) + '.mlp.down_proj.weight'] ? (lPfx + (L - 1) + '.mlp.down_proj.weight') : ('blk.' + (L - 1) + '.ffn_down.weight'));
        const tOutSrc = st.by[outName], tDownSrc = st.by[downName];
        if (!tOutSrc || !tDownSrc) return bad('weights');
        const wDownF32 = getF32(tDownSrc);
        if (!wDownF32) return bad('weights');
        /* 大語彙対応 Chunked Cross-Entropy: V > vocabChunk の場合は全 [V, D] を F32 展開せずチャンク毎に展開 */
        const useChunkedOut = V > vocabChunk;
        const wOutFullF32 = useChunkedOut ? null : getF32(tOutSrc);
        if (!useChunkedOut && !wOutFullF32) return bad('weights');
        const chunkF32Buf = useChunkedOut ? new Float32Array(vocabChunk * D) : null;
        const readOutChunk = (v0, vc) => {
          if (!useChunkedOut) return wOutFullF32.subarray(v0 * D, (v0 + vc) * D);
          const rowBytes = bytesOf(tOutSrc.dtype, [1, D], D);
          const srcU8 = tOutSrc.raw || (tOutSrc._u8 || origU8);
          const baseOff = tOutSrc.raw ? 0 : tOutSrc.srcOff;
          if (tOutSrc.f32) { chunkF32Buf.set(tOutSrc.f32.subarray(v0 * D, (v0 + vc) * D)); return chunkF32Buf.subarray(0, vc * D); }
          const dec = toF32({ u8: srcU8, by: { c: { name: 'c', dtype: tOutSrc.dtype, shape: [vc, D], n: vc * D, off: baseOff + v0 * rowBytes, nbytes: vc * rowBytes, run: true } } }, 'c');
          if (!dec) return null;
          chunkF32Buf.set(dec);
          return chunkF32Buf.subarray(0, vc * D);
        };

        /* Step B: LoRA / DoRA パラメータ & AdamW 状態初期化 */
        const rng = rng32(opt.seed || 2026);
        const mkParam = (n, initStd) => {
          const w = new Float32Array(n);
          if (initStd > 0) for (let i = 0; i < n; i++) w[i] = (rng() * 2 - 1) * initStd;
          return { w: w, g: new Float32Array(n), m: new Float32Array(n), v: new Float32Array(n) };
        };
        const Ad = mkParam(rank * FF, 1 / Math.sqrt(FF));
        const Bd = mkParam(D * rank, 0);
        const Ao = mkParam(rank * D, 1 / Math.sqrt(D));
        const Bo = mkParam(V * rank, 0);
        /* DoRA (Weight-Decomposed LoRA): O(D*r^2 + r*FF) Gram-matrix norm update (10x-50x faster than O(D*FF*r)!) */
        let Md = null, curDownNorm = null, baseDownNormSq = null, doraWA = null, doraAA = null;
        if (useDoRA) {
          Md = mkParam(D, 0);
          curDownNorm = new Float32Array(D);
          baseDownNormSq = new Float32Array(D);
          doraWA = new Float32Array(D * rank);
          doraAA = new Float32Array(rank * rank);
          for (let d = 0; d < D; d++) {
            let s = 0, ow = d * FF;
            for (let f = 0; f < FF; f++) { const v = wDownF32[ow + f]; s += v * v; }
            baseDownNormSq[d] = s;
            const nrm = Math.sqrt(s + 1e-12);
            Md.w[d] = nrm; curDownNorm[d] = nrm;
          }
        }
        const refreshDoRANorm = () => {
          if (!Md) return;
          // G = A @ A^T ([r x r])
          for (let a = 0; a < rank; a++) {
            for (let b = a; b < rank; b++) {
              let s = 0, oa = a * FF, ob = b * FF;
              for (let f = 0; f < FF; f++) s += Ad.w[oa + f] * Ad.w[ob + f];
              doraAA[a * rank + b] = s; doraAA[b * rank + a] = s;
            }
          }
          // P = W_0 @ A^T ([D x r]), then ||W_0[d] + s B[d] A||^2 = ||W_0[d]||^2 + 2s P[d].B[d] + s^2 B[d] G B[d]^T
          const s2 = scale * scale;
          for (let d = 0; d < D; d++) {
            const ow = d * FF, ob = d * rank;
            let cross = 0, quad = 0;
            for (let k = 0; k < rank; k++) {
              let p = 0, oa = k * FF;
              for (let f = 0; f < FF; f++) p += wDownF32[ow + f] * Ad.w[oa + f];
              doraWA[ob + k] = p;
              cross += p * Bd.w[ob + k];
            }
            for (let a = 0; a < rank; a++) {
              const ba = Bd.w[ob + a], ga = a * rank;
              let gb = 0;
              for (let b = 0; b < rank; b++) gb += doraAA[ga + b] * Bd.w[ob + b];
              quad += ba * gb;
            }
            const nSq = Math.max(0, baseDownNormSq[d] + 2 * scale * cross + s2 * quad);
            curDownNorm[d] = Math.sqrt(nSq + 1e-12);
          }
        };
        const params = Md ? [Ad, Bd, Ao, Bo, Md] : [Ad, Bd, Ao, Bo];
        const adamStep = (stepNum, curLr) => {
          let gScale = 1;
          if (gradClip > 0) {
            let gSq = 0;
            for (const P of params) { const g = P.g; for (let i = 0; i < g.length; i++) gSq += g[i] * g[i]; }
            if (gSq > gradClip * gradClip) gScale = gradClip / Math.sqrt(gSq);
          }
          const b1 = 0.9, b2 = 0.999, epsA = 1e-8;
          const bc1 = 1 - Math.pow(b1, stepNum), bc2 = 1 - Math.pow(b2, stepNum);
          for (const P of params) {
            const w = P.w, g = P.g, m = P.m, v = P.v;
            const isMag = P === Md;
            const pLr = (P === Bd || P === Bo) ? (curLr * loraPlusRatio) : curLr;
            for (let i = 0; i < w.length; i++) {
              const gi = g[i] * gScale;
              m[i] = b1 * m[i] + (1 - b1) * gi;
              v[i] = b2 * v[i] + (1 - b2) * gi * gi;
              w[i] -= pLr * ((m[i] / bc1) / (Math.sqrt(v[i] / bc2) + epsA) + (isMag ? 0 : weightDecay * w[i]));
              if (isMag && w[i] < 1e-6) w[i] = 1e-6;
              g[i] = 0;
            }
          }
        };

        const hdBuf = new Float32Array(rank), hoBuf = new Float32Array(rank);
        const xFin = new Float32Array(D), hNorm = new Float32Array(D), downRaw = new Float32Array(D);
        const dHo = new Float32Array(rank), dHNorm = new Float32Array(D), dXFin = new Float32Array(D), dHd = new Float32Array(rank);
        const fullLgBuf = !useChunkedOut ? new Float32Array(V) : null;
        const chunkLg = useChunkedOut ? new Float32Array(Math.min(V, vocabChunk)) : fullLgBuf;

        /* 1サンプル順伝播 + オプション逆伝播 (非チャンク時は1パスロジットキャッシュで2倍高速化!) */
        const evalSample = (ex, invN, doBackward) => {
          const xPre = ex.xPre, ffIn = ex.ffIn, baseDown = ex.baseDown, target = ex.target;
          for (let k = 0; k < rank; k++) {
            let s = 0, o = k * FF;
            for (let f = 0; f < FF; f++) s += Ad.w[o + f] * ffIn[f];
            hdBuf[k] = s;
          }
          for (let d = 0; d < D; d++) {
            let dx = 0, o = d * rank;
            for (let k = 0; k < rank; k++) dx += Bd.w[o + k] * hdBuf[k];
            const rawD = baseDown[d] + scale * dx;
            downRaw[d] = rawD;
            xFin[d] = xPre[d] + (Md ? (rawD * (Md.w[d] / curDownNorm[d])) : rawD);
          }
          const nfB = M.nfB || null;
          let meanX = 0;
          if (nfB) { for (let d = 0; d < D; d++) meanX += xFin[d]; meanX /= D; }
          let sq = 0;
          for (let d = 0; d < D; d++) { const xc = xFin[d] - meanX; sq += xc * xc; }
          const invR = 1 / Math.sqrt(sq / D + M.eps);
          for (let d = 0; d < D; d++) hNorm[d] = (xFin[d] - meanX) * invR * M.nf[d] + (nfB ? nfB[d] : 0);
          for (let k = 0; k < rank; k++) {
            let s = 0, o = k * D;
            for (let d = 0; d < D; d++) s += Ao.w[o + d] * hNorm[d];
            hoBuf[k] = s;
          }
          let globalMax = -Infinity, globalSumExp = 0, tgtLogit = 0;
          if (!useChunkedOut) {
            // Single-pass forward caching all V logits in fullLgBuf (eliminates duplicate V*D matvec in Pass 2!)
            for (let v = 0; v < V; v++) {
              let acc = 0, ow = v * D, ob = v * rank;
              for (let d = 0; d < D; d++) acc += wOutFullF32[ow + d] * hNorm[d];
              let dl = 0;
              for (let k = 0; k < rank; k++) dl += Bo.w[ob + k] * hoBuf[k];
              const val = acc + scale * dl;
              fullLgBuf[v] = val;
              if (val > globalMax) globalMax = val;
              if (v === target) tgtLogit = val;
            }
            for (let v = 0; v < V; v++) globalSumExp += Math.exp(fullLgBuf[v] - globalMax);
          } else {
            for (let v0 = 0; v0 < V; v0 += vocabChunk) {
              const vc = Math.min(vocabChunk, V - v0);
              const wBlk = readOutChunk(v0, vc);
              if (!wBlk) return NaN;
              let blkMax = -Infinity;
              for (let i = 0; i < vc; i++) {
                let acc = 0, ow = i * D, ob = (v0 + i) * rank;
                for (let d = 0; d < D; d++) acc += wBlk[ow + d] * hNorm[d];
                let dl = 0;
                for (let k = 0; k < rank; k++) dl += Bo.w[ob + k] * hoBuf[k];
                const val = acc + scale * dl;
                chunkLg[i] = val;
                if (val > blkMax) blkMax = val;
                if (v0 + i === target) tgtLogit = val;
              }
              let blkSum = 0;
              for (let i = 0; i < vc; i++) blkSum += Math.exp(chunkLg[i] - blkMax);
              if (blkMax > globalMax) {
                globalSumExp = globalSumExp * Math.exp(globalMax - blkMax) + blkSum;
                globalMax = blkMax;
              } else {
                globalSumExp += blkSum * Math.exp(blkMax - globalMax);
              }
            }
          }
          const logZ = globalMax + Math.log(Math.max(globalSumExp, 1e-30));
          const loss = Math.max(0, -(tgtLogit - logZ));
          if (!doBackward) return loss;

          /* Pass 2: Backward through output projection & LoRA out (reusing fullLgBuf when unchunked!) */
          dHo.fill(0); dHNorm.fill(0);
          if (!useChunkedOut) {
            for (let v = 0; v < V; v++) {
              const pV = Math.exp(fullLgBuf[v] - logZ);
              const gLg = (pV - (v === target ? 1 : 0)) * invN;
              const ob = v * rank, ow = v * D;
              for (let k = 0; k < rank; k++) {
                Bo.g[ob + k] += scale * gLg * hoBuf[k];
                dHo[k] += scale * gLg * Bo.w[ob + k];
              }
              if (Math.abs(gLg) > 1e-7) {
                for (let d = 0; d < D; d++) dHNorm[d] += gLg * wOutFullF32[ow + d];
              }
            }
          } else {
            for (let v0 = 0; v0 < V; v0 += vocabChunk) {
              const vc = Math.min(vocabChunk, V - v0);
              const wBlk = readOutChunk(v0, vc);
              if (!wBlk) return NaN;
              for (let i = 0; i < vc; i++) {
                const v = v0 + i;
                let acc = 0, ow = i * D, ob = v * rank;
                for (let d = 0; d < D; d++) acc += wBlk[ow + d] * hNorm[d];
                let dl = 0;
                for (let k = 0; k < rank; k++) dl += Bo.w[ob + k] * hoBuf[k];
                const pV = Math.exp((acc + scale * dl) - logZ);
                const gLg = (pV - (v === target ? 1 : 0)) * invN;
                for (let k = 0; k < rank; k++) {
                  Bo.g[ob + k] += scale * gLg * hoBuf[k];
                  dHo[k] += scale * gLg * Bo.w[ob + k];
                }
                if (Math.abs(gLg) > 1e-7) {
                  for (let d = 0; d < D; d++) dHNorm[d] += gLg * wBlk[ow + d];
                }
              }
            }
          }
          for (let k = 0; k < rank; k++) {
            const o = k * D, dk = dHo[k];
            for (let d = 0; d < D; d++) {
              Ao.g[o + d] += dk * hNorm[d];
              dHNorm[d] += dk * Ao.w[o + d];
            }
          }
          if (nfB) {
            let sumG = 0, dotRx = 0;
            for (let d = 0; d < D; d++) { const g = dHNorm[d] * M.nf[d]; sumG += g; dotRx += g * (xFin[d] - meanX); }
            const cR = dotRx * (invR * invR * invR) / D, meanG = sumG / D;
            for (let d = 0; d < D; d++) dXFin[d] = (dHNorm[d] * M.nf[d] - meanG) * invR - cR * (xFin[d] - meanX);
          } else {
            let dotRx = 0;
            for (let d = 0; d < D; d++) dotRx += dHNorm[d] * M.nf[d] * xFin[d];
            const cR = dotRx * (invR * invR * invR) / D;
            for (let d = 0; d < D; d++) dXFin[d] = dHNorm[d] * M.nf[d] * invR - cR * xFin[d];
          }
          dHd.fill(0);
          for (let d = 0; d < D; d++) {
            let gd = dXFin[d];
            if (Md) {
              Md.g[d] += gd * (downRaw[d] / curDownNorm[d]);
              gd *= (Md.w[d] / curDownNorm[d]);
            }
            const ob = d * rank, gds = scale * gd;
            for (let k = 0; k < rank; k++) {
              Bd.g[ob + k] += gds * hdBuf[k];
              dHd[k] += gds * Bd.w[ob + k];
            }
          }
          for (let k = 0; k < rank; k++) {
            const o = k * FF, dk = dHd[k];
            for (let f = 0; f < FF; f++) Ad.g[o + f] += dk * ffIn[f];
          }
          return loss;
        };

        const order = new Int32Array(cached.length);
        for (let i = 0; i < order.length; i++) order[i] = i;
        const effBatch = batchSize > 0 ? Math.min(batchSize, cached.length) : cached.length;
        let initialLoss = 0, finalLoss = 0, valLoss = null, globalStep = 0;
        const minLr = baseLr * minLrRatio;

        for (let ep = 1; ep <= epochs; ep++) {
          if (checkAborted(opt.signal)) return bad('aborted');
          /* Warmup + Cosine LR スケジュール */
          let curLr;
          if (warmupEpochs > 0 && ep <= warmupEpochs) curLr = baseLr * (ep / warmupEpochs);
          else {
            const prog = epochs > warmupEpochs ? (ep - warmupEpochs) / Math.max(1, epochs - warmupEpochs) : 1;
            curLr = minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * prog));
          }
          /* ミニバッチ時は決定論的 Fisher-Yates シャッフル */
          if (effBatch < cached.length) {
            for (let i = order.length - 1; i > 0; i--) {
              const j = Math.floor(rng() * (i + 1));
              const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
            }
          }
          let totalLoss = 0;
          for (let b0 = 0; b0 < cached.length; b0 += effBatch) {
            const bc = Math.min(effBatch, cached.length - b0), invB = 1 / bc;
            for (let bi = 0; bi < bc; bi++) {
              const sLoss = evalSample(cached[order[b0 + bi]], invB, true);
              if (!Number.isFinite(sLoss)) return bad('dtype');
              totalLoss += sLoss;
            }
            globalStep++;
            adamStep(globalStep, curLr);
            if (Md) refreshDoRANorm();
          }
          const avgLoss = totalLoss / cached.length;
          if (ep === 1) initialLoss = avgLoss;
          finalLoss = avgLoss;
          if (valCached.length) {
            let vTot = 0;
            for (let vi = 0; vi < valCached.length; vi++) vTot += evalSample(valCached[vi], 1, false);
            valLoss = vTot / valCached.length;
          }
          if (onStep) onStep({ epoch: ep, epochs: epochs, loss: avgLoss, valLoss: valLoss, lr: +curLr.toFixed(6), ms: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0 });
          if (ep % 3 === 0) await new Promise((r) => deferTick(r));
        }

        const adapter = {
          format: 'nanojsllm-lora-v1',
          name: String(opt.name || 'adapter'),
          baseModel: String(st.meta['general.name'] || st.meta.name || ''),
          rank: rank, alpha: alpha, scale: scale, rslora: useRslora, loraPlusRatio: loraPlusRatio, dora: useDoRA,
          layer: L - 1, D: D, FF: FF, V: V,
          downName: downName, outName: outName,
          Ad: Array.from(Ad.w), Bd: Array.from(Bd.w),
          Ao: Array.from(Ao.w), Bo: Array.from(Bo.w),
          Md: Md ? Array.from(Md.w) : null
        };
        lastLoRAAdapter = adapter;

        /* Step C: オンザフライ量子化で LoRA / DoRA 差分をエディタテンソルへマージ */
        if (opt.merge !== false) {
          pushUndo();
          const tDown = st.by[downName];
          const mergedDown = Float32Array.from(wDownF32);
          for (let d = 0; d < D; d++) {
            const ob = d * rank, ow = d * FF;
            for (let k = 0; k < rank; k++) {
              const bVal = scale * Bd.w[ob + k], oa = k * FF;
              for (let f = 0; f < FF; f++) mergedDown[ow + f] += bVal * Ad.w[oa + f];
            }
            if (Md) {
              let nSq = 0;
              for (let f = 0; f < FF; f++) { const v = mergedDown[ow + f]; nSq += v * v; }
              const ratio = Md.w[d] / Math.sqrt(nSq + 1e-12);
              for (let f = 0; f < FF; f++) mergedDown[ow + f] *= ratio;
            }
          }
          const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
          if (!commitEncoded(tDown, dTy, mergedDown) || !mergeOutputChunked(tOutSrc, Bo.w, Ao.w, rank, scale, V, D, vocabChunk)) {
            restoreSnap(undoStack.pop());
            return bad('encode');
          }
        }

        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        const adapterBytes = (Ad.w.length + Bd.w.length + Ao.w.length + Bo.w.length + (Md ? Md.w.length : 0)) * 4;
        return {
          ok: true, initialLoss: +initialLoss.toFixed(4), finalLoss: +finalLoss.toFixed(4),
          valLoss: valLoss !== null ? +valLoss.toFixed(4) : null,
          epochs: epochs, rank: rank, rslora: useRslora, loraPlusRatio: loraPlusRatio, dora: useDoRA, chunkedCE: useChunkedOut,
          tokens: cached.length, ms: +ms.toFixed(1), adapter: adapter, adapterBytes: adapterBytes
        };
      },
      /* 標準互換マルチレイヤアダプタ出力: JSON / PEFT Safetensors (+adapter_config.json) / llama.cpp GGUF v3 LoRA */
      exportLoRA: (adapterIn, eopt) => {
        const ad = adapterIn || lastLoRAAdapter;
        if (!ad) return bad('no_adapter');
        eopt = eopt || {};
        return serializeLoRA(ad, Object.assign({ arch: String(st.meta['general.architecture'] || 'llama') }, eopt));
      },
      /* 汎用マルチレイヤ JSON / PEFT Safetensors (+adapter_config.json) / llama.cpp GGUF v3 LoRA 自動判別ロード＆マージ */
      applyLoRA: (adapterSrc, opt) => {
        opt = opt || {};
        const parsedAd = parseLoRA(adapterSrc, opt);
        if (!parsedAd || !parsedAd.ok) return parsedAd || bad('adapter_format');
        const strength = typeof opt.strength === 'number' ? opt.strength : 1.0;
        const vocabChunk = (opt.vocabChunk | 0) || 4096;
        // Pre-validate all matched targets before mutating state
        const work = [];
        for (const m of parsedAd.modules) {
          const tgtName = _resolveTargetInBy(m.ggufName, m.stem, st.by);
          if (!tgtName) continue;
          const t = st.by[tgtName];
          if (!t || t.shape.length !== 2 || t.shape[0] !== m.rows || t.shape[1] !== m.cols) continue;
          work.push({ mod: m, tgtName: tgtName, t: t });
        }
        if (!work.length) {
          // Return legacy error codes when single-layer v1 shape mismatched
          if (parsedAd.legacyV1) {
            const v1 = parsedAd.legacyV1;
            const td = st.by[v1.downName];
            if (!td || td.shape[0] !== v1.D || td.shape[1] !== v1.FF) return bad('adapter_shape_down');
            return bad('adapter_shape_out');
          }
          return bad('adapter_no_match');
        }
        pushUndo();
        let applied = 0;
        for (const item of work) {
          const m = item.mod, t = item.t;
          const sc = m.scale * strength;
          const rows = m.rows, cols = m.cols, rank = m.rank;
          // Always use mergeOutputChunked for lm_head (unties tied token_embd.weight -> output.weight cleanly + supports DoRA + avoids huge F32 alloc!)
          if (m.proj === 'lm_head' || item.tgtName === 'output.weight' || item.tgtName === 'lm_head.weight') {
            if (!mergeOutputChunked(t, m.B, m.A, rank, sc, rows, cols, vocabChunk, m.mag, strength)) {
              restoreSnap(undoStack.pop());
              return bad('adapter_dtype');
            }
            applied++;
            continue;
          }
          const wF32 = getF32(t);
          if (!wF32) { restoreSnap(undoStack.pop()); return bad('adapter_dtype'); }
          const merged = Float32Array.from(wF32);
          for (let d = 0; d < rows; d++) {
            const ob = d * rank, ow = d * cols;
            for (let k = 0; k < rank; k++) {
              const bVal = sc * m.B[ob + k], oa = k * cols;
              for (let c = 0; c < cols; c++) merged[ow + c] += bVal * m.A[oa + c];
            }
            if (m.mag && m.mag.length === rows && strength !== 0) {
              let nSq = 0, bSq = 0;
              for (let c = 0; c < cols; c++) { const v = merged[ow + c], bv = wF32[ow + c]; nSq += v * v; bSq += bv * bv; }
              const baseNorm = Math.sqrt(bSq + 1e-12);
              const effMag = baseNorm + (m.mag[d] - baseNorm) * strength;
              const ratio = effMag / Math.sqrt(nSq + 1e-12);
              for (let c = 0; c < cols; c++) merged[ow + c] *= ratio;
            }
          }
          const dTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          if (!commitEncoded(t, dTy, merged)) { restoreSnap(undoStack.pop()); return bad('adapter_dtype'); }
          applied++;
        }
        lastLoRAAdapter = parsedAd.legacyV1 || parsedAd;
        return { ok: true, name: parsedAd.name, rank: parsedAd.rank, strength: strength, applied: applied, totalModules: parsedAd.modules.length };
      },
      exportGGUF: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const gPlan = buildGGUFPlan();
        if (!gPlan.ok) return gPlan;
        const out = new Uint8Array(gPlan.totalBytes);
        out.set(gPlan.hdr, 0);
        for (const te of gPlan.tEnc) {
          const t = te.t, dst = gPlan.base + te.off;
          if (te.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo(te.outTy, f, out, dst); }
          else if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      },
      exportSafetensors: (sopt) => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const sPlan = buildSafetensorsPlan(sopt);
        const out = new Uint8Array(sPlan.totalBytes);
        out.set(sPlan.hdr, 0);
        for (const item of sPlan.plan) {
          const t = item.t, dst = sPlan.base + item.off;
          if (item.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo(item.outTy, f, out, dst); }
          else if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      },
      /* シャード分割 Safetensors 出力 (model-00001-of-0000N.safetensors + model.safetensors.index.json) */
      exportSafetensorsSharded: (sopt) => {
        sopt = sopt || {};
        const maxShardBytes = Math.max(64 * 1024, Math.floor(Number(sopt.maxShardBytes)) || (2 * 1024 * 1024 * 1024));
        const prefix = String(sopt.prefix || 'model');
        const sPlan = buildSafetensorsPlan(sopt);
        const groups = [];
        let cur = [], curBytes = 0;
        for (const item of sPlan.plan) {
          if (cur.length && curBytes + item.outNb > maxShardBytes) { groups.push(cur); cur = []; curBytes = 0; }
          cur.push(item); curBytes += item.outNb;
        }
        if (cur.length) groups.push(cur);
        const nShards = groups.length;
        const pad5 = (n) => String(n).padStart(5, '0');
        const weightMap = Object.create(null);
        const shards = [];
        let totalSize = 0;
        for (let si = 0; si < nShards; si++) {
          const fileName = prefix + '-' + pad5(si + 1) + '-of-' + pad5(nShards) + '.safetensors';
          const hdr = Object.create(null);
          hdr.__metadata__ = Object.assign({ format: 'pt' }, sPlan.mdOut || {}, { shard: (si + 1) + '/' + nShards });
          let off = 0;
          for (const item of groups[si]) {
            hdr[item.t.name] = { dtype: item.outTy, shape: item.t.shape.slice(), data_offsets: [off, off + item.outNb] };
            weightMap[item.t.name] = fileName;
            off += item.outNb; totalSize += item.outNb;
          }
          const mb = utf8BytesOf(JSON.stringify(hdr)), base = 8 + mb.length, u8 = new Uint8Array(base + off);
          const dv = new DataView(u8.buffer);
          dv.setUint32(0, mb.length >>> 0, true); dv.setUint32(4, 0, true);
          u8.set(mb, 8);
          let curOff = base;
          for (const item of groups[si]) {
            const t = item.t;
            if (item.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo(item.outTy, f, u8, curOff); }
            else if (t.raw) u8.set(t.raw, curOff);
            else if (t.f32) encodeTensorTo(t.dtype, t.f32, u8, curOff);
            else u8.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), curOff);
            curOff += item.outNb;
          }
          shards.push({ name: fileName, filename: fileName, u8: u8, bytes: u8.length, tensors: groups[si].length });
        }
        const indexObj = { metadata: { total_size: totalSize }, weight_map: weightMap };
        return { ok: true, shards: shards, shardCount: nShards, indexName: prefix + '.safetensors.index.json', indexJson: JSON.stringify(indexObj, null, 2), totalBytes: totalSize };
      },
      /* ストリーミング GGUF 書き出し: 共通ヘッダ + テンソル単位チャンク出力 (全体一括確保なし、Blob / Writable / ReadableStream 対応) */
      exportGGUFStream: async (opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const gPlan = buildGGUFPlan();
        if (!gPlan.ok) return gPlan;
        const hdr = gPlan.hdr, tEnc = gPlan.tEnc, totalBytes = gPlan.totalBytes;
        const padZero = new Uint8Array(gPlan.al);
        const getChunk = (te) => {
          const t = te.t;
          if (te.needTrans) { const f = getF32(t); if (!f) return null; const tmp = new Uint8Array(te.outNb); encodeTensorTo(te.outTy, f, tmp, 0); return tmp; }
          if (t.raw) return t.raw;
          if (t.f32) { const tmp = new Uint8Array(t.nbytes); encodeTensorTo(t.dtype, t.f32, tmp, 0); return tmp; }
          return (t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes);
        };
        if (opt.asStream && typeof ReadableStream === 'function') {
          let idx = -1;
          const stream = new ReadableStream({
            pull(ctrl) {
              if (checkAborted(opt.signal)) { ctrl.error(new Error('aborted')); return; }
              if (idx < 0) { idx = 0; ctrl.enqueue(hdr); return; }
              if (idx >= tEnc.length) { ctrl.close(); return; }
              const te = tEnc[idx++];
              const ch = getChunk(te);
              if (!ch) { ctrl.error(new Error('dtype:' + te.t.dtype)); return; }
              ctrl.enqueue(ch);
              if (te.pad > 0) ctrl.enqueue(padZero.subarray(0, te.pad));
            }
          });
          return { ok: true, stream: stream, bytes: totalBytes };
        }
        const blobParts = opt.toBlob ? [hdr] : null;
        const writable = opt.writable || null;
        const onChunk = typeof opt.onChunk === 'function' ? opt.onChunk : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        let written = hdr.length;
        if (writable) await writable.write(hdr);
        if (onChunk) await onChunk(hdr, { kind: 'header', bytes: hdr.length, written: written, total: totalBytes });
        for (let i = 0; i < tEnc.length; i++) {
          if (checkAborted(opt.signal)) return bad('aborted');
          const te = tEnc[i], chunk = getChunk(te);
          if (!chunk) return bad('dtype:' + te.t.dtype);
          written += chunk.length + te.pad;
          if (blobParts) { blobParts.push(chunk); if (te.pad > 0) blobParts.push(padZero.subarray(0, te.pad)); }
          if (writable) { await writable.write(chunk); if (te.pad > 0) await writable.write(padZero.subarray(0, te.pad)); }
          if (onChunk) {
            await onChunk(chunk, { kind: 'tensor', name: te.t.name, index: i, count: tEnc.length, written: written, total: totalBytes });
            if (te.pad > 0) await onChunk(padZero.subarray(0, te.pad), { kind: 'pad', written: written, total: totalBytes });
          }
          if (onProgress) onProgress({ done: i + 1, total: tEnc.length, bytes: written, totalBytes: totalBytes, name: te.t.name });
        }
        if (writable && opt.closeWritable !== false && typeof writable.close === 'function') await writable.close();
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return {
          ok: true, bytes: totalBytes, ms: +(t1 - t0).toFixed(1),
          blob: blobParts && typeof Blob === 'function' ? new Blob(blobParts, { type: 'application/octet-stream' }) : null
        };
      },
      /* ストリーミング Safetensors 書き出し */
      exportSafetensorsStream: async (opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const sPlan = buildSafetensorsPlan(opt);
        const hdr = sPlan.hdr, plan = sPlan.plan, totalBytes = sPlan.totalBytes;
        const getChunk = (item) => {
          const t = item.t;
          if (item.needTrans) { const f = getF32(t); if (!f) return null; const tmp = new Uint8Array(item.outNb); encodeTensorTo(item.outTy, f, tmp, 0); return tmp; }
          if (t.raw) return t.raw;
          if (t.f32) { const tmp = new Uint8Array(item.outNb); encodeTensorTo(t.dtype, t.f32, tmp, 0); return tmp; }
          return (t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes);
        };
        if (opt.asStream && typeof ReadableStream === 'function') {
          let idx = -1;
          const stream = new ReadableStream({
            pull(ctrl) {
              if (checkAborted(opt.signal)) { ctrl.error(new Error('aborted')); return; }
              if (idx < 0) { idx = 0; ctrl.enqueue(hdr); return; }
              if (idx >= plan.length) { ctrl.close(); return; }
              const ch = getChunk(plan[idx++]);
              if (!ch) { ctrl.error(new Error('dtype')); return; }
              ctrl.enqueue(ch);
            }
          });
          return { ok: true, stream: stream, bytes: totalBytes };
        }
        const blobParts = opt.toBlob ? [hdr] : null;
        const writable = opt.writable || null;
        const onChunk = typeof opt.onChunk === 'function' ? opt.onChunk : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        let written = hdr.length;
        if (writable) await writable.write(hdr);
        if (onChunk) await onChunk(hdr, { kind: 'header', bytes: hdr.length, written: written, total: totalBytes });
        for (let i = 0; i < plan.length; i++) {
          if (checkAborted(opt.signal)) return bad('aborted');
          const item = plan[i], ch = getChunk(item);
          if (!ch) return bad('dtype:' + item.t.dtype);
          written += ch.length;
          if (blobParts) blobParts.push(ch);
          if (writable) await writable.write(ch);
          if (onChunk) await onChunk(ch, { kind: 'tensor', name: item.t.name, index: i, count: plan.length, written: written, total: totalBytes });
          if (onProgress) onProgress({ done: i + 1, total: plan.length, bytes: written, totalBytes: totalBytes, name: item.t.name });
        }
        if (writable && opt.closeWritable !== false && typeof writable.close === 'function') await writable.close();
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return {
          ok: true, bytes: totalBytes, ms: +(t1 - t0).toFixed(1),
          blob: blobParts && typeof Blob === 'function' ? new Blob(blobParts, { type: 'application/octet-stream' }) : null
        };
      }
    };
    return ed;
  };

  /* ---- >2GB 超大規模モデル対応ディスクバック・ストリーミング編集/合成フォージ (openEditorStream) ---- */
  const openEditorStream = (streamSrc) => {
    if (!streamSrc || !streamSrc.ok || !streamSrc.streaming || !Array.isArray(streamSrc.tensors)) {
      return bad('streaming_required');
    }
    const readRaw = async (srcObj, t) => {
      if (t._raw) return t._raw;
      if (typeof srcObj.readTensor === 'function') return await srcObj.readTensor(t);
      if (srcObj.src && typeof srcObj.src.readSlice === 'function') {
        const off = t.fileOff !== undefined ? t.fileOff : t.off;
        return await srcObj.src.readSlice(off, t.nbytes);
      }
      throw new Error('stream_read');
    };
    const toF32FromRaw = (raw, t) => toF32({ u8: raw, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: 0, nbytes: raw.length, run: !!(TY[t.dtype] && TY[t.dtype].run) } } }, 'x');
    const cloneMetaS = (md) => {
      const o = Object.create(null);
      for (const k of Object.keys(md || {})) {
        const v = md[k];
        if (Array.isArray(v)) o[k] = v.slice();
        else if (ArrayBuffer.isView(v)) o[k] = new v.constructor(v);
        else o[k] = v;
      }
      return o;
    };
    const st = {
      kind: streamSrc.kind || 'gguf',
      meta: cloneMetaS(streamSrc.meta),
      tensors: streamSrc.tensors.map((t) => ({
        name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n,
        off: t.off, fileOff: t.fileOff !== undefined ? t.fileOff : t.off,
        nbytes: t.nbytes, run: t.run, _srcRef: t, _raw: null, _rawTy: t.dtype, dirty: false
      })),
      by: Object.create(null)
    };
    for (const t of st.tensors) st.by[t.name] = t;
    const LAYER_RE_S = /^(blk\.|model\.layers\.|layers\.|transformer\.h\.)(\d+)\.(.+)$/;
    const utf8EncS = (s) => (typeof TextEncoder === 'function') ? new TextEncoder().encode(String(s)) : new Uint8Array(u8of(String(s)));
    const isSafeKeyS = (k) => typeof k === 'string' && k.length > 0 && k.length <= LIM.name && k !== '__proto__' && k !== 'constructor' && k !== 'prototype';
    // Lazy tensor pipeline transforms keyed by tensor object reference (immune to renameTensor / stripLayer reindexing!)
    let pendingTransforms = [];
    const materializeTensor = async (t) => {
      let curRaw = t._raw || await readRaw(streamSrc, t._srcRef);
      let curTy = t._raw ? t._rawTy : ((t._srcRef && t._srcRef.dtype) ? t._srcRef.dtype : t._rawTy);
      for (const tr of pendingTransforms) {
        const res = await tr(t, curRaw, curTy);
        if (res) { curRaw = res.raw; curTy = res.dtype; }
      }
      return { raw: curRaw, dtype: curTy };
    };
    return {
      ok: true,
      streaming: true,
      state: () => ({
        kind: st.kind, streaming: true, meta: cloneMetaS(st.meta),
        tensors: st.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, nbytes: t.nbytes, dirty: t.dirty })),
        dirtyCount: st.tensors.filter((t) => t.dirty).length,
        totalBytes: st.tensors.reduce((s, t) => s + t.nbytes, 0),
        pendingOps: pendingTransforms.length
      }),
      setMeta: (k, v) => { if (!isSafeKeyS(k)) return false; st.meta[k] = v; return true; },
      deleteMeta: (k) => { if (!isSafeKeyS(k) || !(k in st.meta)) return false; delete st.meta[k]; return true; },
      renameTensor: (oldN, newN) => {
        if (!isSafeKeyS(newN) || !st.by[oldN] || st.by[newN]) return false;
        const t = st.by[oldN]; delete st.by[oldN]; t.name = newN; t.dirty = true; st.by[newN] = t;
        return true;
      },
      deleteTensor: (nm) => {
        if (!st.by[nm]) return false;
        delete st.by[nm];
        st.tensors = st.tensors.filter((t) => t.name !== nm);
        return true;
      },
      stripLayer: (idx) => {
        let lPfx = null, maxL = 0;
        for (const t of st.tensors) {
          const m = LAYER_RE_S.exec(t.name);
          if (m) {
            if (!lPfx) lPfx = m[1];
            if (m[1] === lPfx) maxL = Math.max(maxL, Number(m[2]) + 1);
          }
        }
        if (!lPfx) return 0;
        const tgt = idx < 0 ? (maxL + idx) : idx;
        if (tgt < 0 || tgt >= maxL) return 0;
        const pfx = lPfx + tgt + '.';
        const rem = st.tensors.filter((t) => !t.name.startsWith(pfx));
        const removed = st.tensors.length - rem.length;
        if (!removed) return 0;
        st.tensors = rem; st.by = Object.create(null);
        let newMax = 0;
        for (const t of st.tensors) {
          const m = LAYER_RE_S.exec(t.name);
          if (m && m[1] === lPfx) {
            const bi = Number(m[2]), nbi = bi > tgt ? bi - 1 : bi;
            if (bi > tgt) { t.name = lPfx + nbi + '.' + m[3]; t.dirty = true; }
            if (nbi + 1 > newMax) newMax = nbi + 1;
          }
          st.by[t.name] = t;
        }
        if (maxL > 1) {
          for (const mk of Object.keys(st.meta)) {
            if (/^tokenizer\./.test(mk)) continue;
            const mv = st.meta[mk];
            if (Array.isArray(mv) && mv.length === maxL) {
              const cp = mv.slice(); cp.splice(tgt, 1); st.meta[mk] = cp;
            } else if (ArrayBuffer.isView(mv) && mv.length === maxL) {
              const cp = new mv.constructor(maxL - 1);
              cp.set(mv.subarray(0, tgt), 0); cp.set(mv.subarray(tgt + 1), tgt);
              st.meta[mk] = cp;
            }
          }
        }
        const arch = String(st.meta['general.architecture'] || '').trim();
        if (arch && ((arch + '.block_count') in st.meta)) st.meta[arch + '.block_count'] = newMax;
        if ('llama.block_count' in st.meta) st.meta['llama.block_count'] = newMax;
        return removed;
      },
      /* テンソル単位ストリーミング LoRA マージ (ピークRAM = 1テンソル分、超巨大モデル対応) */
      applyLoRAAsync: async (adapterSrc, opt) => {
        opt = opt || {};
        const parsedAd = parseLoRA(adapterSrc, opt);
        if (!parsedAd || !parsedAd.ok) return parsedAd || bad('adapter_format');
        const strength = (typeof opt.strength === 'number' && Number.isFinite(opt.strength)) ? opt.strength : 1.0;
        const lazy = opt.lazy !== false;
        const modByTensor = new Map();
        let matched = 0;
        for (const m of parsedAd.modules) {
          const tgtName = _resolveTargetInBy(m.ggufName, m.stem, st.by);
          if (!tgtName) continue;
          const t = st.by[tgtName];
          if (!t || t.shape.length !== 2 || t.shape[0] !== m.rows || t.shape[1] !== m.cols) continue;
          modByTensor.set(t, m);
          matched++;
        }
        if (!matched) return bad('adapter_no_match');
        const applyOne = async (t, curRaw, curTy) => {
          const m = modByTensor.get(t);
          if (!m) return null;
          const f = toF32FromRaw(curRaw, { dtype: curTy, shape: t.shape, n: t.n });
          if (!f) return null;
          const sc = m.scale * strength, rows = m.rows, cols = m.cols, rank = m.rank;
          const merged = Float32Array.from(f);
          for (let d = 0; d < rows; d++) {
            const ob = d * rank, ow = d * cols;
            for (let k = 0; k < rank; k++) {
              const bv = sc * m.B[ob + k], oa = k * cols;
              for (let c = 0; c < cols; c++) merged[ow + c] += bv * m.A[oa + c];
            }
            if (m.mag && m.mag.length === rows && strength !== 0) {
              let nSq = 0, bSq = 0;
              for (let c = 0; c < cols; c++) { const v = merged[ow + c], bv = f[ow + c]; nSq += v * v; bSq += bv * bv; }
              const baseN = Math.sqrt(bSq + 1e-12), eff = baseN + (m.mag[d] - baseN) * strength;
              const ratio = eff / Math.sqrt(nSq + 1e-12);
              for (let c = 0; c < cols; c++) merged[ow + c] *= ratio;
            }
          }
          const outTy = encodeCheck(curTy, t.shape) ? curTy : 'F32';
          const nb = bytesOf(outTy, t.shape, t.n), outRaw = new Uint8Array(nb);
          encodeTensorTo(outTy, merged, outRaw, 0);
          return { raw: outRaw, dtype: outTy };
        };
        if (lazy) {
          for (const t of modByTensor.keys()) {
            const outTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
            t.dtype = outTy; t.nbytes = bytesOf(outTy, t.shape, t.n); t.dirty = true;
          }
          pendingTransforms.push(applyOne);
        } else {
          for (const t of modByTensor.keys()) {
            const mat = await materializeTensor(t);
            const res = await applyOne(t, mat.raw, mat.dtype);
            if (res) { t._raw = res.raw; t._rawTy = res.dtype; t.dtype = res.dtype; t.nbytes = res.raw.length; t.dirty = true; }
          }
        }
        return { ok: true, name: parsedAd.name, rank: parsedAd.rank, applied: matched, lazy: lazy };
      },
      /* テンソル単位ストリーミング再量子化 (混合精度レシピ Q4_K_M / Q5_K_M / NVFP4_M 等対応) */
      requantizeAsync: async (dtype, opt) => {
        opt = opt || {};
        const isRecipe = !!(QUANT_RECIPES && QUANT_RECIPES[dtype]);
        if (!isRecipe && !encodeCheck(dtype, [256])) return bad('dtype');
        const only2D = opt.only2D !== false;
        const nameSet = Array.isArray(opt.names) && opt.names.length ? new Set(opt.names) : null;
        const imMap = (opt.imatrix && typeof opt.imatrix === 'object') ? (opt.imatrix.imatrix || opt.imatrix) : null;
        let totalLayers = 0;
        for (const t of st.tensors) { const m = LAYER_RE_S.exec(t.name); if (m) totalLayers = Math.max(totalLayers, Number(m[2]) + 1); }
        const planTy = new Map();
        const dtypeCounts = Object.create(null);
        let changed = 0;
        for (const t of st.tensors) {
          if (nameSet && !nameSet.has(t.name)) continue;
          if (only2D && t.shape.length < 2) continue;
          const lm = LAYER_RE_S.exec(t.name);
          const targetTy = isRecipe ? resolveQuantRecipe(dtype, t.name, t.shape, lm ? Number(lm[2]) : -1, totalLayers) : dtype;
          if (!targetTy || !encodeCheck(targetTy, t.shape)) continue;
          planTy.set(t, targetTy);
          t.dtype = targetTy; t.nbytes = bytesOf(targetTy, t.shape, t.n); t.dirty = true;
          dtypeCounts[targetTy] = (dtypeCounts[targetTy] || 0) + 1;
          changed++;
        }
        if (!changed) return { ok: true, changed: 0 };
        pendingTransforms.push(async (t, curRaw, curTy) => {
          const targetTy = planTy.get(t);
          if (!targetTy) return null;
          const f = toF32FromRaw(curRaw, { dtype: curTy, shape: t.shape, n: t.n });
          if (!f) return null;
          const imp = imMap ? (imMap[t.name] || null) : null;
          const nb = bytesOf(targetTy, t.shape, t.n), outRaw = new Uint8Array(nb);
          encodeTensorTo(targetTy, f, outRaw, 0, imp);
          return { raw: outRaw, dtype: targetTy };
        });
        return { ok: true, changed: changed, dtype: dtype, recipe: isRecipe, dtypeCounts: dtypeCounts, lazy: true };
      },
      /* >2GB ストリーミング 2モデル合成 (linear / slerp / ties / dare / model_stock / della 全対応, ピークRAM = 1テンソル分) */
      mergeWithStream: async (otherStream, opt) => {
        opt = opt || {};
        if (!otherStream || !otherStream.ok || !otherStream.by) return bad('other');
        const alpha = typeof opt.alpha === 'number' ? Math.max(0, Math.min(1, opt.alpha)) : 0.5;
        const mode = (opt.mode === 'slerp' || opt.mode === 'linear' || opt.mode === 'ties' || opt.mode === 'dare' || opt.mode === 'model_stock' || opt.mode === 'della') ? opt.mode : 'linear';
        const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
        const dellaEps = typeof opt.epsilon === 'number' ? Math.max(0, Math.min(0.45, opt.epsilon)) : 0.15;
        const skip1D = !!opt.skip1D;
        let matched = 0;
        const matchMap = new Map();
        for (const t of st.tensors) {
          if (skip1D && t.shape.length < 2) continue;
          const ob = otherStream.by[t.name];
          if (!ob || ob.n !== t.n) continue;
          matchMap.set(t, ob);
          const outTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          t.dtype = outTy; t.nbytes = bytesOf(outTy, t.shape, t.n); t.dirty = true;
          matched++;
        }
        if (!matched) return bad('no_match');
        const rng = rng32(opt.seed || 42);
        pendingTransforms.push(async (t, curRaw, curTy) => {
          const ob = matchMap.get(t);
          if (!ob) return null;
          const fa = toF32FromRaw(curRaw, { dtype: curTy, shape: t.shape, n: t.n });
          const rawB = otherStream.streaming ? await readRaw(otherStream, ob) : (ob._u8 || otherStream.u8).subarray(ob.off, ob.off + ob.nbytes);
          const fb = toF32FromRaw(rawB, ob);
          if (!fa || !fb) return null;
          const out = new Float32Array(t.n);
          if (mode === 'slerp') {
            let na = 0, nb = 0, dot = 0;
            for (let i = 0; i < t.n; i++) { na += fa[i] * fa[i]; nb += fb[i] * fb[i]; dot += fa[i] * fb[i]; }
            na = Math.sqrt(na); nb = Math.sqrt(nb);
            const cosT = (na > 1e-12 && nb > 1e-12) ? Math.max(-1, Math.min(1, dot / (na * nb))) : 1;
            if (Math.abs(cosT) > 0.9995 || na <= 1e-12 || nb <= 1e-12) {
              for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
            } else {
              const th = Math.acos(cosT), sn = Math.sin(th), w0 = Math.sin((1 - alpha) * th) / sn, w1 = Math.sin(alpha * th) / sn, mag = na * (1 - alpha) + nb * alpha;
              for (let i = 0; i < t.n; i++) out[i] = (fa[i] / na * w0 + fb[i] / nb * w1) * mag;
            }
          } else if (mode === 'ties') {
            const w0 = 1 - alpha, w1 = alpha;
            const cutIdx = Math.min(t.n - 1, Math.floor(t.n * (1 - density)));
            const magTmp = new Float32Array(t.n);
            let th0 = 0, th1 = 0;
            if (density < 1) {
              for (let i = 0; i < t.n; i++) magTmp[i] = Math.abs(fa[i]);
              th0 = _quickselect(magTmp, cutIdx);
              for (let i = 0; i < t.n; i++) magTmp[i] = Math.abs(fb[i]);
              th1 = _quickselect(magTmp, cutIdx);
            }
            for (let i = 0; i < t.n; i++) {
              const a = fa[i], b = fb[i];
              const ka = Math.abs(a) >= th0, kb = Math.abs(b) >= th1;
              const el = ((ka ? a * w0 : 0) + (kb ? b * w1 : 0)) >= 0 ? 1 : -1;
              let num = 0, den = 0;
              if (ka && a * w0 !== 0 && (a * w0 > 0 ? 1 : -1) === el) { num += a * w0; den += Math.abs(w0); }
              if (kb && b * w1 !== 0 && (b * w1 > 0 ? 1 : -1) === el) { num += b * w1; den += Math.abs(w1); }
              out[i] = den > 0 ? (num / den) : (a * w0 + b * w1);
            }
          } else if (mode === 'della') {
            const w0 = 1 - alpha, w1 = alpha;
            const pruneDella = (arr) => {
              const dm = new Float32Array(t.n);
              let maxM = 0, meanM = 0;
              for (let i = 0; i < t.n; i++) { const am = Math.abs(arr[i]); meanM += am; if (am > maxM) maxM = am; }
              const scM = Math.max(meanM / Math.max(1, t.n), 1e-8);
              const invLM = maxM > 1e-12 ? (255 / Math.log1p(maxM / scM)) : 0;
              const hist = new Uint32Array(256);
              for (let i = 0; i < t.n; i++) hist[Math.min(255, (Math.log1p(Math.abs(arr[i]) / scM) * invLM) | 0)]++;
              const cdf = new Float32Array(256);
              let acc = 0, invN = 1 / Math.max(1, t.n);
              for (let b = 0; b < 256; b++) { cdf[b] = (acc + hist[b] * 0.5) * invN; acc += hist[b]; }
              for (let i = 0; i < t.n; i++) {
                const rk = cdf[Math.min(255, (Math.log1p(Math.abs(arr[i]) / scM) * invLM) | 0)];
                const kp = Math.max(0.05, Math.min(1.0, density + dellaEps * (2 * rk - 1)));
                dm[i] = rng() < kp ? (arr[i] / kp) : 0;
              }
              return dm;
            };
            const s0 = pruneDella(fa), s1 = pruneDella(fb);
            for (let i = 0; i < t.n; i++) {
              const a = s0[i] * w0, b = s1[i] * w1, el = (a + b) >= 0 ? 1 : -1;
              let num = 0, den = 0;
              if (a !== 0 && (a > 0 ? 1 : -1) === el) { num += a; den += Math.abs(w0); }
              if (b !== 0 && (b > 0 ? 1 : -1) === el) { num += b; den += Math.abs(w1); }
              out[i] = den > 0 ? (num / den) : 0;
            }
          } else if (mode === 'dare') {
            const invD = 1 / density;
            for (let i = 0; i < t.n; i++) out[i] = fa[i] + (rng() < density ? alpha * (fb[i] - fa[i]) * invD : 0);
          } else if (mode === 'model_stock') {
            // 2-model cosine-weighted anchor interpolation
            let na = 0, nb = 0, dot = 0;
            for (let i = 0; i < t.n; i++) { na += fa[i] * fa[i]; nb += fb[i] * fb[i]; dot += fa[i] * fb[i]; }
            const cos = (na > 1e-12 && nb > 1e-12) ? Math.max(0, Math.min(1, dot / Math.sqrt(na * nb))) : alpha;
            const tOpt = (2 * cos) / (cos + 1);
            for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - tOpt * alpha) + fb[i] * (tOpt * alpha);
          } else {
            for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
          }
          const outTy = encodeCheck(curTy, t.shape) ? curTy : 'F32';
          const nb = bytesOf(outTy, t.shape, t.n), outRaw = new Uint8Array(nb);
          encodeTensorTo(outTy, out, outRaw, 0);
          return { raw: outRaw, dtype: outTy };
        });
        return { ok: true, merged: matched, mode: mode, alpha: alpha, lazy: true };
      },
      /* ディスクバック・ストリーミング GGUF 書き出し (共有 _buildGGUFHeader で全 TypedArray/配列メタ完全保持) */
      exportGGUFStream: async (opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const gPlan = _buildGGUFHeader(st.meta, st.tensors, st.kind, 32);
        const hdr = gPlan.hdr, tEnc = gPlan.tEnc, totalBytes = gPlan.totalBytes, padZero = new Uint8Array(gPlan.al);
        const writable = opt.writable || null, onChunk = typeof opt.onChunk === 'function' ? opt.onChunk : null, onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const blobParts = opt.toBlob ? [hdr] : null;
        let written = hdr.length;
        if (writable) await writable.write(hdr);
        if (onChunk) await onChunk(hdr, { kind: 'header', written: written, total: totalBytes });
        for (let i = 0; i < tEnc.length; i++) {
          if (opt.signal && opt.signal.aborted) return bad('aborted');
          const te = tEnc[i];
          const mat = await materializeTensor(te.t);
          let chunk = mat.raw;
          if (mat.dtype !== te.outTy) {
            const f = toF32FromRaw(mat.raw, { dtype: mat.dtype, shape: te.t.shape, n: te.t.n });
            if (!f) return bad('dtype:' + mat.dtype);
            chunk = new Uint8Array(te.outNb);
            encodeTensorTo(te.outTy, f, chunk, 0);
          }
          written += chunk.length + te.pad;
          if (blobParts) { blobParts.push(chunk); if (te.pad) blobParts.push(padZero.subarray(0, te.pad)); }
          if (writable) { await writable.write(chunk); if (te.pad) await writable.write(padZero.subarray(0, te.pad)); }
          if (onChunk) { await onChunk(chunk, { kind: 'tensor', name: te.t.name, index: i, count: tEnc.length, written: written, total: totalBytes }); if (te.pad) await onChunk(padZero.subarray(0, te.pad), { kind: 'pad', written: written, total: totalBytes }); }
          if (onProgress) onProgress({ done: i + 1, total: tEnc.length, bytes: written, totalBytes: totalBytes, name: te.t.name });
        }
        if (writable && opt.closeWritable !== false && typeof writable.close === 'function') await writable.close();
        const ms = +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1);
        return { ok: true, bytes: totalBytes, ms: ms, blob: blobParts && typeof Blob === 'function' ? new Blob(blobParts, { type: 'application/octet-stream' }) : null };
      },
      /* ディスクバック・ストリーミング Safetensors 書き出し (>2GB GGUF -> Safetensors ストリーミング変換対応) */
      exportSafetensorsStream: async (opt) => {
        opt = opt || {};
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const prefTy = (opt.dtype === 'F16' || opt.dtype === 'BF16' || opt.dtype === 'F32' || opt.dtype === 'F8_E4M3') ? opt.dtype : null;
        const header = Object.create(null);
        const mdOut = { format: 'pt', maker: 'NanoJSLLM (kk9287lo / Phoenix_APT)' };
        if (st.meta && st.meta['general.name']) mdOut.name = String(st.meta['general.name']);
        header.__metadata__ = mdOut;
        const plan = [];
        let dataOff = 0;
        for (const t of st.tensors) {
          let outTy = t.dtype, outNb = t.nbytes;
          if (!ST_TY[t.dtype]) { outTy = prefTy || 'F16'; outNb = bytesOf(outTy, t.shape, t.n); }
          else if (prefTy && prefTy !== t.dtype && t.run && t.shape.length >= 2 && encodeCheck(prefTy, t.shape)) { outTy = prefTy; outNb = bytesOf(outTy, t.shape, t.n); }
          header[t.name] = { dtype: outTy, shape: t.shape.slice(), data_offsets: [dataOff, dataOff + outNb] };
          plan.push({ t: t, outTy: outTy, outNb: outNb });
          dataOff += outNb;
        }
        const mb = utf8EncS(JSON.stringify(header));
        const hdr = new Uint8Array(8 + mb.length);
        const dv = new DataView(hdr.buffer);
        dv.setUint32(0, mb.length >>> 0, true); dv.setUint32(4, 0, true);
        hdr.set(mb, 8);
        const totalBytes = hdr.length + dataOff;
        const writable = opt.writable || null, onChunk = typeof opt.onChunk === 'function' ? opt.onChunk : null, onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const blobParts = opt.toBlob ? [hdr] : null;
        let written = hdr.length;
        if (writable) await writable.write(hdr);
        if (onChunk) await onChunk(hdr, { kind: 'header', written: written, total: totalBytes });
        for (let i = 0; i < plan.length; i++) {
          if (opt.signal && opt.signal.aborted) return bad('aborted');
          const item = plan[i];
          const mat = await materializeTensor(item.t);
          let chunk = mat.raw;
          if (mat.dtype !== item.outTy) {
            const f = toF32FromRaw(mat.raw, { dtype: mat.dtype, shape: item.t.shape, n: item.t.n });
            if (!f) return bad('dtype:' + mat.dtype);
            chunk = new Uint8Array(item.outNb);
            encodeTensorTo(item.outTy, f, chunk, 0);
          }
          written += chunk.length;
          if (blobParts) blobParts.push(chunk);
          if (writable) await writable.write(chunk);
          if (onChunk) await onChunk(chunk, { kind: 'tensor', name: item.t.name, index: i, count: plan.length, written: written, total: totalBytes });
          if (onProgress) onProgress({ done: i + 1, total: plan.length, bytes: written, totalBytes: totalBytes, name: item.t.name });
        }
        if (writable && opt.closeWritable !== false && typeof writable.close === 'function') await writable.close();
        const ms = +((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(1);
        return { ok: true, bytes: totalBytes, ms: ms, blob: blobParts && typeof Blob === 'function' ? new Blob(blobParts, { type: 'application/octet-stream' }) : null };
      }
    };
  };

  const encodeCheck = (ty, shape) => {
    if (!['F32', 'F16', 'BF16', 'F8_E4M3', 'Q8_0', 'Q4_0', 'Q5_0', 'IQ4_NL', 'MXFP4', 'NVFP4', 'Q1_0', 'Q2_0', 'Q2_0_g64', 'FQ4_G256', 'Q2_K', 'Q3_K', 'Q4_K', 'Q5_K', 'Q6_K'].includes(ty)) return false;
    const inner = shape.length ? shape[shape.length - 1] : 1;
    if (ty === 'Q8_0' || ty === 'Q4_0' || ty === 'Q5_0' || ty === 'IQ4_NL' || ty === 'MXFP4') return inner % 32 === 0;
    if (ty === 'NVFP4' || ty === 'Q2_0' || ty === 'Q2_0_g64') return inner % 64 === 0;
    if (ty === 'Q1_0') return inner % 128 === 0;
    if (ty === 'FQ4_G256' || ty === 'Q2_K' || ty === 'Q3_K' || ty === 'Q4_K' || ty === 'Q5_K' || ty === 'Q6_K') return inner % 256 === 0;
    return true;
  };

  /* ---- フラット SoA TypedArray Wengert テープ自動微分 (ゼロ再帰・ゼロオブジェクトグラフ) ---- */
  const _OP_LEAF = 0, _OP_ADD = 1, _OP_SUB = 2, _OP_MUL = 3, _OP_DIV = 4, _OP_POW = 5, _OP_NEG = 6, _OP_RELU = 7, _OP_TANH = 8, _OP_EXP = 9, _OP_LOG = 10;
  class _WengertTape {
    constructor(cap) {
      const c = Math.max(64, cap | 0);
      this.cap = c;
      this.len = 0;
      this.val = new Float64Array(c);
      this.grad = new Float64Array(c);
      this.op = new Uint8Array(c);
      this.lhs = new Int32Array(c);
      this.rhs = new Int32Array(c);
      this.aux = new Float64Array(c);
    }
    _grow() {
      const nc = this.cap * 2;
      const growF = (a) => { const b = new Float64Array(nc); b.set(a); return b; };
      const growI = (a) => { const b = new Int32Array(nc); b.set(a); return b; };
      const growU = (a) => { const b = new Uint8Array(nc); b.set(a); return b; };
      this.val = growF(this.val); this.grad = growF(this.grad); this.aux = growF(this.aux);
      this.lhs = growI(this.lhs); this.rhs = growI(this.rhs); this.op = growU(this.op);
      this.cap = nc;
    }
    push(v, op, l, r, aux) {
      if (this.len >= this.cap) this._grow();
      const id = this.len++;
      this.val[id] = v; this.grad[id] = 0; this.op[id] = op;
      this.lhs[id] = l; this.rhs[id] = r; this.aux[id] = aux || 0;
      return id;
    }
    reverse(rootId) {
      const val = this.val, g = this.grad, op = this.op, lhs = this.lhs, rhs = this.rhs, aux = this.aux;
      g.fill(0, 0, rootId + 1);
      g[rootId] = 1;
      for (let k = rootId; k >= 0; k--) {
        const gk = g[k];
        if (gk === 0) continue;
        const code = op[k];
        if (code === _OP_LEAF) continue;
        const l = lhs[k], r = rhs[k];
        if (code === _OP_ADD) { g[l] += gk; g[r] += gk; }
        else if (code === _OP_SUB) { g[l] += gk; g[r] -= gk; }
        else if (code === _OP_MUL) { g[l] += val[r] * gk; g[r] += val[l] * gk; }
        else if (code === _OP_DIV) { const rv = val[r]; g[l] += gk / rv; g[r] -= (val[l] / (rv * rv)) * gk; }
        else if (code === _OP_POW) { const e = aux[k]; g[l] += e * Math.pow(val[l], e - 1) * gk; }
        else if (code === _OP_NEG) { g[l] -= gk; }
        else if (code === _OP_RELU) { if (val[l] > 0) g[l] += gk; }
        else if (code === _OP_TANH) { const t = val[k]; g[l] += (1 - t * t) * gk; }
        else if (code === _OP_EXP) { g[l] += val[k] * gk; }
        else if (code === _OP_LOG) { g[l] += gk / Math.max(val[l], 1e-12); }
      }
    }
    reset(shrink) {
      this.len = 0;
      if (shrink && this.cap > 4096) {
        this.cap = 256;
        this.val = new Float64Array(256);
        this.grad = new Float64Array(256);
        this.op = new Uint8Array(256);
        this.lhs = new Int32Array(256);
        this.rhs = new Int32Array(256);
        this.aux = new Float64Array(256);
      }
    }
  }
  const _defaultTape = new _WengertTape(256);
  let _activeTape = _defaultTape;

  class Value {
    constructor(data, _tape, _id) {
      if (_tape && _id !== undefined) {
        this._tape = _tape;
        this._id = _id;
      } else {
        const t = _tape || _activeTape;
        this._tape = t;
        this._id = t.push(Number(data), _OP_LEAF, -1, -1, 0);
      }
    }
    static resetTape(shrink) {
      _defaultTape.reset(!!shrink);
      return _defaultTape.len;
    }
    static tapeSize() {
      return _activeTape.len;
    }
    static createTape(cap) {
      return new _WengertTape(cap || 256);
    }
    static withTape(fn, cap) {
      const prev = _activeTape;
      const scoped = new _WengertTape(cap || 256);
      _activeTape = scoped;
      try {
        const res = fn(scoped);
        if (res && typeof res.then === 'function') {
          _activeTape = prev;
          return res.finally(() => scoped.reset(true));
        }
        _activeTape = prev;
        scoped.reset(true);
        return res;
      } catch (e) {
        _activeTape = prev;
        scoped.reset(true);
        throw e;
      }
    }
    get data() { return this._tape.val[this._id]; }
    set data(v) { this._tape.val[this._id] = Number(v); }
    get grad() { return this._tape.grad[this._id]; }
    set grad(v) { this._tape.grad[this._id] = Number(v); }
    _lift(other) {
      if (other instanceof Value && other._tape === this._tape) return other._id;
      const v = other instanceof Value ? other.data : Number(other);
      return this._tape.push(v, _OP_LEAF, -1, -1, 0);
    }
    add(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] + t.val[r], _OP_ADD, this._id, r, 0));
    }
    sub(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] - t.val[r], _OP_SUB, this._id, r, 0));
    }
    mul(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] * t.val[r], _OP_MUL, this._id, r, 0));
    }
    div(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] / t.val[r], _OP_DIV, this._id, r, 0));
    }
    pow(exp) {
      const e = Number(exp), t = this._tape;
      return new Value(0, t, t.push(Math.pow(t.val[this._id], e), _OP_POW, this._id, -1, e));
    }
    neg() {
      const t = this._tape;
      return new Value(0, t, t.push(-t.val[this._id], _OP_NEG, this._id, -1, 0));
    }
    relu() {
      const t = this._tape, x = t.val[this._id];
      return new Value(0, t, t.push(x > 0 ? x : 0, _OP_RELU, this._id, -1, 0));
    }
    tanh() {
      const t = this._tape;
      return new Value(0, t, t.push(Math.tanh(t.val[this._id]), _OP_TANH, this._id, -1, 0));
    }
    exp() {
      const t = this._tape;
      return new Value(0, t, t.push(Math.exp(t.val[this._id]), _OP_EXP, this._id, -1, 0));
    }
    log() {
      const t = this._tape, x = Math.max(t.val[this._id], 1e-12);
      return new Value(0, t, t.push(Math.log(x), _OP_LOG, this._id, -1, 0));
    }
    backward() {
      this._tape.reverse(this._id);
    }
  }

  /* ---- ベクトル化 Float64 行列エンジン & 解析的逆伝播 Transformer スクラッチ学習器 (ゼロオブジェクト生成) ---- */
  const createMicroGPT = (opt) => {
    opt = opt || {};
    const nEmbd = Math.max(4, (opt.nEmbd || 16) | 0);
    const nHead = Math.max(1, (opt.nHead || 2) | 0);
    const nLayer = Math.max(1, (opt.nLayer || 1) | 0);
    const blockSize = Math.max(4, (opt.blockSize || 16) | 0);
    const headDim = (nEmbd / nHead) | 0;
    const ffnDim = nEmbd * 2;
    if (nEmbd % nHead !== 0) throw new Error('NanoJSLLM.createMicroGPT: nEmbd must be divisible by nHead');
    const rand = rng32(opt.seed !== undefined ? opt.seed : 42);
    const chars = Array.isArray(opt.vocab) && opt.vocab.length
      ? opt.vocab.slice()
      : Array.from(new Set(String(opt.corpus || 'abcdefghijklmnopqrstuvwxyz ').split(''))).sort();
    const BOS = chars.length;
    const EOS = chars.length + 1;
    const vocabSize = chars.length + 2;
    const stoi = Object.create(null);
    for (let i = 0; i < chars.length; i++) stoi[chars[i]] = i;

    /* 全重みを単一連続 Float64Array にパッキング + 層別 Fan-in Xavier/残差スケーリング一様初期化 (Box-Muller 不使用) */
    let totalParams = 0;
    const allocSlice = (n) => { const off = totalParams; totalParams += n; return off; };
    const offWte = allocSlice(vocabSize * nEmbd);
    const offWpe = allocSlice(blockSize * nEmbd);
    const offLm = allocSlice(vocabSize * nEmbd);
    const layerOffs = [];
    for (let l = 0; l < nLayer; l++) {
      layerOffs.push({
        wq: allocSlice(nEmbd * nEmbd), wk: allocSlice(nEmbd * nEmbd),
        wv: allocSlice(nEmbd * nEmbd), wo: allocSlice(nEmbd * nEmbd),
        fc1: allocSlice(ffnDim * nEmbd), fc2: allocSlice(nEmbd * ffnDim)
      });
    }
    const P = new Float64Array(totalParams);
    const fillUniform = (off, len, fanIn, resScale) => {
      const lim = Math.sqrt(3 / Math.max(1, fanIn)) * (resScale || 1);
      const span = 2 * lim;
      for (let i = 0; i < len; i++) P[off + i] = rand() * span - lim;
    };
    const resInv = 1 / Math.sqrt(2 * nLayer);
    fillUniform(offWte, vocabSize * nEmbd, nEmbd, 0.5);
    fillUniform(offWpe, blockSize * nEmbd, nEmbd, 0.5);
    fillUniform(offLm, vocabSize * nEmbd, nEmbd, 0.5);
    for (let l = 0; l < nLayer; l++) {
      const lo = layerOffs[l];
      fillUniform(lo.wq, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wk, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wv, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wo, nEmbd * nEmbd, nEmbd, resInv);
      fillUniform(lo.fc1, ffnDim * nEmbd, nEmbd, 1);
      fillUniform(lo.fc2, nEmbd * ffnDim, ffnDim, resInv);
    }
    const G = new Float64Array(totalParams);
    const mAdam = new Float64Array(totalParams);
    const vAdam = new Float64Array(totalParams);
    let stepNum = 0;

    /* 事前確保アクティベーション & 逆伝播スクラッチバッファ (ステップ毎アロケーション 0) */
    const invSqrtHd = 1 / Math.sqrt(headDim);
    const rmsEps = 1e-5;
    const xRaw = new Float64Array(blockSize * nEmbd);
    const xN0 = new Float64Array(blockSize * nEmbd);
    const r0Inv = new Float64Array(blockSize);
    const xFinN = new Float64Array(blockSize * nEmbd);
    const rFinInv = new Float64Array(blockSize);
    const logitsAll = new Float64Array(blockSize * vocabSize);
    const probsAll = new Float64Array(blockSize * vocabSize);
    const layersBuf = [];
    for (let l = 0; l < nLayer; l++) {
      layersBuf.push({
        xIn: new Float64Array(blockSize * nEmbd),
        xN1: new Float64Array(blockSize * nEmbd), r1Inv: new Float64Array(blockSize),
        q: new Float64Array(blockSize * nEmbd), k: new Float64Array(blockSize * nEmbd), v: new Float64Array(blockSize * nEmbd),
        attW: new Float64Array(blockSize * nHead * blockSize),
        attOut: new Float64Array(blockSize * nEmbd),
        xRes1: new Float64Array(blockSize * nEmbd),
        xN2: new Float64Array(blockSize * nEmbd), r2Inv: new Float64Array(blockSize),
        ffPre: new Float64Array(blockSize * ffnDim),
        ffAct: new Float64Array(blockSize * ffnDim),
        dq: new Float64Array(blockSize * nEmbd), dk: new Float64Array(blockSize * nEmbd), dv: new Float64Array(blockSize * nEmbd)
      });
    }
    const dxCur = new Float64Array(blockSize * nEmbd);
    const dxTmp = new Float64Array(nEmbd);
    const dAtt = new Float64Array(nEmbd);
    const dFf = new Float64Array(ffnDim);
    const dLog = new Float64Array(vocabSize);
    const dSc = new Float64Array(blockSize);

    const rmsFwd = (src, sOff, dst, dOff, D) => {
      let ss = 0;
      for (let i = 0; i < D; i++) { const v = src[sOff + i]; ss += v * v; }
      const inv = 1 / Math.sqrt(ss / D + rmsEps);
      for (let i = 0; i < D; i++) dst[dOff + i] = src[sOff + i] * inv;
      return inv;
    };
    const rmsBwd = (x, xOff, inv, dy, dyOff, dx, dxOff, D) => {
      let dot = 0;
      for (let i = 0; i < D; i++) dot += dy[dyOff + i] * x[xOff + i];
      const scale = (dot * inv * inv * inv) / D;
      for (let i = 0; i < D; i++) dx[dxOff + i] += dy[dyOff + i] * inv - x[xOff + i] * scale;
    };
    const matFwd = (wOff, r, c, x, xOff, y, yOff) => {
      for (let i = 0; i < r; i++) {
        let s = 0; const ro = wOff + i * c;
        for (let j = 0; j < c; j++) s += P[ro + j] * x[xOff + j];
        y[yOff + i] = s;
      }
    };
    const matBwd = (wOff, r, c, x, xOff, dy, dyOff, dx, dxOff) => {
      for (let i = 0; i < r; i++) {
        const g = dy[dyOff + i]; if (g === 0) continue;
        const ro = wOff + i * c;
        for (let j = 0; j < c; j++) {
          G[ro + j] += g * x[xOff + j];
          dx[dxOff + j] += P[ro + j] * g;
        }
      }
    };
    const softmaxVec = (src, sOff, dst, dOff, len) => {
      let mx = -Infinity;
      for (let i = 0; i < len; i++) if (src[sOff + i] > mx) mx = src[sOff + i];
      let z = 0;
      for (let i = 0; i < len; i++) { const e = Math.exp(src[sOff + i] - mx); dst[dOff + i] = e; z += e; }
      const iz = 1 / z;
      for (let i = 0; i < len; i++) dst[dOff + i] *= iz;
    };

    const forwardPos = (tokenId, pos, capture) => {
      const pOff = pos * nEmbd;
      const te = offWte + tokenId * nEmbd, pe = offWpe + pos * nEmbd;
      for (let i = 0; i < nEmbd; i++) xRaw[pOff + i] = P[te + i] + P[pe + i];
      r0Inv[pos] = rmsFwd(xRaw, pOff, xN0, pOff, nEmbd);
      if (capture) {
        const emb = new Array(nEmbd);
        for (let i = 0; i < nEmbd; i++) emb[i] = +xN0[pOff + i].toFixed(4);
        capture.embeddings.push(emb);
      }
      let curBuf = xN0;
      for (let l = 0; l < nLayer; l++) {
        const lo = layerOffs[l], lb = layersBuf[l];
        for (let i = 0; i < nEmbd; i++) lb.xIn[pOff + i] = curBuf[pOff + i];
        lb.r1Inv[pos] = rmsFwd(lb.xIn, pOff, lb.xN1, pOff, nEmbd);
        matFwd(lo.wq, nEmbd, nEmbd, lb.xN1, pOff, lb.q, pOff);
        matFwd(lo.wk, nEmbd, nEmbd, lb.xN1, pOff, lb.k, pOff);
        matFwd(lo.wv, nEmbd, nEmbd, lb.xN1, pOff, lb.v, pOff);
        const layerWeights = capture ? [] : null;
        for (let headOff = 0, awBase = pos * nHead * blockSize; headOff < nEmbd; headOff += headDim, awBase += blockSize) {
          const qOff = pOff + headOff;
          let mx = -Infinity;
          for (let t = 0, kOff = headOff; t <= pos; t++, kOff += nEmbd) {
            let dot = 0;
            for (let j = 0; j < headDim; j++) dot += lb.q[qOff + j] * lb.k[kOff + j];
            const sc = dot * invSqrtHd;
            lb.attW[awBase + t] = sc;
            if (sc > mx) mx = sc;
          }
          let z = 0;
          for (let t = 0; t <= pos; t++) { const e = Math.exp(lb.attW[awBase + t] - mx); lb.attW[awBase + t] = e; z += e; }
          const iz = 1 / z;
          for (let t = 0; t <= pos; t++) lb.attW[awBase + t] *= iz;
          if (layerWeights) {
            const hw = new Array(pos + 1);
            for (let t = 0; t <= pos; t++) hw[t] = +lb.attW[awBase + t].toFixed(4);
            layerWeights.push(hw);
          }
          for (let j = 0; j < headDim; j++) {
            let acc = 0;
            for (let t = 0, vOff = headOff + j; t <= pos; t++, vOff += nEmbd) acc += lb.attW[awBase + t] * lb.v[vOff];
            lb.attOut[qOff + j] = acc;
          }
        }
        if (capture) capture.attnWeights[l].push(layerWeights);
        matFwd(lo.wo, nEmbd, nEmbd, lb.attOut, pOff, lb.xRes1, pOff);
        for (let i = 0; i < nEmbd; i++) lb.xRes1[pOff + i] += lb.xIn[pOff + i];
        lb.r2Inv[pos] = rmsFwd(lb.xRes1, pOff, lb.xN2, pOff, nEmbd);
        matFwd(lo.fc1, ffnDim, nEmbd, lb.xN2, pOff, lb.ffPre, pos * ffnDim);
        const fOff = pos * ffnDim, cG = 0.7978845608028654;
        for (let i = 0; i < ffnDim; i++) {
          const z = lb.ffPre[fOff + i];
          lb.ffAct[fOff + i] = 0.5 * z * (1 + Math.tanh(cG * (z + 0.044715 * z * z * z)));
        } /* tanh-GeLU (engine.js gpt2 と厳密一致) */
        matFwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxTmp, 0);
        for (let i = 0; i < nEmbd; i++) lb.xRes1[pOff + i] += dxTmp[i];
        /* xRes1 をそのまま次層の入力として保持するため、xN2 の直前に保存済み残差は次層の xIn へ渡す */
        curBuf = lb.xRes1;
      }
      rFinInv[pos] = rmsFwd(curBuf, pOff, xFinN, pOff, nEmbd);
      matFwd(offLm, vocabSize, nEmbd, xFinN, pOff, logitsAll, pos * vocabSize);
      softmaxVec(logitsAll, pos * vocabSize, probsAll, pos * vocabSize, vocabSize);
    };

    /* ゼロアロケーション BOS..EOS エンコーダ (事前確保 Int32Array へ直接書込) */
    const docBuf = new Int32Array(blockSize + 1);
    const encodeDocInto = (doc) => {
      let len = 0;
      docBuf[len++] = BOS;
      const s = String(doc || '');
      for (let i = 0; i < s.length && len < blockSize; i++) if (s[i] in stoi) docBuf[len++] = stoi[s[i]];
      docBuf[len++] = EOS;
      return len;
    };

    const trainStep = (doc, sopt) => {
      sopt = sopt || {};
      const lr = sopt.lr !== undefined ? sopt.lr : 0.02;
      const beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = sopt.weightDecay !== undefined ? sopt.weightDecay : 0.01, gradClip = 1.0;
      const seqLen = encodeDocInto(doc);
      const n = Math.min(blockSize, seqLen - 1);
      if (n <= 0) return { step: stepNum, loss: 0, lr: lr };
      G.fill(0);
      dxCur.fill(0, 0, n * nEmbd);
      let totalLoss = 0;
      for (let pos = 0; pos < n; pos++) {
        forwardPos(docBuf[pos], pos, null);
        const tgt = docBuf[pos + 1];
        totalLoss -= Math.log(Math.max(probsAll[pos * vocabSize + tgt], 1e-12));
      }
      const invN = 1 / n;
      const lossVal = totalLoss * invN;
      /* 解析的逆伝播: LM head -> 最終 RMSNorm -> 各層 (FFN -> Attention -> RMSNorm) -> 埋め込み */
      const lastBuf = nLayer > 0 ? layersBuf[nLayer - 1].xRes1 : xN0;
      for (let pos = 0; pos < n; pos++) {
        const tgt = docBuf[pos + 1], lOff = pos * vocabSize, pOff = pos * nEmbd;
        for (let i = 0; i < vocabSize; i++) dLog[i] = (probsAll[lOff + i] - (i === tgt ? 1 : 0)) * invN;
        dxTmp.fill(0);
        matBwd(offLm, vocabSize, nEmbd, xFinN, pOff, dLog, 0, dxTmp, 0);
        rmsBwd(lastBuf, pOff, rFinInv[pos], dxTmp, 0, dxCur, pOff, nEmbd);
      }
      const cG = 0.7978845608028654;
      for (let l = nLayer - 1; l >= 0; l--) {
        const lo = layerOffs[l], lb = layersBuf[l];
        lb.dq.fill(0, 0, n * nEmbd); lb.dk.fill(0, 0, n * nEmbd); lb.dv.fill(0, 0, n * nEmbd);
        for (let pos = 0; pos < n; pos++) {
          const pOff = pos * nEmbd, fOff = pos * ffnDim;
          /* FFN residual + fc2 -> GeLU -> fc1 -> rmsNorm2 */
          dFf.fill(0);
          matBwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxCur, pOff, dFf, 0);
          for (let i = 0; i < ffnDim; i++) {
            const z = lb.ffPre[fOff + i];
            const th = Math.tanh(cG * (z + 0.044715 * z * z * z));
            dFf[i] *= 0.5 * (1 + th) + 0.5 * z * (1 - th * th) * cG * (1 + 3 * 0.044715 * z * z);
          }
          dxTmp.fill(0);
          matBwd(lo.fc1, ffnDim, nEmbd, lb.xN2, pOff, dFf, 0, dxTmp, 0);
          /* xRes1 before FFN add = xRes1 - fc2(ffAct); exact rms2 input is xN2 / r2Inv */
          const r2 = lb.r2Inv[pos], invR2 = 1 / r2;
          let dot2 = 0;
          for (let i = 0; i < nEmbd; i++) dot2 += dxTmp[i] * (lb.xN2[pOff + i] * invR2);
          const sc2 = (dot2 * r2 * r2 * r2) / nEmbd;
          for (let i = 0; i < nEmbd; i++) dxCur[pOff + i] += dxTmp[i] * r2 - (lb.xN2[pOff + i] * invR2) * sc2;
          /* Attention output projection wo */
          dAtt.fill(0);
          matBwd(lo.wo, nEmbd, nEmbd, lb.attOut, pOff, dxCur, pOff, dAtt, 0);
          /* Multi-head causal attention backward */
          for (let headOff = 0, awBase = pos * nHead * blockSize; headOff < nEmbd; headOff += headDim, awBase += blockSize) {
            const qOff = pOff + headOff;
            let dotW = 0;
            for (let t = 0, vOff = headOff; t <= pos; t++, vOff += nEmbd) {
              let dw = 0;
              const w = lb.attW[awBase + t];
              for (let j = 0; j < headDim; j++) {
                const da = dAtt[headOff + j];
                dw += da * lb.v[vOff + j];
                lb.dv[vOff + j] += w * da;
              }
              dSc[t] = dw;
              dotW += w * dw;
            }
            for (let t = 0, kOff = headOff; t <= pos; t++, kOff += nEmbd) {
              const gSc = lb.attW[awBase + t] * (dSc[t] - dotW) * invSqrtHd;
              for (let j = 0; j < headDim; j++) {
                lb.dq[qOff + j] += gSc * lb.k[kOff + j];
                lb.dk[kOff + j] += gSc * lb.q[qOff + j];
              }
            }
          }
        }
        /* Q/K/V projections + rmsNorm1 backward */
        for (let pos = 0; pos < n; pos++) {
          const pOff = pos * nEmbd;
          dxTmp.fill(0);
          matBwd(lo.wq, nEmbd, nEmbd, lb.xN1, pOff, lb.dq, pOff, dxTmp, 0);
          matBwd(lo.wk, nEmbd, nEmbd, lb.xN1, pOff, lb.dk, pOff, dxTmp, 0);
          matBwd(lo.wv, nEmbd, nEmbd, lb.xN1, pOff, lb.dv, pOff, dxTmp, 0);
          rmsBwd(lb.xIn, pOff, lb.r1Inv[pos], dxTmp, 0, dxCur, pOff, nEmbd);
        }
      }
      /* Initial rmsNorm0 + token/position embeddings backward */
      for (let pos = 0; pos < n; pos++) {
        const pOff = pos * nEmbd;
        dxTmp.fill(0);
        rmsBwd(xRaw, pOff, r0Inv[pos], dxCur, pOff, dxTmp, 0, nEmbd);
        const te = offWte + docBuf[pos] * nEmbd, pe = offWpe + pos * nEmbd;
        for (let i = 0; i < nEmbd; i++) { G[te + i] += dxTmp[i]; G[pe + i] += dxTmp[i]; }
      }
      /* L2 勾配クリッピング + 単一連続ループ AdamW (decoupled weight decay) 更新 */
      let gNormSq = 0;
      for (let i = 0; i < totalParams; i++) gNormSq += G[i] * G[i];
      const gScale = gNormSq > gradClip * gradClip ? (gradClip / Math.sqrt(gNormSq)) : 1;
      stepNum++;
      const bc1 = 1 - Math.pow(beta1, stepNum), bc2 = 1 - Math.pow(beta2, stepNum);
      for (let i = 0; i < totalParams; i++) {
        const gi = G[i] * gScale;
        mAdam[i] = beta1 * mAdam[i] + (1 - beta1) * gi;
        vAdam[i] = beta2 * vAdam[i] + (1 - beta2) * gi * gi;
        P[i] = P[i] * (1 - lr * wd) - lr * (mAdam[i] / bc1) / (Math.sqrt(vAdam[i] / bc2) + eps);
      }
      return { step: stepNum, loss: +lossVal.toFixed(4), lr: +lr.toFixed(6) };
    };

    const train = (docs, topt) => {
      topt = topt || {};
      const list = Array.isArray(docs) && docs.length ? docs : [String(opt.corpus || 'nano')];
      const steps = Math.max(1, (topt.steps || 20) | 0);
      const baseLr = topt.lr !== undefined ? topt.lr : 0.02;
      const minLr = baseLr * 0.05;
      const warmup = Math.max(1, Math.min(steps - 1, (steps * 0.1) | 0));
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let initialLoss = 0, finalLoss = 0;
      for (let s = 0; s < steps; s++) {
        let lr;
        if (s < warmup && steps > 2) {
          lr = baseLr * ((s + 1) / warmup);
        } else {
          const prog = steps > warmup ? (s - warmup) / Math.max(1, steps - warmup) : 1;
          lr = minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * prog));
        }
        const r = trainStep(list[s % list.length], { lr: lr });
        if (s === 0) initialLoss = r.loss;
        finalLoss = r.loss;
        if (typeof topt.onStep === 'function') topt.onStep(r);
      }
      const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return { ok: true, steps: steps, initialLoss: initialLoss, finalLoss: finalLoss, vocabSize: vocabSize, paramCount: totalParams, ms: +ms.toFixed(1) };
    };

    const inspect = (text) => {
      const ids = [BOS];
      const s = String(text || '');
      for (let i = 0; i < s.length && ids.length < blockSize; i++) if (s[i] in stoi) ids.push(stoi[s[i]]);
      const capture = { embeddings: [], attnWeights: Array.from({ length: nLayer }, () => []) };
      for (let pos = 0; pos < ids.length; pos++) forwardPos(ids[pos], pos, capture);
      const last = ids.length - 1, lOff = last * vocabSize;
      const logits = new Array(vocabSize), probs = new Array(vocabSize);
      for (let i = 0; i < vocabSize; i++) { logits[i] = +logitsAll[lOff + i].toFixed(4); probs[i] = +probsAll[lOff + i].toFixed(4); }
      return {
        tokens: ids,
        chars: ids.map((id) => (id === BOS ? '<BOS>' : chars[id])),
        embeddings: capture.embeddings,
        attnWeights: capture.attnWeights,
        logits: logits,
        probs: probs
      };
    };

    const genCdf = new Float64Array(vocabSize);
    const generate = (prompt, gopt) => {
      gopt = gopt || {};
      const maxTok = Math.min(blockSize, Math.max(1, (gopt.max_tokens || 12) | 0));
      const temp = gopt.temperature !== undefined ? gopt.temperature : 0.8;
      const gr = rng32(gopt.seed !== undefined ? gopt.seed : 7);
      const pStr = String(prompt || '');
      let pos = 0, tok = BOS, out = '';
      for (let i = 0; i < pStr.length && pos < blockSize - 1; i++) {
        forwardPos(tok, pos++, null);
        if (pStr[i] in stoi) { tok = stoi[pStr[i]]; out += pStr[i]; }
      }
      for (let k = 0; k < maxTok && pos < blockSize; k++) {
        const curPos = pos++;
        forwardPos(tok, curPos, null);
        const lOff = curPos * vocabSize;
        let maxLogit = logitsAll[lOff], bestIdx = 0;
        for (let i = 1; i < vocabSize; i++) {
          const lv = logitsAll[lOff + i];
          if (lv > maxLogit) { maxLogit = lv; bestIdx = i; }
        }
        let next = bestIdx;
        if (temp > 1e-4) {
          const invT = 1 / temp;
          let sum = 0;
          for (let i = 0; i < vocabSize; i++) {
            sum += Math.exp((logitsAll[lOff + i] - maxLogit) * invT);
            genCdf[i] = sum;
          }
          const target = gr() * sum;
          let lo = 0, hi = vocabSize - 1;
          while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (genCdf[mid] < target) lo = mid + 1;
            else hi = mid;
          }
          next = lo;
        }
        if (next === EOS || next === BOS) break;
        out += chars[next];
        tok = next;
      }
      return out;
    };

    /* createMicroGPT -> openEditor / 推論エンジン直結ブリッジ (GPT-2 アーキテクチャで推論数式と厳密一致) */
    const buildExportBundle = (bopt) => {
      bopt = bopt || {};
      const modelName = String(bopt.name || 'microgpt');
      const sliceF32 = (off, len) => { const a = new Float32Array(len); for (let i = 0; i < len; i++) a[i] = P[off + i]; return a; };
      const onesF32 = (n) => { const a = new Float32Array(n); a.fill(1); return a; };
      const tList = [
        { name: 'token_embd.weight', shape: [vocabSize, nEmbd], data: sliceF32(offWte, vocabSize * nEmbd) },
        { name: 'position_embd.weight', shape: [blockSize, nEmbd], data: sliceF32(offWpe, blockSize * nEmbd) },
        { name: 'token_embd_norm.weight', shape: [nEmbd], data: onesF32(nEmbd) },
        { name: 'output_norm.weight', shape: [nEmbd], data: onesF32(nEmbd) },
        { name: 'output.weight', shape: [vocabSize, nEmbd], data: sliceF32(offLm, vocabSize * nEmbd) }
      ];
      for (let l = 0; l < nLayer; l++) {
        const lo = layerOffs[l], pfx = 'blk.' + l + '.';
        tList.push(
          { name: pfx + 'attn_norm.weight', shape: [nEmbd], data: onesF32(nEmbd) },
          { name: pfx + 'attn_q.weight', shape: [nEmbd, nEmbd], data: sliceF32(lo.wq, nEmbd * nEmbd) },
          { name: pfx + 'attn_k.weight', shape: [nEmbd, nEmbd], data: sliceF32(lo.wk, nEmbd * nEmbd) },
          { name: pfx + 'attn_v.weight', shape: [nEmbd, nEmbd], data: sliceF32(lo.wv, nEmbd * nEmbd) },
          { name: pfx + 'attn_output.weight', shape: [nEmbd, nEmbd], data: sliceF32(lo.wo, nEmbd * nEmbd) },
          { name: pfx + 'ffn_norm.weight', shape: [nEmbd], data: onesF32(nEmbd) },
          { name: pfx + 'ffn_up.weight', shape: [ffnDim, nEmbd], data: sliceF32(lo.fc1, ffnDim * nEmbd) },
          { name: pfx + 'ffn_down.weight', shape: [nEmbd, ffnDim], data: sliceF32(lo.fc2, nEmbd * ffnDim) }
        );
      }
      let totalB = 0;
      for (const t of tList) totalB += t.data.byteLength;
      const u8 = new Uint8Array(totalB), by = Object.create(null), tensors = [];
      let off = 0;
      for (const t of tList) {
        encodeTensorTo('F32', t.data, u8, off);
        const ent = { name: t.name, dtype: 'F32', shape: t.shape, n: t.data.length, off: off, nbytes: t.data.byteLength, run: true };
        tensors.push(ent); by[t.name] = ent; off += t.data.byteLength;
      }
      const tokens = chars.concat(['<BOS>', '<EOS>']);
      const meta = {
        'general.architecture': 'gpt2',
        'general.name': modelName,
        'gpt2.block_count': nLayer,
        'gpt2.context_length': blockSize,
        'gpt2.embedding_length': nEmbd,
        'gpt2.feed_forward_length': ffnDim,
        'gpt2.attention.head_count': nHead,
        'gpt2.attention.head_count_kv': nHead,
        'gpt2.attention.layer_norm_rms_epsilon': rmsEps,
        'tokenizer.ggml.model': 'gpt2',
        'tokenizer.ggml.tokens': tokens,
        'tokenizer.ggml.bos_token_id': BOS,
        'tokenizer.ggml.eos_token_id': EOS
      };
      return openEditor({ ok: true, kind: 'gguf', u8: u8, tensors: tensors, by: by, meta: meta });
    };
    const toGGUF = (bopt) => {
      const edTmp = buildExportBundle(bopt);
      if (!edTmp || !edTmp.ok) return edTmp;
      if (bopt && bopt.dtype && bopt.dtype !== 'F32') edTmp.requantize(bopt.dtype);
      return edTmp.exportGGUF();
    };
    const toSafetensors = (bopt) => {
      const edTmp = buildExportBundle(bopt);
      if (!edTmp || !edTmp.ok) return edTmp;
      if (bopt && bopt.dtype && bopt.dtype !== 'F32') edTmp.requantize(bopt.dtype);
      return edTmp.exportSafetensors();
    };

    return {
      trainStep: trainStep,
      train: train,
      inspect: inspect,
      generate: generate,
      toGGUF: toGGUF,
      toSafetensors: toSafetensors,
      toEditor: (bopt) => buildExportBundle(bopt),
      vocab: () => chars.slice(),
      paramCount: () => totalParams,
      config: () => ({ nEmbd: nEmbd, nHead: nHead, nLayer: nLayer, blockSize: blockSize, vocabSize: vocabSize })
    };
  };


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJkODNiNDVlMWVmMWVjYTIyZmFmOTc5ZjU5YTA3NzgwNSIsImNvbnRlbnRfc2hhMjU2IjoiNjMyZjIxYmYxZDVhZjI1ZmNjZGJlMGEyZDMyMmY0MWFkMGFkOWRmODk2YzA1ODdjYjQ1ZGJlOTM2ODk3YTZkMCIsImZpbGUiOiJzcmMvZWRpdG9yLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiMGI0ZTdjYTQ4NzNlMjJjMzQxMmU5MmQyY2JiMTdhZDE2YjVjZTY0NTkyNjRiOGM2M2E4ZDc4YjQ3MjJmNmEwMCIsInNpZ25hdHVyZSI6ImM0MjFhOTM2YzY0NTBhYWIwOGNlNTAyZTQzZjBkOWQ0YzEwNWIyZTA3OTc3ODg0ZDE2ZDYwNDI4NDI3NThkMzU2YmQwNDE3MzZlZWMwY2NlNzJkMjliZjUzOTVhMDg1YjMwZGYzN2UwY2NjYTYyNzU2ZmU2YWNiNDE2YzI5NzBmIn0 */
