  /* ---- 二重走査なし・絶対バックアップ付き高度モデル編集エンジン ---- */
  const openEditor = (src) => {
    const parsed = (src && typeof src === 'object' && src.ok === true && src.by && src.u8) ? src : parse(src);
    if (!parsed || !parsed.ok) return bad((parsed && parsed.why) || 'parse');
    const origU8 = parsed.u8;
    const origCrc = crc32(origU8);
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
    const snap = () => ({ kind: st.kind, meta: cloneMeta(st.meta), tensors: st.tensors.map(cloneEntry) });
    const restoreSnap = (sn) => {
      const ts = sn.tensors.map(cloneEntry), by = Object.create(null);
      for (let i = 0; i < ts.length; i++) by[ts[i].name] = ts[i];
      st = { kind: sn.kind, meta: cloneMeta(sn.meta), tensors: ts, by: by };
    };
    const pushUndo = () => { undoStack.push(snap()); if (undoStack.length > 32) undoStack.shift(); redoStack.length = 0; };
    const getF32 = (t) => {
      if (t.f32) return t.f32;
      if (t.raw) return toF32({ u8: t.raw, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: 0, nbytes: t.raw.length, run: !!TY[t.dtype].run } } }, 'x');
      if (t.srcOff >= 0) return toF32({ u8: t._u8 || origU8, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: t.srcOff, nbytes: t.nbytes, run: t.run } } }, 'x');
      return null;
    };
    let TE = null;
    try { if (typeof TextEncoder === 'function') TE = new TextEncoder(); } catch (e) { TE = null; }
    const utf8BytesOf = (s) => TE ? TE.encode(String(s)) : new Uint8Array(u8of(String(s)));

    const isSafeKey = (k) => typeof k === 'string' && k.length > 0 && k.length <= LIM.name && k !== '__proto__' && k !== 'constructor' && k !== 'prototype';
    let lastLoRAAdapter = null;
    const ed = {
      ok: true,
      verifyBackup: () => { const cur = crc32(origU8); return { ok: cur === origCrc, crc32: cur, expected: origCrc, bytes: origU8.length }; },
      backup: () => ({ u8: origU8.slice(), crc32: origCrc, bytes: origU8.length, kind: parsed.kind }),
      restoreBackup: () => { if (crc32(origU8) !== origCrc) return false; pushUndo(); st = makeOrigState(); return true; },
      canUndo: () => undoStack.length > 0,
      canRedo: () => redoStack.length > 0,
      undo: () => { if (!undoStack.length) return false; redoStack.push(snap()); restoreSnap(undoStack.pop()); return true; },
      redo: () => { if (!redoStack.length) return false; undoStack.push(snap()); restoreSnap(redoStack.pop()); return true; },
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
      setMeta: (k, v) => { if (!isSafeKey(k)) return false; pushUndo(); st.meta[k] = v; return true; },
      deleteMeta: (k) => { if (!isSafeKey(k) || !(k in st.meta)) return false; pushUndo(); delete st.meta[k]; return true; },
      renameTensor: (oldName, newName) => {
        if (!isSafeKey(oldName) || !isSafeKey(newName) || oldName === newName || !st.by[oldName] || st.by[newName]) return false;
        pushUndo();
        const t = st.by[oldName]; delete st.by[oldName]; t.name = newName; t.dirty = true; st.by[newName] = t;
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
        const pfx = 'blk.' + idx + '.';
        const rem = st.tensors.filter((t) => !t.name.startsWith(pfx));
        if (rem.length === st.tensors.length) return 0;
        const removed = st.tensors.length - rem.length;
        pushUndo();
        st.tensors = rem; st.by = Object.create(null);
        for (const t of st.tensors) {
          const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
          if (m) {
            const bi = Number(m[1]);
            if (bi > idx) { t.name = 'blk.' + (bi - 1) + '.' + m[2]; t.dirty = true; }
          }
          st.by[t.name] = t;
        }
        if ('llama.block_count' in st.meta) {
          let maxL = 0;
          for (const t of st.tensors) { const m = /^blk\.(\d+)\./.exec(t.name); if (m) maxL = Math.max(maxL, Number(m[1]) + 1); }
          st.meta['llama.block_count'] = maxL;
        }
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
          mags.sort();
          const th = mags[Math.min(out.length - 1, Math.floor((out.length * op.prunePercent) / 100))];
          for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) <= th) out[i] = 0;
        }
        if (typeof op.noise === 'number' && op.noise > 0) {
          const rng = rng32(op.seed || 42), ep = op.noise;
          for (let i = 0; i < out.length; i++) out[i] += (rng() * 2 - 1) * ep;
        }
        const targetTy = op.dtype && encodeCheck(op.dtype, t.shape) ? op.dtype : (TY[t.dtype] && encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32');
        t.dtype = targetTy;
        t.nbytes = bytesOf(targetTy, t.shape, t.n);
        t.f32 = out; t.raw = null; t.run = true; t.dirty = true;
        return { ok: true, name: name, dtype: t.dtype, nbytes: t.nbytes };
      },
      requantize: (dtype, opt) => {
        opt = opt || {};
        if (!['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0'].includes(dtype)) return bad('dtype');
        const only2D = opt.only2D !== false;
        const nameSet = Array.isArray(opt.names) ? new Set(opt.names) : null;
        let changed = 0;
        pushUndo();
        for (const t of st.tensors) {
          if (nameSet && !nameSet.has(t.name)) continue;
          if (!nameSet && only2D && t.shape.length < 2) continue;
          if (!encodeCheck(dtype, t.shape)) continue;
          const f = getF32(t); if (!f) continue;
          const nb = bytesOf(dtype, t.shape, t.n);
          if (nb < 0) continue;
          t.dtype = dtype; t.nbytes = nb; t.f32 = Float32Array.from(f); t.raw = null; t.run = true; t.dirty = true;
          changed++;
        }
        if (!changed) { undoStack.pop(); return { ok: true, changed: 0 }; }
        return { ok: true, changed: changed };
      },
      mergeWith: (otherSrc, opt) => {
        opt = opt || {};
        const other = (otherSrc && otherSrc.ok && otherSrc.by && otherSrc.u8) ? otherSrc : parse(otherSrc);
        if (!other || !other.ok) return bad('other');
        const alpha = typeof opt.alpha === 'number' ? Math.max(0, Math.min(1, opt.alpha)) : 0.5;
        const mode = (opt.mode === 'slerp' || opt.mode === 'ties' || opt.mode === 'dare') ? opt.mode : 'linear';
        const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
        const skip1D = !!opt.skip1D;
        const dareRng = mode === 'dare' ? rng32(opt.seed || 42) : null;
        pushUndo();
        let merged = 0;
        const shapeEq = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
        for (const t of st.tensors) {
          if (skip1D && t.shape.length < 2) continue;
          const ob = other.by[t.name];
          if (!ob || ob.n !== t.n || !shapeEq(t.shape, ob.shape)) continue;
          const fa = getF32(t), fb = toF32(other, ob);
          if (!fa || !fb) continue;
          const out = new Float32Array(t.n);
          if (mode === 'slerp') {
            let na = 0, nb = 0, dot = 0;
            for (let i = 0; i < t.n; i++) { na += fa[i] * fa[i]; nb += fb[i] * fb[i]; dot += fa[i] * fb[i]; }
            na = Math.sqrt(na); nb = Math.sqrt(nb);
            if (na > 1e-12 && nb > 1e-12) {
              let cosT = Math.max(-1, Math.min(1, dot / (na * nb)));
              if (cosT > 0.9995) {
                for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
              } else {
                const theta = Math.acos(cosT), sinT = Math.sin(theta);
                const w0 = Math.sin((1 - alpha) * theta) / sinT, w1 = Math.sin(alpha * theta) / sinT;
                const mag = na * (1 - alpha) + nb * alpha;
                for (let i = 0; i < t.n; i++) out[i] = (fa[i] / na * w0 + fb[i] / nb * w1) * mag;
              }
            } else {
              for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
            }
          } else if (mode === 'ties') {
            /* TIES-Merging: Trim bottom (1-density) magnitudes, Elect weighted sign, Disjoint merge */
            const magsA = new Float32Array(t.n), magsB = new Float32Array(t.n);
            for (let i = 0; i < t.n; i++) { magsA[i] = Math.abs(fa[i]); magsB[i] = Math.abs(fb[i]); }
            magsA.sort(); magsB.sort();
            const cutIdx = Math.min(t.n - 1, Math.floor(t.n * (1 - density)));
            const thA = density < 1 ? magsA[cutIdx] : 0, thB = density < 1 ? magsB[cutIdx] : 0;
            const wA = 1 - alpha, wB = alpha;
            for (let i = 0; i < t.n; i++) {
              const va = Math.abs(fa[i]) >= thA ? fa[i] : 0;
              const vb = Math.abs(fb[i]) >= thB ? fb[i] : 0;
              const elected = va * wA + vb * wB >= 0 ? 1 : -1;
              let num = 0, den = 0;
              if (va !== 0 && (va > 0 ? 1 : -1) === elected) { num += va * wA; den += wA; }
              if (vb !== 0 && (vb > 0 ? 1 : -1) === elected) { num += vb * wB; den += wB; }
              out[i] = den > 0 ? num / den : (fa[i] * wA + fb[i] * wB);
            }
          } else if (mode === 'dare') {
            /* DARE: Drop (1-density) of delta (fb - fa) randomly, rescale surviving deltas by 1/density */
            const invD = 1 / density;
            for (let i = 0; i < t.n; i++) {
              const delta = fb[i] - fa[i];
              out[i] = dareRng() < density ? (fa[i] + alpha * delta * invD) : fa[i];
            }
          } else {
            for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
          }
          const targetTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          t.dtype = targetTy; t.nbytes = bytesOf(targetTy, t.shape, t.n);
          t.f32 = out; t.raw = null; t.run = true; t.dirty = true;
          merged++;
        }
        if (!merged) undoStack.pop();
        return { ok: true, merged: merged, mode: mode, alpha: alpha, density: density };
      },
      appendLayersFrom: (otherSrc, layerIndices) => {
        const other = (otherSrc && otherSrc.ok && otherSrc.by && otherSrc.u8) ? otherSrc : parse(otherSrc);
        if (!other || !other.ok) return bad('other');
        const idxs = Array.isArray(layerIndices) && layerIndices.length ? layerIndices : [0];
        let curL = 0;
        for (const t of st.tensors) { const m = /^blk\.(\d+)\./.exec(t.name); if (m) curL = Math.max(curL, Number(m[1]) + 1); }
        pushUndo();
        let addedLayers = 0;
        for (const srcIdx of idxs) {
          const pfx = 'blk.' + srcIdx + '.';
          const srcTensors = other.tensors.filter((t) => t.name.startsWith(pfx));
          if (!srcTensors.length) continue;
          const dstIdx = curL + addedLayers;
          for (const ot of srcTensors) {
            const dstName = 'blk.' + dstIdx + '.' + ot.name.slice(pfx.length);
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
        if ('llama.block_count' in st.meta) st.meta['llama.block_count'] = totalL;
        return { ok: true, addedLayers: addedLayers, totalLayers: totalL };
      },
      finetuneLoRA: async (pairs, opt) => {
        opt = opt || {};
        if (!Array.isArray(pairs) || !pairs.length) return bad('pairs');
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const curExp = ed.exportGGUF();
        if (!curExp.ok) return curExp;
        const curP = parse(curExp.u8);
        const M = curP.ok ? load(curP) : curP;
        if (!M || !M.ok) return bad((M && M.why) || 'load');

        const D = M.D, FF = M.FF, V = M.V, L = M.L, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
        const rank = Math.max(1, Math.min(32, opt.rank || 4));
        const alpha = typeof opt.alpha === 'number' ? opt.alpha : rank * 2;
        const scale = alpha / rank;
        const lr = typeof opt.lr === 'number' ? opt.lr : 0.02;
        const weightDecay = typeof opt.weightDecay === 'number' ? opt.weightDecay : 0.01;
        const epochs = Math.max(1, Math.min(200, opt.epochs || 35));
        const onStep = typeof opt.onStep === 'function' ? opt.onStep : null;
        const allPairs = Array.isArray(opt.replayPairs) && opt.replayPairs.length ? pairs.concat(opt.replayPairs) : pairs;

        /* Step A: Cache frozen prefix activations right before blk[L-1].ffn_down */
        const cached = [];
        const eosId = (M.tok.sp && M.tok.sp.EOS !== undefined) ? M.tok.sp.EOS : 2;
        for (const item of allPairs) {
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
          for (let pos = 0; pos < seq.length - 1; pos++) {
            const id = seq[pos];
            rowOf(M.E, id, S.x);
            for (let l = 0; l < L; l++) {
              const B = M.blk[l];
              rms(S.x, B.n1, M.eps, S.h);
              mv(B.q, S.h, S.q); mv(B.k, S.h, S.k); mv(B.v, S.h, S.v);
              if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
              if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
              if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
              ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
              kvWrite(S, l, pos, kvD);
              kvAttn(S, l, pos, M, kvD, hd, gqa);
              mv(B.o, S.a, S.t);
              if (B.ob) for (let i = 0; i < D; i++) S.x[i] += S.t[i] + B.ob[i];
              else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
              rms(S.x, B.n2, M.eps, S.h);
              mv(B.g, S.h, S.g); mv(B.u, S.h, S.u);
              for (let i = 0; i < FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
              mv(B.d, S.g, S.t);
              if (l === L - 1 && pos >= startTargetPos) {
                cached.push({
                  xPre: Float32Array.from(S.x),
                  ffIn: Float32Array.from(S.g),
                  baseDown: Float32Array.from(S.t),
                  target: seq[pos + 1]
                });
              }
              for (let i = 0; i < D; i++) S.x[i] += S.t[i];
            }
            S.pos = pos + 1;
          }
          zeroizeSession(S);
        }
        if (!cached.length) return bad('notokens');

        /* Materialize base output matrix [V, D] as Float32 for fast forward & exact backward */
        const outName = st.by['output.weight'] ? 'output.weight' : 'token_embd.weight';
        const downName = 'blk.' + (L - 1) + '.ffn_down.weight';
        const wOutF32 = getF32(st.by[outName]);
        const wDownF32 = getF32(st.by[downName]);
        if (!wOutF32 || !wDownF32) return bad('weights');

        /* Step B: Initialize LoRA A (Kaiming-like) & B (zeros) + Adam state */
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
        const params = [Ad, Bd, Ao, Bo];
        const adamStep = (stepNum) => {
          const b1 = 0.9, b2 = 0.999, epsA = 1e-8;
          const bc1 = 1 - Math.pow(b1, stepNum), bc2 = 1 - Math.pow(b2, stepNum);
          for (const P of params) {
            const w = P.w, g = P.g, m = P.m, v = P.v;
            for (let i = 0; i < w.length; i++) {
              const gi = g[i];
              m[i] = b1 * m[i] + (1 - b1) * gi;
              v[i] = b2 * v[i] + (1 - b2) * gi * gi;
              w[i] -= lr * ((m[i] / bc1) / (Math.sqrt(v[i] / bc2) + epsA) + weightDecay * w[i]);
              g[i] = 0;
            }
          }
        };

        const hdBuf = new Float32Array(rank), hoBuf = new Float32Array(rank);
        const xFin = new Float32Array(D), hNorm = new Float32Array(D);
        const lg = new Float32Array(V), probs = new Float32Array(V);
        const dHo = new Float32Array(rank), dHNorm = new Float32Array(D), dXFin = new Float32Array(D), dHd = new Float32Array(rank);
        const invTok = 1 / cached.length;
        let initialLoss = 0, finalLoss = 0;

        for (let ep = 1; ep <= epochs; ep++) {
          let totalLoss = 0;
          for (let si = 0; si < cached.length; si++) {
            const ex = cached[si], xPre = ex.xPre, ffIn = ex.ffIn, baseDown = ex.baseDown, target = ex.target;
            /* Forward: LoRA down */
            for (let k = 0; k < rank; k++) {
              let s = 0, o = k * FF;
              for (let f = 0; f < FF; f++) s += Ad.w[o + f] * ffIn[f];
              hdBuf[k] = s;
            }
            for (let d = 0; d < D; d++) {
              let dx = 0, o = d * rank;
              for (let k = 0; k < rank; k++) dx += Bd.w[o + k] * hdBuf[k];
              xFin[d] = xPre[d] + baseDown[d] + scale * dx;
            }
            /* RMSNorm */
            let sq = 0;
            for (let d = 0; d < D; d++) sq += xFin[d] * xFin[d];
            const invR = 1 / Math.sqrt(sq / D + M.eps);
            for (let d = 0; d < D; d++) hNorm[d] = xFin[d] * invR * M.nf[d];
            /* Output projection + LoRA out */
            for (let k = 0; k < rank; k++) {
              let s = 0, o = k * D;
              for (let d = 0; d < D; d++) s += Ao.w[o + d] * hNorm[d];
              hoBuf[k] = s;
            }
            let mx = -Infinity;
            for (let v = 0; v < V; v++) {
              let acc = 0, ow = v * D, ob = v * rank;
              for (let d = 0; d < D; d++) acc += wOutF32[ow + d] * hNorm[d];
              let dl = 0;
              for (let k = 0; k < rank; k++) dl += Bo.w[ob + k] * hoBuf[k];
              const val = acc + scale * dl;
              lg[v] = val;
              if (val > mx) mx = val;
            }
            let z = 0;
            for (let v = 0; v < V; v++) { const e = Math.exp(lg[v] - mx); probs[v] = e; z += e; }
            const invZ = 1 / z;
            const pTgt = Math.max(1e-12, probs[target] * invZ);
            totalLoss += -Math.log(pTgt);

            /* Backward: dLogits = (probs - one_hot) / N */
            dHo.fill(0); dHNorm.fill(0);
            for (let v = 0; v < V; v++) {
              const gLg = (probs[v] * invZ - (v === target ? 1 : 0)) * invTok;
              const ob = v * rank, ow = v * D;
              for (let k = 0; k < rank; k++) {
                Bo.g[ob + k] += scale * gLg * hoBuf[k];
                dHo[k] += scale * gLg * Bo.w[ob + k];
              }
              if (Math.abs(gLg) > 1e-7) {
                for (let d = 0; d < D; d++) dHNorm[d] += gLg * wOutF32[ow + d];
              }
            }
            for (let k = 0; k < rank; k++) {
              const o = k * D, dk = dHo[k];
              for (let d = 0; d < D; d++) {
                Ao.g[o + d] += dk * hNorm[d];
                dHNorm[d] += dk * Ao.w[o + d];
              }
            }
            /* Backward through RMSNorm */
            let dotRx = 0;
            for (let d = 0; d < D; d++) dotRx += dHNorm[d] * M.nf[d] * xFin[d];
            const cR = dotRx * (invR * invR * invR) / D;
            for (let d = 0; d < D; d++) dXFin[d] = dHNorm[d] * M.nf[d] * invR - cR * xFin[d];
            /* Backward through LoRA down */
            dHd.fill(0);
            for (let d = 0; d < D; d++) {
              const ob = d * rank, gd = scale * dXFin[d];
              for (let k = 0; k < rank; k++) {
                Bd.g[ob + k] += gd * hdBuf[k];
                dHd[k] += gd * Bd.w[ob + k];
              }
            }
            for (let k = 0; k < rank; k++) {
              const o = k * FF, dk = dHd[k];
              for (let f = 0; f < FF; f++) Ad.g[o + f] += dk * ffIn[f];
            }
          }
          const avgLoss = totalLoss * invTok;
          if (ep === 1) initialLoss = avgLoss;
          finalLoss = avgLoss;
          adamStep(ep);
          if (onStep) onStep({ epoch: ep, epochs: epochs, loss: avgLoss, ms: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0 });
          if (ep % 3 === 0) await new Promise((r) => deferTick(r));
        }

        const adapter = {
          format: 'nanojsllm-lora-v1',
          name: String(opt.name || 'adapter'),
          baseModel: String(st.meta['general.name'] || st.meta.name || ''),
          rank: rank, alpha: alpha, scale: scale,
          layer: L - 1, D: D, FF: FF, V: V,
          downName: downName,
          Ad: Array.from(Ad.w), Bd: Array.from(Bd.w),
          Ao: Array.from(Ao.w), Bo: Array.from(Bo.w)
        };
        lastLoRAAdapter = adapter;

        /* Step C: Merge LoRA deltas back into editor tensors (with full Undo support) */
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
          }
          const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
          tDown.dtype = dTy; tDown.nbytes = bytesOf(dTy, tDown.shape, tDown.n);
          tDown.f32 = mergedDown; tDown.raw = null; tDown.run = true; tDown.dirty = true;

          const mergedOut = Float32Array.from(wOutF32);
          for (let v = 0; v < V; v++) {
            const ob = v * rank, ow = v * D;
            for (let k = 0; k < rank; k++) {
              const bVal = scale * Bo.w[ob + k], oa = k * D;
              for (let d = 0; d < D; d++) mergedOut[ow + d] += bVal * Ao.w[oa + d];
            }
          }
          if (st.by['output.weight']) {
            const tOut = st.by['output.weight'];
            const oTy = encodeCheck(tOut.dtype, tOut.shape) ? tOut.dtype : 'F32';
            tOut.dtype = oTy; tOut.nbytes = bytesOf(oTy, tOut.shape, tOut.n);
            tOut.f32 = mergedOut; tOut.raw = null; tOut.run = true; tOut.dirty = true;
          } else {
            const tEmb = st.by['token_embd.weight'];
            const oTy = encodeCheck(tEmb.dtype, [V, D]) ? tEmb.dtype : 'F32';
            const newOut = { name: 'output.weight', dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: bytesOf(oTy, [V, D], V * D), run: true, srcOff: 0, f32: mergedOut, raw: null, dirty: true };
            st.tensors.push(newOut);
            st.by['output.weight'] = newOut;
          }
        }

        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        const adapterBytes = (Ad.w.length + Bd.w.length + Ao.w.length + Bo.w.length) * 4;
        return { ok: true, initialLoss: +initialLoss.toFixed(4), finalLoss: +finalLoss.toFixed(4), epochs: epochs, rank: rank, tokens: cached.length, ms: +ms.toFixed(1), adapter: adapter, adapterBytes: adapterBytes };
      },
      exportLoRA: (adapterIn) => {
        const ad = adapterIn || lastLoRAAdapter;
        if (!ad || ad.format !== 'nanojsllm-lora-v1') return bad('no_adapter');
        const json = JSON.stringify(ad);
        const u8 = utf8BytesOf(json);
        return { ok: true, u8: u8, json: json, bytes: u8.length, name: ad.name, rank: ad.rank };
      },
      applyLoRA: (adapterSrc, opt) => {
        opt = opt || {};
        let ad = adapterSrc;
        try {
          if (ad instanceof Uint8Array || ad instanceof ArrayBuffer || ArrayBuffer.isView(ad)) {
            const u8 = ad instanceof Uint8Array ? ad : (ad instanceof ArrayBuffer ? new Uint8Array(ad) : new Uint8Array(ad.buffer, ad.byteOffset, ad.byteLength));
            ad = JSON.parse(utf8Soft(u8).s);
          } else if (typeof ad === 'string') {
            ad = JSON.parse(ad);
          }
        } catch (e) { return bad('adapter_json'); }
        if (!ad || ad.format !== 'nanojsllm-lora-v1') return bad('adapter_format');
        const tDown = st.by[ad.downName];
        if (!tDown || tDown.shape[0] !== ad.D || tDown.shape[1] !== ad.FF) return bad('adapter_shape_down');
        const wDownF32 = getF32(tDown);
        const tOutSrc = st.by['output.weight'] || st.by['token_embd.weight'];
        if (!tOutSrc || tOutSrc.shape[0] !== ad.V || tOutSrc.shape[1] !== ad.D) return bad('adapter_shape_out');
        const wOutF32 = getF32(tOutSrc);
        if (!wDownF32 || !wOutF32) return bad('adapter_dtype');
        const strength = typeof opt.strength === 'number' ? opt.strength : 1.0;
        const sc = (ad.scale || (ad.alpha / ad.rank)) * strength;
        const rank = ad.rank | 0, D = ad.D | 0, FF = ad.FF | 0, V = ad.V | 0;
        pushUndo();
        const mergedDown = Float32Array.from(wDownF32);
        for (let d = 0; d < D; d++) {
          const ob = d * rank, ow = d * FF;
          for (let k = 0; k < rank; k++) {
            const bVal = sc * ad.Bd[ob + k], oa = k * FF;
            for (let f = 0; f < FF; f++) mergedDown[ow + f] += bVal * ad.Ad[oa + f];
          }
        }
        const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
        tDown.dtype = dTy; tDown.nbytes = bytesOf(dTy, tDown.shape, tDown.n);
        tDown.f32 = mergedDown; tDown.raw = null; tDown.run = true; tDown.dirty = true;

        const mergedOut = Float32Array.from(wOutF32);
        for (let v = 0; v < V; v++) {
          const ob = v * rank, ow = v * D;
          for (let k = 0; k < rank; k++) {
            const bVal = sc * ad.Bo[ob + k], oa = k * D;
            for (let d = 0; d < D; d++) mergedOut[ow + d] += bVal * ad.Ao[oa + d];
          }
        }
        if (st.by['output.weight']) {
          const tOut = st.by['output.weight'];
          const oTy = encodeCheck(tOut.dtype, tOut.shape) ? tOut.dtype : 'F32';
          tOut.dtype = oTy; tOut.nbytes = bytesOf(oTy, tOut.shape, tOut.n);
          tOut.f32 = mergedOut; tOut.raw = null; tOut.run = true; tOut.dirty = true;
        } else {
          const tEmb = st.by['token_embd.weight'];
          const oTy = encodeCheck(tEmb.dtype, [V, D]) ? tEmb.dtype : 'F32';
          const newOut = { name: 'output.weight', dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: bytesOf(oTy, [V, D], V * D), run: true, srcOff: 0, f32: mergedOut, raw: null, dirty: true };
          st.tensors.push(newOut);
          st.by['output.weight'] = newOut;
        }
        lastLoRAAdapter = ad;
        return { ok: true, name: ad.name, rank: rank, strength: strength };
      },
      exportGGUF: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const al = 32;
        const md = cloneMeta(st.meta);
        if (st.kind === 'safepensor') {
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
            const flat = new Uint32Array(merges.length * 2);
            for (let i = 0; i < merges.length; i++) { flat[i * 2] = merges[i][0] >>> 0; flat[i * 2 + 1] = merges[i][1] >>> 0; }
            md['tokenizer.ggml.merges'] = flat;
          }
          delete md.arch; delete md.merges; delete md.name;
        }
        md['general.alignment'] = al;
        if (!('general.maker' in md)) md['general.maker'] = 'NanoJSLLM (kk9287lo / Phoenix_APT)';
        const kvEnc = [];
        let headLen = 24;
        const encKvVal = (v) => {
          if (typeof v === 'boolean') return { t: 7, b: 1, v: v };
          if (typeof v === 'string') { const sb = utf8BytesOf(v); return { t: 8, b: 8 + sb.length, sb: sb }; }
          if (Array.isArray(v)) {
            const items = v.map((s) => utf8BytesOf(s));
            let b = 12; for (const it of items) b += 8 + it.length;
            return { t: 9, at: 8, b: b, items: items };
          }
          if (ArrayBuffer.isView(v)) {
            const at = v instanceof Float32Array ? 6 : v instanceof Int32Array ? 5 : v instanceof Uint16Array ? 2 : v instanceof Int16Array ? 3 : v instanceof Uint8Array ? 0 : v instanceof Int8Array ? 1 : 4;
            const esz = at <= 1 ? 1 : at <= 3 ? 2 : 4;
            return { t: 9, at: at, b: 12 + v.length * esz, arr: v };
          }
          if (typeof v === 'number') {
            if (Number.isInteger(v) && v >= 0 && v <= 0xffffffff) return { t: 4, b: 4, v: v >>> 0 };
            if (Number.isInteger(v) && v >= -0x80000000 && v <= 0x7fffffff) return { t: 5, b: 4, v: v | 0 };
            return { t: 6, b: 4, v: v };
          }
          const sb = utf8BytesOf(String(v));
          return { t: 8, b: 8 + sb.length, sb: sb };
        };
        for (const k of Object.keys(md)) {
          const kb = utf8BytesOf(k), ev = encKvVal(md[k]);
          kvEnc.push({ kb: kb, ev: ev });
          headLen += 8 + kb.length + 4 + ev.b;
        }
        const tEnc = [];
        let dataOff = 0;
        for (const t of st.tensors) {
          if (!(t.dtype in PP_NUM)) return bad('dtype:' + t.dtype);
          const nb = utf8BytesOf(t.name), nd = t.shape.length;
          tEnc.push({ t: t, nb: nb, tc: PP_NUM[t.dtype], off: dataOff });
          headLen += 8 + nb.length + 4 + nd * 8 + 4 + 8;
          dataOff += Math.ceil(t.nbytes / al) * al;
        }
        const base = Math.ceil(headLen / al) * al;
        const out = new Uint8Array(base + dataOff);
        const dv = new DataView(out.buffer);
        let p = 0;
        const wU32 = (v) => { dv.setUint32(p, v >>> 0, true); p += 4; };
        const wI32 = (v) => { dv.setInt32(p, v | 0, true); p += 4; };
        const wF32 = (v) => { dv.setFloat32(p, v, true); p += 4; };
        const wU64 = (v) => { dv.setUint32(p, v >>> 0, true); dv.setUint32(p + 4, Math.floor(v / 4294967296) >>> 0, true); p += 8; };
        const wBytes = (b) => { out.set(b, p); p += b.length; };
        out[0] = 0x47; out[1] = 0x47; out[2] = 0x55; out[3] = 0x46; p = 4;
        wU32(3); wU64(tEnc.length); wU64(kvEnc.length);
        for (const kv of kvEnc) {
          wU64(kv.kb.length); wBytes(kv.kb); wU32(kv.ev.t);
          const ev = kv.ev;
          if (ev.t === 7) out[p++] = ev.v ? 1 : 0;
          else if (ev.t === 8) { wU64(ev.sb.length); wBytes(ev.sb); }
          else if (ev.t === 4) wU32(ev.v);
          else if (ev.t === 5) wI32(ev.v);
          else if (ev.t === 6) wF32(ev.v);
          else if (ev.t === 9 && ev.at === 8) {
            wU32(8); wU64(ev.items.length);
            for (const it of ev.items) { wU64(it.length); wBytes(it); }
          } else if (ev.t === 9) {
            wU32(ev.at); wU64(ev.arr.length);
            if (LE && ArrayBuffer.isView(ev.arr)) {
              const rawArr = new Uint8Array(ev.arr.buffer, ev.arr.byteOffset, ev.arr.byteLength);
              wBytes(rawArr);
            } else {
              for (let i = 0; i < ev.arr.length; i++) {
                if (ev.at === 0 || ev.at === 1) out[p++] = ev.arr[i] & 0xff;
                else if (ev.at === 2 || ev.at === 3) { dv.setUint16(p, ev.arr[i] & 0xffff, true); p += 2; }
                else if (ev.at === 5) wI32(ev.arr[i]);
                else if (ev.at === 6) wF32(ev.arr[i]);
                else wU32(ev.arr[i]);
              }
            }
          }
        }
        for (const te of tEnc) {
          const t = te.t;
          wU64(te.nb.length); wBytes(te.nb);
          wU32(t.shape.length);
          for (let d = t.shape.length - 1; d >= 0; d--) wU64(t.shape[d]);
          wU32(te.tc); wU64(te.off);
          const dst = base + te.off;
          if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      },
      exportSafetensors: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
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
          if (!ST_TY[t.dtype]) { outTy = 'F32'; outNb = t.n * 4; needTrans = true; }
          header[t.name] = { dtype: outTy, shape: t.shape.slice(), data_offsets: [dataOff, dataOff + outNb] };
          plan.push({ t: t, outTy: outTy, off: dataOff, needTrans: needTrans });
          dataOff += outNb;
        }
        const metaBytes = utf8BytesOf(JSON.stringify(header));
        const base = 8 + metaBytes.length;
        const out = new Uint8Array(base + dataOff);
        const dv = new DataView(out.buffer);
        dv.setUint32(0, metaBytes.length >>> 0, true); dv.setUint32(4, 0, true);
        out.set(metaBytes, 8);
        for (const item of plan) {
          const t = item.t, dst = base + item.off;
          if (item.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo('F32', f, out, dst); }
          else if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      }
    };
    return ed;
  };
  const encodeCheck = (ty, shape) => {
    if (!['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0'].includes(ty)) return false;
    if (ty === 'Q8_0' || ty === 'Q4_0') { const inner = shape.length ? shape[shape.length - 1] : 1; return inner % 32 === 0; }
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
  }
  const _defaultTape = new _WengertTape(256);

  class Value {
    constructor(data, _tape, _id) {
      if (_tape && _id !== undefined) {
        this._tape = _tape;
        this._id = _id;
      } else {
        this._tape = _defaultTape;
        this._id = _defaultTape.push(Number(data), _OP_LEAF, -1, -1, 0);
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
        const fOff = pos * ffnDim;
        for (let i = 0; i < ffnDim; i++) { const z = lb.ffPre[fOff + i]; lb.ffAct[fOff + i] = z / (1 + Math.exp(-z)); } /* SiLU */
        matFwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxTmp, 0);
        for (let i = 0; i < nEmbd; i++) lb.xRes1[pOff + i] += dxTmp[i];
        /* xRes1 をそのまま次層の入力として保持するため、xN2 の直前に保存済み残差は次層の xIn へ渡す */
        curBuf = lb.xRes1;
      }
      matFwd(offLm, vocabSize, nEmbd, curBuf, pOff, logitsAll, pos * vocabSize);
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
      /* 解析的逆伝播: LM head -> 各層 (FFN -> Attention -> RMSNorm) -> 埋め込み */
      const lastBuf = nLayer > 0 ? layersBuf[nLayer - 1].xRes1 : xN0;
      for (let pos = 0; pos < n; pos++) {
        const tgt = docBuf[pos + 1], lOff = pos * vocabSize;
        for (let i = 0; i < vocabSize; i++) dLog[i] = (probsAll[lOff + i] - (i === tgt ? 1 : 0)) * invN;
        matBwd(offLm, vocabSize, nEmbd, lastBuf, pos * nEmbd, dLog, 0, dxCur, pos * nEmbd);
      }
      for (let l = nLayer - 1; l >= 0; l--) {
        const lo = layerOffs[l], lb = layersBuf[l];
        lb.dq.fill(0, 0, n * nEmbd); lb.dk.fill(0, 0, n * nEmbd); lb.dv.fill(0, 0, n * nEmbd);
        for (let pos = 0; pos < n; pos++) {
          const pOff = pos * nEmbd, fOff = pos * ffnDim;
          /* FFN residual + fc2 -> SiLU -> fc1 -> rmsNorm2 */
          dFf.fill(0);
          matBwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxCur, pOff, dFf, 0);
          for (let i = 0; i < ffnDim; i++) {
            const z = lb.ffPre[fOff + i], sig = 1 / (1 + Math.exp(-z));
            dFf[i] *= sig * (1 + z * (1 - sig));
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

    return {
      trainStep: trainStep,
      train: train,
      inspect: inspect,
      generate: generate,
      vocab: () => chars.slice(),
      paramCount: () => totalParams,
      config: () => ({ nEmbd: nEmbd, nHead: nHead, nLayer: nLayer, blockSize: blockSize, vocabSize: vocabSize })
    };
  };


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiI4OWE2ZDc5YTI0Y2FhNjQ5OGI3NmU3MDMzMjExMmIzYyIsImNvbnRlbnRfc2hhMjU2IjoiNTY2YzYyZWVjMmRhODEwNTkyNTRjOWU0MzcwMjdhMzgyYWE2MGE3NjQxOTJlNTllNTQwMWQzZGQ1OTUyZWRhZiIsImZpbGUiOiJzcmMvZWRpdG9yLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiYTIwNmU2Y2YwMTkyMzg1YzcxYjIyMTc5MzZiN2E0NTE4ZTdmOTYxZTI0YTJjMzg3YzViZTMzODM5YjQ5NTk5YSIsInNpZ25hdHVyZSI6ImIyYTRkMzRjNzA2OWY4MDBjMjZhZjkwMGE5NGNhNjg0ZDI2YjgxZjkwYjI2MWExNjRhZGRiOTRlOWZlYjc0OGMxOTQ4NDZiMDJiODY1MjIyOWZkMWJmZjA2MjMyNWQ0ZjZhODY5YmJhMzI4ZjI5NjMzYzZlY2ZkYjE0MTZkNDBiIn0 */
