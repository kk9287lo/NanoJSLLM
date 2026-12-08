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

  /* ---- 二重走査なし・絶対バックアップ・ストリーミング書出し対応モデル編集エンジン ---- */
  const openEditor = (src, edOpt) => {
    edOpt = edOpt || {};
    if (src && typeof src === 'object' && src.streaming) return bad('streaming_unsupported');
    const parsed = (src && typeof src === 'object' && src.ok === true && src.by && src.u8) ? src : parse(src);
    if (!parsed || !parsed.ok) return bad((parsed && parsed.why) || 'parse');
    const origU8 = parsed.u8;
    const origCrc = crc32(origU8);
    const undoBudgetBytes = Math.max(4 * 1024 * 1024, (edOpt.undoBudgetBytes | 0) || (256 * 1024 * 1024));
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
    /* 大語彙対応チャンク出力 LoRA マージ (全体 [V, D] F32 展開を回避し直接圧縮バイトへ書込) */
    const mergeOutputChunked = (tOutSrc, BoW, AoW, rank, sc, V, D, chunkRows) => {
      const hasOut = !!st.by['output.weight'];
      const targetRef = hasOut ? st.by['output.weight'] : st.by['token_embd.weight'];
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
          const ob = (v0 + i) * rank, ow = i * D;
          for (let k = 0; k < rank; k++) {
            const bVal = sc * BoW[ob + k], oa = k * D;
            for (let d = 0; d < D; d++) sub[ow + d] += bVal * AoW[oa + d];
          }
        }
        if (encodeTensorTo(oTy, sub, outRaw, v0 * outRowBytes) < 0) return false;
      }
      if (hasOut) {
        const tOut = st.by['output.weight'];
        tOut.dtype = oTy; tOut.nbytes = outRaw.length; tOut.raw = outRaw; tOut.f32 = null; tOut.run = true; tOut.dirty = true;
      } else {
        const newOut = { name: 'output.weight', dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: outRaw.length, run: true, srcOff: 0, f32: null, raw: outRaw, dirty: true };
        st.tensors.push(newOut);
        st.by['output.weight'] = newOut;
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

    /* 共通 GGUF / Safetensors ヘッダ生成ビルダー (同期・ストリーミング双方で共有し重複を排除) */
    const buildGGUFPlan = () => {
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
          if (v.length > 0 && v.every((x) => typeof x === 'boolean')) {
            return { t: 9, at: 7, b: 12 + v.length, arr: v };
          }
          if (v.length > 0 && v.every((x) => typeof x === 'number')) {
            const allInt = v.every((x) => Number.isInteger(x));
            if (allInt) {
              let minV = Infinity, maxV = -Infinity;
              for (let i = 0; i < v.length; i++) { if (v[i] < minV) minV = v[i]; if (v[i] > maxV) maxV = v[i]; }
              if (minV >= 0 && maxV <= 0xffffffff) return { t: 9, at: 4, b: 12 + v.length * 4, arr: v };
              if (minV >= -0x80000000 && maxV <= 0x7fffffff) return { t: 9, at: 5, b: 12 + v.length * 4, arr: v };
              const at64 = minV >= 0 ? 10 : 11;
              return { t: 9, at: at64, b: 12 + v.length * 8, arr: v };
            }
            return { t: 9, at: 6, b: 12 + v.length * 4, arr: v };
          }
          const items = v.map((s) => utf8BytesOf(String(s)));
          let b = 12; for (const it of items) b += 8 + it.length;
          return { t: 9, at: 8, b: b, items: items };
        }
        if (ArrayBuffer.isView(v)) {
          const at = v instanceof Float64Array ? 12 : v instanceof Float32Array ? 6 : v instanceof Int32Array ? 5 : v instanceof Uint16Array ? 2 : v instanceof Int16Array ? 3 : v instanceof Uint8Array ? 0 : v instanceof Int8Array ? 1 : (typeof BigUint64Array !== 'undefined' && v instanceof BigUint64Array) ? 10 : (typeof BigInt64Array !== 'undefined' && v instanceof BigInt64Array) ? 11 : 4;
          const esz = (at === 10 || at === 11 || at === 12) ? 8 : (at <= 1 ? 1 : at <= 3 ? 2 : 4);
          return { t: 9, at: at, b: 12 + v.length * esz, arr: v };
        }
        if (typeof v === 'bigint') {
          return v >= 0n ? { t: 10, b: 8, v: v } : { t: 11, b: 8, v: v };
        }
        if (typeof v === 'number') {
          if (Number.isInteger(v) && v >= 0 && v <= 0xffffffff) return { t: 4, b: 4, v: v >>> 0 };
          if (Number.isInteger(v) && v >= -0x80000000 && v <= 0x7fffffff) return { t: 5, b: 4, v: v | 0 };
          if (Number.isInteger(v) && v >= 0) return { t: 10, b: 8, v: v };
          if (Number.isInteger(v)) return { t: 11, b: 8, v: v };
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
        const padLen = Math.ceil(t.nbytes / al) * al - t.nbytes;
        tEnc.push({ t: t, nb: nb, tc: PP_NUM[t.dtype], off: dataOff, pad: padLen });
        headLen += 8 + nb.length + 4 + nd * 8 + 4 + 8;
        dataOff += t.nbytes + padLen;
      }
      const base = Math.ceil(headLen / al) * al;
      const hdr = new Uint8Array(base);
      const dv = new DataView(hdr.buffer);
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
        dv.setUint32(p, (v - hi * 4294967296) >>> 0, true);
        dv.setInt32(p + 4, hi | 0, true);
        p += 8;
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
    const buildSafetensorsPlan = () => {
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
        plan.push({ t: t, outTy: outTy, outNb: outNb, off: dataOff, needTrans: needTrans });
        dataOff += outNb;
      }
      const metaBytes = utf8BytesOf(JSON.stringify(header));
      const hdr = new Uint8Array(8 + metaBytes.length);
      const dv = new DataView(hdr.buffer);
      dv.setUint32(0, metaBytes.length >>> 0, true); dv.setUint32(4, 0, true);
      hdr.set(metaBytes, 8);
      return { ok: true, hdr: hdr, plan: plan, base: hdr.length, dataOff: dataOff, totalBytes: hdr.length + dataOff };
    };

    const isSafeKey = (k) => typeof k === 'string' && k.length > 0 && k.length <= LIM.name && k !== '__proto__' && k !== 'constructor' && k !== 'prototype';
    let lastLoRAAdapter = null;
    const ed = {
      ok: true,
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
        const pfx = lPfx + idx + '.';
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
            const nbi = bi > idx ? (bi - 1) : bi;
            if (bi > idx) { t.name = lPfx + nbi + '.' + m[3]; t.dirty = true; }
            if (nbi + 1 > maxL) maxL = nbi + 1;
          }
          st.by[t.name] = t;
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
            accIf(p + 'attn_q.weight', vec);
            accIf(p + 'attn_k.weight', vec);
            accIf(p + 'attn_v.weight', vec);
            accIf(p + 'attn_qkv.weight', vec);
          } else if (kind === 'attn_out') {
            accIf(lPfx + l + '.attn_output.weight', vec);
          } else if (kind === 'ffn_in') {
            const p = lPfx + l + '.';
            accIf(p + 'ffn_gate.weight', vec);
            accIf(p + 'ffn_up.weight', vec);
          } else if (kind === 'ffn_down_in') {
            accIf(lPfx + l + '.ffn_down.weight', vec);
          } else if (kind === 'out_in') {
            if (st.by['output.weight']) accVec('output.weight', vec);
            else if (st.by['token_embd.weight']) accVec('token_embd.weight', vec);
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
        if (!encodeCheck(dtype, [256])) return bad('dtype');
        const only2D = opt.only2D !== false;
        const nameSet = Array.isArray(opt.names) ? new Set(opt.names) : null;
        const imMap = (opt.imatrix && typeof opt.imatrix === 'object') ? (opt.imatrix.imatrix || opt.imatrix) : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        let changed = 0;
        pushUndo();
        for (let ti = 0; ti < st.tensors.length; ti++) {
          if (checkAborted(opt.signal)) { restoreSnap(undoStack.pop()); return bad('aborted'); }
          const t = st.tensors[ti];
          if (nameSet && !nameSet.has(t.name)) continue;
          if (!nameSet && only2D && t.shape.length < 2) continue;
          if (!encodeCheck(dtype, t.shape)) continue;
          const f = getF32(t); if (!f) continue;
          const imp = imMap ? (imMap[t.name] || (imMap instanceof Float32Array ? imMap : null)) : null;
          if (!commitEncoded(t, dtype, f, imp)) continue;
          changed++;
          if (onProgress) onProgress({ done: ti + 1, total: st.tensors.length, name: t.name, changed: changed });
        }
        if (!changed) { undoStack.pop(); return { ok: true, changed: 0 }; }
        return { ok: true, changed: changed, dtype: dtype };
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
        const mode = (opt.mode === 'slerp' || opt.mode === 'ties' || opt.mode === 'dare') ? opt.mode : 'linear';
        const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
        const skip1D = !!opt.skip1D;
        const dareRng = mode === 'dare' ? rng32(opt.seed || 42) : null;
        const onProgress = typeof opt.onProgress === 'function' ? opt.onProgress : null;
        const layerAlphas = opt.layerAlphas || null;
        const getAlphaFor = (tName) => {
          if (!layerAlphas) return alpha;
          const m = LAYER_RE.exec(tName);
          const lIdx = m ? Number(m[2]) : -1;
          if (typeof layerAlphas === 'function') {
            const v = layerAlphas(lIdx, tName);
            return typeof v === 'number' ? Math.max(0, Math.min(1, v)) : alpha;
          }
          if (Array.isArray(layerAlphas) && lIdx >= 0 && lIdx < layerAlphas.length && typeof layerAlphas[lIdx] === 'number') {
            return Math.max(0, Math.min(1, layerAlphas[lIdx]));
          }
          return alpha;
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
          const fbs = [];
          for (let mi = 0; mi < others.length; mi++) {
            const ob = others[mi].by[t.name];
            if (!ob || ob.n !== t.n || !shapeEq(t.shape, ob.shape)) continue;
            const fb = toF32(others[mi], ob);
            if (fb) fbs.push(fb);
          }
          if (!fbs.length) continue;
          const aLoc = getAlphaFor(t.name);
          const out = new Float32Array(t.n);
          const fBase = baseParsed && baseParsed.by[t.name] && baseParsed.by[t.name].n === t.n ? toF32(baseParsed, baseParsed.by[t.name]) : null;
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
          } else if (mode === 'ties') {
            /* Task-Vector TIES: ベースモデル差分 (または直接重み) に対し O(N) Quickselect トリム + 符号多数決 + 選択的平均 (3モデル以上対応) */
            const models = [fa].concat(fbs);
            const nM = models.length;
            const ws = Array.isArray(opt.weights) && opt.weights.length === nM
              ? opt.weights.slice()
              : (nM === 2 ? [1 - aLoc, aLoc] : [1 - aLoc].concat(fbs.map(() => aLoc / fbs.length)));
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
                const v = deltas[m][i];
                if (v !== 0 && Math.abs(v) >= ths[m] && (v > 0 ? 1 : -1) === elected) { num += v * ws[m]; den += ws[m]; }
              }
              let val;
              if (den > 0) val = num / den;
              else {
                let lin = 0, wSum = 0;
                for (let m = 0; m < nM; m++) { lin += deltas[m][i] * ws[m]; wSum += ws[m]; }
                val = wSum > 0 ? (lin / wSum) : 0;
              }
              out[i] = fBase ? (fBase[i] + val) : val;
            }
          } else if (mode === 'dare') {
            /* Task-Vector DARE: ベースモデル差分 (または fa 差分) を確率 (1-density) でドロップし 1/density 再スケール (3モデル以上対応) */
            const invD = 1 / density;
            const nFbs = fbs.length;
            const ws = Array.isArray(opt.weights) && opt.weights.length === nFbs
              ? opt.weights.slice()
              : fbs.map(() => aLoc / nFbs);
            if (fBase) {
              const w0 = 1 - aLoc;
              for (let i = 0; i < t.n; i++) {
                let acc = fBase[i];
                if (dareRng() < density) acc += w0 * (fa[i] - fBase[i]) * invD;
                for (let m = 0; m < nFbs; m++) {
                  if (dareRng() < density) acc += ws[m] * (fbs[m][i] - fBase[i]) * invD;
                }
                out[i] = acc;
              }
            } else {
              for (let i = 0; i < t.n; i++) {
                let acc = fa[i];
                for (let m = 0; m < nFbs; m++) {
                  if (dareRng() < density) acc += ws[m] * (fbs[m][i] - fa[i]) * invD;
                }
                out[i] = acc;
              }
            }
          } else {
            const nFbs = fbs.length;
            const w0 = 1 - aLoc, wm = aLoc / nFbs;
            for (let i = 0; i < t.n; i++) {
              let acc = fa[i] * w0;
              for (let m = 0; m < nFbs; m++) acc += fbs[m][i] * wm;
              out[i] = acc;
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
        const rank = Math.max(1, Math.min(32, opt.rank || 4));
        const alpha = typeof opt.alpha === 'number' ? opt.alpha : rank * 2;
        const scale = alpha / rank;
        const baseLr = typeof opt.lr === 'number' ? opt.lr : 0.02;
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
        const outName = st.by['output.weight'] ? 'output.weight' : 'token_embd.weight';
        const downName = st.by[lPfx + (L - 1) + '.ffn_down.weight'] ? (lPfx + (L - 1) + '.ffn_down.weight') : ('blk.' + (L - 1) + '.ffn_down.weight');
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
        /* DoRA (Weight-Decomposed LoRA): 行毎の大きさベクトル m と ||W_0 + s*B*A|| を同期更新 */
        let Md = null, curDownNorm = null;
        if (useDoRA) {
          Md = mkParam(D, 0);
          curDownNorm = new Float32Array(D);
          for (let d = 0; d < D; d++) {
            let s = 0, ow = d * FF;
            for (let f = 0; f < FF; f++) { const v = wDownF32[ow + f]; s += v * v; }
            const nrm = Math.sqrt(s + 1e-12);
            Md.w[d] = nrm; curDownNorm[d] = nrm;
          }
        }
        const refreshDoRANorm = () => {
          if (!Md) return;
          for (let d = 0; d < D; d++) {
            const ow = d * FF, ob = d * rank;
            let nSq = 0;
            for (let f = 0; f < FF; f++) {
              let v = wDownF32[ow + f];
              for (let k = 0; k < rank; k++) v += scale * Bd.w[ob + k] * Ad.w[k * FF + f];
              nSq += v * v;
            }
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
            for (let i = 0; i < w.length; i++) {
              const gi = g[i] * gScale;
              m[i] = b1 * m[i] + (1 - b1) * gi;
              v[i] = b2 * v[i] + (1 - b2) * gi * gi;
              w[i] -= curLr * ((m[i] / bc1) / (Math.sqrt(v[i] / bc2) + epsA) + (isMag ? 0 : weightDecay * w[i]));
              g[i] = 0;
            }
          }
        };

        const hdBuf = new Float32Array(rank), hoBuf = new Float32Array(rank);
        const xFin = new Float32Array(D), hNorm = new Float32Array(D), downRaw = new Float32Array(D);
        const dHo = new Float32Array(rank), dHNorm = new Float32Array(D), dXFin = new Float32Array(D), dHd = new Float32Array(rank);
        const chunkLg = new Float32Array(Math.min(V, vocabChunk));

        /* 1サンプル順伝播 + オプション逆伝播 (Chunked Online Softmax で巨大語彙も省メモリ動作) */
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
          let sq = 0;
          for (let d = 0; d < D; d++) sq += xFin[d] * xFin[d];
          const invR = 1 / Math.sqrt(sq / D + M.eps);
          for (let d = 0; d < D; d++) hNorm[d] = xFin[d] * invR * M.nf[d];
          for (let k = 0; k < rank; k++) {
            let s = 0, o = k * D;
            for (let d = 0; d < D; d++) s += Ao.w[o + d] * hNorm[d];
            hoBuf[k] = s;
          }
          /* Pass 1: Online log-sum-exp across vocab chunks */
          let globalMax = -Infinity, globalSumExp = 0, tgtLogit = 0;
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
          const logZ = globalMax + Math.log(Math.max(globalSumExp, 1e-30));
          const loss = Math.max(0, -(tgtLogit - logZ));
          if (!doBackward) return loss;

          /* Pass 2: Chunked backward through output projection & LoRA out */
          dHo.fill(0); dHNorm.fill(0);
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
          for (let k = 0; k < rank; k++) {
            const o = k * D, dk = dHo[k];
            for (let d = 0; d < D; d++) {
              Ao.g[o + d] += dk * hNorm[d];
              dHNorm[d] += dk * Ao.w[o + d];
            }
          }
          let dotRx = 0;
          for (let d = 0; d < D; d++) dotRx += dHNorm[d] * M.nf[d] * xFin[d];
          const cR = dotRx * (invR * invR * invR) / D;
          for (let d = 0; d < D; d++) dXFin[d] = dHNorm[d] * M.nf[d] * invR - cR * xFin[d];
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
          rank: rank, alpha: alpha, scale: scale, dora: useDoRA,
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
          epochs: epochs, rank: rank, dora: useDoRA, chunkedCE: useChunkedOut,
          tokens: cached.length, ms: +ms.toFixed(1), adapter: adapter, adapterBytes: adapterBytes
        };
      },
      /* 標準互換アダプタ出力: JSON (既存互換) / PEFT Safetensors / llama.cpp GGUF LoRA */
      exportLoRA: (adapterIn, eopt) => {
        const ad = adapterIn || lastLoRAAdapter;
        if (!ad || ad.format !== 'nanojsllm-lora-v1') return bad('no_adapter');
        eopt = eopt || {};
        const fmt = eopt.format || 'json';
        if (fmt === 'safetensors' || fmt === 'peft') {
          const lay = ad.layer | 0, r = ad.rank | 0, D = ad.D | 0, FF = ad.FF | 0, V = ad.V | 0;
          const entries = [
            { name: 'base_model.model.model.layers.' + lay + '.mlp.down_proj.lora_A.weight', shape: [r, FF], data: Float32Array.from(ad.Ad) },
            { name: 'base_model.model.model.layers.' + lay + '.mlp.down_proj.lora_B.weight', shape: [D, r], data: Float32Array.from(ad.Bd) },
            { name: 'base_model.model.lm_head.lora_A.weight', shape: [r, D], data: Float32Array.from(ad.Ao) },
            { name: 'base_model.model.lm_head.lora_B.weight', shape: [V, r], data: Float32Array.from(ad.Bo) }
          ];
          if (ad.Md) entries.push({ name: 'base_model.model.model.layers.' + lay + '.mlp.down_proj.lora_magnitude_vector', shape: [D], data: Float32Array.from(ad.Md) });
          const hdr = Object.create(null);
          hdr.__metadata__ = {
            format: 'pt',
            lora_rank: String(r),
            lora_alpha: String(ad.alpha),
            lora_name: String(ad.name || 'adapter'),
            nanojsllm_down: String(ad.downName || ('blk.' + lay + '.ffn_down.weight')),
            nanojsllm_layer: String(lay)
          };
          let off = 0;
          for (const e of entries) { const nb = e.data.byteLength; hdr[e.name] = { dtype: 'F32', shape: e.shape, data_offsets: [off, off + nb] }; off += nb; }
          const mb = utf8BytesOf(JSON.stringify(hdr)), base = 8 + mb.length, out = new Uint8Array(base + off);
          const dv = new DataView(out.buffer);
          dv.setUint32(0, mb.length >>> 0, true); dv.setUint32(4, 0, true);
          out.set(mb, 8);
          let cur = base;
          for (const e of entries) { encodeTensorTo('F32', e.data, out, cur); cur += e.data.byteLength; }
          return { ok: true, format: 'safetensors', u8: out, bytes: out.length, name: ad.name, rank: r };
        }
        if (fmt === 'gguf') {
          const lay = ad.layer | 0, r = ad.rank | 0, D = ad.D | 0, FF = ad.FF | 0, V = ad.V | 0;
          const downBase = String(ad.downName || ('blk.' + lay + '.ffn_down.weight'));
          const entries = [
            { name: downBase + '.lora_a', shape: [r, FF], data: Float32Array.from(ad.Ad) },
            { name: downBase + '.lora_b', shape: [D, r], data: Float32Array.from(ad.Bd) },
            { name: 'output.weight.lora_a', shape: [r, D], data: Float32Array.from(ad.Ao) },
            { name: 'output.weight.lora_b', shape: [V, r], data: Float32Array.from(ad.Bo) }
          ];
          if (ad.Md) entries.push({ name: downBase + '.lora_magnitude_vector', shape: [D], data: Float32Array.from(ad.Md) });
          const kvList = [
            ['general.type', 8, 'adapter'],
            ['general.architecture', 8, String(st.meta['general.architecture'] || 'llama')],
            ['general.name', 8, String(ad.name || 'adapter')],
            ['adapter.type', 8, 'lora'],
            ['adapter.lora.alpha', 6, Number(ad.alpha)]
          ];
          const al = 32;
          let headLen = 24;
          const kvB = kvList.map(([k, t, v]) => {
            const kb = utf8BytesOf(k), vb = t === 8 ? utf8BytesOf(v) : null;
            headLen += 8 + kb.length + 4 + (t === 8 ? 8 + vb.length : 4);
            return { kb: kb, t: t, v: v, vb: vb };
          });
          let dataOff = 0;
          const tB = entries.map((e) => {
            const nb = utf8BytesOf(e.name), off = dataOff;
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
            else wF32(kv.v);
          }
          for (const tb of tB) {
            wU64(tb.nb.length); out.set(tb.nb, p); p += tb.nb.length;
            wU32(tb.e.shape.length);
            for (let d = tb.e.shape.length - 1; d >= 0; d--) wU64(tb.e.shape[d]);
            wU32(0); wU64(tb.off);
            encodeTensorTo('F32', tb.e.data, out, base + tb.off);
          }
          return { ok: true, format: 'gguf', u8: out, bytes: out.length, name: ad.name, rank: r };
        }
        const json = JSON.stringify(ad);
        const u8 = utf8BytesOf(json);
        return { ok: true, format: 'json', u8: u8, json: json, bytes: u8.length, name: ad.name, rank: ad.rank };
      },
      /* JSON / PEFT Safetensors / llama.cpp GGUF LoRA 自動判別ロード＆マージ */
      applyLoRA: (adapterSrc, opt) => {
        opt = opt || {};
        let ad = adapterSrc;
        try {
          if (ad instanceof Uint8Array || ad instanceof ArrayBuffer || ArrayBuffer.isView(ad)) {
            const u8 = ad instanceof Uint8Array ? ad : (ad instanceof ArrayBuffer ? new Uint8Array(ad) : new Uint8Array(ad.buffer, ad.byteOffset, ad.byteLength));
            const isGguf = u8.length >= 4 && u8[0] === 0x47 && u8[1] === 0x47 && u8[2] === 0x55 && u8[3] === 0x46;
            const isJson = u8.length > 0 && (u8[0] === 0x7b || u8[0] === 0x20 || u8[0] === 0x0a || u8[0] === 0x0d || u8[0] === 0x09);
            if (isJson) {
              ad = JSON.parse(utf8Soft(u8).s);
            } else {
              /* PEFT Safetensors または GGUF LoRA バイナリを解析 */
              const ap = parse(u8);
              if (!ap || !ap.ok) return bad('adapter_parse');
              const aMeta = ap.meta || {};
              const aAlpha = Number(aMeta['adapter.lora.alpha'] || aMeta.lora_alpha || 0);
              let tAd = null, tBd = null, tAo = null, tBo = null, tMd = null, downName = aMeta.nanojsllm_down || '';
              for (const t of ap.tensors) {
                if (t.name.endsWith('.lora_a') || t.name.includes('lora_A')) {
                  if (t.name.includes('output') || t.name.includes('lm_head')) tAo = t;
                  else { tAd = t; if (!downName && t.name.endsWith('.lora_a')) downName = t.name.slice(0, -7); }
                } else if (t.name.endsWith('.lora_b') || t.name.includes('lora_B')) {
                  if (t.name.includes('output') || t.name.includes('lm_head')) tBo = t;
                  else tBd = t;
                } else if (t.name.includes('lora_magnitude_vector')) {
                  tMd = t;
                }
              }
              if (!tAd || !tBd || !tAo || !tBo) return bad('adapter_tensors');
              if (!downName) {
                const lm = /layers\.(\d+)\./.exec(tAd.name);
                const li = lm ? Number(lm[1]) : Number(aMeta.nanojsllm_layer || 0);
                downName = 'blk.' + li + '.ffn_down.weight';
              }
              const rankP = tAd.shape[0] | 0, FFP = tAd.shape[1] | 0, DP = tBd.shape[0] | 0, VP = tBo.shape[0] | 0;
              const effAlpha = aAlpha > 0 ? aAlpha : rankP * 2;
              ad = {
                format: 'nanojsllm-lora-v1',
                name: String(aMeta['general.name'] || aMeta.lora_name || (isGguf ? 'gguf-lora' : 'peft-lora')),
                rank: rankP, alpha: effAlpha, scale: effAlpha / rankP,
                D: DP, FF: FFP, V: VP, downName: downName,
                Ad: toF32(ap, tAd), Bd: toF32(ap, tBd), Ao: toF32(ap, tAo), Bo: toF32(ap, tBo),
                Md: tMd ? toF32(ap, tMd) : null
              };
            }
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
        if (!wDownF32) return bad('adapter_dtype');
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
          if (ad.Md && ad.Md.length === D && strength !== 0) {
            let nSq = 0, bSq = 0;
            for (let f = 0; f < FF; f++) { const v = mergedDown[ow + f], bv = wDownF32[ow + f]; nSq += v * v; bSq += bv * bv; }
            const baseNorm = Math.sqrt(bSq + 1e-12);
            const effMag = baseNorm + (ad.Md[d] - baseNorm) * strength;
            const ratio = effMag / Math.sqrt(nSq + 1e-12);
            for (let f = 0; f < FF; f++) mergedDown[ow + f] *= ratio;
          }
        }
        const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
        if (!commitEncoded(tDown, dTy, mergedDown) || !mergeOutputChunked(tOutSrc, ad.Bo, ad.Ao, rank, sc, V, D, (opt.vocabChunk | 0) || 4096)) {
          restoreSnap(undoStack.pop());
          return bad('adapter_dtype');
        }
        lastLoRAAdapter = ad;
        return { ok: true, name: ad.name, rank: rank, strength: strength };
      },
      exportGGUF: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const gPlan = buildGGUFPlan();
        if (!gPlan.ok) return gPlan;
        const out = new Uint8Array(gPlan.totalBytes);
        out.set(gPlan.hdr, 0);
        for (const te of gPlan.tEnc) {
          const t = te.t, dst = gPlan.base + te.off;
          if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      },
      exportSafetensors: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const sPlan = buildSafetensorsPlan();
        const out = new Uint8Array(sPlan.totalBytes);
        out.set(sPlan.hdr, 0);
        for (const item of sPlan.plan) {
          const t = item.t, dst = sPlan.base + item.off;
          if (item.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo('F32', f, out, dst); }
          else if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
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
              ctrl.enqueue(getChunk(te));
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
        const sPlan = buildSafetensorsPlan();
        const hdr = sPlan.hdr, plan = sPlan.plan, totalBytes = sPlan.totalBytes;
        const getChunk = (item) => {
          const t = item.t;
          if (item.needTrans) { const f = getF32(t); if (!f) return null; const tmp = new Uint8Array(item.outNb); encodeTensorTo('F32', f, tmp, 0); return tmp; }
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
  const encodeCheck = (ty, shape) => {
    if (!['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0', 'Q5_0', 'Q4_K', 'Q6_K', 'MXFP4'].includes(ty)) return false;
    const inner = shape.length ? shape[shape.length - 1] : 1;
    if (ty === 'Q8_0' || ty === 'Q4_0' || ty === 'Q5_0' || ty === 'MXFP4') return inner % 32 === 0;
    if (ty === 'Q4_K' || ty === 'Q6_K') return inner % 256 === 0;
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


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJiMGVmNWVlMWVmMWE1ZDEyOGRlYmRjZmJlOTlhOWNkMiIsImNvbnRlbnRfc2hhMjU2IjoiMWI3ZGMzNzBkYjI4MWMwNTc4MmM3MDg0NjA1OWQ3OTA3MmJjODhlMWI1ZjNmNDNmMzYyM2Q5ZDRhZWQxYWNhZSIsImZpbGUiOiJzcmMvZWRpdG9yLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiZTIxZmM1ODI3ZjA5NDRjMjQzYzk4YzgwNzUzNmI5YTgzMzlkMjdkZWY1MjA0MTljZjkyZGRkZGU1OWMzNTdiYyIsInNpZ25hdHVyZSI6IjVhNzhkZWI3NzY1NTUyNmM4MjQ1YjU5OTk3ZTYxYTZhNmZhOWY3MmE3MzZiMGUzNmUzMmFlODljYjU0NmI5ZDNlMzY4NmJiYjFkYzc2MWRkM2ZkMTMxNWQ1ZjZmZGU2NmQxNWFmY2Y0NGVlOGY0MDY2MmViZjA1ZmZhNmY4NjA3In0 */
