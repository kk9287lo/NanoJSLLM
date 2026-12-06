  /* ---- 何の ファイルか(中身を 開く 前に 頭の 数バイトだけ 見る) ---- */
  const sniff = (u8) => {
    if (!u8 || u8.length < 4) return 'unknown';
    const a = u8[0], b = u8[1], c = u8[2], d = u8[3];
    if (a === 0x47 && b === 0x47 && c === 0x55 && d === 0x46) return 'gguf';            /* "GGUF" */
    if (a === 0x50 && b === 0x50 && c === 0x55 && d === 0x46) return 'ppuf';            /* "PPUF" (互換) */
    if (a === 0x50 && b === 0x4b && (c === 3 || c === 5 || c === 7)) return 'code';     /* zip(.pt など=中に pickle) */
    if (a === 0x80 && b >= 1 && b <= 5) return 'code';                                   /* pickle */
    if (u8.length >= 9 && u8[4] === 0 && u8[5] === 0 && u8[6] === 0 && u8[7] === 0 && u8[8] === 0x7b) return 'safepensor';   /* 長さ(u64)の 後に「{」 */
    return 'unknown';
  };

  /* ---- 形の 確かめ(次元・個数・塊の 割り切れ) ---- */
  const elemsOf = (shape, lim) => {
    const L = lim || LIM;
    let n = 1;
    for (let i = 0; i < shape.length; i++) { const v = shape[i]; if (!isInt(v) || v < 0 || v > L.dim) return -1; n *= v; if (n > L.elems) return -1; }
    return n;
  };
  /* 0 個の 次元が あれば 0。塊の 型は いちばん 内の 次元が 塊の 倍数 */
  const bytesOf = (ty, shape, n) => {
    const T = TY[ty]; if (!T) return -1;
    if (T.blk) { const inner = shape.length ? shape[shape.length - 1] : 1; if (inner % T.blk) return -1; return n / T.blk * T.bb; }
    return n * T.b;
  };
  /* 重なりの 確かめ(0 バイトの 物は 数えない) */
  const overlap = (ts) => {
    const o = ts.filter((t) => t.nbytes > 0).sort((x, y) => x.off - y.off);
    for (let i = 1; i < o.length; i++) if (o[i].off < o[i - 1].off + o[i - 1].nbytes) return o[i].name;
    return null;
  };
  const finish = (kind, u8, meta, ts, totalBytes) => {
    const ov = overlap(ts); if (ov !== null) return bad('overlap');
    const by = Object.create(null);
    let total = 0, allRun = true;
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      by[t.name] = t;
      total += t.nbytes;
      if (!t.run) allRun = false;
    }
    return { ok: true, kind: kind, meta: meta, tensors: ts, by: by, u8: u8, bytes: totalBytes || u8.length, dataBytes: total, run: allRun };
  };

  /* ---- safepensor: 8 バイトの 頭の 長さ(u64 LE)→ JSON の 頭 → 生の 数 ---- */
  const parseST = (u8, lim, totalBytes) => {
    const L = lim || LIM;
    const total = totalBytes || u8.length;
    if (u8.length < 10) return bad('short', 0);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const lo = dv.getUint32(0, true), hi = dv.getUint32(4, true);
    if (hi !== 0 || lo < 2 || lo > L.head || 8 + lo > u8.length) return bad('head', 0);
    let j;
    try { j = JSON.parse(utf8(u8.subarray(8, 8 + lo))); } catch (e) { return bad('json', 8); }
    if (!j || typeof j !== 'object' || Array.isArray(j)) return bad('json', 8);
    const base = 8 + lo, dlen = total - base, meta = Object.create(null), ts = [];
    const keys = Object.keys(j);
    if (keys.length > L.tensors + 1) return bad('many', 8);
    for (const k of keys) {
      const v = j[k];
      if (k === '__metadata__') {
        if (!v || typeof v !== 'object' || Array.isArray(v)) return bad('meta', 8);
        for (const mk of Object.keys(v)) { if (typeof v[mk] !== 'string' || mk.length > L.name || v[mk].length > L.str) return bad('meta', 8); meta[mk] = v[mk]; }
        continue;
      }
      if (!k.length || k.length > L.name) return bad('name', 8);
      if (!v || typeof v !== 'object' || Array.isArray(v)) return bad('entry', 8);
      const ty = v.dtype, sh = v.shape, of = v.data_offsets;
      if (typeof ty !== 'string' || !ST_TY[ty]) return bad('dtype', 8);
      if (!Array.isArray(sh) || sh.length > L.dims) return bad('shape', 8);
      if (!Array.isArray(of) || of.length !== 2 || !isInt(of[0]) || !isInt(of[1]) || of[0] < 0 || of[1] < of[0] || of[1] > dlen) return bad('offsets', 8);
      const n = elemsOf(sh, L); if (n < 0) return bad('shape', 8);
      const nb = bytesOf(ty, sh, n); if (nb < 0 || nb !== of[1] - of[0]) return bad('size', 8);
      ts.push({ name: k, dtype: ty, shape: sh.slice(), n: n, off: base + of[0], nbytes: nb, run: !!TY[ty].run });
    }
    return finish('safepensor', u8, meta, ts, total);
  };

  /* ---- ppuf(と 同じ 並べ方の gguf): 魔法の 字・版・数の 表の 数・鍵と 値の 数 → 鍵と 値 → 数の 表 → 揃えて 生の 数 ---- */
  function Cur(u8) { this.u8 = u8; this.dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength); this.p = 0; this.err = ''; }
  Cur.prototype.need = function (n) { if (this.err) return false; if (n < 0 || this.p + n > this.u8.length) { this.err = 'short'; return false; } return true; };
  Cur.prototype.u8v = function () { if (!this.need(1)) return 0; return this.u8[this.p++]; };
  Cur.prototype.i8v = function () { if (!this.need(1)) return 0; return this.dv.getInt8(this.p++); };
  Cur.prototype.u16 = function () { if (!this.need(2)) return 0; const v = this.dv.getUint16(this.p, true); this.p += 2; return v; };
  Cur.prototype.i16 = function () { if (!this.need(2)) return 0; const v = this.dv.getInt16(this.p, true); this.p += 2; return v; };
  Cur.prototype.u32 = function () { if (!this.need(4)) return 0; const v = this.dv.getUint32(this.p, true); this.p += 4; return v; };
  Cur.prototype.i32 = function () { if (!this.need(4)) return 0; const v = this.dv.getInt32(this.p, true); this.p += 4; return v; };
  Cur.prototype.f32 = function () { if (!this.need(4)) return 0; const v = this.dv.getFloat32(this.p, true); this.p += 4; return v; };
  Cur.prototype.f64 = function () { if (!this.need(8)) return 0; const v = this.dv.getFloat64(this.p, true); this.p += 8; return v; };
  /* 64 ビットの 整数は 2^53 まで(それより 大きい 数は 偽の 頭=読まない) */
  Cur.prototype.u64 = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getUint32(this.p + 4, true); this.p += 8; if (hi > 0x1fffff) { this.err = 'big'; return 0; } return hi * 4294967296 + lo; };
  Cur.prototype.i64 = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getInt32(this.p + 4, true); this.p += 8; if (hi > 0x1fffff || hi < -0x200000) { this.err = 'big'; return 0; } return hi * 4294967296 + lo; };
  Cur.prototype.str = function (max) {
    const n = this.u64(); if (this.err) return '';
    if (n > (max || LIM.str)) { this.err = 'str'; return ''; }
    if (!this.need(n)) return '';
    let s = '';
    try { s = utf8(this.u8.subarray(this.p, this.p + n)); } catch (e) { this.err = 'utf8'; return ''; }
    this.p += n; return s;
  };
  /* 値の 型(GGUF と 同じ 番号)・いちばん 小さい バイト数(配列の 数の 言い分を 先に 切る) */
  const VMIN = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 8, 9: 12, 10: 8, 11: 8, 12: 8 };
  const VARR = { 0: Uint8Array, 1: Int8Array, 2: Uint16Array, 3: Int16Array, 4: Uint32Array, 5: Int32Array, 6: Float32Array, 12: Float64Array };
  Cur.prototype.val = function (t, depth) {
    switch (t) {
      case 0: return this.u8v(); case 1: return this.i8v(); case 2: return this.u16(); case 3: return this.i16();
      case 4: return this.u32(); case 5: return this.i32(); case 6: return this.f32();
      case 7: { const b = this.u8v(); if (b > 1) this.err = 'bool'; return b === 1; }
      case 8: return this.str();
      case 9: {
        if (depth >= LIM.depth) { this.err = 'deep'; return null; }
        const at = this.u32(), n = this.u64(); if (this.err) return null;
        if (!(at in VMIN)) { this.err = 'vtype'; return null; }
        if (n * VMIN[at] > this.u8.length - this.p) { this.err = 'short'; return null; }
        if (VARR[at]) { const A = new VARR[at](n); for (let i = 0; i < n && !this.err; i++) A[i] = this.val(at, depth + 1); return A; }
        const A = []; for (let i = 0; i < n && !this.err; i++) A.push(this.val(at, depth + 1)); return A;
      }
      case 10: return this.u64(); case 11: return this.i64(); case 12: return this.f64();
      default: this.err = 'vtype'; return null;
    }
  };
  const parsePP = (u8, kind, lim, totalBytes) => {
    const L = lim || LIM;
    const total = totalBytes || u8.length;
    if (u8.length < 24) return bad('short', 0);
    const C = new Cur(u8); C.p = 4;
    const ver = C.u32(); if (ver < 2 || ver > 3) return bad('version', 4);
    const nt = C.u64(), nkv = C.u64();
    if (C.err) return bad(C.err, C.p);
    if (nt > L.tensors) return bad('many', 8);
    if (nkv > L.kv) return bad('many', 16);
    const meta = Object.create(null);
    for (let i = 0; i < nkv; i++) {
      const k = C.str(L.name); const t = C.u32(); if (C.err) return bad(C.err, C.p);
      if (!k.length) return bad('key', C.p);
      if (k in meta) return bad('dup', C.p);
      const v = C.val(t, 0); if (C.err) return bad(C.err, C.p);
      meta[k] = v;
    }
    let al = 32;
    if ('general.alignment' in meta) { al = meta['general.alignment']; if (!isInt(al) || al < 1 || al > 4096 || (al & (al - 1))) return bad('align', C.p); }
    const infos = [];
    for (let i = 0; i < nt; i++) {
      const nm = C.str(L.name), nd = C.u32(); if (C.err) return bad(C.err, C.p);
      if (!nm.length) return bad('name', C.p);
      if (nd < 1 || nd > L.dims) return bad('shape', C.p);
      const ne = []; for (let d = 0; d < nd; d++) ne.push(C.u64());
      const tc = C.u32(), off = C.u64(); if (C.err) return bad(C.err, C.p);
      const ty = PP_TY[tc]; if (!ty) return bad('dtype', C.p);
      infos.push({ nm: nm, ne: ne, ty: ty, off: off });
    }
    const base = Math.ceil(C.p / al) * al;
    if (base > total) return bad('short', C.p);
    const ts = [], seen = Object.create(null);
    for (const f of infos) {
      if (f.nm in seen) return bad('dup', base); seen[f.nm] = 1;
      const sh = f.ne.slice().reverse();   /* いちばん 内が ne[0]=形は 外から 内の 順(torch と 同じ 見え方)に 並べ直す */
      const n = elemsOf(sh, L); if (n < 0) return bad('shape', base);
      const nb = bytesOf(f.ty, sh, n); if (nb < 0) return bad('size', base);
      if (f.off % al) return bad('align', base);
      if (base + f.off + nb > total) return bad('offsets', base);
      ts.push({ name: f.nm, dtype: f.ty, shape: sh, n: n, off: base + f.off, nbytes: nb, run: !!TY[f.ty].run });
    }
    const r = finish(kind, u8, meta, ts, total); if (r.ok) { r.version = ver; r.align = al; }
    return r;
  };

  /* ---- 入口: 何でも 受けて、例外は 外へ 出さない ---- */
  const parse = (src, opts) => {
    try {
      let u8 = null;
      if (src instanceof Uint8Array) u8 = src;
      else if (src instanceof ArrayBuffer) u8 = new Uint8Array(src);
      else if (src && src.buffer instanceof ArrayBuffer && typeof src.byteLength === 'number') u8 = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
      if (!u8) return bad('input');
      const L = limits();
      if (opts && typeof opts.maxBytes === 'number') {
        L.file = opts.maxBytes;
        L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(opts.maxBytes * 8)));
        L.head = Math.max(L.head, 64 * 1024 * 1024);
      }
      if (u8.length > L.file) return bad('file');
      const k = sniff(u8);
      if (k === 'code') return bad('code', 0);   /* コードが 入りうる 形は 開かない */
      if (k === 'ppuf' || k === 'gguf') return parsePP(u8, k, L);
      if (k === 'safepensor') return parseST(u8, L);
      return bad('unknown', 0);
    } catch (e) {
      return bad('error');   /* ここへ 来たら 読み手の 落ち度(でたらめ試験で 0 回の はず) */
    }
  };

  /* ---- 数を 見る: 単精度の 配列(F32 で 揃って いれば 写さない 窓)。run:false の 型は null ---- */
  const toF32 = (m, name) => {
    const t = m && m.by && (typeof name === 'string' ? m.by[name] : name);
    if (!t || !t.run) return null;
    const u8 = t._u8 || m.u8, abs = u8.byteOffset + t.off, n = t.n;
    if (t.dtype === 'F32') {
      if (LE && abs % 4 === 0) return new Float32Array(u8.buffer, abs, n);
      const out = new Float32Array(n), dv = new DataView(u8.buffer, abs, n * 4);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    const out = new Float32Array(n);
    if (t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2') {
      const isE5 = t.dtype === 'F8_E5M2';
      for (let i = 0; i < n; i++) {
        const b = u8[t.off + i], sgn = (b & 0x80) ? -1 : 1;
        if (isE5) {
          const e = (b >> 2) & 31, m = b & 3;
          out[i] = e === 31 ? (m ? NaN : sgn * Infinity) : (e === 0 ? sgn * m * Math.pow(2, -16) : sgn * (1 + m * 0.25) * Math.pow(2, e - 15));
        } else {
          const e = (b >> 3) & 15, m = b & 7;
          out[i] = (e === 15 && m === 7) ? NaN : (e === 0 ? sgn * m * Math.pow(2, -9) : sgn * (1 + m * 0.125) * Math.pow(2, e - 7));
        }
      }
      return out;
    }
    if (t.dtype === 'Q8_1') {
      const nb = n >> 5, T = f16tab();
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 36, d = T[u8[o] | (u8[o + 1] << 8)], oo = b << 5;
        for (let j = 0; j < 32; j++) { const v = u8[o + 4 + j]; out[oo + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'F16' || t.dtype === 'BF16') {
      const dv = new DataView(u8.buffer, abs, n * 2), T = t.dtype === 'F16' ? f16tab() : null;
      for (let i = 0; i < n; i++) { const h = dv.getUint16(i * 2, true); out[i] = T ? T[h] : bf2f(h); }
      return out;
    }
    if (t.dtype === 'I8') { const a = new Int8Array(u8.buffer, abs, n); for (let i = 0; i < n; i++) out[i] = a[i]; return out; }
    const T = f16tab(), nb = n / 32;
    if (t.dtype === 'Q8_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 34, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 32; j++) { const v = u8[o + 2 + j]; out[q + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'Q4_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 2 + j]; out[q + j] = ((v & 15) - 8) * d; out[q + j + 16] = ((v >> 4) - 8) * d; }
      }
      return out;
    }
    if (t.dtype === 'Q4_1') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 20, d = T[u8[o] | (u8[o + 1] << 8)], m0 = T[u8[o + 2] | (u8[o + 3] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 4 + j]; out[q + j] = (v & 15) * d + m0; out[q + j + 16] = (v >> 4) * d + m0; }
      }
      return out;
    }
    if (t.dtype === 'Q5_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 22, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        const qh = (u8[o + 2] | (u8[o + 3] << 8) | (u8[o + 4] << 16) | (u8[o + 5] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 6 + j];
          out[q + j] = (((v & 15) | (((qh >>> j) & 1) << 4)) - 16) * d;
          out[q + j + 16] = (((v >> 4) | (((qh >>> (j + 16)) & 1) << 4)) - 16) * d;
        }
      }
      return out;
    }
    if (t.dtype === 'Q5_1') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 24, d = T[u8[o] | (u8[o + 1] << 8)], m0 = T[u8[o + 2] | (u8[o + 3] << 8)], q = b * 32;
        const qh = (u8[o + 4] | (u8[o + 5] << 8) | (u8[o + 6] << 16) | (u8[o + 7] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 8 + j];
          out[q + j] = ((v & 15) | (((qh >>> j) & 1) << 4)) * d + m0;
          out[q + j + 16] = ((v >> 4) | (((qh >>> (j + 16)) & 1) << 4)) * d + m0;
        }
      }
      return out;
    }
    if (t.dtype === 'Q8_K') {
      const nbK = n / 256, dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 292, d = dv.getFloat32(o, true), q = b * 256;
        for (let j = 0; j < 256; j++) { const v = u8[o + 4 + j]; out[q + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'PTQ1_0') {
      const nb128 = n / 128, lut = PTQ1_LUT;
      for (let b = 0, yo = 0; b < nb128; b++) {
        const o = t.off + b * 28, d = T[u8[o + 26] | (u8[o + 27] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[yo++] = lut[u8[o + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 8; m++) out[yo++] = lut[u8[o + 16 + m] * 5 + tr] * d;
        const h0 = u8[o + 24] * 5, h1 = u8[o + 25] * 5;
        for (let tr = 0; tr < 4; tr++) { out[yo++] = lut[h0 + tr] * d; out[yo++] = lut[h1 + tr] * d; }
      }
      return out;
    }
    if (t.dtype === 'IQ2_XXS') {
      const nbK = n / 256, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 66, d = T[u8[o] | (u8[o + 1] << 8)];
        for (let ib = 0; ib < 8; ib++) {
          const qo = o + 2 + ib * 8;
          const aux1 = (u8[qo + 4] | (u8[qo + 5] << 8) | (u8[qo + 6] << 16) | (u8[qo + 7] << 24)) >>> 0;
          const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const go = u8[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
            for (let j = 0; j < 8; j++) out[yo++] = db * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ2_XS') {
      const nbK = n / 256, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 74, d = T[u8[o] | (u8[o + 1] << 8)], so = o + 66;
        for (let ib = 0; ib < 8; ib++) {
          const sc = u8[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qo = o + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const qv = u8[qo + l * 2] | (u8[qo + l * 2 + 1] << 8);
            const go = (qv & 511) * 8, sg = ks[qv >> 9], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[yo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ2_S') {
      const nbK = n / 256, gr = IQ2S_GRID;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 82, d = T[u8[o] | (u8[o + 1] << 8)], qhO = o + 66, so = o + 74;
        for (let ib = 0; ib < 8; ib++) {
          const sc = u8[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qh = u8[qhO + ib], qo = o + 2 + ib * 4, sgO = o + 34 + ib * 4;
          for (let l = 0; l < 4; l++) {
            const go = (u8[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = u8[sgO + l], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[yo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ3_XXS') {
      const nbK = n / 256, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 98, d = T[u8[o] | (u8[o + 1] << 8)], sso = o + 66;
        for (let ib = 0; ib < 8; ib++) {
          const ao = sso + ib * 4;
          const aux = (u8[ao] | (u8[ao + 1] << 8) | (u8[ao + 2] << 16) | (u8[ao + 3] << 24)) >>> 0;
          const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = o + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const sg = ks[(aux >>> (7 * l)) & 127], g1 = u8[qo + l * 2] * 4, g2 = u8[qo + l * 2 + 1] * 4;
            for (let j = 0; j < 4; j++) out[yo++] = db * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
            for (let j = 0; j < 4; j++) out[yo++] = db * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ3_S') {
      const nbK = n / 256, gr = IQ3S_GRID;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 110, d = T[u8[o] | (u8[o + 1] << 8)], qhO = o + 66, sgBase = o + 74, scO = o + 106;
        for (let ib = 0; ib < 8; ib += 2) {
          const sc = u8[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
          for (let half = 0; half < 2; half++) {
            const dl = half === 0 ? db1 : db2, qh = u8[qhO + ib + half], qo = o + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
            for (let l = 0; l < 4; l++) {
              const g1 = (u8[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
              const g2 = (u8[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
              const sg = u8[sgO + l];
              for (let j = 0; j < 4; j++) out[yo++] = dl * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
              for (let j = 0; j < 4; j++) out[yo++] = dl * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
            }
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q2_0_g64') {
      const nb64 = n / 64;
      for (let b = 0, yo = 0; b < nb64; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 2 + j];
          out[yo++] = ((v & 3) - 1) * d;
          out[yo++] = (((v >> 2) & 3) - 1) * d;
          out[yo++] = (((v >> 4) & 3) - 1) * d;
          out[yo++] = (((v >> 6) & 3) - 1) * d;
        }
      }
      return out;
    }
    if (t.dtype === 'TQ1_0') {
      const nbK = n / 256, lut = PTQ1_LUT;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 54, d = T[u8[o + 52] | (u8[o + 53] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) out[yo++] = lut[u8[o + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[yo++] = lut[u8[o + 32 + m] * 5 + tr] * d;
        for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) out[yo++] = lut[u8[o + 48 + m] * 5 + tr] * d;
      }
      return out;
    }
    if (t.dtype === 'TQ2_0') {
      const nbK = n / 256;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 66, d = T[u8[o + 64] | (u8[o + 65] << 8)];
        for (let g = 0; g < 64; g += 32) {
          for (let sh = 0; sh < 8; sh += 2) {
            for (let m = 0; m < 32; m++) out[yo++] = (((u8[o + g + m] >> sh) & 3) - 1) * d;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'MXFP4') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 17, d = E8M0_HALF[u8[o]], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 1 + j]; out[q + j] = KVALUES_MXFP4[v & 15] * d; out[q + j + 16] = KVALUES_MXFP4[v >> 4] * d; }
      }
      return out;
    }
    if (t.dtype === 'NVFP4') {
      const nb64 = n >> 6;
      for (let b = 0; b < nb64; b++) {
        const o = t.off + b * 36, qBase = b << 6;
        for (let s = 0; s < 4; s++) {
          const d = UE4M3_HALF[u8[o + s]], qs = o + 4 + (s << 3), q = qBase + (s << 4);
          for (let j = 0; j < 8; j++) { const v = u8[qs + j]; out[q + j] = KVALUES_MXFP4[v & 15] * d; out[q + j + 8] = KVALUES_MXFP4[v >> 4] * d; }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ1_S') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 50, d = T[u8[o] | (u8[o + 1] << 8)];
        let yo = b * 256;
        for (let ib = 0; ib < 8; ib++) {
          const qh = u8[o + 34 + ib * 2] | (u8[o + 35 + ib * 2] << 8);
          const dl = d * (2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125 : 0.125;
          for (let l = 0; l < 4; l++) {
            const gi = (u8[o + 2 + ib * 4 + l] | (((qh >> (3 * l)) & 7) << 8)) * 8;
            for (let j = 0; j < 8; j++) out[yo++] = dl * (IQ1S_GRID[gi + j] + delta);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ1_M') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 56;
        const sc0 = u8[o + 48] | (u8[o + 49] << 8), sc1 = u8[o + 50] | (u8[o + 51] << 8);
        const sc2 = u8[o + 52] | (u8[o + 53] << 8), sc3 = u8[o + 54] | (u8[o + 55] << 8);
        const d = T[(sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000)];
        let yo = b * 256;
        for (let ib = 0; ib < 8; ib++) {
          const scv = u8[o + 48 + (ib >> 1) * 2] | (u8[o + 49 + (ib >> 1) * 2] << 8);
          const sh = 6 * (ib & 1);
          const dl1 = d * (2 * ((scv >> sh) & 7) + 1), dl2 = d * (2 * ((scv >> (sh + 3)) & 7) + 1);
          const q0 = o + ib * 4, qh0 = u8[o + 32 + ib * 2], qh1 = u8[o + 33 + ib * 2];
          const i0 = (u8[q0] | ((qh0 << 8) & 0x700)) * 8, i1 = (u8[q0 + 1] | ((qh0 << 4) & 0x700)) * 8;
          const i2 = (u8[q0 + 2] | ((qh1 << 8) & 0x700)) * 8, i3 = (u8[q0 + 3] | ((qh1 << 4) & 0x700)) * 8;
          const d0 = (qh0 & 8) ? -0.125 : 0.125, d1 = (qh0 & 0x80) ? -0.125 : 0.125;
          const d2 = (qh1 & 8) ? -0.125 : 0.125, d3 = (qh1 & 0x80) ? -0.125 : 0.125;
          for (let j = 0; j < 8; j++) out[yo++] = dl1 * (IQ1S_GRID[i0 + j] + d0);
          for (let j = 0; j < 8; j++) out[yo++] = dl1 * (IQ1S_GRID[i1 + j] + d1);
          for (let j = 0; j < 8; j++) out[yo++] = dl2 * (IQ1S_GRID[i2 + j] + d2);
          for (let j = 0; j < 8; j++) out[yo++] = dl2 * (IQ1S_GRID[i3 + j] + d3);
        }
      }
      return out;
    }
    if (t.dtype === 'IQ4_NL') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 2 + j]; out[q + j] = KVALUES_IQ4NL[v & 15] * d; out[q + j + 16] = KVALUES_IQ4NL[v >> 4] * d; }
      }
      return out;
    }
    if (t.dtype === 'IQ4_XS') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 136, d = T[u8[o] | (u8[o + 1] << 8)], sh = u8[o + 2] | (u8[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((u8[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32), qo = o + 8 + ib * 16, yo = b * 256 + ib * 32;
          for (let j = 0; j < 16; j++) { const v = u8[qo + j]; out[yo + j] = dl * KVALUES_IQ4NL[v & 15]; out[yo + j + 16] = dl * KVALUES_IQ4NL[v >> 4]; }
        }
      }
      return out;
    }
    if (t.dtype === 'Q2_K') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 84, d = T[u8[o + 80] | (u8[o + 81] << 8)], dmin = T[u8[o + 82] | (u8[o + 83] << 8)];
        let is = 0, yo = b * 256;
        for (let half = 0; half < 2; half++) {
          const qo = o + 16 + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let sc = u8[o + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((u8[qo + l] >> shift) & 3) - ml;
            sc = u8[o + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((u8[qo + 16 + l] >> shift) & 3) - ml;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q3_K') {
      const nbK = n / 256, sc = new Int8Array(16);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 110, hm = o, qs = o + 32, so = o + 96;
        const d = T[u8[o + 108] | (u8[o + 109] << 8)];
        const a0 = (u8[so] | (u8[so + 1] << 8) | (u8[so + 2] << 16) | (u8[so + 3] << 24)) >>> 0;
        const a1 = (u8[so + 4] | (u8[so + 5] << 8) | (u8[so + 6] << 16) | (u8[so + 7] << 24)) >>> 0;
        const a2 = (u8[so + 8] | (u8[so + 9] << 8) | (u8[so + 10] << 16) | (u8[so + 11] << 24)) >>> 0;
        const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4);
        const p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
        const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4);
        const p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
        for (let k = 0; k < 4; k++) {
          sc[k] = ((p0 >>> (k * 8)) & 63) - 32;
          sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32;
          sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32;
          sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32;
        }
        let is = 0, yo = b * 256, m = 1;
        for (let half = 0; half < 2; half++) {
          const qo = qs + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((u8[qo + l] >> shift) & 3) - ((u8[hm + l] & m) ? 0 : 4));
            dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((u8[qo + 16 + l] >> shift) & 3) - ((u8[hm + 16 + l] & m) ? 0 : 4));
            m <<= 1;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q5_K') {
      const nbK = n / 256, sc = new Uint8Array(8), mn = new Uint8Array(8);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 176, d = T[u8[o] | (u8[o + 1] << 8)], dmin = T[u8[o + 2] | (u8[o + 3] << 8)], so = o + 4, qh = o + 16;
        for (let j = 0; j < 4; j++) { sc[j] = u8[so + j] & 63; mn[j] = u8[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (u8[so + j + 4] & 15) | ((u8[so + j - 4] >> 6) << 4); mn[j] = (u8[so + j + 4] >> 4) | ((u8[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const u1 = 1 << (g * 2), u2 = 1 << (g * 2 + 1), qo = o + 48 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) {
            const v = u8[qo + l], hb = u8[qh + l];
            out[oo + l] = d1 * ((v & 15) + ((hb & u1) ? 16 : 0)) - m1;
            out[oo + 32 + l] = d2 * ((v >> 4) + ((hb & u2) ? 16 : 0)) - m2;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q4_K') {
      const nbK = n / 256, sc = new Uint8Array(8), mn = new Uint8Array(8);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 144, d = T[u8[o] | (u8[o + 1] << 8)], dmin = T[u8[o + 2] | (u8[o + 3] << 8)], so = o + 4;
        for (let j = 0; j < 4; j++) { sc[j] = u8[so + j] & 63; mn[j] = u8[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (u8[so + j + 4] & 15) | ((u8[so + j - 4] >> 6) << 4); mn[j] = (u8[so + j + 4] >> 4) | ((u8[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const qo = o + 16 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) { const v = u8[qo + l]; out[oo + l] = d1 * (v & 15) - m1; out[oo + 32 + l] = d2 * (v >> 4) - m2; }
        }
      }
      return out;
    }
    if (t.dtype === 'Q6_K') {
      const nbK = n / 256, i8 = (v) => (v > 127 ? v - 256 : v);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 210, d = T[u8[o + 208] | (u8[o + 209] << 8)];
        for (let half = 0; half < 2; half++) {
          const ql = o + half * 64, qh = o + 128 + half * 32, sc = o + 192 + half * 8, yo = b * 256 + half * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4, qv = u8[qh + l];
            const q1 = ((u8[ql + l] & 15) | ((qv & 3) << 4)) - 32;
            const q2 = ((u8[ql + l + 32] & 15) | (((qv >> 2) & 3) << 4)) - 32;
            const q3 = ((u8[ql + l] >> 4) | (((qv >> 4) & 3) << 4)) - 32;
            const q4 = ((u8[ql + l + 32] >> 4) | (((qv >> 6) & 3) << 4)) - 32;
            out[yo + l] = d * i8(u8[sc + is]) * q1;
            out[yo + l + 32] = d * i8(u8[sc + is + 2]) * q2;
            out[yo + l + 64] = d * i8(u8[sc + is + 4]) * q3;
            out[yo + l + 96] = d * i8(u8[sc + is + 6]) * q4;
          }
        }
      }
      return out;
    }
    return null;
  };

  /* ---- ランダムアクセス・ストリーミング解析 (2GB 超モデルでもヘッダのみ先読み、テンソルは File.slice / OPFS でオンデマンド取得) ---- */
  const _wrapStreamSource = (src) => {
    if (!src) return null;
    if (typeof src.readSlice === 'function' && typeof src.byteLength === 'number') return src;
    if (typeof Blob !== 'undefined' && src instanceof Blob) {
      return {
        byteLength: src.size,
        readSlice: async (off, len) => new Uint8Array(await src.slice(off, off + len).arrayBuffer())
      };
    }
    if (src instanceof Uint8Array || src instanceof ArrayBuffer) {
      const u8 = src instanceof Uint8Array ? src : new Uint8Array(src);
      return {
        byteLength: u8.byteLength,
        readSlice: async (off, len) => u8.subarray(off, Math.min(u8.byteLength, off + len))
      };
    }
    return null;
  };
  const parseStream = async (src, opts) => {
    try {
      const source = _wrapStreamSource(src);
      if (!source || !(source.byteLength >= 10)) return bad('input');
      const L = limits();
      const total = source.byteLength;
      L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(total * 8)));
      L.head = Math.max(L.head, 64 * 1024 * 1024);
      if (opts && typeof opts.maxBytes === 'number') {
        L.file = opts.maxBytes;
        L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(opts.maxBytes * 8)));
      }
      const probeHead = await source.readSlice(0, Math.min(total, 64));
      const k = sniff(probeHead);
      if (k === 'code') return bad('code', 0);
      let res = null;
      if (k === 'safepensor') {
        const dv = new DataView(probeHead.buffer, probeHead.byteOffset, probeHead.byteLength);
        const lo = dv.getUint32(0, true), hi = dv.getUint32(4, true);
        if (hi !== 0 || lo < 2 || lo > L.head || 8 + lo > total) return bad('head', 0);
        const headU8 = await source.readSlice(0, 8 + lo);
        res = parseST(headU8, L, total);
      } else if (k === 'gguf' || k === 'ppuf') {
        const autoWin = total > 512 * 1024 * 1024 ? 16 * 1024 * 1024 : (total > 64 * 1024 * 1024 ? 4 * 1024 * 1024 : 262144);
        let win = Math.min(total, Math.max(65536, (opts && opts.headerBytes) || autoWin));
        const maxWin = Math.min(total, Math.max(L.head, 64 * 1024 * 1024));
        while (true) {
          const headU8 = await source.readSlice(0, win);
          res = parsePP(headU8, k, L, total);
          if (res.ok || (res.why !== 'short' && res.why !== 'head') || win >= maxWin) break;
          win = Math.min(maxWin, win * 2);
        }
      } else {
        return bad('unknown', 0);
      }
      if (!res || !res.ok) return res || bad('error');
      res.streaming = true;
      res.source = source;
      res.readTensor = async (name) => {
        const t = typeof name === 'string' ? res.by[name] : name;
        if (!t) return null;
        return await source.readSlice(t.off, t.nbytes);
      };
      res.readTensorF32 = async (name) => {
        const t = typeof name === 'string' ? res.by[name] : name;
        if (!t || !t.run) return null;
        const raw = await source.readSlice(t.off, t.nbytes);
        const tmp = Object.assign({}, t, { off: 0, _u8: raw });
        return toF32({ ok: true, u8: raw, by: { [t.name]: tmp } }, t.name);
      };
      return res;
    } catch (e) {
      return bad('error');
    }
  };

  /* ---- OPFS (Origin Private File System) ストア: 2GB 超モデルをブラウザのディスク領域へストリーミング保存し File.slice() で参照 ---- */
  const createOPFSStore = (dirName) => {
    const dir = String(dirName || 'nanojsllm-models').replace(/[^a-zA-Z0-9._-]/g, '_');
    const safeName = (n) => String(n || '').replace(/[^a-zA-Z0-9._-]/g, '_');
    const supported = () => !!(typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.getDirectory === 'function');
    const getDir = async () => {
      if (!supported()) throw new Error('OPFS not supported in this environment');
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(dir, { create: true });
    };
    const putStream = async (name, urlOrBlob, onProgress) => {
      const fn = safeName(name);
      if (!fn) return bad('name');
      const d = await getDir();
      const fh = await d.getFileHandle(fn, { create: true });
      const ws = await fh.createWritable();
      let loaded = 0, total = 0;
      try {
        if (typeof urlOrBlob === 'string') {
          const resp = await fetch(urlOrBlob);
          if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);
          total = Number(resp.headers.get('content-length') || 0);
          const reader = resp.body.getReader();
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            await ws.write(value);
            loaded += value.byteLength;
            if (typeof onProgress === 'function') onProgress({ loaded: loaded, total: total || null, pct: total ? Math.min(100, Math.round(loaded * 100 / total)) : null });
          }
        } else if (typeof Blob !== 'undefined' && urlOrBlob instanceof Blob) {
          total = urlOrBlob.size;
          await ws.write(urlOrBlob);
          loaded = total;
        } else if (urlOrBlob instanceof Uint8Array || urlOrBlob instanceof ArrayBuffer) {
          const u8 = urlOrBlob instanceof Uint8Array ? urlOrBlob : new Uint8Array(urlOrBlob);
          total = u8.byteLength;
          await ws.write(u8);
          loaded = total;
        } else {
          throw new Error('unsupported source');
        }
        await ws.close();
        return { ok: true, name: fn, bytes: loaded };
      } catch (e) {
        try { await ws.abort(); } catch (_) {}
        return bad('opfs');
      }
    };
    const openSource = async (name) => {
      const d = await getDir();
      const fh = await d.getFileHandle(safeName(name));
      const file = await fh.getFile();
      return {
        name: file.name,
        byteLength: file.size,
        readSlice: async (off, len) => new Uint8Array(await file.slice(off, off + len).arrayBuffer())
      };
    };
    const list = async () => {
      const d = await getDir();
      const out = [];
      for await (const [nm, handle] of d.entries()) {
        if (handle.kind === 'file') { const f = await handle.getFile(); out.push({ name: nm, bytes: f.size }); }
      }
      return out;
    };
    const remove = async (name) => { const d = await getDir(); await d.removeEntry(safeName(name)); return { ok: true }; };
    return { supported: supported, putStream: putStream, openSource: openSource, list: list, remove: remove };
  };

  /* ---- 分割 GGUF / Safetensors (00001-of-00002.gguf 等) のゼロコピー統合読み込み ---- */
  const parseSharded = (shards, opts) => {
    if (!Array.isArray(shards) || !shards.length) return bad('input');
    const parsed = [];
    for (let i = 0; i < shards.length; i++) {
      const s = shards[i];
      const p = (s && typeof s === 'object' && s.ok === true && s.by && s.u8) ? s : parse(s, opts);
      if (!p || !p.ok) return p || bad('shard:' + i);
      parsed.push(p);
    }
    const meta = Object.create(null);
    const ts = [], by = Object.create(null);
    let totalBytes = 0, dataBytes = 0, allRun = true;
    for (let i = 0; i < parsed.length; i++) {
      const p = parsed[i];
      totalBytes += p.bytes;
      for (const k in p.meta) if (!(k in meta)) meta[k] = p.meta[k];
      for (let j = 0; j < p.tensors.length; j++) {
        const t = p.tensors[j];
        if (t.name in by) return bad('dup');
        const entry = Object.assign({}, t, { _u8: t._u8 || p.u8, _shard: i });
        ts.push(entry);
        by[entry.name] = entry;
        dataBytes += entry.nbytes;
        if (!entry.run) allRun = false;
      }
    }
    return {
      ok: true,
      kind: parsed[0].kind,
      sharded: true,
      shards: parsed.length,
      meta: meta,
      tensors: ts,
      by: by,
      u8: parsed[0].u8,
      bytes: totalBytes,
      dataBytes: dataBytes,
      run: allRun
    };
  };

  /* ---- フラットバイナリ (.bin + tokenizer.bin) 宣言的スキーマ・ゼロコピーパーサー ---- */
  const _asU8 = (src) => src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : (ArrayBuffer.isView(src) ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength) : null));
  const parseLlama2CTokenizer = (src, vocabSize) => {
    const u8 = _asU8(src);
    if (!u8 || u8.length < 4) return bad('input');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const maxLen = dv.getInt32(0, true);
    if (maxLen <= 0 || maxLen > 65536) return bad('tok_header');
    const limit = vocabSize && vocabSize > 0 ? vocabSize : 0x7fffffff;
    /* Pass 1: 境界検証と件数確定（動的配列再確保を排除） */
    let cursor = 4, count = 0;
    while (cursor + 8 <= u8.length && count < limit) {
      const sz = dv.getInt32(cursor + 4, true);
      if (sz < 0 || sz > maxLen * 4 || cursor + 8 + sz > u8.length) return bad('tok_entry');
      cursor += 8 + sz;
      count++;
    }
    if (vocabSize && vocabSize > 0 && count < vocabSize) return bad('tok_short');
    /* Pass 2: 固定長配列へ一括展開 */
    const tokens = new Array(count), scores = new Float32Array(count);
    cursor = 4;
    for (let i = 0; i < count; i++) {
      scores[i] = dv.getFloat32(cursor, true);
      const sz = dv.getInt32(cursor + 4, true);
      tokens[i] = utf8Soft(u8.subarray(cursor + 8, cursor + 8 + sz)).s;
      cursor += 8 + sz;
    }
    return { ok: true, maxTokenLength: maxLen, vocabSize: count, tokens: tokens, scores: scores };
  };

  const _compileBinSchema = (u8, baseOff, sections) => {
    const ts = [], by = Object.create(null);
    let off = baseOff, dataBytes = 0;
    for (let s = 0; s < sections.length; s++) {
      const spec = sections[s];
      if (!spec) continue;
      if (spec.skip) {
        if (off + spec.skip <= u8.length) off += spec.skip;
        else if (!spec.opt) return bad('eof:' + (spec.tag || s));
        continue;
      }
      let n = 1;
      for (let d = 0; d < spec.sh.length; d++) n *= spec.sh[d];
      const nbytes = n * 4;
      const rep = spec.rep || 1;
      if (off + nbytes * rep > u8.length) return bad('eof:' + spec.tag);
      for (let i = 0; i < rep; i++) {
        const name = spec.pat.includes('#') ? spec.pat.replace('#', String(i)) : spec.pat;
        const entry = { name: name, dtype: 'F32', shape: spec.sh, n: n, off: off, nbytes: nbytes, run: true };
        ts.push(entry);
        by[name] = entry;
        off += nbytes;
        dataBytes += nbytes;
      }
    }
    return { ok: true, ts: ts, by: by, dataBytes: dataBytes };
  };

  const _BIN_HDR_KEYS = ['dim', 'hiddenDim', 'nLayers', 'nHeads', 'nKvHeads', 'rawVocab', 'seqLen'];
  const _readI32Record = (dv, keys, base) => {
    const rec = Object.create(null);
    for (let i = 0; i < keys.length; i++) rec[keys[i]] = dv.getInt32(base + i * 4, true);
    return rec;
  };
  const parseLlama2C = (src, tokSrc, opt) => {
    opt = opt || {};
    const u8 = _asU8(src);
    if (!u8 || u8.length < _BIN_HDR_KEYS.length * 4) return bad('input');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const cfg = _readI32Record(dv, _BIN_HDR_KEYS, 0);
    const dim = cfg.dim, hiddenDim = cfg.hiddenDim, nLayers = cfg.nLayers, nHeads = cfg.nHeads, nKvHeads = cfg.nKvHeads, seqLen = cfg.seqLen;
    const vocabSignMask = cfg.rawVocab >> 31;
    const hasSeparateHead = vocabSignMask !== 0;
    const vocabSize = (cfg.rawVocab ^ vocabSignMask) - vocabSignMask;
    if (dim <= 0 || hiddenDim <= 0 || nLayers <= 0 || nHeads <= 0 || nKvHeads <= 0 || vocabSize <= 0 || seqLen <= 0) return bad('header');
    if (dim % nHeads !== 0 || nHeads % nKvHeads !== 0) return bad('heads');
    const headSize = (dim / nHeads) | 0;
    const kvDim = ((dim * nKvHeads) / nHeads) | 0;
    const layout = _compileBinSchema(u8, 28, [
      { pat: 'token_embd.weight', tag: 'embd', rep: 1, sh: [vocabSize, dim] },
      { pat: 'blk.#.attn_norm.weight', tag: 'attn_norm', rep: nLayers, sh: [dim] },
      { pat: 'blk.#.attn_q.weight', tag: 'wq', rep: nLayers, sh: [dim, dim] },
      { pat: 'blk.#.attn_k.weight', tag: 'wk', rep: nLayers, sh: [kvDim, dim] },
      { pat: 'blk.#.attn_v.weight', tag: 'wv', rep: nLayers, sh: [kvDim, dim] },
      { pat: 'blk.#.attn_output.weight', tag: 'wo', rep: nLayers, sh: [dim, dim] },
      { pat: 'blk.#.ffn_norm.weight', tag: 'ffn_norm', rep: nLayers, sh: [dim] },
      { pat: 'blk.#.ffn_gate.weight', tag: 'w1', rep: nLayers, sh: [hiddenDim, dim] },
      { pat: 'blk.#.ffn_down.weight', tag: 'w2', rep: nLayers, sh: [dim, hiddenDim] },
      { pat: 'blk.#.ffn_up.weight', tag: 'w3', rep: nLayers, sh: [hiddenDim, dim] },
      { pat: 'output_norm.weight', tag: 'out_norm', rep: 1, sh: [dim] },
      { skip: seqLen * (headSize >>> 1) * 8, opt: true, tag: 'rope_cis' },
      hasSeparateHead ? { pat: 'output.weight', tag: 'wcls', rep: 1, sh: [vocabSize, dim] } : null
    ]);
    if (!layout.ok) return layout;
    const meta = Object.assign(Object.create(null), {
      'general.architecture': 'llama',
      'general.name': opt.name || 'llama2c-model',
      'llama.embedding_length': dim,
      'llama.feed_forward_length': hiddenDim,
      'llama.block_count': nLayers,
      'llama.attention.head_count': nHeads,
      'llama.attention.head_count_kv': nKvHeads,
      'llama.context_length': seqLen,
      'llama.rope.freq_base': 10000,
      'llama.attention.layer_norm_rms_epsilon': 1e-5,
      'tokenizer.ggml.bos_token_id': 1,
      'tokenizer.ggml.eos_token_id': 2
    });
    if (tokSrc) {
      const tk = (tokSrc && tokSrc.ok && tokSrc.tokens) ? tokSrc : parseLlama2CTokenizer(tokSrc, vocabSize);
      if (!tk.ok) return tk;
      meta['tokenizer.ggml.model'] = 'llama';
      meta['tokenizer.ggml.tokens'] = tk.tokens;
      meta['tokenizer.ggml.scores'] = tk.scores;
    }
    const ts = layout.ts, by = layout.by, dataBytes = layout.dataBytes;
    return {
      ok: true,
      kind: 'llama2c',
      meta: meta,
      tensors: ts,
      by: by,
      u8: u8,
      bytes: u8.length,
      dataBytes: dataBytes,
      run: true
    };
  };

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiI4OWE2ZDc5YTI0Y2FhNjQ5OGI3NmU3MDMzMjExMmIzYyIsImNvbnRlbnRfc2hhMjU2IjoiNGY0ZWYxY2U0ZjUyNTU5M2VmNzkzY2RmZTcwM2ZmMmRlOTk0OGUzYzIyMzhjYzMxMmY2ZjY1MjJiMTY4MTlmNyIsImZpbGUiOiJzcmMvcGFyc2VyLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiYTIwNmU2Y2YwMTkyMzg1YzcxYjIyMTc5MzZiN2E0NTE4ZTdmOTYxZTI0YTJjMzg3YzViZTMzODM5YjQ5NTk5YSIsInNpZ25hdHVyZSI6IjlhYmQ3NzkwYjY1ZGY2NmJiZTMxOTg3NzUwNGEzYjY2NTQ2YzU3N2Q5OTkxOTRlYzI1YTE2Nzc4MzQ1ZTk0ZDYzNWUzYTc0OWRiOGE3MGU2ZGNiY2YyYWUwM2JhZTkyZjdhMWFmMGEzZjc5YWFiMWVmMjU3OTdkYWU1YmE5YTBhIn0 */
