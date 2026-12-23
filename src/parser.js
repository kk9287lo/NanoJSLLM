  /* ---- 何の ファイルか(中身を 開く 前に 頭の 数バイトだけ 見る) ---- */
  const sniff = (u8) => {
    if (!u8 || u8.length < 4) return 'unknown';
    const a = u8[0], b = u8[1], c = u8[2], d = u8[3];
    if (a === 0x47 && b === 0x47 && c === 0x55 && d === 0x46) return 'gguf';            /* "GGUF" */
    if (a === 0x50 && b === 0x50 && c === 0x55 && d === 0x46) return 'ppuf';            /* "PPUF" (互換) */
    if (u8.length >= 16 && a === 0x50 && b === 0x48 && c === 0x4f && d === 0x54 && u8[4] === 0x4f && u8[5] === 0x4e && u8[6] === 0x31 && u8[7] === 0x0a) return 'photon'; /* "PHOTON1\n" */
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
  /* 重なりの 確かめ(0 バイトの 物は 数えない; 既に昇順ならソート不要の O(N) 高速経路) */
  const overlap = (ts) => {
    let prevEnd = -1, sorted = true;
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      if (!(t.nbytes > 0)) continue;
      if (t.off < prevEnd) { sorted = false; break; }
      prevEnd = t.off + t.nbytes;
    }
    if (sorted) return null;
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
  Cur.prototype.u64Meta = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getUint32(this.p + 4, true); this.p += 8; return hi * 4294967296 + lo; };
  Cur.prototype.i64Meta = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getInt32(this.p + 4, true); this.p += 8; return hi * 4294967296 + lo; };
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
      case 7: { const b = this.u8v(); return b !== 0; }
      case 8: return this.str();
      case 9: {
        if (depth >= LIM.depth) { this.err = 'deep'; return null; }
        const at = this.u32(), n = this.u64(); if (this.err) return null;
        if (!(at in VMIN)) { this.err = 'vtype'; return null; }
        if (n * VMIN[at] > this.u8.length - this.p) { this.err = 'short'; return null; }
        if (VARR[at]) {
          const A = new VARR[at](n);
          const bytes = n * A.BYTES_PER_ELEMENT;
          if (LE && bytes > 0) {
            new Uint8Array(A.buffer, A.byteOffset, bytes).set(this.u8.subarray(this.p, this.p + bytes));
            this.p += bytes;
          } else {
            for (let i = 0; i < n && !this.err; i++) A[i] = this.val(at, depth + 1);
          }
          return A;
        }
        const A = []; for (let i = 0; i < n && !this.err; i++) A.push(this.val(at, depth + 1)); return A;
      }
      case 10: return this.u64Meta(); case 11: return this.i64Meta(); case 12: return this.f64();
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
    const base = nt > 0 ? Math.ceil(C.p / al) * al : Math.min(total, Math.ceil(C.p / al) * al);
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

  /* ---- PHOTON v1 単一コンテナ ("PHOTON1\n" + u64 JSON長 + UTF-8 JSON + 4KiB境界 base.gguf / hierarchy.gguf) ゼロコピー展開 ---- */
  const _parsePhotonHeader = (u8, totalLen) => {
    if (!u8 || u8.length < 18) return bad('short', 0);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const lo = dv.getUint32(8, true), hi = dv.getUint32(12, true);
    if (hi !== 0 || lo < 2 || lo > 131072 || 16 + lo > totalLen) return bad('head', 8);
    if (16 + lo > u8.length) return { ok: false, needHead: 16 + lo };
    let j;
    try { j = JSON.parse(utf8(u8.subarray(16, 16 + lo))); } catch (e) { return bad('json', 16); }
    if (!j || typeof j !== 'object' || j.format !== 'photon-container' || (j.version !== 1 && j.format_version !== 1) || !Array.isArray(j.entries) || !j.entries.length) {
      return bad('photon', 16);
    }
    const dataStart = (16 + lo + 4095) & ~4095;
    const e0 = j.entries[0];
    const absMode = !!(e0 && isInt(e0.offset) && e0.offset >= dataStart && isInt(e0.size) && (dataStart + e0.offset + e0.size > totalLen) && (e0.offset + e0.size <= totalLen));
    const baseShift = absMode ? 0 : dataStart;
    let baseEnt = null, hierEnt = null;
    for (let i = 0; i < j.entries.length; i++) {
      const e = j.entries[i];
      if (!e || typeof e !== 'object' || typeof e.name !== 'string') return bad('entry', 16);
      if (!isInt(e.offset) || e.offset < 0 || !isInt(e.size) || e.size < 0 || baseShift + e.offset < dataStart || baseShift + e.offset + e.size > totalLen) {
        return bad('offsets', 16);
      }
      if (!baseEnt && (e.name === 'base.gguf' || i === 0)) baseEnt = e;
      else if (!hierEnt && (e.name === 'hierarchy.gguf' || i === 1)) hierEnt = e;
    }
    if (!baseEnt || baseEnt.size < 24) return bad('photon', 16);
    return {
      ok: true,
      dataStart: dataStart,
      baseOff: baseShift + baseEnt.offset,
      baseSize: baseEnt.size,
      baseSha256: typeof baseEnt.sha256 === 'string' ? baseEnt.sha256 : '',
      hierOff: hierEnt && hierEnt.size > 0 ? (baseShift + hierEnt.offset) : -1,
      hierSize: hierEnt ? hierEnt.size : 0,
      hierSha256: (hierEnt && typeof hierEnt.sha256 === 'string') ? hierEnt.sha256 : '',
      runtime: (j.runtime && typeof j.runtime === 'object') ? j.runtime : null
    };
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
      if (k === 'photon') {
        const ph = _parsePhotonHeader(u8, u8.length);
        if (!ph.ok) return ph.why ? ph : bad('short', 0);
        const baseU8 = u8.subarray(ph.baseOff, ph.baseOff + ph.baseSize);
        const bk = sniff(baseU8);
        if (bk !== 'gguf' && bk !== 'ppuf' && bk !== 'safepensor') return bad('photon', ph.baseOff);
        const baseRes = (bk === 'safepensor') ? parseST(baseU8, L) : parsePP(baseU8, bk, L);
        if (!baseRes.ok) return baseRes;
        let hierParsed = null, hierU8 = null;
        if (ph.hierOff >= 0 && ph.hierSize >= 24) {
          hierU8 = u8.subarray(ph.hierOff, ph.hierOff + ph.hierSize);
          const hk = sniff(hierU8);
          if (hk === 'gguf' || hk === 'ppuf' || hk === 'safepensor') {
            const hr = (hk === 'safepensor') ? parseST(hierU8, L) : parsePP(hierU8, hk, L);
            if (hr && hr.ok) hierParsed = hr;
          }
        }
        baseRes.hierarchyU8 = hierU8;
        baseRes.photonContainer = {
          version: 1,
          baseSha256: ph.baseSha256,
          hierarchySha256: ph.hierSha256,
          runtime: ph.runtime,
          hierarchy: hierParsed,
          hierarchyU8: hierU8
        };
        return baseRes;
      }
      if (k === 'ppuf' || k === 'gguf') return parsePP(u8, k, L);
      if (k === 'safepensor') return parseST(u8, L);
      return bad('unknown', 0);
    } catch (e) {
      return bad('error');   /* ここへ 来たら 読み手の 落ち度(でたらめ試験で 0 回の はず) */
    }
  };

  let _F8E4T = null, _F8E5T = null;
  const _f8tab = (isE5) => {
    if (isE5) {
      if (!_F8E5T) {
        _F8E5T = new Float32Array(256);
        for (let b = 0; b < 256; b++) {
          const sgn = (b & 0x80) ? -1 : 1, e = (b >> 2) & 31, m = b & 3;
          _F8E5T[b] = e === 31 ? (m ? NaN : sgn * Infinity) : (e === 0 ? sgn * m * Math.pow(2, -16) : sgn * (1 + m * 0.25) * Math.pow(2, e - 15));
        }
      }
      return _F8E5T;
    }
    if (!_F8E4T) {
      _F8E4T = new Float32Array(256);
      for (let b = 0; b < 256; b++) {
        const sgn = (b & 0x80) ? -1 : 1, e = (b >> 3) & 15, m = b & 7;
        _F8E4T[b] = (e === 15 && m === 7) ? NaN : (e === 0 ? sgn * m * Math.pow(2, -9) : sgn * (1 + m * 0.125) * Math.pow(2, e - 7));
      }
    }
    return _F8E4T;
  };
  /* ---- 数を 見る: 単精度の 配列(F32 で 揃って いれば 写さない 窓)。run:false の 型は null ---- */
  const toF32 = (m, name) => {
    const t = m && m.by && (typeof name === 'string' ? m.by[name] : name);
    if (!t || !t.run) return null;
    const u8 = t._u8 || m.u8;
    if (!u8 || t.off < 0 || (t.nbytes > 0 && t.off + t.nbytes > u8.length)) return null;
    const abs = u8.byteOffset + t.off, n = t.n;
    if (t.dtype === 'F32') {
      if (LE && abs % 4 === 0) return new Float32Array(u8.buffer, abs, n);
      const out = new Float32Array(n), dv = new DataView(u8.buffer, abs, n * 4);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    const out = new Float32Array(n);
    if (t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2') {
      const FT = _f8tab(t.dtype === 'F8_E5M2'), off0 = t.off;
      for (let i = 0; i < n; i++) out[i] = FT[u8[off0 + i]];
      return out;
    }
    if (t.dtype === 'Q8_1') {
      const nb = n / 32, T = f16tab(), i8v = new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 36, d = T[u8[o] | (u8[o + 1] << 8)], oo = b * 32;
        for (let j = 0; j < 32; j++) out[oo + j] = i8v[o + 4 + j] * d;
      }
      return out;
    }
    if (t.dtype === 'I2_S') {
      const nb4 = n / 4;
      for (let b = 0; b < nb4; b++) {
        const v = u8[t.off + b], oo = b * 4;
        const t0 = v & 3, t1 = (v >> 2) & 3, t2 = (v >> 4) & 3, t3 = (v >> 6) & 3;
        out[oo] = t0 === 2 ? 1 : (t0 === 0 ? -1 : 0);
        out[oo + 1] = t1 === 2 ? 1 : (t1 === 0 ? -1 : 0);
        out[oo + 2] = t2 === 2 ? 1 : (t2 === 0 ? -1 : 0);
        out[oo + 3] = t3 === 2 ? 1 : (t3 === 0 ? -1 : 0);
      }
      return out;
    }
    if (t.dtype === 'F16' || t.dtype === 'BF16') {
      const T = t.dtype === 'F16' ? f16tab() : bf16tab();
      if (LE && (abs & 1) === 0) {
        const u16 = new Uint16Array(u8.buffer, abs, n);
        for (let i = 0; i < n; i++) out[i] = T[u16[i]];
      } else {
        for (let i = 0, o = t.off; i < n; i++, o += 2) out[i] = T[u8[o] | (u8[o + 1] << 8)];
      }
      return out;
    }
    if (t.dtype === 'I8') { const a = new Int8Array(u8.buffer, abs, n); for (let i = 0; i < n; i++) out[i] = a[i]; return out; }
    const T = f16tab(), nb = n / 32;
    if (t.dtype === 'Q8_0') {
      const i8v = new Int8Array(u8.buffer, u8.byteOffset, u8.byteLength);
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 34, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 32; j++) out[q + j] = i8v[o + 2 + j] * d;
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
    if (t.dtype === 'Q1_0') {
      const nb128 = n / 128;
      for (let b = 0, yo = 0; b < nb128; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 2 + j];
          for (let bit = 0; bit < 8; bit++) out[yo++] = ((v >> bit) & 1) ? d : -d;
        }
      }
      return out;
    }
    if (t.dtype === 'FQ4_G256') {
      const nbK = n / 256;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 132;
        const d = T[u8[o] | (u8[o + 1] << 8)];
        if (d === 0 || !Number.isFinite(d)) { yo += 256; continue; }
        const off = T[u8[o + 2] | (u8[o + 3] << 8)];
        if (!Number.isFinite(off)) { yo += 256; continue; }
        for (let j = 0; j < 128; j++) {
          const v = u8[o + 4 + j];
          out[yo++] = ((v & 15) + off) * d;
          out[yo++] = ((v >> 4) + off) * d;
        }
      }
      return out;
    }
    if (t.dtype === 'Q2_0_g64' || t.dtype === 'Q2_0') {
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
      const nb64 = n / 64;
      for (let b = 0; b < nb64; b++) {
        const o = t.off + b * 36, qBase = b * 64;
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
      const nbK = n / 256;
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
            out[yo + l] = d * ((u8[sc + is] << 24) >> 24) * q1;
            out[yo + l + 32] = d * ((u8[sc + is + 2] << 24) >> 24) * q2;
            out[yo + l + 64] = d * ((u8[sc + is + 4] << 24) >> 24) * q3;
            out[yo + l + 96] = d * ((u8[sc + is + 6] << 24) >> 24) * q4;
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
      L.head = Math.max(L.head, 128 * 1024 * 1024);
      L.tensors = Math.max(L.tensors, 262144);
      L.kv = Math.max(L.kv, 262144);
      if (opts && typeof opts.maxBytes === 'number') {
        L.file = opts.maxBytes;
        L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(opts.maxBytes * 8)));
      }
      const probeHead = await source.readSlice(0, Math.min(total, 64));
      const k = sniff(probeHead);
      if (k === 'code') return bad('code', 0);
      if (k === 'photon') {
        let ph = _parsePhotonHeader(probeHead, total);
        if (!ph.ok && ph.needHead) {
          const fullHead = await source.readSlice(0, ph.needHead);
          ph = _parsePhotonHeader(fullHead, total);
        }
        if (!ph.ok) return ph.why ? ph : bad('photon', 0);
        const mkSubSrc = (subOff, subLen) => {
          const sub = {
            byteLength: subLen,
            readSlice: async (off, len) => {
              const cl = Math.max(0, Math.min(len, subLen - off));
              return cl > 0 ? source.readSlice(subOff + off, cl) : new Uint8Array(0);
            }
          };
          if (typeof source.readTensorBatch === 'function') {
            sub.readTensorBatch = (reqs) => source.readTensorBatch(reqs.map((rq) => ({ off: subOff + rq.off, len: Math.max(0, Math.min(rq.len, subLen - rq.off)) })));
          }
          if (typeof source.readRangesBatch === 'function') {
            sub.readRangesBatch = (ranges) => source.readRangesBatch(ranges.map((rg) => [subOff + rg[0], Math.max(0, Math.min(rg[1], subLen - rg[0]))]));
          }
          return sub;
        };
        const baseRes = await parseStream(mkSubSrc(ph.baseOff, ph.baseSize), opts);
        if (!baseRes || !baseRes.ok) return baseRes || bad('photon');
        const openHier = (ph.hierOff >= 0 && ph.hierSize >= 24) ? () => parseStream(mkSubSrc(ph.hierOff, ph.hierSize), opts) : null;
        baseRes.openHierarchyStream = openHier;
        baseRes.photonContainer = {
          version: 1,
          baseSha256: ph.baseSha256,
          hierarchySha256: ph.hierSha256,
          runtime: ph.runtime,
          hierarchy: null,
          openHierarchyStream: openHier
        };
        return baseRes;
      }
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
      if (!(opts && opts.allowPartialShards) && res.meta) {
        const spCnt = typeof res.meta['split.count'] === 'number' ? (res.meta['split.count'] | 0) : 0;
        const spNo = typeof res.meta['split.no'] === 'number' ? (res.meta['split.no'] | 0) : 0;
        const spTens = typeof res.meta['split.tensors.count'] === 'number' ? (res.meta['split.tensors.count'] | 0) : 0;
        if (spCnt > 1 || spNo > 0 || (spTens > 0 && spTens > res.tensors.length)) {
          return { ok: false, why: 'incomplete_shards:' + (spNo + 1) + '/' + (spCnt || '?'), splitNo: spNo, splitCount: spCnt, splitTensors: spTens };
        }
      }
      res.u8 = null;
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

  /* ---- Zero-Dep IEEE CRC32 + Fast LZ77-Hash Blob Codec (NJKV2 SSD Compression) ---- */
  let _crc32Tbl = null;
  let _lzHt = null;
  const njCrc32 = (u8, start, end) => {
    if (!_crc32Tbl) {
      _crc32Tbl = new Uint32Array(256);
      for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        _crc32Tbl[i] = c >>> 0;
      }
    }
    const s = Math.max(0, start ? Math.floor(start) : 0);
    const e = Math.min(u8.byteLength, end == null ? u8.byteLength : Math.floor(end));
    let c = 0xffffffff;
    for (let i = s; i < e; i++) c = _crc32Tbl[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  /* Format: [0]=0 raw | [0]=1 LZ-compressed, [1..4]=u32le origLen; stream of tokens:
   * tag byte: hi nibble = litLen (0..14, 15=+ext bytes), lo nibble = matchLen-4 (0..14, 15=+ext bytes),
   * followed by literal bytes, then if not at end: u16le offset (1..65535). */
  const njCompress = (src) => {
    const n = src.byteLength;
    const rawFallback = () => {
      const r = new Uint8Array(1 + n);
      r[0] = 0; r.set(src, 1);
      return r;
    };
    if (n < 64 || n > 0xffffffff) return rawFallback();
    const out = new Uint8Array(n);
    const maxOut = out.byteLength;
    out[0] = 1;
    new DataView(out.buffer).setUint32(1, n, true);
    if (!_lzHt) _lzHt = new Int32Array(16384);
    const ht = _lzHt;
    ht.fill(-1);
    let ip = 0, anchor = 0, op = 5;
    const mflimit = n - 12, matchlimit = n - 5;
    while (ip < mflimit) {
      const v = (src[ip] | (src[ip + 1] << 8) | (src[ip + 2] << 16) | (src[ip + 3] << 24)) >>> 0;
      const h = (Math.imul(v, 2654435761) >>> 18) & 16383;
      const ref = ht[h];
      ht[h] = ip;
      if (ref >= 0 && ip - ref <= 65535 && src[ref] === src[ip] && src[ref + 1] === src[ip + 1] && src[ref + 2] === src[ip + 2] && src[ref + 3] === src[ip + 3]) {
        let ml = 4;
        while (ip + ml < matchlimit && src[ref + ml] === src[ip + ml]) ml++;
        const ll = ip - anchor;
        const mExtra = ml - 4;
        const llExt = ll >= 15 ? (Math.floor((ll - 15) / 255) + 1) : 0;
        const mlExt = mExtra >= 15 ? (Math.floor((mExtra - 15) / 255) + 1) : 0;
        if (op + 1 + llExt + ll + 2 + mlExt >= maxOut) return rawFallback();
        out[op++] = ((ll < 15 ? ll : 15) << 4) | (mExtra < 15 ? mExtra : 15);
        if (ll >= 15) {
          let rem = ll - 15;
          while (rem >= 255) { out[op++] = 255; rem -= 255; }
          out[op++] = rem;
        }
        if (ll >= 16) {
          out.set(src.subarray(anchor, anchor + ll), op);
          op += ll;
        } else {
          for (let k = 0; k < ll; k++) out[op++] = src[anchor + k];
        }
        const dist = ip - ref;
        out[op++] = dist & 0xff;
        out[op++] = (dist >>> 8) & 0xff;
        if (mExtra >= 15) {
          let rem = mExtra - 15;
          while (rem >= 255) { out[op++] = 255; rem -= 255; }
          out[op++] = rem;
        }
        ip += ml;
        anchor = ip;
        if (ip < mflimit) {
          const v2 = (src[ip - 2] | (src[ip - 1] << 8) | (src[ip] << 16) | (src[ip + 1] << 24)) >>> 0;
          ht[(Math.imul(v2, 2654435761) >>> 18) & 16383] = ip - 2;
        }
      } else {
        ip++;
      }
    }
    const lastL = n - anchor;
    const lastExt = lastL >= 15 ? (Math.floor((lastL - 15) / 255) + 1) : 0;
    if (op + 1 + lastExt + lastL >= maxOut) return rawFallback();
    out[op++] = (lastL < 15 ? lastL : 15) << 4;
    if (lastL >= 15) {
      let rem = lastL - 15;
      while (rem >= 255) { out[op++] = 255; rem -= 255; }
      out[op++] = rem;
    }
    if (lastL >= 16) {
      out.set(src.subarray(anchor, anchor + lastL), op);
      op += lastL;
    } else {
      for (let k = 0; k < lastL; k++) out[op++] = src[anchor + k];
    }
    return out.subarray(0, op);
  };
  const njDecompress = (src, maxBytes) => {
    if (!(src instanceof Uint8Array) || src.byteLength < 1) return null;
    const cap = (maxBytes && maxBytes > 0) ? maxBytes : 268435456;
    if (src[0] === 0) {
      const raw = src.subarray(1);
      return raw.byteLength <= cap ? raw : null;
    }
    if (src[0] !== 1 || src.byteLength < 5) return null;
    const origLen = new DataView(src.buffer, src.byteOffset, src.byteLength).getUint32(1, true);
    const end = src.byteLength;
    if (origLen > cap) return null;
    /* Exact LZ77 mathematical upper bound: each payload byte expands by at most 255 bytes -> prevents OOM bombs! */
    if (origLen > 0 && (end <= 5 || origLen > (end - 5) * 256 + 32)) return null;
    const out = new Uint8Array(origLen);
    let ip = 5, op = 0;
    while (ip < end) {
      const tok = src[ip++];
      let ll = tok >>> 4;
      if (ll === 15) {
        let done = false;
        while (ip < end) { const b = src[ip++]; ll += b; if (b !== 255) { done = true; break; } }
        if (!done) return null;
      }
      if (ip + ll > end || op + ll > origLen) return null;
      if (ll > 0) {
        out.set(src.subarray(ip, ip + ll), op);
        ip += ll; op += ll;
      }
      if (ip >= end) break;
      if (ip + 2 > end) return null;
      const dist = src[ip] | (src[ip + 1] << 8);
      ip += 2;
      if (dist <= 0 || dist > op) return null;
      let ml = (tok & 0x0f) + 4;
      if ((tok & 0x0f) === 15) {
        let done = false;
        while (ip < end) { const b = src[ip++]; ml += b; if (b !== 255) { done = true; break; } }
        if (!done) return null;
      }
      if (op + ml > origLen) return null;
      let ref = op - dist;
      for (let k = 0; k < ml; k++) out[op++] = out[ref++];
    }
    return op === origLen ? out : null;
  };

  /* ---- Strata 3-Tier NVMe SSD / OPFS / IndexedDB 永続キャッシュ (Expert HeatMap + 連続 Hot-Expert Pack + NJKV2 KV Prefix) ---- */
  const _WIN_RESV_RE = /^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)/i;
  const createSsdTierCache = (opt) => {
    opt = opt || {};
    const ns = String(opt.namespace || 'nanojsllm-strata-v1')
      .replace(/[^a-zA-Z0-9._-]/g, '_')
      .replace(/\.{2,}/g, '_')
      .replace(/^\.+|\.+$/g, '') || 'nanojsllm-strata-v1';
    const _rustNsPfx = (ns && ns !== 'nanojsllm-strata-v1') ? (ns.slice(0, 28) + '__') : '';
    const _fnv1aHex = (str) => {
      let h1 = 0x811c9dc5 >>> 0, h2 = 0x01000193 >>> 0;
      for (let i = 0; i < str.length; i++) {
        const c = str.charCodeAt(i);
        h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
        h2 = Math.imul(h2 ^ (c + i), 0x01000193) >>> 0;
      }
      return h1.toString(16).padStart(8, '0') + h2.toString(16).padStart(8, '0');
    };
    const safeKey = (k, maxLen) => {
      const capLen = maxLen || 120;
      const raw = String(k || 'default');
      let s = raw.replace(/[^a-zA-Z0-9._-]/g, '_').replace(/\.{2,}/g, '_').replace(/^\.+|\.+$/g, '');
      if (!s) s = 'default';
      if (_WIN_RESV_RE.test(s)) s = '_' + s;
      if (s.length > capLen) {
        const dot = s.lastIndexOf('.');
        const ext = (dot > s.length - 8 && dot > 0) ? s.slice(dot) : '';
        const h = _fnv1aHex(raw);
        const keep = Math.max(12, capLen - h.length - ext.length - 1);
        const head = s.slice(0, keep).replace(/\.+$/, '');
        s = head + '-' + h + ext;
      }
      s = s.replace(/^\.+|\.+$/g, '');
      if (!s) s = 'default';
      if (_WIN_RESV_RE.test(s)) s = '_' + s;
      return s;
    };
    const safePrefix = (p) => String(p || '').replace(/[^a-zA-Z0-9._-]/g, '_').replace(/\.{2,}/g, '_').replace(/^\.+/, '').slice(0, 120);
    const _rustKey = (fn) => _rustNsPfx ? safeKey(_rustNsPfx + fn, 160) : fn;
    const isNode = typeof process !== 'undefined' && !!(process.versions && process.versions.node) && typeof require === 'function';
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    const _getRustSsd = () => {
      if (opt.rustSsd && typeof opt.rustSsd.get === 'function') return opt.rustSsd;
      const sh = (typeof globalThis !== 'undefined' && globalThis.__NANO_RUST_SHELL__) || (typeof window !== 'undefined' && window.__NANO_RUST_SHELL__) || null;
      return (sh && sh.ssd && typeof sh.ssd.get === 'function') ? sh.ssd : null;
    };
    const memMap = new Map();
    const _idbSizes = new Map();
    let _resolvedMode = null;
    let _nodeFs = null, _nodePath = null, _nodeDir = null;
    let _idbProm = null;
    let _tmpSeq = 0;

    const _renameAtomic = async (tmp, fp) => {
      const delays = [10, 25, 60, 120];
      for (let attempt = 0; ; attempt++) {
        try {
          await _nodeFs.promises.rename(tmp, fp);
          return;
        } catch (err) {
          const code = err && err.code;
          if (attempt < delays.length && (code === 'EPERM' || code === 'EBUSY' || code === 'EACCES')) {
            await new Promise((r) => setTimeout(r, delays[attempt]));
            continue;
          }
          try { await _nodeFs.promises.unlink(tmp); } catch (_) {}
          throw err;
        }
      }
    };
    const fingerprint = (parsed) => {
      if (!parsed || typeof parsed !== 'object') return 'unknown';
      const md = parsed.meta || {};
      const arch = String(md['general.architecture'] || 'llm').replace(/[^a-zA-Z0-9_-]/g, '');
      const name = String(md['general.name'] || (parsed.source && parsed.source.name) || 'model').replace(/[^a-zA-Z0-9._-]/g, '_').slice(0, 40);
      const bytes = (parsed.source && parsed.source.byteLength) || parsed.bytes || 0;
      const ts = Array.isArray(parsed.tensors) ? parsed.tensors : [];
      const t0 = ts.length ? (ts[0].name + ':' + ts[0].off + ':' + ts[0].nbytes) : '';
      const tN = ts.length > 1 ? (ts[ts.length - 1].name + ':' + ts[ts.length - 1].off + ':' + ts[ts.length - 1].nbytes) : '';
      const h = _fnv1aHex(arch + '|' + name + '|' + bytes + '|' + ts.length + '|' + t0 + '|' + tN);
      return safeKey(arch + '-' + name + '-' + bytes + '-' + h);
    };

    const _initNode = () => {
      if (_nodeDir) return true;
      if (!isNode || opt.backend === 'memory' || opt.preferMemory) return false;
      try {
        _nodeFs = require('fs');
        _nodePath = require('path');
        const os = require('os');
        const base = opt.dir || _nodePath.join(os.homedir ? os.homedir() : os.tmpdir(), '.nanojsllm', ns);
        _nodeFs.mkdirSync(base, { recursive: true });
        _nodeDir = base;
        return true;
      } catch (_) { return false; }
    };
    const _getOpfsDir = async () => {
      if (!isBrowser || opt.backend === 'memory' || opt.preferMemory || opt.backend === 'idb') return null;
      if (typeof navigator === 'undefined' || !navigator.storage || typeof navigator.storage.getDirectory !== 'function') return null;
      try {
        const root = await navigator.storage.getDirectory();
        return await root.getDirectoryHandle(ns, { create: true });
      } catch (_) { return null; }
    };
    const _openIdb = () => {
      if (_idbProm) return _idbProm;
      if (!isBrowser || opt.backend === 'memory' || opt.preferMemory || typeof indexedDB === 'undefined') return Promise.resolve(null);
      _idbProm = new Promise((resolve) => {
        try {
          const req = indexedDB.open(ns + '-idb', 1);
          req.onupgradeneeded = () => {
            const db = req.result;
            if (!db.objectStoreNames.contains('blobs')) db.createObjectStore('blobs');
          };
          req.onsuccess = () => resolve(req.result);
          req.onerror = () => { _idbProm = null; resolve(null); };
          req.onblocked = () => { _idbProm = null; resolve(null); };
        } catch (_) { _idbProm = null; resolve(null); }
      });
      return _idbProm;
    };
    const _detectBackend = async () => {
      if (_resolvedMode) return _resolvedMode;
      if (opt.backend === 'memory' || opt.preferMemory) return (_resolvedMode = 'memory');
      if (opt.backend === 'rust-nvme' || (!opt.backend || opt.backend === 'auto')) {
        const rs = _getRustSsd();
        if (rs) return (_resolvedMode = 'rust-nvme');
      }
      if (isNode && _initNode()) return (_resolvedMode = 'node-fs');
      if (isBrowser) {
        const opfs = await _getOpfsDir();
        if (opfs) return (_resolvedMode = 'opfs');
        const idb = await _openIdb();
        if (idb) return (_resolvedMode = 'idb');
      }
      return (_resolvedMode = 'memory');
    };
    const _idbGet = async (key) => {
      const db = await _openIdb();
      if (!db) return null;
      return await new Promise((resolve) => {
        try {
          const tx = db.transaction('blobs', 'readonly');
          const rq = tx.objectStore('blobs').get(key);
          rq.onsuccess = () => {
            const v = rq.result;
            if (!v) return resolve(null);
            resolve(v instanceof Uint8Array ? v : (v instanceof ArrayBuffer ? new Uint8Array(v) : (ArrayBuffer.isView(v) ? new Uint8Array(v.buffer, v.byteOffset, v.byteLength) : null)));
          };
          rq.onerror = () => resolve(null);
          tx.onabort = () => resolve(null);
        } catch (_) { resolve(null); }
      });
    };
    const _idbPut = async (key, u8) => {
      const db = await _openIdb();
      if (!db) return false;
      const owned = (u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength) ? u8 : u8.slice();
      return await new Promise((resolve) => {
        try {
          const tx = db.transaction('blobs', 'readwrite');
          tx.objectStore('blobs').put(owned, key);
          tx.oncomplete = () => { _idbSizes.set(key, owned.byteLength); resolve(true); };
          tx.onerror = () => resolve(false);
          tx.onabort = () => resolve(false);
        } catch (_) { resolve(false); }
      });
    };
    const _idbDel = async (key) => {
      const db = await _openIdb();
      if (!db) return false;
      return await new Promise((resolve) => {
        try {
          const tx = db.transaction('blobs', 'readwrite');
          tx.objectStore('blobs').delete(key);
          tx.oncomplete = () => { _idbSizes.delete(key); resolve(true); };
          tx.onerror = () => resolve(false);
          tx.onabort = () => resolve(false);
        } catch (_) { resolve(false); }
      });
    };
    const _idbKeys = async () => {
      const db = await _openIdb();
      if (!db) return [];
      return await new Promise((resolve) => {
        try {
          const tx = db.transaction('blobs', 'readonly');
          const rq = tx.objectStore('blobs').getAllKeys();
          rq.onsuccess = () => resolve(Array.isArray(rq.result) ? rq.result.map(String) : []);
          rq.onerror = () => resolve([]);
          tx.onabort = () => resolve([]);
        } catch (_) { resolve([]); }
      });
    };

    const _putBytes = async (fileName, u8) => {
      const fn = safeKey(fileName);
      const mode = await _detectBackend();
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        return rs ? !!(await rs.put(_rustKey(fn), u8 instanceof Uint8Array ? u8 : new Uint8Array(u8))) : false;
      }
      if (mode === 'node-fs') {
        const fp = _nodePath.join(_nodeDir, fn);
        const tmp = fp + '.tmp.' + process.pid + '.' + (++_tmpSeq);
        try {
          await _nodeFs.promises.writeFile(tmp, u8);
          await _renameAtomic(tmp, fp);
          return true;
        } catch (_) {
          try { await _nodeFs.promises.unlink(tmp); } catch (__) {}
          return false;
        }
      }
      if (mode === 'opfs') {
        const d = await _getOpfsDir();
        if (!d) return false;
        const fh = await d.getFileHandle(fn, { create: true });
        const ws = await fh.createWritable();
        try { await ws.write(u8); await ws.close(); return true; }
        catch (_) { try { await ws.abort(); } catch (__) {} return false; }
      }
      if (mode === 'idb') return await _idbPut(fn, u8 instanceof Uint8Array ? u8 : new Uint8Array(u8));
      memMap.set(fn, u8 instanceof Uint8Array ? u8.slice() : new Uint8Array(u8));
      return true;
    };
    const _getBytes = async (fileName) => {
      const fn = safeKey(fileName);
      const mode = await _detectBackend();
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        return rs ? await rs.get(_rustKey(fn)) : null;
      }
      if (mode === 'node-fs') {
        try {
          const b = await _nodeFs.promises.readFile(_nodePath.join(_nodeDir, fn));
          return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
        } catch (_) { return null; }
      }
      if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (!d) return null;
          const fh = await d.getFileHandle(fn);
          const f = await fh.getFile();
          return new Uint8Array(await f.arrayBuffer());
        } catch (_) { return null; }
      }
      if (mode === 'idb') return await _idbGet(fn);
      const v = memMap.get(fn);
      return v ? v.slice() : null;
    };
    const _openRandomSource = async (fileName) => {
      const fn = safeKey(fileName);
      const mode = await _detectBackend();
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        if (!rs) return null;
        try {
          const rfn = _rustKey(fn);
          const st = await rs.stat(rfn);
          if (!st || !st.exists || !(st.byteLength > 0)) return null;
          return {
            byteLength: st.byteLength,
            readSlice: async (off, len) => await rs.range(rfn, off, len),
            close: () => Promise.resolve()
          };
        } catch (_) { return null; }
      }
      if (mode === 'node-fs') {
        const fp = _nodePath.join(_nodeDir, fn);
        try {
          const fh = await _nodeFs.promises.open(fp, 'r');
          const st = await fh.stat();
          return {
            byteLength: st.size,
            readSlice: async (off, len) => {
              const cl = Math.max(0, Math.min(len, st.size - off));
              if (!cl) return new Uint8Array(0);
              const buf = Buffer.allocUnsafe(cl);
              const r = await fh.read(buf, 0, cl, off);
              return new Uint8Array(buf.buffer, buf.byteOffset, r.bytesRead);
            },
            close: () => fh.close().catch(() => {})
          };
        } catch (_) { return null; }
      }
      if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (!d) return null;
          const fh = await d.getFileHandle(fn);
          const f = await fh.getFile();
          return {
            byteLength: f.size,
            readSlice: async (off, len) => new Uint8Array(await f.slice(off, off + len).arrayBuffer()),
            close: () => Promise.resolve()
          };
        } catch (_) { return null; }
      }
      const u8 = await _getBytes(fn);
      if (!u8) return null;
      return {
        byteLength: u8.byteLength,
        readSlice: async (off, len) => u8.subarray(off, Math.min(u8.byteLength, off + len)),
        close: () => Promise.resolve()
      };
    };

    const _modelStem = (modelKey) => {
      let mk = safeKey(modelKey);
      if (mk.length > 72) mk = mk.slice(0, 54).replace(/\.+$/, '') + '-' + _fnv1aHex(String(modelKey || 'default'));
      return mk;
    };

    /* 1. Expert HeatMap + Co-Activation Transition Table (NJHT1 binary) */
    const saveHotness = async (modelKey, profile) => {
      if (!profile || !Array.isArray(profile.layers)) return false;
      const json = new TextEncoder().encode(JSON.stringify({ v: 1, ts: Date.now(), L: profile.L | 0, totalSteps: profile.totalSteps | 0, layers: profile.layers }));
      const out = new Uint8Array(12 + json.byteLength);
      out.set([0x4e, 0x4a, 0x48, 0x54, 0x31, 0x0a, 0, 0], 0);
      new DataView(out.buffer).setUint32(8, json.byteLength, true);
      out.set(json, 12);
      return await _putBytes(_modelStem(modelKey) + '.hotness.bin', out);
    };
    const loadHotness = async (modelKey) => {
      const u8 = await _getBytes(_modelStem(modelKey) + '.hotness.bin');
      if (!u8 || u8.byteLength < 14 || u8[0] !== 0x4e || u8[1] !== 0x4a || u8[2] !== 0x48 || u8[3] !== 0x54 || u8[4] !== 0x31) return null;
      const len = new DataView(u8.buffer, u8.byteOffset, u8.byteLength).getUint32(8, true);
      if (12 + len > u8.byteLength) return null;
      try {
        const obj = JSON.parse(new TextDecoder().decode(u8.subarray(12, 12 + len)));
        return (obj && obj.v === 1 && Array.isArray(obj.layers)) ? obj : null;
      } catch (_) { return null; }
    };

    /* 2. Contiguous Sequential SSD Hot-Expert Pack (NJHOT1: 4KB aligned sequential expert blobs) */
    const writeHotPack = async (modelKey, items, onProgress) => {
      if (!Array.isArray(items) || !items.length) return { ok: false, why: 'empty' };
      const mode = await _detectBackend();
      const indexEntries = Object.create(null);
      let relOff = 0;
      for (let i = 0; i < items.length; i++) {
        const it = items[i];
        const guLen = it.guBytes || 0, gLen = it.gBytes || 0, uLen = it.uBytes || 0, dLen = it.dBytes || 0;
        const tot = guLen + gLen + uLen + dLen;
        if (!(tot > 0)) continue;
        indexEntries[it.l + ':' + it.e] = { o: relOff, gu: guLen, g: gLen, u: uLen, d: dLen, tot: tot };
        relOff += (tot + 4095) & ~4095;
      }
      const hdrJson = new TextEncoder().encode(JSON.stringify({ v: 1, modelKey: safeKey(modelKey), ts: Date.now(), count: Object.keys(indexEntries).length, entries: indexEntries }));
      const dataBase = (16 + hdrJson.byteLength + 4095) & ~4095;
      const header = new Uint8Array(dataBase);
      header.set([0x4e, 0x4a, 0x48, 0x4f, 0x54, 0x31, 0x0a, 0], 0);
      const dv = new DataView(header.buffer);
      dv.setUint32(8, hdrJson.byteLength, true);
      dv.setUint32(12, dataBase, true);
      header.set(hdrJson, 16);
      const fn = safeKey(_modelStem(modelKey) + '.hotpack.bin');
      const padZero = new Uint8Array(4096);
      if (mode === 'node-fs') {
        const fp = _nodePath.join(_nodeDir, fn), tmp = fp + '.tmp.' + process.pid + '.' + (++_tmpSeq);
        const fh = await _nodeFs.promises.open(tmp, 'w');
        try {
          await fh.write(header, 0, header.byteLength, 0);
          let curPos = dataBase;
          for (let i = 0; i < items.length; i++) {
            const it = items[i], rec = indexEntries[it.l + ':' + it.e];
            if (!rec) continue;
            const bufs = await it.readParts();
            let written = 0;
            for (let b = 0; b < bufs.length; b++) {
              const u = bufs[b];
              if (u && u.byteLength) { await fh.write(u, 0, u.byteLength, curPos + written); written += u.byteLength; }
            }
            const aligned = (written + 4095) & ~4095;
            if (aligned > written) await fh.write(padZero, 0, aligned - written, curPos + written);
            curPos += aligned;
            if (onProgress) onProgress({ done: i + 1, total: items.length, bytes: curPos });
          }
          await fh.close();
          await _renameAtomic(tmp, fp);
          return { ok: true, backend: mode, count: Object.keys(indexEntries).length, bytes: curPos };
        } catch (e) {
          try { await fh.close(); } catch (_) {}
          try { await _nodeFs.promises.unlink(tmp); } catch (_) {}
          return bad('hotpack_write');
        }
      }
      if (mode === 'opfs') {
        const d = await _getOpfsDir();
        if (!d) return bad('opfs');
        const fh = await d.getFileHandle(fn, { create: true });
        const ws = await fh.createWritable();
        try {
          await ws.write(header);
          let curPos = dataBase;
          for (let i = 0; i < items.length; i++) {
            const it = items[i], rec = indexEntries[it.l + ':' + it.e];
            if (!rec) continue;
            const bufs = await it.readParts();
            let written = 0;
            for (let b = 0; b < bufs.length; b++) {
              const u = bufs[b];
              if (u && u.byteLength) { await ws.write(u); written += u.byteLength; }
            }
            const aligned = (written + 4095) & ~4095;
            if (aligned > written) await ws.write(padZero.subarray(0, aligned - written));
            curPos += aligned;
            if (onProgress) onProgress({ done: i + 1, total: items.length, bytes: curPos });
          }
          await ws.close();
          return { ok: true, backend: mode, count: Object.keys(indexEntries).length, bytes: curPos };
        } catch (e) {
          try { await ws.abort(); } catch (_) {}
          return bad('hotpack_write');
        }
      }
      /* Rust-NVMe / IDB / Memory compact cap (Rust NVMe up to 512 MB, IDB/Memory <= 192 MB) */
      const totalOut = dataBase + relOff;
      const maxCapB = mode === 'rust-nvme' ? 536870912 : 201326592;
      if (totalOut > maxCapB) return bad('hotpack_too_large_for_' + mode);
      const full = new Uint8Array(totalOut);
      full.set(header, 0);
      let curPos = dataBase;
      for (let i = 0; i < items.length; i++) {
        const it = items[i], rec = indexEntries[it.l + ':' + it.e];
        if (!rec) continue;
        const bufs = await it.readParts();
        let written = 0;
        for (let b = 0; b < bufs.length; b++) {
          const u = bufs[b];
          if (u && u.byteLength) { full.set(u, curPos + written); written += u.byteLength; }
        }
        curPos += (written + 4095) & ~4095;
        if (onProgress) onProgress({ done: i + 1, total: items.length, bytes: curPos });
      }
      const ok = await _putBytes(fn, full);
      return ok ? { ok: true, backend: mode, count: Object.keys(indexEntries).length, bytes: totalOut } : bad('hotpack_write');
    };
    const openHotPack = async (modelKey) => {
      const src = await _openRandomSource(_modelStem(modelKey) + '.hotpack.bin');
      if (!src || src.byteLength < 32) { if (src && src.close) await src.close(); return null; }
      try {
        const head16 = await src.readSlice(0, 16);
        if (head16.byteLength < 16 || head16[0] !== 0x4e || head16[1] !== 0x4a || head16[2] !== 0x48 || head16[3] !== 0x4f || head16[4] !== 0x54 || head16[5] !== 0x31) {
          await src.close(); return null;
        }
        const dv = new DataView(head16.buffer, head16.byteOffset, head16.byteLength);
        const hLen = dv.getUint32(8, true), dataBase = dv.getUint32(12, true);
        if (!hLen || 16 + hLen > dataBase || dataBase > src.byteLength) { await src.close(); return null; }
        const hRaw = await src.readSlice(16, hLen);
        const meta = JSON.parse(new TextDecoder().decode(hRaw));
        if (!meta || meta.v !== 1 || !meta.entries) { await src.close(); return null; }
        const entries = meta.entries;
        const has = (l, e) => Object.prototype.hasOwnProperty.call(entries, l + ':' + e);
        const readExpert = async (l, e) => {
          const rec = entries[l + ':' + e];
          if (!rec) return null;
          const raw = await src.readSlice(dataBase + rec.o, rec.tot);
          if (!raw || raw.byteLength < rec.tot) return null;
          let p = 0;
          const gu = rec.gu ? raw.subarray(p, p += rec.gu) : null;
          const g = rec.g ? raw.subarray(p, p += rec.g) : null;
          const u = rec.u ? raw.subarray(p, p += rec.u) : null;
          const d = rec.d ? raw.subarray(p, p += rec.d) : null;
          return { gu: gu, g: g, u: u, d: d, buf: raw };
        };
        const readExpertsCoalesced = async (l, expIds) => {
          const found = [];
          for (let i = 0; i < expIds.length; i++) {
            const e = expIds[i], rec = entries[l + ':' + e];
            if (rec) found.push({ e: e, rec: rec });
          }
          if (!found.length) return null;
          found.sort((a, b) => a.rec.o - b.rec.o);
          const spans = [];
          let cur = [found[0]], s0 = found[0].rec.o, s1 = s0 + found[0].rec.tot;
          for (let i = 1; i < found.length; i++) {
            const f = found[i], o2 = f.rec.o, e2 = o2 + f.rec.tot;
            if (o2 - s1 <= 1048576 && e2 - s0 <= 67108864) { cur.push(f); s1 = e2; }
            else { spans.push({ s0: s0, len: s1 - s0, list: cur }); cur = [f]; s0 = o2; s1 = e2; }
          }
          spans.push({ s0: s0, len: s1 - s0, list: cur });
          const bufs = await Promise.all(spans.map((sp) => src.readSlice(dataBase + sp.s0, sp.len)));
          const out = new Map();
          for (let si = 0; si < spans.length; si++) {
            const sp = spans[si], buf = bufs[si];
            for (let j = 0; j < sp.list.length; j++) {
              const f = sp.list[j], rec = f.rec;
              let p = rec.o - sp.s0;
              const gu = rec.gu ? buf.subarray(p, p += rec.gu) : null;
              const g = rec.g ? buf.subarray(p, p += rec.g) : null;
              const u = rec.u ? buf.subarray(p, p += rec.u) : null;
              const d = rec.d ? buf.subarray(p, p += rec.d) : null;
              out.set(f.e, { gu: gu, g: g, u: u, d: d });
            }
          }
          return { map: out, bufs: bufs };
        };
        return {
          modelKey: meta.modelKey,
          count: meta.count || Object.keys(entries).length,
          byteLength: src.byteLength,
          has: has,
          readExpert: readExpert,
          readExpertsCoalesced: readExpertsCoalesced,
          close: () => src.close()
        };
      } catch (_) {
        try { await src.close(); } catch (__) {}
        return null;
      }
    };

    /* 3. Persistent NJKV1/NJKV2 KV-Cache Prefix Snapshot on SSD/OPFS/IDB (Collision-Free Keying + GC) */
    const _kvModelPrefix = (modelKey) => _modelStem(modelKey);
    const _kvFileName = (modelKey, tag) => {
      const mk = _kvModelPrefix(modelKey);
      const rawTag = String(tag || 'default');
      const cleanTag = safeKey(rawTag);
      const maxTag = Math.max(20, 112 - mk.length);
      const tg = cleanTag.length <= maxTag
        ? cleanTag
        : (cleanTag.slice(0, Math.max(4, maxTag - 17)).replace(/\.+$/, '') + '-' + _fnv1aHex(rawTag));
      return mk + '.kv.' + tg + '.bin';
    };
    const saveKvPrefix = async (modelKey, tag, blobU8) => {
      if (!(blobU8 instanceof Uint8Array) || !blobU8.byteLength) return false;
      return await _putBytes(_kvFileName(modelKey, tag), blobU8);
    };
    const loadKvPrefix = async (modelKey, tag) => _getBytes(_kvFileName(modelKey, tag));
    const deleteKvPrefix = async (modelKey, tag) => _delBytes(_kvFileName(modelKey, tag));
    const listKvPrefixes = async (modelKey) => {
      const pfx = modelKey ? (_kvModelPrefix(modelKey) + '.kv.') : '';
      const all = await listKeys(pfx);
      const out = [];
      for (let i = 0; i < all.length; i++) {
        const x = all[i];
        if (!x.name.includes('.kv.') || !x.name.endsWith('.bin')) continue;
        const ki = x.name.indexOf('.kv.');
        const tag = x.name.slice(ki + 4, -4);
        out.push({ tag: tag, name: x.name, bytes: x.bytes });
      }
      return out;
    };
    /* 4. Generic Atomic SSD Blob / JSON Persistence (for SSD-Backed Multi-Agent State & Scratchpads) */
    const _delBytes = async (fileName) => {
      const fn = safeKey(fileName);
      const mode = await _detectBackend();
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        return (rs && typeof rs.del === 'function') ? !!(await rs.del(_rustKey(fn))) : false;
      }
      if (mode === 'node-fs') {
        try { await _nodeFs.promises.unlink(_nodePath.join(_nodeDir, fn)); return true; }
        catch (_) { return false; }
      }
      if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (!d) return false;
          await d.removeEntry(fn);
          return true;
        } catch (_) { return false; }
      }
      if (mode === 'idb') return await _idbDel(fn);
      return memMap.delete(fn);
    };
    const putBlob = async (key, data) => {
      const u8 = data instanceof Uint8Array ? data : (typeof data === 'string' ? new TextEncoder().encode(data) : new Uint8Array(data || 0));
      return await _putBytes(key, u8);
    };
    const getBlob = async (key) => await _getBytes(key);
    const deleteBlob = async (key) => await _delBytes(key);
    const putJson = async (key, obj) => {
      const u8 = new TextEncoder().encode(JSON.stringify(obj));
      return await _putBytes(key, u8);
    };
    const getJson = async (key) => {
      const u8 = await _getBytes(key);
      if (!u8 || !u8.byteLength) return null;
      try { return JSON.parse(new TextDecoder().decode(u8)); }
      catch (_) { return null; }
    };
    const listKeys = async (prefix) => {
      const pfx = prefix ? safePrefix(prefix) : '';
      const mode = await _detectBackend();
      const out = [];
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        if (rs && typeof rs.list === 'function') {
          try {
            const rpfx = _rustNsPfx + pfx;
            const arr = await rs.list(rpfx);
            if (Array.isArray(arr)) {
              return arr.map((x) => {
                let nm = String(x.name || '');
                if (_rustNsPfx && nm.startsWith(_rustNsPfx)) nm = nm.slice(_rustNsPfx.length);
                return { name: nm, bytes: Number(x.bytes || 0) };
              });
            }
          } catch (_) {}
        }
        return out;
      }
      if (mode === 'node-fs') {
        try {
          const names = await _nodeFs.promises.readdir(_nodeDir);
          for (let i = 0; i < names.length; i++) {
            const nm = names[i];
            if (nm.includes('.tmp.') || (pfx && !nm.startsWith(pfx))) continue;
            const st = await _nodeFs.promises.stat(_nodePath.join(_nodeDir, nm)).catch(() => null);
            if (st && st.isFile()) out.push({ name: nm, bytes: st.size });
          }
        } catch (_) {}
      } else if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (d) for await (const [nm, h] of d.entries()) {
            if (h.kind === 'file' && (!pfx || nm.startsWith(pfx))) {
              const f = await h.getFile();
              out.push({ name: nm, bytes: f.size });
            }
          }
        } catch (_) {}
      } else if (mode === 'idb') {
        const ks = await _idbKeys();
        for (let i = 0; i < ks.length; i++) {
          if (pfx && !ks[i].startsWith(pfx)) continue;
          let b = _idbSizes.get(ks[i]);
          if (b == null) { const v = await _idbGet(ks[i]); b = v ? v.byteLength : 0; _idbSizes.set(ks[i], b); }
          out.push({ name: ks[i], bytes: b });
        }
      } else {
        for (const [nm, v] of memMap.entries()) {
          if (pfx && !nm.startsWith(pfx)) continue;
          out.push({ name: nm, bytes: v.byteLength });
        }
      }
      out.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
      return out;
    };
    const stats = async () => {
      const mode = await _detectBackend();
      const files = [];
      let totalBytes = 0;
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        try {
          const st = rs ? await rs.stats() : null;
          return { backend: mode, files: [], count: st ? (st.count || 0) : 0, totalBytes: st ? (st.totalBytes || 0) : 0 };
        } catch (_) { return { backend: mode, files: [], count: 0, totalBytes: 0 }; }
      }
      if (mode === 'node-fs') {
        try {
          const names = await _nodeFs.promises.readdir(_nodeDir);
          for (let i = 0; i < names.length; i++) {
            if (names[i].includes('.tmp.')) continue;
            const st = await _nodeFs.promises.stat(_nodePath.join(_nodeDir, names[i]));
            if (st.isFile()) { files.push({ name: names[i], bytes: st.size }); totalBytes += st.size; }
          }
        } catch (_) {}
      } else if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (d) for await (const [nm, h] of d.entries()) {
            if (h.kind === 'file') { const f = await h.getFile(); files.push({ name: nm, bytes: f.size }); totalBytes += f.size; }
          }
        } catch (_) {}
      } else if (mode === 'idb') {
        const ks = await _idbKeys();
        for (let i = 0; i < ks.length; i++) {
          let b = _idbSizes.get(ks[i]);
          if (b == null) { const v = await _idbGet(ks[i]); b = v ? v.byteLength : 0; _idbSizes.set(ks[i], b); }
          files.push({ name: ks[i], bytes: b }); totalBytes += b;
        }
      } else {
        for (const [nm, v] of memMap.entries()) { files.push({ name: nm, bytes: v.byteLength }); totalBytes += v.byteLength; }
      }
      return { backend: mode, files: files, count: files.length, totalBytes: totalBytes };
    };
    const clear = async (modelKey) => {
      const pfx = modelKey ? (safeKey(modelKey) + '.') : '';
      const stemPfx = modelKey ? (_modelStem(modelKey) + '.') : '';
      const matchPfx = (nm) => !pfx || nm.startsWith(pfx) || (stemPfx && nm.startsWith(stemPfx));
      const mode = await _detectBackend();
      let removed = 0;
      if (mode === 'rust-nvme') {
        const rs = _getRustSsd();
        try {
          if (rs && typeof rs.list === 'function' && typeof rs.del === 'function') {
            const arr = await rs.list(_rustNsPfx);
            let rm = 0;
            for (let i = 0; i < arr.length; i++) {
              const nm = String(arr[i].name || '');
              /* Default namespace must NEVER wipe isolated custom namespaces (`<ns>__<key>`) */
              if (!_rustNsPfx && nm.includes('__')) continue;
              const un = (_rustNsPfx && nm.startsWith(_rustNsPfx)) ? nm.slice(_rustNsPfx.length) : nm;
              if (matchPfx(un) && await rs.del(nm)) rm++;
            }
            return { ok: true, removed: rm };
          }
          const cr = rs ? await rs.clear() : null;
          return { ok: true, removed: cr ? (cr.removed || 0) : 0 };
        } catch (_) { return { ok: true, removed: 0 }; }
      }
      if (mode === 'node-fs') {
        try {
          const names = await _nodeFs.promises.readdir(_nodeDir);
          for (let i = 0; i < names.length; i++) {
            if (matchPfx(names[i])) {
              try { await _nodeFs.promises.unlink(_nodePath.join(_nodeDir, names[i])); removed++; } catch (_) {}
            }
          }
        } catch (_) {}
      } else if (mode === 'opfs') {
        try {
          const d = await _getOpfsDir();
          if (d) for await (const [nm] of d.entries()) {
            if (matchPfx(nm)) {
              try { await d.removeEntry(nm); removed++; } catch (_) {}
            }
          }
        } catch (_) {}
      } else if (mode === 'idb') {
        const ks = await _idbKeys();
        for (let i = 0; i < ks.length; i++) {
          if (matchPfx(ks[i]) && await _idbDel(ks[i])) removed++;
        }
      } else {
        for (const nm of Array.from(memMap.keys())) {
          if (matchPfx(nm) && memMap.delete(nm)) removed++;
        }
      }
      return { ok: true, removed: removed };
    };
    return {
      backend: async () => await _detectBackend(),
      supported: () => isNode || isBrowser,
      fingerprint: fingerprint,
      saveHotness: saveHotness,
      loadHotness: loadHotness,
      writeHotPack: writeHotPack,
      openHotPack: openHotPack,
      saveKvPrefix: saveKvPrefix,
      loadKvPrefix: loadKvPrefix,
      deleteKvPrefix: deleteKvPrefix,
      listKvPrefixes: listKvPrefixes,
      putBlob: putBlob,
      getBlob: getBlob,
      deleteBlob: deleteBlob,
      putJson: putJson,
      getJson: getJson,
      listKeys: listKeys,
      stats: stats,
      clear: clear
    };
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

  /* ---- マルチシャード GGUF / Safetensors ストリーミング統合 (順序自動正規化・段階ステージング・欠損検知・1MB 仮想ガード境界付きゼロコピー仮想アドレス空間) ---- */
  const _SHARD_RE = /^(.*?)[-_](\d{3,6})-of-(\d{3,6})\.(gguf|ppuf|safetensors|photon)$/i;
  const groupShards = (files, pendingMap) => {
    const list = files && typeof files.length === 'number' ? Array.from(files) : [];
    const map = pendingMap instanceof Map ? pendingMap : new Map();
    const ready = [];
    for (let i = 0; i < list.length; i++) {
      const f = list[i];
      if (!f) continue;
      const rawName = typeof f.name === 'string' ? f.name.replace(/^.*[\\/]/, '') : '';
      const m = rawName ? _SHARD_RE.exec(rawName) : null;
      if (!m) {
        ready.push({ shards: [f], sharded: false, displayName: rawName || 'model' });
        continue;
      }
      const idx = parseInt(m[2], 10), tot = parseInt(m[3], 10);
      if (!(idx >= 1 && tot >= 1 && idx <= tot)) {
        ready.push({ shards: [f], sharded: false, displayName: rawName });
        continue;
      }
      if (tot === 1) {
        ready.push({ shards: [f], sharded: false, displayName: rawName });
        continue;
      }
      const baseName = m[1] + '.' + m[4];
      const key = baseName.toLowerCase();
      let grp = map.get(key);
      if (!grp || grp.total !== tot) {
        grp = { baseName: baseName, ext: m[4], padLen: m[2].length, total: tot, byIdx: new Map() };
        map.set(key, grp);
      }
      grp.byIdx.set(idx, f);
      if (grp.byIdx.size === tot) {
        const ordered = new Array(tot);
        for (let k = 1; k <= tot; k++) ordered[k - 1] = grp.byIdx.get(k);
        map.delete(key);
        ready.push({ shards: ordered, sharded: true, baseName: baseName, displayName: baseName + ' (' + tot + ' shards)' });
      }
    }
    const pending = [];
    for (const [key, grp] of map.entries()) {
      const missing = [];
      for (let k = 1; k <= grp.total; k++) {
        if (!grp.byIdx.has(k)) missing.push(String(k).padStart(grp.padLen, '0') + '-of-' + String(grp.total).padStart(grp.padLen, '0'));
      }
      pending.push({ key: key, baseName: grp.baseName, got: grp.byIdx.size, total: grp.total, missing: missing });
    }
    return { ready: ready, pending: pending };
  };
  const extractDropFiles = async (dt) => {
    if (!dt) return [];
    const direct = Array.from(dt.files || []);
    const items = dt.items ? Array.from(dt.items) : [];
    const entries = [];
    let hasDir = false;
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      const ent = it && typeof it.webkitGetAsEntry === 'function' ? it.webkitGetAsEntry() : null;
      if (ent) {
        entries.push(ent);
        if (ent.isDirectory) hasDir = true;
      }
    }
    if (!hasDir) return direct;
    const out = [];
    const walk = async (entry) => {
      if (!entry) return;
      if (entry.isFile) {
        const f = await new Promise((res) => entry.file(res, () => res(null)));
        if (f) out.push(f);
      } else if (entry.isDirectory && typeof entry.createReader === 'function') {
        const reader = entry.createReader();
        while (true) {
          const batch = await new Promise((res) => reader.readEntries(res, () => res([])));
          if (!batch || !batch.length) break;
          for (let j = 0; j < batch.length; j++) await walk(batch[j]);
        }
      }
    };
    for (let i = 0; i < entries.length; i++) await walk(entries[i]);
    return out.length ? out : direct;
  };
  const resolveShardOrder = (shards) => {
    const list = shards && typeof shards.length === 'number' ? Array.from(shards) : null;
    if (!list || !list.length) return bad('input');
    const tagged = [];
    let hasPattern = false, expCount = 0, baseKey = null;
    for (let i = 0; i < list.length; i++) {
      const it = list[i];
      if (!it) return bad('input');
      const rawName = typeof it.name === 'string' ? it.name.replace(/^.*[\\/]/, '') : '';
      const m = rawName ? _SHARD_RE.exec(rawName) : null;
      if (m) {
        hasPattern = true;
        const pfx = (m[1] + '.' + m[4]).toLowerCase();
        const idx = parseInt(m[2], 10), tot = parseInt(m[3], 10);
        if (!(idx >= 1 && tot >= 1 && idx <= tot)) return bad('shard_index:' + rawName);
        if (baseKey === null) { baseKey = pfx; expCount = tot; }
        else if (baseKey !== pfx || expCount !== tot) return bad('mixed_shards');
        tagged.push({ item: it, idx: idx, name: rawName });
      } else {
        tagged.push({ item: it, idx: 0, name: rawName });
      }
    }
    if (!hasPattern) return { ok: true, ordered: list, expectedCount: list.length, named: false };
    if (tagged.some((x) => x.idx === 0)) return bad('mixed_shards');
    tagged.sort((a, b) => a.idx - b.idx);
    const seen = new Set();
    for (let i = 0; i < tagged.length; i++) {
      if (seen.has(tagged[i].idx)) return bad('dup_shard:' + tagged[i].idx);
      seen.add(tagged[i].idx);
    }
    for (let k = 1; k <= expCount; k++) {
      if (!seen.has(k)) return bad('missing_shard:' + k + '/' + expCount);
    }
    return { ok: true, ordered: tagged.map((x) => x.item), expectedCount: expCount, named: true };
  };

  const parseShardedStream = async (shards, opts) => {
    try {
      const ord = resolveShardOrder(shards);
      if (!ord.ok) return ord;
      const ordered = ord.ordered, nShards = ordered.length;
      if (nShards === 1) return parseStream(ordered[0], opts);
      const parsed = new Array(nShards);
      for (let i = 0; i < nShards; i++) {
        const s = ordered[i];
        const sz = (s && typeof s.size === 'number') ? s.size : ((s && typeof s.byteLength === 'number') ? s.byteLength : 0);
        const sOpt = Object.assign({}, opts || {}, { allowPartialShards: true });
        if (sz > 0 && (!sOpt.maxBytes || sOpt.maxBytes < sz + 1024)) sOpt.maxBytes = sz + 1024;
        const p = (s && typeof s === 'object' && s.ok === true && s.streaming && s.source) ? s : await parseStream(s, sOpt);
        if (!p || !p.ok) return p || bad('shard:' + i);
        if (i > 0 && p.kind !== parsed[0].kind) return bad('mixed_shards');
        parsed[i] = p;
      }
      const meta = Object.create(null);
      for (let i = 0; i < nShards; i++) {
        for (const k in parsed[i].meta) if (!(k in meta)) meta[k] = parsed[i].meta[k];
      }
      const metaSplitCnt = typeof meta['split.count'] === 'number' ? (meta['split.count'] | 0) : 0;
      if (metaSplitCnt > 0 && metaSplitCnt !== nShards && !(opts && opts.allowPartialShards)) {
        return bad('missing_shard:' + nShards + '/' + metaSplitCnt);
      }
      /* シャード間に 1MB の仮想ガード間隔を置くことで _prefetchLayerSlabs (閾値 512KB) がシャード境界を跨ぐ単一 I/O を発行しないことを構造保証 */
      const GUARD_GAP = 1048576;
      const bases = new Float64Array(nShards), ends = new Float64Array(nShards);
      const ts = [], by = Object.create(null);
      let vCursor = 0, totalPhysBytes = 0, dataBytes = 0, allRun = true;
      for (let i = 0; i < nShards; i++) {
        const p = parsed[i], pLen = p.source.byteLength;
        bases[i] = vCursor;
        ends[i] = vCursor + pLen;
        totalPhysBytes += pLen;
        for (let j = 0; j < p.tensors.length; j++) {
          const t = p.tensors[j];
          if (t.name in by) return bad('dup');
          const entry = Object.assign({}, t, { off: vCursor + t.off, _localOff: t.off, _shard: i });
          ts.push(entry);
          by[entry.name] = entry;
          dataBytes += entry.nbytes;
          if (!entry.run) allRun = false;
        }
        vCursor = ends[i] + GUARD_GAP;
      }
      const metaSplitTensors = typeof meta['split.tensors.count'] === 'number' ? (meta['split.tensors.count'] | 0) : 0;
      if (metaSplitTensors > 0 && metaSplitTensors !== ts.length && !(opts && opts.allowPartialShards)) {
        return bad('missing_tensors:' + ts.length + '/' + metaSplitTensors);
      }
      const findShard = (vOff) => {
        let lo = 0, hi = nShards - 1;
        while (lo <= hi) {
          const mid = (lo + hi) >> 1;
          if (vOff < bases[mid]) hi = mid - 1;
          else if (vOff >= ends[mid]) lo = mid + 1;
          else return mid;
        }
        return -1;
      };
      const vSource = {
        byteLength: totalPhysBytes,
        virtualByteLength: vCursor,
        shards: nShards,
        readSlice: async (vOff, len) => {
          if (!(len > 0)) return new Uint8Array(0);
          const si = findShard(vOff);
          if (si < 0) throw new Error('NanoJSLLM: virtual shard offset out of range');
          const localOff = vOff - bases[si];
          const avail = ends[si] - vOff;
          if (len <= avail) return parsed[si].source.readSlice(localOff, len);
          throw new Error('NanoJSLLM: slice crosses virtual shard guard boundary');
        }
      };
      const out = {
        ok: true,
        kind: parsed[0].kind,
        streaming: true,
        sharded: true,
        shards: nShards,
        shardGuardGap: GUARD_GAP,
        meta: meta,
        tensors: ts,
        by: by,
        u8: null,
        bytes: totalPhysBytes,
        dataBytes: dataBytes,
        run: allRun,
        source: vSource,
        readTensor: async (name) => {
          const t = typeof name === 'string' ? by[name] : name;
          if (!t) return null;
          return parsed[t._shard].source.readSlice(t._localOff, t.nbytes);
        },
        readTensorF32: async (name) => {
          const t = typeof name === 'string' ? by[name] : name;
          if (!t || !t.run) return null;
          const raw = await parsed[t._shard].source.readSlice(t._localOff, t.nbytes);
          const tmp = Object.assign({}, t, { off: 0, _u8: raw });
          return toF32({ ok: true, u8: raw, by: { [t.name]: tmp } }, t.name);
        }
      };
      return out;
    } catch (e) {
      return bad('error');
    }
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
    /* vocabSize 既知時は 1-pass で直接展開し二重走査を排除 */
    if (vocabSize && vocabSize > 0) {
      const tokens = new Array(vocabSize), scores = new Float32Array(vocabSize);
      let cursor = 4;
      for (let i = 0; i < vocabSize; i++) {
        if (cursor + 8 > u8.length) return bad('tok_short');
        scores[i] = dv.getFloat32(cursor, true);
        const sz = dv.getInt32(cursor + 4, true);
        if (sz < 0 || sz > maxLen * 4 || cursor + 8 + sz > u8.length) return bad('tok_entry');
        tokens[i] = utf8Soft(u8.subarray(cursor + 8, cursor + 8 + sz)).s;
        cursor += 8 + sz;
      }
      return { ok: true, maxTokenLength: maxLen, vocabSize: vocabSize, tokens: tokens, scores: scores };
    }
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

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJkODNiNDVlMWVmMWVjYTIyZmFmOTc5ZjU5YTA3NzgwNSIsImNvbnRlbnRfc2hhMjU2IjoiOTYzNjlhMDIxOTM4Y2I3Y2IwNWViNDg2OTgzMTM4YTU1MDA3ZGUzZDg2ZTdlYzk0ZTFhZTY5MTU0ODdkYzc1MyIsImZpbGUiOiJzcmMvcGFyc2VyLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiMGI0ZTdjYTQ4NzNlMjJjMzQxMmU5MmQyY2JiMTdhZDE2YjVjZTY0NTkyNjRiOGM2M2E4ZDc4YjQ3MjJmNmEwMCIsInNpZ25hdHVyZSI6IjE4MDZlYzAzOGFiMDI2NzUxMmRmZjVmYTBhOTJhYjY3MTFhZmRmYmIwZDE5NzA2ZDJkNGZjY2EyOGM2YmIxNDRhMTNmY2RiMzA4NmRiNzE1NmYzZDFjZjgxNzM2MWZiMTA4ZjI2MGQwNTE3OTExODE4NDFkZWUxNjQ4ZTU2NjBlIn0 */
