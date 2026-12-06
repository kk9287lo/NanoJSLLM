  const TY = {
    F32: { b: 4, run: 1 }, F16: { b: 2, run: 1 }, BF16: { b: 2, run: 1 }, I8: { b: 1, run: 1 },
    Q8_0: { blk: 32, bb: 34, run: 1 }, Q4_0: { blk: 32, bb: 18, run: 1 }, I2_S: { blk: 4, bb: 1, run: 1 },
    /* 読めるが 動かせない(形と 大きさだけ) */
    F64: { b: 8 }, I16: { b: 2 }, I32: { b: 4 }, I64: { b: 8 }, U8: { b: 1 }, U16: { b: 2 }, U32: { b: 4 }, U64: { b: 8 }, BOOL: { b: 1 },
    F8_E4M3: { b: 1 }, F8_E5M2: { b: 1 },
    Q4_1: { blk: 32, bb: 20, run: 1 }, Q5_0: { blk: 32, bb: 22, run: 1 }, Q5_1: { blk: 32, bb: 24, run: 1 }, Q8_1: { blk: 32, bb: 36 },
    Q2_K: { blk: 256, bb: 84, run: 1 }, Q3_K: { blk: 256, bb: 110, run: 1 }, Q4_K: { blk: 256, bb: 144, run: 1 }, Q5_K: { blk: 256, bb: 176, run: 1 }, Q6_K: { blk: 256, bb: 210, run: 1 }, Q8_K: { blk: 256, bb: 292, run: 1 },
    IQ2_XXS: { blk: 256, bb: 66 }, IQ2_XS: { blk: 256, bb: 74 }, IQ3_XXS: { blk: 256, bb: 98 }, IQ1_S: { blk: 256, bb: 50 },
    IQ4_NL: { blk: 32, bb: 18, run: 1 }, IQ3_S: { blk: 256, bb: 110 }, IQ2_S: { blk: 256, bb: 82 }, IQ4_XS: { blk: 256, bb: 136, run: 1 },
    IQ1_M: { blk: 256, bb: 56 },
    TQ1_0: { blk: 256, bb: 54, run: 1 }, TQ2_0: { blk: 256, bb: 66, run: 1 }, MXFP4: { blk: 32, bb: 17, run: 1 },
    Q2_0_g64: { blk: 64, bb: 18, run: 1 },
    PTQ1_0: { blk: 128, bb: 28, run: 1 },
  };
  const KVALUES_IQ4NL = new Int8Array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]);
  const KVALUES_MXFP4 = new Int8Array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);
  const E8M0_HALF = new Float32Array(256);
  { E8M0_HALF[0] = Math.pow(2, -128); E8M0_HALF[1] = Math.pow(2, -127); for (let e = 2; e < 256; e++) E8M0_HALF[e] = Math.pow(2, e - 128); }
  const PTQ1_LUT = new Int8Array(256 * 5);
  { const p3 = [1, 3, 9, 27, 81]; for (let b = 0; b < 256; b++) for (let n = 0; n < 5; n++) PTQ1_LUT[b * 5 + n] = ((((b * p3[n]) & 255) * 3) >> 8) - 1; }
  /* safepensor の 型の 名前(safetensors と 同じ 綴り) */
  const ST_TY = { F32: 1, F16: 1, BF16: 1, I8: 1, F64: 1, I16: 1, I32: 1, I64: 1, U8: 1, U16: 1, U32: 1, U64: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1 };
  /* ppuf の 型の 番号(GGUF と 同じ 番号) */
  const PP_TY = { 0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 36: 'I2_S', 39: 'MXFP4', 42: 'Q2_0_g64', 143: 'PTQ1_0' };
  const PP_NUM = {}; for (const k in PP_TY) PP_NUM[PP_TY[k]] = k | 0;
  const LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  const bad = (why, at) => ({ ok: false, why: why, at: at === undefined ? -1 : at });
  const isInt = (v) => typeof v === 'number' && Number.isInteger(v);

  /* ---- 字(UTF-8)。壊れた 字は 読まない ---- */
  let TD = null;
  try { TD = new TextDecoder('utf-8', { fatal: true }); } catch (e) { TD = null; }
  const utf8 = (u8) => {
    if (TD) return TD.decode(u8);   /* 壊れて いれば 投げる=呼ぶ 側で 受ける */
    let s = '', i = 0;
    while (i < u8.length) {
      const c = u8[i++];
      if (c < 0x80) { s += String.fromCharCode(c); continue; }
      const n = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : -1;
      if (n < 0 || c >= 0xf8 || i + n > u8.length) throw new Error('utf8');
      let cp = c & (0x3f >> n);
      for (let k = 0; k < n; k++) { const d = u8[i++]; if ((d & 0xc0) !== 0x80) throw new Error('utf8'); cp = (cp << 6) | (d & 0x3f); }
      if (cp > 0x10ffff) throw new Error('utf8');
      s += String.fromCodePoint(cp);
    }
    return s;
  };

  /* ---- 半精度 → 単精度(表は 初めて 使う 時に 1 回だけ 作る=256KB) ---- */
  let F16T = null;
  const h2f = (h) => {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * m * 5.960464477539063e-8;
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  };
  const f16tab = () => { if (!F16T) { F16T = new Float32Array(65536); for (let h = 0; h < 65536; h++) F16T[h] = h2f(h); } return F16T; };
  const BF_U = new Uint32Array(1), BF_F = new Float32Array(BF_U.buffer);
  const bf2f = (h) => { BF_U[0] = (h & 0xffff) << 16; return BF_F[0]; };
  const f2h = (v) => {
    BF_F[0] = v;
    const x = BF_U[0], s = (x >> 16) & 0x8000, e = ((x >> 23) & 0xff) - 112, m = x & 0x7fffff;
    if (e <= 0) {
      if (e < -10) return s;
      const sig = (m | 0x800000) >> (1 - e);
      return s | ((sig + 0x1000 + ((sig >> 13) & 1)) >> 13);
    }
    if (e === 143) return m ? (s | 0x7e00) : (s | 0x7c00);
    const r = m + 0x1000 + ((m >> 13) & 1);
    if (r & 0x800000) { return e + 1 >= 31 ? (s | 0x7c00) : (s | ((e + 1) << 10)); }
    if (e >= 31) return s | 0x7c00;
    return s | (e << 10) | (r >> 13);
  };
  const f2bf = (v) => { BF_F[0] = v; return (BF_U[0] >>> 16) & 0xffff; };
  let CRC_T = null;
  const crc32 = (u8) => {
    if (!CRC_T) {
      CRC_T = new Uint32Array(256);
      for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        CRC_T[i] = c >>> 0;
      }
    }
    let c = 0xffffffff;
    for (let i = 0; i < u8.length; i++) c = CRC_T[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const encodeTensorTo = (dtype, f32, dstU8, dstOff) => {
    const n = f32.length;
    if (dtype === 'F32') {
      if (LE) { dstU8.set(new Uint8Array(f32.buffer, f32.byteOffset, n * 4), dstOff); return n * 4; }
      const dv = new DataView(dstU8.buffer, dstU8.byteOffset + dstOff, n * 4);
      for (let i = 0; i < n; i++) dv.setFloat32(i * 4, f32[i], true);
      return n * 4;
    }
    if (dtype === 'F16' || dtype === 'BF16') {
      const fn = dtype === 'F16' ? f2h : f2bf;
      for (let i = 0; i < n; i++) { const h = fn(f32[i]); dstU8[dstOff + i * 2] = h & 0xff; dstU8[dstOff + i * 2 + 1] = h >> 8; }
      return n * 2;
    }
    if (dtype === 'Q8_0') {
      const nb = n / 32;
      for (let b = 0; b < nb; b++) {
        const qo = b * 32, bo = dstOff + b * 34;
        let amax = 0;
        for (let j = 0; j < 32; j++) { const a = Math.abs(f32[qo + j]); if (a > amax) amax = a; }
        const d = amax / 127, id = d ? 127 / amax : 0, h = f2h(d);
        dstU8[bo] = h & 0xff; dstU8[bo + 1] = h >> 8;
        for (let j = 0; j < 32; j++) {
          let q = Math.round(f32[qo + j] * id);
          if (q > 127) q = 127; else if (q < -127) q = -127;
          dstU8[bo + 2 + j] = q & 0xff;
        }
      }
      return nb * 34;
    }
    if (dtype === 'Q4_0') {
      const nb = n / 32;
      for (let b = 0; b < nb; b++) {
        const qo = b * 32, bo = dstOff + b * 18;
        let amax = 0, maxv = 0;
        for (let j = 0; j < 32; j++) { const v = f32[qo + j], a = Math.abs(v); if (a > amax) { amax = a; maxv = v; } }
        const d = maxv / -8, id = d ? 1 / d : 0, h = f2h(d);
        dstU8[bo] = h & 0xff; dstU8[bo + 1] = h >> 8;
        for (let j = 0; j < 16; j++) {
          let q0 = Math.round(f32[qo + j] * id) + 8;
          let q1 = Math.round(f32[qo + j + 16] * id) + 8;
          if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
          if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
          dstU8[bo + 2 + j] = q0 | (q1 << 4);
        }
      }
      return nb * 18;
    }
    return -1;
  };


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiIzYmVlOGUzMWFlNmVlODU3ZmM1OTFjOTliMDY5NjI2NSIsImNvbnRlbnRfc2hhMjU2IjoiYjEzYTFiNDFiMzYzZTYwYjgwYjcyYzllZDBjMDUwY2ZhYjYyMWViNDZiMTFiZmZmYzEzNDhlZjk5MTAxY2Q2ZiIsImZpbGUiOiJzcmMvcXVhbnQuanMiLCJmb3JtYXQiOiJuYW5vanNsbG0tcHJvdmVuYW5jZS12MSIsInB1YmxpY19rZXkiOiJjYTBmMGM0OTljMjZjOGI5YTZlNTI1MGYwOTk1ODU1MGNkOTVkNjM1YTU1NzhkOGI1YjFlYzU2OGVmYTVjMTA1Iiwic2lnbmF0dXJlIjoiZjkxODQwYzhlYjY0NWU3NmM5ZmM1ZjQzMDk0NjVhNGZiYmEzMTc1ZGZjYjhkYzE1OTVmYmIyOWI5ZmJlNDdkMTc2YjIzZTY0M2QwMDQwNzc0ZDVmNzI1OTFiMWNkNDNlMDQ1NTdhOGZiNTE5ZjIxMzNiM2U2ZjBiZWNjN2FkMDYifQ */
