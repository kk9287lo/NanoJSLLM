
  /* =========================================================
   * C4 推論(素の JS・Float64 で 足し合わせ・WebGPU/WASM/BigInt なし)
   *   形: 前の RMS → 注意(RoPE・頭 h・KV の 控え)→ 足す → RMS → SwiGLU → 足す … → RMS → 埋め込みの 重みで 語の 点(tied)
   *   重みの 持ち方: 2 次は QMat(int8 の q と 32 個ごとの 倍率 s)か FMat(f32)。I8+.scale・Q8_0・Q4_0 は QMat・F32/F16/BF16 は FMat
   * ========================================================= */
  const SPECIALS = ['PAD', 'BOS', 'EOS', 'U', 'A', 'CODE', 'ECODE', 'REF', 'EREF', 'PLAN', 'EPLAN', 'SEP', 'BLOCK', 'EBLOCK', 'CTX', 'ECTX'];
  /* ---- 字の 切り方(_scratch/coldcode/train/bpe.py と 1 字も 違わない)---- */
  const ccls = (o) => {
    if (o === 10) return 'N';
    if (o === 32 || o === 9 || o === 13 || o === 12 || o === 11) return 'S';
    if (o >= 48 && o <= 57) return 'D';
    if ((o >= 65 && o <= 90) || (o >= 97 && o <= 122) || (o >= 0xc0 && o <= 0x24f && o !== 0xd7 && o !== 0xf7) || (o >= 0x1e00 && o <= 0x1eff)) return 'L';
    if ((o >= 0xac00 && o <= 0xd7a3) || (o >= 0x1100 && o <= 0x11ff) || (o >= 0x3130 && o <= 0x318f)) return 'H';
    if ((o >= 0x3040 && o <= 0x30ff) || (o >= 0x31f0 && o <= 0x31ff) || (o >= 0xff66 && o <= 0xff9f)) return 'K';
    if ((o >= 0x4e00 && o <= 0x9fff) || (o >= 0x3400 && o <= 0x4dbf) || (o >= 0xf900 && o <= 0xfaff)) return 'C';
    return 'P';
  };
  const RUNC = { L: 1, H: 1, K: 1, C: 1 };
  const pretok = (s) => {
    const cs = Array.from(s), n = cs.length, k = new Array(n), out = [];
    for (let i = 0; i < n; i++) k[i] = ccls(cs[i].codePointAt(0));
    let i = 0;
    while (i < n) {
      const c = k[i];
      if (c === 'S') {
        let j = i; while (j < n && k[j] === 'S') j++;
        if (j < n && k[j] !== 'N') {
          if (j - i > 1) out.push(cs.slice(i, j - 1).join(''));
          const c2 = k[j]; let e = j + 1;
          if (RUNC[c2]) while (e < n && k[e] === c2) e++;
          out.push(cs.slice(j - 1, e).join('')); i = e;
        } else { out.push(cs.slice(i, j).join('')); i = j; }
        continue;
      }
      let e = i + 1;
      if (RUNC[c]) while (e < n && k[e] === c) e++;
      out.push(cs.slice(i, e).join('')); i = e;
    }
    return out;
  };
  const u8of = (s) => {   /* 字 → UTF-8(TextEncoder が 無い 端末でも) */
    const o = [];
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (c < 0x80) o.push(c);
      else if (c < 0x800) o.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c < 0x10000) o.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
      else o.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return o;
  };
  const utf8Soft = (u8) => {   /* 字に 戻す(壊れた 所は U+FFFD・途中で 切れた 字は 残す=続きを 待つ) */
    let s = '', i = 0; const n = u8.length;
    while (i < n) {
      const c = u8[i];
      if (c < 0x80) { s += String.fromCharCode(c); i++; continue; }
      const m = c >= 0xf0 && c < 0xf8 ? 3 : c >= 0xe0 ? 2 : c >= 0xc2 ? 1 : -1;
      if (m < 0) { s += '�'; i++; continue; }
      if (i + m > n - 1) return { s: s, rest: u8.slice(i) };
      let cp = c & (0x3f >> m), okk = true;
      for (let t = 1; t <= m; t++) { const d = u8[i + t]; if (d === undefined) return { s: s, rest: u8.slice(i) }; if ((d & 0xc0) !== 0x80) { okk = false; break; } cp = (cp << 6) | (d & 63); }
      if (!okk || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) { s += '�'; i++; continue; }
      s += String.fromCodePoint(cp); i += m + 1;
    }
    return { s: s, rest: [] };
  };
  const mkTok = (merges, nb) => {
    nb = nb || 16;
    const rank = new Map(), bytes = [];
    for (let i = 0; i < nb; i++) bytes.push(null);
    for (let b = 0; b < 256; b++) bytes.push([b]);
    for (let i = 0; i < merges.length; i++) { const a = merges[i][0], b = merges[i][1]; rank.set(a * 65536 + b, i); bytes.push((bytes[a] || []).concat(bytes[b] || [])); }
    const cache = new Map();
    const word = (w) => {
      const hit = cache.get(w); if (hit) return hit;
      const raw = u8of(w);
      let len = raw.length;
      const ids = new Array(len);
      for (let i = 0; i < len; i++) ids[i] = nb + raw[i];
      while (len > 1) {
        let br = 1 << 30, ba = -1, bb = -1;
        for (let i = 0; i + 1 < len; i++) {
          const r = rank.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && r < br) { br = r; ba = ids[i]; bb = ids[i + 1]; }
        }
        if (ba < 0) break;
        const nid = nb + 256 + br;
        let wi = 0;
        for (let i = 0; i < len;) {
          if (i + 1 < len && ids[i] === ba && ids[i + 1] === bb) { ids[wi++] = nid; i += 2; }
          else { ids[wi++] = ids[i]; i++; }
        }
        len = wi;
      }
      ids.length = len;
      if (cache.size < 50000) cache.set(w, ids);
      return ids;
    };
    const encode = (s) => { const o = []; for (const w of pretok(s)) { const a = word(w); for (let i = 0; i < a.length; i++) o.push(a[i]); } return o; };
    const sp = {}; SPECIALS.forEach((n, i) => { sp[n] = i; });
    /* 戻す: 印は 名前で・字は バイトを まとめて */
    const decode = (ids) => { const b = []; for (const id of ids) { const x = bytes[id]; if (x) for (let i = 0; i < x.length; i++) b.push(x[i]); } return utf8Soft(b).s; };
    return { nb: nb, n: bytes.length, rank: rank, bytes: bytes, encode: encode, decode: decode, sp: sp, pretok: pretok };
  };

  /* ---- 標準 GGUF トークナイザー (tokenizer.ggml.tokens + merges) ---- */
  let GPT2_U2B = null, GPT2_B2U = null;
  const initGpt2Map = () => {
    if (GPT2_U2B) return;
    GPT2_U2B = new Map(); GPT2_B2U = new Array(256);
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) { if (bs.indexOf(b) < 0) { bs.push(b); cs.push(256 + n); n++; } }
    for (let i = 0; i < 256; i++) { const ch = String.fromCodePoint(cs[i]); GPT2_B2U[bs[i]] = ch; GPT2_U2B.set(ch, bs[i]); }
  };
  const mkGgufTok = (tokens, strMerges, md) => {
    initGpt2Map();
    const tokToId = new Map();
    for (let i = 0; i < tokens.length; i++) tokToId.set(tokens[i], i);
    const rank = new Map();
    if (Array.isArray(strMerges)) {
      for (let i = 0; i < strMerges.length; i++) {
        if (typeof strMerges[i] === 'string') rank.set(strMerges[i], i);
      }
    }
    const bos = numMeta(md['tokenizer.ggml.bos_token_id'], 1);
    const eos = numMeta(md['tokenizer.ggml.eos_token_id'], 2);
    const sp = { BOS: bos, EOS: eos };
    if (tokToId.has('<|im_start|>')) sp.IM_START = tokToId.get('<|im_start|>');
    if (tokToId.has('<|im_end|>')) sp.IM_END = tokToId.get('<|im_end|>');
    if (tokToId.has('<|turn>')) sp.TURN_START = tokToId.get('<|turn>');
    if (tokToId.has('<turn|>')) { sp.TURN_END = tokToId.get('<turn|>'); sp.EOS = sp.TURN_END; }
    if (tokToId.has('<|channel>')) sp.CH_START = tokToId.get('<|channel>');
    if (tokToId.has('<channel|>')) sp.CH_END = tokToId.get('<channel|>');
    if (tokToId.has('<start_of_turn>')) sp.G_TURN_START = tokToId.get('<start_of_turn>');
    if (tokToId.has('<end_of_turn>')) { sp.G_TURN_END = tokToId.get('<end_of_turn>'); sp.EOS = sp.G_TURN_END; }
    if (tokToId.has('<|start_of_role|>')) sp.ROLE_START = tokToId.get('<|start_of_role|>');
    if (tokToId.has('<|end_of_role|>')) sp.ROLE_END = tokToId.get('<|end_of_role|>');
    if (tokToId.has('<|end_of_text|>')) { sp.EOT = tokToId.get('<|end_of_text|>'); sp.EOS = sp.EOT; }
    if (tokToId.has('<|begin_of_text|>')) sp.BOT = tokToId.get('<|begin_of_text|>');
    if (tokToId.has('<|start_header_id|>')) sp.HDR_START = tokToId.get('<|start_header_id|>');
    if (tokToId.has('<|end_header_id|>')) sp.HDR_END = tokToId.get('<|end_header_id|>');
    if (tokToId.has('<|endoftext|>')) sp.EOS = tokToId.get('<|endoftext|>');
    if (tokToId.has('<|eot_id|>')) { sp.EOT_ID = tokToId.get('<|eot_id|>'); sp.EOS = sp.EOT_ID; }
    const ttypes = md['tokenizer.ggml.token_type'];
    const scores = md['tokenizer.ggml.scores'];
    const isGemma4Tok = md['tokenizer.ggml.model'] === 'gemma4';
    const isSpm = md['tokenizer.ggml.model'] === 'llama' || isGemma4Tok || (!Array.isArray(strMerges) && (Array.isArray(scores) || ArrayBuffer.isView(scores)));
    const addSpacePrefix = md['tokenizer.ggml.add_space_prefix'] !== false;
    const wCache = new Map();
    /* O(N log N) BPE merge engine (doubly-linked list + binary min-heap) — replaces O(N^2) splice loop */
    const bpeMergeFast = (syms, pairScore) => {
      const n = syms.length;
      if (n < 2) return syms;
      const prev = new Int32Array(n), next = new Int32Array(n), ver = new Int32Array(n);
      const alive = new Uint8Array(n);
      for (let i = 0; i < n; i++) { prev[i] = i - 1; next[i] = i + 1 < n ? i + 1 : -1; alive[i] = 1; }
      const hPri = [], hL = [], hR = [], hVL = [], hVR = [];
      const hPush = (pri, l, r) => {
        let idx = hPri.length;
        hPri.push(pri); hL.push(l); hR.push(r); hVL.push(ver[l]); hVR.push(ver[r]);
        while (idx > 0) {
          const p = (idx - 1) >> 1;
          if (hPri[p] < pri || (hPri[p] === pri && hL[p] <= l)) break;
          hPri[idx] = hPri[p]; hL[idx] = hL[p]; hR[idx] = hR[p]; hVL[idx] = hVL[p]; hVR[idx] = hVR[p];
          idx = p;
        }
        hPri[idx] = pri; hL[idx] = l; hR[idx] = r; hVL[idx] = ver[l]; hVR[idx] = ver[r];
      };
      const hPop = () => {
        const l = hL[0], r = hR[0], vl = hVL[0], vr = hVR[0];
        const last = hPri.length - 1;
        const pri = hPri.pop(), ll = hL.pop(), lr = hR.pop(), lvl = hVL.pop(), lvr = hVR.pop();
        if (last > 0) {
          let idx = 0;
          while (true) {
            const c1 = (idx << 1) + 1, c2 = c1 + 1;
            if (c1 >= last) break;
            let best = c1;
            if (c2 < last && (hPri[c2] < hPri[c1] || (hPri[c2] === hPri[c1] && hL[c2] < hL[c1]))) best = c2;
            if (pri < hPri[best] || (pri === hPri[best] && ll <= hL[best])) break;
            hPri[idx] = hPri[best]; hL[idx] = hL[best]; hR[idx] = hR[best]; hVL[idx] = hVL[best]; hVR[idx] = hVR[best];
            idx = best;
          }
          hPri[idx] = pri; hL[idx] = ll; hR[idx] = lr; hVL[idx] = lvl; hVR[idx] = lvr;
        }
        return [l, r, vl, vr];
      };
      for (let i = 0; i < n - 1; i++) {
        const pri = pairScore(syms[i], syms[i + 1]);
        if (pri < Infinity) hPush(pri, i, i + 1);
      }
      while (hPri.length > 0) {
        const [l, r, vl, vr] = hPop();
        if (!alive[l] || !alive[r] || ver[l] !== vl || ver[r] !== vr || next[l] !== r) continue;
        syms[l] = syms[l] + syms[r];
        ver[l]++;
        alive[r] = 0;
        const nr = next[r];
        next[l] = nr;
        if (nr >= 0) prev[nr] = l;
        const pl = prev[l];
        if (pl >= 0) { const pri = pairScore(syms[pl], syms[l]); if (pri < Infinity) hPush(pri, pl, l); }
        if (nr >= 0) { const pri = pairScore(syms[l], syms[nr]); if (pri < Infinity) hPush(pri, l, nr); }
      }
      const out = [];
      for (let i = 0; i >= 0 && i < n; i = next[i]) if (alive[i]) out.push(syms[i]);
      return out;
    };
    const scoreRank = (a, b) => { const r = rank.get(a + ' ' + b); return r !== undefined ? r : Infinity; };
    const scoreSpm = (a, b) => {
      const mid = tokToId.get(a + b);
      if (mid === undefined) return Infinity;
      const sc = (scores && scores[mid] !== undefined) ? Number(scores[mid]) : -mid;
      return -sc; /* min-heap minimizes -score == maximizes score */
    };
    const encodeSpm = (s) => {
      let text = String(s || '');
      if (!text) return [];
      if (addSpacePrefix && !text.startsWith('\u2581')) text = '\u2581' + text;
      text = text.replace(/ /g, '\u2581');
      let syms = [];
      for (const ch of text) {
        if (tokToId.has(ch)) syms.push(ch);
        else {
          for (const b of u8of(ch)) {
            const hx = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
            if (tokToId.has(hx)) syms.push(hx);
          }
        }
      }
      syms = bpeMergeFast(syms, rank.size > 0 ? scoreRank : scoreSpm);
      const ids = [];
      for (const sym of syms) { const id = tokToId.get(sym); if (id !== undefined) ids.push(id); }
      return ids;
    };
    const encode = (s) => {
      if (isSpm) return encodeSpm(s);
      const out = [];
      for (const piece of pretok(String(s || ''))) {
        const hit = wCache.get(piece);
        if (hit) { for (let i = 0; i < hit.length; i++) out.push(hit[i]); continue; }
        const bs = u8of(piece);
        let syms = new Array(bs.length);
        for (let i = 0; i < bs.length; i++) syms[i] = GPT2_B2U[bs[i]];
        syms = bpeMergeFast(syms, scoreRank);
        const ids = [];
        for (const sym of syms) {
          const id = tokToId.get(sym);
          if (id !== undefined) ids.push(id);
          else {
            for (const b of u8of(sym)) {
              const hx = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
              if (tokToId.has(hx)) ids.push(tokToId.get(hx));
            }
          }
        }
        if (wCache.size < 4096) wCache.set(piece, ids);
        for (let i = 0; i < ids.length; i++) out.push(ids[i]);
      }
      return out;
    };
    const decode = (ids) => {
      const bs = [];
      for (const id of ids) {
        if (id < 0 || id >= tokens.length) continue;
        if (ttypes && (ttypes[id] === 3 || ttypes[id] === 4)) continue;
        const t = tokens[id];
        if (!t || (t.startsWith('<|') && t.endsWith('|>')) || t === '<s>' || t === '</s>') continue;
        if (isSpm) {
          if (t.length === 6 && t.startsWith('<0x') && t.endsWith('>')) {
            const bv = parseInt(t.slice(3, 5), 16);
            if (!isNaN(bv)) { bs.push(bv); continue; }
          }
          const str = t.replace(/\u2581/g, ' ');
          for (const u of u8of(str)) bs.push(u);
          continue;
        }
        for (const ch of t) {
          const b = GPT2_U2B.get(ch);
          if (b !== undefined) bs.push(b);
          else for (const u of u8of(ch)) bs.push(u);
        }
      }
      const txt = utf8Soft(bs).s;
      return isSpm && addSpacePrefix && txt.startsWith(' ') ? txt.slice(1) : txt;
    };
    return { n: tokens.length, sp: sp, encode: encode, decode: decode, tokens: tokens, kind: isSpm ? 'spm' : 'bpe' };
  };
  const mkTokAuto = (m, mt, V) => {
    if (mt.merges && V >= 16 + 256) return mkTok(mt.merges, 16);
    const md = (m && m.meta) || {};
    const tokens = md['tokenizer.ggml.tokens'];
    if (Array.isArray(tokens) && tokens.length === V) return mkGgufTok(tokens, md['tokenizer.ggml.merges'], md);
    return null;
  };
  /* ---- 重みを 組む ---- */
  const tens = (m, n) => m.by[n] || null;
  const qmatFrom = (m, wt, st) => {
    /* wt: [r, c] の I8/Q8_0/Q4_0/Q4_K/Q6_K か F32/F16/BF16・st: I8 の 時の .scale(F16 [r, c/32]) */
    const sh = wt.shape, r = sh[0], c = sh[1];
    if (sh.length !== 2) return null;
    const u8 = wt._u8 || m.u8;
    if (wt.dtype === 'I8' && st) {
      if (c % 32 || st.shape[0] !== r || st.shape[1] !== c / 32) return null;
      const q = new Int8Array(u8.buffer, u8.byteOffset + wt.off, r * c).slice(), s = toF32(m, st);
      return s ? { k: 'q', r: r, c: c, q: q, s: Float32Array.from(s) } : null;
    }
    if (wt.dtype === 'Q8_0') {
      if (c % 32) return null;
      const nb = r * c / 32, q = new Int8Array(r * c), s = new Float32Array(nb), T = f16tab();
      for (let b = 0; b < nb; b++) {
        const o = wt.off + b * 34, qo = b * 32; s[b] = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 32; j++) { const v = u8[o + 2 + j]; q[qo + j] = v > 127 ? v - 256 : v; }
      }
      return { k: 'q', r: r, c: c, q: q, s: s };
    }
    if (wt.dtype === 'Q4_0') {
      if (c % 32) return null;
      /* パック済みのまま保持(Int8 展開せずメモリ約半分・WebGPU Q4_0 シェーダとも直結) */
      const nb = r * c / 32, q = new Uint8Array(nb * 16), s = new Float32Array(nb), T = f16tab();
      for (let b = 0; b < nb; b++) {
        const o = wt.off + b * 18;
        s[b] = T[u8[o] | (u8[o + 1] << 8)];
        q.set(u8.subarray(o + 2, o + 18), b * 16);
      }
      return { k: 'q4', r: r, c: c, q: q, s: s };
    }
    const ownSlice = (off, len) => (m._ownedRaw && off === 0 && u8.length === len) ? u8 : u8.slice(off, off + len);
    if (wt.dtype === 'I2_S' && c % 4 === 0) {
      const raw = ownSlice(wt.off, wt.nbytes);
      const sc = st ? toF32(m, st) : null;
      return { k: 't158', r: r, c: c, raw: raw, scale: sc && sc.length ? sc[0] : 1.0 };
    }
    if (wt.dtype === 'IQ4_NL' && c % 32 === 0) {
      const nb = r * c / 32;
      return { k: 'iq4nl', r: r, c: c, raw: ownSlice(wt.off, nb * 18) };
    }
    if (wt.dtype === 'IQ4_XS' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'iq4xs', r: r, c: c, raw: ownSlice(wt.off, nbK * 136) };
    }
    if (wt.dtype === 'Q2_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q2k', r: r, c: c, raw: ownSlice(wt.off, nbK * 84) };
    }
    if (wt.dtype === 'Q3_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q3k', r: r, c: c, raw: ownSlice(wt.off, nbK * 110) };
    }
    if (wt.dtype === 'Q5_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q5k', r: r, c: c, raw: ownSlice(wt.off, nbK * 176) };
    }
    if (wt.dtype === 'Q4_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q4k', r: r, c: c, raw: ownSlice(wt.off, nbK * 144) };
    }
    if (wt.dtype === 'Q6_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q6k', r: r, c: c, raw: ownSlice(wt.off, nbK * 210) };
    }
    if (wt.dtype === 'PTQ1_0' && c % 128 === 0) {
      const nb128 = r * c / 128;
      return { k: 'ptq1', r: r, c: c, raw: ownSlice(wt.off, nb128 * 28) };
    }
    if (wt.dtype === 'Q2_0_g64' && c % 64 === 0) {
      const nb64 = r * c / 64;
      return { k: 'q2g64', r: r, c: c, raw: ownSlice(wt.off, nb64 * 18) };
    }
    if (wt.dtype === 'TQ1_0' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'tq1', r: r, c: c, raw: ownSlice(wt.off, nbK * 54) };
    }
    if (wt.dtype === 'TQ2_0' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'tq2', r: r, c: c, raw: ownSlice(wt.off, nbK * 66) };
    }
    if (wt.dtype === 'MXFP4' && c % 32 === 0) {
      const nb = r * c / 32;
      return { k: 'mxfp4', r: r, c: c, raw: ownSlice(wt.off, nb * 17) };
    }
    const f = toF32(m, wt); if (!f) return null;
    return { k: 'f', r: r, c: c, w: Float32Array.from(f) };
  };
  const _q4kSc = new Uint8Array(8), _q4kMn = new Uint8Array(8), _q3kSc = new Int8Array(16);
  let _xBlkSum = new Float64Array(1024);
  const _ensureBlkSum = (n) => { if (n > _xBlkSum.length) _xBlkSum = new Float64Array(n); return _xBlkSum; };
  let _hdmdBuf = new Float64Array(1024);
  const _ensureHdmd = (n) => { if (n > _hdmdBuf.length) _hdmdBuf = new Float64Array(n); return _hdmdBuf; };
  /* 正規化 Sylvester-Walsh-Hadamard 変換 O(N log B) ゼロアロケーション (PrismML PTQ1_0 / Ternary-Bonsai 用) */
  const _fwhtBlock = (buf, n, bs) => {
    const inv = 1 / Math.sqrt(bs);
    for (let base = 0; base < n; base += bs) {
      for (let h = 1; h < bs; h <<= 1) {
        const step = h << 1;
        for (let i = base; i < base + bs; i += step) {
          for (let j = i, jEnd = i + h; j < jEnd; j++) {
            const u = buf[j], v = buf[j + h];
            buf[j] = u + v; buf[j + h] = u - v;
          }
        }
      }
      for (let i = base, iEnd = base + bs; i < iEnd; i++) buf[i] *= inv;
    }
  };
  /* 単態 PTQ1_0 (2行タイル展開: 27B 巨大モデル用 1.41x 高速化) */
  const _mvPTQ1 = (raw, r, c, x, y) => {
    const T = f16tab(), lut = PTQ1_LUT, nb128 = c >> 7, rowB = nb128 * 28, r2 = r - 1;
    let i = 0, b0Base = 0;
    for (; i < r2; i += 2, b0Base += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = b0Base, bo1 = b0Base + rowB;
      for (let b = 0, xo = 0; b < nb128; b++, bo0 += 28, bo1 += 28, xo += 128) {
        let s0 = 0, s1 = 0;
        for (let m = 0; m < 16; m++) {
          const xm = xo + m, x0 = x[xm], x1 = x[xm + 16], x2 = x[xm + 32], x3 = x[xm + 48], x4 = x[xm + 64];
          const l0 = raw[bo0 + m] * 5, l1 = raw[bo1 + m] * 5;
          s0 += lut[l0] * x0 + lut[l0 + 1] * x1 + lut[l0 + 2] * x2 + lut[l0 + 3] * x3 + lut[l0 + 4] * x4;
          s1 += lut[l1] * x0 + lut[l1 + 1] * x1 + lut[l1 + 2] * x2 + lut[l1 + 3] * x3 + lut[l1 + 4] * x4;
        }
        const xo2 = xo + 80;
        for (let m = 0; m < 8; m++) {
          const xm = xo2 + m, x0 = x[xm], x1 = x[xm + 8], x2 = x[xm + 16], x3 = x[xm + 24], x4 = x[xm + 32];
          const l0 = raw[bo0 + 16 + m] * 5, l1 = raw[bo1 + 16 + m] * 5;
          s0 += lut[l0] * x0 + lut[l0 + 1] * x1 + lut[l0 + 2] * x2 + lut[l0 + 3] * x3 + lut[l0 + 4] * x4;
          s1 += lut[l1] * x0 + lut[l1 + 1] * x1 + lut[l1 + 2] * x2 + lut[l1 + 3] * x3 + lut[l1 + 4] * x4;
        }
        const xo3 = xo + 120;
        const z0 = x[xo3], z1 = x[xo3 + 1], z2 = x[xo3 + 2], z3 = x[xo3 + 3], z4 = x[xo3 + 4], z5 = x[xo3 + 5], z6 = x[xo3 + 6], z7 = x[xo3 + 7];
        const h00 = raw[bo0 + 24] * 5, h01 = raw[bo0 + 25] * 5, h10 = raw[bo1 + 24] * 5, h11 = raw[bo1 + 25] * 5;
        s0 += lut[h00] * z0 + lut[h01] * z1 + lut[h00 + 1] * z2 + lut[h01 + 1] * z3 + lut[h00 + 2] * z4 + lut[h01 + 2] * z5 + lut[h00 + 3] * z6 + lut[h01 + 3] * z7;
        s1 += lut[h10] * z0 + lut[h11] * z1 + lut[h10 + 1] * z2 + lut[h11 + 1] * z3 + lut[h10 + 2] * z4 + lut[h11 + 2] * z5 + lut[h10 + 3] * z6 + lut[h11 + 3] * z7;
        a0 += s0 * T[raw[bo0 + 26] | (raw[bo0 + 27] << 8)];
        a1 += s1 * T[raw[bo1 + 26] | (raw[bo1 + 27] << 8)];
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, b0Base += rowB) {
      let acc = 0, bo = b0Base;
      for (let b = 0, xo = 0; b < nb128; b++, bo += 28, xo += 128) {
        const d = T[raw[bo + 26] | (raw[bo + 27] << 8)];
        let s = 0;
        for (let m = 0; m < 16; m++) {
          const b5 = raw[bo + m] * 5, xm = xo + m;
          s += lut[b5] * x[xm] + lut[b5 + 1] * x[xm + 16] + lut[b5 + 2] * x[xm + 32] + lut[b5 + 3] * x[xm + 48] + lut[b5 + 4] * x[xm + 64];
        }
        const x2 = xo + 80;
        for (let m = 0; m < 8; m++) {
          const b5 = raw[bo + 16 + m] * 5, xm = x2 + m;
          s += lut[b5] * x[xm] + lut[b5 + 1] * x[xm + 8] + lut[b5 + 2] * x[xm + 16] + lut[b5 + 3] * x[xm + 24] + lut[b5 + 4] * x[xm + 32];
        }
        const h0 = raw[bo + 24] * 5, h1 = raw[bo + 25] * 5, x3 = xo + 120;
        s += lut[h0] * x[x3] + lut[h1] * x[x3 + 1] + lut[h0 + 1] * x[x3 + 2] + lut[h1 + 1] * x[x3 + 3]
          + lut[h0 + 2] * x[x3 + 4] + lut[h1 + 2] * x[x3 + 5] + lut[h0 + 3] * x[x3 + 6] + lut[h1 + 3] * x[x3 + 7];
        acc += s * d;
      }
      y[i] = acc;
    }
  };
  /* 単態 Q8_0 (4行タイル×4要素展開: 大規模 Q8_0 モデル 2.85x 高速化) */
  const _mvQ8 = (q, s, r, c, x, y) => {
    const nb = c >> 5, r4 = r - 3, c2 = c * 2, c3 = c * 3, c4 = c * 4, nb2 = nb * 2, nb3 = nb * 3, nb4 = nb * 4;
    let i = 0, qo0 = 0, so0 = 0;
    for (; i < r4; i += 4, qo0 += c4, so0 += nb4) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let p0 = qo0, p1 = qo0 + c, p2 = qo0 + c2, p3 = qo0 + c3;
      let sp0 = so0, sp1 = so0 + nb, sp2 = so0 + nb2, sp3 = so0 + nb3;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, p0 += 32, p1 += 32, p2 += 32, p3 += 32, sp0++, sp1++, sp2++, sp3++) {
        let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (let j = 0; j < 32; j += 4) {
          const x0 = x[xo + j], x1 = x[xo + j + 1], x2 = x[xo + j + 2], x3 = x[xo + j + 3];
          d0 += q[p0 + j] * x0 + q[p0 + j + 1] * x1 + q[p0 + j + 2] * x2 + q[p0 + j + 3] * x3;
          d1 += q[p1 + j] * x0 + q[p1 + j + 1] * x1 + q[p1 + j + 2] * x2 + q[p1 + j + 3] * x3;
          d2 += q[p2 + j] * x0 + q[p2 + j + 1] * x1 + q[p2 + j + 2] * x2 + q[p2 + j + 3] * x3;
          d3 += q[p3 + j] * x0 + q[p3 + j + 1] * x1 + q[p3 + j + 2] * x2 + q[p3 + j + 3] * x3;
        }
        a0 += d0 * s[sp0]; a1 += d1 * s[sp1]; a2 += d2 * s[sp2]; a3 += d3 * s[sp3];
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, qo0 += c, so0 += nb) {
      let a0 = 0;
      for (let b = 0, xo = 0, p0 = qo0, sp0 = so0; b < nb; b++, xo += 32, p0 += 32, sp0++) {
        let d0 = 0;
        for (let j = 0; j < 32; j += 4) d0 += q[p0 + j] * x[xo + j] + q[p0 + j + 1] * x[xo + j + 1] + q[p0 + j + 2] * x[xo + j + 2] + q[p0 + j + 3] * x[xo + j + 3];
        a0 += d0 * s[sp0];
      }
      y[i] = a0;
    }
  };
  /* 単態(monomorphic) FP32 行列ベクトル積: 4行タイル×4要素展開で x ロード 1/4 化 & FMA パイプライン飽和 (ビット完全一致) */
  const _mvF32 = (w, r, c, x, y) => {
    const r4 = r - 3, c4 = c - 3, c2 = c * 2, c3 = c * 3, cstep = c * 4;
    let i = 0, o0 = 0;
    for (; i < r4; i += 4, o0 += cstep) {
      const o1 = o0 + c, o2 = o0 + c2, o3 = o0 + c3;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, j = 0;
      for (; j < c4; j += 4) {
        const x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        a0 += w[o0 + j] * x0 + w[o0 + j + 1] * x1 + w[o0 + j + 2] * x2 + w[o0 + j + 3] * x3;
        a1 += w[o1 + j] * x0 + w[o1 + j + 1] * x1 + w[o1 + j + 2] * x2 + w[o1 + j + 3] * x3;
        a2 += w[o2 + j] * x0 + w[o2 + j + 1] * x1 + w[o2 + j + 2] * x2 + w[o2 + j + 3] * x3;
        a3 += w[o3 + j] * x0 + w[o3 + j + 1] * x1 + w[o3 + j + 2] * x2 + w[o3 + j + 3] * x3;
      }
      for (; j < c; j++) {
        const x0 = x[j];
        a0 += w[o0 + j] * x0; a1 += w[o1 + j] * x0; a2 += w[o2 + j] * x0; a3 += w[o3 + j] * x0;
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, o0 += c) {
      let a0 = 0, j = 0;
      for (; j < c4; j += 4) a0 += w[o0 + j] * x[j] + w[o0 + j + 1] * x[j + 1] + w[o0 + j + 2] * x[j + 2] + w[o0 + j + 3] * x[j + 3];
      for (; j < c; j++) a0 += w[o0 + j] * x[j];
      y[i] = a0;
    }
  };
  /* 単態 Q4_0 (4行タイル展開: x ロード 1/4 化 & ブロック和共有、1.60x 高速化・ビット互換) */
  const _mvQ4 = (q, s, r, c, x, y) => {
    const nb = c >> 5, rb = nb * 16, r4 = r - 3, rb2 = rb * 2, rb3 = rb * 3, rb4 = rb * 4, nb2 = nb * 2, nb3 = nb * 3, nb4 = nb * 4;
    const x8 = _ensureBlkSum(nb);
    for (let b = 0, xo = 0; b < nb; b++, xo += 32) {
      let sum = 0;
      for (let j = 0; j < 32; j += 4) sum += x[xo + j] + x[xo + j + 1] + x[xo + j + 2] + x[xo + j + 3];
      x8[b] = 8 * sum;
    }
    let i = 0, qo0 = 0, so0 = 0;
    for (; i < r4; i += 4, qo0 += rb4, so0 += nb4) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let p0 = qo0, p1 = qo0 + rb, p2 = qo0 + rb2, p3 = qo0 + rb3;
      let sp0 = so0, sp1 = so0 + nb, sp2 = so0 + nb2, sp3 = so0 + nb3;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, p0 += 16, p1 += 16, p2 += 16, p3 += 16, sp0++, sp1++, sp2++, sp3++) {
        let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        const xb = x8[b];
        for (let j = 0; j < 16; j += 2) {
          const xl0 = x[xo + j], xh0 = x[xo + 16 + j], xl1 = x[xo + j + 1], xh1 = x[xo + 17 + j];
          const u0 = q[p0 + j], u1 = q[p0 + j + 1]; d0 += (u0 & 15) * xl0 + (u0 >> 4) * xh0 + (u1 & 15) * xl1 + (u1 >> 4) * xh1;
          const v0 = q[p1 + j], v1 = q[p1 + j + 1]; d1 += (v0 & 15) * xl0 + (v0 >> 4) * xh0 + (v1 & 15) * xl1 + (v1 >> 4) * xh1;
          const w0 = q[p2 + j], w1 = q[p2 + j + 1]; d2 += (w0 & 15) * xl0 + (w0 >> 4) * xh0 + (w1 & 15) * xl1 + (w1 >> 4) * xh1;
          const z0 = q[p3 + j], z1 = q[p3 + j + 1]; d3 += (z0 & 15) * xl0 + (z0 >> 4) * xh0 + (z1 & 15) * xl1 + (z1 >> 4) * xh1;
        }
        a0 += (d0 - xb) * s[sp0]; a1 += (d1 - xb) * s[sp1]; a2 += (d2 - xb) * s[sp2]; a3 += (d3 - xb) * s[sp3];
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, qo0 += rb, so0 += nb) {
      let a0 = 0;
      for (let b = 0, xo = 0, p0 = qo0, sp0 = so0; b < nb; b++, xo += 32, p0 += 16, sp0++) {
        let d0 = 0;
        for (let j = 0; j < 16; j += 2) {
          const u0 = q[p0 + j], u1 = q[p0 + j + 1];
          d0 += (u0 & 15) * x[xo + j] + (u0 >> 4) * x[xo + 16 + j] + (u1 & 15) * x[xo + j + 1] + (u1 >> 4) * x[xo + 17 + j];
        }
        a0 += (d0 - x8[b]) * s[sp0];
      }
      y[i] = a0;
    }
  };
  const _q4kSc1 = new Uint8Array(8), _q4kMn1 = new Uint8Array(8);
  const _mvQ4K = (raw, r, c, x, y) => {
    const T = f16tab(), nbK = c >> 8, rowB = nbK * 144, nSub = c >> 5, xs = _ensureBlkSum(nSub);
    for (let sb = 0, xo = 0; sb < nSub; sb++, xo += 32) {
      let sum = 0;
      for (let l = 0; l < 32; l += 4) sum += x[xo + l] + x[xo + l + 1] + x[xo + l + 2] + x[xo + l + 3];
      xs[sb] = sum;
    }
    const sc0 = _q4kSc, mn0 = _q4kMn, sc1 = _q4kSc1, mn1 = _q4kMn1;
    let i = 0, bBase = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, bBase += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = bBase, bo1 = bBase + rowB;
      for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo0 += 144, bo1 += 144, sb += 8) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)], dm0 = T[raw[bo0 + 2] | (raw[bo0 + 3] << 8)], so0 = bo0 + 4;
        const d1 = T[raw[bo1] | (raw[bo1 + 1] << 8)], dm1 = T[raw[bo1 + 2] | (raw[bo1 + 3] << 8)], so1 = bo1 + 4;
        for (let j = 0; j < 4; j++) {
          sc0[j] = raw[so0 + j] & 63; mn0[j] = raw[so0 + j + 4] & 63;
          sc1[j] = raw[so1 + j] & 63; mn1[j] = raw[so1 + j + 4] & 63;
        }
        for (let j = 4; j < 8; j++) {
          sc0[j] = (raw[so0 + j + 4] & 15) | ((raw[so0 + j - 4] >> 6) << 4); mn0[j] = (raw[so0 + j + 4] >> 4) | ((raw[so0 + j] >> 6) << 4);
          sc1[j] = (raw[so1 + j + 4] & 15) | ((raw[so1 + j - 4] >> 6) << 4); mn1[j] = (raw[so1 + j + 4] >> 4) | ((raw[so1 + j] >> 6) << 4);
        }
        for (let g = 0; g < 4; g++) {
          const g2 = g * 2, qo0 = bo0 + 16 + g * 32, qo1 = bo1 + 16 + g * 32, x0 = xo + g * 64;
          let s01 = 0, s02 = 0, s11 = 0, s12 = 0;
          for (let l = 0; l < 32; l += 2) {
            const xl0 = x[x0 + l], xl1 = x[x0 + l + 1], xh0 = x[x0 + 32 + l], xh1 = x[x0 + 33 + l];
            const u0 = raw[qo0 + l], u1 = raw[qo0 + l + 1], v0 = raw[qo1 + l], v1 = raw[qo1 + l + 1];
            s01 += (u0 & 15) * xl0 + (u1 & 15) * xl1; s02 += (u0 >> 4) * xh0 + (u1 >> 4) * xh1;
            s11 += (v0 & 15) * xl0 + (v1 & 15) * xl1; s12 += (v0 >> 4) * xh0 + (v1 >> 4) * xh1;
          }
          const xsa = xs[sb + g2], xsb = xs[sb + g2 + 1];
          a0 += (d0 * sc0[g2]) * s01 - (dm0 * mn0[g2]) * xsa + (d0 * sc0[g2 + 1]) * s02 - (dm0 * mn0[g2 + 1]) * xsb;
          a1 += (d1 * sc1[g2]) * s11 - (dm1 * mn1[g2]) * xsa + (d1 * sc1[g2 + 1]) * s12 - (dm1 * mn1[g2 + 1]) * xsb;
        }
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, bBase += rowB) {
      let acc = 0, bo = bBase;
      for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo += 144, sb += 8) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dm = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4;
        for (let j = 0; j < 4; j++) { sc0[j] = raw[so + j] & 63; mn0[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc0[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn0[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const g2 = g * 2, qo = bo + 16 + g * 32, x0 = xo + g * 64;
          let s1 = 0, s2 = 0;
          for (let l = 0; l < 32; l += 4) {
            const v0 = raw[qo + l], v1 = raw[qo + l + 1], v2 = raw[qo + l + 2], v3 = raw[qo + l + 3];
            s1 += (v0 & 15) * x[x0 + l] + (v1 & 15) * x[x0 + l + 1] + (v2 & 15) * x[x0 + l + 2] + (v3 & 15) * x[x0 + l + 3];
            s2 += (v0 >> 4) * x[x0 + 32 + l] + (v1 >> 4) * x[x0 + 33 + l] + (v2 >> 4) * x[x0 + 34 + l] + (v3 >> 4) * x[x0 + 35 + l];
          }
          acc += (d * sc0[g2]) * s1 - (dm * mn0[g2]) * xs[sb + g2] + (d * sc0[g2 + 1]) * s2 - (dm * mn0[g2 + 1]) * xs[sb + g2 + 1];
        }
      }
      y[i] = acc;
    }
  };
  const _mvQ6K = (raw, r, c, x, y) => {
    const T = f16tab(), nbK = c >> 8, rowB = nbK * 210;
    let i = 0, bBase = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, bBase += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = bBase, bo1 = bBase + rowB;
      for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo0 += 210, bo1 += 210) {
        const d0 = T[raw[bo0 + 208] | (raw[bo0 + 209] << 8)], d1 = T[raw[bo1 + 208] | (raw[bo1 + 209] << 8)];
        let bAcc0 = 0, bAcc1 = 0;
        for (let half = 0; half < 2; half++) {
          const ql0 = bo0 + half * 64, qh0 = bo0 + 128 + half * 32, sc0 = bo0 + 192 + half * 8;
          const ql1 = bo1 + half * 64, qh1 = bo1 + 128 + half * 32, sc1 = bo1 + 192 + half * 8;
          const xh = xo + half * 128;
          for (let is = 0; is < 2; is++) {
            let s00 = raw[sc0 + is], s02 = raw[sc0 + is + 2], s04 = raw[sc0 + is + 4], s06 = raw[sc0 + is + 6];
            if (s00 > 127) s00 -= 256; if (s02 > 127) s02 -= 256; if (s04 > 127) s04 -= 256; if (s06 > 127) s06 -= 256;
            let s10 = raw[sc1 + is], s12 = raw[sc1 + is + 2], s14 = raw[sc1 + is + 4], s16 = raw[sc1 + is + 6];
            if (s10 > 127) s10 -= 256; if (s12 > 127) s12 -= 256; if (s14 > 127) s14 -= 256; if (s16 > 127) s16 -= 256;
            let p00 = 0, p02 = 0, p04 = 0, p06 = 0, p10 = 0, p12 = 0, p14 = 0, p16 = 0;
            const lStart = is << 4, lEnd = lStart + 16;
            for (let l = lStart; l < lEnd; l++) {
              const x0 = x[xh + l], x1 = x[xh + l + 32], x2 = x[xh + l + 64], x3 = x[xh + l + 96];
              const qv0 = raw[qh0 + l], lo0a = raw[ql0 + l], lo0b = raw[ql0 + l + 32];
              p00 += (((lo0a & 15) | ((qv0 & 3) << 4)) - 32) * x0;
              p02 += (((lo0b & 15) | (((qv0 >> 2) & 3) << 4)) - 32) * x1;
              p04 += (((lo0a >> 4) | (((qv0 >> 4) & 3) << 4)) - 32) * x2;
              p06 += (((lo0b >> 4) | (((qv0 >> 6) & 3) << 4)) - 32) * x3;
              const qv1 = raw[qh1 + l], lo1a = raw[ql1 + l], lo1b = raw[ql1 + l + 32];
              p10 += (((lo1a & 15) | ((qv1 & 3) << 4)) - 32) * x0;
              p12 += (((lo1b & 15) | (((qv1 >> 2) & 3) << 4)) - 32) * x1;
              p14 += (((lo1a >> 4) | (((qv1 >> 4) & 3) << 4)) - 32) * x2;
              p16 += (((lo1b >> 4) | (((qv1 >> 6) & 3) << 4)) - 32) * x3;
            }
            bAcc0 += s00 * p00 + s02 * p02 + s04 * p04 + s06 * p06;
            bAcc1 += s10 * p10 + s12 * p12 + s14 * p14 + s16 * p16;
          }
        }
        a0 += d0 * bAcc0; a1 += d1 * bAcc1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, bBase += rowB) {
      let acc = 0, bo = bBase;
      for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 210) {
        const d = T[raw[bo + 208] | (raw[bo + 209] << 8)];
        let bAcc = 0;
        for (let half = 0; half < 2; half++) {
          const ql = bo + half * 64, qh = bo + 128 + half * 32, sc = bo + 192 + half * 8, xh = xo + half * 128;
          for (let is = 0; is < 2; is++) {
            let s0 = raw[sc + is], s2 = raw[sc + is + 2], s4 = raw[sc + is + 4], s6 = raw[sc + is + 6];
            if (s0 > 127) s0 -= 256; if (s2 > 127) s2 -= 256; if (s4 > 127) s4 -= 256; if (s6 > 127) s6 -= 256;
            let p0 = 0, p2 = 0, p4 = 0, p6 = 0;
            const lStart = is << 4, lEnd = lStart + 16;
            for (let l = lStart; l < lEnd; l++) {
              const qv = raw[qh + l], loa = raw[ql + l], lob = raw[ql + l + 32];
              p0 += (((loa & 15) | ((qv & 3) << 4)) - 32) * x[xh + l];
              p2 += (((lob & 15) | (((qv >> 2) & 3) << 4)) - 32) * x[xh + l + 32];
              p4 += (((loa >> 4) | (((qv >> 4) & 3) << 4)) - 32) * x[xh + l + 64];
              p6 += (((lob >> 4) | (((qv >> 6) & 3) << 4)) - 32) * x[xh + l + 96];
            }
            bAcc += s0 * p0 + s2 * p2 + s4 * p4 + s6 * p6;
          }
        }
        acc += d * bAcc;
      }
      y[i] = acc;
    }
  };
  const _mvQ2G64 = (raw, r, c, x, y) => {
    const T = f16tab(), nb64 = c >> 6, rowB = nb64 * 18;
    let i = 0, base = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, base += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = base, bo1 = base + rowB;
      for (let b = 0, xo = 0; b < nb64; b++, xo += 64, bo0 += 18, bo1 += 18) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)], d1 = T[raw[bo1] | (raw[bo1 + 1] << 8)];
        let s0 = 0, s1 = 0;
        for (let j = 0, jo = xo; j < 16; j++, jo += 4) {
          const x0 = x[jo], x1 = x[jo + 1], x2 = x[jo + 2], x3 = x[jo + 3];
          const u = raw[bo0 + 2 + j], v = raw[bo1 + 2 + j];
          s0 += ((u & 3) - 1) * x0 + (((u >> 2) & 3) - 1) * x1 + (((u >> 4) & 3) - 1) * x2 + (((u >> 6) & 3) - 1) * x3;
          s1 += ((v & 3) - 1) * x0 + (((v >> 2) & 3) - 1) * x1 + (((v >> 4) & 3) - 1) * x2 + (((v >> 6) & 3) - 1) * x3;
        }
        a0 += d0 * s0; a1 += d1 * s1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, base += rowB) {
      let a0 = 0, bo0 = base;
      for (let b = 0, xo = 0; b < nb64; b++, xo += 64, bo0 += 18) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)];
        let s0 = 0;
        for (let j = 0, jo = xo; j < 16; j++, jo += 4) {
          const u = raw[bo0 + 2 + j];
          s0 += ((u & 3) - 1) * x[jo] + (((u >> 2) & 3) - 1) * x[jo + 1] + (((u >> 4) & 3) - 1) * x[jo + 2] + (((u >> 6) & 3) - 1) * x[jo + 3];
        }
        a0 += d0 * s0;
      }
      y[i] = a0;
    }
  };
  const _prepHdmd = (W, x) => {
    const c = W.c, hm = W.hdmd, hb = _ensureHdmd(c), sg = hm.signs, gp = hm.gdnPerm;
    if (gp) {
      const ghd = gp.hd, gnk = gp.nk, grep = gp.rep;
      for (let r2 = 0; r2 < grep; r2++) {
        for (let k2 = 0; k2 < gnk; k2++) {
          const sOff = (r2 * gnk + k2) * ghd, dOff = (k2 * grep + r2) * ghd;
          if (sg) for (let d2 = 0; d2 < ghd; d2++) hb[dOff + d2] = x[sOff + d2] * sg[dOff + d2];
          else for (let d2 = 0; d2 < ghd; d2++) hb[dOff + d2] = x[sOff + d2];
        }
      }
    } else if (sg) {
      for (let j = 0; j < c; j++) hb[j] = x[j] * sg[j];
    } else {
      for (let j = 0; j < c; j++) hb[j] = x[j];
    }
    _fwhtBlock(hb, c, hm.bs);
    return hb;
  };
  /* y = W x(W: r×c・x: c・y: r) — ゼロアロケーション & ブロック和前計算 + ループ展開 */
  const mv = (W, x, y) => {
    const r = W.r, c = W.c;
    if (W.hdmd) x = _prepHdmd(W, x);
    if (W.k === 'f') { _mvF32(W.w, r, c, x, y); return; }
    if (W.k === 'q4') { _mvQ4(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'q' || W.k === 'q8') { _mvQ8(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'ptq1') { _mvPTQ1(W.raw, r, c, x, y); return; }
    if (W.k === 'q2g64') { _mvQ2G64(W.raw, r, c, x, y); return; }
    if (W.k === 'tq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 54) {
          const d = T[raw[bo + 52] | (raw[bo + 53] << 8)];
          let s1 = 0, xi = xo;
          for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) s1 += lut[raw[bo + m] * 5 + tr] * x[xi++];
          for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) s1 += lut[raw[bo + 32 + m] * 5 + tr] * x[xi++];
          for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) s1 += lut[raw[bo + 48 + m] * 5 + tr] * x[xi++];
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'tq2') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 66) {
          const d = T[raw[bo + 64] | (raw[bo + 65] << 8)];
          let s1 = 0, xi = xo;
          for (let g = 0; g < 64; g += 32) {
            for (let sh = 0; sh < 8; sh += 2) {
              for (let m = 0; m < 32; m++) s1 += (((raw[bo + g + m] >> sh) & 3) - 1) * x[xi++];
            }
          }
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'mxfp4') {
      const raw = W.raw, nb = c >> 5, lut = KVALUES_MXFP4;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nb; b++, xo += 32, bo += 17) {
          const d = E8M0_HALF[raw[bo]];
          let s1 = 0;
          for (let j = 0; j < 16; j++) { const v = raw[bo + 1 + j]; s1 += lut[v & 15] * x[xo + j] + lut[v >> 4] * x[xo + 16 + j]; }
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 't158') {
      /* BitNet b1.58 (I2_S) zero-multiply ternary matvec: 00=-1, 01=0, 10=+1, 11=0 */
      const raw = W.raw, sc = W.scale || 1.0, cb = c >> 2;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < cb; b++, xo += 4, bo++) {
          const v = raw[bo];
          const t0 = v & 3, t1 = (v >> 2) & 3, t2 = (v >> 4) & 3, t3 = (v >> 6) & 3;
          if (t0 === 2) acc += x[xo]; else if (t0 === 0) acc -= x[xo];
          if (t1 === 2) acc += x[xo + 1]; else if (t1 === 0) acc -= x[xo + 1];
          if (t2 === 2) acc += x[xo + 2]; else if (t2 === 0) acc -= x[xo + 2];
          if (t3 === 2) acc += x[xo + 3]; else if (t3 === 0) acc -= x[xo + 3];
        }
        y[i] = acc * sc;
      }
      return;
    }
    if (W.k === 'iq4nl') {
      const raw = W.raw, T = f16tab(), nb = c >> 5, lut = KVALUES_IQ4NL;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nb; b++, xo += 32, bo += 18) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)];
          let s1 = 0;
          for (let j = 0; j < 16; j++) { const v = raw[bo + 2 + j]; s1 += lut[v & 15] * x[xo + j] + lut[v >> 4] * x[xo + 16 + j]; }
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq4xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, lut = KVALUES_IQ4NL;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 136) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], sh = raw[bo + 2] | (raw[bo + 3] << 8);
          for (let ib = 0; ib < 8; ib++) {
            const ls = ((raw[bo + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            const dl = d * (ls - 32), qo = bo + 8 + ib * 16, x0 = xo + ib * 32;
            let s1 = 0;
            for (let j = 0; j < 16; j++) { const v = raw[qo + j]; s1 += lut[v & 15] * x[x0 + j] + lut[v >> 4] * x[x0 + 16 + j]; }
            acc += dl * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q2k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 84) {
          const d = T[raw[bo + 80] | (raw[bo + 81] << 8)], dmin = T[raw[bo + 82] | (raw[bo + 83] << 8)];
          let is = 0, xp = xo;
          for (let half = 0; half < 2; half++) {
            const qo = bo + 16 + half * 32;
            for (let shift = 0; shift < 8; shift += 2) {
              let sc = raw[bo + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4), s1 = 0, xs1 = 0;
              for (let l = 0; l < 16; l++) { const xv = x[xp++]; s1 += ((raw[qo + l] >> shift) & 3) * xv; xs1 += xv; }
              acc += dl * s1 - ml * xs1;
              sc = raw[bo + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4); s1 = 0; xs1 = 0;
              for (let l = 0; l < 16; l++) { const xv = x[xp++]; s1 += ((raw[qo + 16 + l] >> shift) & 3) * xv; xs1 += xv; }
              acc += dl * s1 - ml * xs1;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q3k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q3kSc;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 110) {
          const hm = bo, qs = bo + 32, so = bo + 96, d = T[raw[bo + 108] | (raw[bo + 109] << 8)];
          const a0 = (raw[so] | (raw[so + 1] << 8) | (raw[so + 2] << 16) | (raw[so + 3] << 24)) >>> 0;
          const a1 = (raw[so + 4] | (raw[so + 5] << 8) | (raw[so + 6] << 16) | (raw[so + 7] << 24)) >>> 0;
          const a2 = (raw[so + 8] | (raw[so + 9] << 8) | (raw[so + 10] << 16) | (raw[so + 11] << 24)) >>> 0;
          const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4);
          const p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
          const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4);
          const p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
          for (let k = 0; k < 4; k++) {
            sc[k] = ((p0 >>> (k * 8)) & 63) - 32; sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32;
            sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32; sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32;
          }
          let is = 0, xp = xo, m = 1;
          for (let half = 0; half < 2; half++) {
            const qo = qs + half * 32;
            for (let shift = 0; shift < 8; shift += 2) {
              let dl = d * sc[is++], s1 = 0;
              for (let l = 0; l < 16; l++) s1 += (((raw[qo + l] >> shift) & 3) - ((raw[hm + l] & m) ? 0 : 4)) * x[xp++];
              acc += dl * s1;
              dl = d * sc[is++]; s1 = 0;
              for (let l = 0; l < 16; l++) s1 += (((raw[qo + 16 + l] >> shift) & 3) - ((raw[hm + 16 + l] & m) ? 0 : 4)) * x[xp++];
              acc += dl * s1;
              m <<= 1;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q5k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn, nSub = c >> 5, xs = _ensureBlkSum(nSub);
      for (let sb = 0, xo = 0; sb < nSub; sb++, xo += 32) {
        let sum = 0; for (let l = 0; l < 32; l++) sum += x[xo + l]; xs[sb] = sum;
      }
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo += 176, sb += 8) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4, qh = bo + 16;
          for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
          for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
          for (let g = 0; g < 4; g++) {
            const g2 = g * 2, d1 = d * sc[g2], m1 = dmin * mn[g2], d2 = d * sc[g2 + 1], m2 = dmin * mn[g2 + 1];
            const u1 = 1 << g2, u2 = 1 << (g2 + 1), qo = bo + 48 + g * 32, x0 = xo + g * 64;
            let s1 = 0, s2 = 0;
            for (let l = 0; l < 32; l++) {
              const v = raw[qo + l], hb = raw[qh + l];
              s1 += ((v & 15) + ((hb & u1) ? 16 : 0)) * x[x0 + l];
              s2 += ((v >> 4) + ((hb & u2) ? 16 : 0)) * x[x0 + 32 + l];
            }
            acc += d1 * s1 - m1 * xs[sb + g2] + d2 * s2 - m2 * xs[sb + g2 + 1];
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q4k') { _mvQ4K(W.raw, r, c, x, y); return; }
    if (W.k === 'q6k') { _mvQ6K(W.raw, r, c, x, y); return; }
    const q = W.q, s = W.s, nb = c >> 5;
    for (let i = 0, qo = 0, so = 0; i < r; i++) {
      let acc = 0;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, qo += 32, so++) {
        const d = q[qo] * x[xo] + q[qo + 1] * x[xo + 1] + q[qo + 2] * x[xo + 2] + q[qo + 3] * x[xo + 3] + q[qo + 4] * x[xo + 4] + q[qo + 5] * x[xo + 5] + q[qo + 6] * x[xo + 6] + q[qo + 7] * x[xo + 7]
          + q[qo + 8] * x[xo + 8] + q[qo + 9] * x[xo + 9] + q[qo + 10] * x[xo + 10] + q[qo + 11] * x[xo + 11] + q[qo + 12] * x[xo + 12] + q[qo + 13] * x[xo + 13] + q[qo + 14] * x[xo + 14] + q[qo + 15] * x[xo + 15]
          + q[qo + 16] * x[xo + 16] + q[qo + 17] * x[xo + 17] + q[qo + 18] * x[xo + 18] + q[qo + 19] * x[xo + 19] + q[qo + 20] * x[xo + 20] + q[qo + 21] * x[xo + 21] + q[qo + 22] * x[xo + 22] + q[qo + 23] * x[xo + 23]
          + q[qo + 24] * x[xo + 24] + q[qo + 25] * x[xo + 25] + q[qo + 26] * x[xo + 26] + q[qo + 27] * x[xo + 27] + q[qo + 28] * x[xo + 28] + q[qo + 29] * x[xo + 29] + q[qo + 30] * x[xo + 30] + q[qo + 31] * x[xo + 31];
        acc += d * s[so];
      }
      y[i] = acc;
    }
  };
  const rowOf = (W, i, out) => {   /* 埋め込みの 1 行 */
    const c = W.c;
    const _finRow = () => {
      if (W.hdmdInv) {
        const hm = W.hdmdInv;
        _fwhtBlock(out, c, hm.bs);
        if (hm.signs) for (let j = 0; j < c; j++) out[j] *= hm.signs[j];
      }
    };
    if (W.k === 'ptq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nb128 = c >> 7;
      for (let b = 0, bo = i * nb128 * 28, oo = 0; b < nb128; b++, bo += 28) {
        const d = T[raw[bo + 26] | (raw[bo + 27] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[oo++] = lut[raw[bo + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 8; m++) out[oo++] = lut[raw[bo + 16 + m] * 5 + tr] * d;
        const h0 = raw[bo + 24] * 5, h1 = raw[bo + 25] * 5;
        for (let tr = 0; tr < 4; tr++) { out[oo++] = lut[h0 + tr] * d; out[oo++] = lut[h1 + tr] * d; }
      }
      _finRow();
      return;
    }
    if (W.k === 'q2g64') {
      const raw = W.raw, T = f16tab(), nb64 = c >> 6;
      for (let b = 0, bo = i * nb64 * 18, oo = 0; b < nb64; b++, bo += 18) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)];
        for (let j = 0; j < 16; j++) {
          const v = raw[bo + 2 + j];
          out[oo++] = ((v & 3) - 1) * d;
          out[oo++] = (((v >> 2) & 3) - 1) * d;
          out[oo++] = (((v >> 4) & 3) - 1) * d;
          out[oo++] = (((v >> 6) & 3) - 1) * d;
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'tq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 54, oo = 0; b < nbK; b++, bo += 54) {
        const d = T[raw[bo + 52] | (raw[bo + 53] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) out[oo++] = lut[raw[bo + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[oo++] = lut[raw[bo + 32 + m] * 5 + tr] * d;
        for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) out[oo++] = lut[raw[bo + 48 + m] * 5 + tr] * d;
      }
      _finRow();
      return;
    }
    if (W.k === 'tq2') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 66, oo = 0; b < nbK; b++, bo += 66) {
        const d = T[raw[bo + 64] | (raw[bo + 65] << 8)];
        for (let g = 0; g < 64; g += 32) {
          for (let sh = 0; sh < 8; sh += 2) {
            for (let m = 0; m < 32; m++) out[oo++] = (((raw[bo + g + m] >> sh) & 3) - 1) * d;
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'mxfp4') {
      const raw = W.raw, nb = c >> 5, lut = KVALUES_MXFP4;
      for (let b = 0, bo = i * nb * 17, oo = 0; b < nb; b++, bo += 17, oo += 32) {
        const d = E8M0_HALF[raw[bo]];
        for (let j = 0; j < 16; j++) { const v = raw[bo + 1 + j]; out[oo + j] = lut[v & 15] * d; out[oo + 16 + j] = lut[v >> 4] * d; }
      }
      _finRow();
      return;
    }
    if (W.k === 'f') { for (let j = 0; j < c; j++) out[j] = W.w[i * c + j]; _finRow(); return; }
    if (W.k === 'q4') {
      const q = W.q, s = W.s, nb = c >> 5, sb = i * nb, qb = sb * 16;
      for (let b = 0; b < nb; b++) {
        const sc = s[sb + b], qo = qb + b * 16, oo = b * 32;
        for (let j = 0; j < 16; j++) { const v = q[qo + j]; out[oo + j] = ((v & 15) - 8) * sc; out[oo + 16 + j] = ((v >> 4) - 8) * sc; }
      }
      return;
    }
    if (W.k === 't158') {
      const raw = W.raw, sc = W.scale || 1.0, cb = c >> 2, base = i * cb;
      for (let b = 0, oo = 0; b < cb; b++, oo += 4) {
        const v = raw[base + b];
        const t0 = v & 3, t1 = (v >> 2) & 3, t2 = (v >> 4) & 3, t3 = (v >> 6) & 3;
        out[oo] = t0 === 2 ? sc : t0 === 0 ? -sc : 0;
        out[oo + 1] = t1 === 2 ? sc : t1 === 0 ? -sc : 0;
        out[oo + 2] = t2 === 2 ? sc : t2 === 0 ? -sc : 0;
        out[oo + 3] = t3 === 2 ? sc : t3 === 0 ? -sc : 0;
      }
      return;
    }
    if (W.k === 'iq4nl') {
      const raw = W.raw, T = f16tab(), nb = c >> 5, lut = KVALUES_IQ4NL;
      for (let b = 0, bo = i * nb * 18; b < nb; b++, bo += 18) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], oo = b * 32;
        for (let j = 0; j < 16; j++) { const v = raw[bo + 2 + j]; out[oo + j] = lut[v & 15] * d; out[oo + 16 + j] = lut[v >> 4] * d; }
      }
      return;
    }
    if (W.k === 'iq4xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, lut = KVALUES_IQ4NL;
      for (let b = 0, bo = i * nbK * 136; b < nbK; b++, bo += 136) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], sh = raw[bo + 2] | (raw[bo + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((raw[bo + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32), qo = bo + 8 + ib * 16, oo = b * 256 + ib * 32;
          for (let j = 0; j < 16; j++) { const v = raw[qo + j]; out[oo + j] = lut[v & 15] * dl; out[oo + 16 + j] = lut[v >> 4] * dl; }
        }
      }
      return;
    }
    if (W.k === 'q2k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 84; b < nbK; b++, bo += 84) {
        const d = T[raw[bo + 80] | (raw[bo + 81] << 8)], dmin = T[raw[bo + 82] | (raw[bo + 83] << 8)];
        let is = 0, yo = b * 256;
        for (let half = 0; half < 2; half++) {
          const qo = bo + 16 + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let sc = raw[bo + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((raw[qo + l] >> shift) & 3) - ml;
            sc = raw[bo + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((raw[qo + 16 + l] >> shift) & 3) - ml;
          }
        }
      }
      return;
    }
    if (W.k === 'q3k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q3kSc;
      for (let b = 0, bo = i * nbK * 110; b < nbK; b++, bo += 110) {
        const hm = bo, qs = bo + 32, so = bo + 96, d = T[raw[bo + 108] | (raw[bo + 109] << 8)];
        const a0 = (raw[so] | (raw[so + 1] << 8) | (raw[so + 2] << 16) | (raw[so + 3] << 24)) >>> 0;
        const a1 = (raw[so + 4] | (raw[so + 5] << 8) | (raw[so + 6] << 16) | (raw[so + 7] << 24)) >>> 0;
        const a2 = (raw[so + 8] | (raw[so + 9] << 8) | (raw[so + 10] << 16) | (raw[so + 11] << 24)) >>> 0;
        const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4), p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
        const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4), p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
        for (let k = 0; k < 4; k++) { sc[k] = ((p0 >>> (k * 8)) & 63) - 32; sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32; sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32; sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32; }
        let is = 0, yo = b * 256, m = 1;
        for (let half = 0; half < 2; half++) {
          const qo = qs + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((raw[qo + l] >> shift) & 3) - ((raw[hm + l] & m) ? 0 : 4));
            dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((raw[qo + 16 + l] >> shift) & 3) - ((raw[hm + 16 + l] & m) ? 0 : 4));
            m <<= 1;
          }
        }
      }
      return;
    }
    if (W.k === 'q5k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn;
      for (let b = 0, bo = i * nbK * 176; b < nbK; b++, bo += 176) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4, qh = bo + 16;
        for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const u1 = 1 << (g * 2), u2 = 1 << (g * 2 + 1), qo = bo + 48 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) {
            const v = raw[qo + l], hb = raw[qh + l];
            out[oo + l] = d1 * ((v & 15) + ((hb & u1) ? 16 : 0)) - m1;
            out[oo + 32 + l] = d2 * ((v >> 4) + ((hb & u2) ? 16 : 0)) - m2;
          }
        }
      }
      return;
    }
    if (W.k === 'q4k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn;
      for (let b = 0, bo = i * nbK * 144; b < nbK; b++, bo += 144) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4;
        for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const qo = bo + 16 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) { const v = raw[qo + l]; out[oo + l] = d1 * (v & 15) - m1; out[oo + 32 + l] = d2 * (v >> 4) - m2; }
        }
      }
      return;
    }
    if (W.k === 'q6k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 210; b < nbK; b++, bo += 210) {
        const d = T[raw[bo + 208] | (raw[bo + 209] << 8)];
        for (let half = 0; half < 2; half++) {
          const ql = bo + half * 64, qh = bo + 128 + half * 32, sc = bo + 192 + half * 8, yo = b * 256 + half * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4, qv = raw[qh + l];
            const q1 = ((raw[ql + l] & 15) | ((qv & 3) << 4)) - 32;
            const q2 = ((raw[ql + l + 32] & 15) | (((qv >> 2) & 3) << 4)) - 32;
            const q3 = ((raw[ql + l] >> 4) | (((qv >> 4) & 3) << 4)) - 32;
            const q4 = ((raw[ql + l + 32] >> 4) | (((qv >> 6) & 3) << 4)) - 32;
            const s0 = raw[sc + is], s2 = raw[sc + is + 2], s4 = raw[sc + is + 4], s6 = raw[sc + is + 6];
            out[yo + l] = d * (s0 > 127 ? s0 - 256 : s0) * q1;
            out[yo + l + 32] = d * (s2 > 127 ? s2 - 256 : s2) * q2;
            out[yo + l + 64] = d * (s4 > 127 ? s4 - 256 : s4) * q3;
            out[yo + l + 96] = d * (s6 > 127 ? s6 - 256 : s6) * q4;
          }
        }
      }
      return;
    }
    const q = W.q, s = W.s, o = i * c, so = i * (c >> 5);
    for (let j = 0; j < c; j++) out[j] = q[o + j] * s[so + (j >> 5)];
  };
  const numMeta = (v, d) => { const n = typeof v === 'string' ? Number(v) : v; return typeof n === 'number' && isFinite(n) ? n : d; };
  /* 読んだ ファイル(parse の 戻り)→ 動かせる 模型。合わなければ {ok:false, why} */
  /* 頭の 言い分 → 形(cfg)と 字の つなぎ(merges)。どちらも 無ければ null */
  const metaOf = (m) => {
    const md = (m && m.meta) || {};
    let cfg = null, merges = null;
    if (m && m.kind === 'safepensor') {
      try { cfg = md.arch ? JSON.parse(md.arch) : null; } catch (e) { cfg = null; }
      try { merges = md.merges ? JSON.parse(md.merges) : null; } catch (e) { merges = null; }
      if (cfg && typeof cfg !== 'object') cfg = null;
      if (merges && !Array.isArray(merges)) merges = null;
    } else if (m) {
      const arch = typeof md['general.architecture'] === 'string' && md['general.architecture'] ? md['general.architecture'] : 'llama';
      const g = (k, fk) => (md[arch + '.' + k] !== undefined ? md[arch + '.' + k] : md['coldcode.' + (fk || k)]);
      const neoxArch = /^(qwen2|qwen3|qwen35|qwen3_next|qwen2moe|phi3|gemma\w*|lfm2|lfm2moe|lfm3|granite\w*|gptneox|stablelm|starcoder2|olmo2)$/i.test(arch);
      const rt = g('rope.type');
      const ropeNeox = rt !== undefined ? (rt === 2 || rt === 'neox') : neoxArch;
      const isGemma = /^gemma/i.test(arch);
      const isGemma4 = /^gemma4/i.test(arch);
      const isGpt2 = /^gpt2/i.test(arch);
      const isBert = /^(bert|nomic-bert|jina-bert)/i.test(arch);
      const isRwkv = /^rwkv/i.test(arch);
      const rawKv = g('attention.head_count_kv', 'head_count_kv');
      const kvHeadsArr = (Array.isArray(rawKv) || ArrayBuffer.isView(rawKv)) ? Array.from(rawKv) : null;
      const kvHeads = kvHeadsArr ? Math.max(1, ...kvHeadsArr) : numMeta(rawKv, 0);
      const rawSwa = g('attention.sliding_window_pattern');
      const swaPattern = (Array.isArray(rawSwa) || ArrayBuffer.isView(rawSwa)) ? Array.from(rawSwa).map(Boolean) : null;
      cfg = {
        arch: arch,
        heads: numMeta(g('attention.head_count', 'head_count'), 0),
        kvHeads: kvHeads,
        kvHeadsArr: kvHeadsArr,
        keyLen: numMeta(g('attention.key_length'), 0),
        keyLenSwa: numMeta(g('attention.key_length_swa'), 0),
        swaPattern: swaPattern,
        slidingWindow: numMeta(g('attention.sliding_window'), 0),
        ctx: numMeta(g('context_length'), 0),
        theta: numMeta(g('rope.freq_base'), 10000),
        thetaSwa: numMeta(g('rope.freq_base_swa'), 10000),
        eps: numMeta(g('attention.layer_norm_rms_epsilon'), numMeta(g('attention.layer_norm_epsilon'), 1e-5)),
        ropeNeox: ropeNeox,
        noRope: isGpt2 || isBert || isRwkv,
        bidirectional: isBert,
        embScale: numMeta(g('embedding_scale'), isGemma ? -1 : 1),
        residualScale: numMeta(g('residual_scale'), 1),
        logitScale: numMeta(g('logit_scale'), 1),
        logitSoftCap: numMeta(g('final_logit_softcapping'), 0),
        act: (isGemma || isGpt2 || isBert) ? 'gelu' : 'silu',
        attnScale: numMeta(g('attention.scale', 'attention_scale'), isGemma4 ? 1.0 : 0),
        ropeDim: numMeta(g('rope.dimension_count'), 0),
        ropeDimSwa: numMeta(g('rope.dimension_count_swa'), 0),
        sharedKvLayers: numMeta(g('attention.shared_kv_layers'), 0),
        pleDim: numMeta(g('embedding_length_per_layer_input'), 0),
        vNorm: isGemma4,
        shortconvLCache: numMeta(g('shortconv.l_cache'), 3),
        ssmStateSize: numMeta(g('ssm.state_size'), 128),
        ssmInnerSize: numMeta(g('ssm.inner_size'), 0),
        ssmConvKernel: numMeta(g('ssm.conv_kernel'), 4),
        ssmTimeStepRank: numMeta(g('ssm.time_step_rank'), 0),
        ssmGroupCount: numMeta(g('ssm.group_count'), 1),
        expertCount: numMeta(g('expert_count'), 0),
        expertUsed: numMeta(g('expert_used_count'), 0)
      };
      const mm = md['tokenizer.ggml.merges'] !== undefined ? md['tokenizer.ggml.merges'] : md['coldcode.merges'];
      if (mm && (Array.isArray(mm) || ArrayBuffer.isView(mm)) && (mm.length === 0 || typeof mm[0] === 'number') && mm.length % 2 === 0) { merges = []; for (let i = 0; i < mm.length; i += 2) merges.push([mm[i], mm[i + 1]]); }   /* 数の 並びは 型つきの 配列で 来る */
    }
    return { cfg: cfg, merges: merges };
  };
  /* 画面の 側の 字の 切り手(Worker に 模型を 渡した 時も 頼みを 切って 答えを 戻す ため)。合わなければ null */
  const tokOf = (m) => {
    try {
      const mt = metaOf(m), emb = m && m.ok ? tens(m, 'token_embd.weight') : null;
      if (!emb || emb.shape.length !== 2) return null;
      const tk = mkTokAuto(m, mt, emb.shape[0]);
      return tk && tk.n === emb.shape[0] ? tk : null;
    } catch (e) { return null; }
  };
  /* 複素フェーザ漸化式 RoPE テーブル生成 (trig 呼出を O(ctx*half) -> O(half) に削減、64歩毎再正規化で高精度維持) */
  const _buildRope = (ctx, hd, theta, ropeFreqs, ropeDim) => {
    const rotDim = (ropeDim > 0 && ropeDim < hd) ? ropeDim : hd;
    const half = rotDim >> 1, cos = new Float32Array(ctx * half), sin = new Float32Array(ctx * half);
    const invBase = Math.log(theta || 10000) * (-2 / rotDim);
    for (let i = 0; i < half; i++) {
      const rf = (ropeFreqs && i < ropeFreqs.length && ropeFreqs[i] > 0) ? ropeFreqs[i] : 1;
      const omega = Math.exp(i * invBase) / rf;
      const dc = Math.cos(omega), ds = Math.sin(omega);
      let c = 1, s = 0;
      for (let t = 0, off = i; t < ctx; t++, off += half) {
        cos[off] = c; sin[off] = s;
        const nc = c * dc - s * ds;
        const ns = s * dc + c * ds;
        if ((t & 63) === 63) {
          const inv = 1 / Math.hypot(nc, ns);
          c = nc * inv; s = ns * inv;
        } else { c = nc; s = ns; }
      }
    }
    return { cos: cos, sin: sin };
  };
  const _finalizeModel = (m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, extras) => {
    extras = extras || {};
    const md = m.meta || {}, emb = tens(m, 'token_embd.weight');
    const V = emb.shape[0], D = emb.shape[1], L = blk.length;
    const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H;
    const hd = cfg.keyLen || (D / H), kvDim = H_kv * hd;
    const lim = limits();
    const maxCtx = (opts && typeof opts.ctx === 'number' && opts.ctx >= 16) ? opts.ctx : lim.ctx;
    const ctx = Math.min(maxCtx, Math.max(16, cfg.ctx || 512));
    const tok = mkTokAuto(m, mt, V);
    if (!tok || tok.n !== V) return bad('tokenizer');
    const rMain = _buildRope(ctx, hd, cfg.theta || 10000, ropeFreqs, cfg.ropeDim || 0);
    const hasSwa = blk.some((b) => b.swa);
    const swaHd = cfg.keyLenSwa || hd;
    const rSwa = (hasSwa && (swaHd !== hd || (cfg.thetaSwa && cfg.thetaSwa !== cfg.theta))) ? _buildRope(ctx, swaHd, cfg.thetaSwa || 10000, null, cfg.ropeDimSwa || 0) : null;
    const sharedKv = cfg.sharedKvLayers > 0 ? Math.min(L, cfg.sharedKvLayers | 0) : 0;
    const kvSrcMap = sharedKv > 0 ? new Int32Array(L).fill(-1) : null;
    if (sharedKv > 0) {
      const firstShared = L - sharedKv;
      let lastSwa = -1, lastGlobal = -1;
      for (let i = 0; i < firstShared; i++) {
        if (blk[i].swa) lastSwa = i; else lastGlobal = i;
      }
      for (let i = firstShared; i < L; i++) {
        const src = blk[i].swa ? lastSwa : lastGlobal;
        if (src >= 0) { kvSrcMap[i] = src; blk[i].kvSrc = src; }
      }
    }
    let maxQDim = D, maxKvDim = kvDim;
    for (let i = 0; i < L; i++) {
      if (blk[i].qDim > maxQDim) maxQDim = blk[i].qDim;
      if (blk[i].kvDim > maxKvDim) maxKvDim = blk[i].kvDim;
    }
    const ropeNeox = !!(cfg.ropeNeox || cfg.rope_type === 'neox' || cfg.rope_type === 2);
    const embScale = cfg.embScale === -1 ? Math.sqrt(D) : (cfg.embScale || 1);
    const logitSoftCap = cfg.logitSoftCap || 0;
    const residualScale = cfg.residualScale || 1;
    const logitScale = cfg.logitScale || 1;
    return {
      ok: true, arch: cfg.arch || 'llama', V: V, D: D, L: L, H: H, H_kv: H_kv, kvDim: kvDim, maxQDim: maxQDim, maxKvDim: maxKvDim, hd: hd, FF: FF, ctx: ctx,
      eps: cfg.eps || 1e-5, ropeNeox: ropeNeox, ropeDim: cfg.ropeDim || 0, ropeDimSwa: cfg.ropeDimSwa || 0, noRope: !!cfg.noRope, bidirectional: !!cfg.bidirectional,
      embScale: embScale, residualScale: residualScale, logitScale: logitScale, logitSoftCap: logitSoftCap,
      act: cfg.act || 'silu', attnScale: cfg.attnScale || 0, vNorm: !!cfg.vNorm, kvSrcMap: kvSrcMap,
      pleDim: cfg.pleDim || 0, pleE: extras.pleE || null, pleReadRow: extras.pleReadRow || null, pleProj: extras.pleProj || null, pleNorm: extras.pleNorm || null,
      E: E, O: O, nf: nf, nfB: extras.nfB || null, posEmb: extras.posEmb || null, embNormW: extras.embNormW || null, embNormB: extras.embNormB || null,
      blk: blk, tok: tok, cos: rMain.cos, sin: rMain.sin,
      cosSwa: rSwa ? rSwa.cos : null, sinSwa: rSwa ? rSwa.sin : null,
      name: md.name || md['general.name'] || '', kind: m.kind
    };
  };
  const _slice3DExps = (m, t3, rawBuf, nExp, hm) => {
    if (!t3 || t3.shape.length !== 3 || t3.shape[0] !== nExp) return null;
    const r = t3.shape[1], c = t3.shape[2], expBytes = t3.nbytes / nExp;
    const baseOff = rawBuf ? 0 : t3.off, u8 = rawBuf || t3._u8 || m.u8;
    const out = new Array(nExp);
    for (let e = 0; e < nExp; e++) {
      const subT = { name: t3.name + '.' + e, dtype: t3.dtype, shape: [r, c], n: r * c, off: baseOff + e * expBytes, nbytes: expBytes, _u8: u8 };
      const qm = qmatFrom({ ok: true, u8: u8, by: { [subT.name]: subT } }, subT, null);
      if (!qm) return null;
      out[e] = hm ? hm.attach(qm, subT.name) : qm;
    }
    return out;
  };
  const _loadBlockSync = (m, cfg, i, D, H, H_kv, hd, W, N, F1, BIAS) => {
    const p = 'blk.' + i + '.';
    const hasFfnNorm = !!tens(m, p + 'ffn_norm.weight');
    const n1 = N(p + 'attn_norm'), n2 = hasFfnNorm ? N(p + 'ffn_norm') : N(p + 'post_attention_norm');
    if (!n1 || !n2) return null;
    const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
    const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
    const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
    const lqDim = H * lhd, lkvDim = lHkv * lhd;
    const b = { n1: n1, n1b: F1(p + 'attn_norm.bias', D), n2: n2, n2b: F1(p + 'ffn_norm.bias', D), swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
    const scIn = W(p + 'shortconv.in_proj');
    const ssmIn = W(p + 'ssm_in');
    const dnQkv = W(p + 'attn_qkv');
    const rwR = W(p + 'time_mix_receptance');
    if (rwR) {
      /* RWKV-6 / RWKV-7 純 RNN 層 (O(1) メモリ) */
      const rwK = W(p + 'time_mix_key'), rwV = W(p + 'time_mix_value'), rwO = W(p + 'time_mix_output');
      const rwDec = F1(p + 'time_mix_decay', D) || F1(p + 'time_mix_w0', D), rwFirst = F1(p + 'time_mix_first', D);
      const ckW = W(p + 'channel_mix_key'), cvW = W(p + 'channel_mix_value'), crW = W(p + 'channel_mix_receptance');
      if (!rwK || !rwV || !rwO || !ckW || !cvW || !crW) return null;
      b.rwkv = { rW: rwR, kW: rwK, vW: rwV, oW: rwO, decay: rwDec, first: rwFirst, ckW: ckW, cvW: cvW, crW: crW };
      b.kvDim = 0;
      return b;
    } else if (scIn) {
      const scConvT = tens(m, p + 'shortconv.conv.weight'), scOut = W(p + 'shortconv.out_proj');
      const scConv = scConvT ? toF32(m, scConvT) : null;
      if (!scConv || !scOut) return null;
      const K = Math.max(1, (scConv.length / D) | 0);
      b.shortconv = { inProj: scIn, conv: Float32Array.from(scConv), outProj: scOut, K: K, transposed: scConvT.shape.length === 2 && scConvT.shape[0] === K };
      b.kvDim = 0;
    } else if (ssmIn) {
      const ssmOut = W(p + 'ssm_out'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
      const ssmConv = ssmConvT ? toF32(m, ssmConvT) : null, ssmConvB = F1(p + 'ssm_conv1d.bias', 0);
      const dtBias = F1(p + 'ssm_dt.bias', 0), ssmA = F1(p + 'ssm_a', 0), ssmD = F1(p + 'ssm_d', 0), ssmNorm = F1(p + 'ssm_norm.weight', 0);
      if (!ssmOut || !ssmConv || !ssmA) return null;
      const dInner = cfg.ssmInnerSize || ssmOut.c;
      const dState = cfg.ssmStateSize || 128;
      const nHeads = ssmA.length;
      const nGroups = cfg.ssmGroupCount || 1;
      const dConv = (ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
      b.mamba2 = { inProj: ssmIn, conv: Float32Array.from(ssmConv), convBias: ssmConvB, dtBias: dtBias, ssmA: ssmA, ssmD: ssmD, norm: ssmNorm, outProj: ssmOut, dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, nGroups: nGroups, headDim: (dInner / nHeads) | 0 };
      b.kvDim = 0;
    } else if (dnQkv && tens(m, p + 'ssm_a')) {
      const ssmOut = W(p + 'ssm_out'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
      const ssmConv = ssmConvT ? toF32(m, ssmConvT) : null, ssmA = F1(p + 'ssm_a', 0), dtBias = F1(p + 'ssm_dt.bias', 0);
      const alphaW = W(p + 'ssm_alpha'), betaW = W(p + 'ssm_beta'), ssmNorm = F1(p + 'ssm_norm.weight', 0), gateW = W(p + 'attn_gate');
      if (!ssmOut || !ssmA) return null;
      const nHeads = ssmA.length, dOut = ssmOut.c, dv = (dOut / nHeads) | 0;
      const qkPerSide = (dnQkv.r - dOut) >> 1;
      const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
      const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
      const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
      b.deltanet = { qkv: dnQkv, conv: ssmConv ? Float32Array.from(ssmConv) : null, ssmA: ssmA, dtBias: dtBias, alpha: alphaW, beta: betaW, norm: ssmNorm, outProj: ssmOut, gate: gateW, nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv };
      b.kvDim = 0;
    } else if (dnQkv && !tens(m, p + 'ssm_a')) {
      /* GPT-2 / BERT 融合 QKV アテンション層 */
      b.qkv = dnQkv; b.qkvB = F1(p + 'attn_qkv.bias', dnQkv.r);
      b.o = W(p + 'attn_output'); b.ob = F1(p + 'attn_output.bias', D);
      if (!b.o) return null;
    } else {
      b.q = W(p + 'attn_q'); b.k = W(p + 'attn_k'); b.v = W(p + 'attn_v'); b.o = W(p + 'attn_output');
      const allowNoKv = cfg.sharedKvLayers > 0;
      if (!b.q || (!b.k && !allowNoKv) || !b.o) return null;
      if (!b.v && !cfg.vNorm && !allowNoKv) return null;
      const gW = W(p + 'attn_gate'); if (gW) b.attnGate = gW;
      const qb = BIAS(p + 'attn_q', lqDim), kb = BIAS(p + 'attn_k', lkvDim), vb = BIAS(p + 'attn_v', lkvDim), ob = BIAS(p + 'attn_output', D);
      if (qb === false || kb === false || vb === false || ob === false) return null;
      if (qb) b.qb = qb; if (kb) b.kb = kb; if (vb) b.vb = vb; if (ob) b.ob = ob;
      const qn = F1(p + 'attn_q_norm.weight', lhd), kn = F1(p + 'attn_k_norm.weight', lhd);
      if (qn) b.qn = qn; if (kn) b.kn = kn;
      const qDouble = b.q.r === lqDim * 2 && b.q.c === D;
      if (qDouble) b.qGateInterleaved = true;
      if ((!qDouble && b.q.r !== lqDim) || b.q.c !== D || (b.k && (b.k.r !== lkvDim || b.k.c !== D)) || (b.v && (b.v.r !== lkvDim || b.v.c !== D)) || b.o.r !== D || b.o.c !== lqDim) return null;
    }
    const router = W(p + 'ffn_gate_inp');
    if (router && router.c === D) {
      const nExp = cfg.expertCount || router.r, topK = Math.max(1, Math.min(nExp, cfg.expertUsed || 2)), experts = [];
      const gExpsT = tens(m, p + 'ffn_gate_exps.weight'), uExpsT = tens(m, p + 'ffn_up_exps.weight'), dExpsT = tens(m, p + 'ffn_down_exps.weight');
      if (gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3) {
        const gArr = _slice3DExps(m, gExpsT, null, nExp, null), uArr = _slice3DExps(m, uExpsT, null, nExp, null), dArr = _slice3DExps(m, dExpsT, null, nExp, null);
        if (!gArr || !uArr || !dArr) return null;
        for (let e = 0; e < nExp; e++) experts.push({ g: gArr[e], u: uArr[e], d: dArr[e] });
      } else {
        for (let e = 0; e < nExp; e++) {
          const eg = W(p + 'ffn_gate.' + e), eu = W(p + 'ffn_up.' + e), ed = W(p + 'ffn_down.' + e);
          if (!eg || !eu || !ed) return null;
          experts.push({ g: eg, u: eu, d: ed });
        }
      }
      const shg = W(p + 'ffn_gate_shexp'), shu = W(p + 'ffn_up_shexp'), shd = W(p + 'ffn_down_shexp');
      b.moe = { router: router, nExp: nExp, topK: topK, experts: experts, shared: (shg && shu && shd) ? { g: shg, u: shu, d: shd } : null };
    } else {
      b.g = W(p + 'ffn_gate'); b.u = W(p + 'ffn_up'); b.d = W(p + 'ffn_down');
      b.uB = F1(p + 'ffn_up.bias', 0); b.dB = F1(p + 'ffn_down.bias', D);
      if (!b.u || !b.d) return null;
      if (b.g && (b.g.c !== D || b.u.r !== b.g.r)) return null;
      if (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r) return null;
    }
    const pan = hasFfnNorm ? F1(p + 'post_attention_norm.weight', D) : null, pfn = F1(p + 'post_ffw_norm.weight', D), lsc = F1(p + 'layer_output_scale.weight', 1);
    if (pan) b.pan = pan; if (pfn) b.pfn = pfn; if (lsc) b.lsc = lsc[0];
    const pleGate = W(p + 'inp_gate'), pleProj = W(p + 'proj'), plePostNorm = F1(p + 'post_norm.weight', D);
    if (pleGate && pleProj) { b.pleGate = pleGate; b.pleProj = pleProj; if (plePostNorm) b.plePostNorm = plePostNorm; }
    return b;
  };
  const _parseHadamard = (m) => {
    const md = (m && m.meta) || {};
    const ver = numMeta(md['prism.hadamard.version'], 0);
    if (!ver) return null;
    const bs = numMeta(md['prism.hadamard.block_size'], 0) | 0;
    if (!bs || (bs & (bs - 1)) !== 0) return null;
    const wNames = new Set(Array.isArray(md['prism.hadamard.weight_names']) ? md['prism.hadamard.weight_names'] : []);
    const invNames = new Set(Array.isArray(md['prism.hadamard.inverse_weight_names']) ? md['prism.hadamard.inverse_weight_names'] : []);
    const signMap = Object.create(null);
    const widths = md['prism.hadamard.sign_widths'], vals = md['prism.hadamard.sign_values'];
    if (widths && vals) {
      let off = 0;
      for (let i = 0; i < widths.length; i++) {
        const w = widths[i] | 0;
        if (w > 0 && off + w <= vals.length) {
          const sv = new Int8Array(w);
          for (let j = 0; j < w; j++) sv[j] = vals[off + j] < 0 ? -1 : 1;
          signMap[w] = sv;
          off += w;
        }
      }
    }
    const gdnVGrouped = !!md['prism.hadamard.gdn_v_grouped'];
    const arch = typeof md['general.architecture'] === 'string' ? md['general.architecture'] : 'qwen35';
    const gdnNk = numMeta(md[arch + '.ssm.group_count'], 0) | 0;
    const gdnNv = numMeta(md[arch + '.ssm.time_step_rank'], 0) | 0;
    const attach = (qm, name) => {
      if (!qm) return qm;
      if (wNames.has(name) && (qm.c % bs) === 0) {
        let gdnPerm = null;
        if (gdnVGrouped && name.includes('.ssm_out.') && gdnNk > 0 && gdnNv > gdnNk && (gdnNv % gdnNk) === 0 && (qm.c % gdnNv) === 0) {
          gdnPerm = { hd: (qm.c / gdnNv) | 0, nk: gdnNk, rep: (gdnNv / gdnNk) | 0 };
        }
        qm.hdmd = { bs: bs, signs: signMap[qm.c] || null, gdnPerm: gdnPerm };
      }
      if (invNames.has(name) && (qm.c % bs) === 0) qm.hdmdInv = { bs: bs, signs: signMap[qm.c] || null };
      return qm;
    };
    return { bs: bs, attach: attach };
  };
  const load = (m, opts) => {
    if (!m || !m.ok) return bad('parse');
    try {
      const mt = metaOf(m), cfg = mt.cfg;
      if (!cfg) return bad('arch');
      const emb = tens(m, 'token_embd.weight'); if (!emb || emb.shape.length !== 2) return bad('shape:token_embd');
      const D = emb.shape[1];
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
      if (!L || L > 128) return bad('shape:blocks');
      const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H, hd = cfg.keyLen || (D / H);
      if (!Number.isInteger(hd) || hd % 2 || H % H_kv) return bad('shape:heads');
      const hm = _parseHadamard(m);
      const W = (n) => { const t = tens(m, n + '.weight'); if (!t) return null; const qm = qmatFrom(m, t, tens(m, n + '.scale')); return hm ? hm.attach(qm, t.name) : qm; };
      const N = (n) => { const t = tens(m, n + '.weight'); if (!t || t.n !== D) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const F1 = (n, len) => { const t = tens(m, n); if (!t || (len && t.n !== len)) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const BIAS = (n, len) => { const t = tens(m, n + '.bias'); if (!t) return null; if (t.n !== len) return false; const f = toF32(m, t); return f ? Float32Array.from(f) : false; };
      const E = W('token_embd'), nf = N('output_norm'); if (!E || !nf) return bad('weights');
      const O = tens(m, 'output.weight') ? W('output') : E;
      if (!O) return bad('weights:output');
      const blk = [];
      let FF = 0;
      for (let i = 0; i < L; i++) {
        const b = _loadBlockSync(m, cfg, i, D, H, H_kv, hd, W, N, F1, BIAS);
        if (!b) return bad('weights:blk.' + i);
        if (b.moe) { for (const ex of b.moe.experts) FF = Math.max(FF, ex.g.r); if (b.moe.shared) FF = Math.max(FF, b.moe.shared.g.r); }
        else if (b.rwkv) FF = Math.max(FF, b.rwkv.ckW.r);
        else if (b.u) FF = Math.max(FF, b.u.r);
        blk.push(b);
      }
      const ropeFreqs = F1('rope_freqs.weight', 0);
      const pleE = W('per_layer_token_embd'), pleProj = W('per_layer_model_proj'), pleNorm = F1('per_layer_proj_norm.weight', 0);
      const extras = { nfB: F1('output_norm.bias', D), posEmb: F1('position_embd.weight', 0), embNormW: F1('token_embd_norm.weight', D), embNormB: F1('token_embd_norm.bias', D), pleE: pleE, pleProj: pleProj, pleNorm: pleNorm };
      return _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, extras);
    } catch (e) { return bad('error'); }
  };
  /* ---- 2GB 超モデル用ストリーミング非同期ローダ (parseStream の結果からテンソル単位で読み込み、単一 ArrayBuffer 上限を回避) ---- */
  const loadStream = async (m, opts) => {
    if (!m || !m.ok) return bad('parse');
    if (!m.streaming || typeof m.readTensor !== 'function') return load(m, opts);
    try {
      const mt = metaOf(m), cfg = mt.cfg;
      if (!cfg) return bad('arch');
      const emb = tens(m, 'token_embd.weight'); if (!emb || emb.shape.length !== 2) return bad('shape:token_embd');
      const D = emb.shape[1];
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
      if (!L || L > 128) return bad('shape:blocks');
      const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H, hd = cfg.keyLen || (D / H);
      if (!Number.isInteger(hd) || hd % 2 || H % H_kv) return bad('shape:heads');
      const hm = _parseHadamard(m);
      const readW = async (n) => {
        const t = tens(m, n + '.weight'); if (!t) return null;
        const raw = await m.readTensor(t.name); if (!raw) return null;
        const st = tens(m, n + '.scale');
        const tmpBy = {};
        const tLoc = Object.assign({}, t, { off: 0, _u8: raw });
        tmpBy[t.name] = tLoc;
        let stLoc = null;
        if (st) {
          const sRaw = await m.readTensor(st.name);
          if (sRaw) { stLoc = Object.assign({}, st, { off: 0, _u8: sRaw }); tmpBy[st.name] = stLoc; }
        }
        const qm = qmatFrom({ ok: true, u8: raw, by: tmpBy, _ownedRaw: true }, tLoc, stLoc);
        return hm ? hm.attach(qm, t.name) : qm;
      };
      const readF1 = async (name, len) => {
        const t = tens(m, name); if (!t || (len && t.n !== len)) return null;
        const f = await m.readTensorF32(t.name);
        return f ? Float32Array.from(f) : null;
      };
      const readN = (n) => readF1(n + '.weight', D);
      const readBias = async (n, len) => {
        const t = tens(m, n + '.bias'); if (!t) return null;
        if (t.n !== len) return false;
        const f = await m.readTensorF32(t.name);
        return f ? Float32Array.from(f) : false;
      };
      const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
      const yieldFrame = () => new Promise((r) => setTimeout(r, 0));
      const totalFileBytes = (m.source && m.source.byteLength) || 0;
      const devMemGB = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 0;
      const lazyThreshold = devMemGB >= 8 ? 2560 * 1024 * 1024 : 1536 * 1024 * 1024;
      const streamGpu = (opts && opts.gpu && opts.gpu.kind === 'webgpu' && typeof opts.gpu.preuploadWeight === 'function') ? opts.gpu : null;
      const gpuOffloadLayers = !!(streamGpu && isBrowser && totalFileBytes > lazyThreshold && totalFileBytes <= 10 * 1024 * 1024 * 1024 && !(opts && opts.lazyLayers === true));
      const lazyLayers = (opts && opts.lazyLayers !== undefined) ? !!opts.lazyLayers : (!gpuOffloadLayers && isBrowser && totalFileBytes > lazyThreshold);
      const E = await readW('token_embd'), nf = await readN('output_norm');
      if (!E || !nf) return bad('weights');
      const O = tens(m, 'output.weight') ? await readW('output') : E;
      if (!O) return bad('weights:output');
      const loadOneLayer = async (i) => {
        const p = 'blk.' + i + '.';
        const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
        const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
        const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
        const lqDim = H * lhd, lkvDim = lHkv * lhd;
        const hasFfnNorm = !!tens(m, p + 'ffn_norm.weight');
        const [n1, n2, scIn, ssmIn, dnQkv] = await Promise.all([
          readN(p + 'attn_norm'),
          hasFfnNorm ? readN(p + 'ffn_norm') : readN(p + 'post_attention_norm'),
          readW(p + 'shortconv.in_proj'),
          readW(p + 'ssm_in'),
          readW(p + 'attn_qkv')
        ]);
        const b = { n1: n1, n2: n2, swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
        if (!b.n1 || !b.n2) return bad('weights:' + p);
        let layerFF = 0;
        if (scIn) {
          const scConvT = tens(m, p + 'shortconv.conv.weight');
          const [scConv, scOut] = await Promise.all([scConvT ? readF1(scConvT.name, 0) : null, readW(p + 'shortconv.out_proj')]);
          if (!scConv || !scOut) return bad('weights:' + p + 'shortconv');
          const K = Math.max(1, (scConv.length / D) | 0);
          b.shortconv = { inProj: scIn, conv: scConv, outProj: scOut, K: K, transposed: scConvT.shape.length === 2 && scConvT.shape[0] === K };
          b.kvDim = 0;
        } else if (ssmIn) {
          const ssmConvT = tens(m, p + 'ssm_conv1d.weight');
          const [ssmOut, ssmConv, ssmConvB, dtBias, ssmA, ssmD, ssmNorm] = await Promise.all([
            readW(p + 'ssm_out'), ssmConvT ? readF1(ssmConvT.name, 0) : null, readF1(p + 'ssm_conv1d.bias', 0),
            readF1(p + 'ssm_dt.bias', 0), readF1(p + 'ssm_a', 0), readF1(p + 'ssm_d', 0), readF1(p + 'ssm_norm.weight', 0)
          ]);
          if (!ssmOut || !ssmConv || !ssmA) return bad('weights:' + p + 'mamba2');
          const dInner = cfg.ssmInnerSize || ssmOut.c, dState = cfg.ssmStateSize || 128, nHeads = ssmA.length, nGroups = cfg.ssmGroupCount || 1;
          const dConv = (ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
          b.mamba2 = { inProj: ssmIn, conv: ssmConv, convBias: ssmConvB, dtBias: dtBias, ssmA: ssmA, ssmD: ssmD, norm: ssmNorm, outProj: ssmOut, dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, nGroups: nGroups, headDim: (dInner / nHeads) | 0 };
          b.kvDim = 0;
        } else if (dnQkv && tens(m, p + 'ssm_a')) {
          const ssmConvT = tens(m, p + 'ssm_conv1d.weight');
          const [ssmOut, ssmConv, ssmA, dtBias, alphaW, betaW, ssmNorm, gateW] = await Promise.all([
            readW(p + 'ssm_out'), ssmConvT ? readF1(ssmConvT.name, 0) : null, readF1(p + 'ssm_a', 0), readF1(p + 'ssm_dt.bias', 0),
            readW(p + 'ssm_alpha'), readW(p + 'ssm_beta'), readF1(p + 'ssm_norm.weight', 0), readW(p + 'attn_gate')
          ]);
          if (!ssmOut || !ssmA) return bad('weights:' + p + 'deltanet');
          const nHeads = ssmA.length, dOut = ssmOut.c, dv = (dOut / nHeads) | 0;
          const qkPerSide = (dnQkv.r - dOut) >> 1;
          const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
          const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
          const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
          b.deltanet = { qkv: dnQkv, conv: ssmConv, ssmA: ssmA, dtBias: dtBias, alpha: alphaW, beta: betaW, norm: ssmNorm, outProj: ssmOut, gate: gateW, nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv };
          b.kvDim = 0;
        } else {
          const [bq, bk, bv, bo, gW, qb, kb, vb, ob, qn, kn] = await Promise.all([
            readW(p + 'attn_q'), readW(p + 'attn_k'), readW(p + 'attn_v'), readW(p + 'attn_output'),
            readW(p + 'attn_gate'), readBias(p + 'attn_q', lqDim), readBias(p + 'attn_k', lkvDim),
            readBias(p + 'attn_v', lkvDim), readBias(p + 'attn_output', D),
            readF1(p + 'attn_q_norm.weight', lhd), readF1(p + 'attn_k_norm.weight', lhd)
          ]);
          b.q = bq; b.k = bk; b.v = bv; b.o = bo;
          const allowNoKv = cfg.sharedKvLayers > 0;
          if (!b.q || (!b.k && !allowNoKv) || !b.o) return bad('weights:' + p);
          if (!b.v && !cfg.vNorm && !allowNoKv) return bad('weights:' + p + 'v');
          if (gW) b.attnGate = gW;
          if (qb === false || kb === false || vb === false || ob === false) return bad('shape:' + p + 'bias');
          if (qb) b.qb = qb; if (kb) b.kb = kb; if (vb) b.vb = vb; if (ob) b.ob = ob;
          if (qn) b.qn = qn; if (kn) b.kn = kn;
          const qDouble = b.q.r === lqDim * 2 && b.q.c === D;
          if (qDouble) b.qGateInterleaved = true;
          if ((!qDouble && b.q.r !== lqDim) || b.q.c !== D || (b.k && (b.k.r !== lkvDim || b.k.c !== D)) || (b.v && (b.v.r !== lkvDim || b.v.c !== D)) || b.o.r !== D || b.o.c !== lqDim) return bad('shape:' + p + 'attn');
        }
        const router = await readW(p + 'ffn_gate_inp');
        if (router && router.c === D) {
          const nExp = cfg.expertCount || router.r, topK = Math.max(1, Math.min(nExp, cfg.expertUsed || 2)), experts = [];
          const gExpsT = tens(m, p + 'ffn_gate_exps.weight'), uExpsT = tens(m, p + 'ffn_up_exps.weight'), dExpsT = tens(m, p + 'ffn_down_exps.weight');
          if (gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3) {
            const [gRaw, uRaw, dRaw] = await Promise.all([m.readTensor(gExpsT.name), m.readTensor(uExpsT.name), m.readTensor(dExpsT.name)]);
            const gArr = gRaw ? _slice3DExps(m, gExpsT, gRaw, nExp, hm) : null;
            const uArr = uRaw ? _slice3DExps(m, uExpsT, uRaw, nExp, hm) : null;
            const dArr = dRaw ? _slice3DExps(m, dExpsT, dRaw, nExp, hm) : null;
            if (!gArr || !uArr || !dArr) return bad('weights:' + p + 'exps');
            for (let e = 0; e < nExp; e++) { layerFF = Math.max(layerFF, gArr[e].r); experts.push({ g: gArr[e], u: uArr[e], d: dArr[e] }); }
          } else {
            for (let e = 0; e < nExp; e++) {
              const [eg, eu, ed] = await Promise.all([readW(p + 'ffn_gate.' + e), readW(p + 'ffn_up.' + e), readW(p + 'ffn_down.' + e)]);
              if (!eg || !eu || !ed) return bad('weights:' + p + 'expert.' + e);
              layerFF = Math.max(layerFF, eg.r); experts.push({ g: eg, u: eu, d: ed });
            }
          }
          const [shg, shu, shd] = await Promise.all([readW(p + 'ffn_gate_shexp'), readW(p + 'ffn_up_shexp'), readW(p + 'ffn_down_shexp')]);
          b.moe = { router: router, nExp: nExp, topK: topK, experts: experts, shared: (shg && shu && shd) ? { g: shg, u: shu, d: shd } : null };
          if (shg) layerFF = Math.max(layerFF, shg.r);
        } else {
          const [bg, bu, bd] = await Promise.all([readW(p + 'ffn_gate'), readW(p + 'ffn_up'), readW(p + 'ffn_down')]);
          b.g = bg; b.u = bu; b.d = bd;
          if (!b.u || !b.d) return bad('weights:' + p + 'ffn');
          layerFF = Math.max(layerFF, b.u.r);
          if (b.g && (b.g.c !== D || b.u.r !== b.g.r)) return bad('shape:' + p + 'ffn');
          if (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r) return bad('shape:' + p + 'ffn');
        }
        const [pan, pfn, lsc, pleGate, pleProj, plePostNorm] = await Promise.all([
          hasFfnNorm ? readF1(p + 'post_attention_norm.weight', D) : null,
          readF1(p + 'post_ffw_norm.weight', D),
          readF1(p + 'layer_output_scale.weight', 1),
          readW(p + 'inp_gate'),
          readW(p + 'proj'),
          readF1(p + 'post_norm.weight', D)
        ]);
        if (pan) b.pan = pan; if (pfn) b.pfn = pfn; if (lsc) b.lsc = lsc[0];
        if (pleGate && pleProj) { b.pleGate = pleGate; b.pleProj = pleProj; if (plePostNorm) b.plePostNorm = plePostNorm; }
        b._ff = layerFF;
        return b;
      };
      const blk = [];
      let FF = 0;
      const onProg = opts && typeof opts.onProgress === 'function' ? opts.onProgress : null;
      if (lazyLayers) {
        /* 2GB超ブラウザ省メモリモード: 各層の重みは推論時に File.slice() で1層ずつ先読み・解放 */
        for (let i = 0; i < L; i++) {
          const p = 'blk.' + i + '.';
          const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
          const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
          const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
          const lqDim = H * lhd, lkvDim = lHkv * lhd;
          const stub = { _lazy: true, swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
          if (tens(m, p + 'shortconv.in_proj.weight')) {
            const scInT = tens(m, p + 'shortconv.in_proj.weight'), scConvT = tens(m, p + 'shortconv.conv.weight'), scOutT = tens(m, p + 'shortconv.out_proj.weight');
            stub.shortconv = { K: scConvT ? Math.max(1, (scConvT.n / D) | 0) : 4, inProj: { r: scInT.shape[0], c: scInT.shape[1] }, outProj: scOutT ? { r: scOutT.shape[0], c: scOutT.shape[1] } : { r: D, c: D } };
            stub.kvDim = 0;
          } else if (tens(m, p + 'ssm_in.weight')) {
            const ssmInT = tens(m, p + 'ssm_in.weight'), ssmOutT = tens(m, p + 'ssm_out.weight'), ssmAT = tens(m, p + 'ssm_a'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
            const dInner = cfg.ssmInnerSize || (ssmOutT ? ssmOutT.shape[1] : D), dState = cfg.ssmStateSize || 128, nHeads = ssmAT ? ssmAT.n : H;
            const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
            stub.mamba2 = { dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, headDim: (dInner / nHeads) | 0, inProj: { r: ssmInT.shape[0], c: ssmInT.shape[1] }, outProj: ssmOutT ? { r: ssmOutT.shape[0], c: ssmOutT.shape[1] } : { r: D, c: dInner } };
            stub.kvDim = 0;
          } else if (tens(m, p + 'attn_qkv.weight') && tens(m, p + 'ssm_a')) {
            const dnQkvT = tens(m, p + 'attn_qkv.weight'), ssmOutT = tens(m, p + 'ssm_out.weight'), ssmAT = tens(m, p + 'ssm_a'), ssmConvT = tens(m, p + 'ssm_conv1d.weight'), gateT = tens(m, p + 'attn_gate.weight');
            const nHeads = ssmAT.n, dOut = ssmOutT ? ssmOutT.shape[1] : D, dv = (dOut / nHeads) | 0;
            const qkPerSide = (dnQkvT.shape[0] - dOut) >> 1;
            const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
            const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
            const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
            stub.deltanet = { nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv, qkv: { r: dnQkvT.shape[0], c: dnQkvT.shape[1] }, outProj: { r: ssmOutT ? ssmOutT.shape[0] : D, c: dOut }, gate: gateT ? { r: gateT.shape[0], c: gateT.shape[1] } : null };
            stub.kvDim = 0;
          }
          const gT = tens(m, p + 'ffn_gate.weight') || tens(m, p + 'ffn_gate.0.weight') || tens(m, p + 'ffn_gate_exps.weight');
          if (gT) {
            if (gT.shape.length === 2) FF = Math.max(FF, gT.shape[0]);
            else if (gT.shape.length === 3) FF = Math.max(FF, gT.shape[1]);
          }
          blk.push(stub);
        }
        if (onProg) onProg({ layer: L, totalLayers: L, pct: 100 });
        const [ropeFreqs, pleProj, pleNorm] = await Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
        const pleET = tens(m, 'per_layer_token_embd.weight');
        const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? async (tokId, outF64) => {
          const rowB = pleET.nbytes / pleET.shape[0];
          const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
          const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: raw };
          const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
          if (qm) rowOf(qm, 0, outF64);
        } : null;
        const outM = _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm });
        if (outM.ok) {
          const estPerLayer = Math.max(1, totalFileBytes / Math.max(1, L));
          const ramB = (limits().ramBudget) || (devMemGB >= 8 ? 2048 * 1024 * 1024 : 512 * 1024 * 1024);
          const pinBudget = Math.max(384 * 1024 * 1024, Math.min(3200 * 1024 * 1024, Math.floor(ramB * 0.45)));
          const pinnedLayers = Math.max(0, Math.min(L, Math.floor(pinBudget / estPerLayer)));
          const pinCache = new Array(pinnedLayers);
          outM._lazyLayers = true;
          outM._pinnedLayers = pinnedLayers;
          outM._loadLayer = async (li) => {
            if (li < pinnedLayers && pinCache[li]) return pinCache[li];
            const loadedL = await loadOneLayer(li);
            if (loadedL && loadedL.ok !== false && outM.kvSrcMap && outM.kvSrcMap[li] >= 0) loadedL.kvSrc = outM.kvSrcMap[li];
            if (li < pinnedLayers && loadedL && loadedL.ok !== false) pinCache[li] = loadedL;
            return loadedL;
          };
        }
        return outM;
      }
      let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
      const _offloadLayerToGpu = (b) => {
        if (!gpuOffloadLayers || !streamGpu || !b) return;
        const up = (W) => { if (W && _isGpuMat(W) && streamGpu.preuploadWeight(W)) { W.raw = null; W.q = null; W.s = null; W.w = null; W._gpuOnly = true; } };
        up(b.q); up(b.k); up(b.v); up(b.o); up(b.attnGate); up(b.g); up(b.u); up(b.d); up(b.pleGate); up(b.pleProj);
        if (b.deltanet) { up(b.deltanet.qkv); up(b.deltanet.outProj); up(b.deltanet.gate); up(b.deltanet.alpha); up(b.deltanet.beta); }
        if (b.shortconv) { up(b.shortconv.inProj); up(b.shortconv.outProj); }
        if (b.mamba2) { up(b.mamba2.inProj); up(b.mamba2.outProj); }
      };
      if (gpuOffloadLayers && streamGpu) {
        streamGpu.preuploadWeight(O);
        if (O !== E && _isGpuMat(O)) { O.raw = null; O.q = null; O.s = null; O.w = null; O._gpuOnly = true; }
      }
      for (let i = 0; i < L; i++) {
        if (opts && typeof opts.isAborted === 'function' && opts.isAborted()) {
          if (streamGpu && typeof streamGpu.clearCache === 'function') streamGpu.clearCache();
          return bad('aborted');
        }
        const b = await loadOneLayer(i);
        if (!b || b.ok === false) return b || bad('weights:blk.' + i);
        _offloadLayerToGpu(b);
        FF = Math.max(FF, b._ff || 0);
        blk.push(b);
        if (onProg) onProg({ layer: i + 1, totalLayers: L, pct: Math.round(((i + 1) * 100) / L) });
        if (isBrowser) {
          const now = typeof performance !== 'undefined' ? performance.now() : 0;
          if (!lastYield || now - lastYield >= 14) { await yieldFrame(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
        }
      }
      const [ropeFreqs, pleProj, pleNorm] = await Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
      const pleET = tens(m, 'per_layer_token_embd.weight');
      const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? async (tokId, outF64) => {
        const rowB = pleET.nbytes / pleET.shape[0];
        const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
        const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: raw };
        const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
        if (qm) rowOf(qm, 0, outF64);
      } : null;
      return _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm });
    } catch (e) { return bad('error'); }
  };

  /* ---- 1 回の 会話の 控え(KV: f32 / f16 / q8 量子化 + Attention Sink + 層別 KV 次元対応)と 一歩 ---- */
  const session = (M, opt) => {
    opt = opt || {};
    const D = M.D, qD = M.maxQDim || D, kvD = M.maxKvDim || M.kvDim || D, F = M.FF, ctx = M.ctx;
    const kvQuant = (opt.kvQuant === 'f16' || opt.kvQuant === 'q8') ? opt.kvQuant : 'f32';
    const sink = opt.attentionSink ? Math.max(0, Math.min(opt.attentionSink | 0, ctx - 2)) : 0;
    const hasGate = M.blk.some((bl) => bl && bl.attnGate);
    const S = { M: M, pos: 0, seen: 0, sink: sink, steering: opt.steering || null, kvQuant: kvQuant, x: new Float64Array(D), h: new Float64Array(D), q: new Float64Array(qD), k: new Float64Array(kvD), v: new Float64Array(kvD), a: new Float64Array(qD), ag: hasGate ? new Float64Array(qD) : null, t: new Float64Array(D),
      g: new Float64Array(F), u: new Float64Array(F), sc: new Float64Array(ctx), logits: new Float32Array(M.V), K: [], Vc: [], Ks: kvQuant === 'q8' ? [] : null, Vs: kvQuant === 'q8' ? [] : null, rec: [] };
    for (let l = 0; l < M.L; l++) {
      const bl = M.blk[l];
      const lkv = (bl && bl.kvDim !== undefined) ? bl.kvDim : (M.kvDim || D);
      if (lkv > 0) {
        if (kvQuant === 'f16') { S.K.push(new Uint16Array(ctx * lkv)); S.Vc.push(new Uint16Array(ctx * lkv)); }
        else if (kvQuant === 'q8') { S.K.push(new Int8Array(ctx * lkv)); S.Vc.push(new Int8Array(ctx * lkv)); S.Ks.push(new Float32Array(ctx)); S.Vs.push(new Float32Array(ctx)); }
        else { S.K.push(new Float32Array(ctx * lkv)); S.Vc.push(new Float32Array(ctx * lkv)); }
      } else {
        S.K.push(null); S.Vc.push(null);
        if (kvQuant === 'q8') { S.Ks.push(null); S.Vs.push(null); }
      }
      if (bl && bl.shortconv) {
        S.rec.push({ kind: 'shortconv', hist: new Float64Array(Math.max(1, bl.shortconv.K - 1) * D), proj: new Float64Array(bl.shortconv.inProj.r), y: new Float64Array(D) });
      } else if (bl && bl.mamba2) {
        const mb = bl.mamba2, dConvDim = mb.dInner + 2 * mb.nGroups * mb.dState;
        S.rec.push({ kind: 'mamba2', convHist: new Float64Array(Math.max(1, mb.dConv - 1) * dConvDim), hState: new Float64Array(mb.nHeads * mb.headDim * mb.dState), u: new Float64Array(mb.inProj.r), xbc: new Float64Array(dConvDim), y: new Float64Array(mb.dInner) });
      } else if (bl && bl.deltanet) {
        const dn = bl.deltanet;
        S.rec.push({ kind: 'deltanet', convHist: new Float64Array(Math.max(1, dn.dConv - 1) * dn.qkv.r), hState: new Float64Array(dn.nHeads * dn.dk * dn.dv), qkv: new Float64Array(dn.qkv.r), qkvC: new Float64Array(dn.qkv.r), alpha: new Float64Array(dn.nHeads), beta: new Float64Array(dn.nHeads), y: new Float64Array(dn.outProj.c), gBuf: dn.gate ? new Float64Array(dn.gate.r) : null });
      } else if (bl && bl.rwkv) {
        const rw = bl.rwkv;
        S.rec.push({ kind: 'rwkv', prevX: new Float64Array(D), prevC: new Float64Array(D), wkvNum: new Float64Array(D), wkvDen: new Float64Array(D), r: new Float64Array(D), k: new Float64Array(D), v: new Float64Array(D), wkv: new Float64Array(D), ck: new Float64Array(rw.ckW.r) });
      } else {
        S.rec.push(null);
      }
    }
    return S;
  };
  /* Attention Sink (StreamingLLM): 先頭 sink トークンを保持しつつ古いウィンドウをシフトし実質無限コンテキスト化 */
  const kvShiftSink = (S) => {
    const M = S.M, ctx = M.ctx, sink = S.sink;
    if (!(sink > 0) || S.pos < ctx) return false;
    const drop = Math.max(1, (ctx - sink) >> 2);
    const keepFrom = sink + drop, keepLen = ctx - keepFrom;
    for (let l = 0; l < M.L; l++) {
      if (!S.K[l]) continue;
      const kvD = (M.blk[l] && M.blk[l].kvDim) || M.kvDim || M.D;
      const dstOff = sink * kvD, srcOff = keepFrom * kvD, endOff = ctx * kvD;
      S.K[l].copyWithin(dstOff, srcOff, endOff);
      S.Vc[l].copyWithin(dstOff, srcOff, endOff);
      if (S.Ks && S.Ks[l]) { S.Ks[l].copyWithin(sink, keepFrom, ctx); S.Vs[l].copyWithin(sink, keepFrom, ctx); }
    }
    S.pos = sink + keepLen;
    return true;
  };
  const kvWrite = (S, l, pos, kvD) => {
    const K = S.K[l], Vc = S.Vc[l], ko = pos * kvD;
    if (S.kvQuant === 'f16') {
      for (let i = 0; i < kvD; i++) { K[ko + i] = f2h(S.k[i]); Vc[ko + i] = f2h(S.v[i]); }
    } else if (S.kvQuant === 'q8') {
      let ak = 0, av = 0;
      for (let i = 0; i < kvD; i++) { const a = Math.abs(S.k[i]), b = Math.abs(S.v[i]); if (a > ak) ak = a; if (b > av) av = b; }
      const sk = ak / 127, ik = sk ? 127 / ak : 0, sv = av / 127, iv = sv ? 127 / av : 0;
      S.Ks[l][pos] = sk; S.Vs[l][pos] = sv;
      for (let i = 0; i < kvD; i++) {
        let qk = Math.round(S.k[i] * ik), qv = Math.round(S.v[i] * iv);
        if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        K[ko + i] = qk; Vc[ko + i] = qv;
      }
    } else {
      for (let i = 0; i < kvD; i++) { K[ko + i] = S.k[i]; Vc[ko + i] = S.v[i]; }
    }
  };
  const kvAttn = (S, l, pos, M, kvD, hd, gqa, win) => {
    const K = S.K[l], Vc = S.Vc[l], a = S.a, sq = S.q, sc = S.sc, sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(hd));
    const kvq = S.kvQuant, T = kvq === 'f16' ? f16tab() : null, Ks = S.Ks ? S.Ks[l] : null, Vs = S.Vs ? S.Vs[l] : null;
    const t0 = (win > 0 && pos >= win) ? (pos - win + 1) : 0, hd4 = hd - 3;
    for (let hh = 0; hh < M.H; hh++) {
      const b = hh * hd, bkv = ((hh / gqa) | 0) * hd; let mx = -Infinity;
      if (kvq === 'f16') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * T[K[o + i]] + sq[b + i + 1] * T[K[o + i + 1]] + sq[b + i + 2] * T[K[o + i + 2]] + sq[b + i + 3] * T[K[o + i + 3]];
          for (; i < hd; i++) d += sq[b + i] * T[K[o + i]];
          d *= sc1; sc[t] = d; if (d > mx) mx = d;
        }
      } else if (kvq === 'q8') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d *= Ks[t] * sc1; sc[t] = d; if (d > mx) mx = d;
        }
      } else {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d *= sc1; sc[t] = d; if (d > mx) mx = d;
        }
      }
      let z = 0; for (let t = t0; t <= pos; t++) { const e = Math.exp(sc[t] - mx); sc[t] = e; z += e; }
      const invZ = 1 / z;
      for (let i = 0; i < hd; i++) a[b + i] = 0;
      if (kvq === 'f16') {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ, o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * T[Vc[o + i]]; a[b + i + 1] += w * T[Vc[o + i + 1]]; a[b + i + 2] += w * T[Vc[o + i + 2]]; a[b + i + 3] += w * T[Vc[o + i + 3]]; }
          for (; i < hd; i++) a[b + i] += w * T[Vc[o + i]];
        }
      } else if (kvq === 'q8') {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ * Vs[t], o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * Vc[o + i]; a[b + i + 1] += w * Vc[o + i + 1]; a[b + i + 2] += w * Vc[o + i + 2]; a[b + i + 3] += w * Vc[o + i + 3]; }
          for (; i < hd; i++) a[b + i] += w * Vc[o + i];
        }
      } else {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ, o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * Vc[o + i]; a[b + i + 1] += w * Vc[o + i + 1]; a[b + i + 2] += w * Vc[o + i + 2]; a[b + i + 3] += w * Vc[o + i + 3]; }
          for (; i < hd; i++) a[b + i] += w * Vc[o + i];
        }
      }
    }
  };
  const rms = (x, w, eps, out) => {
    const n = x.length, n4 = n - 3;
    let s = 0, i = 0;
    for (; i < n4; i += 4) s += x[i] * x[i] + x[i + 1] * x[i + 1] + x[i + 2] * x[i + 2] + x[i + 3] * x[i + 3];
    for (; i < n; i++) s += x[i] * x[i];
    const r = 1 / Math.sqrt(s / n + eps);
    for (i = 0; i < n4; i += 4) {
      out[i] = x[i] * r * w[i]; out[i + 1] = x[i + 1] * r * w[i + 1];
      out[i + 2] = x[i + 2] * r * w[i + 2]; out[i + 3] = x[i + 3] * r * w[i + 3];
    }
    for (; i < n; i++) out[i] = x[i] * r * w[i];
  };
  const rmsHead = (v, nH, hd, w, eps) => {
    for (let hh = 0; hh < nH; hh++) {
      const b = hh * hd;
      let s = 0;
      for (let i = 0; i < hd; i++) s += v[b + i] * v[b + i];
      const r = 1 / Math.sqrt(s / hd + eps);
      for (let i = 0; i < hd; i++) v[b + i] = v[b + i] * r * w[i];
    }
  };
  const rmsHeadNoWeight = (v, nH, hd, eps) => {
    for (let hh = 0; hh < nH; hh++) {
      const b = hh * hd;
      let s = 0;
      for (let i = 0; i < hd; i++) s += v[b + i] * v[b + i];
      const r = 1 / Math.sqrt(s / hd + eps);
      for (let i = 0; i < hd; i++) v[b + i] *= r;
    }
  };
  /* 統一ストライド・2ペア展開 複素回転カーネル (ゼロアロケーション) */
  const ropeAt = (M, v, pos, nH, hdIn, cosIn, sinIn) => {
    const hd = hdIn || M.hd, rotDim = (M.ropeDim > 0 && M.ropeDim < hd) ? M.ropeDim : hd, half = rotDim >> 1, co = pos * half, H = nH || M.H;
    const cs = cosIn || M.cos, sn = sinIn || M.sin, half2 = half & ~1;
    const stepStride = M.ropeNeox ? 1 : 2;
    const mateDelta = M.ropeNeox ? half : 1;
    const step2 = stepStride << 1;
    for (let h = 0, base = 0; h < H; h++, base += hd) {
      let i = 0, p = base;
      for (; i < half2; i += 2, p += step2) {
        const q = p + stepStride;
        const c0 = cs[co + i], s0 = sn[co + i], re0 = v[p], im0 = v[p + mateDelta];
        const c1 = cs[co + i + 1], s1 = sn[co + i + 1], re1 = v[q], im1 = v[q + mateDelta];
        v[p + mateDelta] = im0 * c0 + re0 * s0;
        v[p] = -(im0 * s0) + re0 * c0;
        v[q + mateDelta] = im1 * c1 + re1 * s1;
        v[q] = -(im1 * s1) + re1 * c1;
      }
      if (i < half) {
        const c = cs[co + i], s = sn[co + i], re = v[p], im = v[p + mateDelta];
        v[p + mateDelta] = im * c + re * s;
        v[p] = -(im * s) + re * c;
      }
    }
  };
  /* MoE (Mixture of Experts) Top-K ルーティング FFN — ゼロアロケーション */
  let _moeLogits = new Float64Array(64), _moeIdx = new Int32Array(16), _moeWts = new Float64Array(16);
  const moeFFN = (S, moe, D, x) => {
    if (moe.nExp > _moeLogits.length) _moeLogits = new Float64Array(moe.nExp);
    if (moe.topK > _moeIdx.length) { _moeIdx = new Int32Array(moe.topK); _moeWts = new Float64Array(moe.topK); }
    const rLogits = _moeLogits, topIdx = _moeIdx, wts = _moeWts, K = moe.topK;
    mv(moe.router, S.h, rLogits);
    let filled = 0;
    for (let e = 0; e < moe.nExp; e++) {
      const v = rLogits[e];
      if (filled < K) {
        let j = filled++;
        while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; }
        topIdx[j] = e;
      } else if (v > rLogits[topIdx[K - 1]]) {
        let j = K - 1;
        while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; }
        topIdx[j] = e;
      }
    }
    const mx = rLogits[topIdx[0]];
    let zSum = 0;
    for (let k = 0; k < filled; k++) { const w = Math.exp(rLogits[topIdx[k]] - mx); wts[k] = w; zSum += w; }
    const invZ = zSum > 0 ? 1 / zSum : 1;
    const g = S.g, u = S.u;
    for (let k = 0; k < filled; k++) {
      const ex = moe.experts[topIdx[k]], wk = wts[k] * invZ, eff = ex.g.r;
      mv(ex.g, S.h, g); mv(ex.u, S.h, u);
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      mv(ex.d, g, S.t);
      for (let i = 0; i < D; i++) x[i] += wk * S.t[i];
    }
    if (moe.shared) {
      const sh = moe.shared, eff = sh.g.r;
      mv(sh.g, S.h, g); mv(sh.u, S.h, u);
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      mv(sh.d, g, S.t);
      for (let i = 0; i < D; i++) x[i] += S.t[i];
    }
  };
  /* ---- LFM2 / LFM2.5 / LFM3 ShortConv (Gated Causal Depthwise 1D Conv, O(1) メモリ) ---- */
  const shortConvStep = (S, l, sc, D, h, out) => {
    const st = S.rec[l], K = sc.K, hist = st.hist, proj = st.proj, y = st.y, cw = sc.conv, tr = sc.transposed;
    mv(sc.inProj, h, proj);
    const km1 = K - 1;
    for (let d = 0; d < D; d++) {
      const bVal = proj[d], cVal = proj[D + d], xVal = proj[2 * D + d];
      const bx = bVal * xVal;
      let acc = bx * (tr ? cw[km1 * D + d] : cw[d * K + km1]);
      for (let k = 0; k < km1; k++) acc += hist[k * D + d] * (tr ? cw[k * D + d] : cw[d * K + k]);
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * D + d] = hist[(k + 1) * D + d];
        hist[(km1 - 1) * D + d] = bx;
      }
      y[d] = cVal * acc;
    }
    mv(sc.outProj, y, out);
  };
  /* ---- Granite 4 Hybrid Mamba-2 SSM 層 (O(1) 状態更新) ---- */
  const mamba2Step = (S, l, mb, M, h, out) => {
    const st = S.rec[l], u = st.u, xbc = st.xbc, y = st.y, hist = st.convHist, H = st.hState;
    const dInner = mb.dInner, dState = mb.dState, nHeads = mb.nHeads, nGroups = mb.nGroups, pDim = mb.headDim, dConv = mb.dConv;
    const dConvDim = dInner + 2 * nGroups * dState, km1 = dConv - 1;
    mv(mb.inProj, h, u);
    for (let c = 0; c < dConvDim; c++) {
      const cur = u[dInner + c];
      let acc = cur * mb.conv[c * dConv + km1] + (mb.convBias ? mb.convBias[c] : 0);
      for (let k = 0; k < km1; k++) acc += hist[k * dConvDim + c] * mb.conv[c * dConv + k];
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * dConvDim + c] = hist[(k + 1) * dConvDim + c];
        hist[(km1 - 1) * dConvDim + c] = cur;
      }
      xbc[c] = acc / (1 + Math.exp(-acc)); /* SiLU */
    }
    const dtOff = dInner + dConvDim, bOff = dInner, cOff = dInner + nGroups * dState;
    for (let hh = 0; hh < nHeads; hh++) {
      const dtRaw = u[dtOff + hh] + (mb.dtBias ? mb.dtBias[hh] : 0);
      const dt = dtRaw > 20 ? dtRaw : Math.log1p(Math.exp(dtRaw)); /* softplus */
      const dA = Math.exp(dt * mb.ssmA[hh]);
      const dSkip = mb.ssmD ? mb.ssmD[hh] : 0;
      const gIdx = ((hh * nGroups) / nHeads) | 0;
      const bBase = bOff + gIdx * dState, cBase = cOff + gIdx * dState;
      const hBase = hh * pDim * dState, xBase = hh * pDim;
      for (let p = 0; p < pDim; p++) {
        const xv = xbc[xBase + p], dtx = dt * xv, hp = hBase + p * dState;
        let yp = dSkip * xv;
        for (let n = 0; n < dState; n++) {
          const nv = dA * H[hp + n] + dtx * xbc[bBase + n];
          H[hp + n] = nv;
          yp += nv * xbc[cBase + n];
        }
        const zv = u[xBase + p];
        y[xBase + p] = yp * (zv / (1 + Math.exp(-zv)));
      }
    }
    if (mb.norm) rms(y, mb.norm, M.eps, y);
    mv(mb.outProj, y, out);
  };
  /* ---- Qwen 3.5 Gated DeltaNet 線形アテンション層 (O(1) デルタルール状態更新) ---- */
  const deltaNetStep = (S, l, dn, M, h, out) => {
    const st = S.rec[l], qkv = st.qkv, qkvC = st.qkvC, hist = st.convHist, H = st.hState, y = st.y;
    const nH = dn.nHeads, nKH = dn.nKHeads || nH, gqaDN = Math.max(1, (nH / nKH) | 0);
    const dk = dn.dk, dv = dn.dv, dConv = dn.dConv, km1 = dConv - 1, qkvDim = dn.qkv.r;
    mv(dn.qkv, h, qkv);
    if (dn.conv) {
      for (let c = 0; c < qkvDim; c++) {
        const cur = qkv[c];
        let acc = cur * dn.conv[c * dConv + km1];
        for (let k = 0; k < km1; k++) acc += hist[k * qkvDim + c] * dn.conv[c * dConv + k];
        if (km1 > 0) {
          for (let k = 0; k < km1 - 1; k++) hist[k * qkvDim + c] = hist[(k + 1) * qkvDim + c];
          hist[(km1 - 1) * qkvDim + c] = cur;
        }
        qkvC[c] = acc / (1 + Math.exp(-acc));
      }
    } else {
      for (let c = 0; c < qkvDim; c++) qkvC[c] = qkv[c] / (1 + Math.exp(-qkv[c]));
    }
    if (dn.alpha) mv(dn.alpha, h, st.alpha); else st.alpha.fill(0);
    if (dn.beta) mv(dn.beta, h, st.beta); else st.beta.fill(0);
    const qDim = nKH * dk, kOff = qDim, vOff = 2 * qDim, qScale = 1 / Math.sqrt(dk);
    if (!st.qN || st.qN.length < dk) { st.qN = new Float64Array(dk); st.kN = new Float64Array(dk); }
    const qN = st.qN, kN = st.kN, dk4 = dk - 3;
    for (let hh = 0; hh < nH; hh++) {
      const kh = hh % nKH;
      const qb = kh * dk, kb = kOff + kh * dk, vb = vOff + hh * dv, yb = hh * dv, sb = hh * dv * dk;
      let qn = 0, kn = 0, ni = 0;
      for (; ni < dk4; ni += 4) {
        const q0 = qkvC[qb + ni], q1 = qkvC[qb + ni + 1], q2 = qkvC[qb + ni + 2], q3 = qkvC[qb + ni + 3];
        const k0 = qkvC[kb + ni], k1 = qkvC[kb + ni + 1], k2 = qkvC[kb + ni + 2], k3 = qkvC[kb + ni + 3];
        qn += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        kn += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      }
      for (; ni < dk; ni++) { const qv = qkvC[qb + ni], kv = qkvC[kb + ni]; qn += qv * qv; kn += kv * kv; }
      const iq = qScale / Math.sqrt(qn + M.eps), ik = 1 / Math.sqrt(kn + M.eps);
      for (ni = 0; ni < dk4; ni += 4) {
        qN[ni] = qkvC[qb + ni] * iq; qN[ni + 1] = qkvC[qb + ni + 1] * iq; qN[ni + 2] = qkvC[qb + ni + 2] * iq; qN[ni + 3] = qkvC[qb + ni + 3] * iq;
        kN[ni] = qkvC[kb + ni] * ik; kN[ni + 1] = qkvC[kb + ni + 1] * ik; kN[ni + 2] = qkvC[kb + ni + 2] * ik; kN[ni + 3] = qkvC[kb + ni + 3] * ik;
      }
      for (; ni < dk; ni++) { qN[ni] = qkvC[qb + ni] * iq; kN[ni] = qkvC[kb + ni] * ik; }
      const aRaw = st.alpha[hh] + (dn.dtBias ? dn.dtBias[hh] : 0);
      const spA = aRaw > 20 ? aRaw : Math.log1p(Math.exp(aRaw));
      const aVal = dn.ssmA[hh];
      const gDecay = aVal < 0 ? Math.exp(aVal * spA) : Math.exp(-Math.exp(aVal) * spA);
      const beta = 1 / (1 + Math.exp(-st.beta[hh]));
      for (let j = 0; j < dv; j++) {
        const hp = sb + j * dk;
        let pred = 0, i = 0;
        for (; i < dk4; i += 4) {
          const h0 = H[hp + i] * gDecay, h1 = H[hp + i + 1] * gDecay, h2 = H[hp + i + 2] * gDecay, h3 = H[hp + i + 3] * gDecay;
          H[hp + i] = h0; H[hp + i + 1] = h1; H[hp + i + 2] = h2; H[hp + i + 3] = h3;
          pred += h0 * kN[i] + h1 * kN[i + 1] + h2 * kN[i + 2] + h3 * kN[i + 3];
        }
        for (; i < dk; i++) { const hi = H[hp + i] * gDecay; H[hp + i] = hi; pred += hi * kN[i]; }
        const bErr = beta * (qkvC[vb + j] - pred);
        let oy = 0; i = 0;
        for (; i < dk4; i += 4) {
          const n0 = H[hp + i] + bErr * kN[i], n1 = H[hp + i + 1] + bErr * kN[i + 1], n2 = H[hp + i + 2] + bErr * kN[i + 2], n3 = H[hp + i + 3] + bErr * kN[i + 3];
          H[hp + i] = n0; H[hp + i + 1] = n1; H[hp + i + 2] = n2; H[hp + i + 3] = n3;
          oy += n0 * qN[i] + n1 * qN[i + 1] + n2 * qN[i + 2] + n3 * qN[i + 3];
        }
        for (; i < dk; i++) { const nv = H[hp + i] + bErr * kN[i]; H[hp + i] = nv; oy += nv * qN[i]; }
        y[yb + j] = oy;
      }
    }
    if (dn.norm) {
      if (dn.norm.length === dv) rmsHead(y, nH, dv, dn.norm, M.eps);
      else rms(y, dn.norm, M.eps, y);
    }
    if (dn.gate && st.gBuf) {
      mv(dn.gate, h, st.gBuf);
      for (let i = 0; i < y.length; i++) { const gv = st.gBuf[i]; y[i] *= gv / (1 + Math.exp(-gv)); }
    }
    mv(dn.outProj, y, out);
  };
  /* ---- RWKV-6 / RWKV-7 純 RNN 時間・チャネルミキシング (O(1) 状態更新) ---- */
  const rwkvStep = (S, l, B, M, D, x, h) => {
    const rw = B.rwkv, st = S.rec[l], r = st.r, k = st.k, v = st.v, wkv = st.wkv, num = st.wkvNum, den = st.wkvDen;
    if (B.n1b) _ln(x, B.n1, B.n1b, M.eps, h); else rms(x, B.n1, M.eps, h);
    for (let i = 0; i < D; i++) { const cur = h[i]; h[i] = 0.5 * cur + 0.5 * st.prevX[i]; st.prevX[i] = cur; }
    mv(rw.rW, h, r); mv(rw.kW, h, k); mv(rw.vW, h, v);
    for (let i = 0; i < D; i++) {
      const dec = rw.decay ? Math.exp(-Math.exp(rw.decay[i])) : 0.9;
      const fst = rw.first ? Math.exp(rw.first[i] + k[i]) : Math.exp(k[i]);
      const ek = Math.exp(Math.min(30, k[i]));
      const curNum = num[i] + fst * v[i], curDen = den[i] + fst + 1e-6;
      wkv[i] = (1 / (1 + Math.exp(-r[i]))) * (curNum / curDen);
      num[i] = dec * num[i] + ek * v[i];
      den[i] = dec * den[i] + ek;
    }
    mv(rw.oW, wkv, S.t);
    for (let i = 0; i < D; i++) x[i] += S.t[i];
    if (B.n2b) _ln(x, B.n2, B.n2b, M.eps, h); else rms(x, B.n2, M.eps, h);
    for (let i = 0; i < D; i++) { const cur = h[i]; h[i] = 0.5 * cur + 0.5 * st.prevC[i]; st.prevC[i] = cur; }
    mv(rw.crW, h, r); mv(rw.ckW, h, st.ck);
    for (let i = 0; i < st.ck.length; i++) { const z = st.ck[i] > 0 ? st.ck[i] : 0; st.ck[i] = z * z; }
    mv(rw.cvW, st.ck, S.t);
    for (let i = 0; i < D; i++) x[i] += (1 / (1 + Math.exp(-r[i]))) * S.t[i];
  };
  /* ---- BERT 双方向エンコーダ (全トークン同時自己注意 → 平均プーリング正規化埋め込み) ---- */
  const encodeBert = (M, ids) => {
    if (!M || !M.ok || !Array.isArray(ids) || !ids.length) return bad('input');
    const D = M.D, H = M.H, hd = M.hd, N = Math.min(ids.length, M.ctx);
    const seq = Array.from({ length: N }, () => new Float64Array(D));
    for (let t = 0; t < N; t++) {
      rowOf(M.E, ids[t], seq[t]);
      if (M.posEmb) for (let i = 0; i < D; i++) seq[t][i] += M.posEmb[t * D + i];
      if (M.embNormW) _ln(seq[t], M.embNormW, M.embNormB, M.eps, seq[t]);
    }
    const Qs = Array.from({ length: N }, () => new Float64Array(D));
    const Ks = Array.from({ length: N }, () => new Float64Array(D));
    const Vs = Array.from({ length: N }, () => new Float64Array(D));
    const sc = new Float64Array(N), tmpD = new Float64Array(D), attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxFF = M.FF || D * 4, upBuf = new Float64Array(maxFF), qkvBuf = new Float64Array(3 * D);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      for (let t = 0; t < N; t++) {
        if (B.qkv) {
          mv(B.qkv, seq[t], qkvBuf);
          if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
          for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
        } else {
          mv(B.q, seq[t], Qs[t]); mv(B.k, seq[t], Ks[t]); mv(B.v, seq[t], Vs[t]);
          if (B.qb) for (let i = 0; i < D; i++) Qs[t][i] += B.qb[i];
          if (B.kb) for (let i = 0; i < D; i++) Ks[t][i] += B.kb[i];
          if (B.vb) for (let i = 0; i < D; i++) Vs[t][i] += B.vb[i];
        }
      }
      for (let t = 0; t < N; t++) {
        attnOut.fill(0);
        for (let hh = 0; hh < H; hh++) {
          const b = hh * hd; let mx = -Infinity;
          for (let s = 0; s < N; s++) { let d = 0; for (let i = 0; i < hd; i++) d += Qs[t][b + i] * Ks[s][b + i]; d *= sc1; sc[s] = d; if (d > mx) mx = d; }
          let z = 0; for (let s = 0; s < N; s++) { const e = Math.exp(sc[s] - mx); sc[s] = e; z += e; }
          const invZ = 1 / z;
          for (let s = 0; s < N; s++) { const w = sc[s] * invZ; for (let i = 0; i < hd; i++) attnOut[b + i] += w * Vs[s][b + i]; }
        }
        mv(B.o, attnOut, tmpD);
        if (B.ob) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.ob[i]; else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        _ln(seq[t], B.n1, B.n1b, M.eps, seq[t]);
        const ff = B.u.r;
        mv(B.u, seq[t], upBuf);
        if (B.uB) for (let i = 0; i < ff; i++) upBuf[i] += B.uB[i];
        for (let i = 0; i < ff; i++) { const z = upBuf[i]; upBuf[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }
        mv(B.d, upBuf, tmpD);
        if (B.dB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.dB[i]; else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        _ln(seq[t], B.n2, B.n2b, M.eps, seq[t]);
      }
    }
    const mean = new Float64Array(D);
    for (let t = 0; t < N; t++) for (let d = 0; d < D; d++) mean[d] += seq[t][d];
    let nsq = 0; for (let d = 0; d < D; d++) { mean[d] /= N; nsq += mean[d] * mean[d]; }
    const invN = nsq > 1e-12 ? 1 / Math.sqrt(nsq) : 1;
    const out = new Float32Array(D);
    for (let d = 0; d < D; d++) out[d] = mean[d] * invN;
    return { ok: true, embedding: out, tokens: N };
  };
  /* 共通の 1 トークン前進本体 (step / stepEmbed で共有・ゼロアロケーション) */
  const _stepCore = (S, want) => {
    const M = S.M, D = M.D, isGelu = M.act === 'gelu', resSc = M.residualScale || 1;
    const pos = S.pos, x = S.x, h = S.h, st = S.steering;
    if (M.posEmb && (pos + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) x[i] += M.posEmb[pos * D + i];
    if (M.embNormW) _ln(x, M.embNormW, M.embNormB, M.eps, x);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      if (B.rwkv) { rwkvStep(S, l, B, M, D, x, h); continue; }
      if (B.n1b) _ln(x, B.n1, B.n1b, M.eps, h); else rms(x, B.n1, M.eps, h);
      if (B.shortconv) {
        shortConvStep(S, l, B.shortconv, D, h, S.t);
      } else if (B.mamba2) {
        mamba2Step(S, l, B.mamba2, M, h, S.t);
      } else if (B.deltanet) {
        deltaNetStep(S, l, B.deltanet, M, h, S.t);
      } else {
        const lhd = B.hd || M.hd, lHkv = B.H_kv || M.H_kv || M.H, lqD = B.qDim || D, lkvD = B.kvDim || M.kvDim || D, lgqa = (M.H / lHkv) | 0;
        const rCos = (B.swa && M.cosSwa) ? M.cosSwa : M.cos, rSin = (B.swa && M.sinSwa) ? M.sinSwa : M.sin;
        if (B.qkv) {
          const qb = S._qkv || (S._qkv = new Float64Array(B.qkv.r));
          mv(B.qkv, h, qb);
          if (B.qkvB) for (let i = 0; i < B.qkv.r; i++) qb[i] += B.qkvB[i];
          for (let i = 0; i < lqD; i++) S.q[i] = qb[i];
          for (let i = 0; i < lkvD; i++) { S.k[i] = qb[lqD + i]; S.v[i] = qb[lqD + lkvD + i]; }
        } else if (B.qGateInterleaved) {
          const qg = S.qg || (S.qg = new Float64Array(lqD * 2));
          const ag = S.ag || (S.ag = new Float64Array(lqD));
          mv(B.q, h, qg); mv(B.k, h, S.k);
          if (B.v) mv(B.v, h, S.v); else for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i];
          for (let hi = 0; hi < M.H; hi++) {
            const srcBase = hi * lhd * 2, dstBase = hi * lhd;
            for (let j = 0; j < lhd; j++) { S.q[dstBase + j] = qg[srcBase + j]; ag[dstBase + j] = qg[srcBase + lhd + j]; }
          }
        } else if (B.kvSrc !== undefined && B.kvSrc >= 0) {
          mv(B.q, h, S.q);
          if (B.qb) for (let i = 0; i < lqD; i++) S.q[i] += B.qb[i];
          if (B.qn) rmsHead(S.q, M.H, lhd, B.qn, M.eps);
          if (!M.noRope) ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin);
          kvAttn(S, B.kvSrc, pos, M, lkvD, lhd, lgqa, B.win || 0);
        } else {
          mv(B.q, h, S.q); mv(B.k, h, S.k);
          if (B.v) mv(B.v, h, S.v); else for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i];
          if (B.qb) for (let i = 0; i < lqD; i++) S.q[i] += B.qb[i];
          if (B.kb) for (let i = 0; i < lkvD; i++) S.k[i] += B.kb[i];
          if (B.vb) for (let i = 0; i < lkvD; i++) S.v[i] += B.vb[i];
        }
        if (!(B.kvSrc !== undefined && B.kvSrc >= 0)) {
          if (B.qn) rmsHead(S.q, M.H, lhd, B.qn, M.eps);
          if (B.kn) rmsHead(S.k, lHkv, lhd, B.kn, M.eps);
          if (M.vNorm) rmsHeadNoWeight(S.v, lHkv, lhd, M.eps);
          if (!M.noRope) { ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin); ropeAt(M, S.k, pos, lHkv, lhd, rCos, rSin); }
          kvWrite(S, l, pos, lkvD);
          kvAttn(S, l, pos, M, lkvD, lhd, lgqa, B.win || 0);
        }
        if (B.qGateInterleaved && S.ag) {
          for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-S.ag[i]));
        } else if (B.attnGate) {
          const ag = S.ag || (S.ag = new Float64Array(lqD));
          mv(B.attnGate, h, ag);
          for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-ag[i]));
        }
        mv(B.o, S.a, S.t);
      }
      if (B.pan) rms(S.t, B.pan, M.eps, S.t);
      if (B.ob) for (let i = 0; i < D; i++) x[i] += (S.t[i] + B.ob[i]) * resSc;
      else if (resSc !== 1) for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) x[i] += S.t[i];
      if (B.n2b) _ln(x, B.n2, B.n2b, M.eps, h); else rms(x, B.n2, M.eps, h);
      if (B.moe) {
        moeFFN(S, B.moe, D, x);
      } else if (!B.g) {
        /* 2 層標準 MLP (GPT-2 / BERT: ffn_up -> GELU -> ffn_down) */
        const u = S.u, ff = B.u.r;
        mv(B.u, h, u);
        if (B.uB) for (let i = 0; i < ff; i++) u[i] += B.uB[i];
        for (let i = 0; i < ff; i++) { const z = u[i]; u[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }
        mv(B.d, u, S.t);
        if (B.dB) for (let i = 0; i < D; i++) x[i] += (S.t[i] + B.dB[i]) * resSc;
        else for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
      } else {
        mv(B.g, h, S.g); mv(B.u, h, S.u);
        const g = S.g, u = S.u, ff = B.g.r;
        if (isGelu) { for (let i = 0; i < ff; i++) { const z = g[i]; g[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * u[i]; } }
        else { for (let i = 0; i < ff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; } }
        mv(B.d, g, S.t);
        if (B.pfn) rms(S.t, B.pfn, M.eps, S.t);
        if (resSc !== 1) for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
        else for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      if (B.pleGate && B.pleProj && S.ple && M.pleDim > 0) {
        const pd = M.pleDim, pg = S._pleG || (S._pleG = new Float64Array(pd)), pOff = l * pd;
        mv(B.pleGate, x, pg);
        for (let i = 0; i < pd; i++) { const z = pg[i]; pg[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * S.ple[pOff + i]; }
        mv(B.pleProj, pg, S.t);
        if (B.plePostNorm) rms(S.t, B.plePostNorm, M.eps, S.t);
        for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      if (B.lsc !== undefined) for (let i = 0; i < D; i++) x[i] *= B.lsc;
      if (st && st.layer === l && st.vector) {
        const sv = st.vector, str = st.strength !== undefined ? st.strength : 1;
        for (let i = 0; i < D; i++) x[i] += sv[i] * str;
      }
    }
    S.pos = pos + 1;
    S.seen = (S.seen || 0) + 1;
    if (want) {
      if (M.nfB) _ln(x, M.nf, M.nfB, M.eps, h); else rms(x, M.nf, M.eps, h);
      mv(M.O || M.E, h, S.logits);
      if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
      if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    }
    return true;
  };
  const _finishPle = (M, tokVec, x0, outPle) => {
    const L = M.L, pd = M.pleDim, tot = L * pd;
    const scTok = Math.sqrt(pd), invD = 1 / Math.sqrt(M.D), invSqrt2 = 0.7071067811865475;
    mv(M.pleProj, x0, outPle);
    for (let i = 0; i < tot; i++) outPle[i] *= invD;
    for (let l = 0; l < L; l++) {
      const sl = outPle.subarray(l * pd, (l + 1) * pd);
      if (M.pleNorm) rms(sl, M.pleNorm, M.eps, sl);
      const off = l * pd;
      for (let j = 0; j < pd; j++) outPle[off + j] = (outPle[off + j] + tokVec[off + j] * scTok) * invSqrt2;
    }
  };
  /* 語 id を 1 つ 入れる。want=true なら 次の 語の 点(logits)も 出す。戻り: false=窓が いっぱい */
  const step = (S, id, want) => {
    const M = S.M, D = M.D;
    if (id < 0 || id >= M.V) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    rowOf(M.E, id, S.x);
    if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) S.x[i] *= M.embScale;
    if (M.pleDim > 0 && M.pleE && M.pleProj) {
      const tot = M.L * M.pleDim;
      const tv = S._pleTok || (S._pleTok = new Float64Array(tot));
      const pv = S.ple || (S.ple = new Float64Array(tot));
      rowOf(M.pleE, id, tv);
      _finishPle(M, tv, S.x, pv);
    }
    return _stepCore(S, want);
  };
  /* 埋め込みベクトルを直接 1 トークン分注入して前進 (マルチモーダル Vision / Audio 射影用) */
  const stepEmbed = (S, vec, want) => {
    const M = S.M, D = M.D;
    if (!vec || vec.length < D) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    for (let i = 0; i < D; i++) S.x[i] = vec[i];
    return _stepCore(S, want);
  };

  /* ---- GGUF mmproj Vision Encoder (CLIP / SigLIP / Qwen-VL / Gemma-VL / Granite Vision 5.0) ---- */
  const _ln = (x, w, b, eps, out) => {
    const n = x.length;
    let mean = 0; for (let i = 0; i < n; i++) mean += x[i]; mean /= n;
    let vr = 0; for (let i = 0; i < n; i++) { const d = x[i] - mean; vr += d * d; }
    const inv = 1 / Math.sqrt(vr / n + eps);
    for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * (w ? w[i] : 1) + (b ? b[i] : 0);
  };
  const _geluV = (z, quick) => quick ? (z / (1 + Math.exp(-1.702 * z))) : (0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))));
  const loadVision = (src) => {
    try {
      const m = (src && typeof src === 'object' && src.ok === true && src.by) ? src : parse(src);
      if (!m || !m.ok) return bad('parse');
      const md = m.meta || {};
      const peT = tens(m, 'v.patch_embd.weight');
      if (!peT) return bad('weights:v.patch_embd');
      const peF = toF32(m, peT); if (!peF) return bad('weights:v.patch_embd');
      const D = peT.shape[0];
      const patchSize = numMeta(md['clip.vision.patch_size'], peT.shape.length === 4 ? peT.shape[2] : 14);
      const imageSize = numMeta(md['clip.vision.image_size'], 224);
      const H = numMeta(md['clip.vision.attention.head_count'], Math.max(1, D >> 6));
      const H_kv = numMeta(md['clip.vision.attention.head_count_kv'], H);
      const spatialMerge = Math.max(1, numMeta(md['clip.vision.spatial_merge_size'], 1) | 0);
      const eps = numMeta(md['clip.vision.attention.layer_norm_epsilon'], 1e-6);
      const useQuickGelu = md['clip.use_gelu'] === false && md['clip.vision.use_gelu'] !== true;
      const useSilu = md['clip.use_silu'] === true;
      const rawMean = md['clip.vision.image_mean'], rawStd = md['clip.vision.image_std'];
      const mean = (rawMean && rawMean.length >= 3) ? [Number(rawMean[0]), Number(rawMean[1]), Number(rawMean[2])] : [0.5, 0.5, 0.5];
      const std = (rawStd && rawStd.length >= 3) ? [Number(rawStd[0]), Number(rawStd[1]), Number(rawStd[2])] : [0.5, 0.5, 0.5];
      const W2 = (n) => { const t = tens(m, n + '.weight'); if (!t || t.shape.length !== 2) return null; return qmatFrom(m, t, tens(m, n + '.scale')); };
      const V1 = (n) => { const t = tens(m, n); if (!t) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const peFlat = { k: 'f', r: D, c: (peF.length / D) | 0, w: Float32Array.from(peF) };
      const peBias = V1('v.patch_embd.bias');
      const clsEmb = V1('v.class_embd');
      const posT = tens(m, 'v.position_embd.weight');
      const posEmb = posT ? Float32Array.from(toF32(m, posT)) : null;
      const embNormW = V1('v.embedding_norm.weight');
      const preLnW = V1('v.pre_ln.weight'), preLnB = V1('v.pre_ln.bias');
      const postLnW = V1('v.post_ln.weight'), postLnB = V1('v.post_ln.bias');
      let L = 0; while (tens(m, 'v.blk.' + L + '.ln1.weight')) L++;
      const blk = [];
      for (let i = 0; i < L; i++) {
        const p = 'v.blk.' + i + '.';
        const cIn = W2(p + 'conv2d_in_proj');
        const qkv = cIn ? null : W2(p + 'attn_qkv');
        const b = {
          ln1W: V1(p + 'ln1.weight'), ln1B: V1(p + 'ln1.bias'),
          ln2W: V1(p + 'ln2.weight'), ln2B: V1(p + 'ln2.bias'),
          conv2d: cIn ? { inProj: cIn, spatial: V1(p + 'conv2d_spatial.weight'), outProj: W2(p + 'conv2d_out_proj') } : null,
          qkv: qkv, qkvB: qkv ? V1(p + 'attn_qkv.bias') : null,
          q: (cIn || qkv) ? null : W2(p + 'attn_q'), qB: (cIn || qkv) ? null : V1(p + 'attn_q.bias'),
          k: (cIn || qkv) ? null : W2(p + 'attn_k'), kB: (cIn || qkv) ? null : V1(p + 'attn_k.bias'),
          v: (cIn || qkv) ? null : W2(p + 'attn_v'), vB: (cIn || qkv) ? null : V1(p + 'attn_v.bias'),
          qn: cIn ? null : V1(p + 'attn_q_norm.weight'), kn: cIn ? null : V1(p + 'attn_k_norm.weight'),
          o: cIn ? null : W2(p + 'attn_out'), oB: cIn ? null : V1(p + 'attn_out.bias'),
          up: W2(p + 'ffn_up'), upB: V1(p + 'ffn_up.bias'),
          down: W2(p + 'ffn_down'), downB: V1(p + 'ffn_down.bias'),
          gate: W2(p + 'ffn_gate'), gateB: V1(p + 'ffn_gate.bias')
        };
        if (b.conv2d) {
          if (!b.conv2d.spatial || !b.conv2d.outProj || !b.up || !b.down) return bad('weights:v.blk.' + i);
        } else {
          if (!b.o || !b.up || !b.down || (!b.qkv && (!b.q || !b.k || !b.v))) return bad('weights:v.blk.' + i);
        }
        blk.push(b);
      }
      const mm0 = W2('mm.0') || W2('mm.input_projection'), mm0B = V1('mm.0.bias') || V1('mm.input_projection.bias');
      const mm2 = W2('mm.2'), mm2B = V1('mm.2.bias');
      const mmNorm = V1('mm.soft_emb_norm.weight');
      const mmInNormW = V1('mm.input_norm.weight'), mmInNormB = V1('mm.input_norm.bias');
      const outDim = mm2 ? mm2.r : (mm0 ? mm0.r : D);
      return { ok: true, D: D, outDim: outDim, L: L, H: H, H_kv: H_kv, hd: (D / H) | 0, spatialMerge: spatialMerge, eps: eps, patchSize: patchSize, imageSize: imageSize, mean: mean, std: std, useQuickGelu: useQuickGelu, useSilu: useSilu,
        patchW: peFlat, patchB: peBias, clsEmb: clsEmb, posEmb: posEmb, embNormW: embNormW, preLnW: preLnW, preLnB: preLnB, postLnW: postLnW, postLnB: postLnB, blk: blk,
        mm0: mm0, mm0B: mm0B, mm2: mm2, mm2B: mm2B, mmNorm: mmNorm, mmInNormW: mmInNormW, mmInNormB: mmInNormB,
        projectorType: md['clip.projector_type'] || md['clip.vision.projector_type'] || 'mlp' };
    } catch (e) { return bad('error'); }
  };
  const _imageToCHW = (img, sz, mean, std) => {
    let w = 0, h = 0, rgba = null, ch = 4;
    if (img && img.data && img.width && img.height) {
      w = img.width | 0; h = img.height | 0; rgba = img.data; ch = img.channels || ((rgba.length === w * h * 3) ? 3 : 4);
    } else if (typeof OffscreenCanvas === 'function' && img) {
      const cv = new OffscreenCanvas(sz, sz), ctx2 = cv.getContext('2d');
      ctx2.drawImage(img, 0, 0, sz, sz);
      const id = ctx2.getImageData(0, 0, sz, sz);
      w = sz; h = sz; rgba = id.data; ch = 4;
    } else if (typeof document !== 'undefined' && document.createElement && img) {
      const cv = document.createElement('canvas'); cv.width = sz; cv.height = sz;
      const ctx2 = cv.getContext('2d'); ctx2.drawImage(img, 0, 0, sz, sz);
      const id = ctx2.getImageData(0, 0, sz, sz);
      w = sz; h = sz; rgba = id.data; ch = 4;
    } else {
      return null;
    }
    const out = new Float32Array(3 * sz * sz), plane = sz * sz;
    const scaleX = w / sz, scaleY = h / sz;
    const isFloat = rgba instanceof Float32Array;
    for (let y = 0; y < sz; y++) {
      const sy = Math.min(h - 1, Math.floor(y * scaleY));
      for (let x = 0; x < sz; x++) {
        const sx = Math.min(w - 1, Math.floor(x * scaleX));
        const off = (sy * w + sx) * ch, p = y * sz + x;
        for (let c = 0; c < 3; c++) {
          const raw = isFloat ? rgba[off + c] : (rgba[off + c] / 255);
          out[c * plane + p] = (raw - mean[c]) / std[c];
        }
      }
    }
    return out;
  };
  const encodeImage = (V, img) => {
    if (!V || !V.ok) return bad('vision');
    const sz = V.imageSize, P = V.patchSize, grid = (sz / P) | 0, nPatches = grid * grid, D = V.D, H = V.H, hd = V.hd;
    const chw = _imageToCHW(img, sz, V.mean, V.std);
    if (!chw) return bad('image');
    const hasCls = !!V.clsEmb, N = nPatches + (hasCls ? 1 : 0);
    const seq = new Array(N);
    const patchBuf = new Float64Array(3 * P * P), tmpD = new Float64Array(D), plane = sz * sz;
    if (hasCls) { const c0 = new Float64Array(D); for (let i = 0; i < D; i++) c0[i] = V.clsEmb[i]; seq[0] = c0; }
    for (let py = 0; py < grid; py++) {
      for (let px = 0; px < grid; px++) {
        let k = 0;
        for (let c = 0; c < 3; c++) {
          const cOff = c * plane;
          for (let dy = 0; dy < P; dy++) {
            const rowOff = cOff + (py * P + dy) * sz + px * P;
            for (let dx = 0; dx < P; dx++) patchBuf[k++] = chw[rowOff + dx];
          }
        }
        const tok = new Float64Array(D);
        mv(V.patchW, patchBuf, tok);
        if (V.patchB) for (let i = 0; i < D; i++) tok[i] += V.patchB[i];
        seq[(hasCls ? 1 : 0) + py * grid + px] = tok;
      }
    }
    if (V.posEmb) {
      const nPos = (V.posEmb.length / D) | 0;
      for (let t = 0; t < N && t < nPos; t++) for (let i = 0; i < D; i++) seq[t][i] += V.posEmb[t * D + i];
    }
    if (V.embNormW) for (let t = 0; t < N; t++) rms(seq[t], V.embNormW, V.eps, seq[t]);
    if (V.preLnW) for (let t = 0; t < N; t++) _ln(seq[t], V.preLnW, V.preLnB, V.eps, seq[t]);
    const _vNorm = (x, w, b, out) => { if (!b && V.useSilu) rms(x, w, V.eps, out); else _ln(x, w, b, V.eps, out); };
    const _vAct = (z) => V.useSilu ? (z / (1 + Math.exp(-z))) : _geluV(z, V.useQuickGelu);
    const hasAttn = V.blk.some((b2) => !b2.conv2d);
    const hasConv2d = V.blk.some((b2) => !!b2.conv2d);
    const Qs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Ks = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Vs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const sc = hasAttn ? new Float64Array(N) : null, attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxVff = V.blk.reduce((m2, b2) => Math.max(m2, b2.up.r), 0);
    const qkvBuf = V.blk.some((b2) => b2.qkv) ? new Float64Array(3 * D) : null;
    const cInBuf = hasConv2d ? new Float64Array(3 * D) : null;
    const bxGrid = hasConv2d ? new Float64Array(nPatches * D) : null;
    const cGrid = hasConv2d ? new Float64Array(nPatches * D) : null;
    const upBuf = maxVff > 0 ? new Float64Array(maxVff) : null;
    const gBuf = V.blk.some((b2) => b2.gate) ? new Float64Array(maxVff) : null;
    const startIdx = hasCls ? 1 : 0;
    for (let l = 0; l < V.L; l++) {
      const B = V.blk[l];
      if (B.conv2d) {
        const c2 = B.conv2d, kw = c2.spatial;
        for (let p = 0; p < nPatches; p++) {
          _vNorm(seq[startIdx + p], B.ln1W, B.ln1B, tmpD);
          mv(c2.inProj, tmpD, cInBuf);
          const off = p * D;
          for (let d = 0; d < D; d++) {
            bxGrid[off + d] = cInBuf[d] * cInBuf[2 * D + d];
            cGrid[off + d] = cInBuf[D + d];
          }
        }
        for (let py = 0; py < grid; py++) {
          for (let px = 0; px < grid; px++) {
            const p = py * grid + px, pOff = p * D;
            for (let d = 0; d < D; d++) {
              let acc = 0;
              const kBase = d * 9;
              for (let ky = -1; ky <= 1; ky++) {
                const ny = py + ky;
                if (ny < 0 || ny >= grid) continue;
                const rowBase = ny * grid, kRow = kBase + (ky + 1) * 3;
                for (let kx = -1; kx <= 1; kx++) {
                  const nx = px + kx;
                  if (nx < 0 || nx >= grid) continue;
                  acc += bxGrid[(rowBase + nx) * D + d] * kw[kRow + (kx + 1)];
                }
              }
              attnOut[d] = acc * cGrid[pOff + d];
            }
            mv(c2.outProj, attnOut, tmpD);
            const dst = seq[startIdx + p];
            for (let d = 0; d < D; d++) dst[d] += tmpD[d];
          }
        }
      } else {
        const kvDim = B.k ? B.k.r : D;
        const hKv = Math.max(1, (kvDim / hd) | 0);
        const gqaV = Math.max(1, (H / hKv) | 0);
        for (let t = 0; t < N; t++) {
          _vNorm(seq[t], B.ln1W, B.ln1B, tmpD);
          if (B.qkv) {
            mv(B.qkv, tmpD, qkvBuf);
            if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
            for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
          } else {
            mv(B.q, tmpD, Qs[t]); mv(B.k, tmpD, Ks[t]); mv(B.v, tmpD, Vs[t]);
            if (B.qB) for (let i = 0; i < D; i++) Qs[t][i] += B.qB[i];
            if (B.kB) for (let i = 0; i < kvDim; i++) Ks[t][i] += B.kB[i];
            if (B.vB) for (let i = 0; i < kvDim; i++) Vs[t][i] += B.vB[i];
          }
          if (B.qn) rmsHead(Qs[t], H, hd, B.qn, V.eps);
          if (B.kn) rmsHead(Ks[t], hKv, hd, B.kn, V.eps);
        }
        for (let t = 0; t < N; t++) {
          attnOut.fill(0);
          for (let hh = 0; hh < H; hh++) {
            const bq = hh * hd, bkv = ((hh / gqaV) | 0) * hd; let mx = -Infinity;
            for (let s = 0; s < N; s++) { let d = 0; for (let i = 0; i < hd; i++) d += Qs[t][bq + i] * Ks[s][bkv + i]; d *= sc1; sc[s] = d; if (d > mx) mx = d; }
            let z = 0; for (let s = 0; s < N; s++) { const e = Math.exp(sc[s] - mx); sc[s] = e; z += e; }
            const invZ = 1 / z;
            for (let s = 0; s < N; s++) { const w = sc[s] * invZ; for (let i = 0; i < hd; i++) attnOut[bq + i] += w * Vs[s][bkv + i]; }
          }
          mv(B.o, attnOut, tmpD);
          if (B.oB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.oB[i];
          else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        }
      }
      const ff = B.up.r;
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln2W, B.ln2B, tmpD);
        mv(B.up, tmpD, upBuf);
        if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
        if (B.gate) {
          mv(B.gate, tmpD, gBuf);
          if (B.gateB) for (let i = 0; i < ff; i++) gBuf[i] += B.gateB[i];
          for (let i = 0; i < ff; i++) upBuf[i] *= _vAct(gBuf[i]);
        } else {
          for (let i = 0; i < ff; i++) upBuf[i] = _vAct(upBuf[i]);
        }
        mv(B.down, upBuf, tmpD);
        if (B.downB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.downB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
    }
    const embeds = [];
    const h0 = V.mm0 ? new Float64Array(V.mm0.r) : null;
    const h2 = V.mm2 ? new Float64Array(V.mm2.r) : null;
    const _projTok = (cur) => {
      if (V.mm0) {
        mv(V.mm0, cur, h0);
        if (V.mm0B) for (let i = 0; i < h0.length; i++) h0[i] += V.mm0B[i];
        if (V.mm2) {
          for (let i = 0; i < h0.length; i++) h0[i] = _geluV(h0[i], false);
          mv(V.mm2, h0, h2);
          if (V.mm2B) for (let i = 0; i < h2.length; i++) h2[i] += V.mm2B[i];
          embeds.push(Float32Array.from(h2));
        } else {
          embeds.push(Float32Array.from(h0));
        }
      } else {
        embeds.push(Float32Array.from(cur));
      }
    };
    const mSz = V.spatialMerge || 1;
    if (mSz > 1 && V.mm0 && V.mm0.c === D * mSz * mSz && (grid % mSz) === 0) {
      for (let t = startIdx; t < N; t++) {
        if (V.postLnW) _vNorm(seq[t], V.postLnW, V.postLnB, seq[t]);
        if (V.mmInNormW) _ln(seq[t], V.mmInNormW, V.mmInNormB, V.eps, seq[t]);
      }
      const mGrid = (grid / mSz) | 0;
      const merged = new Float64Array(D * mSz * mSz);
      for (let gy = 0; gy < mGrid; gy++) {
        for (let gx = 0; gx < mGrid; gx++) {
          let off = 0;
          for (let dy = 0; dy < mSz; dy++) {
            for (let dx = 0; dx < mSz; dx++) {
              const src = seq[startIdx + (gy * mSz + dy) * grid + (gx * mSz + dx)];
              for (let d = 0; d < D; d++) merged[off++] = src[d];
            }
          }
          _projTok(merged);
        }
      }
    } else {
      for (let t = startIdx; t < N; t++) {
        let cur = seq[t];
        if (V.postLnW) { _vNorm(cur, V.postLnW, V.postLnB, tmpD); cur = tmpD; }
        if (V.mmInNormW) { _ln(cur, V.mmInNormW, V.mmInNormB, V.eps, tmpD); cur = tmpD; }
        if (V.mmNorm && V.mmNorm.length === cur.length) { rms(cur, V.mmNorm, V.eps, tmpD); cur = tmpD; }
        _projTok(cur);
      }
    }
    return { ok: true, embeddings: embeds, count: embeds.length, dim: V.outDim };
  };

  /* ---- ゼロ依存 WAV デコーダ & Log-Mel スペクトログラム (音声マルチモーダル用: Whisper / Granite Speech / Qwen-Audio 互換) ---- */
  const parseWav = (src) => {
    const u8 = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!u8 || u8.byteLength < 44) return bad('wav');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) return bad('wav');
    let p = 12, fmt = 1, ch = 1, sr = 16000, bps = 16, dataOff = -1, dataLen = 0;
    while (p + 8 <= u8.byteLength) {
      const id = dv.getUint32(p, false), sz = dv.getUint32(p + 4, true);
      p += 8;
      if (id === 0x666d7420 && sz >= 16) {
        fmt = dv.getUint16(p, true); ch = dv.getUint16(p + 2, true);
        sr = dv.getUint32(p + 4, true); bps = dv.getUint16(p + 14, true);
      } else if (id === 0x64617461) {
        dataOff = p; dataLen = Math.min(sz, u8.byteLength - p); break;
      }
      p += sz + (sz & 1);
    }
    if (dataOff < 0 || !ch || !sr) return bad('wav');
    const bytesPerSample = bps >> 3;
    if (!bytesPerSample) return bad('wav');
    const nFrames = (dataLen / (bytesPerSample * ch)) | 0;
    const pcm = new Float32Array(nFrames);
    for (let i = 0; i < nFrames; i++) {
      let acc = 0;
      for (let c = 0; c < ch; c++) {
        const o = dataOff + (i * ch + c) * bytesPerSample;
        if (fmt === 3 && bps === 32) acc += dv.getFloat32(o, true);
        else if (bps === 16) acc += dv.getInt16(o, true) / 32768;
        else if (bps === 8) acc += (u8[o] - 128) / 128;
        else if (bps === 32) acc += dv.getInt32(o, true) / 2147483648;
      }
      pcm[i] = acc / ch;
    }
    return { ok: true, sampleRate: sr, channels: ch, bitsPerSample: bps, durationSec: +(nFrames / sr).toFixed(3), pcm: pcm };
  };
  const computeMelSpectrogram = (pcm, sampleRate, opt) => {
    opt = opt || {};
    if (!pcm || !pcm.length) return bad('audio');
    const sr = sampleRate || 16000, nFft = opt.nFft || 400, hop = opt.hopLength || 160, nMels = opt.nMels || 80;
    const nBins = (nFft >> 1) + 1;
    const nFrames = Math.max(1, Math.floor((pcm.length - nFft) / hop) + 1);
    const win = new Float32Array(nFft);
    for (let i = 0; i < nFft; i++) win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / nFft));
    const hzToMel = (hz) => 2595 * Math.log10(1 + hz / 700);
    const melToHz = (m) => 700 * (Math.pow(10, m / 2595) - 1);
    const mMin = hzToMel(0), mMax = hzToMel(sr / 2);
    const pts = new Float32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) pts[i] = Math.floor(((nFft + 1) * melToHz(mMin + (i * (mMax - mMin)) / (nMels + 1))) / sr);
    const out = new Float32Array(nFrames * nMels);
    const power = new Float32Array(nBins);
    const twoPiOverN = (2 * Math.PI) / nFft;
    /* 高速 DFT (最大 128 フレームまで直接計算、長尺は間引き) */
    const maxFrames = Math.min(nFrames, opt.maxFrames || 512);
    for (let fr = 0; fr < maxFrames; fr++) {
      const start = fr * hop;
      for (let k = 0; k < nBins; k++) {
        let re = 0, im = 0, angStep = twoPiOverN * k;
        for (let n = 0; n < nFft; n++) {
          const s = (start + n < pcm.length ? pcm[start + n] : 0) * win[n];
          const a = angStep * n;
          re += s * Math.cos(a); im -= s * Math.sin(a);
        }
        power[k] = re * re + im * im;
      }
      for (let m = 0; m < nMels; m++) {
        const left = pts[m] | 0, center = pts[m + 1] | 0, right = pts[m + 2] | 0;
        let e = 0;
        for (let k = left; k < center && k < nBins; k++) if (center > left) e += power[k] * ((k - left) / (center - left));
        for (let k = center; k <= right && k < nBins; k++) if (right > center) e += power[k] * ((right - k) / (right - center));
        out[fr * nMels + m] = Math.log10(Math.max(e, 1e-10));
      }
    }
    return { ok: true, frames: maxFrames, nMels: nMels, sampleRate: sr, durationSec: +(pcm.length / sr).toFixed(3), data: out.subarray(0, maxFrames * nMels) };
  };
  const prepareAttachment = (input) => {
    if (!input || typeof input !== 'object') return bad('input');
    const name = String(input.name || 'file');
    const ext = (name.split('.').pop() || '').toLowerCase();
    const mime = String(input.type || '').toLowerCase();
    if (mime.startsWith('image/') || /^(png|jpe?g|webp|gif|bmp)$/.test(ext) || (input.image || (input.width && input.height && input.data))) {
      return { ok: true, kind: 'image', name: name, image: input.image || input };
    }
    if (mime.startsWith('audio/') || ext === 'wav') {
      const w = input.pcm ? { ok: true, pcm: input.pcm, sampleRate: input.sampleRate || 16000, durationSec: +(input.pcm.length / (input.sampleRate || 16000)).toFixed(3) } : parseWav(input.data || input.buffer);
      if (!w.ok) return w;
      const mel = computeMelSpectrogram(w.pcm, w.sampleRate, { maxFrames: 64 });
      return { ok: true, kind: 'audio', name: name, sampleRate: w.sampleRate, durationSec: w.durationSec, mel: mel.ok ? mel : null };
    }
    let text = typeof input.text === 'string' ? input.text : '';
    if (!text && (input.data instanceof Uint8Array || input.buffer instanceof ArrayBuffer)) {
      const u8 = input.data instanceof Uint8Array ? input.data : new Uint8Array(input.buffer);
      text = utf8Soft(u8).s;
    }
    return { ok: true, kind: 'document', name: name, text: text, chars: text.length };
  };
  /* 128-bit xoshiro128** 擬似乱数生成器 (SplitMix32 初期化・周期 2^128-1・決定論的再現性) */
  const rng32 = (seed) => {
    let z = (seed >>> 0) || 0x9e3779b9;
    const sm = () => { z = (z + 0x9e3779b9) >>> 0; let t = z; t = Math.imul(t ^ (t >>> 16), 0x85ebca6b) >>> 0; t = Math.imul(t ^ (t >>> 13), 0xc2b2ae35) >>> 0; return (t ^ (t >>> 16)) >>> 0; };
    let s0 = sm(), s1 = sm(), s2 = sm(), s3 = sm();
    return () => {
      const r = Math.imul(s1, 5);
      const out = Math.imul((r << 7) | (r >>> 25), 9) >>> 0;
      const t = (s1 << 9) >>> 0;
      s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
      s2 ^= t;
      s3 = ((s3 << 11) | (s3 >>> 21)) >>> 0;
      return out / 4294967296;
    };
  };
  let _repScores = new Float32Array(0), _repMark = new Uint32Array(0), _repEpoch = 1;
  let _pickIdx = new Int32Array(256), _pickVal = new Float32Array(256), _pickProb = new Float32Array(256);
  const pick = (lg, temp, topk, R, ban, opt) => {
    const n = lg.length;
    if (!n) return 0;
    const topP = (opt && typeof opt.topP === 'number' && Number.isFinite(opt.topP) && opt.topP > 0 && opt.topP < 1) ? opt.topP : 1;
    const rep = (opt && typeof opt.repPenalty === 'number' && Number.isFinite(opt.repPenalty) && opt.repPenalty > 1) ? opt.repPenalty : 1;
    let scores = lg;
    if (rep > 1 && opt && opt.recentIds && opt.recentIds.length) {
      if (_repScores.length < n) { _repScores = new Float32Array(n); _repMark = new Uint32Array(n); _repEpoch = 1; }
      _repScores.set(lg);
      scores = _repScores;
      const ep = ++_repEpoch;
      if (ep === 0) { _repMark.fill(0); _repEpoch = 1; }
      const win = opt.repWindow || 64;
      const start = Math.max(0, opt.recentIds.length - win);
      for (let i = start; i < opt.recentIds.length; i++) {
        const id = opt.recentIds[i];
        if (id >= 0 && id < n && _repMark[id] !== ep) {
          _repMark[id] = ep;
          scores[id] = scores[id] > 0 ? scores[id] / rep : scores[id] * rep;
        }
      }
    }
    if (!(Number.isFinite(temp) && temp > 0)) {
      if (!ban) {
        let bi = 0, bv = scores[0], i = 1;
        const n4 = n - 3;
        for (; i < n4; i += 4) {
          const v0 = scores[i], v1 = scores[i + 1], v2 = scores[i + 2], v3 = scores[i + 3];
          if (v0 > bv) { bv = v0; bi = i; }
          if (v1 > bv) { bv = v1; bi = i + 1; }
          if (v2 > bv) { bv = v2; bi = i + 2; }
          if (v3 > bv) { bv = v3; bi = i + 3; }
        }
        for (; i < n; i++) if (scores[i] > bv) { bv = scores[i]; bi = i; }
        return bi;
      }
      let bi = -1, bv = -Infinity;
      for (let i = 0; i < n; i++) if (!ban[i] && scores[i] > bv) { bv = scores[i]; bi = i; }
      return bi >= 0 ? bi : 0;
    }
    const k = Math.max(1, Math.min((Number.isFinite(topk) && topk > 0 ? topk | 0 : 40), n));
    if (_pickIdx.length < k) { _pickIdx = new Int32Array(k); _pickVal = new Float32Array(k); _pickProb = new Float32Array(k); }
    let tLen = 0;
    for (let i = 0; i < n; i++) {
      if (ban && ban[i]) continue;
      const v = scores[i];
      if (!Number.isFinite(v)) continue;
      if (tLen < k) {
        let j = tLen++;
        while (j > 0 && _pickVal[j - 1] < v) { _pickIdx[j] = _pickIdx[j - 1]; _pickVal[j] = _pickVal[j - 1]; j--; }
        _pickIdx[j] = i; _pickVal[j] = v;
      } else if (v > _pickVal[k - 1]) {
        let j = k - 1;
        while (j > 0 && _pickVal[j - 1] < v) { _pickIdx[j] = _pickIdx[j - 1]; _pickVal[j] = _pickVal[j - 1]; j--; }
        _pickIdx[j] = i; _pickVal[j] = v;
      }
    }
    if (tLen === 0) return 0;
    const mx = _pickVal[0], invT = 1 / temp;
    let cdfSum = 0;
    for (let j = 0; j < tLen; j++) {
      cdfSum += Math.exp((_pickVal[j] - mx) * invT);
      _pickProb[j] = cdfSum;
    }
    let hi = tLen - 1;
    if (topP < 1 && hi > 0 && cdfSum > 0) {
      const pTarget = topP * cdfSum;
      let loP = 0, hiP = hi;
      while (loP < hiP) {
        const mid = (loP + hiP) >>> 1;
        if (_pickProb[mid] < pTarget) loP = mid + 1;
        else hiP = mid;
      }
      hi = loP;
    }
    const target = R() * _pickProb[hi];
    let lo = 0;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (_pickProb[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return _pickIdx[lo];
  };
  /* 少しずつ 進む 作り手(画面の 1 こまや Worker の 1 切れで 呼ぶ)
   *   g = gen(M, ids, {max, temp, topk, seed, stop:[id…]})・g.run(ms) → { done, why, out:[id…], pos }・why: eos/max/ctx/stop */
  const gen = (M, ids, o) => {
    o = o || {};
    const S = session(M), R = rng32(o.seed == null ? 1 : o.seed), max = o.max || 256, stop = {};
    (o.stop || [2]).forEach((t) => { stop[t] = 1; });
    const G2 = { S: S, out: [], done: false, why: '', i: 0, ms: 0, n: 0 };
    if (!ids.length || ids.length >= M.ctx) { G2.done = true; G2.why = 'ctx'; }
    G2.run = (budget) => {
      if (G2.done) return G2;
      const now = typeof performance !== 'undefined' && performance.now ? () => performance.now() : () => Date.now();
      const t0 = now(), lim = budget == null ? Infinity : budget;
      while (!G2.done && now() - t0 < lim) {
        if (G2.i < ids.length) { const last = G2.i === ids.length - 1; if (!step(S, ids[G2.i], last)) { G2.done = true; G2.why = 'ctx'; break; } G2.i++; continue; }
        const nx = pick(S.logits, o.temp || 0, o.topk || 40, R, o.ban, { topP: o.top_p !== undefined ? o.top_p : o.topP, repPenalty: o.repetition_penalty !== undefined ? o.repetition_penalty : o.repPenalty, recentIds: G2.out, repWindow: o.repeat_last_n || 64 });
        G2.out.push(nx); G2.n++;
        if (stop[nx]) { G2.done = true; G2.why = 'eos'; break; }
        if (G2.out.length >= max) { G2.done = true; G2.why = 'max'; break; }
        if (!step(S, nx, true)) { G2.done = true; G2.why = 'ctx'; break; }
      }
      G2.ms += now() - t0;
      return G2;
    };
    G2.stop = () => { if (!G2.done) { G2.done = true; G2.why = 'stop'; } };
    return G2;
  };

  /* ---- Worker と 画面の どちらでも(Worker が 作れない 端末は 画面で 少しずつ)----
   *   Worker を起動できない・途中で停止した場合はメインスレッドへ自動フォールバックする（モバイル・組込みブラウザ等でも動作）。
   *   起きた 合図は Worker の 頭の 'hi'。opt.hiMs(既定 8 秒)待って 来なければ 画面へ。作り手は 種で 決まる=画面で やり直しても 同じ 字が 出る
   *   (もう 渡した 字は 渡さない)。持ち込みの 大きな 模型(8MB 超)は 写しを 持たない=落ちたら 読み直しを 頼む('worker')。 */
  const SRC = (typeof document !== 'undefined' && document.currentScript && document.currentScript.src) || '';
  const runner = (opt) => {
    opt = opt || {};
    let W = null, M = null, seq = 0, keep = null, hiT = 0; const wait = {};
    const R2 = { mode: () => (W ? 'worker' : 'page'), model: () => M, cur: null, fell: '' };
    const pageLoad = (buf) => { const m = parse(new Uint8Array(buf)); M = m.ok ? load(m) : m; return M.ok ? { ok: true, info: info(M) } : { ok: false, why: M.why }; };
    const pageGen = (ids, o, onTok, res, skip) => {
      if (!M || !M.ok) { res({ ok: false, why: 'noload' }); return; }
      const g = gen(M, ids, o); R2.cur = g; let seen = 0; skip = skip | 0;
      const tick = () => {
        g.run(o && o.slice ? o.slice : 12);
        while (seen < g.out.length) { if (onTok && seen >= skip) onTok(g.out[seen]); seen++; }
        if (g.done) { R2.cur = null; res({ ok: true, out: g.out, why: g.why, ms: g.ms, n: g.n }); } else setTimeout(tick, 0);
      };
      tick();
    };
    /* Worker を やめて 画面で 続ける(待って いる 頼みは 全部 画面で やり直す) */
    const fall = (why) => {
      if (hiT) { clearTimeout(hiT); hiT = 0; }
      if (W) { try { W.terminate(); } catch (e) { /* もう ない */ } }
      W = null; R2.fell = why || 'worker';
      const ks = Object.keys(wait).map(Number).sort((x, y) => x - y);
      for (const k of ks) {
        const f = wait[k]; delete wait[k];
        if (f.op === 'load') { keep = f.buf && f.buf.byteLength <= KEEP ? f.buf : null; f.res(pageLoad(f.buf)); continue; }
        if (!M && keep) pageLoad(keep);
        if (!M || !M.ok) { f.res({ ok: false, why: 'worker' }); continue; }
        if (f.stop) { f.res({ ok: true, out: f.out, why: 'stop', ms: 0, n: f.out.length }); continue; }
        pageGen(f.ids, f.o, f.onTok, f.res, f.out.length);
      }
    };
    const src = opt.src || SRC, WK = opt.Worker || (typeof Worker === 'function' ? Worker : null);
    if (opt.worker !== false && src && WK) {
      try {
        W = new WK(src);
        W.onmessage = (ev) => {
          const d = ev.data || {};
          if (d.op === 'hi') { if (hiT) { clearTimeout(hiT); hiT = 0; } return; }
          const f = wait[d.id]; if (!f) return;
          if (d.op === 'tok') { f.out.push(d.t); if (f.onTok) f.onTok(d.t); return; }
          delete wait[d.id]; if (d.op === 'loaded' && d.ok) keep = f.buf && f.buf.byteLength <= KEEP ? f.buf : null;
          f.res(d);
        };
        W.onerror = (e) => { if (e && e.preventDefault) e.preventDefault(); fall('worker'); };
        hiT = setTimeout(() => { hiT = 0; fall('slow'); }, opt.hiMs || 8000);
      } catch (e) { W = null; R2.fell = 'make'; }
    }
    R2.load = (buf) => new Promise((res) => {
      if (W) { const id = ++seq; wait[id] = { op: 'load', buf: buf, res: res }; try { W.postMessage({ op: 'load', id: id, buf: buf }); } catch (e) { fall('post'); } return; }
      const d = pageLoad(buf); keep = null; res(d);
    });
    R2.loadUrl = async (url, lopt) => {
      const f = await fetchModel(url, lopt);
      if (!f.ok) return f;
      const r = await R2.load(f.buffer);
      if (r && r.ok) r.cached = !!f.cached;
      return r;
    };
    R2.gen = (ids, o, onTok) => new Promise((res) => {
      if (W) { const id = ++seq; R2.cur = id; wait[id] = { op: 'gen', ids: ids, o: o, onTok: onTok, res: res, out: [] }; try { W.postMessage({ op: 'gen', id: id, ids: ids, o: o }); } catch (e) { fall('post'); } return; }
      pageGen(ids, o, onTok, res, 0);
    });
    R2.stop = () => {
      if (W && R2.cur && wait[R2.cur]) { wait[R2.cur].stop = 1; W.postMessage({ op: 'stop', id: R2.cur }); }
      else if (R2.cur && R2.cur.stop) R2.cur.stop();
    };
    R2.close = () => { if (hiT) { clearTimeout(hiT); hiT = 0; } if (W) W.terminate(); W = null; M = null; keep = null; };
    return R2;
  };
  const KEEP = 8 * 1024 * 1024;   /* Worker 異常終了時の フォールバック用 バッファ保持上限 */
  const _matN = (w) => (w ? (w.r * w.c) : 0);
  const _arrN = (a) => (a ? a.length : 0);
  const _countParams = (M) => {
    let n = _matN(M.E) + (M.O && M.O !== M.E ? _matN(M.O) : 0) + _arrN(M.nf) + _arrN(M.nfB) + _arrN(M.posEmb) + _arrN(M.embNormW) + _arrN(M.embNormB);
    if (Array.isArray(M.blk)) {
      for (let i = 0; i < M.blk.length; i++) {
        const b = M.blk[i];
        n += _arrN(b.n1) + _arrN(b.n1b) + _arrN(b.n2) + _arrN(b.n2b) + _arrN(b.pan) + _arrN(b.pfn) + (b.lsc !== undefined ? 1 : 0);
        if (b.shortconv) n += _matN(b.shortconv.inProj) + _arrN(b.shortconv.conv) + _matN(b.shortconv.outProj);
        else if (b.mamba2) n += _matN(b.mamba2.inProj) + _arrN(b.mamba2.conv) + _arrN(b.mamba2.convBias) + _arrN(b.mamba2.dtBias) + _arrN(b.mamba2.ssmA) + _arrN(b.mamba2.ssmD) + _arrN(b.mamba2.norm) + _matN(b.mamba2.outProj);
        else if (b.deltanet) n += _matN(b.deltanet.qkv) + _arrN(b.deltanet.conv) + _arrN(b.deltanet.ssmA) + _arrN(b.deltanet.dtBias) + _matN(b.deltanet.alpha) + _matN(b.deltanet.beta) + _arrN(b.deltanet.norm) + _matN(b.deltanet.outProj) + _matN(b.deltanet.gate);
        else if (b.rwkv) n += _matN(b.rwkv.rW) + _matN(b.rwkv.kW) + _matN(b.rwkv.vW) + _matN(b.rwkv.oW) + _arrN(b.rwkv.decay) + _arrN(b.rwkv.first) + _matN(b.rwkv.ckW) + _matN(b.rwkv.cvW) + _matN(b.rwkv.crW);
        else n += _matN(b.qkv) + _arrN(b.qkvB) + _matN(b.q) + _matN(b.k) + _matN(b.v) + _matN(b.o) + _matN(b.attnGate) + _arrN(b.qb) + _arrN(b.kb) + _arrN(b.vb) + _arrN(b.ob) + _arrN(b.qn) + _arrN(b.kn);
        if (b.moe) {
          n += _matN(b.moe.router);
          for (const ex of b.moe.experts) n += _matN(ex.g) + _matN(ex.u) + _matN(ex.d);
          if (b.moe.shared) n += _matN(b.moe.shared.g) + _matN(b.moe.shared.u) + _matN(b.moe.shared.d);
        } else if (!b.rwkv) {
          n += _matN(b.g) + _matN(b.u) + _arrN(b.uB) + _matN(b.d) + _arrN(b.dB);
        }
      }
    }
    return n;
  };
  const info = (M) => ({ name: M.name, kind: M.kind, V: M.V, D: M.D, L: M.L, H: M.H, H_kv: M.H_kv || M.H, FF: M.FF, ctx: M.ctx, params: _countParams(M) });
  /* Worker の 中(この ファイル 自身を Worker として 読んだ 時) */
  if (typeof window === 'undefined' && typeof importScripts === 'function' && typeof postMessage === 'function' && G === self) {
    let WM = null; const live = {};
    self.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.op === 'load') { const m = parse(new Uint8Array(d.buf)); WM = m.ok ? load(m) : m; postMessage(WM.ok ? { op: 'loaded', id: d.id, ok: true, info: info(WM) } : { op: 'loaded', id: d.id, ok: false, why: WM.why }); return; }
      if (d.op === 'stop') { if (live[d.id]) live[d.id].stop(); return; }
      if (d.op === 'gen') {
        if (!WM || !WM.ok) { postMessage({ op: 'end', id: d.id, ok: false, why: 'noload' }); return; }
        const g = gen(WM, d.ids || [], d.o || {}); live[d.id] = g; let seen = 0;
        const tick = () => {
          g.run(20);
          while (seen < g.out.length) { postMessage({ op: 'tok', id: d.id, t: g.out[seen] }); seen++; }
          if (g.done) { delete live[d.id]; postMessage({ op: 'end', id: d.id, ok: true, out: g.out, why: g.why, ms: g.ms, n: g.n }); } else setTimeout(tick, 0);
        };
        tick();
      }
    };
    postMessage({ op: 'hi' });   /* 起きた 合図(来なければ 画面が 自分で 動かす) */
  }

  /* 「模型の箱」の 一覧の 一行(型・形・大きさ) */
  const describe = (m) => !m || !m.ok ? [] : m.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, bytes: t.nbytes, run: t.run }));

  /* ---- リモートモデル取得(SSRF/Egress境界検証 + リダイレクト再検証 + IPv4-mapped/展開IPv6 + ストリーミング上限 + Cache API)---- */
  const isPrivateHost = (h) => {
    const host = String(h || '').trim().toLowerCase().replace(/^\[|\]$/g, '').split('%')[0].replace(/\.+$/, '');
    if (!host) return true;
    if (host === 'localhost' || host.endsWith('.localhost') || host === 'metadata.google.internal' || host.endsWith('.internal') || host === 'metadata' || host === '0.0.0.0' || host === '::' || host === '::1') return true;
    /* Expanded IPv6 unspecified / loopback (0:0:0:0:0:0:0:0, 0:0:0:0:0:0:0:1) */
    if (/^(?:0{1,4}:){7}0{0,3}[01]$/.test(host)) return true;
    /* IPv4-mapped IPv6 (dotted, compressed ::ffff:7f00:1, or expanded 0:0:0:0:0:ffff:7f00:1) */
    const v4d = /^(?:::|(?:0{1,4}:){5})ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(host);
    if (v4d) return isPrivateHost(v4d[1]);
    const v4h = /^(?:::|(?:0{1,4}:){5})ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
    if (v4h) {
      const hi = parseInt(v4h[1], 16), lo = parseInt(v4h[2], 16);
      return isPrivateHost(`${(hi >> 8) & 255}.${hi & 255}.${(lo >> 8) & 255}.${lo & 255}`);
    }
    const v4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
    if (v4) {
      const a = Number(v4[1]), b = Number(v4[2]);
      if (a === 0 || a === 10 || a === 127 || a >= 224) return true;
      if (a === 169 && b === 254) return true;
      if (a === 192 && b === 168) return true;
      if (a === 172 && b >= 16 && b <= 31) return true;
      if (a === 100 && b >= 64 && b <= 127) return true;
    }
    /* IPv6 ULA (fc00::/7), link-local (fe80::/10 = fe80..febf), multicast (ff00::/8), NAT64 (64:ff9b::/96) */
    if (/^(fc|fd|fe[89ab]|ff|64:ff9b:)/i.test(host)) return true;
    return false;
  };
  const isSafeUrl = (u, opt) => {
    if (typeof u !== 'string') return false;
    const s = u.trim();
    if (!s || /[\x00-\x1f\x7f]/.test(s)) return false;
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(s)) {
      if (!/^https?:/i.test(s)) return false;
      try {
        const parsed = new URL(s);
        if (parsed.username || parsed.password) return false;
        if (!(opt && opt.allowLocal) && isPrivateHost(parsed.hostname)) return false;
      } catch (e) { return false; }
      return true;
    }
    return !s.startsWith('//');
  };
  const fetchModel = async (url, opt) => {
    opt = opt || {};
    if (!isSafeUrl(url, { allowLocal: !!opt.allowLocal })) return bad('url');
    const maxBytes = typeof opt.maxBytes === 'number' ? opt.maxBytes : limits().file;
    const useCache = opt.cache !== false && typeof caches !== 'undefined' && caches && typeof caches.open === 'function';
    const cacheName = opt.cacheName || 'nanojsllm-models-v1';
    const onProg = typeof opt.onProgress === 'function' ? opt.onProgress : null;
    try {
      let c = null;
      if (useCache) {
        try {
          c = await caches.open(cacheName);
          const hit = await c.match(url);
          if (hit) {
            const buf = await hit.arrayBuffer();
            if (buf.byteLength > maxBytes) return bad('file');
            if (onProg) onProg({ loaded: buf.byteLength, total: buf.byteLength, pct: 100, cached: true });
            return { ok: true, buffer: buf, cached: true };
          }
        } catch (e) { c = null; }
      }
      if (typeof fetch !== 'function') return bad('nofetch');
      const baseInit = opt.fetchInit ? Object.assign({}, opt.fetchInit) : {};
      if (opt.signal) baseInit.signal = opt.signal;
      const maxHops = typeof opt.maxRedirects === 'number' ? Math.max(0, opt.maxRedirects) : 5;
      let curUrl = url, resp = null;
      for (let hop = 0; hop <= maxHops; hop++) {
        const init = Object.assign({}, baseInit, { redirect: 'manual' });
        resp = await fetch(curUrl, init);
        if (!resp) return bad('http:0');
        if (resp.type === 'opaqueredirect') return bad('redirect');
        if (resp.status >= 300 && resp.status < 400) {
          const loc = resp.headers && resp.headers.get && resp.headers.get('location');
          if (!loc || hop === maxHops) return bad('redirect');
          let nextUrl = '';
          try { nextUrl = new URL(loc, curUrl).href; } catch (e) { return bad('url'); }
          if (!isSafeUrl(nextUrl, { allowLocal: !!opt.allowLocal })) return bad('url');
          curUrl = nextUrl;
          continue;
        }
        break;
      }
      if (!resp || !resp.ok) return bad('http:' + (resp ? resp.status : 0));
      const total = Number(resp.headers && resp.headers.get && resp.headers.get('content-length')) || 0;
      if (total > maxBytes) return bad('file');
      if (resp.body && typeof resp.body.getReader === 'function') {
        const reader = resp.body.getReader(), chunks = [];
        let loaded = 0;
        while (true) {
          const rd = await reader.read();
          if (rd.done) break;
          loaded += rd.value.byteLength;
          if (loaded > maxBytes) { try { await reader.cancel(); } catch (e) {} return bad('file'); }
          chunks.push(rd.value);
          if (onProg) onProg({ loaded: loaded, total: total, pct: total ? Math.min(100, Math.round((loaded / total) * 100)) : null, cached: false });
        }
        const out = new Uint8Array(loaded);
        let p = 0;
        for (const ch of chunks) { out.set(ch, p); p += ch.byteLength; }
        const buf = out.buffer;
        if (c && typeof Response === 'function') {
          try { await c.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) { /* 容量超過等は 無視 */ }
        }
        return { ok: true, buffer: buf, cached: false };
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength > maxBytes) return bad('file');
      if (onProg) onProg({ loaded: buf.byteLength, total: buf.byteLength, pct: 100, cached: false });
      if (c && typeof Response === 'function') {
        try { await c.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) { /* 無視 */ }
      }
      return { ok: true, buffer: buf, cached: false };
    } catch (e) {
      return bad('fetch');
    }
  };

  /* ---- ゼロ依存 WebGPU アクセラレータ(重み常駐キャッシュ + F32/Q8_0/Q4_0 シェーダ・非対応時は CPU フォールバック)---- */
  const createGpuBackend = async () => {
    try {
      if (typeof navigator === 'undefined' || !navigator.gpu || typeof navigator.gpu.requestAdapter !== 'function') return null;
      let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return null;
      const reqLimits = {};
      if (adapter.limits) {
        if (adapter.limits.maxStorageBufferBindingSize > 134217728) reqLimits.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 2147483644);
        if (adapter.limits.maxBufferSize > 268435456) reqLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 2147483644);
      }
      let device = null;
      try { device = await adapter.requestDevice(Object.keys(reqLimits).length ? { requiredLimits: reqLimits } : undefined); }
      catch (_) {
        try {
          const fb = {};
          if (adapter.limits && adapter.limits.maxStorageBufferBindingSize > 134217728) fb.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 536870912);
          if (adapter.limits && adapter.limits.maxBufferSize > 268435456) fb.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 1073741824);
          device = await adapter.requestDevice(Object.keys(fb).length ? { requiredLimits: fb } : undefined);
        } catch (_2) { device = await adapter.requestDevice(); }
      }
      if (!device || typeof GPUBufferUsage === 'undefined') return null;
      const maxBindBytes = (device.limits && device.limits.maxStorageBufferBindingSize) || 134217728;
      const maxBufBytes = (device.limits && device.limits.maxBufferSize) || 268435456;

      const wgslReduce = [
        '  sh[tid] = acc;',
        '  workgroupBarrier();',
        '  if (tid < 32u) { sh[tid] = sh[tid] + sh[tid + 32u]; } workgroupBarrier();',
        '  if (tid < 16u) { sh[tid] = sh[tid] + sh[tid + 16u]; } workgroupBarrier();',
        '  if (tid < 8u)  { sh[tid] = sh[tid] + sh[tid + 8u];  } workgroupBarrier();',
        '  if (tid < 4u)  { sh[tid] = sh[tid] + sh[tid + 4u];  } workgroupBarrier();',
        '  if (tid < 2u)  { sh[tid] = sh[tid] + sh[tid + 2u];  } workgroupBarrier();',
        '  if (tid == 0u && i < dims.r) { y[i] = sh[0] + sh[1]; }',
        '}'
      ].join('\n');

      const wgslReduce4 = [
        '  sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2; sh3[tid] = a3;',
        '  workgroupBarrier();',
        '  if (tid < 32u) { sh0[tid] += sh0[tid + 32u]; sh1[tid] += sh1[tid + 32u]; sh2[tid] += sh2[tid + 32u]; sh3[tid] += sh3[tid + 32u]; } workgroupBarrier();',
        '  if (tid < 16u) { sh0[tid] += sh0[tid + 16u]; sh1[tid] += sh1[tid + 16u]; sh2[tid] += sh2[tid + 16u]; sh3[tid] += sh3[tid + 16u]; } workgroupBarrier();',
        '  if (tid < 8u)  { sh0[tid] += sh0[tid + 8u];  sh1[tid] += sh1[tid + 8u];  sh2[tid] += sh2[tid + 8u];  sh3[tid] += sh3[tid + 8u];  } workgroupBarrier();',
        '  if (tid < 4u)  { sh0[tid] += sh0[tid + 4u];  sh1[tid] += sh1[tid + 4u];  sh2[tid] += sh2[tid + 4u];  sh3[tid] += sh3[tid + 4u];  } workgroupBarrier();',
        '  if (tid < 2u)  { sh0[tid] += sh0[tid + 2u];  sh1[tid] += sh1[tid + 2u];  sh2[tid] += sh2[tid + 2u];  sh3[tid] += sh3[tid + 2u];  } workgroupBarrier();',
        '  if (tid == 0u) {',
        '    if (i0 < dims.r) { y[i0] = sh0[0] + sh0[1]; }',
        '    if (i0 + 1u < dims.r) { y[i0 + 1u] = sh1[0] + sh1[1]; }',
        '    if (i0 + 2u < dims.r) { y[i0 + 2u] = sh2[0] + sh2[1]; }',
        '    if (i0 + 3u < dims.r) { y[i0 + 3u] = sh3[0] + sh3[1]; }',
        '  }',
        '}'
      ].join('\n');

      const wgslF32 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> w: array<f32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let c = dims.c; let c4 = c & ~3u;',
        '    let o0 = i0 * c; let o1 = min(i0 + 1u, dims.r - 1u) * c; let o2 = min(i0 + 2u, dims.r - 1u) * c; let o3 = min(i0 + 3u, dims.r - 1u) * c;',
        '    for (var j: u32 = tid * 4u; j < c4; j = j + 256u) {',
        '      let xv = vec4<f32>(x[j], x[j + 1u], x[j + 2u], x[j + 3u]);',
        '      a0 += dot(vec4<f32>(w[o0 + j], w[o0 + j + 1u], w[o0 + j + 2u], w[o0 + j + 3u]), xv);',
        '      a1 += dot(vec4<f32>(w[o1 + j], w[o1 + j + 1u], w[o1 + j + 2u], w[o1 + j + 3u]), xv);',
        '      a2 += dot(vec4<f32>(w[o2 + j], w[o2 + j + 1u], w[o2 + j + 2u], w[o2 + j + 3u]), xv);',
        '      a3 += dot(vec4<f32>(w[o3 + j], w[o3 + j + 1u], w[o3 + j + 2u], w[o3 + j + 3u]), xv);',
        '    }',
        '    for (var j: u32 = c4 + tid; j < c; j = j + 64u) { let xv = x[j]; a0 += w[o0 + j] * xv; a1 += w[o1 + j] * xv; a2 += w[o2 + j] * xv; a3 += w[o3 + j] * xv; }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ8 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u;',
        '    let sb0 = i0 * nb; let sb1 = min(i0 + 1u, rm1) * nb; let sb2 = min(i0 + 2u, rm1) * nb; let sb3 = min(i0 + 3u, rm1) * nb;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 4u;',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let q0 = (sb0 + b) * 8u; let q1 = (sb1 + b) * 8u; let q2 = (sb2 + b) * 8u; let q3 = (sb3 + b) * 8u;',
        '      for (var k: u32 = k0; k < k0 + 4u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let xv = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        d0 += dot(vec4<f32>(unpack4xI8(q[q0 + k])), xv);',
        '        d1 += dot(vec4<f32>(unpack4xI8(q[q1 + k])), xv);',
        '        d2 += dot(vec4<f32>(unpack4xI8(q[q2 + k])), xv);',
        '        d3 += dot(vec4<f32>(unpack4xI8(q[q3 + k])), xv);',
        '      }',
        '      a0 += d0 * sc[sb0 + b]; a1 += d1 * sc[sb1 + b]; a2 += d2 * sc[sb2 + b]; a3 += d3 * sc[sb3 + b];',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u;',
        '    let sb0 = i0 * nb; let sb1 = min(i0 + 1u, rm1) * nb; let sb2 = min(i0 + 2u, rm1) * nb; let sb3 = min(i0 + 3u, rm1) * nb;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 2u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u); let c8 = vec4<f32>(8.0);',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let q0 = (sb0 + b) * 4u; let q1 = (sb1 + b) * 4u; let q2 = (sb2 + b) * 4u; let q3 = (sb3 + b) * 4u;',
        '      for (var k: u32 = k0; k < k0 + 2u; k = k + 1u) {',
        '        let bx = xo + k * 4u;',
        '        let xa = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        let xb = vec4<f32>(x[bx + 16u], x[bx + 17u], x[bx + 18u], x[bx + 19u]);',
        '        let u0 = unpack4xU8(q[q0 + k]); d0 += dot(vec4<f32>(u0 & m15) - c8, xa) + dot(vec4<f32>(u0 >> sh4) - c8, xb);',
        '        let u1 = unpack4xU8(q[q1 + k]); d1 += dot(vec4<f32>(u1 & m15) - c8, xa) + dot(vec4<f32>(u1 >> sh4) - c8, xb);',
        '        let u2 = unpack4xU8(q[q2 + k]); d2 += dot(vec4<f32>(u2 & m15) - c8, xa) + dot(vec4<f32>(u2 >> sh4) - c8, xb);',
        '        let u3 = unpack4xU8(q[q3 + k]); d3 += dot(vec4<f32>(u3 & m15) - c8, xa) + dot(vec4<f32>(u3 >> sh4) - c8, xb);',
        '      }',
        '      a0 += d0 * sc[sb0 + b]; a1 += d1 * sc[sb1 + b]; a2 += d2 * sc[sb2 + b]; a3 += d3 * sc[sb3 + b];',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ4K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn q4k_sc(s0: u32, s1: u32, s2: u32, g: u32) -> vec4<u32> {',
        '  if (g < 2u) { let sh0 = g * 16u; let sh1 = sh0 + 8u; return vec4<u32>((s0 >> sh0) & 63u, (s1 >> sh0) & 63u, (s0 >> sh1) & 63u, (s1 >> sh1) & 63u); }',
        '  let sh0 = (g - 2u) * 16u; let sh1 = sh0 + 8u; let bA = (s2 >> sh0) & 255u; let bB = (s2 >> sh1) & 255u;',
        '  return vec4<u32>((bA & 15u) | ((((s0 >> sh0) >> 6u) & 3u) << 4u), (bA >> 4u) | ((((s1 >> sh0) >> 6u) & 3u) << 4u), (bB & 15u) | ((((s0 >> sh1) >> 6u) & 3u) << 4u), (bB >> 4u) | ((((s1 >> sh1) >> 6u) & 3u) << 4u));',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nbK = dims.c >> 8u; let rm1 = dims.r - 1u; let g = tid & 3u; let b0 = tid >> 2u;',
        '    let rw0 = i0 * nbK * 36u; let rw1 = min(i0 + 1u, rm1) * nbK * 36u; let rw2 = min(i0 + 2u, rm1) * nbK * 36u; let rw3 = min(i0 + 3u, rm1) * nbK * 36u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u);',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = b * 36u; let xo = b * 256u + g * 64u;',
        '      let w0 = rw0 + bo; let w1 = rw1 + bo; let w2 = rw2 + bo; let w3 = rw3 + bo;',
        '      let qo0 = w0 + 4u + g * 8u; let qo1 = w1 + 4u + g * 8u; let qo2 = w2 + 4u + g * 8u; let qo3 = w3 + 4u + g * 8u;',
        '      var p01: f32 = 0.0; var p02: f32 = 0.0; var p11: f32 = 0.0; var p12: f32 = 0.0;',
        '      var p21: f32 = 0.0; var p22: f32 = 0.0; var p31: f32 = 0.0; var p32: f32 = 0.0;',
        '      var xs1: f32 = 0.0; var xs2: f32 = 0.0;',
        '      for (var k: u32 = 0u; k < 8u; k = k + 1u) {',
        '        let bx = xo + k * 4u;',
        '        let xa = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        let xb = vec4<f32>(x[bx + 32u], x[bx + 33u], x[bx + 34u], x[bx + 35u]);',
        '        xs1 += xa.x + xa.y + xa.z + xa.w; xs2 += xb.x + xb.y + xb.z + xb.w;',
        '        let u0 = unpack4xU8(raw[qo0 + k]); p01 += dot(vec4<f32>(u0 & m15), xa); p02 += dot(vec4<f32>(u0 >> sh4), xb);',
        '        let u1 = unpack4xU8(raw[qo1 + k]); p11 += dot(vec4<f32>(u1 & m15), xa); p12 += dot(vec4<f32>(u1 >> sh4), xb);',
        '        let u2 = unpack4xU8(raw[qo2 + k]); p21 += dot(vec4<f32>(u2 & m15), xa); p22 += dot(vec4<f32>(u2 >> sh4), xb);',
        '        let u3 = unpack4xU8(raw[qo3 + k]); p31 += dot(vec4<f32>(u3 & m15), xa); p32 += dot(vec4<f32>(u3 >> sh4), xb);',
        '      }',
        '      let dp0 = unpack2x16float(raw[w0]); let sc0 = q4k_sc(raw[w0 + 1u], raw[w0 + 2u], raw[w0 + 3u], g);',
        '      a0 += dp0.x * (f32(sc0.x) * p01 + f32(sc0.z) * p02) - dp0.y * (f32(sc0.y) * xs1 + f32(sc0.w) * xs2);',
        '      let dp1 = unpack2x16float(raw[w1]); let sc1 = q4k_sc(raw[w1 + 1u], raw[w1 + 2u], raw[w1 + 3u], g);',
        '      a1 += dp1.x * (f32(sc1.x) * p11 + f32(sc1.z) * p12) - dp1.y * (f32(sc1.y) * xs1 + f32(sc1.w) * xs2);',
        '      let dp2 = unpack2x16float(raw[w2]); let sc2 = q4k_sc(raw[w2 + 1u], raw[w2 + 2u], raw[w2 + 3u], g);',
        '      a2 += dp2.x * (f32(sc2.x) * p21 + f32(sc2.z) * p22) - dp2.y * (f32(sc2.y) * xs1 + f32(sc2.w) * xs2);',
        '      let dp3 = unpack2x16float(raw[w3]); let sc3 = q4k_sc(raw[w3 + 1u], raw[w3 + 2u], raw[w3 + 3u], g);',
        '      a3 += dp3.x * (f32(sc3.x) * p31 + f32(sc3.z) * p32) - dp3.y * (f32(sc3.y) * xs1 + f32(sc3.w) * xs2);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ6K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_i8(o: u32) -> f32 { let v = r_u8(o); return f32(select(i32(v), i32(v) - 256, v > 127u)); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 210u;',
        '    let sub = tid & 3u; let half = sub >> 1u; let is = sub & 1u; let b0 = tid >> 2u; let l0 = is << 4u;',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = rbo + b * 210u; let xo = b * 256u; let d = r_f16(bo + 208u);',
        '      let ql = bo + half * 64u; let qh = bo + 128u + half * 32u; let sc = bo + 192u + half * 8u; let xh = xo + half * 128u;',
        '      let sc0 = r_i8(sc + is); let sc2 = r_i8(sc + is + 2u); let sc4 = r_i8(sc + is + 4u); let sc6 = r_i8(sc + is + 6u);',
        '      var p0: f32 = 0.0; var p2: f32 = 0.0; var p4: f32 = 0.0; var p6: f32 = 0.0;',
        '      for (var l: u32 = l0; l < l0 + 16u; l = l + 1u) {',
        '        let qv = r_u8(qh + l); let loa = r_u8(ql + l); let lob = r_u8(ql + l + 32u);',
        '        p0 = p0 + f32(i32((loa & 15u) | ((qv & 3u) << 4u)) - 32) * x[xh + l];',
        '        p2 = p2 + f32(i32((lob & 15u) | (((qv >> 2u) & 3u) << 4u)) - 32) * x[xh + l + 32u];',
        '        p4 = p4 + f32(i32((loa >> 4u) | (((qv >> 4u) & 3u) << 4u)) - 32) * x[xh + l + 64u];',
        '        p6 = p6 + f32(i32((lob >> 4u) | (((qv >> 6u) & 3u) << 4u)) - 32) * x[xh + l + 96u];',
        '      }',
        '      acc = acc + d * (sc0 * p0 + sc2 * p2 + sc4 * p4 + sc6 * p6);',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslPTQ1 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn ptq1_blk(wo: u32, xo: u32) -> f32 {',
        '  let w0 = raw[wo]; let w1 = raw[wo + 1u]; let w2 = raw[wo + 2u]; let w3 = raw[wo + 3u];',
        '  let w4 = raw[wo + 4u]; let w5 = raw[wo + 5u]; let w6 = raw[wo + 6u];',
        '  let d = unpack2x16float(w6 >> 16u).x; var s: f32 = 0.0;',
        '  var p = w0;',
        '  for (var m: u32 = 0u; m < 4u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w1;',
        '  for (var m: u32 = 4u; m < 8u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w2;',
        '  for (var m: u32 = 8u; m < 12u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w3;',
        '  for (var m: u32 = 12u; m < 16u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w4;',
        '  for (var m: u32 = 0u; m < 4u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+80u+m] + lut[l0+1u]*x[xo+88u+m] + lut[l0+2u]*x[xo+96u+m] + lut[l0+3u]*x[xo+104u+m] + lut[l0+4u]*x[xo+112u+m]; }',
        '  p = w5;',
        '  for (var m: u32 = 4u; m < 8u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+80u+m] + lut[l0+1u]*x[xo+88u+m] + lut[l0+2u]*x[xo+96u+m] + lut[l0+3u]*x[xo+104u+m] + lut[l0+4u]*x[xo+112u+m]; }',
        '  let h0 = (w6 & 255u) * 5u; let h1 = ((w6 >> 8u) & 255u) * 5u;',
        '  s += lut[h0]*x[xo+120u] + lut[h1]*x[xo+121u] + lut[h0+1u]*x[xo+122u] + lut[h1+1u]*x[xo+123u] + lut[h0+2u]*x[xo+124u] + lut[h1+2u]*x[xo+125u] + lut[h0+3u]*x[xo+126u] + lut[h1+3u]*x[xo+127u];',
        '  return s * d;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb128 = dims.c >> 7u; let rm1 = dims.r - 1u; let rW = nb128 * 7u;',
        '    let rw0 = i0 * rW; let rw1 = min(i0 + 1u, rm1) * rW; let rw2 = min(i0 + 2u, rm1) * rW; let rw3 = min(i0 + 3u, rm1) * rW;',
        '    for (var b: u32 = tid; b < nb128; b = b + 64u) {',
        '      let bo = b * 7u; let xo = b * 128u;',
        '      a0 += ptq1_blk(rw0 + bo, xo); a1 += ptq1_blk(rw1 + bo, xo); a2 += ptq1_blk(rw2 + bo, xo); a3 += ptq1_blk(rw3 + bo, xo);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslActMul = [
        'struct ActCfg { n: u32, mode: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ActCfg;',
        '@group(0) @binding(1) var<storage, read> g: array<f32>;',
        '@group(0) @binding(2) var<storage, read> u: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  let gv = g[i];',
        '  if (cfg.mode == 1u) { out[i] = 0.5 * gv * (1.0 + tanh(0.79788456 * (gv + 0.044715 * gv * gv * gv))) * u[i]; }',
        '  else { out[i] = (gv / (1.0 + exp(-gv))) * u[i]; }',
        '}'
      ].join('\n');

      const wgslT158 = [
        'struct Dims { r: u32, c: u32, scale: f32, _pad: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let cb = dims.c >> 2u; let rbo = i * cb;',
        '    for (var b: u32 = tid; b < cb; b = b + 64u) {',
        '      let byte = r_u8(rbo + b); let xo = b * 4u;',
        '      let t0 = f32(i32(byte & 3u) - 1); let t1 = f32(i32((byte >> 2u) & 3u) - 1);',
        '      let t2 = f32(i32((byte >> 4u) & 3u) - 1); let t3 = f32(i32((byte >> 6u) & 3u) - 1);',
        '      acc = acc + select(t0, 0.0, (byte & 3u) == 3u) * x[xo]',
        '                + select(t1, 0.0, ((byte >> 2u) & 3u) == 3u) * x[xo + 1u]',
        '                + select(t2, 0.0, ((byte >> 4u) & 3u) == 3u) * x[xo + 2u]',
        '                + select(t3, 0.0, ((byte >> 6u) & 3u) == 3u) * x[xo + 3u];',
        '    }',
        '    acc = acc * dims.scale;',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ4NL = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nb = dims.c >> 5u; let rbo = i * nb * 18u;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = rbo + b * 18u; let xo = b * 32u; let d = r_f16(bo); var s: f32 = 0.0;',
        '      for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '        let v = r_u8(bo + 2u + j);',
        '        s = s + lut[v & 15u] * x[xo + j] + lut[v >> 4u] * x[xo + 16u + j];',
        '      }',
        '      acc = acc + d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ2G64 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nb = dims.c >> 6u; let rbo = i * nb * 18u;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = rbo + b * 18u; let xo = b * 64u; let d = r_f16(bo); var s: f32 = 0.0;',
        '      for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '        let v = r_u8(bo + 2u + j); let jo = xo + j * 4u;',
        '        s = s + (f32(v & 3u) - 1.0) * x[jo] + (f32((v >> 2u) & 3u) - 1.0) * x[jo + 1u] + (f32((v >> 4u) & 3u) - 1.0) * x[jo + 2u] + (f32((v >> 6u) & 3u) - 1.0) * x[jo + 3u];',
        '      }',
        '      acc = acc + d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslRmsNorm = [
        'struct RmsCfg { n: u32, eps: f32 };',
        '@group(0) @binding(0) var<uniform> cfg: RmsCfg;',
        '@group(0) @binding(1) var<storage, read> x: array<f32>;',
        '@group(0) @binding(2) var<storage, read> w: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let n = cfg.n; var s: f32 = 0.0;',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { let v = x[i]; s = s + v * v; }',
        '  sh[tid] = s; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '  let inv = inverseSqrt(sh[0] / f32(n) + cfg.eps);',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { out[i] = x[i] * inv * w[i]; }',
        '}'
      ].join('\n');
      const wgslHeadRopeKv = [
        'struct HeadCfg { nH: u32, hd: u32, rotDim: u32, flags: u32, kvDim: u32, epsBits: u32, p0: u32, p1: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: HeadCfg;',
        '@group(0) @binding(1) var<uniform> dyn: vec4<u32>;',
        '@group(0) @binding(2) var<storage, read_write> buf: array<f32>;',
        '@group(0) @binding(3) var<storage, read> nw: array<f32>;',
        '@group(0) @binding(4) var<storage, read> cosT: array<f32>;',
        '@group(0) @binding(5) var<storage, read> sinT: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> kvCache: array<u32>;',
        '@group(0) @binding(7) var<storage, read> bias: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tid = lid.x; let hd = cfg.hd; let base = hh * hd; let fl = cfg.flags;',
        '  if ((fl & 32u) != 0u) {',
        '    for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] + bias[base + d]; }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 6u) != 0u) {',
        '    var s: f32 = 0.0;',
        '    for (var d: u32 = tid; d < hd; d = d + 64u) { let v = buf[base + d]; s = s + v * v; }',
        '    sh[tid] = s; workgroupBarrier();',
        '    for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '    let inv = inverseSqrt(sh[0] / f32(hd) + bitcast<f32>(cfg.epsBits));',
        '    if ((fl & 4u) != 0u) { for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] * inv; } }',
        '    else { for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] * inv * nw[d]; } }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 8u) != 0u) {',
        '    let half = cfg.rotDim >> 1u; let co = dyn.x * half; let neox = (fl & 1u) != 0u;',
        '    for (var p: u32 = tid; p < half; p = p + 64u) {',
        '      let c = cosT[co + p]; let s = sinT[co + p];',
        '      let i0 = select(base + p * 2u, base + p, neox);',
        '      let i1 = select(base + p * 2u + 1u, base + p + half, neox);',
        '      let a = buf[i0]; let b = buf[i1];',
        '      buf[i0] = a * c - b * s; buf[i1] = a * s + b * c;',
        '    }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 16u) != 0u) {',
        '    let dst = (dyn.x * cfg.kvDim + base) >> 1u; let hd2 = hd >> 1u;',
        '    for (var d: u32 = tid; d < hd2; d = d + 64u) {',
        '      let s0 = base + d * 2u;',
        '      kvCache[dst + d] = pack2x16float(vec2<f32>(buf[s0], buf[s0 + 1u]));',
        '    }',
        '  }',
        '}'
      ].join('\n');
      const wgslGqaAttn = [
        'struct AttnCfg { H: u32, H_kv: u32, hd: u32, kvDim: u32, win: u32, sc1Bits: u32, ctx: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: AttnCfg;',
        '@group(0) @binding(1) var<uniform> dyn: vec4<u32>;',
        '@group(0) @binding(2) var<storage, read> q: array<f32>;',
        '@group(0) @binding(3) var<storage, read> kCache: array<u32>;',
        '@group(0) @binding(4) var<storage, read> vCache: array<u32>;',
        '@group(0) @binding(5) var<storage, read_write> sc: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> out: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tid = lid.x; let pos = dyn.x; let hd = cfg.hd; let hd2 = hd >> 1u; let kvDim = cfg.kvDim;',
        '  let gqa = cfg.H / cfg.H_kv; let kvH = hh / gqa; let bq = hh * hd; let bkv = kvH * hd; let scBase = hh * cfg.ctx;',
        '  let t0 = select(0u, pos - cfg.win + 1u, cfg.win > 0u && pos >= cfg.win);',
        '  let sc1 = bitcast<f32>(cfg.sc1Bits);',
        '  var lmax: f32 = -3.4028234e38;',
        '  for (var t: u32 = t0 + tid; t <= pos; t = t + 64u) {',
        '    var dotv: f32 = 0.0; let ko = (t * kvDim + bkv) >> 1u;',
        '    for (var d: u32 = 0u; d < hd2; d = d + 1u) {',
        '      let k2 = unpack2x16float(kCache[ko + d]);',
        '      dotv += q[bq + d * 2u] * k2.x + q[bq + d * 2u + 1u] * k2.y;',
        '    }',
        '    let s = dotv * sc1; sc[scBase + t] = s; lmax = max(lmax, s);',
        '  }',
        '  sh[tid] = lmax; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); } workgroupBarrier(); }',
        '  let mx = sh[0]; var lsum: f32 = 0.0;',
        '  for (var t: u32 = t0 + tid; t <= pos; t = t + 64u) { let e = exp(sc[scBase + t] - mx); sc[scBase + t] = e; lsum = lsum + e; }',
        '  sh[tid] = lsum; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '  let invZ = 1.0 / max(sh[0], 1e-30);',
        '  for (var d: u32 = tid; d < hd2; d = d + 64u) {',
        '    var acc: vec2<f32> = vec2<f32>(0.0, 0.0);',
        '    for (var t: u32 = t0; t <= pos; t = t + 1u) { acc += sc[scBase + t] * unpack2x16float(vCache[((t * kvDim + bkv) >> 1u) + d]); }',
        '    out[bq + d * 2u] = acc.x * invZ; out[bq + d * 2u + 1u] = acc.y * invZ;',
        '  }',
        '}'
      ].join('\n');
      const wgslResAddScale = [
        'struct ResCfg { n: u32, resSc: f32, lsc: f32, hasBias: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ResCfg;',
        '@group(0) @binding(1) var<storage, read_write> x: array<f32>;',
        '@group(0) @binding(2) var<storage, read> t: array<f32>;',
        '@group(0) @binding(3) var<storage, read> bias: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) { let b = select(0.0, bias[i], cfg.hasBias != 0u); x[i] = (x[i] + (t[i] + b) * cfg.resSc) * cfg.lsc; }',
        '}'
      ].join('\n');
      const wgslSplitQGate = [
        'struct QGCfg { totalQ: u32, hd: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: QGCfg;',
        '@group(0) @binding(1) var<storage, read> qg: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> qOut: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> agOut: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.totalQ) {',
        '    let hi = i / cfg.hd; let j = i - hi * cfg.hd; let src = hi * cfg.hd * 2u + j;',
        '    qOut[i] = qg[src]; agOut[i] = qg[src + cfg.hd];',
        '  }',
        '}'
      ].join('\n');
      const wgslSigGate = [
        'struct SGCfg { n: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: SGCfg;',
        '@group(0) @binding(1) var<storage, read_write> a: array<f32>;',
        '@group(0) @binding(2) var<storage, read> ag: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) { a[i] = a[i] / (1.0 + exp(-ag[i])); }',
        '}'
      ].join('\n');
      const wgslPleAct = [
        'struct PleCfg { pd: u32, off: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: PleCfg;',
        '@group(0) @binding(1) var<storage, read_write> pg: array<f32>;',
        '@group(0) @binding(2) var<storage, read> ple: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.pd) {',
        '    let z = pg[i]; pg[i] = 0.5 * z * (1.0 + tanh(0.79788456 * (z + 0.044715 * z * z * z))) * ple[cfg.off + i];',
        '  }',
        '}'
      ].join('\n');
      const wgslLogitPost = [
        'struct LogitCfg { n: u32, invScale: f32, cap: f32, invCap: f32 };',
        '@group(0) @binding(0) var<uniform> cfg: LogitCfg;',
        '@group(0) @binding(1) var<storage, read_write> lg: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) {',
        '    var v = lg[i] * cfg.invScale;',
        '    if (cfg.cap > 0.0) { v = tanh(v * cfg.invCap) * cfg.cap; }',
        '    lg[i] = v;',
        '  }',
        '}'
      ].join('\n');
      const wgslArgmax1 = [
        'struct ArgCfg { n: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ArgCfg;',
        '@group(0) @binding(1) var<storage, read> lg: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> outVal: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> outIdx: array<u32>;',
        'var<workgroup> shV: array<f32, 64>; var<workgroup> shI: array<u32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let stride = 256u * 64u; let start = wid.x * 64u + tid;',
        '  var bv: f32 = -3.4028234e38; var bi: u32 = 0u;',
        '  for (var i: u32 = start; i < cfg.n; i = i + stride) { let v = lg[i]; if (v > bv) { bv = v; bi = i; } }',
        '  shV[tid] = bv; shI[tid] = bi; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st && shV[tid + st] > shV[tid]) { shV[tid] = shV[tid + st]; shI[tid] = shI[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u) { outVal[wid.x] = shV[0]; outIdx[wid.x] = shI[0]; }',
        '}'
      ].join('\n');
      const wgslArgmax2 = [
        '@group(0) @binding(0) var<storage, read> inVal: array<f32>;',
        '@group(0) @binding(1) var<storage, read> inIdx: array<u32>;',
        '@group(0) @binding(2) var<storage, read_write> outBest: array<u32>;',
        'var<workgroup> shV: array<f32, 64>; var<workgroup> shI: array<u32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; var bv: f32 = -3.4028234e38; var bi: u32 = 0u;',
        '  for (var i: u32 = tid; i < 256u; i = i + 64u) { let v = inVal[i]; if (v > bv) { bv = v; bi = inIdx[i]; } }',
        '  shV[tid] = bv; shI[tid] = bi; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st && shV[tid + st] > shV[tid]) { shV[tid] = shV[tid + st]; shI[tid] = shI[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u) { outBest[0] = shI[0]; outBest[1] = bitcast<u32>(shV[0]); }',
        '}'
      ].join('\n');

      const wgslFwht = [
        'struct FwhtCfg { c: u32, bs: u32, hasSigns: u32, ghd: u32, gnk: u32, grep: u32, invSqrtBsBits: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: FwhtCfg;',
        '@group(0) @binding(1) var<storage, read> srcBuf: array<f32>;',
        '@group(0) @binding(2) var<storage, read> signs: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dstBuf: array<f32>;',
        'var<workgroup> sh: array<f32, 256>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let bs = cfg.bs; let base = wid.x * bs;',
        '  for (var k: u32 = tid; k < bs; k = k + 64u) {',
        '    let dst = base + k; var v: f32;',
        '    if (cfg.ghd > 0u) {',
        '      let bi = dst / cfg.ghd; let d2 = dst - bi * cfg.ghd; let k2 = bi / cfg.grep; let r2 = bi - k2 * cfg.grep;',
        '      v = srcBuf[(r2 * cfg.gnk + k2) * cfg.ghd + d2];',
        '    } else { v = srcBuf[dst]; }',
        '    if (cfg.hasSigns != 0u) { v = v * signs[dst]; }',
        '    sh[k] = v;',
        '  }',
        '  workgroupBarrier();',
        '  var h: u32 = 1u;',
        '  let halfP = bs >> 1u;',
        '  loop {',
        '    if (h >= bs) { break; }',
        '    for (var p: u32 = tid; p < halfP; p = p + 64u) {',
        '      let grp = p / h; let rem = p - grp * h; let j = grp * (h << 1u) + rem;',
        '      let u = sh[j]; let v = sh[j + h]; sh[j] = u + v; sh[j + h] = u - v;',
        '    }',
        '    workgroupBarrier();',
        '    h = h << 1u;',
        '  }',
        '  let inv = bitcast<f32>(cfg.invSqrtBsBits);',
        '  for (var k: u32 = tid; k < bs; k = k + 64u) { dstBuf[base + k] = sh[k] * inv; }',
        '}'
      ].join('\n');
      const wgslDnConv = [
        'struct DnConvCfg { qkvDim: u32, dConv: u32, hasConv: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: DnConvCfg;',
        '@group(0) @binding(1) var<storage, read> qkv: array<f32>;',
        '@group(0) @binding(2) var<storage, read> convW: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> hist: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> qkvC: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let c = gid.x; if (c >= cfg.qkvDim) { return; }',
        '  var acc = qkv[c];',
        '  if (cfg.hasConv != 0u) {',
        '    let km1 = cfg.dConv - 1u; let cur = acc;',
        '    acc = cur * convW[c * cfg.dConv + km1];',
        '    for (var k: u32 = 0u; k < km1; k = k + 1u) { acc += hist[k * cfg.qkvDim + c] * convW[c * cfg.dConv + k]; }',
        '    if (km1 > 0u) {',
        '      for (var k: u32 = 0u; k < km1 - 1u; k = k + 1u) { hist[k * cfg.qkvDim + c] = hist[(k + 1u) * cfg.qkvDim + c]; }',
        '      hist[(km1 - 1u) * cfg.qkvDim + c] = cur;',
        '    }',
        '  }',
        '  qkvC[c] = acc / (1.0 + exp(-acc));',
        '}'
      ].join('\n');
      const wgslDnRec = [
        'struct DnRecCfg { nH: u32, nKH: u32, dk: u32, dv: u32, flags: u32, epsBits: u32, qScaleBits: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: DnRecCfg;',
        '@group(0) @binding(1) var<storage, read> qkvC: array<f32>;',
        '@group(0) @binding(2) var<storage, read> alpha: array<f32>;',
        '@group(0) @binding(3) var<storage, read> beta: array<f32>;',
        '@group(0) @binding(4) var<storage, read> params: array<f32>;',
        '@group(0) @binding(5) var<storage, read> gate: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> hState: array<f32>;',
        '@group(0) @binding(7) var<storage, read_write> yOut: array<f32>;',
        'var<workgroup> shQ: array<f32, 256>; var<workgroup> shK: array<f32, 256>; var<workgroup> shR: array<f32, 64>; var<workgroup> shR2: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tid = lid.x; let dk = cfg.dk; let dv = cfg.dv; let eps = bitcast<f32>(cfg.epsBits);',
        '  let qDim = cfg.nKH * dk; let kOff = qDim; let vOff = 2u * qDim;',
        '  let kh = (hh * cfg.nKH) / cfg.nH; let qb = kh * dk; let kb = kOff + kh * dk; let vb = vOff + hh * dv; let yb = hh * dv;',
        '  var qn: f32 = 0.0; var kn: f32 = 0.0;',
        '  for (var i: u32 = tid; i < dk; i = i + 64u) { let qv = qkvC[qb + i]; let kv = qkvC[kb + i]; qn += qv * qv; kn += kv * kv; }',
        '  shR[tid] = qn; shR2[tid] = kn; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { shR[tid] += shR[tid + st]; shR2[tid] += shR2[tid + st]; } workgroupBarrier(); }',
        '  let iq = bitcast<f32>(cfg.qScaleBits) * inverseSqrt(shR[0] + eps); let ik = inverseSqrt(shR2[0] + eps);',
        '  for (var i: u32 = tid; i < dk; i = i + 64u) { shQ[i] = qkvC[qb + i] * iq; shK[i] = qkvC[kb + i] * ik; }',
        '  workgroupBarrier();',
        '  let aRaw = select(0.0, alpha[hh], (cfg.flags & 8u) != 0u) + select(0.0, params[cfg.nH + hh], (cfg.flags & 1u) != 0u);',
        '  let spA = select(log(1.0 + exp(aRaw)), aRaw, aRaw > 20.0);',
        '  let aVal = params[hh];',
        '  let gDecay = select(exp(-exp(aVal) * spA), exp(aVal * spA), aVal < 0.0);',
        '  let betaV = 1.0 / (1.0 + exp(-select(0.0, beta[hh], (cfg.flags & 16u) != 0u)));',
        '  let sb = hh * dk * dv;',
        '  for (var j: u32 = tid; j < dv; j = j + 64u) {',
        '    let hp = sb + j * dk; var pred: f32 = 0.0;',
        '    for (var i: u32 = 0u; i < dk; i = i + 1u) { let hv = hState[hp + i] * gDecay; hState[hp + i] = hv; pred += hv * shK[i]; }',
        '    let bErr = betaV * (qkvC[vb + j] - pred); var oy: f32 = 0.0;',
        '    for (var i: u32 = 0u; i < dk; i = i + 1u) { let nv = hState[hp + i] + bErr * shK[i]; hState[hp + i] = nv; oy += nv * shQ[i]; }',
        '    yOut[yb + j] = oy;',
        '  }',
        '  workgroupBarrier();',
        '  if ((cfg.flags & 2u) != 0u) {',
        '    var yn: f32 = 0.0;',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { let v = yOut[yb + j]; yn += v * v; }',
        '    shR[tid] = yn; workgroupBarrier();',
        '    for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { shR[tid] += shR[tid + st]; } workgroupBarrier(); }',
        '    let ir = inverseSqrt(shR[0] / f32(dv) + eps); let nOff = cfg.nH * 2u;',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { yOut[yb + j] = yOut[yb + j] * ir * params[nOff + j]; }',
        '    workgroupBarrier();',
        '  }',
        '  if ((cfg.flags & 4u) != 0u) {',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { let gv = gate[yb + j]; yOut[yb + j] *= gv / (1.0 + exp(-gv)); }',
        '  }',
        '}'
      ].join('\n');

      const mkPipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: code }), entryPoint: 'main' } });
      const pipeF32 = mkPipe(wgslF32), pipeQ8 = mkPipe(wgslQ8), pipeQ4 = mkPipe(wgslQ4), pipeQ4K = mkPipe(wgslQ4K), pipeQ6K = mkPipe(wgslQ6K), pipePTQ1 = mkPipe(wgslPTQ1), pipeT158 = mkPipe(wgslT158), pipeIQ4NL = mkPipe(wgslIQ4NL), pipeQ2G64 = mkPipe(wgslQ2G64), pipeActMul = mkPipe(wgslActMul);
      const pipeRms = mkPipe(wgslRmsNorm), pipeHeadRopeKv = mkPipe(wgslHeadRopeKv), pipeGqaAttn = mkPipe(wgslGqaAttn), pipeResAdd = mkPipe(wgslResAddScale), pipeSplitQG = mkPipe(wgslSplitQGate), pipeSigGate = mkPipe(wgslSigGate), pipePleAct = mkPipe(wgslPleAct), pipeFwht = mkPipe(wgslFwht), pipeDnConv = mkPipe(wgslDnConv), pipeDnRec = mkPipe(wgslDnRec), pipeLogitPost = mkPipe(wgslLogitPost), pipeArgmax1 = mkPipe(wgslArgmax1), pipeArgmax2 = mkPipe(wgslArgmax2);
      const uActCfg = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const actCfgArr = new Uint32Array(2);
      let actBgCached = null, actBgGen = -1;
      const uPtq1Lut = device.createBuffer({ size: PTQ1_LUT.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uPtq1Lut, 0, Float32Array.from(PTQ1_LUT));
      const uIq4nlLut = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIq4nlLut, 0, Float32Array.from(KVALUES_IQ4NL));

      /* 重み行列ごとの GPUBuffer 常駐キャッシュ + 使い回し IO バッファ */
      let wCache = new WeakMap();
      const liveBufs = new Set();
      const track = (b) => { liveBufs.add(b); return b; };
      let uX = null, capX = 0, uY = null, uRead = null, capY = 0, ioGen = 0;
      const batchYs = [], batchYCaps = [];

      const ensureIO = (cBytes, rBytes) => {
        if (cBytes > capX) {
          if (uX) { try { uX.destroy(); } catch (e) {} liveBufs.delete(uX); }
          capX = Math.max(cBytes, capX * 2, 1024);
          uX = track(device.createBuffer({ size: capX, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          ioGen++;
        }
        if (rBytes > capY) {
          if (uY) { try { uY.destroy(); } catch (e) {} liveBufs.delete(uY); }
          if (uRead) { try { uRead.destroy(); } catch (e) {} liveBufs.delete(uRead); }
          capY = Math.max(rBytes, capY * 2, 1024);
          uY = track(device.createBuffer({ size: capY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
          uRead = track(device.createBuffer({ size: capY, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
          ioGen++;
        }
      };
      const ensureBatchY = (slot, rBytes) => {
        const need = Math.max(4, rBytes);
        if (!batchYs[slot] || need > batchYCaps[slot]) {
          if (batchYs[slot]) { try { batchYs[slot].destroy(); } catch (e) {} liveBufs.delete(batchYs[slot]); }
          batchYCaps[slot] = Math.max(need, (batchYCaps[slot] || 0) * 2, 1024);
          batchYs[slot] = track(device.createBuffer({ size: batchYCaps[slot], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
          ioGen++;
        }
        return batchYs[slot];
      };

      const getCachedWeight = (W) => {
        let ent = wCache.get(W);
        if (ent) return ent;
        const exactBytes = W.w ? W.w.byteLength : (W.raw ? W.raw.byteLength : (W.q ? W.q.byteLength : 0));
        const rawBytes = (exactBytes + 3) & ~3;
        if (!exactBytes) return null;
        if (rawBytes > maxBindBytes || rawBytes > maxBufBytes) {
          /* Auto-Sharded GPU Weights: 512MB/1GB 超の巨大 LM Head 等も 64 行アラインで複数 GPUBuffer へ自動分割して 100% GPU 実行 */
          const rowBytes = exactBytes / W.r;
          if (!Number.isInteger(rowBytes) || rowBytes <= 0) return null;
          const minLim = Math.min(maxBindBytes, maxBufBytes);
          const capB = Math.max(256, minLim - Math.min(4096, minLim >> 3));
          const maxRows = Math.floor(capB / rowBytes) & ~63;
          if (maxRows < 64) return null;
          const shards = [];
          for (let r0 = 0; r0 < W.r; r0 += maxRows) {
            const rc = Math.min(maxRows, W.r - r0);
            let subW = null;
            if (W.k === 'f') subW = { k: 'f', r: rc, c: W.c, w: W.w.subarray(r0 * W.c, (r0 + rc) * W.c) };
            else if (W.k === 'q' || W.k === 'q8') { const nb = W.c >> 5; subW = { k: W.k, r: rc, c: W.c, q: W.q.subarray(r0 * W.c, (r0 + rc) * W.c), s: W.s.subarray(r0 * nb, (r0 + rc) * nb) }; }
            else if (W.k === 'q4') { const nb = W.c >> 5; subW = { k: 'q4', r: rc, c: W.c, q: W.q.subarray(r0 * (W.c >> 1), (r0 + rc) * (W.c >> 1)), s: W.s.subarray(r0 * nb, (r0 + rc) * nb) }; }
            else if (W.raw) subW = { k: W.k, r: rc, c: W.c, raw: W.raw.subarray(r0 * rowBytes, (r0 + rc) * rowBytes), scale: W.scale };
            const sEnt = subW ? getCachedWeight(subW) : null;
            if (!sEnt) { for (const prev of shards) releaseWeight(prev.subW); return null; }
            shards.push({ r0: r0, rc: rc, ent: sEnt, subW: subW });
          }
          ent = { k: 'sharded', shards: shards };
          wCache.set(W, ent);
          return ent;
        }
        const uDim = track(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
        device.queue.writeBuffer(uDim, 0, new Uint32Array([W.r, W.c]));
        if (W.k === 'f') {
          const uW = track(device.createBuffer({ size: W.w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          device.queue.writeBuffer(uW, 0, W.w);
          ent = { k: 'f', uDim: uDim, uW: uW };
        } else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
          const qBytes = W.q.byteLength, qPad = (qBytes + 3) & ~3;
          const uQ = track(device.createBuffer({ size: qPad, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const uS = track(device.createBuffer({ size: Math.max(4, W.s.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const qView = new Uint8Array(W.q.buffer, W.q.byteOffset, qBytes);
          if (qPad === qBytes) device.queue.writeBuffer(uQ, 0, qView);
          else { const padded = new Uint8Array(qPad); padded.set(qView); device.queue.writeBuffer(uQ, 0, padded); }
          device.queue.writeBuffer(uS, 0, W.s);
          ent = { k: W.k, uDim: uDim, uQ: uQ, uS: uS };
        } else if (W.k === 'q4k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 't158' || W.k === 'q2g64') {
          const padLen = (W.raw.byteLength + 3) & ~3;
          const uRaw = track(device.createBuffer({ size: padLen, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          if (padLen === W.raw.byteLength) device.queue.writeBuffer(uRaw, 0, W.raw);
          else { const padded = new Uint8Array(padLen); padded.set(W.raw); device.queue.writeBuffer(uRaw, 0, padded); }
          if (W.k === 't158') {
            uDim.destroy(); liveBufs.delete(uDim);
            const uDimT = track(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
            const ab = new ArrayBuffer(16), dv = new DataView(ab);
            dv.setUint32(0, W.r, true); dv.setUint32(4, W.c, true); dv.setFloat32(8, W.scale || 1.0, true); dv.setUint32(12, 0, true);
            device.queue.writeBuffer(uDimT, 0, ab);
            ent = { k: 't158', uDim: uDimT, uRaw: uRaw };
          } else {
            ent = { k: W.k, uDim: uDim, uRaw: uRaw };
          }
        } else {
          uDim.destroy(); liveBufs.delete(uDim);
          return null;
        }
        wCache.set(W, ent);
        return ent;
      };

      let _gpuX = new Float32Array(4096);
      const _toF32 = (x) => {
        if (x instanceof Float32Array) return x;
        const n = x.length;
        if (_gpuX.length < n) _gpuX = new Float32Array(n);
        for (let i = 0; i < n; i++) _gpuX[i] = x[i];
        return _gpuX.subarray(0, n);
      };
      const dispatch = async (pipe, entries, r, xArr) => {
        const rBytes = r * 4;
        device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        const wgN = Math.ceil(r / 4);
        const wgX = Math.min(wgN, 32768), wgY = Math.ceil(wgN / wgX);
        pass.dispatchWorkgroups(wgX, wgY);
        pass.end();
        enc.copyBufferToBuffer(uY, 0, uRead, 0, rBytes);
        device.queue.submit([enc.finish()]);
        await uRead.mapAsync(GPUMapMode.READ, 0, rBytes);
        const res = new Float32Array(uRead.getMappedRange(0, rBytes)).slice();
        uRead.unmap();
        return res;
      };

      const releaseWeight = (W) => {
        if (!W) return;
        const ent = wCache.get(W);
        if (!ent) return;
        wCache.delete(W);
        if (ent.k === 'sharded' && ent.shards) {
          for (const s of ent.shards) releaseWeight(s.subW);
          return;
        }
        const drop = (buf) => { if (buf) { try { buf.destroy(); } catch (e) {} liveBufs.delete(buf); } };
        drop(ent.uDim); drop(ent.uW); drop(ent.uQ); drop(ent.uS); drop(ent.uRaw);
      };
      const clearCache = () => {
        for (const b of liveBufs) { try { b.destroy(); } catch (e) {} }
        liveBufs.clear();
        wCache = new WeakMap();
        uX = null; capX = 0; uY = null; uRead = null; capY = 0;
        batchYs.length = 0; batchYCaps.length = 0; actBgCached = null; actBgGen = -1; ioGen++;
      };
      const _pipeForEnt = (ent) => {
        if (ent.k === 'f') return pipeF32;
        if (ent.k === 'ptq1') return pipePTQ1;
        if (ent.k === 'iq4nl') return pipeIQ4NL;
        if (ent.k === 'q4k') return pipeQ4K;
        if (ent.k === 'q6k') return pipeQ6K;
        if (ent.k === 't158') return pipeT158;
        if (ent.k === 'q2g64') return pipeQ2G64;
        return ent.k === 'q4' ? pipeQ4 : pipeQ8;
      };
      const _mkMatBg = (ent, inBuf, outBuf) => {
        if (ent.k === 'sharded') {
          const baseBuf = outBuf.buffer || outBuf, baseOff = outBuf.offset || 0;
          return {
            sharded: true,
            parts: ent.shards.map((s) => ({
              rows: s.rc,
              m: _mkMatBg(s.ent, inBuf, { buffer: baseBuf, offset: baseOff + s.r0 * 4, size: s.rc * 4 })
            }))
          };
        }
        const pipe = _pipeForEnt(ent);
        const r4 = (ent.k === 'f' || ent.k === 'q' || ent.k === 'q8' || ent.k === 'q4' || ent.k === 'q4k' || ent.k === 'ptq1');
        const outRes = outBuf.buffer ? outBuf : { buffer: outBuf };
        let entries;
        if (ent.k === 'f') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uW } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else if (ent.k === 'ptq1' || ent.k === 'iq4nl') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: ent.k === 'ptq1' ? uPtq1Lut : uIq4nlLut } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'q4k' || ent.k === 'q6k' || ent.k === 't158' || ent.k === 'q2g64') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        return { pipe: pipe, bg: device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries }), r4: r4 };
      };
      const _pipeAndBg = (ent, outBuf, slot) => {
        if (slot < 0 && ent.bg && ent.bgGen === ioGen) return ent.bg;
        if (slot >= 0 && ent.bgs && ent.bgsGen === ioGen && ent.bgs[slot]) return ent.bgs[slot];
        const res = _mkMatBg(ent, uX, outBuf);
        if (slot < 0) { ent.bg = res; ent.bgGen = ioGen; }
        else { if (!ent.bgs || ent.bgsGen !== ioGen) { ent.bgs = []; ent.bgsGen = ioGen; } ent.bgs[slot] = res; }
        return res;
      };

      /* ---- フル GPU 常駐パイプライン (全層 RMSNorm / QKV / QK-Norm / RoPE / KV-Cache / GQA / FFN / LM-Head / Argmax を 1 submit で完結) ---- */
      const _f32Bits = (v) => { const f = new Float32Array([v]); return new Uint32Array(f.buffer)[0]; };
      const initResident = (M) => {
        if (!M || !M.ok || M._lazyLayers || M.posEmb || M.embNormW || M.nfB || M.noRope) return null;
        const D = M.D, L = M.L, H = M.H, V = M.V, FF = M.FF, ctx = M.ctx;
        const maxQDim = M.maxQDim || D, maxKvDim = M.maxKvDim || M.kvDim || D;
        const scBytes = H * ctx * 4;
        if (scBytes > maxBindBytes || V * 4 > maxBindBytes) return null;
        let maxDnQkv = 0, maxDnY = 0, maxDnH = 0, hasDn = false;
        for (let l = 0; l < L; l++) {
          const b = M.blk[l];
          if (!b || b.shortconv || b.mamba2 || b.rwkv || b.moe || b.qkv || b.n1b || b.n2b || !b.g || !b.u || !b.d) return null;
          if (b.deltanet) {
            const dn = b.deltanet;
            if (!dn.qkv || !dn.outProj || !dn.ssmA || dn.dk > 256 || (dn.norm && dn.norm.length !== dn.dv)) return null;
            hasDn = true;
            if (dn.qkv.r > maxDnQkv) maxDnQkv = dn.qkv.r;
            if (dn.outProj.c > maxDnY) maxDnY = dn.outProj.c;
            if (dn.nHeads > maxDnH) maxDnH = dn.nHeads;
          } else {
            if (!b.q || !b.o) return null;
          }
          const badH = (W) => W && W.hdmd && (W.hdmd.bs > 256 || (W.hdmd.bs & (W.hdmd.bs - 1)) !== 0);
          if (badH(b.q) || badH(b.k) || badH(b.v) || badH(b.o) || badH(b.g) || badH(b.u) || badH(b.d) || badH(b.attnGate) || badH(b.pleGate) || badH(b.pleProj)) return null;
          if (b.deltanet && (badH(b.deltanet.qkv) || badH(b.deltanet.gate) || badH(b.deltanet.outProj) || badH(b.deltanet.alpha) || badH(b.deltanet.beta))) return null;
        }
        const O = M.O || M.E;
        if (!O || (O.hdmd && (O.hdmd.bs > 256 || (O.hdmd.bs & (O.hdmd.bs - 1)) !== 0))) return null;
        const owned = [];
        const mkBuf = (size, usage, initData) => {
          const sz = Math.max(4, (size + 3) & ~3);
          const buf = device.createBuffer({ size: sz, usage: usage });
          owned.push(buf);
          if (initData) device.queue.writeBuffer(buf, 0, initData);
          return buf;
        };
        const mkStgF32 = (arr) => mkBuf(arr.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, arr instanceof Float32Array ? arr : Float32Array.from(arr));
        const mkUniU32 = (vals) => mkBuf(vals.length * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, new Uint32Array(vals));
        const STG_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const gX = mkBuf(D * 4, STG_RW);
        const gH = mkBuf(D * 4, STG_RW);
        const gT = mkBuf(D * 4, STG_RW);
        const gT2 = mkBuf(D * 4, STG_RW);
        const gQ = mkBuf(maxQDim * 4, STG_RW);
        const gQGate = mkBuf(maxQDim * 2 * 4, STG_RW);
        const gAttnG = mkBuf(maxQDim * 4, STG_RW);
        const gK = mkBuf(maxKvDim * 4, STG_RW);
        const gV = mkBuf(maxKvDim * 4, STG_RW);
        const gA = mkBuf(maxQDim * 4, STG_RW);
        const gGate = mkBuf(FF * 4, STG_RW);
        const gUp = mkBuf(FF * 4, STG_RW);
        const gFfnIn = mkBuf(FF * 4, STG_RW);
        const maxHdmdC = Math.max(D, FF, maxQDim, maxDnY, 256);
        const gHdmd = mkBuf(maxHdmdC * 4, STG_RW);
        const gDnQkv = hasDn ? mkBuf(maxDnQkv * 4, STG_RW) : null;
        const gDnQkvC = hasDn ? mkBuf(maxDnQkv * 4, STG_RW) : null;
        const gDnGate = hasDn ? mkBuf(maxDnY * 4, STG_RW) : null;
        const gDnAlpha = hasDn ? mkBuf(Math.max(4, maxDnH * 4), STG_RW) : null;
        const gDnBeta = hasDn ? mkBuf(Math.max(4, maxDnH * 4), STG_RW) : null;
        const gDnY = hasDn ? mkBuf(maxDnY * 4, STG_RW) : null;
        const signCache = new Map();
        const _mkMatH = (W, ent, inBuf, outBuf) => {
          if (!W || !W.hdmd) return { mat: _mkMatBg(ent, inBuf, outBuf), fwht: null };
          const hm = W.hdmd, bs = hm.bs, gp = hm.gdnPerm;
          let gSg = gDummyRO;
          if (hm.signs) {
            gSg = signCache.get(hm.signs);
            if (!gSg) { gSg = mkStgF32(hm.signs); signCache.set(hm.signs, gSg); }
          }
          const uFw = mkUniU32([W.c, bs, hm.signs ? 1 : 0, gp ? gp.hd : 0, gp ? gp.nk : 0, gp ? gp.rep : 0, _f32Bits(1 / Math.sqrt(bs)), 0]);
          const bgFw = device.createBindGroup({ layout: pipeFwht.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uFw } }, { binding: 1, resource: { buffer: inBuf } },
            { binding: 2, resource: { buffer: gSg } }, { binding: 3, resource: { buffer: gHdmd } }
          ] });
          return { mat: _mkMatBg(ent, gHdmd, outBuf), fwht: { bg: bgFw, nBlk: (W.c / bs) | 0 } };
        };
        const pleDim = M.pleDim || 0;
        const gPle = pleDim > 0 ? mkBuf(L * pleDim * 4, STG_RW) : null;
        const gPleG = pleDim > 0 ? mkBuf(pleDim * 4, STG_RW) : null;
        const gSc = mkBuf(scBytes, GPUBufferUsage.STORAGE);
        const gLogits = mkBuf(V * 4, STG_RW);
        const gLogitsRead = mkBuf(V * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const gArgVal = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgIdx = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgBest = mkBuf(8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const gArgRead = mkBuf(8, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const uDyn = mkBuf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const gDummyRO = mkBuf(16, GPUBufferUsage.STORAGE);
        const gDummyRW = mkBuf(16, GPUBufferUsage.STORAGE);
        const gCos = mkStgF32(M.cos), gSin = mkStgF32(M.sin);
        const gCosSwa = M.cosSwa ? mkStgF32(M.cosSwa) : gCos;
        const gSinSwa = M.sinSwa ? mkStgF32(M.sinSwa) : gSin;
        const uRmsD = mkUniU32([D, _f32Bits(M.eps)]);
        const uActFfn = mkUniU32([FF, M.act === 'gelu' ? 1 : 0]);
        const bgActFfn = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uActFfn } },
          { binding: 1, resource: { buffer: gGate } },
          { binding: 2, resource: { buffer: gUp } },
          { binding: 3, resource: { buffer: gFfnIn } }
        ] });
        const gKCache = new Array(L), gVCache = new Array(L);
        const layers = new Array(L);
        const failClean = () => { for (const b of owned) { try { b.destroy(); } catch (e) {} } return null; };
        const epsBits = _f32Bits(M.eps), resScBits = _f32Bits(M.residualScale || 1), oneBits = _f32Bits(1.0);
        const uResPlain = mkUniU32([D, resScBits, oneBits, 0]);
        const bgResT = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const bgResT2 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT2 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const uResPleOne = mkUniU32([D, oneBits, oneBits, 0]);
        const bgResPleT = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleOne } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const bgResPleT2 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleOne } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT2 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        for (let l = 0; l < L; l++) {
          const b = M.blk[l];
          const lhd = b.hd || M.hd, lHkv = b.H_kv || M.H_kv || H, lqD = b.qDim || D, lkvD = b.kvDim || M.kvDim || D;
          const isShared = b.kvSrc !== undefined && b.kvSrc >= 0;
          const eG = getCachedWeight(b.g), eU = getCachedWeight(b.u), eD = getCachedWeight(b.d);
          const ePleG = (pleDim > 0 && b.pleGate) ? getCachedWeight(b.pleGate) : null;
          const ePleP = (pleDim > 0 && b.pleProj) ? getCachedWeight(b.pleProj) : null;
          if (!eG || !eU || !eD || (b.pleGate && (!ePleG || !ePleP || !gPle))) return failClean();
          const gN1 = mkStgF32(b.n1), gN2 = mkStgF32(b.n2);
          const bgN1 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN1 } }, { binding: 3, resource: { buffer: gH } }] });
          const bgN2 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN2 } }, { binding: 3, resource: { buffer: gH } }] });
          let dnLayer = null, eQ = null, eK = null, eV = null, eO = null, eAG = null;
          let bgQHead = null, bgKHead = null, bgVHead = null, bgSplitQG = null, bgSigGate = null, bgAttn = null;
          if (b.deltanet) {
            const dn = b.deltanet;
            const eDnQkv = getCachedWeight(dn.qkv), eDnOut = getCachedWeight(dn.outProj);
            const eDnGate = dn.gate ? getCachedWeight(dn.gate) : null;
            const eDnA = dn.alpha ? getCachedWeight(dn.alpha) : null;
            const eDnB = dn.beta ? getCachedWeight(dn.beta) : null;
            if (!eDnQkv || !eDnOut || (dn.gate && !eDnGate) || (dn.alpha && !eDnA) || (dn.beta && !eDnB)) return failClean();
            const qkvR = dn.qkv.r, yR = dn.outProj.c, nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv || 4;
            const gConvW = dn.conv ? mkStgF32(dn.conv) : gDummyRO;
            const gConvHist = mkBuf(Math.max(1, (dConv - 1) * qkvR) * 4, GPUBufferUsage.STORAGE);
            const uConv = mkUniU32([qkvR, dConv, dn.conv ? 1 : 0, 0]);
            const bgConv = device.createBindGroup({ layout: pipeDnConv.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uConv } }, { binding: 1, resource: { buffer: gDnQkv } },
              { binding: 2, resource: { buffer: gConvW } }, { binding: 3, resource: { buffer: gConvHist } },
              { binding: 4, resource: { buffer: gDnQkvC } }
            ] });
            const pArr = new Float32Array(nH * 2 + dv);
            for (let i = 0; i < nH; i++) pArr[i] = dn.ssmA[i];
            if (dn.dtBias) for (let i = 0; i < nH; i++) pArr[nH + i] = dn.dtBias[i];
            if (dn.norm) for (let i = 0; i < dv; i++) pArr[nH * 2 + i] = dn.norm[i];
            const gParams = mkStgF32(pArr);
            const gHState = mkBuf(nH * dk * dv * 4, GPUBufferUsage.STORAGE);
            const rFlags = (dn.dtBias ? 1 : 0) | (dn.norm ? 2 : 0) | (dn.gate ? 4 : 0) | (dn.alpha ? 8 : 0) | (dn.beta ? 16 : 0);
            const uRec = mkUniU32([nH, nKH, dk, dv, rFlags, epsBits, _f32Bits(1 / Math.sqrt(dk)), 0]);
            const bgRec = device.createBindGroup({ layout: pipeDnRec.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uRec } }, { binding: 1, resource: { buffer: gDnQkvC } },
              { binding: 2, resource: { buffer: gDnAlpha } }, { binding: 3, resource: { buffer: gDnBeta } },
              { binding: 4, resource: { buffer: gParams } }, { binding: 5, resource: { buffer: dn.gate ? gDnGate : gDummyRO } },
              { binding: 6, resource: { buffer: gHState } }, { binding: 7, resource: { buffer: gDnY } }
            ] });
            dnLayer = {
              qkvR: qkvR, yR: yR, nH: nH,
              mQkv: _mkMatH(dn.qkv, eDnQkv, gH, gDnQkv),
              mGate: eDnGate ? _mkMatH(dn.gate, eDnGate, gH, gDnGate) : null,
              mAlpha: eDnA ? _mkMatH(dn.alpha, eDnA, gH, gDnAlpha) : null,
              mBeta: eDnB ? _mkMatH(dn.beta, eDnB, gH, gDnBeta) : null,
              bgConv: bgConv, bgRec: bgRec,
              mOut: _mkMatH(dn.outProj, eDnOut, gDnY, gT)
            };
          } else {
            if (!isShared) {
              const kvBytes = ctx * lkvD * 2;
              if (kvBytes > maxBindBytes || kvBytes > maxBufBytes) return failClean();
              gKCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
              gVCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
            } else {
              gKCache[l] = gKCache[b.kvSrc];
              gVCache[l] = gVCache[b.kvSrc];
            }
            eQ = getCachedWeight(b.q); eO = getCachedWeight(b.o);
            eK = !isShared && b.k ? getCachedWeight(b.k) : null;
            eV = !isShared && b.v ? getCachedWeight(b.v) : null;
            eAG = b.attnGate ? getCachedWeight(b.attnGate) : null;
            if (!eQ || !eO || (!isShared && !eK) || (!isShared && !eV && !M.vNorm) || (b.attnGate && !eAG)) return failClean();
            const cCos = b.swa ? gCosSwa : gCos, cSin = b.swa ? gSinSwa : gSin;
            const rDimCfg = b.swa ? (M.ropeDimSwa || 0) : (M.ropeDim || 0);
            const rotDim = (rDimCfg > 0 && rDimCfg < lhd) ? rDimCfg : lhd;
            const neoxBit = M.ropeNeox ? 1 : 0;
            const gQn = b.qn ? mkStgF32(b.qn) : gDummyRO;
            const gQb = b.qb ? mkStgF32(b.qb) : gDummyRO;
            const uQHead = mkUniU32([H, lhd, rotDim, neoxBit | (b.qn ? 2 : 0) | 8 | (b.qb ? 32 : 0), lkvD, epsBits, 0, 0]);
            bgQHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uQHead } }, { binding: 1, resource: { buffer: uDyn } },
              { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gQn } },
              { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
              { binding: 6, resource: { buffer: gDummyRW } }, { binding: 7, resource: { buffer: gQb } }
            ] });
            if (!isShared) {
              const gKn = b.kn ? mkStgF32(b.kn) : gDummyRO;
              const gKb = b.kb ? mkStgF32(b.kb) : gDummyRO;
              const uKHead = mkUniU32([lHkv, lhd, rotDim, neoxBit | (b.kn ? 2 : 0) | 8 | 16 | (b.kb ? 32 : 0), lkvD, epsBits, 0, 0]);
              bgKHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uKHead } }, { binding: 1, resource: { buffer: uDyn } },
                { binding: 2, resource: { buffer: gK } }, { binding: 3, resource: { buffer: gKn } },
                { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
                { binding: 6, resource: { buffer: gKCache[l] } }, { binding: 7, resource: { buffer: gKb } }
              ] });
              const gVb = b.vb ? mkStgF32(b.vb) : gDummyRO;
              const uVHead = mkUniU32([lHkv, lhd, rotDim, (M.vNorm ? 4 : 0) | 16 | (b.vb ? 32 : 0), lkvD, epsBits, 0, 0]);
              bgVHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uVHead } }, { binding: 1, resource: { buffer: uDyn } },
                { binding: 2, resource: { buffer: gV } }, { binding: 3, resource: { buffer: gDummyRO } },
                { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
                { binding: 6, resource: { buffer: gVCache[l] } }, { binding: 7, resource: { buffer: gVb } }
              ] });
            }
            if (b.qGateInterleaved) {
              const uQG = mkUniU32([lqD, lhd]);
              bgSplitQG = device.createBindGroup({ layout: pipeSplitQG.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uQG } }, { binding: 1, resource: { buffer: gQGate } },
                { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gAttnG } }
              ] });
            }
            if (b.qGateInterleaved || eAG) {
              const uSG = mkUniU32([lqD, 0]);
              bgSigGate = device.createBindGroup({ layout: pipeSigGate.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uSG } }, { binding: 1, resource: { buffer: gA } },
                { binding: 2, resource: { buffer: gAttnG } }
              ] });
            }
            const sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(lhd));
            const uAttn = mkUniU32([H, lHkv, lhd, lkvD, b.win || 0, _f32Bits(sc1), ctx, 0]);
            bgAttn = device.createBindGroup({ layout: pipeGqaAttn.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uAttn } }, { binding: 1, resource: { buffer: uDyn } },
              { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gKCache[l] } },
              { binding: 4, resource: { buffer: gVCache[l] } }, { binding: 5, resource: { buffer: gSc } },
              { binding: 6, resource: { buffer: gA } }
            ] });
          }
          let bgPan = null, bgPfn = null, bgResAttn = bgResT, bgResFfn = bgResT;
          if (b.pan) {
            const gPan = mkStgF32(b.pan);
            bgPan = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPan } }, { binding: 3, resource: { buffer: gT2 } }] });
            bgResAttn = bgResT2;
          }
          if (b.ob) {
            const gOb = mkStgF32(b.ob);
            const uResOb = mkUniU32([D, resScBits, oneBits, 1]);
            bgResAttn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResOb } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: b.pan ? gT2 : gT } }, { binding: 3, resource: { buffer: gOb } }] });
          }
          if (b.pfn) {
            const gPfn = mkStgF32(b.pfn);
            bgPfn = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPfn } }, { binding: 3, resource: { buffer: gT2 } }] });
          }
          const hasPleLayer = !!(ePleG && ePleP);
          if (b.lsc !== undefined && !hasPleLayer) {
            const uResLsc = mkUniU32([D, resScBits, _f32Bits(b.lsc), 0]);
            bgResFfn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResLsc } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: b.pfn ? gT2 : gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
          } else if (b.pfn) {
            bgResFfn = bgResT2;
          }
          let mPleGate = null, bgPleAct = null, mPleProj = null, bgPleNorm = null, bgResPle = null;
          if (hasPleLayer) {
            mPleGate = _mkMatH(b.pleGate, ePleG, gX, gPleG);
            const uPle = mkUniU32([pleDim, l * pleDim]);
            bgPleAct = device.createBindGroup({ layout: pipePleAct.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uPle } }, { binding: 1, resource: { buffer: gPleG } }, { binding: 2, resource: { buffer: gPle } }] });
            mPleProj = _mkMatH(b.pleProj, ePleP, gPleG, gT);
            if (b.plePostNorm) {
              const gPlePn = mkStgF32(b.plePostNorm);
              bgPleNorm = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPlePn } }, { binding: 3, resource: { buffer: gT2 } }] });
            }
            if (b.lsc !== undefined) {
              const uResPleLsc = mkUniU32([D, oneBits, _f32Bits(b.lsc), 0]);
              bgResPle = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleLsc } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: bgPleNorm ? gT2 : gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            } else {
              bgResPle = bgPleNorm ? bgResPleT2 : bgResPleT;
            }
          }
          let bgActL = bgActFfn;
          if (b.g.r !== FF) {
            const uActL = mkUniU32([b.g.r, M.act === 'gelu' ? 1 : 0]);
            bgActL = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uActL } }, { binding: 1, resource: { buffer: gGate } },
              { binding: 2, resource: { buffer: gUp } }, { binding: 3, resource: { buffer: gFfnIn } }
            ] });
          }
          layers[l] = {
            dn: dnLayer,
            isShared: isShared, copyKv: !dnLayer && !isShared && !eV, lqD: lqD, lkvD: lkvD, lHkv: lHkv, ff: b.g.r,
            qR: b.q ? b.q.r : 0, kR: b.k ? b.k.r : 0, vR: b.v ? b.v.r : 0,
            bgN1: bgN1, bgN2: bgN2, bgAct: bgActL,
            mQ: eQ ? _mkMatH(b.q, eQ, gH, b.qGateInterleaved ? gQGate : gQ) : null,
            mK: eK ? _mkMatH(b.k, eK, gH, gK) : null, mV: eV ? _mkMatH(b.v, eV, gH, gV) : null,
            mAG: eAG ? _mkMatH(b.attnGate, eAG, gH, gAttnG) : null, bgSplitQG: bgSplitQG, bgSigGate: bgSigGate,
            bgQHead: bgQHead, bgKHead: bgKHead, bgVHead: bgVHead, bgAttn: bgAttn,
            mO: eO ? _mkMatH(b.o, eO, gA, gT) : null, bgPan: bgPan, bgResAttn: bgResAttn,
            mG: _mkMatH(b.g, eG, gH, gGate), mU: _mkMatH(b.u, eU, gH, gUp), mD: _mkMatH(b.d, eD, gFfnIn, gT),
            bgPfn: bgPfn, bgResFfn: bgResFfn,
            mPleGate: mPleGate, bgPleAct: bgPleAct, mPleProj: mPleProj, bgPleNorm: bgPleNorm, bgResPle: bgResPle
          };
        }
        const eOHead = getCachedWeight(O);
        if (!eOHead) return failClean();
        const gNf = mkStgF32(M.nf);
        const bgNf = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gNf } }, { binding: 3, resource: { buffer: gH } }] });
        const mHead = _mkMatH(O, eOHead, gH, gLogits);
        const hasLogitPost = (M.logitScale > 0 && M.logitScale !== 1) || (M.logitSoftCap > 0);
        let bgLogitPost = null;
        if (hasLogitPost) {
          const invSc = (M.logitScale > 0 && M.logitScale !== 1) ? (1 / M.logitScale) : 1;
          const cap = M.logitSoftCap > 0 ? M.logitSoftCap : 0;
          const uLgPost = mkUniU32([V, _f32Bits(invSc), _f32Bits(cap), _f32Bits(cap > 0 ? 1 / cap : 0)]);
          bgLogitPost = device.createBindGroup({ layout: pipeLogitPost.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uLgPost } }, { binding: 1, resource: { buffer: gLogits } }] });
        }
        const uArgCfg = mkUniU32([V, 0]);
        const bgArg1 = device.createBindGroup({ layout: pipeArgmax1.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uArgCfg } }, { binding: 1, resource: { buffer: gLogits } },
          { binding: 2, resource: { buffer: gArgVal } }, { binding: 3, resource: { buffer: gArgIdx } }
        ] });
        const bgArg2 = device.createBindGroup({ layout: pipeArgmax2.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: gArgVal } }, { binding: 1, resource: { buffer: gArgIdx } },
          { binding: 2, resource: { buffer: gArgBest } }
        ] });
        return {
          M: M, D: D, L: L, H: H, V: V, FF: FF, pleDim: pleDim, owned: owned, dynArr: new Uint32Array(4), pleF32: pleDim > 0 ? new Float32Array(L * pleDim) : null,
          gX: gX, gK: gK, gV: gV, gPle: gPle, gLogits: gLogits, gLogitsRead: gLogitsRead, gArgBest: gArgBest, gArgRead: gArgRead, uDyn: uDyn,
          bgActFfn: bgActFfn, layers: layers, bgNf: bgNf, mHead: mHead, bgLogitPost: bgLogitPost, bgArg1: bgArg1, bgArg2: bgArg2,
          destroy: () => { for (const b of owned) { try { b.destroy(); } catch (e) {} } owned.length = 0; }
        };
      };
      const _dispMat = (pass, m, rows) => {
        if (m.sharded) {
          for (let k = 0; k < m.parts.length; k++) _dispMat(pass, m.parts[k].m, m.parts[k].rows);
          return;
        }
        const nWgs = m.r4 ? Math.ceil(rows / 4) : rows;
        const wgX = Math.min(nWgs, 32768), wgY = Math.ceil(nWgs / wgX);
        pass.setPipeline(m.pipe); pass.setBindGroup(0, m.bg); pass.dispatchWorkgroups(wgX, wgY);
      };
      const _dispMatH = (pass, mh, rows) => {
        if (mh.fwht) {
          pass.setPipeline(pipeFwht); pass.setBindGroup(0, mh.fwht.bg); pass.dispatchWorkgroups(mh.fwht.nBlk);
        }
        _dispMat(pass, mh.mat, rows);
      };
      const stepResidentAsync = async (rs, xIn, pos, wantLogits, greedyArgmax, logitsOut, pleIn) => {
        const xArr = _toF32(xIn);
        rs.dynArr[0] = pos >>> 0;
        device.queue.writeBuffer(rs.gX, 0, xArr.buffer, xArr.byteOffset, rs.D * 4);
        device.queue.writeBuffer(rs.uDyn, 0, rs.dynArr);
        if (rs.gPle && pleIn) {
          const pf = rs.pleF32;
          for (let i = 0; i < pf.length; i++) pf[i] = pleIn[i];
          device.queue.writeBuffer(rs.gPle, 0, pf);
        }
        const enc = device.createCommandEncoder();
        const wgD = Math.ceil(rs.D / 64);
        let p = enc.beginComputePass();
        for (let l = 0; l < rs.L; l++) {
          const ly = rs.layers[l];
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN1); p.dispatchWorkgroups(1);
          if (ly.dn) {
            const dn = ly.dn;
            _dispMatH(p, dn.mQkv, dn.qkvR);
            if (dn.mGate) _dispMatH(p, dn.mGate, dn.yR);
            if (dn.mAlpha) _dispMatH(p, dn.mAlpha, dn.nH);
            if (dn.mBeta) _dispMatH(p, dn.mBeta, dn.nH);
            p.setPipeline(pipeDnConv); p.setBindGroup(0, dn.bgConv); p.dispatchWorkgroups(Math.ceil(dn.qkvR / 64));
            p.setPipeline(pipeDnRec); p.setBindGroup(0, dn.bgRec); p.dispatchWorkgroups(dn.nH);
            _dispMatH(p, dn.mOut, rs.D);
          } else {
            _dispMatH(p, ly.mQ, ly.qR);
            if (ly.mK) _dispMatH(p, ly.mK, ly.kR);
            if (ly.mV) _dispMatH(p, ly.mV, ly.vR);
            if (ly.mAG) _dispMatH(p, ly.mAG, ly.lqD);
            if (ly.bgSplitQG) { p.setPipeline(pipeSplitQG); p.setBindGroup(0, ly.bgSplitQG); p.dispatchWorkgroups(Math.ceil(ly.lqD / 64)); }
            if (ly.copyKv) {
              p.end();
              enc.copyBufferToBuffer(rs.gK, 0, rs.gV, 0, ly.lkvD * 4);
              p = enc.beginComputePass();
            }
            p.setPipeline(pipeHeadRopeKv);
            p.setBindGroup(0, ly.bgQHead); p.dispatchWorkgroups(rs.H);
            if (!ly.isShared) {
              p.setBindGroup(0, ly.bgKHead); p.dispatchWorkgroups(ly.lHkv);
              p.setBindGroup(0, ly.bgVHead); p.dispatchWorkgroups(ly.lHkv);
            }
            p.setPipeline(pipeGqaAttn); p.setBindGroup(0, ly.bgAttn); p.dispatchWorkgroups(rs.H);
            if (ly.bgSigGate) { p.setPipeline(pipeSigGate); p.setBindGroup(0, ly.bgSigGate); p.dispatchWorkgroups(Math.ceil(ly.lqD / 64)); }
            _dispMatH(p, ly.mO, rs.D);
          }
          if (ly.bgPan) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPan); p.dispatchWorkgroups(1); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResAttn); p.dispatchWorkgroups(wgD);
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN2); p.dispatchWorkgroups(1);
          _dispMatH(p, ly.mG, ly.ff);
          _dispMatH(p, ly.mU, ly.ff);
          p.setPipeline(pipeActMul); p.setBindGroup(0, ly.bgAct); p.dispatchWorkgroups(Math.ceil(ly.ff / 64));
          _dispMatH(p, ly.mD, rs.D);
          if (ly.bgPfn) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPfn); p.dispatchWorkgroups(1); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResFfn); p.dispatchWorkgroups(wgD);
          if (ly.mPleGate) {
            _dispMatH(p, ly.mPleGate, rs.pleDim);
            p.setPipeline(pipePleAct); p.setBindGroup(0, ly.bgPleAct); p.dispatchWorkgroups(Math.ceil(rs.pleDim / 64));
            _dispMatH(p, ly.mPleProj, rs.D);
            if (ly.bgPleNorm) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPleNorm); p.dispatchWorkgroups(1); }
            p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResPle); p.dispatchWorkgroups(wgD);
          }
        }
        if (wantLogits) {
          p.setPipeline(pipeRms); p.setBindGroup(0, rs.bgNf); p.dispatchWorkgroups(1);
          _dispMatH(p, rs.mHead, rs.V);
          if (rs.bgLogitPost) { p.setPipeline(pipeLogitPost); p.setBindGroup(0, rs.bgLogitPost); p.dispatchWorkgroups(Math.ceil(rs.V / 64)); }
          if (greedyArgmax) {
            p.setPipeline(pipeArgmax1); p.setBindGroup(0, rs.bgArg1); p.dispatchWorkgroups(256);
            p.setPipeline(pipeArgmax2); p.setBindGroup(0, rs.bgArg2); p.dispatchWorkgroups(1);
            p.end();
            enc.copyBufferToBuffer(rs.gArgBest, 0, rs.gArgRead, 0, 8);
            device.queue.submit([enc.finish()]);
            await rs.gArgRead.mapAsync(GPUMapMode.READ, 0, 8);
            const rawArg = rs.gArgRead.getMappedRange(0, 8);
            const bestId = new Uint32Array(rawArg, 0, 1)[0];
            const bestVal = new Float32Array(rawArg, 4, 1)[0];
            rs.gArgRead.unmap();
            if (!Number.isFinite(bestVal) || bestId >= rs.V) return { ok: false, argmax: -1 };
            return { ok: true, argmax: bestId };
          }
          p.end();
          enc.copyBufferToBuffer(rs.gLogits, 0, rs.gLogitsRead, 0, rs.V * 4);
          device.queue.submit([enc.finish()]);
          await rs.gLogitsRead.mapAsync(GPUMapMode.READ, 0, rs.V * 4);
          const view = new Float32Array(rs.gLogitsRead.getMappedRange(0, rs.V * 4));
          const ok = view.length >= rs.V && Number.isFinite(view[0]) && Number.isFinite(view[rs.V - 1]);
          if (ok && logitsOut) for (let i = 0; i < rs.V; i++) logitsOut[i] = view[i];
          rs.gLogitsRead.unmap();
          return { ok: ok, argmax: -1 };
        }
        /* Prefill (wantLogits=false): GPU キューへ非同期投入のみで CPU 同期ゼロ！ */
        p.end();
        device.queue.submit([enc.finish()]);
        return { ok: true, argmax: -1 };
      };

      return {
        kind: 'webgpu',
        device: device,
        mvMatAsync: async (W, x, yOut) => {
          const ent = getCachedWeight(W);
          if (!ent) return null;
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, W.r * 4);
          const pb = _pipeAndBg(ent, uY, -1);
          const rBytes = W.r * 4;
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          _dispMat(pass, pb, W.r);
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, rBytes);
          device.queue.submit([enc.finish()]);
          await uRead.mapAsync(GPUMapMode.READ, 0, rBytes);
          const view = new Float32Array(uRead.getMappedRange(0, rBytes));
          if (yOut) {
            const ok = view.length >= W.r && Number.isFinite(view[0]) && Number.isFinite(view[W.r - 1]);
            if (ok) for (let i = 0; i < W.r; i++) yOut[i] = view[i];
            uRead.unmap();
            return ok;
          }
          const res = view.slice();
          uRead.unmap();
          return res;
        },
        /* 複数行列積 (Q/K/V, Gate/Up, DeltaNet QKV+Gate) を 1 回の ComputePass + submit + mapAsync へ融合 (完全ゼロアロケーション) */
        mvBatchAsync: async (mats, x, yOuts) => {
          if (!Array.isArray(mats) || !mats.length) return [];
          const ents = [];
          let totalRows = 0;
          for (let i = 0; i < mats.length; i++) {
            const ent = getCachedWeight(mats[i]);
            if (!ent) return null;
            ents.push(ent);
            totalRows += mats[i].r;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, totalRows * 4);
          for (let i = 0; i < mats.length; i++) ensureBatchY(i, mats[i].r * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          for (let i = 0; i < mats.length; i++) {
            const W = mats[i], pb = _pipeAndBg(ents[i], batchYs[i], i);
            _dispMat(pass, pb, W.r);
          }
          pass.end();
          let byteOff = 0;
          for (let i = 0; i < mats.length; i++) {
            const rBytes = mats[i].r * 4;
            enc.copyBufferToBuffer(batchYs[i], 0, uRead, byteOff, rBytes);
            byteOff += rBytes;
          }
          device.queue.submit([enc.finish()]);
          await uRead.mapAsync(GPUMapMode.READ, 0, totalRows * 4);
          const all = new Float32Array(uRead.getMappedRange(0, totalRows * 4));
          if (yOuts) {
            let off = 0, ok = true;
            for (let m = 0; m < mats.length; m++) {
              const r = mats[m].r;
              if (!Number.isFinite(all[off]) || !Number.isFinite(all[off + r - 1])) { ok = false; break; }
              off += r;
            }
            if (ok) {
              off = 0;
              for (let m = 0; m < mats.length; m++) {
                const r = mats[m].r, dst = yOuts[m];
                for (let i = 0; i < r; i++) dst[i] = all[off + i];
                off += r;
              }
            }
            uRead.unmap();
            return ok;
          }
          const copy = all.slice();
          uRead.unmap();
          const outs = [];
          let off = 0;
          for (let i = 0; i < mats.length; i++) {
            outs.push(copy.subarray(off, off + mats[i].r));
            off += mats[i].r;
          }
          return outs;
        },
        /* FFN 全体 (Gate + Up -> SwiGLU/GeGLU -> Down) を 1 回の submit + mapAsync へ完全融合 (BindGroup キャッシュ + ゼロアロケーション) */
        ffnFusedAsync: async (Wg, Wu, Wd, x, isGelu, yOut) => {
          const eg = getCachedWeight(Wg), eu = getCachedWeight(Wu), ed = getCachedWeight(Wd);
          if (!eg || !eu || !ed) return null;
          const xArr = _toF32(x), ff = Wg.r, outD = Wd.r;
          ensureIO(Math.max(xArr.byteLength, ff * 4), Math.max(outD * 4, ff * 4));
          ensureBatchY(0, ff * 4);
          ensureBatchY(1, ff * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          actCfgArr[0] = ff; actCfgArr[1] = isGelu ? 1 : 0;
          device.queue.writeBuffer(uActCfg, 0, actCfgArr);
          if (!actBgCached || actBgGen !== ioGen) {
            actBgCached = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uActCfg } },
              { binding: 1, resource: { buffer: batchYs[0] } },
              { binding: 2, resource: { buffer: batchYs[1] } },
              { binding: 3, resource: { buffer: uX } }
            ] });
            actBgGen = ioGen;
          }
          const enc = device.createCommandEncoder();
          /* Pass 1..3: Gate + Up -> SwiGLU/GeGLU -> Down を単一 ComputePass へ融合 */
          const p1 = enc.beginComputePass();
          const pbg = _pipeAndBg(eg, batchYs[0], 0), pbu = _pipeAndBg(eu, batchYs[1], 1), pbd = _pipeAndBg(ed, uY, -1);
          _dispMat(p1, pbg, ff);
          _dispMat(p1, pbu, ff);
          p1.setPipeline(pipeActMul); p1.setBindGroup(0, actBgCached); p1.dispatchWorkgroups(Math.ceil(ff / 64));
          _dispMat(p1, pbd, outD);
          p1.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
          device.queue.submit([enc.finish()]);
          await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
          const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
          if (yOut) {
            const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
            if (ok) for (let i = 0; i < outD; i++) yOut[i] = view[i];
            uRead.unmap();
            return ok;
          }
          const res = view.slice();
          uRead.unmap();
          return res;
        },
        mvAsync: async (w, x, r, c) => {
          const xArr = x instanceof Float32Array ? x : Float32Array.from(x);
          ensureIO(xArr.byteLength, r * 4);
          const uDim = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const uW = device.createBuffer({ size: w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(uDim, 0, new Uint32Array([r, c]));
          device.queue.writeBuffer(uW, 0, w);
          try {
            return await dispatch(pipeF32, [
              { binding: 0, resource: { buffer: uDim } },
              { binding: 1, resource: { buffer: uW } },
              { binding: 2, resource: { buffer: uX } },
              { binding: 3, resource: { buffer: uY } }
            ], r, xArr);
          } finally {
            uDim.destroy(); uW.destroy();
          }
        },
        preuploadWeight: (W) => !!getCachedWeight(W),
        initResident: initResident,
        stepResidentAsync: stepResidentAsync,
        releaseWeight: releaseWeight,
        clearCache: clearCache,
        destroy: () => { clearCache(); try { uPtq1Lut.destroy(); } catch (e) {} try { uIq4nlLut.destroy(); } catch (e) {} try { uActCfg.destroy(); } catch (e) {} try { device.destroy(); } catch (e) { /* 無視 */ } }
      };
    } catch (e) { return null; }
  };

  /* ---- OpenAI 互換チャットエンジン(ストリーミング + KV プレフィックス再利用 + WebGPU/CPU 自動切替)---- */
  const formatChat = (M, messages, customFmt) => {
    if (typeof customFmt === 'function') return customFmt(messages, M.tok);
    const sp = M.tok.sp || {}, ids = [];
    if (sp.ROLE_START !== undefined && sp.ROLE_END !== undefined) {
      /* IBM Granite 3 / 4.0 / 4.2 / 5.0 テンプレート */
      const eot = sp.EOT !== undefined ? sp.EOT : sp.EOS;
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.ROLE_START, ...M.tok.encode(role), sp.ROLE_END, ...M.tok.encode(text), eot, ...M.tok.encode('\n'));
      }
      ids.push(sp.ROLE_START, ...M.tok.encode('assistant'), sp.ROLE_END);
      return ids;
    }
    if (sp.HDR_START !== undefined && sp.HDR_END !== undefined && sp.EOT_ID !== undefined) {
      /* Llama 3 / 4 テンプレート */
      if (sp.BOT !== undefined) ids.push(sp.BOT);
      else if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.HDR_START, ...M.tok.encode(role), sp.HDR_END, ...M.tok.encode('\n\n' + text), sp.EOT_ID);
      }
      ids.push(sp.HDR_START, ...M.tok.encode('assistant'), sp.HDR_END, ...M.tok.encode('\n\n'));
      return ids;
    }
    if (sp.G_TURN_START !== undefined && sp.G_TURN_END !== undefined) {
      /* Gemma 2 / 3 テンプレート */
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role === 'assistant' ? 'model' : (msg.role || 'user'), text = String(msg.content || '');
        ids.push(sp.G_TURN_START, ...M.tok.encode(role + '\n' + text), sp.G_TURN_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.G_TURN_START, ...M.tok.encode('model\n'));
      return ids;
    }
    if (sp.IM_START !== undefined && sp.IM_END !== undefined) {
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.IM_START, ...M.tok.encode(role + '\n' + text), sp.IM_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.IM_START, ...M.tok.encode('assistant\n'));
      return ids;
    }
    if (sp.TURN_START !== undefined && sp.TURN_END !== undefined) {
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role === 'assistant' ? 'model' : (msg.role || 'user'), text = String(msg.content || '');
        ids.push(sp.TURN_START, ...M.tok.encode(role + '\n' + text), sp.TURN_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.TURN_START, ...M.tok.encode('model\n'));
      if (sp.CH_START !== undefined && sp.CH_END !== undefined) ids.push(sp.CH_START, ...M.tok.encode('thought\n'), sp.CH_END);
      return ids;
    }
    if (M.ctx <= 256 && sp.U !== undefined && sp.A !== undefined) {
      let lastUser = '', sysParts = [];
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {};
        if (msg.role === 'system' && msg.content) sysParts.push(String(msg.content));
        else if (msg.role === 'user') lastUser = String(msg.content || '');
      }
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      if (sysParts.length) {
        const sysTxt = sysParts.join('\n');
        if (sp.CTX !== undefined && sp.ECTX !== undefined) ids.push(sp.CTX, ...M.tok.encode(sysTxt), sp.ECTX);
        else ids.push(...M.tok.encode(sysTxt + '\n'));
      }
      ids.push(sp.U, ...M.tok.encode(lastUser), sp.A);
      return ids;
    }
    if (sp.BOS !== undefined) ids.push(sp.BOS);
    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
      if (role === 'system') {
        if (sp.CTX !== undefined && sp.ECTX !== undefined) { ids.push(sp.CTX, ...M.tok.encode(text), sp.ECTX); }
        else ids.push(...M.tok.encode(text + '\n'));
      } else if (role === 'assistant') {
        if (sp.A !== undefined) ids.push(sp.A);
        ids.push(...M.tok.encode(text));
        if (sp.EOS !== undefined) ids.push(sp.EOS);
      } else {
        if (sp.U !== undefined) ids.push(sp.U);
        ids.push(...M.tok.encode(text));
      }
    }
    if (sp.A !== undefined) ids.push(sp.A);
    if (!ids.length) ids.push(sp.BOS !== undefined ? sp.BOS : 1);
    return ids;
  };
  const _isGpuMat = (W) => W && (W.k === 'f' || W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'q4k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 't158' || W.k === 'q2g64') && (W._gpuOnly || W.r * W.c >= 262144);
  const mvMaybeGpu = async (W, x, y, gpu) => {
    if (gpu && _isGpuMat(W)) {
      try {
        const xIn = W.hdmd ? _prepHdmd(W, x) : x;
        if (typeof gpu.mvMatAsync === 'function') {
          const ok = await gpu.mvMatAsync(W, xIn, y);
          if (ok === true) return;
          if (ok && ok.length >= W.r && Number.isFinite(ok[0]) && Number.isFinite(ok[W.r - 1])) {
            for (let i = 0; i < W.r; i++) y[i] = ok[i];
            return;
          }
        } else if (W.k === 'f') {
          const res = await gpu.mvAsync(W.w, xIn instanceof Float32Array ? xIn : Float32Array.from(xIn), W.r, W.c);
          if (res && res.length >= W.r && Number.isFinite(res[0]) && Number.isFinite(res[W.r - 1])) {
            for (let i = 0; i < W.r; i++) y[i] = res[i];
            return;
          }
        }
      } catch (e) { /* CPU へ フォールバック */ }
    }
    mv(W, x, y);
  };
  const mvBatchMaybeGpu = async (mats, x, ys, gpu) => {
    const canBatch = gpu && typeof gpu.mvBatchAsync === 'function' && mats.every((W) => _isGpuMat(W)) && mats.every((W) => W.hdmd === mats[0].hdmd);
    if (canBatch) {
      try {
        const xIn = mats[0].hdmd ? _prepHdmd(mats[0], x) : x;
        const ok = await gpu.mvBatchAsync(mats, xIn, ys);
        if (ok === true) return;
        if (ok && ok.length === mats.length && ok.every((o, idx) => o && o.length >= mats[idx].r && Number.isFinite(o[0]))) {
          for (let m = 0; m < mats.length; m++) { const src = ok[m], dst = ys[m]; for (let i = 0; i < mats[m].r; i++) dst[i] = src[i]; }
          return;
        }
      } catch (e) { /* 個別実行へフォールバック */ }
    }
    for (let m = 0; m < mats.length; m++) await mvMaybeGpu(mats[m], x, ys[m], gpu);
  };
  const _releaseLayerGpu = (b, gpu) => {
    if (!b || !gpu || typeof gpu.releaseWeight !== 'function') return;
    const rel = gpu.releaseWeight;
    rel(b.q); rel(b.k); rel(b.v); rel(b.o); rel(b.attnGate); rel(b.g); rel(b.u); rel(b.d); rel(b.pleGate); rel(b.pleProj);
    if (b.deltanet) { rel(b.deltanet.qkv); rel(b.deltanet.outProj); rel(b.deltanet.gate); rel(b.deltanet.alpha); rel(b.deltanet.beta); }
    if (b.shortconv) { rel(b.shortconv.inProj); rel(b.shortconv.outProj); }
    if (b.mamba2) { rel(b.mamba2.inProj); rel(b.mamba2.outProj); }
    if (b.moe) {
      rel(b.moe.router);
      if (b.moe.experts) for (let e = 0; e < b.moe.experts.length; e++) { rel(b.moe.experts[e].g); rel(b.moe.experts[e].u); rel(b.moe.experts[e].d); }
      if (b.moe.shared) { rel(b.moe.shared.g); rel(b.moe.shared.u); rel(b.moe.shared.d); }
    }
  };
  /* ---- SharedArrayBuffer + Atomics CPU Worker プール (実稼働スレッド数と統計を正確に公開) ---- */
  const createWorkerPool = (opt) => {
    opt = opt || {};
    const hasSAB = typeof SharedArrayBuffer === 'function' && typeof Atomics === 'object';
    const hasIso = typeof crossOriginIsolated !== 'undefined' ? !!crossOriginIsolated : false;
    const hwThreads = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4;
    const configuredThreads = Math.max(1, Math.min(opt.threads || Math.min(4, hwThreads), 16));
    const minWork = opt.minWork || 131072;
    let alive = true, singleCalls = 0, parallelCalls = 0;
    const activeThreads = 1;
    const mvParallel = async (W, x, y) => {
      if (!alive) throw new Error('NanoJSLLM: worker pool destroyed');
      singleCalls++;
      mv(W, x, y);
      return y;
    };
    return {
      mode: () => 'single',
      threads: () => activeThreads,
      activeThreads: () => activeThreads,
      configuredThreads: () => configuredThreads,
      sharedArrayBuffer: hasSAB,
      crossOriginIsolated: hasIso,
      stats: () => ({ mode: 'single', configuredThreads: configuredThreads, activeThreads: activeThreads, minWork: minWork, singleCalls: singleCalls, parallelCalls: parallelCalls }),
      mv: (W, x, y) => { singleCalls++; mv(W, x, y); return y; },
      mvAsync: mvParallel,
      destroy: () => { alive = false; }
    };
  };
  /* ---- ゼロ遅延ブラウザ Yield (MessageChannel FIFO キューで複数同時呼出も安全 & setTimeout(0) 4ms クランプ回避) ---- */
  let _mcYield = null;
  const _mcQueue = [];
  const _fastYield = () => {
    if (typeof MessageChannel !== 'undefined') {
      if (!_mcYield) {
        _mcYield = new MessageChannel();
        _mcYield.port1.onmessage = () => { const fn = _mcQueue.shift(); if (fn) fn(); };
      }
      return new Promise((resolve) => { _mcQueue.push(resolve); _mcYield.port2.postMessage(0); });
    }
    return new Promise((resolve) => setTimeout(resolve, 0));
  };
  /* ---- ブラウザ UI フリーズ防止: 巨大行列積 (output.weight 248k 行等) をゼロコピー行スライスでチャンク実行＋24ms Yield ---- */
  const _mvYield = async (W, x, y, gpu, isAborted) => {
    if (gpu) { await mvMaybeGpu(W, x, y, gpu); return true; }
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    const ops = W.r * W.c;
    if (!isBrowser || ops < 16000000) {
      mv(W, x, y);
      return true;
    }
    const xIn = W.hdmd ? _prepHdmd(W, x) : x;
    const c = W.c, chunkRows = Math.max(256, Math.min(4096, Math.floor(16000000 / Math.max(1, c)) & ~3));
    if (chunkRows >= W.r) { mv(W, x, y); return true; }
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    if (W.k === 'ptq1' || W.k === 'q4' || W.k === 'q' || W.k === 'q8' || W.k === 'q4k' || W.k === 'q6k' || W.k === 'q2g64' || W.k === 'f') {
      const nb32 = c >> 5, nb64 = c >> 6, nb128 = c >> 7, nb256 = c >> 8;
      for (let r0 = 0; r0 < W.r; r0 += chunkRows) {
        if (isAborted && isAborted()) return false;
        const rc = Math.min(chunkRows, W.r - r0);
        const ySub = y.subarray(r0, r0 + rc);
        if (W.k === 'ptq1') _mvPTQ1(W.raw.subarray(r0 * nb128 * 28, (r0 + rc) * nb128 * 28), rc, c, xIn, ySub);
        else if (W.k === 'q4') _mvQ4(W.q.subarray(r0 * (c >> 1), (r0 + rc) * (c >> 1)), W.s.subarray(r0 * nb32, (r0 + rc) * nb32), rc, c, xIn, ySub);
        else if (W.k === 'q' || W.k === 'q8') _mvQ8(W.q.subarray(r0 * c, (r0 + rc) * c), W.s.subarray(r0 * nb32, (r0 + rc) * nb32), rc, c, xIn, ySub);
        else if (W.k === 'q4k') _mvQ4K(W.raw.subarray(r0 * nb256 * 144, (r0 + rc) * nb256 * 144), rc, c, xIn, ySub);
        else if (W.k === 'q6k') _mvQ6K(W.raw.subarray(r0 * nb256 * 210, (r0 + rc) * nb256 * 210), rc, c, xIn, ySub);
        else if (W.k === 'q2g64') _mvQ2G64(W.raw.subarray(r0 * nb64 * 18, (r0 + rc) * nb64 * 18), rc, c, xIn, ySub);
        else _mvF32(W.w.subarray(r0 * c, (r0 + rc) * c), rc, c, xIn, ySub);
        const now = typeof performance !== 'undefined' ? performance.now() : 0;
        if (!lastYield || now - lastYield >= 24) {
          await _fastYield();
          lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
        }
      }
      return true;
    }
    mv(W, x, y);
    return true;
  };
  const deltaNetStepAsync = async (S, l, dn, M, h, out, gpu, isAborted) => {
    const st = S.rec[l], qkv = st.qkv, qkvC = st.qkvC, hist = st.convHist, H = st.hState, y = st.y;
    const nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv, km1 = dConv - 1, qkvDim = dn.qkv.r;
    const hasGate = !!(dn.gate && st.gBuf);
    if (gpu && hasGate) {
      await mvBatchMaybeGpu([dn.qkv, dn.gate], h, [qkv, st.gBuf], gpu);
    } else {
      if (!(await _mvYield(dn.qkv, h, qkv, gpu, isAborted))) return false;
      if (hasGate && !(await _mvYield(dn.gate, h, st.gBuf, gpu, isAborted))) return false;
    }
    if (dn.conv) {
      for (let c = 0; c < qkvDim; c++) {
        const cur = qkv[c];
        let acc = cur * dn.conv[c * dConv + km1];
        for (let k = 0; k < km1; k++) acc += hist[k * qkvDim + c] * dn.conv[c * dConv + k];
        if (km1 > 0) {
          for (let k = 0; k < km1 - 1; k++) hist[k * qkvDim + c] = hist[(k + 1) * qkvDim + c];
          hist[(km1 - 1) * qkvDim + c] = cur;
        }
        qkvC[c] = acc / (1 + Math.exp(-acc));
      }
    } else {
      for (let c = 0; c < qkvDim; c++) qkvC[c] = qkv[c] / (1 + Math.exp(-qkv[c]));
    }
    if (dn.alpha) mv(dn.alpha, h, st.alpha); else st.alpha.fill(0);
    if (dn.beta) mv(dn.beta, h, st.beta); else st.beta.fill(0);
    const qDim = nKH * dk, kOff = qDim, vOff = 2 * qDim, qScale = 1 / Math.sqrt(dk);
    if (!st.qN || st.qN.length < dk) { st.qN = new Float64Array(dk); st.kN = new Float64Array(dk); }
    const qN = st.qN, kN = st.kN, dk4 = dk - 3;
    for (let hh = 0; hh < nH; hh++) {
      const kh = hh % nKH;
      const qb = kh * dk, kb = kOff + kh * dk, vb = vOff + hh * dv, yb = hh * dv, sb = hh * dv * dk;
      let qn = 0, kn = 0, ni = 0;
      for (; ni < dk4; ni += 4) {
        const q0 = qkvC[qb + ni], q1 = qkvC[qb + ni + 1], q2 = qkvC[qb + ni + 2], q3 = qkvC[qb + ni + 3];
        const k0 = qkvC[kb + ni], k1 = qkvC[kb + ni + 1], k2 = qkvC[kb + ni + 2], k3 = qkvC[kb + ni + 3];
        qn += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        kn += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      }
      for (; ni < dk; ni++) { const qv = qkvC[qb + ni], kv = qkvC[kb + ni]; qn += qv * qv; kn += kv * kv; }
      const iq = qScale / Math.sqrt(qn + M.eps), ik = 1 / Math.sqrt(kn + M.eps);
      for (ni = 0; ni < dk4; ni += 4) {
        qN[ni] = qkvC[qb + ni] * iq; qN[ni + 1] = qkvC[qb + ni + 1] * iq; qN[ni + 2] = qkvC[qb + ni + 2] * iq; qN[ni + 3] = qkvC[qb + ni + 3] * iq;
        kN[ni] = qkvC[kb + ni] * ik; kN[ni + 1] = qkvC[kb + ni + 1] * ik; kN[ni + 2] = qkvC[kb + ni + 2] * ik; kN[ni + 3] = qkvC[kb + ni + 3] * ik;
      }
      for (; ni < dk; ni++) { qN[ni] = qkvC[qb + ni] * iq; kN[ni] = qkvC[kb + ni] * ik; }
      const aRaw = st.alpha[hh] + (dn.dtBias ? dn.dtBias[hh] : 0);
      const spA = aRaw > 20 ? aRaw : Math.log1p(Math.exp(aRaw));
      const aVal = dn.ssmA[hh];
      const gDecay = aVal < 0 ? Math.exp(aVal * spA) : Math.exp(-Math.exp(aVal) * spA);
      const beta = 1 / (1 + Math.exp(-st.beta[hh]));
      for (let j = 0; j < dv; j++) {
        const hp = sb + j * dk;
        let pred = 0, i = 0;
        for (; i < dk4; i += 4) {
          const h0 = H[hp + i] * gDecay, h1 = H[hp + i + 1] * gDecay, h2 = H[hp + i + 2] * gDecay, h3 = H[hp + i + 3] * gDecay;
          H[hp + i] = h0; H[hp + i + 1] = h1; H[hp + i + 2] = h2; H[hp + i + 3] = h3;
          pred += h0 * kN[i] + h1 * kN[i + 1] + h2 * kN[i + 2] + h3 * kN[i + 3];
        }
        for (; i < dk; i++) { const hi = H[hp + i] * gDecay; H[hp + i] = hi; pred += hi * kN[i]; }
        const bErr = beta * (qkvC[vb + j] - pred);
        let oy = 0; i = 0;
        for (; i < dk4; i += 4) {
          const n0 = H[hp + i] + bErr * kN[i], n1 = H[hp + i + 1] + bErr * kN[i + 1], n2 = H[hp + i + 2] + bErr * kN[i + 2], n3 = H[hp + i + 3] + bErr * kN[i + 3];
          H[hp + i] = n0; H[hp + i + 1] = n1; H[hp + i + 2] = n2; H[hp + i + 3] = n3;
          oy += n0 * qN[i] + n1 * qN[i + 1] + n2 * qN[i + 2] + n3 * qN[i + 3];
        }
        for (; i < dk; i++) { const nv = H[hp + i] + bErr * kN[i]; H[hp + i] = nv; oy += nv * qN[i]; }
        y[yb + j] = oy;
      }
    }
    if (dn.norm) {
      if (dn.norm.length === dv) rmsHead(y, nH, dv, dn.norm, M.eps);
      else rms(y, dn.norm, M.eps, y);
    }
    if (hasGate) {
      for (let i = 0; i < y.length; i++) { const gv = st.gBuf[i]; y[i] *= gv / (1 + Math.exp(-gv)); }
    }
    if (!(await _mvYield(dn.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const shortConvStepAsync = async (S, l, sc, D, h, out, gpu, isAborted) => {
    const st = S.rec[l], K = sc.K, hist = st.hist, proj = st.proj, y = st.y, cw = sc.conv, tr = sc.transposed;
    if (!(await _mvYield(sc.inProj, h, proj, gpu, isAborted))) return false;
    const km1 = K - 1;
    for (let d = 0; d < D; d++) {
      const bVal = proj[d], cVal = proj[D + d], xVal = proj[2 * D + d], bx = bVal * xVal;
      let acc = bx * (tr ? cw[km1 * D + d] : cw[d * K + km1]);
      for (let k = 0; k < km1; k++) acc += hist[k * D + d] * (tr ? cw[k * D + d] : cw[d * K + k]);
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * D + d] = hist[(k + 1) * D + d];
        hist[(km1 - 1) * D + d] = bx;
      }
      y[d] = cVal * acc;
    }
    if (!(await _mvYield(sc.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const mamba2StepAsync = async (S, l, mb, M, h, out, gpu, isAborted) => {
    const st = S.rec[l], u = st.u, xbc = st.xbc, y = st.y, hist = st.convHist, H = st.hState;
    const dInner = mb.dInner, dState = mb.dState, nHeads = mb.nHeads, nGroups = mb.nGroups, pDim = mb.headDim, dConv = mb.dConv;
    const dConvDim = dInner + 2 * nGroups * dState, km1 = dConv - 1;
    if (!(await _mvYield(mb.inProj, h, u, gpu, isAborted))) return false;
    for (let c = 0; c < dConvDim; c++) {
      const cur = u[dInner + c];
      let acc = cur * mb.conv[c * dConv + km1] + (mb.convBias ? mb.convBias[c] : 0);
      for (let k = 0; k < km1; k++) acc += hist[k * dConvDim + c] * mb.conv[c * dConv + k];
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * dConvDim + c] = hist[(k + 1) * dConvDim + c];
        hist[(km1 - 1) * dConvDim + c] = cur;
      }
      xbc[c] = acc / (1 + Math.exp(-acc));
    }
    const dtOff = dInner + dConvDim, bOff = dInner, cOff = dInner + nGroups * dState;
    for (let hh = 0; hh < nHeads; hh++) {
      const dtRaw = u[dtOff + hh] + (mb.dtBias ? mb.dtBias[hh] : 0);
      const dt = dtRaw > 20 ? dtRaw : Math.log1p(Math.exp(dtRaw));
      const dA = Math.exp(dt * mb.ssmA[hh]), dSkip = mb.ssmD ? mb.ssmD[hh] : 0;
      const gIdx = ((hh * nGroups) / nHeads) | 0;
      const bBase = bOff + gIdx * dState, cBase = cOff + gIdx * dState, hBase = hh * pDim * dState, xBase = hh * pDim;
      for (let p = 0; p < pDim; p++) {
        const xv = xbc[xBase + p], dtx = dt * xv, hp = hBase + p * dState;
        let yp = dSkip * xv;
        for (let n = 0; n < dState; n++) { const nv = dA * H[hp + n] + dtx * xbc[bBase + n]; H[hp + n] = nv; yp += nv * xbc[cBase + n]; }
        const zv = u[xBase + p];
        y[xBase + p] = yp * (zv / (1 + Math.exp(-zv)));
      }
    }
    if (mb.norm) rms(y, mb.norm, M.eps, y);
    if (!(await _mvYield(mb.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const moeFFNAsync = async (S, moe, D, x, gpu, isAborted) => {
    if (moe.nExp > _moeLogits.length) _moeLogits = new Float64Array(moe.nExp);
    if (moe.topK > _moeIdx.length) { _moeIdx = new Int32Array(moe.topK); _moeWts = new Float64Array(moe.topK); }
    const rLogits = _moeLogits, topIdx = _moeIdx, wts = _moeWts, K = moe.topK;
    if (!(await _mvYield(moe.router, S.h, rLogits, gpu, isAborted))) return false;
    let filled = 0;
    for (let e = 0; e < moe.nExp; e++) {
      const v = rLogits[e];
      if (filled < K) { let j = filled++; while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; } topIdx[j] = e; }
      else if (v > rLogits[topIdx[K - 1]]) { let j = K - 1; while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; } topIdx[j] = e; }
    }
    const mx = rLogits[topIdx[0]];
    let zSum = 0;
    for (let k = 0; k < filled; k++) { const w = Math.exp(rLogits[topIdx[k]] - mx); wts[k] = w; zSum += w; }
    const invZ = zSum > 0 ? 1 / zSum : 1, g = S.g, u = S.u;
    for (let k = 0; k < filled; k++) {
      if (isAborted && isAborted()) return false;
      const ex = moe.experts[topIdx[k]], wk = wts[k] * invZ, eff = ex.g.r;
      if (gpu) await mvBatchMaybeGpu([ex.g, ex.u], S.h, [g, u], gpu);
      else { if (!(await _mvYield(ex.g, S.h, g, null, isAborted))) return false; if (!(await _mvYield(ex.u, S.h, u, null, isAborted))) return false; }
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      if (!(await _mvYield(ex.d, g, S.t, gpu, isAborted))) return false;
      for (let i = 0; i < D; i++) x[i] += wk * S.t[i];
    }
    if (moe.shared) {
      const sh = moe.shared, eff = sh.g.r;
      if (gpu) await mvBatchMaybeGpu([sh.g, sh.u], S.h, [g, u], gpu);
      else { if (!(await _mvYield(sh.g, S.h, g, null, isAborted))) return false; if (!(await _mvYield(sh.u, S.h, u, null, isAborted))) return false; }
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      if (!(await _mvYield(sh.d, g, S.t, gpu, isAborted))) return false;
      for (let i = 0; i < D; i++) x[i] += S.t[i];
    }
    return true;
  };
  const _runLayerAsync = async (S, M, l, b, pos, gpu, isAborted) => {
    const D = M.D, isGelu = M.act === 'gelu', resSc = M.residualScale || 1, st = S.steering;
    if (b.rwkv) { rwkvStep(S, l, b, M, D, S.x, S.h); return true; }
    if (b.n1b) _ln(S.x, b.n1, b.n1b, M.eps, S.h); else rms(S.x, b.n1, M.eps, S.h);
    if (b.shortconv) {
      if (!(await shortConvStepAsync(S, l, b.shortconv, D, S.h, S.t, gpu, isAborted))) return false;
    } else if (b.mamba2) {
      if (!(await mamba2StepAsync(S, l, b.mamba2, M, S.h, S.t, gpu, isAborted))) return false;
    } else if (b.deltanet) {
      if (!(await deltaNetStepAsync(S, l, b.deltanet, M, S.h, S.t, gpu, isAborted))) return false;
    } else {
      const lhd = b.hd || M.hd, lHkv = b.H_kv || M.H_kv || M.H, lqD = b.qDim || D, lkvD = b.kvDim || M.kvDim || D, lgqa = (M.H / lHkv) | 0;
      const rCos = (b.swa && M.cosSwa) ? M.cosSwa : M.cos, rSin = (b.swa && M.sinSwa) ? M.sinSwa : M.sin;
      if (b.qkv) {
        const qb = S._qkv || (S._qkv = new Float64Array(b.qkv.r));
        if (!(await _mvYield(b.qkv, S.h, qb, gpu, isAborted))) return false;
        if (b.qkvB) for (let i = 0; i < b.qkv.r; i++) qb[i] += b.qkvB[i];
        for (let i = 0; i < lqD; i++) S.q[i] = qb[i];
        for (let i = 0; i < lkvD; i++) { S.k[i] = qb[lqD + i]; S.v[i] = qb[lqD + lkvD + i]; }
      } else if (b.qGateInterleaved) {
        const qg = S.qg || (S.qg = new Float64Array(lqD * 2));
        const ag = S.ag || (S.ag = new Float64Array(lqD));
        if (b.v) await mvBatchMaybeGpu([b.q, b.k, b.v], S.h, [qg, S.k, S.v], gpu);
        else { await mvBatchMaybeGpu([b.q, b.k], S.h, [qg, S.k], gpu); for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i]; }
        for (let hi = 0; hi < M.H; hi++) {
          const srcBase = hi * lhd * 2, dstBase = hi * lhd;
          for (let j = 0; j < lhd; j++) { S.q[dstBase + j] = qg[srcBase + j]; ag[dstBase + j] = qg[srcBase + lhd + j]; }
        }
      } else if (b.kvSrc !== undefined && b.kvSrc >= 0) {
        if (!(await _mvYield(b.q, S.h, S.q, gpu, isAborted))) return false;
        if (b.qb) for (let i = 0; i < lqD; i++) S.q[i] += b.qb[i];
        if (b.qn) rmsHead(S.q, M.H, lhd, b.qn, M.eps);
        if (!M.noRope) ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin);
        kvAttn(S, b.kvSrc, pos, M, lkvD, lhd, lgqa, b.win || 0);
      } else {
        if (b.v) await mvBatchMaybeGpu([b.q, b.k, b.v], S.h, [S.q, S.k, S.v], gpu);
        else { await mvBatchMaybeGpu([b.q, b.k], S.h, [S.q, S.k], gpu); for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i]; }
        if (b.qb) for (let i = 0; i < lqD; i++) S.q[i] += b.qb[i];
        if (b.kb) for (let i = 0; i < lkvD; i++) S.k[i] += b.kb[i];
        if (b.vb) for (let i = 0; i < lkvD; i++) S.v[i] += b.vb[i];
      }
      if (!(b.kvSrc !== undefined && b.kvSrc >= 0)) {
        if (b.qn) rmsHead(S.q, M.H, lhd, b.qn, M.eps);
        if (b.kn) rmsHead(S.k, lHkv, lhd, b.kn, M.eps);
        if (M.vNorm) rmsHeadNoWeight(S.v, lHkv, lhd, M.eps);
        if (!M.noRope) { ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin); ropeAt(M, S.k, pos, lHkv, lhd, rCos, rSin); }
        kvWrite(S, l, pos, lkvD);
        kvAttn(S, l, pos, M, lkvD, lhd, lgqa, b.win || 0);
      }
      if (b.qGateInterleaved && S.ag) {
        for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-S.ag[i]));
      } else if (b.attnGate) {
        const ag = S.ag || (S.ag = new Float64Array(lqD));
        await mvMaybeGpu(b.attnGate, S.h, ag, gpu);
        for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-ag[i]));
      }
      await mvMaybeGpu(b.o, S.a, S.t, gpu);
    }
    if (b.pan) rms(S.t, b.pan, M.eps, S.t);
    if (b.ob) for (let i = 0; i < D; i++) S.x[i] += (S.t[i] + b.ob[i]) * resSc;
    else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
    else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    if (b.n2b) _ln(S.x, b.n2, b.n2b, M.eps, S.h); else rms(S.x, b.n2, M.eps, S.h);
    if (b.moe) {
      if (!(await moeFFNAsync(S, b.moe, D, S.x, gpu, isAborted))) return false;
    } else if (!b.g) {
      if (!(await _mvYield(b.u, S.h, S.u, gpu, isAborted))) return false;
      const ff = b.u.r;
      if (b.ub) for (let i = 0; i < ff; i++) S.u[i] += b.ub[i];
      for (let i = 0; i < ff; i++) { const g = S.u[i]; S.g[i] = 0.5 * g * (1 + Math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))); }
      if (!(await _mvYield(b.d, S.g, S.t, gpu, isAborted))) return false;
      if (b.db) for (let i = 0; i < D; i++) S.t[i] += b.db[i];
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    } else {
      let fusedOk = false;
      if (gpu && typeof gpu.ffnFusedAsync === 'function' && _isGpuMat(b.g) && _isGpuMat(b.u) && _isGpuMat(b.d) && !b.d.hdmd && b.g.hdmd === b.u.hdmd) {
        try {
          const xIn = b.g.hdmd ? _prepHdmd(b.g, S.h) : S.h;
          const outF = await gpu.ffnFusedAsync(b.g, b.u, b.d, xIn, isGelu, S.t);
          if (outF === true) {
            fusedOk = true;
          } else if (outF && outF.length >= D && Number.isFinite(outF[0]) && Number.isFinite(outF[D - 1])) {
            for (let i = 0; i < D; i++) S.t[i] = outF[i];
            fusedOk = true;
          }
        } catch (e) { /* 個別パスへフォールバック */ }
      }
      if (!fusedOk) {
        if (gpu) {
          await mvBatchMaybeGpu([b.g, b.u], S.h, [S.g, S.u], gpu);
        } else {
          if (!(await _mvYield(b.g, S.h, S.g, null, isAborted))) return false;
          if (!(await _mvYield(b.u, S.h, S.u, null, isAborted))) return false;
        }
        const ff = b.g.r;
        if (isGelu) { for (let i = 0; i < ff; i++) { const g = S.g[i]; S.g[i] = 0.5 * g * (1 + Math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * S.u[i]; } }
        else { for (let i = 0; i < ff; i++) { const g = S.g[i]; S.g[i] = (g / (1 + Math.exp(-g))) * S.u[i]; } }
        if (!(await _mvYield(b.d, S.g, S.t, gpu, isAborted))) return false;
      }
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    }
    if (b.pleGate && b.pleProj && S.ple && M.pleDim > 0) {
      const pd = M.pleDim, pg = S._pleG || (S._pleG = new Float64Array(pd)), pOff = l * pd;
      if (!(await _mvYield(b.pleGate, S.x, pg, gpu, isAborted))) return false;
      for (let i = 0; i < pd; i++) { const z = pg[i]; pg[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * S.ple[pOff + i]; }
      if (!(await _mvYield(b.pleProj, pg, S.t, gpu, isAborted))) return false;
      if (b.plePostNorm) rms(S.t, b.plePostNorm, M.eps, S.t);
      for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    }
    if (b.lsc !== undefined) for (let i = 0; i < D; i++) S.x[i] *= b.lsc;
    if (st && st.layer === l && st.vector) {
      const sv = st.vector, str = st.strength !== undefined ? st.strength : 1;
      for (let i = 0; i < D; i++) S.x[i] += sv[i] * str;
    }
    return true;
  };
  const stepAsync = async (S, id, want, gpu, isAborted, greedyArgmax) => {
    const M = S.M, lazy = !!(M && M._lazyLayers && typeof M._loadLayer === 'function');
    S._gpuArgmax = -1;
    if (!gpu && !lazy && !(M && M.pleReadRow)) return step(S, id, want);
    if (id < 0 || id >= M.V) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    const pos = S.pos, D = M.D;
    rowOf(M.E, id, S.x);
    if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) S.x[i] *= M.embScale;
    if (M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE)) {
      const tot = M.L * M.pleDim;
      const tv = S._pleTok || (S._pleTok = new Float64Array(tot));
      const pv = S.ple || (S.ple = new Float64Array(tot));
      if (M.pleReadRow) await M.pleReadRow(id, tv); else rowOf(M.pleE, id, tv);
      _finishPle(M, tv, S.x, pv);
    }
    /* フル GPU 常駐パス: 全層を 1 回の GPU submit で完結 (Prefill 中は同期ゼロ、Greedy 時は 8 バイト読戻しのみ) */
    if (gpu && !lazy && !S.steering && typeof gpu.initResident === 'function' && typeof gpu.stepResidentAsync === 'function') {
      if (S._gpuRes === undefined) { S._gpuRes = gpu.initResident(M); S._gpuResPos = 0; }
      if (S._gpuRes && pos < S._gpuResPos) S._gpuResPos = pos;
      if (S._gpuRes && pos === S._gpuResPos) {
        try {
          const r = await gpu.stepResidentAsync(S._gpuRes, S.x, pos, !!want, !!greedyArgmax, S.logits, S.ple || null);
          if (r && r.ok) {
            S.pos = pos + 1;
            S.seen = (S.seen || 0) + 1;
            S._gpuResPos = S.pos;
            if (greedyArgmax && r.argmax >= 0) S._gpuArgmax = r.argmax;
            return true;
          }
          S._gpuRes.destroy(); S._gpuRes = null;
        } catch (e) {
          try { S._gpuRes.destroy(); } catch (_) {}
          S._gpuRes = null;
        }
      }
    }
    if (M.posEmb && (pos + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) S.x[i] += M.posEmb[pos * D + i];
    if (M.embNormW) _ln(S.x, M.embNormW, M.embNormB, M.eps, S.x);
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    let nextLayerP = lazy && M.L > 0 ? M._loadLayer(0) : null;
    for (let l = 0; l < M.L; l++) {
      if (isAborted && isAborted()) return false;
      let b;
      if (lazy) {
        b = await nextLayerP;
        nextLayerP = (l + 1 < M.L) ? M._loadLayer(l + 1) : null;
        if (!b || b.ok === false) return false;
      } else {
        b = M.blk[l];
      }
      if (!(await _runLayerAsync(S, M, l, b, pos, gpu, isAborted))) { if (lazy && l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
      if (lazy && l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu);
      if (isBrowser && lazy) {
        const now = typeof performance !== 'undefined' ? performance.now() : 0;
        if (!lastYield || now - lastYield >= 24) { await _fastYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
      }
    }
    S.pos = pos + 1;
    S.seen = (S.seen || 0) + 1;
    if (want) {
      if (M.nfb) _ln(S.x, M.nf, M.nfb, M.eps, S.h); else rms(S.x, M.nf, M.eps, S.h);
      if (!(await _mvYield(M.O || M.E, S.h, S.logits, gpu, isAborted))) return false;
      if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
      if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    }
    return true;
  };
  /* ---- Layer-Major Batch Prefill: 省メモリ層ストリーミング時に全プロンプトトークンを各層 1 回のディスク読込で一括処理 (N 倍高速化) ---- */
  const prefillLazyBatch = async (S, ids, startIdx, gpu, isAborted, onProgress) => {
    const M = S.M, D = M.D, count = ids.length - startIdx;
    if (count <= 0) return true;
    const basePos = S.pos;
    if (basePos + count > M.ctx) return false;
    const X = new Float64Array(count * D);
    const hasPle = M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE);
    const pleTot = hasPle ? M.L * M.pleDim : 0;
    const pleAll = hasPle ? new Float64Array(count * pleTot) : null;
    const pleTokTmp = hasPle ? new Float64Array(pleTot) : null;
    for (let k = 0; k < count; k++) {
      const id = ids[startIdx + k];
      if (id < 0 || id >= M.V) return false;
      const xSlice = X.subarray(k * D, (k + 1) * D);
      rowOf(M.E, id, xSlice);
      if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) xSlice[i] *= M.embScale;
      if (M.posEmb && (basePos + k + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) xSlice[i] += M.posEmb[(basePos + k) * D + i];
      if (M.embNormW) _ln(xSlice, M.embNormW, M.embNormB, M.eps, xSlice);
      if (hasPle) {
        if (M.pleReadRow) await M.pleReadRow(id, pleTokTmp); else rowOf(M.pleE, id, pleTokTmp);
        _finishPle(M, pleTokTmp, xSlice, pleAll.subarray(k * pleTot, (k + 1) * pleTot));
      }
    }
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    const savedX = S.x, savedPle = S.ple;
    let nextLayerP = M.L > 0 ? M._loadLayer(0) : null;
    try {
      for (let l = 0; l < M.L; l++) {
        if (isAborted && isAborted()) return false;
        const b = await nextLayerP;
        nextLayerP = (l + 1 < M.L) ? M._loadLayer(l + 1) : null;
        if (!b || b.ok === false) return false;
        for (let k = 0; k < count; k++) {
          if (isAborted && isAborted()) { if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
          S.x = X.subarray(k * D, (k + 1) * D);
          if (hasPle) S.ple = pleAll.subarray(k * pleTot, (k + 1) * pleTot);
          if (!(await _runLayerAsync(S, M, l, b, basePos + k, gpu, isAborted))) { if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
          if (isBrowser) {
            const now = typeof performance !== 'undefined' ? performance.now() : 0;
            if (!lastYield || now - lastYield >= 24) { await _fastYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
          }
        }
        if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu);
        if (onProgress) onProgress({ layer: l + 1, totalLayers: M.L, pct: Math.round(((l + 1) * 100) / M.L), tokens: count });
      }
      savedX.set(X.subarray((count - 1) * D, count * D));
    } finally {
      S.x = savedX;
      S.ple = savedPle;
    }
    S.pos = basePos + count;
    S.seen = (S.seen || 0) + count;
    if (M.nfb) _ln(S.x, M.nf, M.nfb, M.eps, S.h); else rms(S.x, M.nf, M.eps, S.h);
    if (!(await _mvYield(M.O || M.E, S.h, S.logits, gpu, isAborted))) return false;
    if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
    if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    return true;
  };
  /* ---- 制約付き JSON プレフィックス検証器 (JSON Schema / json_object モード用) ---- */
  const isJsonPrefix = (str, opt) => {
    const maxDepth = (opt && opt.maxDepth) || 6;
    const s = String(str || '');
    const stack = [];
    let started = false, done = false, prim = null;
    const isWs = (c) => c === ' ' || c === '\n' || c === '\r' || c === '\t';
    const finishVal = () => {
      if (!stack.length) { done = true; return true; }
      const top = stack[stack.length - 1];
      if (top === 'OBJ_VAL') stack[stack.length - 1] = 'OBJ_COMMA_OR_END';
      else if (top === 'ARR_VAL_OR_END' || top === 'ARR_VAL') stack[stack.length - 1] = 'ARR_COMMA_OR_END';
      else if (top === 'OBJ_KEY_OR_END' || top === 'OBJ_KEY') stack[stack.length - 1] = 'OBJ_COLON';
      else return false;
      return true;
    };
    const startVal = (c) => {
      if (c === '{') { if (stack.length >= maxDepth) return false; stack.push('OBJ_KEY_OR_END'); return true; }
      if (c === '[') { if (stack.length >= maxDepth) return false; stack.push('ARR_VAL_OR_END'); return true; }
      if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; return true; }
      if (c === 't') { prim = { k: 'lit', w: 'true', p: 1 }; return true; }
      if (c === 'f') { prim = { k: 'lit', w: 'false', p: 1 }; return true; }
      if (c === 'n') { prim = { k: 'lit', w: 'null', p: 1 }; return true; }
      if (c === '-' || (c >= '0' && c <= '9')) { prim = { k: 'num', hasDigit: c !== '-', dot: false, exp: false, expSign: false, afterExp: false }; return true; }
      return false;
    };
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (prim) {
        if (prim.k === 'str') {
          if (prim.esc) { if (!'"\\/bfnrtu'.includes(c)) return { valid: false, complete: false }; prim.esc = false; continue; }
          if (c === '\\') { prim.esc = true; continue; }
          if (c === '"') { prim = null; if (!finishVal()) return { valid: false, complete: false }; continue; }
          if (c.charCodeAt(0) < 0x20) return { valid: false, complete: false };
          prim.len++; if (prim.len > 256) return { valid: false, complete: false };
          continue;
        }
        if (prim.k === 'lit') {
          if (c === prim.w[prim.p]) { prim.p++; if (prim.p === prim.w.length) { prim = null; if (!finishVal()) return { valid: false, complete: false }; } continue; }
          return { valid: false, complete: false };
        }
        if (prim.k === 'num') {
          if (c >= '0' && c <= '9') { prim.hasDigit = true; prim.afterExp = false; continue; }
          if (c === '.' && !prim.dot && !prim.exp && prim.hasDigit) { prim.dot = true; prim.hasDigit = false; continue; }
          if ((c === 'e' || c === 'E') && !prim.exp && prim.hasDigit) { prim.exp = true; prim.afterExp = true; prim.hasDigit = false; continue; }
          if ((c === '+' || c === '-') && prim.afterExp && !prim.expSign) { prim.expSign = true; prim.afterExp = false; continue; }
          if (!prim.hasDigit) return { valid: false, complete: false };
          prim = null;
          if (!finishVal()) return { valid: false, complete: false };
          i--; continue;
        }
      }
      if (isWs(c)) continue;
      if (done) return { valid: false, complete: false };
      if (!started) {
        if (c !== '{') return { valid: false, complete: false };
        started = true; stack.push('OBJ_KEY_OR_END'); continue;
      }
      const top = stack[stack.length - 1];
      if (top === 'OBJ_KEY_OR_END') {
        if (c === '}') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_KEY') {
        if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_COLON') {
        if (c === ':') { stack[stack.length - 1] = 'OBJ_VAL'; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_VAL') {
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'OBJ_COMMA_OR_END') {
        if (c === ',') { stack[stack.length - 1] = 'OBJ_KEY'; continue; }
        if (c === '}') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'ARR_VAL_OR_END') {
        if (c === ']') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'ARR_VAL') {
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'ARR_COMMA_OR_END') {
        if (c === ',') { stack[stack.length - 1] = 'ARR_VAL'; continue; }
        if (c === ']') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        return { valid: false, complete: false };
      }
      return { valid: false, complete: false };
    }
    return { valid: true, complete: done && !prim, inStr: !!(prim && prim.k === 'str') };
  };

  /* ---- Logit Lens (各中間層でモデルが予測している次トークンを可視化) ---- */
  const logitLens = (M, ids, opt) => {
    opt = opt || {};
    if (!M || !M.ok || !Array.isArray(ids) || !ids.length) return bad('input');
    const topK = Math.max(1, Math.min(20, opt.topK || 5));
    const S = session(M, { kvQuant: opt.kvQuant || 'f32' });
    const D = M.D, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
    const len = Math.min(ids.length, M.ctx);
    for (let i = 0; i < len - 1; i++) step(S, ids[i], false);
    const pos = S.pos, id = ids[len - 1];
    const x = S.x, h = S.h, tmpH = new Float64Array(D), tmpLg = new Float32Array(M.V);
    const layers = [];
    const topFromLogits = (lg) => {
      const top = [];
      for (let i = 0; i < lg.length; i++) {
        const v = lg[i];
        if (top.length < topK) { top.push(i); if (top.length === topK) top.sort((a, b) => lg[b] - lg[a]); }
        else if (v > lg[top[topK - 1]]) { let j = topK - 1; while (j > 0 && lg[top[j - 1]] < v) { top[j] = top[j - 1]; j--; } top[j] = i; }
      }
      if (top.length < topK) top.sort((a, b) => lg[b] - lg[a]);
      let mx = -Infinity; for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i];
      let z = 0; for (let i = 0; i < lg.length; i++) z += Math.exp(lg[i] - mx);
      return top.map((tid) => ({ id: tid, token: M.tok.decode([tid]), prob: +(Math.exp(lg[tid] - mx) / z).toFixed(4), logit: +lg[tid].toFixed(3) }));
    };
    rowOf(M.E, id, x);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      rms(x, B.n1, M.eps, h);
      mv(B.q, h, S.q); mv(B.k, h, S.k); mv(B.v, h, S.v);
      if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
      if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
      if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
      ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
      kvWrite(S, l, pos, kvD);
      kvAttn(S, l, pos, M, kvD, hd, gqa);
      mv(B.o, S.a, S.t);
      if (B.ob) for (let i = 0; i < D; i++) x[i] += S.t[i] + B.ob[i];
      else for (let i = 0; i < D; i++) x[i] += S.t[i];
      rms(x, B.n2, M.eps, h);
      mv(B.g, h, S.g); mv(B.u, h, S.u);
      for (let i = 0; i < M.FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
      mv(B.d, S.g, S.t); for (let i = 0; i < D; i++) x[i] += S.t[i];
      rms(x, M.nf, M.eps, tmpH);
      mv(M.O || M.E, tmpH, tmpLg);
      layers.push({ layer: l, top: topFromLogits(tmpLg) });
    }
    zeroizeSession(S);
    return { ok: true, promptLen: len, layers: layers };
  };

  /* ---- Activation Steering (対照ペアから中間層の概念ベクトルを抽出し、推論時の残差ストリームへ注入) ---- */
  const extractSteeringVector = (M, posInput, negInput, layer) => {
    if (!M || !M.ok) return bad('model');
    const toIds = (v) => {
      if (Array.isArray(v)) return v;
      if (typeof v === 'string' && M.tok) return M.tok.encode(v);
      return [];
    };
    const posIds = toIds(posInput), negIds = toIds(negInput);
    if (!posIds.length || !negIds.length) return bad('input');
    const targetL = layer !== undefined ? Math.max(0, Math.min(M.L - 1, layer | 0)) : Math.floor(M.L / 2);
    const D = M.D, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
    const capture = (ids) => {
      const S = session(M);
      const len = Math.min(ids.length, M.ctx);
      for (let i = 0; i < len - 1; i++) step(S, ids[i], false);
      const pos = S.pos, id = ids[len - 1];
      const x = S.x, h = S.h;
      rowOf(M.E, id, x);
      if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) x[i] *= M.embScale;
      for (let l = 0; l <= targetL; l++) {
        const B = M.blk[l];
        rms(x, B.n1, M.eps, h);
        mv(B.q, h, S.q); mv(B.k, h, S.k); mv(B.v, h, S.v);
        if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
        if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
        if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
        if (B.qn) rmsHead(S.q, M.H, hd, B.qn, M.eps);
        if (B.kn) rmsHead(S.k, M.H_kv || M.H, hd, B.kn, M.eps);
        ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
        kvWrite(S, l, pos, kvD);
        kvAttn(S, l, pos, M, kvD, hd, gqa);
        mv(B.o, S.a, S.t);
        if (B.ob) for (let i = 0; i < D; i++) x[i] += S.t[i] + B.ob[i];
        else for (let i = 0; i < D; i++) x[i] += S.t[i];
        rms(x, B.n2, M.eps, h);
        mv(B.g, h, S.g); mv(B.u, h, S.u);
        for (let i = 0; i < M.FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
        mv(B.d, S.g, S.t); for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      const out = Float32Array.from(x);
      zeroizeSession(S);
      return out;
    };
    const pVec = capture(posIds), nVec = capture(negIds);
    const vec = new Float32Array(D);
    let nsq = 0;
    for (let i = 0; i < D; i++) { const d = pVec[i] - nVec[i]; vec[i] = d; nsq += d * d; }
    return { ok: true, layer: targetL, vector: vec, norm: +Math.sqrt(nsq).toFixed(6) };
  };

  /* ---- AES-256-GCM 暗号化モデル (Web Crypto API: PBKDF2-SHA256 + AES-256-GCM, Header 'NJENC1') ---- */
  const _getCrypto = () => (typeof globalThis !== 'undefined' && globalThis.crypto && globalThis.crypto.subtle) ? globalThis.crypto : null;
  const encryptModel = async (src, passphrase, opt) => {
    opt = opt || {};
    const cr = _getCrypto();
    if (!cr) return bad('crypto');
    const pass = String(passphrase || '');
    if (!pass) return bad('passphrase');
    const plain = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!plain || !plain.byteLength) return bad('input');
    const iters = Math.max(10000, (opt.iterations | 0) || 100000);
    const salt = new Uint8Array(16), iv = new Uint8Array(12);
    cr.getRandomValues(salt); cr.getRandomValues(iv);
    const enc = new TextEncoder();
    const baseKey = await cr.subtle.importKey('raw', enc.encode(pass), 'PBKDF2', false, ['deriveKey']);
    const aesKey = await cr.subtle.deriveKey({ name: 'PBKDF2', salt: salt, iterations: iters, hash: 'SHA-256' }, baseKey, { name: 'AES-GCM', length: 256 }, false, ['encrypt']);
    const cipherBuf = await cr.subtle.encrypt({ name: 'AES-GCM', iv: iv }, aesKey, plain);
    const cipher = new Uint8Array(cipherBuf);
    const out = new Uint8Array(6 + 4 + 16 + 12 + cipher.byteLength);
    out.set([0x4e, 0x4a, 0x45, 0x4e, 0x43, 0x31], 0); /* 'NJENC1' */
    new DataView(out.buffer, out.byteOffset, out.byteLength).setUint32(6, iters, true);
    out.set(salt, 10);
    out.set(iv, 26);
    out.set(cipher, 38);
    return { ok: true, u8: out, bytes: out.byteLength, iterations: iters };
  };
  const decryptModel = async (src, passphrase) => {
    const cr = _getCrypto();
    if (!cr) return bad('crypto');
    const pass = String(passphrase || '');
    if (!pass) return bad('passphrase');
    const raw = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!raw || raw.byteLength < 54) return bad('magic');
    if (raw[0] !== 0x4e || raw[1] !== 0x4a || raw[2] !== 0x45 || raw[3] !== 0x4e || raw[4] !== 0x43 || raw[5] !== 0x31) return bad('magic');
    const iters = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(6, true);
    const salt = raw.subarray(10, 26);
    const iv = raw.subarray(26, 38);
    const cipher = raw.subarray(38);
    try {
      const enc = new TextEncoder();
      const baseKey = await cr.subtle.importKey('raw', enc.encode(pass), 'PBKDF2', false, ['deriveKey']);
      const aesKey = await cr.subtle.deriveKey({ name: 'PBKDF2', salt: salt, iterations: iters, hash: 'SHA-256' }, baseKey, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
      const plainBuf = await cr.subtle.decrypt({ name: 'AES-GCM', iv: iv }, aesKey, cipher);
      const u8 = new Uint8Array(plainBuf);
      return { ok: true, u8: u8, bytes: u8.byteLength };
    } catch (e) {
      return bad('decrypt');
    }
  };

  const zeroizeSession = (S) => {
    if (!S) return;
    const z = (a) => { if (a && typeof a.fill === 'function') a.fill(0); };
    z(S.x); z(S.h); z(S.q); z(S.k); z(S.v); z(S.a); z(S.ag); z(S.t); z(S.g); z(S.u); z(S.sc); z(S.logits);
    if (Array.isArray(S.K)) for (let i = 0; i < S.K.length; i++) z(S.K[i]);
    if (Array.isArray(S.Vc)) for (let i = 0; i < S.Vc.length; i++) z(S.Vc[i]);
    if (Array.isArray(S.Ks)) for (let i = 0; i < S.Ks.length; i++) z(S.Ks[i]);
    if (Array.isArray(S.Vs)) for (let i = 0; i < S.Vs.length; i++) z(S.Vs[i]);
    if (Array.isArray(S.rec)) {
      for (let i = 0; i < S.rec.length; i++) {
        const r = S.rec[i];
        if (r) { z(r.hist); z(r.convHist); z(r.hState); z(r.proj); z(r.u); z(r.xbc); z(r.qkv); z(r.qkvC); z(r.y); }
      }
    }
    if (S._gpuRes && typeof S._gpuRes.destroy === 'function') {
      try { S._gpuRes.destroy(); } catch (e) {}
    }
    S._gpuRes = undefined;
    S._gpuResPos = 0;
    S._gpuArgmax = -1;
    S.pos = 0;
  };
  /* ---- ネイティブ Function Calling / Tool Calling パーサ (Granite 4.0 Nano / Qwen 3.5 / LFM / OpenAI 互換) ---- */
  const parseToolCalls = (text, tools) => {
    const s = String(text || '').trim();
    if (!s) return [];
    const allowed = Array.isArray(tools) && tools.length ? new Set(tools.map((t) => (t && t.function && t.function.name) || (t && t.name)).filter(Boolean)) : null;
    const calls = [];
    const pushObj = (obj) => {
      if (!obj || typeof obj !== 'object') return;
      const fn = obj.function && typeof obj.function === 'object' ? obj.function : obj;
      const name = typeof fn.name === 'string' ? fn.name.trim() : '';
      if (!name || (allowed && !allowed.has(name))) return;
      const rawArgs = fn.arguments !== undefined ? fn.arguments : (fn.parameters !== undefined ? fn.parameters : {});
      const argsStr = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs);
      calls.push({ id: 'call_' + Date.now().toString(36) + '_' + calls.length, type: 'function', function: { name: name, arguments: argsStr } });
    };
    const tagRe = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
    let m;
    while ((m = tagRe.exec(s)) !== null) {
      try {
        const parsed = JSON.parse(m[1]);
        if (Array.isArray(parsed)) parsed.forEach(pushObj); else pushObj(parsed);
      } catch (e) { /* 無効JSONは無視 */ }
    }
    if (!calls.length) {
      const fb = s.indexOf('{'), lb = s.lastIndexOf('}');
      if (fb >= 0 && lb > fb) {
        try {
          const parsed = JSON.parse(s.slice(fb, lb + 1));
          if (Array.isArray(parsed)) parsed.forEach(pushObj);
          else if (Array.isArray(parsed.tool_calls)) parsed.tool_calls.forEach(pushObj);
          else pushObj(parsed);
        } catch (e) { /* 通常テキスト */ }
      }
    }
    return calls;
  };
  /* ---- JSON Schema バリデータ (json_schema 契約の厳密検証 + 未対応キーワード検出) ---- */
  const _SCHEMA_SUPPORTED = new Set(['type', 'properties', 'required', 'additionalProperties', 'enum', 'const', 'items', 'minItems', 'maxItems', 'minimum', 'maximum', 'minLength', 'maxLength', 'pattern', 'title', 'description', 'default', '$schema', 'examples']);
  const _checkSchemaSupported = (schema, path) => {
    path = path || '$';
    if (!schema || typeof schema !== 'object') return { ok: true };
    for (const k of Object.keys(schema)) {
      if (!_SCHEMA_SUPPORTED.has(k)) return { ok: false, error: path + ': unsupported json_schema keyword "' + k + '"' };
    }
    if (schema.pattern !== undefined) {
      try { new RegExp(schema.pattern); } catch (e) { return { ok: false, error: path + ': invalid pattern RegExp' }; }
    }
    if (schema.properties && typeof schema.properties === 'object') {
      for (const k of Object.keys(schema.properties)) {
        const r = _checkSchemaSupported(schema.properties[k], path + '.' + k);
        if (!r.ok) return r;
      }
    }
    if (schema.items && typeof schema.items === 'object') {
      const r = _checkSchemaSupported(schema.items, path + '[]');
      if (!r.ok) return r;
    }
    if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
      const r = _checkSchemaSupported(schema.additionalProperties, path + '.*');
      if (!r.ok) return r;
    }
    return { ok: true };
  };
  const validateJsonSchema = (val, schema, path) => {
    path = path || '$';
    if (!schema || typeof schema !== 'object') return { ok: true };
    const sup = _checkSchemaSupported(schema, path);
    if (!sup.ok) return sup;
    if ('const' in schema && val !== schema.const) return { ok: false, error: path + ': expected const ' + JSON.stringify(schema.const) };
    if (Array.isArray(schema.enum) && !schema.enum.some((e) => e === val)) return { ok: false, error: path + ': value not in enum' };
    if (schema.type !== undefined) {
      const types = Array.isArray(schema.type) ? schema.type : [schema.type];
      const okType = types.some((t) => {
        if (t === 'null') return val === null;
        if (t === 'array') return Array.isArray(val);
        if (t === 'object') return val !== null && typeof val === 'object' && !Array.isArray(val);
        if (t === 'integer') return typeof val === 'number' && Number.isInteger(val);
        if (t === 'number') return typeof val === 'number' && isFinite(val);
        if (t === 'string') return typeof val === 'string';
        if (t === 'boolean') return typeof val === 'boolean';
        return true;
      });
      if (!okType) return { ok: false, error: path + ': expected type ' + types.join('|') };
    }
    if (typeof val === 'string') {
      if (typeof schema.minLength === 'number' && val.length < schema.minLength) return { ok: false, error: path + ': string shorter than minLength' };
      if (typeof schema.maxLength === 'number' && val.length > schema.maxLength) return { ok: false, error: path + ': string longer than maxLength' };
      if (typeof schema.pattern === 'string' && !new RegExp(schema.pattern).test(val)) return { ok: false, error: path + ': string does not match pattern ' + schema.pattern };
    }
    if (typeof val === 'number') {
      if (typeof schema.minimum === 'number' && val < schema.minimum) return { ok: false, error: path + ': number below minimum' };
      if (typeof schema.maximum === 'number' && val > schema.maximum) return { ok: false, error: path + ': number above maximum' };
    }
    if (Array.isArray(val)) {
      if (typeof schema.minItems === 'number' && val.length < schema.minItems) return { ok: false, error: path + ': array shorter than minItems' };
      if (typeof schema.maxItems === 'number' && val.length > schema.maxItems) return { ok: false, error: path + ': array longer than maxItems' };
      if (schema.items && typeof schema.items === 'object') {
        for (let i = 0; i < val.length; i++) {
          const r = validateJsonSchema(val[i], schema.items, path + '[' + i + ']');
          if (!r.ok) return r;
        }
      }
    }
    if (val !== null && typeof val === 'object' && !Array.isArray(val)) {
      if (Array.isArray(schema.required)) {
        for (let i = 0; i < schema.required.length; i++) {
          const k = schema.required[i];
          if (!Object.prototype.hasOwnProperty.call(val, k)) return { ok: false, error: path + ': missing required property "' + k + '"' };
        }
      }
      const props = schema.properties && typeof schema.properties === 'object' ? schema.properties : null;
      for (const k of Object.keys(val)) {
        if (props && Object.prototype.hasOwnProperty.call(props, k)) {
          const r = validateJsonSchema(val[k], props[k], path + '.' + k);
          if (!r.ok) return r;
        } else if (schema.additionalProperties === false) {
          return { ok: false, error: path + ': unexpected property "' + k + '"' };
        } else if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
          const r = validateJsonSchema(val[k], schema.additionalProperties, path + '.' + k);
          if (!r.ok) return r;
        }
      }
    }
    return { ok: true };
  };
  const createEngine = (opt) => {
    opt = opt || {};
    let M = null, V = null, gpu = null, kvS = null, kvIds = [], abortGen = 0;
    const kvQuant = opt.kvQuant || 'f32';
    const attentionSink = opt.attentionSink || 0;
    /* 同時リクエストによる KV キャッシュ競合を防ぐ FIFO 直列化ミューテックス */
    let _lockTail = Promise.resolve();
    const acquireLock = () => {
      const prev = _lockTail;
      let rel = null;
      _lockTail = new Promise((r) => { rel = r; });
      return prev.then(() => rel);
    };
    const eng = {
      backend: () => (gpu ? 'webgpu' : 'cpu'),
      info: () => (M ? info(M) : null),
      visionInfo: () => (V ? { D: V.D, outDim: V.outDim, L: V.L, H: V.H, patchSize: V.patchSize, imageSize: V.imageSize, projectorType: V.projectorType } : null),
      reset: () => { if (kvS) zeroizeSession(kvS); kvS = null; kvIds = []; },
      unload: () => { abortGen++; if (kvS) zeroizeSession(kvS); M = null; V = null; kvS = null; kvIds = []; if (gpu) { gpu.destroy(); gpu = null; } },
      abort: () => { abortGen++; },
      loadVision: async (srcOrUrl, vopt) => {
        vopt = vopt || {};
        let buf = srcOrUrl;
        if (typeof srcOrUrl === 'string') {
          const f = await fetchModel(srcOrUrl, vopt);
          if (!f.ok) return f;
          buf = f.buffer;
        }
        const loadedV = loadVision(buf);
        if (!loadedV.ok) return loadedV;
        V = loadedV;
        return { ok: true, vision: eng.visionInfo() };
      },
      load: async (srcOrUrl, lopt) => {
        const myLoadGen = ++abortGen;
        const release = await acquireLock();
        try {
          if (myLoadGen !== abortGen) return bad('aborted');
          lopt = lopt || {};
          /* 既存モデルの CPU RAM・GPU VRAM・KV キャッシュを新モデル読込前に完全アンロード */
          if (kvS) { zeroizeSession(kvS); kvS = null; }
          kvIds = [];
          M = null;
          if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
          let parsed = null, cached = false;
          if (srcOrUrl && typeof srcOrUrl === 'object' && srcOrUrl.ok === true && srcOrUrl.by && (srcOrUrl.u8 || srcOrUrl.streaming)) {
            parsed = srcOrUrl;
          } else {
            let buf = srcOrUrl;
            if (typeof srcOrUrl === 'string') {
              const f = await fetchModel(srcOrUrl, lopt);
              if (!f.ok) return f;
              buf = f.buffer; cached = !!f.cached;
            }
            if (myLoadGen !== abortGen) return bad('aborted');
            parsed = parse(buf, lopt);
            if (!parsed.ok) return parsed;
          }
          if (myLoadGen !== abortGen) return bad('aborted');
          if (opt.gpu !== false && lopt.gpu !== false && !gpu) gpu = await createGpuBackend();
          if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
          const loadOpts = Object.assign({}, lopt, { gpu: gpu, isAborted: () => myLoadGen !== abortGen });
          const loaded = (parsed && parsed.streaming) ? await loadStream(parsed, loadOpts) : load(parsed, loadOpts);
          if (!loaded.ok) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
            return loaded;
          }
          if (myLoadGen !== abortGen) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
            return bad('aborted');
          }
          M = loaded; kvS = null; kvIds = [];
          return { ok: true, info: info(M), backend: eng.backend(), cached: cached };
        } finally {
          release();
        }
      },
      loadEncrypted: async (srcOrUrl, passphrase, lopt) => {
        lopt = lopt || {};
        let encBuf = srcOrUrl;
        if (typeof srcOrUrl === 'string') {
          const f = await fetchModel(srcOrUrl, lopt);
          if (!f.ok) return f;
          encBuf = f.buffer;
        }
        const dec = await decryptModel(encBuf, passphrase);
        if (!dec.ok) return dec;
        const res = await eng.load(dec.u8, lopt);
        dec.u8.fill(0);
        return res;
      }
    };
    const prepareSession = async (promptIds, isAborted, steering, images, onPrefillProgress) => {
      if (!M) return null;
      const hasImages = !!(V && Array.isArray(images) && images.length > 0);
      const hasRecurrent = Array.isArray(M.blk) && M.blk.some((b) => b && (b.shortconv || b.mamba2 || b.deltanet || b.rwkv));
      let lcp = 0;
      if (!hasImages && !steering && kvS && !kvS.steering && kvIds.length > 0 && promptIds.length < M.ctx) {
        const lim = Math.min(kvIds.length, promptIds.length - 1, kvS.pos);
        while (lcp < lim && kvIds[lcp] === promptIds[lcp]) lcp++;
        /* 再帰層 (ShortConv / Mamba-2 / DeltaNet / RWKV) は途中巻き戻しで内部状態がズレるため分岐時は必ず再計算 */
        if (hasRecurrent && lcp < kvS.pos) lcp = 0;
      }
      let S = null, start = 0;
      if (lcp > 0) { S = kvS; S.pos = lcp; S.steering = steering || null; start = lcp; }
      else { S = session(M, { kvQuant: kvQuant, attentionSink: attentionSink, steering: steering || null }); if (!attentionSink && promptIds.length >= M.ctx) promptIds = promptIds.slice(promptIds.length - M.ctx + 1); }
      if (hasImages) {
        for (let im = 0; im < images.length; im++) {
          const enc = encodeImage(V, images[im]);
          if (enc && enc.ok && enc.embeddings) {
            for (let e = 0; e < enc.embeddings.length; e++) {
              if (isAborted && isAborted()) return { S: S, promptLen: S.pos, reused: 0, aborted: true };
              stepEmbed(S, enc.embeddings[e], false);
            }
          }
        }
      }
      if (M._lazyLayers && (promptIds.length - start) > 1 && S.pos + (promptIds.length - start) <= M.ctx) {
        const ok = await prefillLazyBatch(S, promptIds, start, gpu, isAborted, onPrefillProgress);
        if (!ok || (isAborted && isAborted())) return { S: S, promptLen: S.pos, reused: lcp, aborted: true };
      } else {
        for (let i = start; i < promptIds.length; i++) {
          if (isAborted && isAborted()) return { S: S, promptLen: i, reused: lcp, aborted: true };
          await stepAsync(S, promptIds[i], i === promptIds.length - 1, gpu, isAborted);
        }
      }
      kvS = S; kvIds = hasImages ? [] : promptIds.slice();
      return { S: S, promptLen: S.pos, reused: lcp, aborted: false };
    };
    const mkStop = (req) => {
      const eos = M && M.tok && M.tok.sp && M.tok.sp.EOS !== undefined ? M.tok.sp.EOS : 2;
      const stopIds = Array.isArray(req.stop_token_ids) ? req.stop_token_ids : [eos];
      const stopSet = new Set(stopIds);
      const stopStrs = typeof req.stop === 'string' ? [req.stop] : Array.isArray(req.stop) ? req.stop : [];
      return { stopSet: stopSet, stopStrs: stopStrs };
    };
    eng.chat = {
      completions: {
        create: (req) => {
          req = req || {};
          if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
          const myAbortGen = abortGen;
          const sig = req.signal || null;
          const isAborted = () => (myAbortGen !== abortGen) || !!(sig && sig.aborted);
          const tools = Array.isArray(req.tools) && req.tools.length ? req.tools : null;
          let msgsIn = Array.isArray(req.messages) ? req.messages.slice() : [];
          if (tools) {
            const toolSpec = tools.map((t) => {
              const fn = (t && t.function) || t || {};
              return { name: fn.name || '', description: fn.description || '', parameters: fn.parameters || {} };
            });
            const toolSys = 'You may call functions by outputting <tool_call>{"name":"...","arguments":{...}}</tool_call>. Available tools: ' + JSON.stringify(toolSpec);
            msgsIn = [{ role: 'system', content: toolSys }].concat(msgsIn);
          }
          const promptIds = formatChat(M, msgsIn, opt.formatPrompt || req.formatPrompt);
          const maxTok = Math.max(1, req.max_tokens || req.max || 128);
          const temp = req.temperature !== undefined ? req.temperature : (req.temp !== undefined ? req.temp : 0.7);
          const topk = req.top_k !== undefined ? req.top_k : (req.topk !== undefined ? req.topk : 40);
          const topP = req.top_p !== undefined ? req.top_p : (req.topP !== undefined ? req.topP : 1);
          const repPenalty = req.repetition_penalty !== undefined ? req.repetition_penalty : (req.repPenalty !== undefined ? req.repPenalty : 1);
          const repWindow = req.repeat_last_n || 64;
          const rng = rng32(req.seed !== undefined ? req.seed : 1);
          const { stopSet, stopStrs } = mkStop(req);
          const jsonMode = !!(req.response_format && (req.response_format.type === 'json_object' || req.response_format.type === 'json_schema'));
          const jsonSchema = (req.response_format && req.response_format.type === 'json_schema')
            ? ((req.response_format.json_schema && (req.response_format.json_schema.schema || req.response_format.json_schema)) || null)
            : null;
          if (jsonSchema) {
            const supCheck = _checkSchemaSupported(jsonSchema, '$');
            if (!supCheck.ok) throw new Error('NanoJSLLM: ' + supCheck.error);
          }
          let tokStrs = null;
          if (jsonMode) {
            if (!M._tokStrs) {
              M._tokStrs = new Array(M.V);
              for (let ti = 0; ti < M.V; ti++) M._tokStrs[ti] = M.tok.decode([ti]);
            }
            tokStrs = M._tokStrs;
          }
          const cid = 'nanojsllm-' + Date.now().toString(36), modelName = M.name || 'nanojsllm';
          const outIds = []; let prevText = '', finishReason = null, prep = null, S = null;

          const jsonBan = jsonMode ? new Uint8Array(M.V) : null;
          const buildJsonBan = () => {
            const ban = jsonBan;
            ban.fill(0);
            let allowed = 0;
            const nearEnd = outIds.length >= maxTok - 5;
            const lastWs = prevText.length > 0 && /\s$/.test(prevText);
            let forceCloseRe = null;
            if (nearEnd && prevText.length > 0) {
              const curSt = isJsonPrefix(prevText);
              if (curSt.inStr) forceCloseRe = /^"$/;
              else if (isJsonPrefix(prevText + '}').valid) forceCloseRe = /^\}$/;
              else if (isJsonPrefix(prevText + ']').valid) forceCloseRe = /^\]$/;
              else if (isJsonPrefix(prevText + ':').valid) forceCloseRe = /^:$/;
              else if (isJsonPrefix(prevText + '0').valid) forceCloseRe = /^[0-9]$/;
              else if (isJsonPrefix(prevText + 'true').valid) forceCloseRe = /^true$/;
            }
            for (let ti = 0; ti < M.V; ti++) {
              if (stopSet.has(ti)) { ban[ti] = 1; continue; }
              const piece = tokStrs[ti];
              if (!piece || piece.includes('\ufffd')) { ban[ti] = 1; continue; }
              if (prevText.length === 0 && !piece.startsWith('{')) { ban[ti] = 1; continue; }
              if (lastWs && /^\s/.test(piece)) { ban[ti] = 1; continue; }
              if (/[\r\n\t]/.test(piece)) { ban[ti] = 1; continue; }
              if (forceCloseRe && !forceCloseRe.test(piece)) { ban[ti] = 1; continue; }
              const st = isJsonPrefix(prevText + piece);
              if (!st.valid) { ban[ti] = 1; continue; }
              allowed++;
            }
            if (allowed === 0) {
              ban.fill(1);
              for (let ti = 0; ti < M.V; ti++) {
                const piece = tokStrs[ti];
                if (piece && !piece.includes('\ufffd') && isJsonPrefix(prevText + piece).valid) { ban[ti] = 0; allowed++; }
              }
            }
            return allowed > 0 ? ban : null;
          };

          const maxStopLen = stopStrs.reduce((m2, ss) => Math.max(m2, ss.length), 0);
          const canGpuArgmax = !(Number.isFinite(temp) && temp > 0) && !jsonMode && !req.ban && !(repPenalty > 1);
          let emittedLen = 0, fullClean = '';
          const nextStep = async () => {
            if (isAborted()) { finishReason = 'abort'; return null; }
            if (jsonMode && prevText.length > 0 && isJsonPrefix(prevText).complete) { finishReason = 'stop'; return null; }
            if (outIds.length >= maxTok) { finishReason = 'length'; return null; }
            if (S.pos >= M.ctx && !(S.sink > 0)) { finishReason = 'length'; return null; }
            const banMask = jsonMode ? buildJsonBan() : (req.ban || null);
            const tokId = (canGpuArgmax && S._gpuArgmax !== undefined && S._gpuArgmax >= 0)
              ? S._gpuArgmax
              : pick(S.logits, temp, topk, rng, banMask, { topP: topP, repPenalty: repPenalty, recentIds: outIds, repWindow: repWindow });
            if (stopSet.has(tokId)) { finishReason = 'stop'; return null; }
            outIds.push(tokId);
            const ok = await stepAsync(S, tokId, outIds.length < maxTok && (S.pos < M.ctx || S.sink > 0), gpu, isAborted, canGpuArgmax);
            if (ok) kvIds.push(tokId);
            const fullText = M.tok.decode(outIds);
            prevText = fullText;
            fullClean = fullText;
            let hitStop = false;
            for (const ss of stopStrs) {
              const idx = fullClean.indexOf(ss);
              if (idx >= 0) { fullClean = fullClean.slice(0, idx); finishReason = 'stop'; hitStop = true; }
            }
            if (!hitStop && jsonMode && isJsonPrefix(fullText).complete) finishReason = 'stop';
            if (!ok && !finishReason) finishReason = 'length';
            /* ストリーム時は停止文字列の候補長 (maxStopLen - 1) 分だけ末尾を一時保留して通常回答と完全一致させる */
            const safeEnd = (finishReason || maxStopLen <= 1) ? fullClean.length : Math.max(emittedLen, fullClean.length - (maxStopLen - 1));
            const delta = fullClean.slice(emittedLen, safeEnd);
            emittedLen = safeEnd;
            return delta;
          };

          const verifySchemaOrThrow = (content) => {
            if (!jsonSchema || finishReason === 'abort') return;
            let parsedObj;
            try { parsedObj = JSON.parse(content); } catch (e) { throw new Error('NanoJSLLM: json_schema violation: output is not valid JSON'); }
            const v = validateJsonSchema(parsedObj, jsonSchema);
            if (!v.ok) throw new Error('NanoJSLLM: json_schema violation: ' + v.error);
          };

          const steering = req.steering || opt.steering || null;
          const images = Array.isArray(req.images) ? req.images : null;
          if (req.stream) {
            return {
              [Symbol.asyncIterator]: async function* () {
                const release = await acquireLock();
                try {
                  if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
                  prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress);
                  if (prep && prep.aborted) { finishReason = 'abort'; }
                  else {
                    S = prep.S;
                    while (!finishReason) {
                      const delta = await nextStep();
                      if (delta !== null && delta.length > 0) {
                        yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { content: delta }, finish_reason: null }] };
                      }
                      await new Promise((r) => deferTick(r));
                    }
                    if (emittedLen < fullClean.length) {
                      const rem = fullClean.slice(emittedLen);
                      emittedLen = fullClean.length;
                      if (rem.length > 0) yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { content: rem }, finish_reason: null }] };
                    }
                  }
                  if (jsonSchema && finishReason !== 'abort') verifySchemaOrThrow(fullClean);
                  const streamToolCalls = tools ? parseToolCalls(fullClean, tools) : [];
                  if (streamToolCalls.length) {
                    yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { tool_calls: streamToolCalls }, finish_reason: 'tool_calls' }] };
                  } else {
                    yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: {}, finish_reason: finishReason || 'stop' }] };
                  }
                } finally {
                  release();
                }
              }
            };
          }

          return (async () => {
            const release = await acquireLock();
            try {
              if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
              prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress);
              if (prep && prep.aborted) { finishReason = 'abort'; }
              else {
                S = prep.S;
                while (!finishReason) await nextStep();
              }
              let content = M.tok.decode(outIds);
              for (const ss of stopStrs) { const idx = content.indexOf(ss); if (idx >= 0) content = content.slice(0, idx); }
              verifySchemaOrThrow(content);
              const toolCalls = tools ? parseToolCalls(content, tools) : [];
              const msgOut = toolCalls.length
                ? { role: 'assistant', content: null, tool_calls: toolCalls }
                : { role: 'assistant', content: content };
              return {
                id: cid, object: 'chat.completion', model: modelName,
                choices: [{ index: 0, message: msgOut, finish_reason: toolCalls.length ? 'tool_calls' : (finishReason || 'stop') }],
                usage: { prompt_tokens: prep.promptLen, completion_tokens: outIds.length, total_tokens: prep.promptLen + outIds.length, cached_prefix_tokens: prep.reused }
              };
            } finally {
              release();
            }
          })();
        }
      }
    };
    eng.embeddings = {
      create: async (req) => {
        const release = await acquireLock();
        try {
          req = req || {};
          if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
          const inputs = Array.isArray(req.input) ? req.input : [req.input !== undefined ? req.input : ''];
          const data = [];
          let totalTok = 0;
          for (let idx = 0; idx < inputs.length; idx++) {
            const text = String(inputs[idx] || '');
            const enc = M.tok.encode(text);
            const bos = M.tok.sp && M.tok.sp.BOS !== undefined ? [M.tok.sp.BOS] : [];
            let ids = bos.concat(enc);
            if (!ids.length) ids = [1];
            if (ids.length > M.ctx) ids = ids.slice(0, M.ctx);
            totalTok += ids.length;
            if (M.bidirectional) {
              const br = encodeBert(M, ids);
              const emb = new Array(M.D);
              for (let d = 0; d < M.D; d++) emb[d] = +br.embedding[d].toFixed(6);
              data.push({ object: 'embedding', index: idx, embedding: emb });
              continue;
            }
            const S = session(M, { kvQuant: kvQuant });
            const mean = new Float64Array(M.D);
            for (let i = 0; i < ids.length; i++) {
              await stepAsync(S, ids[i], false, gpu);
              rms(S.x, M.nf, M.eps, S.h);
              for (let d = 0; d < M.D; d++) mean[d] += S.h[d];
            }
            zeroizeSession(S);
            const invN = 1 / ids.length;
            let normSq = 0;
            for (let d = 0; d < M.D; d++) { mean[d] *= invN; normSq += mean[d] * mean[d]; }
            const invNorm = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
            const emb = new Array(M.D);
            for (let d = 0; d < M.D; d++) emb[d] = +(mean[d] * invNorm).toFixed(6);
            data.push({ object: 'embedding', index: idx, embedding: emb });
          }
          return { object: 'list', data: data, model: M.name || 'nanojsllm', usage: { prompt_tokens: totalTok, total_tokens: totalTok } };
        } finally {
          release();
        }
      }
    };
    eng.model = () => M;
    return eng;
  };


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiIzYmVlOGUzMWFlNmVlODU3ZmM1OTFjOTliMDY5NjI2NSIsImNvbnRlbnRfc2hhMjU2IjoiMTJhNzhkZjc0ODhiNGUzZDdiY2IwMGY1MGUxMzUxMDk4ODhhMjU0YmU0YzcyNjNlZDY0ZTYwMzIxZTE3ODczMyIsImZpbGUiOiJzcmMvZW5naW5lLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiY2EwZjBjNDk5YzI2YzhiOWE2ZTUyNTBmMDk5NTg1NTBjZDk1ZDYzNWE1NTc4ZDhiNWIxZWM1NjhlZmE1YzEwNSIsInNpZ25hdHVyZSI6IjYwNjdlMjFjNjg4ZDFmMzYzMGQ3NDhhMGFlODM0MDlmMDhlZWM5ZDdhNjMzMDE3MjY5NGJhZWFhMDJlZDBhOTdjMmI0MzY1ODJhZGM1MDFiMjQ3NTVmYTQzNzNjMGY0MWQ3NWYwOGY0MDg2YzU5MWVjOTkzZTk3NWY1ZmYxMTA3In0 */
