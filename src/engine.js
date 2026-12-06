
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
    if (tokToId.has('<|endoftext|>')) {
      const eotId = tokToId.get('<|endoftext|>');
      if (md['tokenizer.ggml.padding_token_id'] !== eotId) sp.EOS = eotId;
    }
    if (tokToId.has('<|eot_id|>')) { sp.EOT_ID = tokToId.get('<|eot_id|>'); sp.EOS = sp.EOT_ID; }
    if (tokToId.has('<|start|>') && tokToId.has('<|end|>') && tokToId.has('<|message|>') && tokToId.has('<|channel|>')) {
      sp.HARM_START = tokToId.get('<|start|>');
      sp.HARM_END = tokToId.get('<|end|>');
      sp.HARM_MSG = tokToId.get('<|message|>');
      sp.HARM_CH = tokToId.get('<|channel|>');
      if (tokToId.has('<|return|>')) { sp.HARM_RET = tokToId.get('<|return|>'); sp.EOS = sp.HARM_RET; }
      if (tokToId.has('<|call|>')) sp.HARM_CALL = tokToId.get('<|call|>');
    }
    if (tokToId.has('<|message_user|>')) sp.INK_USER = tokToId.get('<|message_user|>');
    if (tokToId.has('<|message_model|>')) sp.INK_MODEL = tokToId.get('<|message_model|>');
    if (tokToId.has('<|message_system|>')) sp.INK_SYS = tokToId.get('<|message_system|>');
    if (tokToId.has('<|content_text|>')) sp.INK_TEXT = tokToId.get('<|content_text|>');
    if (tokToId.has('<|end_message|>')) sp.INK_END = tokToId.get('<|end_message|>');
    if (tokToId.has('<|content_model_end_sampling|>')) { sp.INK_STOP = tokToId.get('<|content_model_end_sampling|>'); sp.EOS = sp.INK_STOP; }
    if (md['tokenizer.ggml.eom_token_id'] !== undefined) sp.EOM = Number(md['tokenizer.ggml.eom_token_id']);
    if (md['tokenizer.ggml.eot_token_id'] !== undefined) sp.EOT_TOK = Number(md['tokenizer.ggml.eot_token_id']);
    if (tokToId.has('<|plamo:tag|>')) sp.PLAMO_TAG = tokToId.get('<|plamo:tag|>');
    if (tokToId.has('<|plamo:msg|>')) sp.PLAMO_MSG = tokToId.get('<|plamo:msg|>');
    if (tokToId.has('<|plamo:eos|>')) { sp.PLAMO_EOS = tokToId.get('<|plamo:eos|>'); if (sp.EOM === undefined) sp.EOM = sp.PLAMO_EOS; }
    if (sp.PLAMO_TAG !== undefined && sp.EOM !== undefined) sp.EOS = sp.EOM;
    const ttypes = md['tokenizer.ggml.token_type'];
    const scores = md['tokenizer.ggml.scores'];
    const isPlamoTok = md['tokenizer.ggml.model'] === 'plamo3' || md['tokenizer.ggml.model'] === 'plamo2';
    const isPlamo3Tok = md['tokenizer.ggml.model'] === 'plamo3';
    const isUgmTok = md['tokenizer.ggml.model'] === 't5';
    const isGemma4Tok = md['tokenizer.ggml.model'] === 'gemma4';
    const isSpm = !isPlamoTok && (md['tokenizer.ggml.model'] === 'llama' || isUgmTok || isGemma4Tok || (!Array.isArray(strMerges) && (Array.isArray(scores) || ArrayBuffer.isView(scores))));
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
    const encodeSpm = (s, noSpacePrefix) => {
      let text = String(s || '');
      if (!text) return [];
      if (!noSpacePrefix && addSpacePrefix && !text.startsWith('\u2581')) text = '\u2581' + text;
      text = text.replace(/ /g, '\u2581');
      if (isUgmTok) {
        /* SentencePiece Unigram (t5 / UGM): 接頭辞トライ + Viterbi DP + <0xXX> バイトフォールバック */
        _initPlamoTrie();
        const cpts = [];
        for (let k = 0; k < text.length;) {
          const cp = text.codePointAt(k);
          cpts.push(cp);
          k += cp > 0xFFFF ? 2 : 1;
        }
        const out = [];
        _plamoEncodeCpts(cpts, 0, cpts.length, out);
        return out;
      }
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
    /* PLaMo-2 / PLaMo-3 プレセグメント + Viterbi DP トークナイザ (UTF-8 コードポイント接頭辞トライ + <0xXX> バイトフォールバック) */
    let _plamoTrie = null, _plamoBytes = null;
    const _initPlamoTrie = () => {
      if (_plamoTrie) return;
      _plamoTrie = { next: new Map(), id: -1, sc: 0 };
      _plamoBytes = new Int32Array(256);
      for (let id = 0; id < tokens.length; id++) {
        const t = tokens[id];
        if (!t) continue;
        const isByte = (ttypes && ttypes[id] === 6) || (t.length === 6 && t.startsWith('<0x') && t.endsWith('>'));
        if (isByte) {
          const bv = parseInt(t.slice(3, 5), 16);
          if (!isNaN(bv) && bv >= 0 && bv < 256) _plamoBytes[bv] = id;
          continue;
        }
        let node = _plamoTrie;
        for (let k = 0; k < t.length;) {
          const cp = t.codePointAt(k);
          k += cp > 0xFFFF ? 2 : 1;
          let nxt = node.next.get(cp);
          if (!nxt) { nxt = { next: new Map(), id: -1, sc: 0 }; node.next.set(cp, nxt); }
          node = nxt;
        }
        const sc = (scores && scores[id] !== undefined) ? Number(scores[id]) : 0;
        if (node.id < 0 || sc > node.sc) { node.id = id; node.sc = sc; }
      }
    };
    const _plamoIsWs = (cp) => cp === 0x20 || cp === 0x09 || cp === 0x0A || cp === 0x0D || cp === 0x0B || cp === 0x0C || (cp >= 0x1C && cp <= 0x1F) || cp === 0x85 || cp === 0xA0 || cp === 0x3000;
    const _plamoEncodeCpts = (cpts, start, end, out) => {
      const m = end - start;
      if (m <= 0) return;
      const dp = new Float64Array(m + 1);
      dp.fill(-1e30);
      dp[m] = 0;
      const bestLen = new Int32Array(m);
      const bestId = new Int32Array(m);
      bestId.fill(-1);
      for (let i = m - 1; i >= 0; i--) {
        let best = dp[i + 1] - 1000.0;
        let bLen = 1, bId = -1;
        let node = _plamoTrie;
        for (let l = 0; i + l < m; l++) {
          const nxt = node.next.get(cpts[start + i + l]);
          if (!nxt) break;
          node = nxt;
          if (node.id >= 0) {
            const v = dp[i + l + 1] + node.sc;
            if (v > best) { best = v; bLen = l + 1; bId = node.id; }
          }
        }
        dp[i] = best; bestLen[i] = bLen; bestId[i] = bId;
      }
      for (let pos = 0; pos < m;) {
        const id = bestId[pos];
        if (id >= 0) {
          out.push(id);
        } else {
          const cp = cpts[start + pos];
          if (cp < 0x80) out.push(_plamoBytes[cp]);
          else if (cp < 0x800) { out.push(_plamoBytes[0xC0 | (cp >> 6)], _plamoBytes[0x80 | (cp & 0x3F)]); }
          else if (cp < 0x10000) { out.push(_plamoBytes[0xE0 | (cp >> 12)], _plamoBytes[0x80 | ((cp >> 6) & 0x3F)], _plamoBytes[0x80 | (cp & 0x3F)]); }
          else { out.push(_plamoBytes[0xF0 | (cp >> 18)], _plamoBytes[0x80 | ((cp >> 12) & 0x3F)], _plamoBytes[0x80 | ((cp >> 6) & 0x3F)], _plamoBytes[0x80 | (cp & 0x3F)]); }
        }
        pos += bestLen[pos] || 1;
      }
    };
    const _PLAMO_PFX = [60, 124, 112, 108, 97, 109, 111, 58]; /* "<|plamo:" */
    const _plamoSpThresh = Number(md['tokenizer.ggml.break_around_consecutive_spaces_threshold']) || 2;
    const _plamoRepThresh = Number(md['tokenizer.ggml.break_around_repeated_chars_threshold']) || 4;
    const encodePlamo = (s) => {
      const str = String(s || '');
      if (!str) return [];
      _initPlamoTrie();
      const cpts = [];
      for (let k = 0; k < str.length;) {
        const cp = str.codePointAt(k);
        cpts.push(cp);
        k += cp > 0xFFFF ? 2 : 1;
      }
      const n = cpts.length, out = [];
      if (!isPlamo3Tok) { _plamoEncodeCpts(cpts, 0, n, out); return out; }
      const cut = new Uint8Array(n + 1);
      /* pass 1: <|plamo:...|> */
      for (let i = 0; i + 8 <= n;) {
        let ok = true;
        for (let k = 0; k < 8; k++) if (cpts[i + k] !== _PLAMO_PFX[k]) { ok = false; break; }
        if (!ok) { i++; continue; }
        let j = i + 8;
        while (j < n && j - (i + 8) < 64 && cpts[j] !== 124 && !_plamoIsWs(cpts[j])) j++;
        if (j + 1 < n && cpts[j] === 124 && cpts[j + 1] === 62) {
          cut[i] = 1; cut[j + 2] = 1; i = j + 2;
        } else i++;
      }
      /* pass 2: repeated chars / consecutive spaces */
      for (let i = 0; i < n;) {
        const c = cpts[i];
        let run = 1;
        while (i + run < n && cpts[i + run] === c && !cut[i + run]) run++;
        if ((c !== 10 && run >= _plamoRepThresh) || (c === 32 && run >= _plamoSpThresh)) {
          cut[i] = 1; cut[i + run] = 1;
        }
        i += run;
      }
      let segStart = 0;
      for (let segEnd = 0; segEnd <= n; segEnd++) {
        const isBoundary = segEnd < n && cpts[segEnd] === 0xEE00;
        if (segEnd === n || cut[segEnd] || isBoundary) {
          if (segStart < segEnd) _plamoEncodeCpts(cpts, segStart, segEnd, out);
          segStart = segEnd + (isBoundary ? 1 : 0);
        }
      }
      return out;
    };
    const encode = (s, noSpacePrefix) => {
      if (isPlamoTok) return encodePlamo(s);
      if (isSpm) return encodeSpm(s, noSpacePrefix);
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
    const decode = (ids, noStrip) => {
      const bs = [];
      for (const id of ids) {
        if (id < 0 || id >= tokens.length) continue;
        if (ttypes && (ttypes[id] === 3 || ttypes[id] === 4)) continue;
        const t = tokens[id];
        if (!t || (t.startsWith('<|') && t.endsWith('|>')) || t === '<s>' || t === '</s>') continue;
        if (isPlamoTok) {
          if (t.length === 6 && t.startsWith('<0x') && t.endsWith('>')) {
            const bv = parseInt(t.slice(3, 5), 16);
            if (!isNaN(bv)) { bs.push(bv); continue; }
          }
          for (const u of u8of(t)) bs.push(u);
          continue;
        }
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
      return (!noStrip && isSpm && addSpacePrefix && txt.startsWith(' ')) ? txt.slice(1) : txt;
    };
    return { n: tokens.length, sp: sp, encode: encode, decode: decode, tokens: tokens, kind: isPlamoTok ? 'plamo' : (isSpm ? 'spm' : 'bpe') };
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
      for (let b = 0, o = wt.off, qo = 0; b < nb; b++, o += 34, qo += 32) {
        s[b] = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 32; j++) q[qo + j] = u8[o + 2 + j];
      }
      return { k: 'q', r: r, c: c, q: q, s: s };
    }
    if (wt.dtype === 'Q4_0') {
      if (c % 32) return null;
      /* パック済みのまま保持(Int8 展開せずメモリ約半分・WebGPU Q4_0 シェーダとも直結・subarray ゼロアロケーション) */
      const nb = r * c / 32, q = new Uint8Array(nb * 16), s = new Float32Array(nb), T = f16tab();
      for (let b = 0, o = wt.off, qo = 0; b < nb; b++, o += 18, qo += 16) {
        s[b] = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 16; j++) q[qo + j] = u8[o + 2 + j];
      }
      return { k: 'q4', r: r, c: c, q: q, s: s };
    }
    const ownSlice = (off, len) => (m._ownedRaw && off === 0 && u8.length === len) ? u8 : u8.slice(off, off + len);
    if (wt.dtype === 'I2_S' && c % 4 === 0) {
      const raw = ownSlice(wt.off, wt.nbytes);
      const sc = st ? toF32(m, st) : null;
      return { k: 't158', r: r, c: c, raw: raw, scale: sc && sc.length ? sc[0] : 1.0 };
    }
    if (wt.dtype === 'IQ2_XXS' && c % 256 === 0) return { k: 'iq2xxs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 66) };
    if (wt.dtype === 'IQ2_XS' && c % 256 === 0) return { k: 'iq2xs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 74) };
    if (wt.dtype === 'IQ2_S' && c % 256 === 0) return { k: 'iq2s', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 82) };
    if (wt.dtype === 'IQ3_XXS' && c % 256 === 0) return { k: 'iq3xxs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 98) };
    if (wt.dtype === 'IQ3_S' && c % 256 === 0) return { k: 'iq3s', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 110) };
    if (wt.dtype === 'IQ1_S' && c % 256 === 0) return { k: 'iq1s', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 50) };
    if (wt.dtype === 'IQ1_M' && c % 256 === 0) return { k: 'iq1m', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 56) };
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
    if (wt.dtype === 'NVFP4' && c % 64 === 0) {
      const nb = r * c / 64;
      return { k: 'nvfp4', r: r, c: c, raw: ownSlice(wt.off, nb * 36), scale: 1.0 };
    }
    const f = toF32(m, wt); if (!f) return null;
    return { k: 'f', r: r, c: c, w: f };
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
  /* 単相 2行タイリング MXFP4 行列積 (x を 2 行で共有再利用し CPU キャッシュ効率を 2 倍化) */
  const _mvMXFP4 = (raw, r, c, x, y) => {
    const nb = c >> 5, rBytes = nb * 17, lut = KVALUES_MXFP4;
    let i = 0;
    for (; i + 1 < r; i += 2) {
      let a0 = 0, a1 = 0, b0 = i * rBytes, b1 = b0 + rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, b0 += 17, b1 += 17) {
        const d0 = E8M0_HALF[raw[b0]], d1 = E8M0_HALF[raw[b1]];
        let s0 = 0, s1 = 0;
        for (let j = 0; j < 16; j++) {
          const xl = x[xo + j], xh = x[xo + 16 + j];
          const v0 = raw[b0 + 1 + j], v1 = raw[b1 + 1 + j];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh;
          s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
        }
        a0 += d0 * s0; a1 += d1 * s1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    if (i < r) {
      let a0 = 0, b0 = i * rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, b0 += 17) {
        const d0 = E8M0_HALF[raw[b0]];
        let s0 = 0;
        for (let j = 0; j < 16; j++) { const v0 = raw[b0 + 1 + j]; s0 += lut[v0 & 15] * x[xo + j] + lut[v0 >> 4] * x[xo + 16 + j]; }
        a0 += d0 * s0;
      }
      y[i] = a0;
    }
  };
  /* 単相 2行タイリング NVFP4 行列積 (64要素/36Bブロック, 16要素サブブロック UE4M3×E2M1 + テンソルscale融合) */
  const _mvNVFP4 = (raw, r, c, x, y, sc) => {
    const nb = c >> 6, rBytes = nb * 36, lut = KVALUES_MXFP4, scl = sc == null ? 1.0 : sc;
    let i = 0;
    for (; i + 1 < r; i += 2) {
      let a0 = 0, a1 = 0, b0 = i * rBytes, b1 = b0 + rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 64, b0 += 36, b1 += 36) {
        for (let s = 0; s < 4; s++) {
          const d0 = UE4M3_HALF[raw[b0 + s]], d1 = UE4M3_HALF[raw[b1 + s]];
          const q0 = b0 + 4 + (s << 3), q1 = b1 + 4 + (s << 3), xs = xo + (s << 4);
          let s0 = 0, s1 = 0;
          let v0 = raw[q0], v1 = raw[q1], xl = x[xs], xh = x[xs + 8];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 1]; v1 = raw[q1 + 1]; xl = x[xs + 1]; xh = x[xs + 9];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 2]; v1 = raw[q1 + 2]; xl = x[xs + 2]; xh = x[xs + 10];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 3]; v1 = raw[q1 + 3]; xl = x[xs + 3]; xh = x[xs + 11];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 4]; v1 = raw[q1 + 4]; xl = x[xs + 4]; xh = x[xs + 12];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 5]; v1 = raw[q1 + 5]; xl = x[xs + 5]; xh = x[xs + 13];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 6]; v1 = raw[q1 + 6]; xl = x[xs + 6]; xh = x[xs + 14];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          v0 = raw[q0 + 7]; v1 = raw[q1 + 7]; xl = x[xs + 7]; xh = x[xs + 15];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh; s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
          a0 += d0 * s0; a1 += d1 * s1;
        }
      }
      y[i] = a0 * scl; y[i + 1] = a1 * scl;
    }
    if (i < r) {
      let a0 = 0, b0 = i * rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 64, b0 += 36) {
        for (let s = 0; s < 4; s++) {
          const d0 = UE4M3_HALF[raw[b0 + s]], q0 = b0 + 4 + (s << 3), xs = xo + (s << 4);
          let s0 = 0;
          for (let j = 0; j < 8; j++) {
            const v0 = raw[q0 + j];
            s0 += lut[v0 & 15] * x[xs + j] + lut[v0 >> 4] * x[xs + 8 + j];
          }
          a0 += d0 * s0;
        }
      }
      y[i] = a0 * scl;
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
  /* ---- ゼロ依存ランタイム生成 WebAssembly SIMD128 (v128 128bit ベクトル演算) 行列積カーネル ---- */
  const _simd = (() => {
    try {
      if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') return null;
      const uleb = (v) => { const o = []; do { let b = v & 127; v >>>= 7; if (v) b |= 128; o.push(b); } while (v); return o; };
      const sleb = (v) => { const o = []; let more = true; while (more) { let b = v & 127; v >>= 7; if ((v === 0 && !(b & 64)) || (v === -1 && (b & 64))) more = false; else b |= 128; o.push(b); } return o; };
      const sec = (id, body) => [id, ...uleb(body.length), ...body];
      const vec = (items) => [...uleb(items.length), ...items.flat()];
      const str = (s) => [...uleb(s.length), ...Array.from(s, (c) => c.charCodeAt(0))];
      const simd = (sub, ...a) => [0xfd, ...uleb(sub), ...a.flat()];
      const lget = (i) => [0x20, ...uleb(i)], lset = (i) => [0x21, ...uleb(i)], ltee = (i) => [0x22, ...uleb(i)];
      const i32c = (v) => [0x41, ...sleb(v)];
      const vload = (align, off) => simd(0, ...uleb(align), ...uleb(off));
      const v128Const = (arr16) => [0xfd, 12, ...arr16];
      const v128Zero = () => v128Const([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
      const f32x4Add = () => simd(228), f32x4Sub = () => simd(229), f32x4Mul = () => simd(230), f32x4Splat = () => simd(19), f32x4Ext = (k) => simd(31, k);
      const i16x8ExtLo = () => simd(135), i16x8ExtHi = () => simd(136), i16x8ExtLoU = () => simd(137), i16x8ExtHiU = () => simd(138);
      const i32x4ExtLo = () => simd(167), i32x4ExtHi = () => simd(168), i32x4ExtLoU = () => simd(169), i32x4ExtHiU = () => simd(170);
      const f32x4CvtI32 = () => simd(250), f32x4CvtU32 = () => simd(251), i8x16Splat = () => simd(15), i8x16Sub = () => simd(113), u8x16ShrU = () => simd(109), v128And = () => simd(78), i8x16Swiz = () => simd(14);
      const loadU8 = (ptr, off) => [...lget(ptr), 0x2d, 0, ...uleb(off)], loadU16 = (ptr, off) => [...lget(ptr), 0x2f, 0, ...uleb(off)];
      const hsum4 = (L) => [...lget(L), ...f32x4Ext(0), ...lget(L), ...f32x4Ext(1), 0x92, ...lget(L), ...f32x4Ext(2), 0x92, ...lget(L), ...f32x4Ext(3), 0x92];
      const dot16i8 = (Q, XP, xOff, BLK, T16) => [
        ...lget(Q), ...i16x8ExtLo(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 16), ...f32x4Mul(), ...f32x4Add(),
        ...lget(Q), ...i16x8ExtHi(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 32), ...f32x4Mul(), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 48), ...f32x4Mul(), ...f32x4Add(),
        ...lset(BLK)
      ];
      /* Func 0: mv_f32(wPtr=0, xPtr=1, yPtr=2, r=3, c=4) — 2-row tiled f32x4 */
      const bodyF32 = [
        ...vec([[6, 0x7f], [3, 0x7b]]),
        ...lget(4), ...i32c(2), 0x74, ...lset(10), ...i32c(0), ...lset(5),
        0x02, 0x40, 0x03, 0x40,
          ...lget(5), ...i32c(1), 0x6a, ...lget(3), 0x48, 0x45, 0x0d, 1,
          ...lget(0), ...lget(5), ...lget(10), 0x6c, 0x6a, ...ltee(7), ...lget(10), 0x6a, ...lset(8),
          ...lget(1), ...lset(9), ...v128Zero(), ...lset(11), ...v128Zero(), ...lset(12), ...i32c(0), ...lset(6),
          0x02, 0x40, 0x03, 0x40,
            ...lget(6), ...lget(10), 0x49, 0x45, 0x0d, 1,
            ...lget(9), ...vload(2, 0), ...ltee(13), ...lget(7), ...vload(2, 0), ...f32x4Mul(), ...lget(11), ...f32x4Add(), ...lset(11),
            ...lget(13), ...lget(8), ...vload(2, 0), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(7), ...i32c(16), 0x6a, ...lset(7), ...lget(8), ...i32c(16), 0x6a, ...lset(8),
            ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(6), ...i32c(16), 0x6a, ...lset(6), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(2), ...lget(5), ...i32c(2), 0x74, 0x6a, ...hsum4(11), 0x38, 2, 0,
          ...lget(2), ...lget(5), ...i32c(1), 0x6a, ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(5), ...i32c(2), 0x6a, ...lset(5), 0x0c, 0,
        0x0b, 0x0b,
        ...lget(5), ...lget(3), 0x48, 0x04, 0x40,
          ...lget(0), ...lget(5), ...lget(10), 0x6c, 0x6a, ...lset(7),
          ...lget(1), ...lset(9), ...v128Zero(), ...lset(11), ...i32c(0), ...lset(6),
          0x02, 0x40, 0x03, 0x40,
            ...lget(6), ...lget(10), 0x49, 0x45, 0x0d, 1,
            ...lget(9), ...vload(2, 0), ...lget(7), ...vload(2, 0), ...f32x4Mul(), ...lget(11), ...f32x4Add(), ...lset(11),
            ...lget(7), ...i32c(16), 0x6a, ...lset(7), ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(6), ...i32c(16), 0x6a, ...lset(6), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(2), ...lget(5), ...i32c(2), 0x74, 0x6a, ...hsum4(11), 0x38, 2, 0,
        0x0b, 0x0b
      ];
      /* Func 1: mv_q8(qPtr=0, sPtr=1, xPtr=2, yPtr=3, r=4, c=5) */
      const bodyQ8 = [
        ...vec([[6, 0x7f], [4, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8), ...lget(0), ...lset(9), ...lget(1), ...lset(10), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 0), ...lset(14), ...dot16i8(14, 11, 0, 13, 15),
            ...lget(9), ...vload(0, 16), ...lset(14), ...dot16i8(14, 11, 64, 13, 15),
            ...lget(13), ...lget(10), 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(32), 0x6a, ...lset(9), ...lget(10), ...i32c(4), 0x6a, ...lset(10),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 2: mv_q4(qPtr=0, sPtr=1, xPtr=2, yPtr=3, r=4, c=5) */
      const bodyQ4 = [
        ...vec([[6, 0x7f], [7, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8),
        ...i32c(15), ...i8x16Splat(), ...lset(16), ...i32c(8), ...i8x16Splat(), ...lset(17),
        ...lget(0), ...lset(9), ...lget(1), ...lset(10), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 0), ...ltee(14), ...lget(16), ...v128And(), ...lget(17), ...i8x16Sub(), ...lset(18),
            ...dot16i8(18, 11, 0, 13, 15),
            ...lget(14), ...i32c(4), ...u8x16ShrU(), ...lget(17), ...i8x16Sub(), ...lset(18),
            ...dot16i8(18, 11, 64, 13, 15),
            ...lget(13), ...lget(10), 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(10), ...i32c(4), 0x6a, ...lset(10),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 3: mv_mxfp4(rawPtr=0, e8m0Ptr=1, xPtr=2, yPtr=3, r=4, c=5) — hardware i8x16.swizzle LUT decode! */
      const kmxBytes = [0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244];
      const bodyMXFP4 = [
        ...vec([[6, 0x7f], [7, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8),
        ...i32c(15), ...i8x16Splat(), ...lset(16),
        ...v128Const(kmxBytes), ...lset(17),
        ...lget(0), ...lset(9), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 1), ...ltee(14),
            ...lget(17), ...lget(14), ...lget(16), ...v128And(), ...i8x16Swiz(), ...lset(18),
            ...dot16i8(18, 11, 0, 13, 15),
            ...lget(17), ...lget(14), ...i32c(4), ...u8x16ShrU(), ...i8x16Swiz(), ...lset(18),
            ...dot16i8(18, 11, 64, 13, 15),
            /* scale = e8m0Ptr[raw[bp] * 4] */
            ...lget(13), ...lget(1), ...lget(9), 0x2d, 0, 0, ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(17), 0x6a, ...lset(9),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 4: mv_q4k(rawPtr=0, f16Ptr=1, xPtr=2, yPtr=3, r=4, c=5) — Q4_K 256-elem super-block SIMD128 */
      const dot16u8 = (Q, XP, xOff, BLK, SX, T16, XV) => [
        ...lget(Q), ...i16x8ExtLoU(), ...ltee(T16),
        ...i32x4ExtLoU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff), ...ltee(XV), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(T16), ...i32x4ExtHiU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 16), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(Q), ...i16x8ExtHiU(), ...ltee(T16),
        ...i32x4ExtLoU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 32), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(T16), ...i32x4ExtHiU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 48), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lset(BLK)
      ];
      const emitQ4kG = (g) => {
        const s1Idx = g * 2, s2Idx = g * 2 + 1;
        const getSc = (j) => j < 4 ? [...loadU8(9, 4 + j), ...i32c(63), 0x71] : [...loadU8(9, 4 + j + 4), ...i32c(15), 0x71, ...loadU8(9, 4 + j - 4), ...i32c(6), 0x76, ...i32c(4), 0x74, 0x72];
        const getMn = (j) => j < 4 ? [...loadU8(9, 4 + j + 4), ...i32c(63), 0x71] : [...loadU8(9, 4 + j + 4), ...i32c(4), 0x76, ...loadU8(9, 4 + j), ...i32c(6), 0x76, ...i32c(4), 0x74, 0x72];
        const qOff = 16 + g * 32, xBase = g * 256;
        return [
          ...v128Zero(), ...lset(21), ...v128Zero(), ...lset(22), ...v128Zero(), ...lset(23), ...v128Zero(), ...lset(24),
          ...lget(9), ...vload(0, qOff), ...ltee(15), ...lget(20), ...v128And(), ...lset(17),
          ...dot16u8(17, 10, xBase, 21, 23, 18, 19),
          ...lget(15), ...i32c(4), ...u8x16ShrU(), ...lset(17),
          ...dot16u8(17, 10, xBase + 128, 22, 24, 18, 19),
          ...lget(9), ...vload(0, qOff + 16), ...ltee(16), ...lget(20), ...v128And(), ...lset(17),
          ...dot16u8(17, 10, xBase + 64, 21, 23, 18, 19),
          ...lget(16), ...i32c(4), ...u8x16ShrU(), ...lset(17),
          ...dot16u8(17, 10, xBase + 192, 22, 24, 18, 19),
          ...lget(14),
          ...lget(21), ...lget(12), ...getSc(s1Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Add(),
          ...lget(23), ...lget(13), ...getMn(s1Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Sub(),
          ...lget(22), ...lget(12), ...getSc(s2Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Add(),
          ...lget(24), ...lget(13), ...getMn(s2Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Sub(),
          ...lset(14)
        ];
      };
      const bodyQ4K = [
        ...vec([[6, 0x7f], [2, 0x7d], [11, 0x7b]]),
        ...lget(5), ...i32c(8), 0x76, ...lset(8), ...i32c(15), ...i8x16Splat(), ...lset(20), ...lget(0), ...lset(9), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(14), ...lget(2), ...lset(10), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...lget(1), ...loadU16(9, 0), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...lset(12),
            ...lget(1), ...loadU16(9, 2), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...lset(13),
            ...emitQ4kG(0), ...emitQ4kG(1), ...emitQ4kG(2), ...emitQ4kG(3),
            ...lget(9), ...i32c(144), 0x6a, ...lset(9), ...lget(10), ...i32c(1024), 0x6a, ...lset(10), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(14), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 5: mv_nvfp4(rawPtr=0, ue4m3Ptr=1, xPtr=2, yPtr=3, r=4, c=5) — NVFP4 64-elem 36B UE4M3×E2M1 i8x16.swizzle SIMD128 */
      const dot8Lo = (Q, XP, xOff, BLK, T16) => [
        ...lget(Q), ...i16x8ExtLo(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 16), ...f32x4Mul(), ...f32x4Add(),
        ...lset(BLK)
      ];
      const dot8Hi = (Q, XP, xOff, BLK, T16) => [
        ...lget(Q), ...i16x8ExtHi(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 16), ...f32x4Mul(), ...f32x4Add(),
        ...lset(BLK)
      ];
      const emitNvHalf = (vOff, sBase, xBase) => [
        ...v128Zero(), ...lset(13), ...v128Zero(), ...lset(14),
        ...lget(9), ...vload(0, vOff), ...ltee(18),
        ...lget(17), ...lget(18), ...lget(16), ...v128And(), ...i8x16Swiz(), ...lset(19),
        ...dot8Lo(19, 11, xBase, 13, 15),
        ...dot8Hi(19, 11, xBase + 64, 14, 15),
        ...lget(17), ...lget(18), ...i32c(4), ...u8x16ShrU(), ...i8x16Swiz(), ...lset(19),
        ...dot8Lo(19, 11, xBase + 32, 13, 15),
        ...dot8Hi(19, 11, xBase + 96, 14, 15),
        ...lget(13), ...lget(1), ...loadU8(9, sBase), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(),
        ...lget(14), ...lget(1), ...loadU8(9, sBase + 1), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Add(), ...lset(12)
      ];
      const bodyNVFP4 = [
        ...vec([[6, 0x7f], [8, 0x7b]]),
        ...lget(5), ...i32c(6), 0x76, ...lset(8),
        ...i32c(15), ...i8x16Splat(), ...lset(16),
        ...v128Const(kmxBytes), ...lset(17),
        ...lget(0), ...lset(9), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...emitNvHalf(4, 0, 0),
            ...emitNvHalf(20, 2, 128),
            ...lget(9), ...i32c(36), 0x6a, ...lset(9),
            ...lget(11), ...i32c(256), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      const wasmBytes = new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        ...sec(1, vec([
          [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), 0],
          [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), 0]
        ])),
        ...sec(3, vec([[0], [1], [1], [1], [1], [1]])),
        ...sec(5, vec([[0x00, ...uleb(64)]])),
        ...sec(7, vec([
          [...str('m'), 0x02, 0],
          [...str('f32'), 0x00, 0],
          [...str('q8'), 0x00, 1],
          [...str('q4'), 0x00, 2],
          [...str('mxfp4'), 0x00, 3],
          [...str('q4k'), 0x00, 4],
          [...str('nvfp4'), 0x00, 5]
        ])),
        ...sec(10, vec([
          [...uleb(bodyF32.length), ...bodyF32],
          [...uleb(bodyQ8.length), ...bodyQ8],
          [...uleb(bodyQ4.length), ...bodyQ4],
          [...uleb(bodyMXFP4.length), ...bodyMXFP4],
          [...uleb(bodyQ4K.length), ...bodyQ4K],
          [...uleb(bodyNVFP4.length), ...bodyNVFP4]
        ]))
      ]);
      if (!WebAssembly.validate(wasmBytes)) return null;
      const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
      const mem = inst.exports.m, ex = inst.exports;
      const MAX_ARENA = 384 * 1024 * 1024;
      const E8M0_OFF = 0; /* 1024 bytes */
      const UE4M3_OFF = 1024; /* 1024 bytes */
      const F16_OFF = 2048; /* 262144 bytes */
      const IO_OFF = 264192; /* 2 MB reserved for x + y */
      const SCRATCH_OFF = IO_OFF + 2 * 1024 * 1024; /* 2 MB streaming scratch for >384MB models */
      const SCRATCH_BYTES = 2 * 1024 * 1024;
      const ARENA_BASE = SCRATCH_OFF + SCRATCH_BYTES;
      let arenaTop = ARENA_BASE;
      let cache = new WeakMap();
      let cachedBuf = null, cachedF32 = null, cachedU8 = null, cachedI8 = null;
      const syncViews = () => {
        if (mem.buffer !== cachedBuf) {
          cachedBuf = mem.buffer;
          cachedF32 = new Float32Array(cachedBuf);
          cachedU8 = new Uint8Array(cachedBuf);
          cachedI8 = new Int8Array(cachedBuf);
        }
      };
      const ensurePages = (need) => {
        const cur = mem.buffer.byteLength;
        if (need <= cur) return true;
        const add = Math.ceil((need - cur) / 65536);
        try { mem.grow(add); syncViews(); return true; } catch (e) { return false; }
      };
      ensurePages(ARENA_BASE);
      syncViews();
      cachedF32.set(E8M0_HALF, E8M0_OFF >> 2);
      cachedF32.set(UE4M3_HALF, UE4M3_OFF >> 2);
      cachedF32.set(f16tab(), F16_OFF >> 2);
      const allocWeight = (W) => {
        if (W._stream) return null;
        const hit = cache.get(W);
        if (hit) return hit;
        let b1 = 0, b2 = 0, a1 = null, a2 = null;
        if (W.k === 'f') { a1 = new Uint8Array(W.w.buffer, W.w.byteOffset, W.w.byteLength); b1 = a1.byteLength; }
        else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
          a1 = new Uint8Array(W.q.buffer, W.q.byteOffset, W.q.byteLength); b1 = a1.byteLength;
          a2 = new Uint8Array(W.s.buffer, W.s.byteOffset, W.s.byteLength); b2 = a2.byteLength;
        } else if (W.k === 'mxfp4' || W.k === 'nvfp4' || W.k === 'q4k') { a1 = W.raw; b1 = a1.byteLength + 16; }
        else return null;
        const p1 = (arenaTop + 15) & ~15;
        const p2 = b2 ? ((p1 + b1 + 15) & ~15) : 0;
        const nextTop = b2 ? (p2 + b2) : (p1 + b1);
        if (nextTop > MAX_ARENA || !ensurePages(nextTop)) return null;
        syncViews();
        cachedU8.set(a1, p1);
        if (a2) cachedU8.set(a2, p2);
        arenaTop = nextTop;
        const ent = { p1: p1, p2: p2 };
        cache.set(W, ent);
        return ent;
      };
      const run = (W, x, y) => {
        const r = W.r, c = W.c;
        if (W.k === 'q4k' ? (c & 255) : (W.k === 'nvfp4' ? (c & 63) : (W.k === 'f' ? (c & 3) : (c & 31)))) return false;
        const xBytes = c * 4, yBytes = r * 4;
        if (xBytes + yBytes + 64 > 2 * 1024 * 1024) return false;
        const ent = allocWeight(W);
        syncViews();
        const xOff = IO_OFF, yOff = (IO_OFF + xBytes + 15) & ~15;
        const f32 = cachedF32, xBase = xOff >> 2, yBase = yOff >> 2;
        for (let i = 0; i < c; i++) f32[xBase + i] = x[i];
        const nvSc = W.k === 'nvfp4' ? (W.scale == null ? 1.0 : W.scale) : 1.0;
        if (ent) {
          if (W.k === 'f') ex.f32(ent.p1, xOff, yOff, r, c);
          else if (W.k === 'q' || W.k === 'q8') ex.q8(ent.p1, ent.p2, xOff, yOff, r, c);
          else if (W.k === 'q4') ex.q4(ent.p1, ent.p2, xOff, yOff, r, c);
          else if (W.k === 'mxfp4') ex.mxfp4(ent.p1, E8M0_OFF, xOff, yOff, r, c);
          else if (W.k === 'nvfp4') ex.nvfp4(ent.p1, UE4M3_OFF, xOff, yOff, r, c);
          else if (W.k === 'q4k') ex.q4k(ent.p1, F16_OFF, xOff, yOff, r, c);
          else return false;
          if (nvSc !== 1.0) for (let i = 0; i < r; i++) y[i] = f32[yBase + i] * nvSc;
          else for (let i = 0; i < r; i++) y[i] = f32[yBase + i];
          return true;
        }
        /* 384MB 超モデル用 2MB ストリーミング・スクラッチ SIMD 実行 (ゼロ OOM で 4B〜35B も高速化) */
        if (W.k === 'q4k' || W.k === 'mxfp4' || W.k === 'nvfp4') {
          const rowB = W.k === 'q4k' ? ((c >> 8) * 144) : (W.k === 'nvfp4' ? ((c >> 6) * 36) : ((c >> 5) * 17));
          const maxR = Math.max(1, Math.floor((SCRATCH_BYTES - 32) / rowB));
          const u8 = cachedU8, raw = W.raw;
          for (let r0 = 0; r0 < r; r0 += maxR) {
            const rc = Math.min(maxR, r - r0);
            u8.set(raw.subarray(r0 * rowB, (r0 + rc) * rowB), SCRATCH_OFF);
            if (W.k === 'q4k') ex.q4k(SCRATCH_OFF, F16_OFF, xOff, yOff, rc, c);
            else if (W.k === 'nvfp4') ex.nvfp4(SCRATCH_OFF, UE4M3_OFF, xOff, yOff, rc, c);
            else ex.mxfp4(SCRATCH_OFF, E8M0_OFF, xOff, yOff, rc, c);
            if (nvSc !== 1.0) for (let i = 0; i < rc; i++) y[r0 + i] = f32[yBase + i] * nvSc;
            else for (let i = 0; i < rc; i++) y[r0 + i] = f32[yBase + i];
          }
          return true;
        }
        if (W.k === 'f') {
          const rowB = c * 4, maxR = Math.max(1, Math.floor((SCRATCH_BYTES - 32) / rowB));
          const wArr = W.w;
          for (let r0 = 0; r0 < r; r0 += maxR) {
            const rc = Math.min(maxR, r - r0);
            f32.set(wArr.subarray(r0 * c, (r0 + rc) * c), SCRATCH_OFF >> 2);
            ex.f32(SCRATCH_OFF, xOff, yOff, rc, c);
            for (let i = 0; i < rc; i++) y[r0 + i] = f32[yBase + i];
          }
          return true;
        }
        if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
          const isQ4 = W.k === 'q4', qRowB = isQ4 ? (c >> 1) : c, sRowElems = c >> 5, sRowB = sRowElems * 4;
          const maxR = Math.max(1, Math.floor((SCRATCH_BYTES - 64) / (qRowB + sRowB)));
          const u8 = cachedU8, i8 = cachedI8, qArr = W.q, sArr = W.s;
          const sScratchOff = (SCRATCH_OFF + maxR * qRowB + 15) & ~15;
          for (let r0 = 0; r0 < r; r0 += maxR) {
            const rc = Math.min(maxR, r - r0);
            const qSub = qArr.subarray(r0 * qRowB, (r0 + rc) * qRowB);
            const sSub = sArr.subarray(r0 * sRowElems, (r0 + rc) * sRowElems);
            if (isQ4) u8.set(qSub, SCRATCH_OFF);
            else i8.set(qSub, SCRATCH_OFF);
            f32.set(sSub, sScratchOff >> 2);
            if (isQ4) ex.q4(SCRATCH_OFF, sScratchOff, xOff, yOff, rc, c);
            else ex.q8(SCRATCH_OFF, sScratchOff, xOff, yOff, rc, c);
            for (let i = 0; i < rc; i++) y[r0 + i] = f32[yBase + i];
          }
          return true;
        }
        return false;
      };
      const reset = () => { cache = new WeakMap(); arenaTop = ARENA_BASE; };
      return { run: run, reset: reset, bytes: wasmBytes.length, wasmBytes: wasmBytes, kernels: ['f32', 'q8', 'q4', 'mxfp4', 'q4k', 'nvfp4'], info: () => ({ supported: true, kernels: ['f32', 'q8', 'q4', 'mxfp4', 'q4k', 'nvfp4'], moduleBytes: wasmBytes.length, arenaUsed: arenaTop - ARENA_BASE, arenaMax: MAX_ARENA }) };
    } catch (e) { return null; }
  })();
  const simdInfo = () => _simd ? _simd.info() : { supported: false, kernels: [], moduleBytes: 0, arenaUsed: 0, arenaMax: 0 };

  /* y = W x(W: r×c・x: c・y: r) — WASM SIMD128 自動加速 + ゼロアロケーション & ブロック和前計算 + ループ展開 */
  const mv = (W, x, y) => {
    const r = W.r, c = W.c;
    if (W.hdmd) x = _prepHdmd(W, x);
    if (_simd && r * c >= 16384 && (W.k === 'f' || W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'mxfp4' || W.k === 'nvfp4' || W.k === 'q4k')) {
      if (_simd.run(W, x, y)) return;
    }
    if (W.k === 'f') { _mvF32(W.w, r, c, x, y); return; }
    if (W.k === 'q4') { _mvQ4(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'q' || W.k === 'q8') { _mvQ8(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'ptq1') { _mvPTQ1(W.raw, r, c, x, y); return; }
    if (W.k === 'q2g64') { _mvQ2G64(W.raw, r, c, x, y); return; }
    if (W.k === 'iq2xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 66) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)];
          for (let ib = 0; ib < 8; ib++) {
            const qo = bo + 2 + ib * 8;
            const aux1 = (raw[qo + 4] | (raw[qo + 5] << 8) | (raw[qo + 6] << 16) | (raw[qo + 7] << 24)) >>> 0;
            const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
            let s = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const go = raw[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
              s += gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                 + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                 + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                 + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
            }
            acc += db * s;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq2xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 74) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], so = bo + 66;
          for (let ib = 0; ib < 8; ib++) {
            const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25, qo = bo + 2 + ib * 8;
            let s0 = 0, s1 = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const qv = raw[qo + l * 2] | (raw[qo + l * 2 + 1] << 8), go = (qv & 511) * 8, sg = ks[qv >> 9];
              const s = gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                      + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                      + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                      + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              if (l < 2) s0 += s; else s1 += s;
            }
            acc += db0 * s0 + db1 * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq2s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2S_GRID;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 82) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, so = bo + 74;
          for (let ib = 0; ib < 8; ib++) {
            const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
            const qh = raw[qhO + ib], qo = bo + 2 + ib * 4, sgO = bo + 34 + ib * 4;
            let s0 = 0, s1 = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const go = (raw[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = raw[sgO + l];
              const s = gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                      + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                      + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                      + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              if (l < 2) s0 += s; else s1 += s;
            }
            acc += db0 * s0 + db1 * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq3xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 98) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], sso = bo + 66;
          for (let ib = 0; ib < 8; ib++) {
            const ao = sso + ib * 4;
            const aux = (raw[ao] | (raw[ao + 1] << 8) | (raw[ao + 2] << 16) | (raw[ao + 3] << 24)) >>> 0;
            const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = bo + 2 + ib * 8;
            let s = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const sg = ks[(aux >>> (7 * l)) & 127], g1 = raw[qo + l * 2] * 4, g2 = raw[qo + l * 2 + 1] * 4;
              s += gr[g1] * ((sg & 1) ? -x[xo] : x[xo]) + gr[g1 + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                 + gr[g1 + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[g1 + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                 + gr[g2] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[g2 + 1] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                 + gr[g2 + 2] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[g2 + 3] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
            }
            acc += db * s;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq3s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3S_GRID;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 110) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, sgBase = bo + 74, scO = bo + 106;
          for (let ib = 0; ib < 8; ib += 2) {
            const sc = raw[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
            for (let half = 0; half < 2; half++) {
              const dl = half === 0 ? db1 : db2, qh = raw[qhO + ib + half], qo = bo + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
              let s = 0;
              for (let l = 0; l < 4; l++, xo += 8) {
                const g1 = (raw[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
                const g2 = (raw[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
                const sg = raw[sgO + l];
                s += gr[g1] * ((sg & 1) ? -x[xo] : x[xo]) + gr[g1 + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                   + gr[g1 + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[g1 + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                   + gr[g2] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[g2 + 1] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                   + gr[g2 + 2] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[g2 + 3] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              }
              acc += dl * s;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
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
      _mvMXFP4(W.raw, r, c, x, y);
      return;
    }
    if (W.k === 'nvfp4') {
      _mvNVFP4(W.raw, r, c, x, y, W.scale);
      return;
    }
    if (W.k === 'iq1s') {
      const T = f16tab(), raw = W.raw, nbK = c >> 8, rowB = nbK * 50, G = IQ1S_GRID;
      for (let i = 0; i < r; i++) {
        let acc = 0, bo = i * rowB, xi = 0;
        for (let b = 0; b < nbK; b++, bo += 50) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)];
          for (let ib = 0; ib < 8; ib++) {
            const qh = raw[bo + 34 + ib * 2] | (raw[bo + 35 + ib * 2] << 8);
            const dl = d * (2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125 : 0.125;
            let s1 = 0;
            for (let l = 0; l < 4; l++) {
              const gi = (raw[bo + 2 + ib * 4 + l] | (((qh >> (3 * l)) & 7) << 8)) * 8;
              for (let j = 0; j < 8; j++) s1 += (G[gi + j] + delta) * x[xi++];
            }
            acc += dl * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq1m') {
      const T = f16tab(), raw = W.raw, nbK = c >> 8, rowB = nbK * 56, G = IQ1S_GRID;
      for (let i = 0; i < r; i++) {
        let acc = 0, bo = i * rowB, xi = 0;
        for (let b = 0; b < nbK; b++, bo += 56) {
          const sc0 = raw[bo + 48] | (raw[bo + 49] << 8), sc1 = raw[bo + 50] | (raw[bo + 51] << 8);
          const sc2 = raw[bo + 52] | (raw[bo + 53] << 8), sc3 = raw[bo + 54] | (raw[bo + 55] << 8);
          const d = T[(sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000)];
          for (let ib = 0; ib < 8; ib++) {
            const scv = raw[bo + 48 + (ib >> 1) * 2] | (raw[bo + 49 + (ib >> 1) * 2] << 8);
            const sh = 6 * (ib & 1);
            const dl1 = d * (2 * ((scv >> sh) & 7) + 1), dl2 = d * (2 * ((scv >> (sh + 3)) & 7) + 1);
            const q0 = bo + ib * 4, qh0 = raw[bo + 32 + ib * 2], qh1 = raw[bo + 33 + ib * 2];
            const i0 = (raw[q0] | ((qh0 << 8) & 0x700)) * 8, i1 = (raw[q0 + 1] | ((qh0 << 4) & 0x700)) * 8;
            const i2 = (raw[q0 + 2] | ((qh1 << 8) & 0x700)) * 8, i3 = (raw[q0 + 3] | ((qh1 << 4) & 0x700)) * 8;
            const d0 = (qh0 & 8) ? -0.125 : 0.125, d1 = (qh0 & 0x80) ? -0.125 : 0.125;
            const d2 = (qh1 & 8) ? -0.125 : 0.125, d3 = (qh1 & 0x80) ? -0.125 : 0.125;
            let s1 = 0, s2 = 0;
            for (let j = 0; j < 8; j++) s1 += (G[i0 + j] + d0) * x[xi++];
            for (let j = 0; j < 8; j++) s1 += (G[i1 + j] + d1) * x[xi++];
            for (let j = 0; j < 8; j++) s2 += (G[i2 + j] + d2) * x[xi++];
            for (let j = 0; j < 8; j++) s2 += (G[i3 + j] + d3) * x[xi++];
            acc += dl1 * s1 + dl2 * s2;
          }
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
    if (W.k === 'iq2xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 66, oo = 0; b < nbK; b++, bo += 66) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)];
        for (let ib = 0; ib < 8; ib++) {
          const qo = bo + 2 + ib * 8;
          const aux1 = (raw[qo + 4] | (raw[qo + 5] << 8) | (raw[qo + 6] << 16) | (raw[qo + 7] << 24)) >>> 0;
          const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const go = raw[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
            for (let j = 0; j < 8; j++) out[oo++] = db * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq2xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 74, oo = 0; b < nbK; b++, bo += 74) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], so = bo + 66;
        for (let ib = 0; ib < 8; ib++) {
          const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25, qo = bo + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const qv = raw[qo + l * 2] | (raw[qo + l * 2 + 1] << 8), go = (qv & 511) * 8, sg = ks[qv >> 9], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[oo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq2s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2S_GRID;
      for (let b = 0, bo = i * nbK * 82, oo = 0; b < nbK; b++, bo += 82) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, so = bo + 74;
        for (let ib = 0; ib < 8; ib++) {
          const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qh = raw[qhO + ib], qo = bo + 2 + ib * 4, sgO = bo + 34 + ib * 4;
          for (let l = 0; l < 4; l++) {
            const go = (raw[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = raw[sgO + l], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[oo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq3xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 98, oo = 0; b < nbK; b++, bo += 98) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], sso = bo + 66;
        for (let ib = 0; ib < 8; ib++) {
          const ao = sso + ib * 4;
          const aux = (raw[ao] | (raw[ao + 1] << 8) | (raw[ao + 2] << 16) | (raw[ao + 3] << 24)) >>> 0;
          const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = bo + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const sg = ks[(aux >>> (7 * l)) & 127], g1 = raw[qo + l * 2] * 4, g2 = raw[qo + l * 2 + 1] * 4;
            for (let j = 0; j < 4; j++) out[oo++] = db * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
            for (let j = 0; j < 4; j++) out[oo++] = db * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq3s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3S_GRID;
      for (let b = 0, bo = i * nbK * 110, oo = 0; b < nbK; b++, bo += 110) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, sgBase = bo + 74, scO = bo + 106;
        for (let ib = 0; ib < 8; ib += 2) {
          const sc = raw[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
          for (let half = 0; half < 2; half++) {
            const dl = half === 0 ? db1 : db2, qh = raw[qhO + ib + half], qo = bo + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
            for (let l = 0; l < 4; l++) {
              const g1 = (raw[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
              const g2 = (raw[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
              const sg = raw[sgO + l];
              for (let j = 0; j < 4; j++) out[oo++] = dl * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
              for (let j = 0; j < 4; j++) out[oo++] = dl * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
            }
          }
        }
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
    if (W.k === 'nvfp4') {
      const raw = W.raw, nb = c >> 6, lut = KVALUES_MXFP4, scl = W.scale == null ? 1.0 : W.scale;
      for (let b = 0, bo = i * nb * 36, oo = 0; b < nb; b++, bo += 36, oo += 64) {
        for (let s = 0; s < 4; s++) {
          const d = UE4M3_HALF[raw[bo + s]] * scl, q = bo + 4 + (s << 3), o = oo + (s << 4);
          for (let j = 0; j < 8; j++) { const v = raw[q + j]; out[o + j] = lut[v & 15] * d; out[o + 8 + j] = lut[v >> 4] * d; }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq1s') {
      const T = f16tab(), raw = W.raw, nbK = c >> 8, G = IQ1S_GRID;
      let bo = i * nbK * 50, oo = 0;
      for (let b = 0; b < nbK; b++, bo += 50) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)];
        for (let ib = 0; ib < 8; ib++) {
          const qh = raw[bo + 34 + ib * 2] | (raw[bo + 35 + ib * 2] << 8);
          const dl = d * (2 * ((qh >> 12) & 7) + 1), delta = (qh & 0x8000) ? -0.125 : 0.125;
          for (let l = 0; l < 4; l++) {
            const gi = (raw[bo + 2 + ib * 4 + l] | (((qh >> (3 * l)) & 7) << 8)) * 8;
            for (let j = 0; j < 8; j++) out[oo++] = dl * (G[gi + j] + delta);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq1m') {
      const T = f16tab(), raw = W.raw, nbK = c >> 8, G = IQ1S_GRID;
      let bo = i * nbK * 56, oo = 0;
      for (let b = 0; b < nbK; b++, bo += 56) {
        const sc0 = raw[bo + 48] | (raw[bo + 49] << 8), sc1 = raw[bo + 50] | (raw[bo + 51] << 8);
        const sc2 = raw[bo + 52] | (raw[bo + 53] << 8), sc3 = raw[bo + 54] | (raw[bo + 55] << 8);
        const d = T[(sc0 >> 12) | ((sc1 >> 8) & 0x00f0) | ((sc2 >> 4) & 0x0f00) | (sc3 & 0xf000)];
        for (let ib = 0; ib < 8; ib++) {
          const scv = raw[bo + 48 + (ib >> 1) * 2] | (raw[bo + 49 + (ib >> 1) * 2] << 8);
          const sh = 6 * (ib & 1);
          const dl1 = d * (2 * ((scv >> sh) & 7) + 1), dl2 = d * (2 * ((scv >> (sh + 3)) & 7) + 1);
          const q0 = bo + ib * 4, qh0 = raw[bo + 32 + ib * 2], qh1 = raw[bo + 33 + ib * 2];
          const i0 = (raw[q0] | ((qh0 << 8) & 0x700)) * 8, i1 = (raw[q0 + 1] | ((qh0 << 4) & 0x700)) * 8;
          const i2 = (raw[q0 + 2] | ((qh1 << 8) & 0x700)) * 8, i3 = (raw[q0 + 3] | ((qh1 << 4) & 0x700)) * 8;
          const d0 = (qh0 & 8) ? -0.125 : 0.125, d1 = (qh0 & 0x80) ? -0.125 : 0.125;
          const d2 = (qh1 & 8) ? -0.125 : 0.125, d3 = (qh1 & 0x80) ? -0.125 : 0.125;
          for (let j = 0; j < 8; j++) out[oo++] = dl1 * (G[i0 + j] + d0);
          for (let j = 0; j < 8; j++) out[oo++] = dl1 * (G[i1 + j] + d1);
          for (let j = 0; j < 8; j++) out[oo++] = dl2 * (G[i2 + j] + d2);
          for (let j = 0; j < 8; j++) out[oo++] = dl2 * (G[i3 + j] + d3);
        }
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
      const neoxArch = /^(qwen2|qwen3|qwen3moe|qwen35|qwen3_next|qwen2moe|qwen4\w*|phi3|gemma\w*|plamo\w*|lfm2|lfm2moe|lfm3|granite\w*|gptneox|stablelm|starcoder2|olmo2)$/i.test(arch);
      const rt = g('rope.type');
      const ropeNeox = rt !== undefined ? (rt === 2 || rt === 'neox') : neoxArch;
      const isGemma = /^gemma/i.test(arch);
      const isGemma4 = /^gemma4/i.test(arch);
      const isGpt2 = /^gpt2/i.test(arch);
      const isBert = /^(bert|nomic-bert|jina-bert)/i.test(arch);
      const isRwkv = /^rwkv/i.test(arch);
      const isInkling2 = /^inkling2/i.test(arch);
      const rawH = g('attention.head_count', 'head_count');
      const headsArr = (Array.isArray(rawH) || ArrayBuffer.isView(rawH)) ? Array.from(rawH) : null;
      const heads = headsArr ? Math.max(1, ...headsArr) : numMeta(rawH, 0);
      const rawKv = g('attention.head_count_kv', 'head_count_kv');
      const kvHeadsArr = (Array.isArray(rawKv) || ArrayBuffer.isView(rawKv)) ? Array.from(rawKv) : null;
      const kvHeads = kvHeadsArr ? Math.max(1, ...kvHeadsArr) : numMeta(rawKv, 0);
      const rawSwa = g('attention.sliding_window_pattern');
      const nLayersMeta = numMeta(g('block_count'), 0);
      let swaPattern = null;
      if (Array.isArray(rawSwa) || ArrayBuffer.isView(rawSwa)) swaPattern = Array.from(rawSwa).map(Boolean);
      else if (typeof rawSwa === 'number' && rawSwa > 0 && nLayersMeta > 0) {
        swaPattern = new Array(nLayersMeta);
        for (let li = 0; li < nLayersMeta; li++) swaPattern[li] = (li % rawSwa) < (rawSwa - 1);
      }
      cfg = {
        arch: arch,
        heads: heads,
        headsArr: headsArr,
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
        noRope: isGpt2 || isBert || isRwkv || isInkling2,
        bidirectional: isBert,
        embScale: numMeta(g('embedding_scale'), isGemma ? -1 : 1),
        residualScale: numMeta(g('residual_scale'), 1),
        logitScale: numMeta(g('logit_scale'), 1),
        logitSoftCap: numMeta(g('final_logit_softcapping'), 0),
        act: (isGemma || isGpt2 || isBert) ? 'gelu' : 'silu',
        attnScale: numMeta(g('attention.scale', 'attention_scale'), isGemma4 ? 1.0 : 0),
        ropeDim: numMeta(g('rope.dimension_count'), 0),
        ropeDimSwa: numMeta(g('rope.dimension_count_swa'), 0),
        ropeScalingType: typeof g('rope.scaling.type') === 'string' ? g('rope.scaling.type') : '',
        ropeScalingFactor: numMeta(g('rope.scaling.factor'), 1),
        ropeOrigCtx: numMeta(g('rope.scaling.original_context_length'), 0),
        yarnBetaFast: numMeta(g('rope.scaling.yarn_beta_fast'), 32),
        yarnBetaSlow: numMeta(g('rope.scaling.yarn_beta_slow'), 1),
        yarnExtFactor: numMeta(g('rope.scaling.ext_factor'), 1),
        yarnAttnFactor: numMeta(g('rope.scaling.attn_factor'), 1),
        yarnTruncate: g('rope.scaling.yarn_truncate') !== false,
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
        expertUsed: numMeta(g('expert_used_count'), 0),
        expertWeightsScale: numMeta(g('expert_weights_scale'), 1),
        vocabUnpadded: numMeta(g('vocab_size_unpadded'), 0),
        isInkling2: isInkling2,
        numLoops: numMeta(g('num_loops'), 0),
        loopCoreStart: numMeta(g('loop.core_start'), 0),
        loopCoreEnd: numMeta(g('loop.core_end'), 0),
        loopGateRank: numMeta(g('loop.gate_rank'), 0),
        situBeta: numMeta(g('activation.situ_beta'), 0),
        situLinearBeta: numMeta(g('activation.situ_linear_beta'), 0),
        attnResBlockSize: numMeta(g('attn_res.block_size'), 0),
        relLength: numMeta(g('attention.relative_length'), 0),
        relExtent: numMeta(g('attention.relative_extent'), 0),
        qkClip: numMeta(g('attention.qk_clip'), 0),
        relClip: numMeta(g('attention.relative_clip'), 0),
        logScaleFloor: numMeta(g('attention.log_scale_floor'), 0),
        logScaleAlpha: numMeta(g('attention.log_scale_alpha'), 0),
        hcCount: numMeta(g('hyper_connection.count'), 0),
        hcLowRank: numMeta(g('hyper_connection.low_rank'), 0),
        pleLayers: (Array.isArray(g('ple.layers')) || ArrayBuffer.isView(g('ple.layers'))) ? Array.from(g('ple.layers')).map((v) => v | 0) : null,
        pleNgramSize: numMeta(g('ple.ngram_size'), 0),
        pleHeadsPerNgram: numMeta(g('ple.heads_per_ngram'), 0),
        pleConvKernel: numMeta(g('ple.conv_kernel'), 4),
        pleEosTok: numMeta(g('ple.eos_token_id'), 0),
        pleImgTok: numMeta(g('ple.image_token_id'), 0),
        pleMultipliers: (Array.isArray(g('ple.layer_multipliers')) || ArrayBuffer.isView(g('ple.layer_multipliers'))) ? Array.from(g('ple.layer_multipliers')) : null,
        pleHeadOffsets: (Array.isArray(g('ple.head_offsets')) || ArrayBuffer.isView(g('ple.head_offsets'))) ? Array.from(g('ple.head_offsets')) : null,
        pleHeadVocabs: (Array.isArray(g('ple.head_vocab_sizes')) || ArrayBuffer.isView(g('ple.head_vocab_sizes'))) ? Array.from(g('ple.head_vocab_sizes')) : null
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
      const vu = (mt && mt.cfg && mt.cfg.vocabUnpadded > 0 && mt.cfg.vocabUnpadded <= emb.shape[0]) ? mt.cfg.vocabUnpadded : emb.shape[0];
      const tk = mkTokAuto(m, mt, vu);
      return tk && (tk.n === emb.shape[0] || tk.n === vu) ? tk : null;
    } catch (e) { return null; }
  };
  /* 複素フェーザ漸化式 RoPE テーブル生成 (trig 呼出を O(ctx*half) -> O(half) に削減、64歩毎再正規化 + YaRN スケーリング対応) */
  const _buildRope = (ctx, hd, theta, ropeFreqs, ropeDim, yarnCfg) => {
    const rotDim = (ropeDim > 0 && ropeDim < hd) ? ropeDim : hd;
    const half = rotDim >> 1, cos = new Float32Array(ctx * half), sin = new Float32Array(ctx * half);
    const freqBase = theta || 10000;
    const invBase = Math.log(freqBase) * (-2 / rotDim);
    const useYarn = !!(yarnCfg && yarnCfg.type === 'yarn' && yarnCfg.factor > 1);
    let yLow = 0, yHigh = rotDim - 1, yFreqScale = 1, yExt = 0, yMscale = 1;
    if (useYarn) {
      yFreqScale = 1 / yarnCfg.factor;
      yExt = yarnCfg.extFactor !== undefined ? yarnCfg.extFactor : 1;
      const origCtx = yarnCfg.origCtx > 0 ? yarnCfg.origCtx : 4096;
      const bFast = yarnCfg.betaFast || 32, bSlow = yarnCfg.betaSlow || 1;
      const logBase2 = 2 * Math.log(freqBase);
      yLow = (rotDim * Math.log(origCtx / (bFast * 2 * Math.PI))) / logBase2;
      yHigh = (rotDim * Math.log(origCtx / (bSlow * 2 * Math.PI))) / logBase2;
      if (yarnCfg.truncate) { yLow = Math.floor(yLow); yHigh = Math.ceil(yHigh); }
      yLow = Math.max(0, yLow);
      yHigh = Math.min(rotDim - 1, yHigh);
      yMscale = yarnCfg.attnFactor || 1;
      if (yExt !== 0) yMscale *= 1.0 + 0.1 * Math.log(yarnCfg.factor);
    }
    for (let i = 0; i < half; i++) {
      const rf = (ropeFreqs && i < ropeFreqs.length && ropeFreqs[i] > 0) ? ropeFreqs[i] : 1;
      let omega = Math.exp(i * invBase) / rf;
      if (useYarn) {
        const omegaInterp = omega * yFreqScale;
        if (yExt !== 0) {
          const y = (i - yLow) / Math.max(0.001, yHigh - yLow);
          const rampMix = (1 - Math.min(1, Math.max(0, y))) * yExt;
          omega = omegaInterp * (1 - rampMix) + omega * rampMix;
        } else {
          omega = omegaInterp;
        }
      }
      const dc = Math.cos(omega), ds = Math.sin(omega);
      let c = 1, s = 0;
      for (let t = 0, off = i; t < ctx; t++, off += half) {
        cos[off] = c * yMscale; sin[off] = s * yMscale;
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
    const V_unpad = (cfg.vocabUnpadded > 0 && cfg.vocabUnpadded <= V) ? cfg.vocabUnpadded : V;
    const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H;
    const hd = cfg.keyLen || (D / H), kvDim = H_kv * hd;
    const lim = limits();
    const maxCtx = (opts && typeof opts.ctx === 'number' && opts.ctx >= 16) ? opts.ctx : lim.ctx;
    const ctx = Math.min(maxCtx, Math.max(16, cfg.ctx || 512));
    const tok = mkTokAuto(m, mt, V_unpad);
    if (!tok || (tok.n !== V && tok.n !== V_unpad)) return bad('tokenizer');
    const yarnCfg = (cfg.ropeScalingType === 'yarn' && cfg.ropeScalingFactor > 1) ? {
      type: 'yarn', factor: cfg.ropeScalingFactor, origCtx: cfg.ropeOrigCtx || 4096,
      betaFast: cfg.yarnBetaFast || 32, betaSlow: cfg.yarnBetaSlow || 1,
      extFactor: cfg.yarnExtFactor !== undefined ? cfg.yarnExtFactor : 1,
      attnFactor: cfg.yarnAttnFactor || 1, truncate: cfg.yarnTruncate !== false
    } : null;
    const rMain = _buildRope(ctx, hd, cfg.theta || 10000, ropeFreqs, cfg.ropeDim || 0, yarnCfg);
    const hasSwa = blk.some((b) => b.swa);
    const swaHd = cfg.keyLenSwa || hd;
    const rSwa = (hasSwa && (swaHd !== hd || (cfg.thetaSwa && cfg.thetaSwa !== cfg.theta) || yarnCfg)) ? _buildRope(ctx, swaHd, cfg.thetaSwa || 10000, null, cfg.ropeDimSwa || 0, null) : null;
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
    const hcCount = cfg.hcCount > 1 ? (cfg.hcCount | 0) : 0;
    const hcLowRank = cfg.hcLowRank > 0 ? (cfg.hcLowRank | 0) : 0;
    const q4Ple = (cfg.pleNgramSize >= 2 && cfg.pleHeadsPerNgram > 0 && cfg.pleMultipliers && cfg.pleHeadOffsets && cfg.pleHeadVocabs) ? {
      layers: new Set(cfg.pleLayers || []),
      ngramSize: cfg.pleNgramSize | 0,
      headsPerNgram: cfg.pleHeadsPerNgram | 0,
      nHeads: ((cfg.pleNgramSize | 0) - 1) * (cfg.pleHeadsPerNgram | 0),
      headDim: cfg.pleDim || 128,
      convKernel: cfg.pleConvKernel || 4,
      eosTok: cfg.pleEosTok | 0,
      imgTok: (cfg.pleImgTok || cfg.pleEosTok) | 0,
      multipliers: cfg.pleMultipliers.map((v) => BigInt(Math.trunc(Number(v)))),
      headOffsets: cfg.pleHeadOffsets.map((v) => Math.trunc(Number(v))),
      headVocabs: cfg.pleHeadVocabs.map((v) => BigInt(Math.trunc(Number(v))))
    } : null;
    const inkling2 = cfg.isInkling2 ? {
      nPhys: L,
      nPasses: cfg.numLoops >= 2 ? (cfg.numLoops | 0) : 1,
      coreStart: cfg.loopCoreStart | 0,
      coreEnd: cfg.loopCoreEnd | 0,
      gateRank: cfg.loopGateRank | 0,
      nSlots: (cfg.numLoops >= 2 && cfg.loopCoreEnd > cfg.loopCoreStart) ? (L + (cfg.numLoops - 1) * (cfg.loopCoreEnd - cfg.loopCoreStart)) : L,
      nConv: cfg.shortconvLCache || 4,
      nRel: cfg.relLength || 16,
      relExtent: cfg.relExtent || 1024,
      swa: cfg.slidingWindow || 1024,
      qkClip: cfg.qkClip || 22.6274166,
      relClip: cfg.relClip || 8,
      logScaleFloor: cfg.logScaleFloor || 8192,
      logScaleAlpha: cfg.logScaleAlpha || 0.1,
      blockSize: cfg.attnResBlockSize || 6,
      situBeta: cfg.situBeta || 4,
      situLinearBeta: cfg.situLinearBeta || 25,
      expScale: cfg.expertWeightsScale || 1,
      tokNorm: extras.tokNorm || null,
      outResQuery: extras.outResQuery || null,
      loopLayers: extras.loopLayers || null
    } : null;
    return {
      ok: true, arch: cfg.arch || 'llama', V: V, V_unpad: V_unpad, D: D, L: L, H: H, H_kv: H_kv, kvDim: kvDim, maxQDim: maxQDim, maxKvDim: maxKvDim, hd: hd, FF: FF, ctx: ctx,
      eps: cfg.eps || 1e-5, ropeNeox: ropeNeox, ropeDim: cfg.ropeDim || 0, ropeDimSwa: cfg.ropeDimSwa || 0, noRope: !!cfg.noRope, bidirectional: !!cfg.bidirectional,
      embScale: embScale, residualScale: residualScale, logitScale: logitScale, logitSoftCap: logitSoftCap,
      act: cfg.act || 'silu', attnScale: cfg.attnScale || 0, vNorm: !!cfg.vNorm, kvSrcMap: kvSrcMap,
      hcCount: hcCount, hcLowRank: hcLowRank, hcHead: extras.hcHead || null, q4Ple: q4Ple, inkling2: inkling2,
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
      const subT = { name: t3.name + '.' + e, dtype: t3.dtype, shape: [r, c], n: r * c, off: baseOff + e * expBytes, nbytes: expBytes, _u8: u8, run: true };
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
      /* GPT-2 / BERT / PLaMo-3 融合 QKV アテンション層 */
      b.qkv = dnQkv; b.qkvB = F1(p + 'attn_qkv.bias', dnQkv.r);
      b.o = W(p + 'attn_output'); b.ob = F1(p + 'attn_output.bias', D);
      if (!b.o) return null;
      const qn = F1(p + 'attn_q_norm.weight', lhd), kn = F1(p + 'attn_k_norm.weight', lhd);
      if (qn) b.qn = qn; if (kn) b.kn = kn;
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
      const fusedSwiglu = !b.g && b.u.c === D && b.d.r === D && b.u.r === b.d.c * 2;
      if (fusedSwiglu) b.fusedSwiglu = true;
      else if (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r) return null;
    }
    const pan = hasFfnNorm ? (F1(p + 'post_attention_norm.weight', D) || F1(p + 'post_attention_norm', D)) : null;
    const pfn = F1(p + 'post_ffw_norm.weight', D) || F1(p + 'post_ffw_norm', D), lsc = F1(p + 'layer_output_scale.weight', 1);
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
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.hc_attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
      if (!L || L > 128) return bad('shape:blocks');
      const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H, hd = cfg.keyLen || (D / H);
      if (!Number.isInteger(hd) || hd % 2 || H % H_kv) return bad('shape:heads');
      const hm = _parseHadamard(m);
      const W = (n) => { const t = tens(m, n + '.weight'); if (!t) return null; const qm = qmatFrom(m, t, tens(m, n + '.scale')); return hm ? hm.attach(qm, t.name) : qm; };
      const N = (n) => { const t = tens(m, n + '.weight'); if (!t || t.n !== D) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const F1 = (n, len) => { const t = tens(m, n); if (!t || (len && t.n !== len)) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const BIAS = (n, len) => { const t = tens(m, n + '.bias'); if (!t) return null; if (t.n !== len) return false; const f = toF32(m, t); return f ? Float32Array.from(f) : false; };
      const hcDim = cfg.hcCount > 1 ? cfg.hcCount * D : 0;
      const hcHead = (hcDim > 0 && tens(m, 'output_hc_norm.weight')) ? { norm: F1('output_hc_norm.weight', hcDim), down: W('output_hc_down'), up: W('output_hc_up') } : null;
      const E = W('token_embd'), nf = hcHead ? null : N('output_norm'); if (!E || (!nf && !(hcHead && hcHead.norm && hcHead.down && hcHead.up))) return bad('weights');
      const O = tens(m, 'output.weight') ? W('output') : E;
      if (!O) return bad('weights:output');
      const blk = [];
      let FF = 0;
      for (let i = 0; i < L; i++) {
        const b = _loadBlockSync(m, cfg, i, D, H, H_kv, hd, W, N, F1, BIAS);
        if (!b) return bad('weights:blk.' + i);
        if (b.moe) { for (const ex of b.moe.experts) FF = Math.max(FF, ex.g.r); if (b.moe.shared) FF = Math.max(FF, b.moe.shared.g.r); }
        else if (b.rwkv) FF = Math.max(FF, b.rwkv.ckW.r);
        else if (b.u) FF = Math.max(FF, b.fusedSwiglu ? b.d.c : b.u.r);
        blk.push(b);
      }
      const ropeFreqs = F1('rope_freqs.weight', 0);
      const pleE = W('per_layer_token_embd'), pleProj = W('per_layer_model_proj'), pleNorm = F1('per_layer_proj_norm.weight', 0);
      const extras = { hcHead: hcHead, nfB: F1('output_norm.bias', D), posEmb: F1('position_embd.weight', 0), embNormW: F1('token_embd_norm.weight', D), embNormB: F1('token_embd_norm.bias', D), pleE: pleE, pleProj: pleProj, pleNorm: pleNorm };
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
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.hc_attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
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
      const paintYield = () => new Promise((r) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(() => r()) : setTimeout(r, 0)));
      const totalFileBytes = (m.source && m.source.byteLength) || 0;
      const pleTableBytes = (tens(m, 'per_layer_token_embd.weight') && tens(m, 'per_layer_token_embd.weight').nbytes) || 0;
      const hasSepOut = !!tens(m, 'output.weight');
      const streamEmb = !!(m.source && hasSepOut && emb.nbytes > 32 * 1024 * 1024);
      let totalExpBytes = 0;
      for (let ti = 0; ti < (m.tensors ? m.tensors.length : 0); ti++) {
        const tt = m.tensors[ti];
        if (tt && tt.shape && tt.shape.length === 3 && tt.name.endsWith('_exps.weight')) totalExpBytes += (tt.nbytes || 0);
      }
      const sparseExperts = !!(m.source && cfg.expertCount >= 32 && totalExpBytes > 256 * 1024 * 1024 && !(opts && opts.eagerExperts === true));
      const effModelBytes = Math.max(0, totalFileBytes - pleTableBytes - (streamEmb ? emb.nbytes : 0) - (sparseExperts ? totalExpBytes : 0));
      const devMemGB = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 0;
      const lazyThreshold = devMemGB >= 8 ? 2560 * 1024 * 1024 : 1536 * 1024 * 1024;
      const streamGpu = (opts && opts.gpu && opts.gpu.kind === 'webgpu' && typeof opts.gpu.preuploadWeight === 'function') ? opts.gpu : null;
      const gpuOffloadLayers = !!(streamGpu && isBrowser && effModelBytes > lazyThreshold && effModelBytes <= 24 * 1024 * 1024 * 1024 && !(opts && opts.lazyLayers === true));
      const lazyLayers = (opts && opts.lazyLayers !== undefined) ? !!opts.lazyLayers : (!gpuOffloadLayers && isBrowser && effModelBytes > lazyThreshold);
      const hcDim = cfg.hcCount > 1 ? cfg.hcCount * D : 0;
      const hasHcHead = hcDim > 0 && !!tens(m, 'output_hc_norm.weight');
      let E = null;
      if (streamEmb) {
        /* 巨大 token_embd (例: 1GB F16 / 278MB PTQ1_0) は RAM に展開せず 1トークン 1行のみゼロRAM直読み */
        const embRowB = emb.nbytes / emb.shape[0];
        const embSubT = { name: emb.name, dtype: emb.dtype, shape: [1, D], n: D, off: 0, nbytes: embRowB, _u8: null, run: true };
        const embWrap = { ok: true, u8: null, by: { [emb.name]: embSubT }, _ownedRaw: true };
        const embReadRow = async (tokId, outF64) => {
          const raw = await m.source.readSlice(emb.off + tokId * embRowB, embRowB);
          embSubT._u8 = raw; embWrap.u8 = raw;
          const qm = qmatFrom(embWrap, embSubT, null);
          if (qm) { if (hm) hm.attach(qm, emb.name); rowOf(qm, 0, outF64); }
        };
        E = { k: 'stream', r: emb.shape[0], c: D, _readRow: embReadRow };
      }
      const [eLoaded, nf, hcHeadNorm, hcHeadDown, hcHeadUp, inkTokNorm, inkOutResQ, inkLoopResQ, inkLoopKvResQ] = await Promise.all([
        streamEmb ? null : readW('token_embd'),
        hasHcHead ? null : readN('output_norm'),
        hasHcHead ? readF1('output_hc_norm.weight', hcDim) : null,
        hasHcHead ? readW('output_hc_down') : null,
        hasHcHead ? readW('output_hc_up') : null,
        cfg.isInkling2 ? readF1('token_embd_norm.weight', D) : null,
        cfg.isInkling2 ? readF1('output_res_query.weight', D) : null,
        cfg.isInkling2 ? readF1('loop_res_query.weight', 0) : null,
        cfg.isInkling2 ? readF1('loop_kv_res_query.weight', 0) : null
      ]);
      if (!streamEmb) E = eLoaded;
      const hcHead = hasHcHead ? { norm: hcHeadNorm, down: hcHeadDown, up: hcHeadUp } : null;
      if (!E || (!nf && !(hcHead && hcHead.norm && hcHead.down && hcHead.up))) return bad('weights');
      if (isBrowser) await paintYield();
      const O = hasSepOut ? await readW('output') : E;
      if (!O) return bad('weights:output');
      if (isBrowser) await paintYield();
      const loadOneLayer = async (i) => {
        const p = 'blk.' + i + '.';
        const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
        const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
        const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
        const lqDim = H * lhd, lkvDim = lHkv * lhd;
        const hasHc = hcDim > 0 && !!tens(m, p + 'hc_attn_norm.weight');
        const hasFfnNorm = !!tens(m, p + 'ffn_norm.weight');
        const inkFullAttn = !!(cfg.isInkling2 && !swa && !tens(m, p + 'attn_norm.weight'));
        const [n1, n2, scIn, ssmIn, dnQkv, dnQkvGate] = await Promise.all([
          (hasHc || inkFullAttn) ? null : readN(p + 'attn_norm'),
          hasHc ? null : (hasFfnNorm ? readN(p + 'ffn_norm') : readN(p + 'post_attention_norm')),
          readW(p + 'shortconv.in_proj'),
          readW(p + 'ssm_in'),
          readW(p + 'attn_qkv'),
          readW(p + 'attn_qkv_gate')
        ]);
        const b = { n1: n1, n2: n2, swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
        if (hasHc) {
          const [haN, haDI, haD, haI, haU, hfN, hfDI, hfD, hfI, hfU] = await Promise.all([
            readF1(p + 'hc_attn_norm.weight', hcDim), readW(p + 'hc_attn_down_inject'), readW(p + 'hc_attn_down'), readW(p + 'hc_attn_inject'), readW(p + 'hc_attn_up'),
            readF1(p + 'hc_ffn_norm.weight', hcDim), readW(p + 'hc_ffn_down_inject'), readW(p + 'hc_ffn_down'), readW(p + 'hc_ffn_inject'), readW(p + 'hc_ffn_up')
          ]);
          if (!haN || !haU || (!haDI && (!haD || !haI)) || !hfN || !hfU || (!hfDI && (!hfD || !hfI))) return bad('weights:' + p + 'hc');
          b.hcAttn = { norm: haN, downInject: haDI, down: haD, inject: haI, up: haU };
          b.hcFfn = { norm: hfN, downInject: hfDI, down: hfD, inject: hfI, up: hfU };
        } else if ((!b.n1 && !inkFullAttn) || !b.n2) return bad('weights:' + p);
        if (cfg.isInkling2) {
          const [qInpN, kInpN, vInpN, kConvP, vConvP, qClip, sinkProj, relW, relBias, relClip, kConv, vConv, apConv, fpConv, aResQ, fResQ] = await Promise.all([
            inkFullAttn ? readN(p + 'attn_q_inp_norm') : null,
            inkFullAttn ? readN(p + 'attn_k_inp_norm') : null,
            inkFullAttn ? readN(p + 'attn_v_inp_norm') : null,
            inkFullAttn ? readW(p + 'attn_k_conv_proj') : null,
            inkFullAttn ? readW(p + 'attn_v_conv_proj') : null,
            readF1(p + 'attn_q_clip.weight', 0),
            readW(p + 'attn_sink_proj'),
            readW(p + 'attn_rel'),
            readF1(p + 'attn_rel_bias.weight', 0),
            readF1(p + 'attn_rel_clip.weight', 0),
            readF1(p + 'attn_k_conv.weight', 0),
            readF1(p + 'attn_v_conv.weight', 0),
            readF1(p + 'attn_post_conv.weight', 0),
            readF1(p + 'ffn_post_conv.weight', 0),
            i > 0 ? readF1(p + 'attn_res_query.weight', 0) : null,
            readF1(p + 'ffn_res_query.weight', D)
          ]);
          b.ink = {
            qInpN: qInpN, kInpN: kInpN, vInpN: vInpN, kConvProj: kConvP, vConvProj: vConvP,
            qClip: qClip, sinkProj: sinkProj, rel: relW, relBias: relBias, relClip: relClip,
            kConv: kConv, vConv: vConv, attnPostConv: apConv, ffnPostConv: fpConv,
            attnResQ: aResQ, ffnResQ: fResQ, loop: null
          };
          if (cfg.numLoops >= 2 && i >= cfg.loopCoreStart && i < cfg.loopCoreEnd) {
            const ci = i - cfg.loopCoreStart;
            const pref = tens(m, p + 'loop_q_ctrl_down.weight')
              ? ['loop_q_ctrl_', 'loop_k_ctrl_', 'loop_v_ctrl_', 'loop_ffn_ctrl_']
              : ['loop_attn_', 'loop_k_', 'loop_v_', 'loop_mlp_'];
            const [msgQRaw, d0, g0, f0, d1, g1, f1, d2, g2, f2, d3, g3, f3] = await Promise.all([
              readF1(p + 'loop_msg_query.weight', 4 * D),
              readW(p + pref[0] + 'down'), readW(p + pref[0] + 'gain'), readW(p + pref[0] + 'forget'),
              readW(p + pref[1] + 'down'), readW(p + pref[1] + 'gain'), readW(p + pref[1] + 'forget'),
              readW(p + pref[2] + 'down'), readW(p + pref[2] + 'gain'), readW(p + pref[2] + 'forget'),
              readW(p + pref[3] + 'down'), readW(p + pref[3] + 'gain'), readW(p + pref[3] + 'forget')
            ]);
            let msgQ = msgQRaw;
            if (!msgQ && inkLoopResQ && inkLoopKvResQ && inkLoopResQ.length >= (2 * ci + 2) * D && inkLoopKvResQ.length >= (2 * ci + 2) * D) {
              msgQ = new Float32Array(4 * D);
              msgQ.set(inkLoopResQ.subarray((2 * ci) * D, (2 * ci + 1) * D), 0);
              msgQ.set(inkLoopKvResQ.subarray((2 * ci) * D, (2 * ci + 1) * D), D);
              msgQ.set(inkLoopKvResQ.subarray((2 * ci + 1) * D, (2 * ci + 2) * D), 2 * D);
              msgQ.set(inkLoopResQ.subarray((2 * ci + 1) * D, (2 * ci + 2) * D), 3 * D);
            }
            b.ink.loop = { msgQ: msgQ, down: [d0, d1, d2, d3], gain: [g0, g1, g2, g3], forget: [f0, f1, f2, f3] };
          }
        }
        if (tens(m, p + 'ple_key.weight')) {
          const [pk, pv, pnk, pnq, pnc, pconv] = await Promise.all([
            readW(p + 'ple_key'), readW(p + 'ple_value'),
            readF1(p + 'ple_norm_key.weight', hcDim), readF1(p + 'ple_norm_query.weight', hcDim),
            readF1(p + 'ple_norm_conv.weight', hcDim), readF1(p + 'ple_conv1d.weight', 0)
          ]);
          if (pk && pv && pnk && pnq && pnc && pconv) {
            b.q4Ple = { key: pk, val: pv, normKey: pnk, normQuery: pnq, normConv: pnc, conv: pconv, kern: cfg.pleConvKernel || 4, dil: cfg.pleNgramSize || 3 };
          }
        }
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
        } else if ((dnQkv || dnQkvGate) && tens(m, p + 'ssm_a')) {
          const ssmConvT = tens(m, p + 'ssm_conv1d.weight');
          const [ssmOut, ssmConv, ssmA, dtBias, alphaW, betaW, betaAlphaW, ssmNorm, gateW] = await Promise.all([
            readW(p + 'ssm_out'), ssmConvT ? readF1(ssmConvT.name, 0) : null, readF1(p + 'ssm_a', 0), readF1(p + 'ssm_dt.bias', 0),
            readW(p + 'ssm_alpha'), readW(p + 'ssm_beta'), readW(p + 'ssm_beta_alpha'), readF1(p + 'ssm_norm.weight', 0), readW(p + 'attn_gate')
          ]);
          if (!ssmOut || !ssmA) return bad('weights:' + p + 'deltanet');
          const nHeads = ssmA.length, dOut = ssmOut.c, dv = (dOut / nHeads) | 0;
          const qkvDim = dnQkvGate ? (dnQkvGate.r - dOut) : dnQkv.r;
          const qkPerSide = (qkvDim - dOut) >> 1;
          const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
          const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
          const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
          b.deltanet = { qkv: dnQkv, qkvz: dnQkvGate, qkvDim: qkvDim, conv: ssmConv, ssmA: ssmA, dtBias: dtBias, alpha: alphaW, beta: betaW, betaAlpha: betaAlphaW, norm: ssmNorm, outProj: ssmOut, gate: gateW, sigmoidGate: !!(dnQkvGate || cfg.arch === 'qwen4exp'), nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv };
          b.kvDim = 0;
        } else if (dnQkv && !tens(m, p + 'ssm_a')) {
          /* GPT-2 / BERT / PLaMo-3 融合 QKV アテンション層 */
          const [qkvB, bo, ob, qn, kn] = await Promise.all([
            readF1(p + 'attn_qkv.bias', dnQkv.r),
            readW(p + 'attn_output'),
            readF1(p + 'attn_output.bias', D),
            readF1(p + 'attn_q_norm.weight', lhd),
            readF1(p + 'attn_k_norm.weight', lhd)
          ]);
          if (!bo) return bad('weights:' + p + 'qkv');
          b.qkv = dnQkv; if (qkvB) b.qkvB = qkvB;
          b.o = bo; if (ob) b.ob = ob;
          if (qn) b.qn = qn; if (kn) b.kn = kn;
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
          const guExpsT = tens(m, p + 'ffn_gate_up_exps.weight');
          const gExpsT = tens(m, p + 'ffn_gate_exps.weight'), uExpsT = tens(m, p + 'ffn_up_exps.weight'), dExpsT = tens(m, p + 'ffn_down_exps.weight');
          const [expProbsB, guScale, dScale] = await Promise.all([
            readF1(p + 'exp_probs_b.bias', nExp),
            guExpsT ? readF1(p + 'ffn_gate_up_exps.scale', nExp) : null,
            dExpsT ? readF1(p + 'ffn_down_exps.scale', nExp) : null
          ]);
          let lazyExps = null;
          if (sparseExperts && guExpsT && dExpsT && guExpsT.shape.length === 3 && guExpsT.shape[0] === nExp) {
            layerFF = Math.max(layerFF, guExpsT.shape[1] >> 1);
            const guExpB = guExpsT.nbytes / nExp, dExpB = dExpsT.nbytes / nExp;
            const expBudget = (opts && opts.lowMem) ? 1024 * 1024 * 1024 : (isBrowser ? (devMemGB > 0 && devMemGB <= 4 ? 1024 * 1024 * 1024 : 3072 * 1024 * 1024) : 6144 * 1024 * 1024);
            const autoCap = Math.max(8, Math.min(64, Math.floor(expBudget / Math.max(1, L * (guExpB + dExpB)))));
            lazyExps = {
              guT: guExpsT, dT: dExpsT, guScale: guScale, dScale: dScale,
              guExpBytes: guExpB, dExpBytes: dExpB,
              source: m.source, hm: hm, cache: new Map(), maxCache: autoCap, lowMem: !!(opts && opts.lowMem), isBrowser: isBrowser
            };
          } else if (guExpsT && dExpsT && guExpsT.shape.length === 3) {
            const [guRaw, dRaw] = await Promise.all([m.readTensor(guExpsT.name), m.readTensor(dExpsT.name)]);
            const guArr = guRaw ? _slice3DExps(m, guExpsT, guRaw, nExp, hm) : null;
            const dArr = dRaw ? _slice3DExps(m, dExpsT, dRaw, nExp, hm) : null;
            if (!guArr || !dArr) return bad('weights:' + p + 'exps');
            for (let e = 0; e < nExp; e++) {
              if (guScale) guArr[e].scale = guScale[e];
              if (dScale) dArr[e].scale = dScale[e];
              layerFF = Math.max(layerFF, guArr[e].r >> 1);
              experts.push({ gu: guArr[e], d: dArr[e] });
            }
          } else if (sparseExperts && gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3 && gExpsT.shape[0] === nExp) {
            layerFF = Math.max(layerFF, gExpsT.shape[1]);
            const gExpB = gExpsT.nbytes / nExp, uExpB = uExpsT.nbytes / nExp, dExpB = dExpsT.nbytes / nExp;
            const expBudget = (opts && opts.lowMem) ? 1024 * 1024 * 1024 : (isBrowser ? (devMemGB > 0 && devMemGB <= 4 ? 1024 * 1024 * 1024 : 3072 * 1024 * 1024) : 6144 * 1024 * 1024);
            const autoCap = Math.max(8, Math.min(64, Math.floor(expBudget / Math.max(1, L * (gExpB + uExpB + dExpB)))));
            lazyExps = {
              gT: gExpsT, uT: uExpsT, dT: dExpsT,
              gExpBytes: gExpB, uExpBytes: uExpB, dExpBytes: dExpB,
              source: m.source, hm: hm, cache: new Map(), maxCache: autoCap, lowMem: !!(opts && opts.lowMem), isBrowser: isBrowser
            };
          } else if (gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3) {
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
          const [shg, shu, shd, shGateW] = await Promise.all([readW(p + 'ffn_gate_shexp'), readW(p + 'ffn_up_shexp'), readW(p + 'ffn_down_shexp'), readF1(p + 'ffn_gate_inp_shexp.weight', D)]);
          b.moe = { router: router, nExp: nExp, topK: topK, experts: experts, lazyExps: lazyExps, expProbsB: expProbsB, fusedGateUp: !!guExpsT, shared: (shg && shu && shd) ? { g: shg, u: shu, d: shd, gateW: shGateW } : null };
          if (shg) layerFF = Math.max(layerFF, shg.r);
        } else {
          const [bg, bu, bd] = await Promise.all([readW(p + 'ffn_gate'), readW(p + 'ffn_up'), readW(p + 'ffn_down')]);
          b.g = bg; b.u = bu; b.d = bd;
          if (!b.u || !b.d) return bad('weights:' + p + 'ffn');
          const fusedSwiglu = !b.g && b.u.c === D && b.d.r === D && b.u.r === b.d.c * 2;
          if (fusedSwiglu) b.fusedSwiglu = true;
          layerFF = Math.max(layerFF, fusedSwiglu ? b.d.c : b.u.r);
          if (b.g && (b.g.c !== D || b.u.r !== b.g.r)) return bad('shape:' + p + 'ffn');
          if (!fusedSwiglu && (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r)) return bad('shape:' + p + 'ffn');
        }
        const [pan, pfn, lsc, pleGate, pleProj, plePostNorm] = await Promise.all([
          hasFfnNorm ? (tens(m, p + 'post_attention_norm.weight') ? readF1(p + 'post_attention_norm.weight', D) : readF1(p + 'post_attention_norm', D)) : null,
          tens(m, p + 'post_ffw_norm.weight') ? readF1(p + 'post_ffw_norm.weight', D) : readF1(p + 'post_ffw_norm', D),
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
          } else if ((tens(m, p + 'attn_qkv.weight') || tens(m, p + 'attn_qkv_gate.weight')) && tens(m, p + 'ssm_a')) {
            const dnQkvT = tens(m, p + 'attn_qkv.weight'), dnQkvGateT = tens(m, p + 'attn_qkv_gate.weight');
            const ssmOutT = tens(m, p + 'ssm_out.weight'), ssmAT = tens(m, p + 'ssm_a'), ssmConvT = tens(m, p + 'ssm_conv1d.weight'), gateT = tens(m, p + 'attn_gate.weight'), baT = tens(m, p + 'ssm_beta_alpha.weight');
            const nHeads = ssmAT.n, dOut = ssmOutT ? ssmOutT.shape[1] : D, dv = (dOut / nHeads) | 0;
            const qkvDim = dnQkvGateT ? (dnQkvGateT.shape[0] - dOut) : dnQkvT.shape[0];
            const qkPerSide = (qkvDim - dOut) >> 1;
            const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
            const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
            const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
            stub.deltanet = { nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv, qkvDim: qkvDim, qkv: dnQkvT ? { r: dnQkvT.shape[0], c: dnQkvT.shape[1] } : null, qkvz: dnQkvGateT ? { r: dnQkvGateT.shape[0], c: dnQkvGateT.shape[1] } : null, betaAlpha: baT ? { r: baT.shape[0], c: baT.shape[1] } : null, outProj: { r: ssmOutT ? ssmOutT.shape[0] : D, c: dOut }, gate: gateT ? { r: gateT.shape[0], c: gateT.shape[1] } : null };
            stub.kvDim = 0;
          }
          const gT = tens(m, p + 'ffn_gate.weight') || tens(m, p + 'ffn_gate.0.weight') || tens(m, p + 'ffn_gate_exps.weight') || tens(m, p + 'ffn_gate_up_exps.weight');
          if (gT) {
            if (gT.shape.length === 2) FF = Math.max(FF, gT.shape[0]);
            else if (gT.shape.length === 3) FF = Math.max(FF, gT.name.endsWith('ffn_gate_up_exps.weight') ? (gT.shape[1] >> 1) : gT.shape[1]);
          } else {
            const dT = tens(m, p + 'ffn_down.weight');
            if (dT && dT.shape.length === 2) FF = Math.max(FF, dT.shape[1]);
          }
          blk.push(stub);
        }
        if (onProg) onProg({ layer: L, totalLayers: L, pct: 100 });
        const [ropeFreqs, pleProj, pleNorm] = await Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
        const pleET = tens(m, 'per_layer_token_embd.weight');
        const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? async (tokId, outF64) => {
          const rowB = pleET.nbytes / pleET.shape[0];
          const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
          const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: raw, run: true };
          const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
          if (qm) rowOf(qm, 0, outF64);
        } : null;
        const outM = _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { hcHead: hcHead, pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm, tokNorm: inkTokNorm, outResQuery: inkOutResQ });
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
        const up = (W) => { if (W && _isGpuMat(W) && W.r * W.c >= 2097152 && streamGpu.preuploadWeight(W)) { W.raw = null; W.q = null; W.s = null; W.w = null; W._gpuOnly = true; } };
        up(b.q); up(b.k); up(b.v); up(b.o); up(b.attnGate); up(b.g); up(b.u); up(b.d); up(b.pleGate); up(b.pleProj);
        /* 小規模行列 (<2M ops: router / rel / sinkProj / convProj / hc down/inject / deltanet alpha/beta) は CPU 即時実行用に RAM 保持 */
        if (b.hcAttn) { up(b.hcAttn.downInject); up(b.hcAttn.up); }
        if (b.hcFfn) { up(b.hcFfn.downInject); up(b.hcFfn.up); }
        if (b.q4Ple) { up(b.q4Ple.key); up(b.q4Ple.val); }
        if (b.deltanet) { up(b.deltanet.qkv); up(b.deltanet.qkvz); up(b.deltanet.outProj); up(b.deltanet.gate); }
        if (b.shortconv) { up(b.shortconv.inProj); up(b.shortconv.outProj); }
        if (b.mamba2) { up(b.mamba2.inProj); up(b.mamba2.outProj); }
        if (b.moe) {
          if (b.moe.shared) { up(b.moe.shared.g); up(b.moe.shared.u); up(b.moe.shared.d); }
        }
      };
      if (gpuOffloadLayers && streamGpu) {
        if (O !== E && _isGpuMat(O) && streamGpu.preuploadWeight(O)) { O.raw = null; O.q = null; O.s = null; O.w = null; O._gpuOnly = true; }
        else streamGpu.preuploadWeight(O);
        if (hcHead) {
          if (hcHead.down && _isGpuMat(hcHead.down) && streamGpu.preuploadWeight(hcHead.down)) { hcHead.down.raw = null; hcHead.down.q = null; hcHead.down.s = null; hcHead.down.w = null; hcHead.down._gpuOnly = true; }
          if (hcHead.up && _isGpuMat(hcHead.up) && streamGpu.preuploadWeight(hcHead.up)) { hcHead.up.raw = null; hcHead.up.q = null; hcHead.up.s = null; hcHead.up.w = null; hcHead.up._gpuOnly = true; }
        }
      }
      const auxP = Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
      let nextLayerP = L > 0 ? loadOneLayer(0) : null;
      for (let i = 0; i < L; i++) {
        if (opts && typeof opts.isAborted === 'function' && opts.isAborted()) {
          if (streamGpu && typeof streamGpu.clearCache === 'function') streamGpu.clearCache();
          return bad('aborted');
        }
        const b = await nextLayerP;
        nextLayerP = (i + 1 < L) ? loadOneLayer(i + 1) : null;
        if (!b || b.ok === false) return b || bad('weights:blk.' + i);
        _offloadLayerToGpu(b);
        FF = Math.max(FF, b._ff || 0);
        blk.push(b);
        if (onProg) onProg({ layer: i + 1, totalLayers: L, pct: Math.round(((i + 1) * 100) / L) });
        if (isBrowser) {
          const now = typeof performance !== 'undefined' ? performance.now() : 0;
          if (!lastYield || now - lastYield >= 20) { await paintYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
        }
      }
      const [ropeFreqs, pleProj, pleNorm] = await auxP;
      if (gpuOffloadLayers && streamGpu && pleProj && _isGpuMat(pleProj) && streamGpu.preuploadWeight(pleProj)) {
        pleProj.raw = null; pleProj.q = null; pleProj.s = null; pleProj.w = null; pleProj._gpuOnly = true;
      }
      const pleET = tens(m, 'per_layer_token_embd.weight');
      const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? (() => {
        const rowB = pleET.nbytes / pleET.shape[0];
        const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: null, run: true };
        const wrap = { ok: true, u8: null, by: { [pleET.name]: subT }, _ownedRaw: true };
        return async (tokId, outF64) => {
          const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
          subT._u8 = raw; wrap.u8 = raw;
          const qm = qmatFrom(wrap, subT, null);
          if (qm) rowOf(qm, 0, outF64);
        };
      })() : null;
      return _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { hcHead: hcHead, pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm, tokNorm: inkTokNorm, outResQuery: inkOutResQ });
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
    const kvSlotCount = M.inkling2 ? M.inkling2.nSlots : M.L;
    for (let l = 0; l < kvSlotCount; l++) {
      const bl = M.blk[l < M.L ? l : (M.inkling2 ? (M.inkling2.coreStart + ((l - M.L) % Math.max(1, M.inkling2.coreEnd - M.inkling2.coreStart))) : 0)];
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
        const dn = bl.deltanet, qkvDim = dn.qkvDim || (dn.qkv ? dn.qkv.r : 0);
        S.rec.push({ kind: 'deltanet', convHist: new Float64Array(Math.max(1, dn.dConv - 1) * qkvDim), hState: new Float64Array(dn.nHeads * dn.dk * dn.dv), qkv: new Float64Array(qkvDim), qkvz: dn.qkvz ? new Float64Array(dn.qkvz.r) : null, qkvC: new Float64Array(qkvDim), alpha: new Float64Array(dn.nHeads), beta: new Float64Array(dn.nHeads), ba: dn.betaAlpha ? new Float64Array(dn.betaAlpha.r) : null, y: new Float64Array(dn.outProj.c), gBuf: (dn.gate || dn.qkvz) ? new Float64Array(dn.outProj.c) : null });
      } else if (bl && bl.rwkv) {
        const rw = bl.rwkv;
        S.rec.push({ kind: 'rwkv', prevX: new Float64Array(D), prevC: new Float64Array(D), wkvNum: new Float64Array(D), wkvDen: new Float64Array(D), r: new Float64Array(D), k: new Float64Array(D), v: new Float64Array(D), wkv: new Float64Array(D), ck: new Float64Array(rw.ckW.r) });
      } else {
        S.rec.push(null);
      }
    }
    if (M.hcCount > 1) {
      const hc = M.hcCount, hcDim = hc * D, hcLr = M.hcLowRank || 256;
      S.resHc = new Float64Array(hcDim);
      S._hcXn = new Float64Array(hcDim);
      S._hcLoInj = new Float64Array(hcLr + hc);
      S._hcLo = new Float64Array(hcLr);
      S._hcGate = new Float64Array(hcDim);
      S._hcInj = new Float64Array(hc);
    }
    if (M.q4Ple) {
      const qp = M.q4Ple, hcDim = Math.max(1, M.hcCount || 1) * D, hist = (qp.convKernel - 1) * qp.ngramSize;
      S.plePrevToks = new Int32Array(Math.max(1, qp.ngramSize - 1)).fill(-1);
      S.pleEmb = new Float64Array(qp.nHeads * qp.headDim);
      S.pleConvHist = new Float64Array(Math.max(1, hist) * hcDim);
      S._pleKey = new Float64Array(hcDim);
      S._pleVal = new Float64Array(D);
      S._pleQ = new Float64Array(hcDim);
      S._pleGated = new Float64Array(hcDim);
      S._pleNormed = new Float64Array(hcDim);
    }
    if (M.inkling2) {
      const ik = M.inkling2, nSlots = ik.nSlots, cLag = Math.max(1, ik.nConv - 1);
      const maxBlocks = Math.ceil(ik.nPhys / Math.max(1, ik.blockSize)) + 4;
      const convStates = new Array(nSlots);
      for (let s = 0; s < nSlots; s++) {
        const ip = s < ik.nPhys ? s : (ik.coreStart + ((s - ik.nPhys) % Math.max(1, ik.coreEnd - ik.coreStart)));
        const bl = M.blk[ip];
        const lkv = (bl && bl.kvDim) || kvD;
        convStates[s] = {
          k: new Float64Array(cLag * lkv),
          v: new Float64Array(cLag * lkv),
          ap: new Float64Array(cLag * D),
          fp: new Float64Array(cLag * D)
        };
      }
      S.ink = {
        conv: convStates,
        cur: new Float64Array(D),
        inpSA: new Float64Array(D),
        ffnInp: new Float64Array(D),
        prelude: new Float64Array(D),
        bankOut: new Float64Array(D),
        inQ: new Float64Array(D),
        inK: new Float64Array(D),
        inV: new Float64Array(D),
        tmpD: new Float64Array(D),
        ffnOut: new Float64Array(D),
        r: new Float64Array(M.H * ik.nRel),
        sinks: new Float64Array(M.H),
        dynK: new Float64Array(ik.nConv * M.H_kv),
        dynV: new Float64Array(ik.nConv * M.H_kv),
        gu: new Float64Array(F * 2),
        mid: new Float64Array(F),
        ctrlIn: new Float64Array(D * 2),
        ctrlLo: new Float64Array(Math.max(64, ik.gateRank || 64)),
        ctrlGain: new Float64Array(D),
        ctrlForget: new Float64Array(D),
        msg: [new Float64Array(D), new Float64Array(D), new Float64Array(D), new Float64Array(D)],
        blockPool: Array.from({ length: maxBlocks }, () => new Float64Array(D)),
        bankPool: Array.from({ length: maxBlocks }, () => new Float64Array(D)),
        normPool: Array.from({ length: maxBlocks + 2 }, () => new Float64Array(D)),
        mixScores: new Float64Array(maxBlocks + 2)
      };
    }
    if (opt.photonKv) {
      const pk = typeof opt.photonKv === 'object' ? opt.photonKv : {};
      const c1 = Math.max(2, (pk.c1 | 0) || 4);
      const c2 = Math.max(2, (pk.c2 | 0) || 4);
      const pSink = Math.max(0, Math.min(ctx >> 2, (pk.sink !== undefined ? (pk.sink | 0) : (sink || 4))));
      const localWindow = Math.max(c1 * 2, Math.min(ctx - pSink - c1 * 2, (pk.localWindow | 0) || Math.min(64, ctx >> 1)));
      const mass = new Float32Array(ctx), logMass = new Float32Array(ctx), level = new Uint8Array(ctx);
      mass.fill(1);
      S.photon = {
        c1: c1, c2: c2, sink: pSink, localWindow: localWindow,
        trigger: Math.min(ctx - 1, pSink + localWindow + c1 * 2),
        mass: mass, logMass: logMass, level: level,
        compactions: 0, _kTmp: new Float32Array(kvD), _vTmp: new Float32Array(kvD)
      };
    }
    return S;
  };
  /* PHOTON 多解像度階層 KV 圧縮 (arXiv:2512.20687v2): Level 0 -> Level 1 (C1:1) -> Level 2 (C1*C2:1) + log(mass) Softmax 質量保存 */
  const _kvPoolSlot = (S, l, kvD, dstIdx, srcIdxs, nSrc, weights) => {
    const K = S.K[l], Vc = S.Vc[l], kvq = S.kvQuant, kTmp = S.photon._kTmp, vTmp = S.photon._vTmp;
    kTmp.fill(0, 0, kvD); vTmp.fill(0, 0, kvD);
    let wSum = 0;
    for (let s = 0; s < nSrc; s++) wSum += weights[s];
    const invW = wSum > 0 ? 1 / wSum : (1 / nSrc);
    if (kvq === 'f16') {
      const T = f16tab();
      for (let s = 0; s < nSrc; s++) {
        const w = weights[s] * invW, o = srcIdxs[s] * kvD;
        for (let i = 0; i < kvD; i++) { kTmp[i] += w * T[K[o + i]]; vTmp[i] += w * T[Vc[o + i]]; }
      }
      const dstO = dstIdx * kvD;
      for (let i = 0; i < kvD; i++) { K[dstO + i] = f2h(kTmp[i]); Vc[dstO + i] = f2h(vTmp[i]); }
    } else if (kvq === 'q8') {
      const Ks = S.Ks[l], Vs = S.Vs[l];
      for (let s = 0; s < nSrc; s++) {
        const w = weights[s] * invW, si = srcIdxs[s], o = si * kvD, sk = Ks[si], sv = Vs[si];
        for (let i = 0; i < kvD; i++) { kTmp[i] += w * K[o + i] * sk; vTmp[i] += w * Vc[o + i] * sv; }
      }
      let ak = 0, av = 0;
      for (let i = 0; i < kvD; i++) { const a = Math.abs(kTmp[i]), b = Math.abs(vTmp[i]); if (a > ak) ak = a; if (b > av) av = b; }
      const sk = ak / 127, ik = sk ? 127 / ak : 0, sv = av / 127, iv = sv ? 127 / av : 0;
      Ks[dstIdx] = sk; Vs[dstIdx] = sv;
      const dstO = dstIdx * kvD;
      for (let i = 0; i < kvD; i++) {
        let qk = Math.round(kTmp[i] * ik), qv = Math.round(vTmp[i] * iv);
        if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        K[dstO + i] = qk; Vc[dstO + i] = qv;
      }
    } else {
      for (let s = 0; s < nSrc; s++) {
        const w = weights[s] * invW, o = srcIdxs[s] * kvD;
        for (let i = 0; i < kvD; i++) { kTmp[i] += w * K[o + i]; vTmp[i] += w * Vc[o + i]; }
      }
      const dstO = dstIdx * kvD;
      for (let i = 0; i < kvD; i++) { K[dstO + i] = kTmp[i]; Vc[dstO + i] = vTmp[i]; }
    }
  };
  const _kvMoveSlot = (S, dstIdx, srcIdx) => {
    if (dstIdx === srcIdx) return;
    const M = S.M;
    for (let l = 0; l < S.K.length; l++) {
      if (!S.K[l]) continue;
      const bl = M.blk[l < M.L ? l : 0];
      const kvD = (bl && bl.kvDim) || M.kvDim || M.D;
      const dO = dstIdx * kvD, sO = srcIdx * kvD;
      S.K[l].copyWithin(dO, sO, sO + kvD);
      S.Vc[l].copyWithin(dO, sO, sO + kvD);
      if (S.Ks && S.Ks[l]) { S.Ks[l][dstIdx] = S.Ks[l][srcIdx]; S.Vs[l][dstIdx] = S.Vs[l][srcIdx]; }
    }
    const ph = S.photon;
    ph.mass[dstIdx] = ph.mass[srcIdx];
    ph.logMass[dstIdx] = ph.logMass[srcIdx];
    ph.level[dstIdx] = ph.level[srcIdx];
  };
  const _phIdxBuf = new Int32Array(16), _phWtBuf = new Float32Array(16);
  const kvCompactPhoton = (S) => {
    const ph = S.photon, M = S.M;
    if (!ph) return false;
    const sink = ph.sink, localW = ph.localWindow, c1 = ph.c1, c2 = ph.c2;
    if (S.pos - localW <= sink) return false;
    const mass = ph.mass, logMass = ph.logMass, level = ph.level;
    let changed = false;
    const compressLevel = (targetLv, chunkSz, keepRecent) => {
      const cEnd = S.pos - localW;
      let countLv = 0;
      for (let i = sink; i < cEnd; i++) if (level[i] === targetLv) countLv++;
      if (countLv < chunkSz + keepRecent) return;
      let w = sink, r = sink, remaining = countLv;
      while (r < cEnd) {
        if (level[r] === targetLv && remaining >= chunkSz + keepRecent) {
          let run = 0;
          while (run < chunkSz && r + run < cEnd && level[r + run] === targetLv) run++;
          if (run === chunkSz) {
            let mSum = 0;
            for (let k = 0; k < chunkSz; k++) {
              _phIdxBuf[k] = r + k;
              _phWtBuf[k] = mass[r + k] * (1 + 0.1 * k);
              mSum += mass[r + k];
            }
            for (let l = 0; l < S.K.length; l++) {
              if (!S.K[l]) continue;
              const bl = M.blk[l < M.L ? l : 0];
              const kvD = (bl && bl.kvDim) || M.kvDim || M.D;
              _kvPoolSlot(S, l, kvD, w, _phIdxBuf, chunkSz, _phWtBuf);
            }
            mass[w] = mSum;
            logMass[w] = Math.log(mSum);
            level[w] = targetLv + 1;
            w++; r += chunkSz; remaining -= chunkSz;
            changed = true;
            continue;
          }
        }
        _kvMoveSlot(S, w, r);
        w++; r++;
      }
      if (w < cEnd) {
        const tailLen = S.pos - cEnd;
        for (let k = 0; k < tailLen; k++) _kvMoveSlot(S, w + k, cEnd + k);
        S.pos = w + tailLen;
      }
    };
    compressLevel(0, c1, 0);
    compressLevel(1, c2, c2);
    if (changed) ph.compactions++;
    return changed;
  };
  /* Attention Sink (StreamingLLM): 先頭 sink トークンを保持しつつ古いウィンドウをシフトし実質無限コンテキスト化 */
  const kvShiftSink = (S) => {
    const M = S.M, ctx = M.ctx, sink = S.sink;
    if (!(sink > 0) || S.pos < ctx) return false;
    const drop = Math.max(1, (ctx - sink) >> 2);
    const keepFrom = sink + drop, keepLen = ctx - keepFrom;
    for (let l = 0; l < S.K.length; l++) {
      if (!S.K[l]) continue;
      const kvD = (M.blk[l < M.L ? l : 0] && M.blk[l < M.L ? l : 0].kvDim) || M.kvDim || M.D;
      const dstOff = sink * kvD, srcOff = keepFrom * kvD, endOff = ctx * kvD;
      S.K[l].copyWithin(dstOff, srcOff, endOff);
      S.Vc[l].copyWithin(dstOff, srcOff, endOff);
      if (S.Ks && S.Ks[l]) { S.Ks[l].copyWithin(sink, keepFrom, ctx); S.Vs[l].copyWithin(sink, keepFrom, ctx); }
    }
    S.pos = sink + keepLen;
    return true;
  };
  const kvWrite = (S, l, pos, kvD) => {
    if (S.photon && l === 0) { S.photon.mass[pos] = 1; S.photon.logMass[pos] = 0; S.photon.level[pos] = 0; }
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
    const pLogM = S.photon ? S.photon.logMass : null;
    const t0 = (win > 0 && pos >= win) ? (pos - win + 1) : 0, hd4 = hd - 3;
    for (let hh = 0; hh < M.H; hh++) {
      const b = hh * hd, bkv = ((hh / gqa) | 0) * hd; let mx = -Infinity;
      if (kvq === 'f16') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * T[K[o + i]] + sq[b + i + 1] * T[K[o + i + 1]] + sq[b + i + 2] * T[K[o + i + 2]] + sq[b + i + 3] * T[K[o + i + 3]];
          for (; i < hd; i++) d += sq[b + i] * T[K[o + i]];
          d = d * sc1 + (pLogM ? pLogM[t] : 0); sc[t] = d; if (d > mx) mx = d;
        }
      } else if (kvq === 'q8') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d = d * Ks[t] * sc1 + (pLogM ? pLogM[t] : 0); sc[t] = d; if (d > mx) mx = d;
        }
      } else {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d = d * sc1 + (pLogM ? pLogM[t] : 0); sc[t] = d; if (d > mx) mx = d;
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
      let sg = 1;
      if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
      for (let i = 0; i < D; i++) x[i] += sg * S.t[i];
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
      } else if (B.fusedSwiglu) {
        /* 融合 Gate+Up SwiGLU (PLaMo-3: ffn_up [2*FF, D] -> 前半 gate, 後半 up) */
        const ff = B.d.c, u2 = S._ffnUp || (S._ffnUp = new Float64Array(B.u.r));
        mv(B.u, h, u2);
        const g = S.g;
        for (let i = 0; i < ff; i++) { const z = u2[i]; g[i] = (z / (1 + Math.exp(-z))) * u2[ff + i]; }
        mv(B.d, g, S.t);
        if (B.pfn) rms(S.t, B.pfn, M.eps, S.t);
        if (resSc !== 1) for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
        else for (let i = 0; i < D; i++) x[i] += S.t[i];
      } else if (!B.g) {
        /* 2 層標準 MLP (GPT-2 / BERT: ffn_up -> GELU -> ffn_down) */
        const u = S.u, ff = B.u.r;
        mv(B.u, h, u);
        if (B.uB) for (let i = 0; i < ff; i++) u[i] += B.uB[i];
        for (let i = 0; i < ff; i++) { const z = u[i]; u[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }
        mv(B.d, u, S.t);
        if (B.pfn) rms(S.t, B.pfn, M.eps, S.t);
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
    if (S.photon && S.pos >= S.photon.trigger) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      kvCompactPhoton(S);
    }
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!(S.photon && kvCompactPhoton(S)) && !kvShiftSink(S)) return false;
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
    if (S.photon && S.pos >= S.photon.trigger) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      kvCompactPhoton(S);
    }
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!(S.photon && kvCompactPhoton(S)) && !kvShiftSink(S)) return false;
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
      const peW = Float32Array.from(peF);
      const peT1 = tens(m, 'v.patch_embd.weight.1');
      if (peT1 && peT1.n === peW.length) {
        const peF1 = toF32(m, peT1);
        if (peF1) for (let i = 0; i < peW.length; i++) peW[i] += peF1[i];
      }
      const peFlat = { k: 'f', r: D, c: (peW.length / D) | 0, w: peW };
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
  /* ---- WebGPU 高速化 Vision エンコーダ (Qwen3-VL / Qwen4-VL / CLIP / SigLIP 対応、27層 ViT の行列積を GPU 実行) ---- */
  const encodeImageAsync = async (V, img, gpu, isAborted) => {
    if (!gpu) return encodeImage(V, img);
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
    const Qs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Ks = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Vs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const sc = hasAttn ? new Float64Array(N) : null, attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxVff = V.blk.reduce((m2, b2) => Math.max(m2, b2.up.r), 0);
    const qkvBuf = V.blk.some((b2) => b2.qkv) ? new Float64Array(3 * D) : null;
    const upBuf = maxVff > 0 ? new Float64Array(maxVff) : null;
    const gBuf = V.blk.some((b2) => b2.gate) ? new Float64Array(maxVff) : null;
    const startIdx = hasCls ? 1 : 0;
    for (let l = 0; l < V.L; l++) {
      if (isAborted && isAborted()) return bad('aborted');
      const B = V.blk[l];
      if (B.conv2d) return encodeImage(V, img);
      const kvDim = B.k ? B.k.r : D, hKv = Math.max(1, (kvDim / hd) | 0), gqaV = Math.max(1, (H / hKv) | 0);
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln1W, B.ln1B, tmpD);
        if (B.qkv) {
          await mvMaybeGpu(B.qkv, tmpD, qkvBuf, gpu);
          if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
          for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
        } else {
          await mvBatchMaybeGpu([B.q, B.k, B.v], tmpD, [Qs[t], Ks[t], Vs[t]], gpu);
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
        await mvMaybeGpu(B.o, attnOut, tmpD, gpu);
        if (B.oB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.oB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
      const ff = B.up.r;
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln2W, B.ln2B, tmpD);
        if (B.gate) {
          await mvBatchMaybeGpu([B.up, B.gate], tmpD, [upBuf, gBuf], gpu);
          if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
          if (B.gateB) for (let i = 0; i < ff; i++) gBuf[i] += B.gateB[i];
          for (let i = 0; i < ff; i++) upBuf[i] *= _vAct(gBuf[i]);
        } else {
          await mvMaybeGpu(B.up, tmpD, upBuf, gpu);
          if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
          for (let i = 0; i < ff; i++) upBuf[i] = _vAct(upBuf[i]);
        }
        await mvMaybeGpu(B.down, upBuf, tmpD, gpu);
        if (B.downB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.downB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
    }
    const embeds = [];
    const h0 = V.mm0 ? new Float64Array(V.mm0.r) : null;
    const h2 = V.mm2 ? new Float64Array(V.mm2.r) : null;
    const _projTok = async (cur) => {
      if (V.mm0) {
        await mvMaybeGpu(V.mm0, cur, h0, gpu);
        if (V.mm0B) for (let i = 0; i < h0.length; i++) h0[i] += V.mm0B[i];
        if (V.mm2) {
          for (let i = 0; i < h0.length; i++) h0[i] = _geluV(h0[i], false);
          await mvMaybeGpu(V.mm2, h0, h2, gpu);
          if (V.mm2B) for (let i = 0; i < h2.length; i++) h2[i] += V.mm2B[i];
          embeds.push(Float32Array.from(h2));
        } else embeds.push(Float32Array.from(h0));
      } else embeds.push(Float32Array.from(cur));
    };
    const mSz = V.spatialMerge || 1;
    if (mSz > 1 && V.mm0 && V.mm0.c === D * mSz * mSz && (grid % mSz) === 0) {
      for (let t = startIdx; t < N; t++) {
        if (V.postLnW) _vNorm(seq[t], V.postLnW, V.postLnB, seq[t]);
        if (V.mmInNormW) _ln(seq[t], V.mmInNormW, V.mmInNormB, V.eps, seq[t]);
      }
      const mGrid = (grid / mSz) | 0, merged = new Float64Array(D * mSz * mSz);
      for (let gy = 0; gy < mGrid; gy++) {
        for (let gx = 0; gx < mGrid; gx++) {
          let off = 0;
          for (let dy = 0; dy < mSz; dy++) {
            for (let dx = 0; dx < mSz; dx++) {
              const src = seq[startIdx + (gy * mSz + dy) * grid + (gx * mSz + dx)];
              for (let d = 0; d < D; d++) merged[off++] = src[d];
            }
          }
          await _projTok(merged);
        }
      }
    } else {
      for (let t = startIdx; t < N; t++) {
        let cur = seq[t];
        if (V.postLnW) { _vNorm(cur, V.postLnW, V.postLnB, tmpD); cur = tmpD; }
        if (V.mmInNormW) { _ln(cur, V.mmInNormW, V.mmInNormB, V.eps, tmpD); cur = tmpD; }
        if (V.mmNorm && V.mmNorm.length === cur.length) { rms(cur, V.mmNorm, V.eps, tmpD); cur = tmpD; }
        await _projTok(cur);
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
        '  if (g < 2u) { let sft0 = g * 16u; let sft1 = sft0 + 8u; return vec4<u32>((s0 >> sft0) & 63u, (s1 >> sft0) & 63u, (s0 >> sft1) & 63u, (s1 >> sft1) & 63u); }',
        '  let sft0 = (g - 2u) * 16u; let sft1 = sft0 + 8u; let bA = (s2 >> sft0) & 255u; let bB = (s2 >> sft1) & 255u;',
        '  return vec4<u32>((bA & 15u) | ((((s0 >> sft0) >> 6u) & 3u) << 4u), (bA >> 4u) | ((((s1 >> sft0) >> 6u) & 3u) << 4u), (bB & 15u) | ((((s0 >> sft1) >> 6u) & 3u) << 4u), (bB >> 4u) | ((((s1 >> sft1) >> 6u) & 3u) << 4u));',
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
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_i8(o: u32) -> f32 { let v = r_u8(o); return f32(select(i32(v), i32(v) - 256, v > 127u)); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        'fn q6k_sub(bo: u32, half: u32, is: u32, l0: u32, xh: u32) -> f32 {',
        '  let d = r_f16(bo + 208u); let ql = bo + half * 64u; let qh = bo + 128u + half * 32u; let sc = bo + 192u + half * 8u;',
        '  let sc0 = r_i8(sc + is); let sc2 = r_i8(sc + is + 2u); let sc4 = r_i8(sc + is + 4u); let sc6 = r_i8(sc + is + 6u);',
        '  var p0: f32 = 0.0; var p2: f32 = 0.0; var p4: f32 = 0.0; var p6: f32 = 0.0;',
        '  for (var l: u32 = l0; l < l0 + 16u; l = l + 1u) {',
        '    let qv = r_u8(qh + l); let loa = r_u8(ql + l); let lob = r_u8(ql + l + 32u);',
        '    p0 += f32(i32((loa & 15u) | ((qv & 3u) << 4u)) - 32) * x[xh + l];',
        '    p2 += f32(i32((lob & 15u) | (((qv >> 2u) & 3u) << 4u)) - 32) * x[xh + l + 32u];',
        '    p4 += f32(i32((loa >> 4u) | (((qv >> 4u) & 3u) << 4u)) - 32) * x[xh + l + 64u];',
        '    p6 += f32(i32((lob >> 4u) | (((qv >> 6u) & 3u) << 4u)) - 32) * x[xh + l + 96u];',
        '  }',
        '  return d * (sc0 * p0 + sc2 * p2 + sc4 * p4 + sc6 * p6);',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nbK = dims.c >> 8u; let rm1 = dims.r - 1u; let rB = nbK * 210u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    let sub = tid & 3u; let half = sub >> 1u; let is = sub & 1u; let b0 = tid >> 2u; let l0 = is << 4u;',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = b * 210u; let xh = b * 256u + half * 128u;',
        '      a0 += q6k_sub(rb0 + bo, half, is, l0, xh); a1 += q6k_sub(rb1 + bo, half, is, l0, xh);',
        '      a2 += q6k_sub(rb2 + bo, half, is, l0, xh); a3 += q6k_sub(rb3 + bo, half, is, l0, xh);',
        '    }',
        '  }',
        wgslReduce4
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

      const wgslSitu = [
        'struct SituCfg { ff: u32, betaBits: u32, lbBits: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: SituCfg;',
        '@group(0) @binding(1) var<storage, read> gu: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> out: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.ff) { return; }',
        '  let gv = gu[i]; let uv = gu[cfg.ff + i];',
        '  let beta = bitcast<f32>(cfg.betaBits); let lb = bitcast<f32>(cfg.lbBits);',
        '  let act = beta * tanh(clamp(gv / beta, -20.0, 20.0)) / (1.0 + exp(clamp(-gv, -80.0, 80.0)));',
        '  let uval = select(uv, lb * tanh(clamp(uv / lb, -20.0, 20.0)), lb > 0.0);',
        '  out[i] = act * uval;',
        '}'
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

      const wgslMXFP4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn e2m1(n: u32) -> f32 { let mag = n & 7u; let e = mag >> 1u; let sh = select(e - 1u, 0u, e == 0u); let v = select((2.0 + f32(mag & 1u)) * f32(1u << sh), f32(mag & 1u), e == 0u); return select(v, -v, (n & 8u) != 0u); }',
        'fn mxfp4_blk(bo: u32, xl0: vec4<f32>, xl1: vec4<f32>, xl2: vec4<f32>, xl3: vec4<f32>, xh0: vec4<f32>, xh1: vec4<f32>, xh2: vec4<f32>, xh3: vec4<f32>) -> f32 {',
        '  let e = (raw[bo >> 2u] >> ((bo & 3u) * 8u)) & 255u;',
        '  let d = select(bitcast<f32>((e - 1u) << 23u), select(5.877471754e-39, 2.938735877e-39, e == 0u), e < 2u);',
        '  let bo1 = bo + 1u; let w1 = bo1 >> 2u; let s1 = (bo1 & 3u) * 8u;',
        '  var q0: u32; var q1: u32; var q2: u32; var q3: u32;',
        '  if (s1 == 0u) {',
        '    q0 = raw[w1]; q1 = raw[w1 + 1u]; q2 = raw[w1 + 2u]; q3 = raw[w1 + 3u];',
        '  } else {',
        '    let rs1 = 32u - s1;',
        '    let a0 = raw[w1]; let a1 = raw[w1 + 1u]; let a2 = raw[w1 + 2u]; let a3 = raw[w1 + 3u]; let a4 = raw[w1 + 4u];',
        '    q0 = (a0 >> s1) | (a1 << rs1); q1 = (a1 >> s1) | (a2 << rs1); q2 = (a2 >> s1) | (a3 << rs1); q3 = (a3 >> s1) | (a4 << rs1);',
        '  }',
        '  var s: f32 = dot(vec4<f32>(e2m1(q0 & 15u), e2m1((q0 >> 8u) & 15u), e2m1((q0 >> 16u) & 15u), e2m1((q0 >> 24u) & 15u)), xl0)',
        '             + dot(vec4<f32>(e2m1((q0 >> 4u) & 15u), e2m1((q0 >> 12u) & 15u), e2m1((q0 >> 20u) & 15u), e2m1((q0 >> 28u) & 15u)), xh0);',
        '  s += dot(vec4<f32>(e2m1(q1 & 15u), e2m1((q1 >> 8u) & 15u), e2m1((q1 >> 16u) & 15u), e2m1((q1 >> 24u) & 15u)), xl1)',
        '     + dot(vec4<f32>(e2m1((q1 >> 4u) & 15u), e2m1((q1 >> 12u) & 15u), e2m1((q1 >> 20u) & 15u), e2m1((q1 >> 28u) & 15u)), xh1);',
        '  s += dot(vec4<f32>(e2m1(q2 & 15u), e2m1((q2 >> 8u) & 15u), e2m1((q2 >> 16u) & 15u), e2m1((q2 >> 24u) & 15u)), xl2)',
        '     + dot(vec4<f32>(e2m1((q2 >> 4u) & 15u), e2m1((q2 >> 12u) & 15u), e2m1((q2 >> 20u) & 15u), e2m1((q2 >> 28u) & 15u)), xh2);',
        '  s += dot(vec4<f32>(e2m1(q3 & 15u), e2m1((q3 >> 8u) & 15u), e2m1((q3 >> 16u) & 15u), e2m1((q3 >> 24u) & 15u)), xl3)',
        '     + dot(vec4<f32>(e2m1((q3 >> 4u) & 15u), e2m1((q3 >> 12u) & 15u), e2m1((q3 >> 20u) & 15u), e2m1((q3 >> 28u) & 15u)), xh3);',
        '  return d * s;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u; let rB = nb * 17u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = b * 17u; let xo = b * 32u;',
        '      let xl0 = vec4<f32>(x[xo], x[xo+1u], x[xo+2u], x[xo+3u]); let xl1 = vec4<f32>(x[xo+4u], x[xo+5u], x[xo+6u], x[xo+7u]);',
        '      let xl2 = vec4<f32>(x[xo+8u], x[xo+9u], x[xo+10u], x[xo+11u]); let xl3 = vec4<f32>(x[xo+12u], x[xo+13u], x[xo+14u], x[xo+15u]);',
        '      let xh0 = vec4<f32>(x[xo+16u], x[xo+17u], x[xo+18u], x[xo+19u]); let xh1 = vec4<f32>(x[xo+20u], x[xo+21u], x[xo+22u], x[xo+23u]);',
        '      let xh2 = vec4<f32>(x[xo+24u], x[xo+25u], x[xo+26u], x[xo+27u]); let xh3 = vec4<f32>(x[xo+28u], x[xo+29u], x[xo+30u], x[xo+31u]);',
        '      a0 += mxfp4_blk(rb0 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a1 += mxfp4_blk(rb1 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a2 += mxfp4_blk(rb2 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a3 += mxfp4_blk(rb3 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslNVFP4 = [
        'struct Dims { r: u32, c: u32, sc: f32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn e2m1(n: u32) -> f32 { let mag = n & 7u; let e = mag >> 1u; let sh = select(e - 1u, 0u, e == 0u); let v = select((2.0 + f32(mag & 1u)) * f32(1u << sh), f32(mag & 1u), e == 0u); return select(v, -v, (n & 8u) != 0u); }',
        'fn ue4m3_half(u: u32) -> f32 {',
        '  if (u == 0u || u == 127u) { return 0.0; }',
        '  let e = (u >> 3u) & 15u;',
        '  let m = f32(u & 7u);',
        '  if (e == 0u) { return m * 0.0009765625; }',
        '  return (1.0 + m * 0.125) * bitcast<f32>((e + 119u) << 23u);',
        '}',
        'fn nvfp4_sub(wBase: u32, s: u32, xl0: vec4<f32>, xl1: vec4<f32>, xh0: vec4<f32>, xh1: vec4<f32>) -> f32 {',
        '  let d = ue4m3_half((raw[wBase] >> (s * 8u)) & 255u);',
        '  let q0 = raw[wBase + 1u + s * 2u];',
        '  let q1 = raw[wBase + 2u + s * 2u];',
        '  let dotv = dot(vec4<f32>(e2m1(q0 & 15u), e2m1((q0 >> 8u) & 15u), e2m1((q0 >> 16u) & 15u), e2m1((q0 >> 24u) & 15u)), xl0)',
        '           + dot(vec4<f32>(e2m1((q0 >> 4u) & 15u), e2m1((q0 >> 12u) & 15u), e2m1((q0 >> 20u) & 15u), e2m1((q0 >> 28u) & 15u)), xh0)',
        '           + dot(vec4<f32>(e2m1(q1 & 15u), e2m1((q1 >> 8u) & 15u), e2m1((q1 >> 16u) & 15u), e2m1((q1 >> 24u) & 15u)), xl1)',
        '           + dot(vec4<f32>(e2m1((q1 >> 4u) & 15u), e2m1((q1 >> 12u) & 15u), e2m1((q1 >> 20u) & 15u), e2m1((q1 >> 28u) & 15u)), xh1);',
        '  return d * dotv;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 6u; let rm1 = dims.r - 1u; let rW = nb * 9u;',
        '    let rb0 = i0 * rW; let rb1 = min(i0 + 1u, rm1) * rW; let rb2 = min(i0 + 2u, rm1) * rW; let rb3 = min(i0 + 3u, rm1) * rW;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bw = b * 9u; let xo = b * 64u;',
        '      for (var s: u32 = 0u; s < 4u; s = s + 1u) {',
        '        let xs = xo + s * 16u;',
        '        let xl0 = vec4<f32>(x[xs], x[xs+1u], x[xs+2u], x[xs+3u]);',
        '        let xl1 = vec4<f32>(x[xs+4u], x[xs+5u], x[xs+6u], x[xs+7u]);',
        '        let xh0 = vec4<f32>(x[xs+8u], x[xs+9u], x[xs+10u], x[xs+11u]);',
        '        let xh1 = vec4<f32>(x[xs+12u], x[xs+13u], x[xs+14u], x[xs+15u]);',
        '        a0 += nvfp4_sub(rb0 + bw, s, xl0, xl1, xh0, xh1);',
        '        a1 += nvfp4_sub(rb1 + bw, s, xl0, xl1, xh0, xh1);',
        '        a2 += nvfp4_sub(rb2 + bw, s, xl0, xl1, xh0, xh1);',
        '        a3 += nvfp4_sub(rb3 + bw, s, xl0, xl1, xh0, xh1);',
        '      }',
        '    }',
        '    a0 *= dims.sc; a1 *= dims.sc; a2 *= dims.sc; a3 *= dims.sc;',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslAccumScale = [
        'struct AccCfg { n: u32, wBits: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: AccCfg;',
        '@group(0) @binding(1) var<storage, read> src: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> dst: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  dst[i] = dst[i] + src[i] * bitcast<f32>(cfg.wBits);',
        '}'
      ].join('\n');

      const wgslIQ1S = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grid: array<i32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn rB(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn rU16(o: u32) -> u32 { return rB(o) | (rB(o + 1u) << 8u); }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rowB = nbK * 50u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = i * rowB + b * 50u; let d = unpack2x16float(rU16(bo)).x; var xi = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let qh = rU16(bo + 34u + ib * 2u);',
        '        let dl = d * f32(2u * ((qh >> 12u) & 7u) + 1u);',
        '        let delta = select(0.125, -0.125, (qh & 0x8000u) != 0u);',
        '        var s1: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let gi = (rB(bo + 2u + ib * 4u + l) | (((qh >> (3u * l)) & 7u) << 8u)) * 8u;',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s1 += (f32(grid[gi + j]) + delta) * x[xi]; xi += 1u; }',
        '        }',
        '        acc += dl * s1;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ1M = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grid: array<i32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn rB(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn rU16(o: u32) -> u32 { return rB(o) | (rB(o + 1u) << 8u); }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rowB = nbK * 56u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = i * rowB + b * 56u;',
        '      let sc0 = rU16(bo + 48u); let sc1 = rU16(bo + 50u); let sc2 = rU16(bo + 52u); let sc3 = rU16(bo + 54u);',
        '      let d = unpack2x16float((sc0 >> 12u) | ((sc1 >> 8u) & 0x00f0u) | ((sc2 >> 4u) & 0x0f00u) | (sc3 & 0xf000u)).x;',
        '      var xi = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let scv = rU16(bo + 48u + (ib >> 1u) * 2u); let sft = 6u * (ib & 1u);',
        '        let dl1 = d * f32(2u * ((scv >> sft) & 7u) + 1u); let dl2 = d * f32(2u * ((scv >> (sft + 3u)) & 7u) + 1u);',
        '        let q0 = bo + ib * 4u; let qh0 = rB(bo + 32u + ib * 2u); let qh1 = rB(bo + 33u + ib * 2u);',
        '        let i0 = (rB(q0) | ((qh0 << 8u) & 0x700u)) * 8u; let i1 = (rB(q0 + 1u) | ((qh0 << 4u) & 0x700u)) * 8u;',
        '        let i2 = (rB(q0 + 2u) | ((qh1 << 8u) & 0x700u)) * 8u; let i3 = (rB(q0 + 3u) | ((qh1 << 4u) & 0x700u)) * 8u;',
        '        let d0 = select(0.125, -0.125, (qh0 & 8u) != 0u); let d1 = select(0.125, -0.125, (qh0 & 0x80u) != 0u);',
        '        let d2 = select(0.125, -0.125, (qh1 & 8u) != 0u); let d3 = select(0.125, -0.125, (qh1 & 0x80u) != 0u);',
        '        var s1: f32 = 0.0; var s2: f32 = 0.0;',
        '        for (var j: u32 = 0u; j < 8u; j = j + 1u) { s1 += (f32(grid[i0 + j]) + d0) * x[xi]; xi += 1u; }',
        '        for (var j: u32 = 0u; j < 8u; j = j + 1u) { s1 += (f32(grid[i1 + j]) + d1) * x[xi]; xi += 1u; }',
        '        for (var j: u32 = 0u; j < 8u; j = j + 1u) { s2 += (f32(grid[i2 + j]) + d2) * x[xi]; xi += 1u; }',
        '        for (var j: u32 = 0u; j < 8u; j = j + 1u) { s2 += (f32(grid[i3 + j]) + d3) * x[xi]; xi += 1u; }',
        '        acc += dl1 * s1 + dl2 * s2;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ2XXS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 66u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 66u; let d = r_f16(bo); var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let qo = bo + 2u + ib * 8u;',
        '        let aux1 = r_u8(qo+4u) | (r_u8(qo+5u)<<8u) | (r_u8(qo+6u)<<16u) | (r_u8(qo+7u)<<24u);',
        '        let db = d * (0.5 + f32(aux1 >> 28u)) * 0.25; var s: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let go = r_u8(qo + l) * 8u; let sg = g_u8(17408u + ((aux1 >> (7u * l)) & 127u));',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '        }',
        '        acc += db * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ2XS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 74u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 74u; let d = r_f16(bo); let so = bo + 66u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let sc = r_u8(so + ib); let db0 = d * (0.5 + f32(sc & 15u)) * 0.25; let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25; let qo = bo + 2u + ib * 8u;',
        '        var s0: f32 = 0.0; var s1: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let qv = r_u8(qo + l * 2u) | (r_u8(qo + l * 2u + 1u) << 8u);',
        '          let go = 2048u + (qv & 511u) * 8u; let sg = g_u8(17408u + (qv >> 9u)); var s: f32 = 0.0;',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          if (l < 2u) { s0 += s; } else { s1 += s; }',
        '        }',
        '        acc += db0 * s0 + db1 * s1;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ2S = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 82u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 82u; let d = r_f16(bo); let qhO = bo + 66u; let so = bo + 74u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let sc = r_u8(so + ib); let db0 = d * (0.5 + f32(sc & 15u)) * 0.25; let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25;',
        '        let qh = r_u8(qhO + ib); let qo = bo + 2u + ib * 4u; let sgO = bo + 34u + ib * 4u;',
        '        var s0: f32 = 0.0; var s1: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let go = 6144u + (r_u8(qo + l) | ((qh << (8u - 2u * l)) & 0x300u)) * 8u; let sg = r_u8(sgO + l); var s: f32 = 0.0;',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          if (l < 2u) { s0 += s; } else { s1 += s; }',
        '        }',
        '        acc += db0 * s0 + db1 * s1;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ3XXS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 98u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 98u; let d = r_f16(bo); let sso = bo + 66u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let ao = sso + ib * 4u;',
        '        let aux = r_u8(ao) | (r_u8(ao+1u)<<8u) | (r_u8(ao+2u)<<16u) | (r_u8(ao+3u)<<24u);',
        '        let db = d * (0.5 + f32(aux >> 28u)) * 0.5; let qo = bo + 2u + ib * 8u; var s: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let sg = g_u8(17408u + ((aux >> (7u * l)) & 127u)); let g1 = 14336u + r_u8(qo + l * 2u) * 4u; let g2 = 14336u + r_u8(qo + l * 2u + 1u) * 4u;',
        '          for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g1 + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g2 + j)) * select(x[xo], -x[xo], (sg & (1u << (j + 4u))) != 0u); xo = xo + 1u; }',
        '        }',
        '        acc += db * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ3S = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 110u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 110u; let d = r_f16(bo); let qhO = bo + 66u; let sgBase = bo + 74u; let scO = bo + 106u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 2u) {',
        '        let sc = r_u8(scO + (ib >> 1u)); let db1 = d * f32(1u + 2u * (sc & 15u)); let db2 = d * f32(1u + 2u * (sc >> 4u));',
        '        for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '          let dl = select(db2, db1, half == 0u); let qh = r_u8(qhO + ib + half); let qo = bo + 2u + (ib + half) * 8u; let sgO = sgBase + (ib + half) * 4u; var s: f32 = 0.0;',
        '          for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '            let g1 = 15360u + (r_u8(qo + l * 2u) | ((qh << (8u - 2u * l)) & 256u)) * 4u;',
        '            let g2 = 15360u + (r_u8(qo + l * 2u + 1u) | ((qh << (7u - 2u * l)) & 256u)) * 4u;',
        '            let sg = r_u8(sgO + l);',
        '            for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g1 + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '            for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g2 + j)) * select(x[xo], -x[xo], (sg & (1u << (j + 4u))) != 0u); xo = xo + 1u; }',
        '          }',
        '          acc += dl * s;',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ2K = [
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
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 84u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 84u; let d = r_f16(bo + 80u); let dm = r_f16(bo + 82u);',
        '      var is: u32 = 0u; var xo = b * 256u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + 16u + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          let sc0 = r_u8(bo + is); is = is + 1u; let d0 = d * f32(sc0 & 15u); let m0 = dm * f32(sc0 >> 4u);',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { acc += (d0 * f32((r_u8(qo + l) >> shift) & 3u) - m0) * x[xo]; xo = xo + 1u; }',
        '          let sc1 = r_u8(bo + is); is = is + 1u; let d1 = d * f32(sc1 & 15u); let m1 = dm * f32(sc1 >> 4u);',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { acc += (d1 * f32((r_u8(qo + 16u + l) >> shift) & 3u) - m1) * x[xo]; xo = xo + 1u; }',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ3K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_u32u(o: u32) -> u32 { return r_u8(o) | (r_u8(o+1u) << 8u) | (r_u8(o+2u) << 16u) | (r_u8(o+3u) << 24u); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 110u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 110u; let d = r_f16(bo + 108u);',
        '      let a0 = r_u32u(bo + 96u); let a1 = r_u32u(bo + 100u); let a2 = r_u32u(bo + 104u);',
        '      let p0 = (a0 & 0x0f0f0f0fu) | ((a2 & 0x03030303u) << 4u);',
        '      let p1 = (a1 & 0x0f0f0f0fu) | (((a2 >> 2u) & 0x03030303u) << 4u);',
        '      let p2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 4u) & 0x03030303u) << 4u);',
        '      let p3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 6u) & 0x03030303u) << 4u);',
        '      var sc: array<f32, 16>;',
        '      for (var k: u32 = 0u; k < 4u; k = k + 1u) {',
        '        sc[k] = f32(i32((p0 >> (k * 8u)) & 63u) - 32); sc[4u + k] = f32(i32((p1 >> (k * 8u)) & 63u) - 32);',
        '        sc[8u + k] = f32(i32((p2 >> (k * 8u)) & 63u) - 32); sc[12u + k] = f32(i32((p3 >> (k * 8u)) & 63u) - 32);',
        '      }',
        '      var is: u32 = 0u; var xo = b * 256u; var m: u32 = 1u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + 32u + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          let dl0 = d * sc[is]; is = is + 1u;',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { let qv = f32(i32((r_u8(qo + l) >> shift) & 3u) - select(4, 0, (r_u8(bo + l) & m) != 0u)); acc += dl0 * qv * x[xo]; xo = xo + 1u; }',
        '          let dl1 = d * sc[is]; is = is + 1u;',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { let qv = f32(i32((r_u8(qo + 16u + l) >> shift) & 3u) - select(4, 0, (r_u8(bo + 16u + l) & m) != 0u)); acc += dl1 * qv * x[xo]; xo = xo + 1u; }',
        '          m = m << 1u;',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ5K = [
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
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 176u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 176u; let d = r_f16(bo); let dm = r_f16(bo + 2u); let so = bo + 4u; let qh = bo + 16u;',
        '      var sc: array<u32, 8>; var mn: array<u32, 8>;',
        '      for (var j: u32 = 0u; j < 4u; j = j + 1u) { sc[j] = r_u8(so + j) & 63u; mn[j] = r_u8(so + j + 4u) & 63u; }',
        '      for (var j: u32 = 4u; j < 8u; j = j + 1u) { sc[j] = (r_u8(so + j + 4u) & 15u) | ((r_u8(so + j - 4u) >> 6u) << 4u); mn[j] = (r_u8(so + j + 4u) >> 4u) | ((r_u8(so + j) >> 6u) << 4u); }',
        '      for (var g: u32 = 0u; g < 4u; g = g + 1u) {',
        '        let d1 = d * f32(sc[g * 2u]); let m1 = dm * f32(mn[g * 2u]); let d2 = d * f32(sc[g * 2u + 1u]); let m2 = dm * f32(mn[g * 2u + 1u]);',
        '        let u1 = 1u << (g * 2u); let u2 = 1u << (g * 2u + 1u); let qo = bo + 48u + g * 32u; let xo = b * 256u + g * 64u;',
        '        for (var l: u32 = 0u; l < 32u; l = l + 1u) {',
        '          let v = r_u8(qo + l); let hb = r_u8(qh + l);',
        '          acc += (d1 * f32((v & 15u) + select(0u, 16u, (hb & u1) != 0u)) - m1) * x[xo + l] + (d2 * f32((v >> 4u) + select(0u, 16u, (hb & u2) != 0u)) - m2) * x[xo + 32u + l];',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ4XS = [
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
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 136u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 136u; let d = r_f16(bo); let sh2 = r_u8(bo + 2u) | (r_u8(bo + 3u) << 8u);',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let ls = ((r_u8(bo + 4u + (ib >> 1u)) >> (4u * (ib & 1u))) & 15u) | (((sh2 >> (2u * ib)) & 3u) << 4u);',
        '        let dl = d * f32(i32(ls) - 32); let qo = bo + 8u + ib * 16u; let xo = b * 256u + ib * 32u;',
        '        var s: f32 = 0.0;',
        '        for (var j: u32 = 0u; j < 16u; j = j + 1u) { let v = r_u8(qo + j); s += lut[v & 15u] * x[xo + j] + lut[v >> 4u] * x[xo + 16u + j]; }',
        '        acc += dl * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslTQ1 = [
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
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 54u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 54u; let d = r_f16(bo + 52u); var s: f32 = 0.0; var xi = b * 256u;',
        '      for (var tr: u32 = 0u; tr < 5u; tr = tr + 1u) { for (var m: u32 = 0u; m < 32u; m = m + 1u) { s += lut[r_u8(bo + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      for (var tr: u32 = 0u; tr < 5u; tr = tr + 1u) { for (var m: u32 = 0u; m < 16u; m = m + 1u) { s += lut[r_u8(bo + 32u + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      for (var tr: u32 = 0u; tr < 4u; tr = tr + 1u) { for (var m: u32 = 0u; m < 4u; m = m + 1u) { s += lut[r_u8(bo + 48u + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      acc += d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslTQ2 = [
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
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 66u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 66u; let d = r_f16(bo + 64u); var s: f32 = 0.0; var xi = b * 256u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          for (var l: u32 = 0u; l < 32u; l = l + 1u) { s += (f32((r_u8(qo + l) >> shift) & 3u) - 1.0) * x[xi]; xi = xi + 1u; }',
        '        }',
        '      }',
        '      acc += d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslSiluScale = [
        'struct SsCfg { n: u32, scBits: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: SsCfg;',
        '@group(0) @binding(1) var<storage, read> src: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> dst: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  let v = src[i] * bitcast<f32>(cfg.scBits);',
        '  dst[i] = v / (1.0 + exp(-v));',
        '}'
      ].join('\n');

      const wgslHcGateMean = [
        'struct HcCfg { D: u32, hc: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: HcCfg;',
        '@group(0) @binding(1) var<storage, read> xn: array<f32>;',
        '@group(0) @binding(2) var<storage, read> gate: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.D) { return; }',
        '  var acc: f32 = 0.0;',
        '  for (var s: u32 = 0u; s < cfg.hc; s = s + 1u) { let idx = s * cfg.D + i; acc += xn[idx] / (1.0 + exp(-gate[idx])); }',
        '  out[i] = acc / f32(cfg.hc);',
        '}'
      ].join('\n');

      const wgslQ2G64 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        'fn q2g_blk(bo: u32, xo: u32) -> f32 {',
        '  let d = r_f16(bo); var s: f32 = 0.0;',
        '  for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '    let v = r_u8(bo + 2u + j); let jo = xo + j * 4u;',
        '    s += dot(vec4<f32>(f32(v & 3u) - 1.0, f32((v >> 2u) & 3u) - 1.0, f32((v >> 4u) & 3u) - 1.0, f32((v >> 6u) & 3u) - 1.0), vec4<f32>(x[jo], x[jo + 1u], x[jo + 2u], x[jo + 3u]));',
        '  }',
        '  return d * s;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 6u; let rm1 = dims.r - 1u; let rB = nb * 18u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = b * 18u; let xo = b * 64u;',
        '      a0 += q2g_blk(rb0 + bo, xo); a1 += q2g_blk(rb1 + bo, xo); a2 += q2g_blk(rb2 + bo, xo); a3 += q2g_blk(rb3 + bo, xo);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslReduceBatch4 = [
        '  sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2; sh3[tid] = a3; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; sh2[tid] += sh2[tid + st]; sh3[tid] += sh3[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u && i < dims.r) { y[i] = sh0[0]; y[dims.r + i] = sh1[0]; y[dims.r * 2u + i] = sh2[0]; y[dims.r * 3u + i] = sh3[0]; }',
        '}'
      ].join('\n');

      const wgslF32Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> w: array<f32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let base = i * c; let c2 = c * 2u; let c3 = c * 3u;',
        '    for (var j: u32 = tid; j < c; j = j + 64u) {',
        '      let wv = w[base + j];',
        '      a0 += wv * x[j]; a1 += wv * x[c + j]; a2 += wv * x[c2 + j]; a3 += wv * x[c3 + j];',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ8Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 5u; let sb = i * nb; let c2 = c * 2u; let c3 = c * 3u;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 4u;',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let qb = (sb + b) * 8u;',
        '      for (var k: u32 = k0; k < k0 + 4u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let wv = vec4<f32>(unpack4xI8(q[qb + k]));',
        '        d0 += dot(wv, vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]));',
        '        d1 += dot(wv, vec4<f32>(x[c + bx], x[c + bx + 1u], x[c + bx + 2u], x[c + bx + 3u]));',
        '        d2 += dot(wv, vec4<f32>(x[c2 + bx], x[c2 + bx + 1u], x[c2 + bx + 2u], x[c2 + bx + 3u]));',
        '        d3 += dot(wv, vec4<f32>(x[c3 + bx], x[c3 + bx + 1u], x[c3 + bx + 2u], x[c3 + bx + 3u]));',
        '      }',
        '      let s = sc[sb + b]; a0 += d0 * s; a1 += d1 * s; a2 += d2 * s; a3 += d3 * s;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ4Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 5u; let sb = i * nb; let c2 = c * 2u; let c3 = c * 3u;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 2u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u); let c8 = vec4<f32>(8.0);',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let qb = (sb + b) * 4u;',
        '      for (var k: u32 = k0; k < k0 + 2u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let u = unpack4xU8(q[qb + k]);',
        '        let wl = vec4<f32>(u & m15) - c8; let wh = vec4<f32>(u >> sh4) - c8;',
        '        d0 += dot(wl, vec4<f32>(x[bx], x[bx+1u], x[bx+2u], x[bx+3u])) + dot(wh, vec4<f32>(x[bx+16u], x[bx+17u], x[bx+18u], x[bx+19u]));',
        '        let bx1 = c + bx; d1 += dot(wl, vec4<f32>(x[bx1], x[bx1+1u], x[bx1+2u], x[bx1+3u])) + dot(wh, vec4<f32>(x[bx1+16u], x[bx1+17u], x[bx1+18u], x[bx1+19u]));',
        '        let bx2 = c2 + bx; d2 += dot(wl, vec4<f32>(x[bx2], x[bx2+1u], x[bx2+2u], x[bx2+3u])) + dot(wh, vec4<f32>(x[bx2+16u], x[bx2+17u], x[bx2+18u], x[bx2+19u]));',
        '        let bx3 = c3 + bx; d3 += dot(wl, vec4<f32>(x[bx3], x[bx3+1u], x[bx3+2u], x[bx3+3u])) + dot(wh, vec4<f32>(x[bx3+16u], x[bx3+17u], x[bx3+18u], x[bx3+19u]));',
        '      }',
        '      let s = sc[sb + b]; a0 += d0 * s; a1 += d1 * s; a2 += d2 * s; a3 += d3 * s;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ4KBatch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn q4k_sc(s0: u32, s1: u32, s2: u32, g: u32) -> vec4<u32> {',
        '  if (g < 2u) { let sft0 = g * 16u; let sft1 = sft0 + 8u; return vec4<u32>((s0 >> sft0) & 63u, (s1 >> sft0) & 63u, (s0 >> sft1) & 63u, (s1 >> sft1) & 63u); }',
        '  let sft0 = (g - 2u) * 16u; let sft1 = sft0 + 8u; let bA = (s2 >> sft0) & 255u; let bB = (s2 >> sft1) & 255u;',
        '  return vec4<u32>((bA & 15u) | ((((s0 >> sft0) >> 6u) & 3u) << 4u), (bA >> 4u) | ((((s1 >> sft0) >> 6u) & 3u) << 4u), (bB & 15u) | ((((s0 >> sft1) >> 6u) & 3u) << 4u), (bB >> 4u) | ((((s1 >> sft1) >> 6u) & 3u) << 4u));',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nbK = c >> 8u; let g = tid & 3u; let b0 = tid >> 2u; let rw = i * nbK * 36u; let c2 = c * 2u; let c3 = c * 3u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u);',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let w0 = rw + b * 36u; let qo = w0 + 4u + g * 8u; let xo = b * 256u + g * 64u;',
        '      var p01: f32 = 0.0; var p02: f32 = 0.0; var xs01: f32 = 0.0; var xs02: f32 = 0.0;',
        '      var p11: f32 = 0.0; var p12: f32 = 0.0; var xs11: f32 = 0.0; var xs12: f32 = 0.0;',
        '      var p21: f32 = 0.0; var p22: f32 = 0.0; var xs21: f32 = 0.0; var xs22: f32 = 0.0;',
        '      var p31: f32 = 0.0; var p32: f32 = 0.0; var xs31: f32 = 0.0; var xs32: f32 = 0.0;',
        '      for (var k: u32 = 0u; k < 8u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let u = unpack4xU8(raw[qo + k]);',
        '        let wl = vec4<f32>(u & m15); let wh = vec4<f32>(u >> sh4);',
        '        let x0a = vec4<f32>(x[bx], x[bx+1u], x[bx+2u], x[bx+3u]); let x0b = vec4<f32>(x[bx+32u], x[bx+33u], x[bx+34u], x[bx+35u]);',
        '        xs01 += x0a.x+x0a.y+x0a.z+x0a.w; xs02 += x0b.x+x0b.y+x0b.z+x0b.w; p01 += dot(wl, x0a); p02 += dot(wh, x0b);',
        '        let bx1 = c + bx; let x1a = vec4<f32>(x[bx1], x[bx1+1u], x[bx1+2u], x[bx1+3u]); let x1b = vec4<f32>(x[bx1+32u], x[bx1+33u], x[bx1+34u], x[bx1+35u]);',
        '        xs11 += x1a.x+x1a.y+x1a.z+x1a.w; xs12 += x1b.x+x1b.y+x1b.z+x1b.w; p11 += dot(wl, x1a); p12 += dot(wh, x1b);',
        '        let bx2 = c2 + bx; let x2a = vec4<f32>(x[bx2], x[bx2+1u], x[bx2+2u], x[bx2+3u]); let x2b = vec4<f32>(x[bx2+32u], x[bx2+33u], x[bx2+34u], x[bx2+35u]);',
        '        xs21 += x2a.x+x2a.y+x2a.z+x2a.w; xs22 += x2b.x+x2b.y+x2b.z+x2b.w; p21 += dot(wl, x2a); p22 += dot(wh, x2b);',
        '        let bx3 = c3 + bx; let x3a = vec4<f32>(x[bx3], x[bx3+1u], x[bx3+2u], x[bx3+3u]); let x3b = vec4<f32>(x[bx3+32u], x[bx3+33u], x[bx3+34u], x[bx3+35u]);',
        '        xs31 += x3a.x+x3a.y+x3a.z+x3a.w; xs32 += x3b.x+x3b.y+x3b.z+x3b.w; p31 += dot(wl, x3a); p32 += dot(wh, x3b);',
        '      }',
        '      let dp = unpack2x16float(raw[w0]); let sc = q4k_sc(raw[w0 + 1u], raw[w0 + 2u], raw[w0 + 3u], g);',
        '      let d1 = dp.x * f32(sc.x); let m1 = dp.y * f32(sc.y); let d2 = dp.x * f32(sc.z); let m2 = dp.y * f32(sc.w);',
        '      a0 += d1 * p01 + d2 * p02 - m1 * xs01 - m2 * xs02;',
        '      a1 += d1 * p11 + d2 * p12 - m1 * xs11 - m2 * xs12;',
        '      a2 += d1 * p21 + d2 * p22 - m1 * xs21 - m2 * xs22;',
        '      a3 += d1 * p31 + d2 * p32 - m1 * xs31 - m2 * xs32;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ6KBatch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_i8(o: u32) -> f32 { let v = r_u8(o); return f32(select(i32(v), i32(v) - 256, v > 127u)); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nbK = c >> 8u; let rbo = i * nbK * 210u; let c2 = c * 2u; let c3 = c * 3u;',
        '    let sub = tid & 3u; let hlf = sub >> 1u; let is = sub & 1u; let b0 = tid >> 2u; let l0 = is << 4u;',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = rbo + b * 210u; let d = r_f16(bo + 208u);',
        '      let ql = bo + hlf * 64u; let qh = bo + 128u + hlf * 32u; let sc = bo + 192u + hlf * 8u;',
        '      let sc0 = d * r_i8(sc + is); let sc2 = d * r_i8(sc + is + 2u); let sc4 = d * r_i8(sc + is + 4u); let sc6 = d * r_i8(sc + is + 6u);',
        '      let xh = b * 256u + hlf * 128u;',
        '      for (var l: u32 = l0; l < l0 + 16u; l = l + 1u) {',
        '        let qv = r_u8(qh + l); let loa = r_u8(ql + l); let lob = r_u8(ql + l + 32u);',
        '        let w0 = sc0 * f32(i32((loa & 15u) | ((qv & 3u) << 4u)) - 32);',
        '        let w2 = sc2 * f32(i32((lob & 15u) | (((qv >> 2u) & 3u) << 4u)) - 32);',
        '        let w4 = sc4 * f32(i32((loa >> 4u) | (((qv >> 4u) & 3u) << 4u)) - 32);',
        '        let w6 = sc6 * f32(i32((lob >> 4u) | (((qv >> 6u) & 3u) << 4u)) - 32);',
        '        let xi = xh + l;',
        '        a0 += w0 * x[xi] + w2 * x[xi + 32u] + w4 * x[xi + 64u] + w6 * x[xi + 96u];',
        '        let xi1 = c + xi; a1 += w0 * x[xi1] + w2 * x[xi1 + 32u] + w4 * x[xi1 + 64u] + w6 * x[xi1 + 96u];',
        '        let xi2 = c2 + xi; a2 += w0 * x[xi2] + w2 * x[xi2 + 32u] + w4 * x[xi2 + 64u] + w6 * x[xi2 + 96u];',
        '        let xi3 = c3 + xi; a3 += w0 * x[xi3] + w2 * x[xi3 + 32u] + w4 * x[xi3 + 64u] + w6 * x[xi3 + 96u];',
        '      }',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslMXFP4Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn e2m1(n: u32) -> f32 { let mag = n & 7u; let e = mag >> 1u; let sh = select(e - 1u, 0u, e == 0u); let v = select((2.0 + f32(mag & 1u)) * f32(1u << sh), f32(mag & 1u), e == 0u); return select(v, -v, (n & 8u) != 0u); }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 5u; let rbo = i * nb * 17u; let c2 = c * 2u; let c3 = c * 3u;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = rbo + b * 17u; let xo = b * 32u;',
        '      let e = (raw[bo >> 2u] >> ((bo & 3u) * 8u)) & 255u;',
        '      let d = select(bitcast<f32>((e - 1u) << 23u), select(5.877471754e-39, 2.938735877e-39, e == 0u), e < 2u);',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '        let bi = bo + 1u + j; let v = (raw[bi >> 2u] >> ((bi & 3u) * 8u)) & 255u;',
        '        let wl = e2m1(v & 15u); let wh = e2m1(v >> 4u); let xi = xo + j;',
        '        d0 += wl * x[xi] + wh * x[xi + 16u];',
        '        d1 += wl * x[c + xi] + wh * x[c + xi + 16u];',
        '        d2 += wl * x[c2 + xi] + wh * x[c2 + xi + 16u];',
        '        d3 += wl * x[c3 + xi] + wh * x[c3 + xi + 16u];',
        '      }',
        '      a0 += d * d0; a1 += d * d1; a2 += d * d2; a3 += d * d3;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslNVFP4Batch4 = [
        'struct Dims { r: u32, c: u32, sc: f32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn e2m1(n: u32) -> f32 { let mag = n & 7u; let e = mag >> 1u; let sh = select(e - 1u, 0u, e == 0u); let v = select((2.0 + f32(mag & 1u)) * f32(1u << sh), f32(mag & 1u), e == 0u); return select(v, -v, (n & 8u) != 0u); }',
        'fn ue4m3_half(u: u32) -> f32 {',
        '  if (u == 0u || u == 127u) { return 0.0; }',
        '  let e = (u >> 3u) & 15u; let m = f32(u & 7u);',
        '  if (e == 0u) { return m * 0.0009765625; }',
        '  return (1.0 + m * 0.125) * bitcast<f32>((e + 119u) << 23u);',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 6u; let rW = i * nb * 9u; let c2 = c * 2u; let c3 = c * 3u;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let wBase = rW + b * 9u; let xo = b * 64u; let dWord = raw[wBase];',
        '      for (var s: u32 = 0u; s < 4u; s = s + 1u) {',
        '        let d = ue4m3_half((dWord >> (s * 8u)) & 255u);',
        '        var s0: f32 = 0.0; var s1: f32 = 0.0; var s2: f32 = 0.0; var s3: f32 = 0.0;',
        '        for (var wIdx: u32 = 0u; wIdx < 2u; wIdx = wIdx + 1u) {',
        '          let qw = raw[wBase + 1u + s * 2u + wIdx]; let xs = xo + s * 16u + wIdx * 4u;',
        '          let wl = vec4<f32>(e2m1(qw & 15u), e2m1((qw >> 8u) & 15u), e2m1((qw >> 16u) & 15u), e2m1((qw >> 24u) & 15u));',
        '          let wh = vec4<f32>(e2m1((qw >> 4u) & 15u), e2m1((qw >> 12u) & 15u), e2m1((qw >> 20u) & 15u), e2m1((qw >> 28u) & 15u));',
        '          s0 += dot(wl, vec4<f32>(x[xs], x[xs+1u], x[xs+2u], x[xs+3u])) + dot(wh, vec4<f32>(x[xs+8u], x[xs+9u], x[xs+10u], x[xs+11u]));',
        '          let xs1 = c + xs; s1 += dot(wl, vec4<f32>(x[xs1], x[xs1+1u], x[xs1+2u], x[xs1+3u])) + dot(wh, vec4<f32>(x[xs1+8u], x[xs1+9u], x[xs1+10u], x[xs1+11u]));',
        '          let xs2 = c2 + xs; s2 += dot(wl, vec4<f32>(x[xs2], x[xs2+1u], x[xs2+2u], x[xs2+3u])) + dot(wh, vec4<f32>(x[xs2+8u], x[xs2+9u], x[xs2+10u], x[xs2+11u]));',
        '          let xs3 = c3 + xs; s3 += dot(wl, vec4<f32>(x[xs3], x[xs3+1u], x[xs3+2u], x[xs3+3u])) + dot(wh, vec4<f32>(x[xs3+8u], x[xs3+9u], x[xs3+10u], x[xs3+11u]));',
        '        }',
        '        a0 += d * s0; a1 += d * s1; a2 += d * s2; a3 += d * s3;',
        '      }',
        '    }',
        '    a0 *= dims.sc; a1 *= dims.sc; a2 *= dims.sc; a3 *= dims.sc;',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslRmsNorm = [
        'struct RmsCfg { n: u32, eps: f32 };',
        '@group(0) @binding(0) var<uniform> cfg: RmsCfg;',
        '@group(0) @binding(1) var<storage, read> x: array<f32>;',
        '@group(0) @binding(2) var<storage, read> w: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let n = cfg.n; let base = wid.x * n; var s: f32 = 0.0;',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { let v = x[base + i]; s = s + v * v; }',
        '  sh[tid] = s; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '  let inv = inverseSqrt(sh[0] / f32(n) + cfg.eps);',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { out[base + i] = x[base + i] * inv * w[i]; }',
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
        '  let hh = wid.x; let tok = wid.y; let tid = lid.x; let hd = cfg.hd; let hBase = hh * hd; let base = tok * cfg.nH * hd + hBase; let fl = cfg.flags;',
        '  if ((fl & 32u) != 0u) {',
        '    for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] + bias[hBase + d]; }',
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
        '    let half = cfg.rotDim >> 1u; let co = (dyn.x + tok) * half; let neox = (fl & 1u) != 0u;',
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
        '    if ((fl & 64u) != 0u) {',
        '      var amx: f32 = 1e-8;',
        '      for (var d: u32 = tid; d < hd; d = d + 64u) { amx = max(amx, abs(buf[base + d])); }',
        '      sh[tid] = amx; workgroupBarrier();',
        '      for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); } workgroupBarrier(); }',
        '      let sc = sh[0]; let invS = 1.0 / sc; let hd4 = hd >> 2u; let dst = ((dyn.x + tok) * cfg.nH + hh) * (hd4 + 1u);',
        '      for (var d: u32 = tid; d < hd4; d = d + 64u) {',
        '        let s0 = base + d * 4u;',
        '        kvCache[dst + d] = pack4x8snorm(vec4<f32>(buf[s0], buf[s0 + 1u], buf[s0 + 2u], buf[s0 + 3u]) * invS);',
        '      }',
        '      if (tid == 0u) { kvCache[dst + hd4] = bitcast<u32>(sc); }',
        '    } else {',
        '      let dst = ((dyn.x + tok) * cfg.kvDim + hBase) >> 1u; let hd2 = hd >> 1u;',
        '      for (var d: u32 = tid; d < hd2; d = d + 64u) {',
        '        let s0 = base + d * 2u;',
        '        kvCache[dst + d] = pack2x16float(vec2<f32>(buf[s0], buf[s0 + 1u]));',
        '      }',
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
        'var<workgroup> shQ: array<f32, 256>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tok = wid.y; let tid = lid.x; let pos = dyn.x + tok; let hd = cfg.hd; let hd2 = hd >> 1u; let kvDim = cfg.kvDim;',
        '  let gqa = cfg.H / cfg.H_kv; let kvH = hh / gqa; let bq = tok * cfg.H * hd + hh * hd; let bkv = kvH * hd; let scBase = (tok * cfg.H + hh) * cfg.ctx;',
        '  let t0 = select(0u, pos - cfg.win + 1u, cfg.win > 0u && pos >= cfg.win);',
        '  let sc1 = bitcast<f32>(cfg.sc1Bits);',
        '  let useShQ = hd <= 256u;',
        '  if (useShQ) { for (var d: u32 = tid; d < hd; d = d + 64u) { shQ[d] = q[bq + d]; } }',
        '  workgroupBarrier();',
        '  let isQ8 = cfg.pad == 1u; let hd4 = hd >> 2u; let q8HeadW = hd4 + 1u;',
        '  var lmax: f32 = -3.4028234e38;',
        '  for (var t: u32 = t0 + tid; t <= pos; t = t + 64u) {',
        '    var dotv: f32 = 0.0;',
        '    if (isQ8) {',
        '      let ko = (t * cfg.H_kv + kvH) * q8HeadW; let kSc = bitcast<f32>(kCache[ko + hd4]);',
        '      if (useShQ) {',
        '        for (var d: u32 = 0u; d < hd4; d = d + 1u) { let d4 = d * 4u; dotv += dot(vec4<f32>(shQ[d4], shQ[d4+1u], shQ[d4+2u], shQ[d4+3u]), unpack4x8snorm(kCache[ko + d])); }',
        '      } else {',
        '        for (var d: u32 = 0u; d < hd4; d = d + 1u) { let d4 = bq + d * 4u; dotv += dot(vec4<f32>(q[d4], q[d4+1u], q[d4+2u], q[d4+3u]), unpack4x8snorm(kCache[ko + d])); }',
        '      }',
        '      dotv *= kSc;',
        '    } else {',
        '      let ko = (t * kvDim + bkv) >> 1u;',
        '      if (useShQ) {',
        '        for (var d: u32 = 0u; d < hd2; d = d + 1u) { let k2 = unpack2x16float(kCache[ko + d]); dotv += shQ[d * 2u] * k2.x + shQ[d * 2u + 1u] * k2.y; }',
        '      } else {',
        '        for (var d: u32 = 0u; d < hd2; d = d + 1u) { let k2 = unpack2x16float(kCache[ko + d]); dotv += q[bq + d * 2u] * k2.x + q[bq + d * 2u + 1u] * k2.y; }',
        '      }',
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
        '  if (isQ8) {',
        '    for (var d0: u32 = 0u; d0 < hd4; d0 = d0 + 64u) {',
        '      let d = d0 + tid; let valid = d < hd4;',
        '      var acc: vec4<f32> = vec4<f32>(0.0);',
        '      for (var tb: u32 = t0; tb <= pos; tb = tb + 64u) {',
        '        let tk = tb + tid;',
        '        sh[tid] = select(0.0, sc[scBase + tk] * invZ * bitcast<f32>(vCache[(tk * cfg.H_kv + kvH) * q8HeadW + hd4]), tk <= pos);',
        '        workgroupBarrier();',
        '        if (valid) {',
        '          let lim = min(64u, pos - tb + 1u);',
        '          for (var k: u32 = 0u; k < lim; k = k + 1u) {',
        '            acc += sh[k] * unpack4x8snorm(vCache[((tb + k) * cfg.H_kv + kvH) * q8HeadW + d]);',
        '          }',
        '        }',
        '        workgroupBarrier();',
        '      }',
        '      if (valid) { let o4 = bq + d * 4u; out[o4] = acc.x; out[o4+1u] = acc.y; out[o4+2u] = acc.z; out[o4+3u] = acc.w; }',
        '    }',
        '  } else {',
        '    for (var d0: u32 = 0u; d0 < hd2; d0 = d0 + 64u) {',
        '      let d = d0 + tid; let valid = d < hd2;',
        '      var acc: vec2<f32> = vec2<f32>(0.0, 0.0);',
        '      for (var tb: u32 = t0; tb <= pos; tb = tb + 64u) {',
        '        let tk = tb + tid;',
        '        sh[tid] = select(0.0, sc[scBase + tk] * invZ, tk <= pos);',
        '        workgroupBarrier();',
        '        if (valid) {',
        '          let lim = min(64u, pos - tb + 1u);',
        '          for (var k: u32 = 0u; k < lim; k = k + 1u) {',
        '            acc += sh[k] * unpack2x16float(vCache[(((tb + k) * kvDim + bkv) >> 1u) + d]);',
        '          }',
        '        }',
        '        workgroupBarrier();',
        '      }',
        '      if (valid) { out[bq + d * 2u] = acc.x; out[bq + d * 2u + 1u] = acc.y; }',
        '    }',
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
      const wgslPleFinish = [
        'struct PfCfg { pd: u32, hasNorm: u32, invDBits: u32, scTokBits: u32, epsBits: u32, pad0: u32, pad1: u32, pad2: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: PfCfg;',
        '@group(0) @binding(1) var<storage, read_write> ple: array<f32>;',
        '@group(0) @binding(2) var<storage, read> tok: array<f32>;',
        '@group(0) @binding(3) var<storage, read> normW: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let l = wid.x; let tid = lid.x; let pd = cfg.pd; let base = l * pd;',
        '  let invD = bitcast<f32>(cfg.invDBits); let scTok = bitcast<f32>(cfg.scTokBits); let eps = bitcast<f32>(cfg.epsBits);',
        '  var ss: f32 = 0.0;',
        '  for (var j: u32 = tid; j < pd; j = j + 64u) { let v = ple[base + j] * invD; ple[base + j] = v; ss += v * v; }',
        '  sh[tid] = ss; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] += sh[tid + st]; } workgroupBarrier(); }',
        '  let inv = select(1.0, inverseSqrt(sh[0] / f32(pd) + eps), cfg.hasNorm != 0u);',
        '  for (var j: u32 = tid; j < pd; j = j + 64u) {',
        '    let p = ple[base + j] * select(1.0, inv * normW[j], cfg.hasNorm != 0u);',
        '    ple[base + j] = (p + tok[base + j] * scTok) * 0.7071067811865475;',
        '  }',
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
        'var<workgroup> sh: array<f32, 1024>;',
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
        '  let kh = hh % cfg.nKH; let qb = kh * dk; let kb = kOff + kh * dk; let vb = vOff + hh * dv; let yb = hh * dv;',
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
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { let gv = gate[yb + j]; let gs = 1.0 / (1.0 + exp(-gv)); yOut[yb + j] *= select(gv * gs, gs, (cfg.flags & 32u) != 0u); }',
        '  }',
        '}'
      ].join('\n');

      const mkPipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: code }), entryPoint: 'main' } });
      const pipeF32 = mkPipe(wgslF32), pipeQ8 = mkPipe(wgslQ8), pipeQ4 = mkPipe(wgslQ4), pipeQ2K = mkPipe(wgslQ2K), pipeQ3K = mkPipe(wgslQ3K), pipeQ4K = mkPipe(wgslQ4K), pipeQ5K = mkPipe(wgslQ5K), pipeQ6K = mkPipe(wgslQ6K), pipePTQ1 = mkPipe(wgslPTQ1), pipeT158 = mkPipe(wgslT158), pipeIQ4NL = mkPipe(wgslIQ4NL), pipeIQ4XS = mkPipe(wgslIQ4XS), pipeIQ1S = mkPipe(wgslIQ1S), pipeIQ1M = mkPipe(wgslIQ1M), pipeIQ2XXS = mkPipe(wgslIQ2XXS), pipeIQ2XS = mkPipe(wgslIQ2XS), pipeIQ2S = mkPipe(wgslIQ2S), pipeIQ3XXS = mkPipe(wgslIQ3XXS), pipeIQ3S = mkPipe(wgslIQ3S), pipeTQ1 = mkPipe(wgslTQ1), pipeTQ2 = mkPipe(wgslTQ2), pipeQ2G64 = mkPipe(wgslQ2G64), pipeMXFP4 = mkPipe(wgslMXFP4), pipeNVFP4 = mkPipe(wgslNVFP4), pipeActMul = mkPipe(wgslActMul), pipeSitu = mkPipe(wgslSitu), pipeAccum = mkPipe(wgslAccumScale), pipeSiluScale = mkPipe(wgslSiluScale), pipeHcGateMean = mkPipe(wgslHcGateMean);
      const pipeRms = mkPipe(wgslRmsNorm), pipeHeadRopeKv = mkPipe(wgslHeadRopeKv), pipeGqaAttn = mkPipe(wgslGqaAttn), pipeResAdd = mkPipe(wgslResAddScale), pipeSplitQG = mkPipe(wgslSplitQGate), pipeSigGate = mkPipe(wgslSigGate), pipePleAct = mkPipe(wgslPleAct), pipePleFinish = mkPipe(wgslPleFinish), pipeFwht = mkPipe(wgslFwht), pipeDnConv = mkPipe(wgslDnConv), pipeDnRec = mkPipe(wgslDnRec), pipeLogitPost = mkPipe(wgslLogitPost), pipeArgmax1 = mkPipe(wgslArgmax1), pipeArgmax2 = mkPipe(wgslArgmax2);
      const pipeF32B4 = mkPipe(wgslF32Batch4), pipeQ8B4 = mkPipe(wgslQ8Batch4), pipeQ4B4 = mkPipe(wgslQ4Batch4), pipeQ4KB4 = mkPipe(wgslQ4KBatch4), pipeQ6KB4 = mkPipe(wgslQ6KBatch4), pipeMXFP4B4 = mkPipe(wgslMXFP4Batch4), pipeNVFP4B4 = mkPipe(wgslNVFP4Batch4);
      const gpuStats = { submits: 0, prefillSubmits: 0, decodeSubmits: 0, batch4Steps: 0, syncReadbacks: 0 };
      const uActCfg = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const uSituCfg = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const uSituArr = new Uint32Array(4);
      let situBgCached = null, situBgGen = -1;
      const actCfgArr = new Uint32Array(2);
      let actBgCached = null, actBgGen = -1;
      /* ゼロアロケーション用 Uniform & BindGroup プール (hcMixFusedAsync / moeBatchFusedAsync) */
      const uHcSs = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const uHcHm = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const u32Pair = new Uint32Array(2);
      let hcSsBg = null, hcHmBg = null, hcBgGen = -1;
      const uMoeActPool = [], uMoeAccPool = [];
      let moeActBgs = [], moeAccBgs = [], moeBgGen = -1;
      const _ensureMoeSlot = (k) => {
        while (uMoeActPool.length <= k) {
          uMoeActPool.push(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
          uMoeAccPool.push(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
        }
        if (moeBgGen !== ioGen) { moeActBgs.length = 0; moeAccBgs.length = 0; moeBgGen = ioGen; }
        if (!moeActBgs[k] && batchYs[0] && batchYs[1] && batchYs[2]) {
          moeActBgs[k] = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uMoeActPool[k] } },
            { binding: 1, resource: { buffer: batchYs[0] } },
            { binding: 2, resource: { buffer: batchYs[1] } },
            { binding: 3, resource: { buffer: batchYs[2] } }
          ] });
        }
        if (!moeAccBgs[k] && batchYs[3] && uY) {
          moeAccBgs[k] = device.createBindGroup({ layout: pipeAccum.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uMoeAccPool[k] } },
            { binding: 1, resource: { buffer: batchYs[3] } },
            { binding: 2, resource: { buffer: uY } }
          ] });
        }
      };
      const uPtq1Lut = device.createBuffer({ size: PTQ1_LUT.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uPtq1Lut, 0, Float32Array.from(PTQ1_LUT));
      const uIq4nlLut = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIq4nlLut, 0, Float32Array.from(KVALUES_IQ4NL));
      const iqGridPack = new Uint8Array(17536);
      iqGridPack.set(IQ_GRIDS_RAW, 0); iqGridPack.set(KSIGNS_IQ2XS, 17408);
      const uIqGrids = device.createBuffer({ size: 17536, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIqGrids, 0, iqGridPack);
      const iq1GridI32 = new Int32Array(IQ1S_GRID.length);
      for (let i = 0; i < IQ1S_GRID.length; i++) iq1GridI32[i] = IQ1S_GRID[i];
      const uIq1Grid = device.createBuffer({ size: iq1GridI32.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIq1Grid, 0, iq1GridI32);

      /* 重み行列ごとの GPUBuffer 常駐キャッシュ + 使い回し IO バッファ */
      let wCache = new WeakMap();
      const liveBufs = new Set();
      const track = (b) => { liveBufs.add(b); return b; };
      let uX = null, capX = 0, uY = null, uRead = null, capY = 0, ioGen = 0;
      const batchYs = [], batchYCaps = [], batchXs = [], batchXCaps = [], _batchEnts = [], _multiXSlots = [], _multiUniqueX = [];
      const _dimU32 = new Uint32Array(4), _dimF32 = new Float32Array(_dimU32.buffer);
      let _padBuf = new Uint8Array(0);
      const _getPad = (len) => { if (_padBuf.byteLength < len) _padBuf = new Uint8Array(len); return _padBuf.subarray(0, len); };
      const ensureBatchX = (slot, cBytes) => {
        if (slot === 0) { ensureIO(cBytes, 0); return uX; }
        const need = Math.max(4, cBytes);
        if (!batchXs[slot] || need > batchXCaps[slot]) {
          if (batchXs[slot]) { try { batchXs[slot].destroy(); } catch (e) {} liveBufs.delete(batchXs[slot]); }
          batchXCaps[slot] = Math.max(need, (batchXCaps[slot] || 0) * 2, 1024);
          batchXs[slot] = track(device.createBuffer({ size: batchXCaps[slot], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          ioGen++;
        }
        return batchXs[slot];
      };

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
          uY = track(device.createBuffer({ size: capY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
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
        _dimU32[0] = W.r >>> 0; _dimU32[1] = W.c >>> 0;
        device.queue.writeBuffer(uDim, 0, _dimU32.buffer, 0, 8);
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
          else { const padded = _getPad(qPad); padded.fill(0, qBytes); padded.set(qView); device.queue.writeBuffer(uQ, 0, padded); }
          device.queue.writeBuffer(uS, 0, W.s);
          ent = { k: W.k, uDim: uDim, uQ: uQ, uS: uS };
        } else if (W.k === 'q2k' || W.k === 'q3k' || W.k === 'q4k' || W.k === 'q5k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 'iq4xs' || W.k === 'iq1s' || W.k === 'iq1m' || W.k === 'iq2xxs' || W.k === 'iq2xs' || W.k === 'iq2s' || W.k === 'iq3xxs' || W.k === 'iq3s' || W.k === 'tq1' || W.k === 'tq2' || W.k === 't158' || W.k === 'q2g64' || W.k === 'mxfp4' || W.k === 'nvfp4') {
          const padLen = ((W.raw.byteLength + (W.k === 'mxfp4' ? 4 : 0) + 3) & ~3);
          const uRaw = track(device.createBuffer({ size: padLen, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          if (padLen === W.raw.byteLength) device.queue.writeBuffer(uRaw, 0, W.raw);
          else { const padded = _getPad(padLen); padded.fill(0, W.raw.byteLength); padded.set(W.raw); device.queue.writeBuffer(uRaw, 0, padded); }
          if (W.k === 't158' || W.k === 'nvfp4') {
            uDim.destroy(); liveBufs.delete(uDim);
            const uDimT = track(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
            _dimU32[0] = W.r >>> 0; _dimU32[1] = W.c >>> 0; _dimF32[2] = W.scale == null ? 1.0 : W.scale; _dimU32[3] = 0;
            device.queue.writeBuffer(uDimT, 0, _dimU32.buffer, 0, 16);
            ent = { k: W.k, uDim: uDimT, uRaw: uRaw };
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
        batchYs.length = 0; batchYCaps.length = 0; batchXs.length = 0; batchXCaps.length = 0; actBgCached = null; actBgGen = -1; situBgCached = null; situBgGen = -1; hcSsBg = null; hcHmBg = null; hcBgGen = -1; moeActBgs.length = 0; moeAccBgs.length = 0; moeBgGen = -1; dnScratch = null; dnScratchGen++; dnStateMap = new WeakMap(); ioGen++;
      };
      const _pipeForEnt = (ent) => {
        if (ent.k === 'f') return pipeF32;
        if (ent.k === 'ptq1') return pipePTQ1;
        if (ent.k === 'tq1') return pipeTQ1;
        if (ent.k === 'tq2') return pipeTQ2;
        if (ent.k === 'iq4nl') return pipeIQ4NL;
        if (ent.k === 'iq4xs') return pipeIQ4XS;
        if (ent.k === 'iq1s') return pipeIQ1S;
        if (ent.k === 'iq1m') return pipeIQ1M;
        if (ent.k === 'iq2xxs') return pipeIQ2XXS;
        if (ent.k === 'iq2xs') return pipeIQ2XS;
        if (ent.k === 'iq2s') return pipeIQ2S;
        if (ent.k === 'iq3xxs') return pipeIQ3XXS;
        if (ent.k === 'iq3s') return pipeIQ3S;
        if (ent.k === 'q2k') return pipeQ2K;
        if (ent.k === 'q3k') return pipeQ3K;
        if (ent.k === 'q4k') return pipeQ4K;
        if (ent.k === 'q5k') return pipeQ5K;
        if (ent.k === 'q6k') return pipeQ6K;
        if (ent.k === 't158') return pipeT158;
        if (ent.k === 'q2g64') return pipeQ2G64;
        if (ent.k === 'mxfp4') return pipeMXFP4;
        if (ent.k === 'nvfp4') return pipeNVFP4;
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
        const r4 = (ent.k === 'f' || ent.k === 'q' || ent.k === 'q8' || ent.k === 'q4' || ent.k === 'q4k' || ent.k === 'q6k' || ent.k === 'q2g64' || ent.k === 'ptq1' || ent.k === 'mxfp4' || ent.k === 'nvfp4');
        const outRes = outBuf.buffer ? outBuf : { buffer: outBuf };
        let entries;
        if (ent.k === 'f') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uW } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else if (ent.k === 'iq1s' || ent.k === 'iq1m') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: uIq1Grid } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'iq2xxs' || ent.k === 'iq2xs' || ent.k === 'iq2s' || ent.k === 'iq3xxs' || ent.k === 'iq3s') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: uIqGrids } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'ptq1' || ent.k === 'tq1' || ent.k === 'iq4nl' || ent.k === 'iq4xs') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: (ent.k === 'ptq1' || ent.k === 'tq1') ? uPtq1Lut : uIq4nlLut } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'q2k' || ent.k === 'q3k' || ent.k === 'q4k' || ent.k === 'q5k' || ent.k === 'q6k' || ent.k === 'tq2' || ent.k === 't158' || ent.k === 'q2g64' || ent.k === 'mxfp4' || ent.k === 'nvfp4') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        return { pipe: pipe, bg: device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries }), r4: r4 };
      };
      const _mkMatBgB4 = (ent, inBuf4, outBuf4) => {
        if (!ent || ent.k === 'sharded' || ent.sharded) return null;
        let pipe = null, entries = null;
        if (ent.k === 'f') { pipe = pipeF32B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uW } }, { binding: 2, resource: { buffer: inBuf4 } }, { binding: 3, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q' || ent.k === 'q8') { pipe = pipeQ8B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf4 } }, { binding: 4, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q4') { pipe = pipeQ4B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf4 } }, { binding: 4, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q4k' || ent.k === 'q6k' || ent.k === 'mxfp4' || ent.k === 'nvfp4') {
          pipe = ent.k === 'q4k' ? pipeQ4KB4 : (ent.k === 'q6k' ? pipeQ6KB4 : (ent.k === 'mxfp4' ? pipeMXFP4B4 : pipeNVFP4B4));
          entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: inBuf4 } }, { binding: 3, resource: { buffer: outBuf4 } }];
        } else return null;
        return { pipe: pipe, bg: device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries }), r4: false };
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
      const _f32Tmp = new Float32Array(1), _u32Tmp = new Uint32Array(_f32Tmp.buffer);
      const _f32Bits = (v) => { _f32Tmp[0] = v; return _u32Tmp[0]; };
      const initResident = (M, resOpts) => {
        if (!M || !M.ok || M._lazyLayers || M.posEmb || M.embNormW || M.nfB || M.noRope) return null;
        resOpts = resOpts || {};
        const D = M.D, L = M.L, H = M.H, V = M.V, FF = M.FF, ctx = M.ctx;
        const maxQDim = M.maxQDim || D, maxKvDim = M.maxKvDim || M.kvDim || D;
        const scBytes = H * ctx * 4;
        if (scBytes > maxBindBytes || V * 4 > maxBindBytes) return null;
        let maxDnQkv = 0, maxDnY = 0, maxDnH = 0, hasDn = false, allHd4 = true, f16KvTotal = 0;
        const _wB = (W) => W ? (W.w ? W.w.byteLength : (W.raw ? W.raw.byteLength : (W.q ? W.q.byteLength : 0))) : 0;
        const _layerWB = (b) => {
          let s = _wB(b.q) + _wB(b.k) + _wB(b.v) + _wB(b.o) + _wB(b.attnGate) + _wB(b.g) + _wB(b.u) + _wB(b.d) + _wB(b.pleGate) + _wB(b.pleProj);
          if (b.deltanet) s += _wB(b.deltanet.qkv) + _wB(b.deltanet.gate) + _wB(b.deltanet.outProj) + _wB(b.deltanet.alpha) + _wB(b.deltanet.beta);
          return s;
        };
        let totalLayerWB = 0, maxLayerWB = 0;
        for (let l = 0; l < L; l++) {
          const b = M.blk[l];
          if (!b || b.shortconv || b.mamba2 || b.rwkv || b.moe || b.qkv || b.n1b || b.n2b || !b.g || !b.u || !b.d) return null;
          const lwb = _layerWB(b); totalLayerWB += lwb; if (lwb > maxLayerWB) maxLayerWB = lwb;
          if (b.deltanet) {
            const dn = b.deltanet;
            if (!dn.qkv || !dn.outProj || !dn.ssmA || dn.dk > 256 || (dn.norm && dn.norm.length !== dn.dv)) return null;
            hasDn = true;
            if (dn.qkv.r > maxDnQkv) maxDnQkv = dn.qkv.r;
            if (dn.outProj.c > maxDnY) maxDnY = dn.outProj.c;
            if (dn.nHeads > maxDnH) maxDnH = dn.nHeads;
          } else {
            if (!b.q || !b.o) return null;
            const lhd0 = b.hd || M.hd, lkvD0 = b.kvDim || M.kvDim || D;
            if ((lhd0 & 3) !== 0) allHd4 = false;
            if (!(b.kvSrc !== undefined && b.kvSrc >= 0)) f16KvTotal += ctx * lkvD0 * 4;
          }
          const badH = (W) => W && W.hdmd && (W.hdmd.bs > 1024 || (W.hdmd.bs & (W.hdmd.bs - 1)) !== 0);
          if (badH(b.q) || badH(b.k) || badH(b.v) || badH(b.o) || badH(b.g) || badH(b.u) || badH(b.d) || badH(b.attnGate) || badH(b.pleGate) || badH(b.pleProj)) return null;
          if (b.deltanet && (badH(b.deltanet.qkv) || badH(b.deltanet.gate) || badH(b.deltanet.outProj) || badH(b.deltanet.alpha) || badH(b.deltanet.beta))) return null;
        }
        const O = M.O || M.E;
        if (!O || (O.hdmd && (O.hdmd.bs > 1024 || (O.hdmd.bs & (O.hdmd.bs - 1)) !== 0))) return null;
        const lowMem = !!resOpts.lowMem;
        const vramBudgetBytes = resOpts.vramBudgetMB > 0 ? resOpts.vramBudgetMB * 1024 * 1024 : (lowMem ? Math.min(1536 * 1024 * 1024, Math.floor(maxBufBytes * 0.75)) : 0);
        const useQ8Kv = allHd4 && (resOpts.kvQuant === 'q8' || lowMem || (vramBudgetBytes > 0 && f16KvTotal > vramBudgetBytes * 0.25));
        const q8KvBit = useQ8Kv ? 64 : 0;
        const estKvTotal = useQ8Kv ? Math.ceil(f16KvTotal * 0.55) : f16KvTotal;
        let hotL = L;
        if (vramBudgetBytes > 0 && (totalLayerWB + estKvTotal + _wB(O)) > vramBudgetBytes) {
          let accB = estKvTotal + _wB(O) + maxLayerWB * 2 + 32 * 1024 * 1024;
          hotL = 0;
          for (let l = 0; l < L; l++) {
            const b = M.blk[l];
            if (b.g && b.g._gpuOnly) { hotL = l + 1; continue; }
            const lwb = _layerWB(b);
            if (accB + lwb <= vramBudgetBytes) { accB += lwb; hotL = l + 1; } else break;
          }
          /* ストリーミング対象層が CPU 側に元データを持たない場合は常駐維持 */
          for (let l = hotL; l < L; l++) { if (M.blk[l].g && M.blk[l].g._gpuOnly) hotL = l + 1; }
        }
        const owned = [];
        const mkBuf = (size, usage, initData) => {
          const sz = Math.max(4, (size + 3) & ~3);
          const buf = device.createBuffer({ size: sz, usage: usage });
          owned.push(buf);
          if (initData) device.queue.writeBuffer(buf, 0, initData);
          return buf;
        };
        const mkStgF32 = (arr) => {
          const f = arr instanceof Float32Array ? arr : Float32Array.from(arr);
          return mkBuf(f.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, f);
        };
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
        const maxHdmdC = Math.max(D, FF, maxQDim, maxDnY, 1024);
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
        const gPleTok = (pleDim > 0 && M.pleProj) ? mkBuf(L * pleDim * 4, STG_RW) : null;
        const gPleG = pleDim > 0 ? mkBuf(pleDim * 4, STG_RW) : null;
        let mPleModelProj = null, bgPleFinish = null;
        if (pleDim > 0 && M.pleProj && gPle && gPleTok) {
          const ePmp = getCachedWeight(M.pleProj);
          if (ePmp) {
            mPleModelProj = _mkMatH(M.pleProj, ePmp, gX, gPle);
            const gPleMN = M.pleNorm ? mkStgF32(M.pleNorm) : gDummyRO;
            const uPf = mkUniU32([pleDim, M.pleNorm ? 1 : 0, _f32Bits(1 / Math.sqrt(D)), _f32Bits(Math.sqrt(pleDim)), _f32Bits(M.eps), 0, 0, 0]);
            bgPleFinish = device.createBindGroup({ layout: pipePleFinish.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uPf } }, { binding: 1, resource: { buffer: gPle } },
              { binding: 2, resource: { buffer: gPleTok } }, { binding: 3, resource: { buffer: gPleMN } }
            ] });
          }
        }
        const gSc = mkBuf(scBytes, GPUBufferUsage.STORAGE);
        const gLogits = mkBuf(V * 4, STG_RW);
        const gLogitsRead = mkBuf(V * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const gArgVal = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgIdx = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgBest = mkBuf(8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const gArgRead = mkBuf(8, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const uDyn = mkBuf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const dynTableArr = new Uint32Array(ctx * 4);
        for (let p = 0; p < ctx; p++) dynTableArr[p * 4] = p >>> 0;
        const gDynTable = mkBuf(dynTableArr.byteLength, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, dynTableArr);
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
          const isStreamL = l >= hotL;
          const lhd = b.hd || M.hd, lHkv = b.H_kv || M.H_kv || H, lqD = b.qDim || D, lkvD = b.kvDim || M.kvDim || D;
          const isShared = b.kvSrc !== undefined && b.kvSrc >= 0;
          const eG = isStreamL ? null : getCachedWeight(b.g), eU = isStreamL ? null : getCachedWeight(b.u), eD = isStreamL ? null : getCachedWeight(b.d);
          const ePleG = (!isStreamL && pleDim > 0 && b.pleGate) ? getCachedWeight(b.pleGate) : null;
          const ePleP = (!isStreamL && pleDim > 0 && b.pleProj) ? getCachedWeight(b.pleProj) : null;
          if (!isStreamL && (!eG || !eU || !eD || (b.pleGate && (!ePleG || !ePleP || !gPle)))) return failClean();
          const gN1 = mkStgF32(b.n1), gN2 = mkStgF32(b.n2);
          const bgN1 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN1 } }, { binding: 3, resource: { buffer: gH } }] });
          const bgN2 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN2 } }, { binding: 3, resource: { buffer: gH } }] });
          let dnLayer = null, eQ = null, eK = null, eV = null, eO = null, eAG = null;
          let bgQHead = null, bgKHead = null, bgVHead = null, bgSplitQG = null, bgSigGate = null, bgAttn = null;
          if (b.deltanet) {
            const dn = b.deltanet;
            const eDnQkv = isStreamL ? null : getCachedWeight(dn.qkv), eDnOut = isStreamL ? null : getCachedWeight(dn.outProj);
            const eDnGate = (!isStreamL && dn.gate) ? getCachedWeight(dn.gate) : null;
            const eDnA = (!isStreamL && dn.alpha) ? getCachedWeight(dn.alpha) : null;
            const eDnB = (!isStreamL && dn.beta) ? getCachedWeight(dn.beta) : null;
            if (!isStreamL && (!eDnQkv || !eDnOut || (dn.gate && !eDnGate) || (dn.alpha && !eDnA) || (dn.beta && !eDnB))) return failClean();
            const qkvR = dn.qkv.r, yR = dn.outProj.c, nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv || 4;
            const gConvW = dn.conv ? mkStgF32(dn.conv) : gDummyRO;
            const gConvHist = mkBuf(Math.max(1, (dConv - 1) * qkvR) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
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
            const gHState = mkBuf(nH * dk * dv * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
            const rFlags = (dn.dtBias ? 1 : 0) | (dn.norm ? 2 : 0) | (dn.gate ? 4 : 0) | (dn.alpha ? 8 : 0) | (dn.beta ? 16 : 0) | (dn.sigmoidGate ? 32 : 0);
            const uRec = mkUniU32([nH, nKH, dk, dv, rFlags, epsBits, _f32Bits(1 / Math.sqrt(dk)), 0]);
            const bgRec = device.createBindGroup({ layout: pipeDnRec.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uRec } }, { binding: 1, resource: { buffer: gDnQkvC } },
              { binding: 2, resource: { buffer: gDnAlpha } }, { binding: 3, resource: { buffer: gDnBeta } },
              { binding: 4, resource: { buffer: gParams } }, { binding: 5, resource: { buffer: dn.gate ? gDnGate : gDummyRO } },
              { binding: 6, resource: { buffer: gHState } }, { binding: 7, resource: { buffer: gDnY } }
            ] });
            dnLayer = {
              qkvR: qkvR, yR: yR, nH: nH,
              gConvHist: gConvHist, gHState: gHState,
              mQkv: eDnQkv ? _mkMatH(dn.qkv, eDnQkv, gH, gDnQkv) : null,
              mGate: eDnGate ? _mkMatH(dn.gate, eDnGate, gH, gDnGate) : null,
              mAlpha: eDnA ? _mkMatH(dn.alpha, eDnA, gH, gDnAlpha) : null,
              mBeta: eDnB ? _mkMatH(dn.beta, eDnB, gH, gDnBeta) : null,
              bgConv: bgConv, bgRec: bgRec,
              mOut: eDnOut ? _mkMatH(dn.outProj, eDnOut, gDnY, gT) : null
            };
          } else {
            if (!isShared) {
              const kvBytes = useQ8Kv ? (ctx * lHkv * ((lhd >> 2) + 1) * 4) : (ctx * lkvD * 2);
              if (kvBytes > maxBindBytes || kvBytes > maxBufBytes) return failClean();
              gKCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
              gVCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
            } else {
              gKCache[l] = gKCache[b.kvSrc];
              gVCache[l] = gVCache[b.kvSrc];
            }
            eQ = isStreamL ? null : getCachedWeight(b.q); eO = isStreamL ? null : getCachedWeight(b.o);
            eK = (!isStreamL && !isShared && b.k) ? getCachedWeight(b.k) : null;
            eV = (!isStreamL && !isShared && b.v) ? getCachedWeight(b.v) : null;
            eAG = (!isStreamL && b.attnGate) ? getCachedWeight(b.attnGate) : null;
            if (!isStreamL && (!eQ || !eO || (!isShared && !eK) || (!isShared && !eV && !M.vNorm) || (b.attnGate && !eAG))) return failClean();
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
              const uKHead = mkUniU32([lHkv, lhd, rotDim, neoxBit | (b.kn ? 2 : 0) | 8 | 16 | (b.kb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
              bgKHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uKHead } }, { binding: 1, resource: { buffer: uDyn } },
                { binding: 2, resource: { buffer: gK } }, { binding: 3, resource: { buffer: gKn } },
                { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
                { binding: 6, resource: { buffer: gKCache[l] } }, { binding: 7, resource: { buffer: gKb } }
              ] });
              const gVb = b.vb ? mkStgF32(b.vb) : gDummyRO;
              const uVHead = mkUniU32([lHkv, lhd, rotDim, (M.vNorm ? 4 : 0) | 16 | (b.vb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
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
            if (b.qGateInterleaved || b.attnGate) {
              const uSG = mkUniU32([lqD, 0]);
              bgSigGate = device.createBindGroup({ layout: pipeSigGate.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uSG } }, { binding: 1, resource: { buffer: gA } },
                { binding: 2, resource: { buffer: gAttnG } }
              ] });
            }
            const sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(lhd));
            const uAttn = mkUniU32([H, lHkv, lhd, lkvD, b.win || 0, _f32Bits(sc1), ctx, useQ8Kv ? 1 : 0]);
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
          const hasPleLayer = !!(pleDim > 0 && b.pleGate && b.pleProj && gPle);
          if (b.lsc !== undefined && !hasPleLayer) {
            const uResLsc = mkUniU32([D, resScBits, _f32Bits(b.lsc), 0]);
            bgResFfn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResLsc } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: b.pfn ? gT2 : gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
          } else if (b.pfn) {
            bgResFfn = bgResT2;
          }
          let mPleGate = null, bgPleAct = null, mPleProj = null, bgPleNorm = null, bgResPle = null;
          if (hasPleLayer) {
            mPleGate = ePleG ? _mkMatH(b.pleGate, ePleG, gX, gPleG) : null;
            const uPle = mkUniU32([pleDim, l * pleDim]);
            bgPleAct = device.createBindGroup({ layout: pipePleAct.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uPle } }, { binding: 1, resource: { buffer: gPleG } }, { binding: 2, resource: { buffer: gPle } }] });
            mPleProj = ePleP ? _mkMatH(b.pleProj, ePleP, gPleG, gT) : null;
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
            stream: isStreamL, _blk: isStreamL ? b : null, hasPleLayer: hasPleLayer,
            dn: dnLayer,
            isShared: isShared, copyKv: !dnLayer && !isShared && !b.v, lqD: lqD, lkvD: lkvD, lHkv: lHkv, ff: b.g.r,
            qR: b.q ? b.q.r : 0, kR: b.k ? b.k.r : 0, vR: b.v ? b.v.r : 0,
            bgN1: bgN1, bgN2: bgN2, bgAct: bgActL,
            mQ: eQ ? _mkMatH(b.q, eQ, gH, b.qGateInterleaved ? gQGate : gQ) : null,
            mK: eK ? _mkMatH(b.k, eK, gH, gK) : null, mV: eV ? _mkMatH(b.v, eV, gH, gV) : null,
            mAG: eAG ? _mkMatH(b.attnGate, eAG, gH, gAttnG) : null, bgSplitQG: bgSplitQG, bgSigGate: bgSigGate,
            bgQHead: bgQHead, bgKHead: bgKHead, bgVHead: bgVHead, bgAttn: bgAttn,
            mO: eO ? _mkMatH(b.o, eO, gA, gT) : null, bgPan: bgPan, bgResAttn: bgResAttn,
            mG: eG ? _mkMatH(b.g, eG, gH, gGate) : null, mU: eU ? _mkMatH(b.u, eU, gH, gUp) : null, mD: eD ? _mkMatH(b.d, eD, gFfnIn, gT) : null,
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
        /* 専用 Prefill Batch-4 GEMM パイプライン (Q4_0 / Q4_K / Q8_0 / F32 の重みを1回読込で4トークン同時計算: VRAM帯域 4倍効率化) */
        let b4 = null;
        if (!hasDn && pleDim === 0 && hotL === L && !lowMem && 4 * scBytes <= maxBindBytes) {
          let canB4 = true;
          for (let l = 0; l < L; l++) {
            const b = M.blk[l];
            if (b.qGateInterleaved || b.attnGate || b.ob || (b.q && b.q.hdmd) || (b.k && b.k.hdmd) || (b.v && b.v.hdmd) || (b.o && b.o.hdmd) || b.g.hdmd || b.u.hdmd || b.d.hdmd) { canB4 = false; break; }
            const okK = (W) => !W || (W.k === 'f' || W.k === 'q8' || W.k === 'q4' || W.k === 'q4k');
            if (!okK(b.q) || !okK(b.k) || !okK(b.v) || !okK(b.o) || !okK(b.g) || !okK(b.u) || !okK(b.d)) { canB4 = false; break; }
          }
          if (canB4) {
            const b4Owned = [];
            const mkB4 = (sz, usage, init) => {
              const b2 = device.createBuffer({ size: Math.max(4, (sz + 3) & ~3), usage: usage });
              b4Owned.push(b2);
              if (init) device.queue.writeBuffer(b2, 0, init);
              return b2;
            };
            const mkB4Uni = (vals) => mkB4(vals.length * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, new Uint32Array(vals));
            const mkB4F32 = (arr) => { const f = arr instanceof Float32Array ? arr : Float32Array.from(arr); return mkB4(f.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, f); };
            const gX4 = mkB4(4 * D * 4, STG_RW), gH4 = mkB4(4 * D * 4, STG_RW), gT4 = mkB4(4 * D * 4, STG_RW), gT24 = mkB4(4 * D * 4, STG_RW);
            const gQ4 = mkB4(4 * maxQDim * 4, STG_RW), gK4 = mkB4(4 * maxKvDim * 4, STG_RW), gV4 = mkB4(4 * maxKvDim * 4, STG_RW), gA4 = mkB4(4 * maxQDim * 4, STG_RW);
            const gGate4 = mkB4(4 * FF * 4, STG_RW), gUp4 = mkB4(4 * FF * 4, STG_RW), gFfnIn4 = mkB4(4 * FF * 4, STG_RW);
            const gSc4 = mkB4(4 * scBytes, GPUBufferUsage.STORAGE);
            const uResPlain4 = mkB4Uni([4 * D, resScBits, oneBits, 0]);
            const bgResT4 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gT4 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            const bgResT24 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gT24 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            const uActFfn4 = mkB4Uni([4 * FF, M.act === 'gelu' ? 1 : 0]);
            const bgActFfn4 = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uActFfn4 } }, { binding: 1, resource: { buffer: gGate4 } }, { binding: 2, resource: { buffer: gUp4 } }, { binding: 3, resource: { buffer: gFfnIn4 } }] });
            const b4Layers = new Array(L);
            for (let l = 0; l < L; l++) {
              const b = M.blk[l], ly = layers[l];
              const isShared = ly.isShared, lhd = b.hd || M.hd, lHkv = ly.lHkv, lkvD = ly.lkvD;
              const mQ = _mkMatBgB4(getCachedWeight(b.q), gH4, gQ4);
              const mK = (!isShared && b.k) ? _mkMatBgB4(getCachedWeight(b.k), gH4, gK4) : null;
              const mV = (!isShared && b.v) ? _mkMatBgB4(getCachedWeight(b.v), gH4, gV4) : null;
              const mO = _mkMatBgB4(getCachedWeight(b.o), gA4, gT4);
              const mG = _mkMatBgB4(getCachedWeight(b.g), gH4, gGate4);
              const mU = _mkMatBgB4(getCachedWeight(b.u), gH4, gUp4);
              const mD = _mkMatBgB4(getCachedWeight(b.d), gFfnIn4, gT4);
              if (!mQ || !mO || !mG || !mU || !mD || (!isShared && !mK) || (!isShared && b.v && !mV)) { canB4 = false; break; }
              const gN1 = mkB4F32(b.n1);
              const gN2 = mkB4F32(b.n2);
              const bgN1 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gN1 } }, { binding: 3, resource: { buffer: gH4 } }] });
              const bgN2 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gN2 } }, { binding: 3, resource: { buffer: gH4 } }] });
              const cCos = b.swa ? gCosSwa : gCos, cSin = b.swa ? gSinSwa : gSin;
              const rDimCfg = b.swa ? (M.ropeDimSwa || 0) : (M.ropeDim || 0), rotDim = (rDimCfg > 0 && rDimCfg < lhd) ? rDimCfg : lhd, neoxBit = M.ropeNeox ? 1 : 0;
              const gQn = b.qn ? mkB4F32(b.qn) : gDummyRO;
              const gQb = b.qb ? mkB4F32(b.qb) : gDummyRO;
              const uQHead = mkB4Uni([H, lhd, rotDim, neoxBit | (b.qn ? 2 : 0) | 8 | (b.qb ? 32 : 0), lkvD, epsBits, 0, 0]);
              const bgQHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gQ4 } }, { binding: 3, resource: { buffer: gQn } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gDummyRW } }, { binding: 7, resource: { buffer: gQb } }] });
              let bgKHead = null, bgVHead = null;
              if (!isShared) {
                const gKn = b.kn ? mkB4F32(b.kn) : gDummyRO;
                const gKb = b.kb ? mkB4F32(b.kb) : gDummyRO;
                const uKHead = mkB4Uni([lHkv, lhd, rotDim, neoxBit | (b.kn ? 2 : 0) | 8 | 16 | (b.kb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
                bgKHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uKHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gK4 } }, { binding: 3, resource: { buffer: gKn } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gKCache[l] } }, { binding: 7, resource: { buffer: gKb } }] });
                const gVb = b.vb ? mkB4F32(b.vb) : gDummyRO;
                const uVHead = mkB4Uni([lHkv, lhd, rotDim, (M.vNorm ? 4 : 0) | 16 | (b.vb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
                bgVHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uVHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gV4 } }, { binding: 3, resource: { buffer: gDummyRO } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gVCache[l] } }, { binding: 7, resource: { buffer: gVb } }] });
              }
              const sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(lhd));
              const uAttn = mkB4Uni([H, lHkv, lhd, lkvD, b.win || 0, _f32Bits(sc1), ctx, useQ8Kv ? 1 : 0]);
              const bgAttn = device.createBindGroup({ layout: pipeGqaAttn.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uAttn } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gQ4 } }, { binding: 3, resource: { buffer: gKCache[l] } }, { binding: 4, resource: { buffer: gVCache[l] } }, { binding: 5, resource: { buffer: gSc4 } }, { binding: 6, resource: { buffer: gA4 } }] });
              let bgPan = null, bgPfn = null, bgResAttn = bgResT4, bgResFfn = bgResT4;
              if (b.pan) { const gPan = mkB4F32(b.pan); bgPan = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT4 } }, { binding: 2, resource: { buffer: gPan } }, { binding: 3, resource: { buffer: gT24 } }] }); bgResAttn = bgResT24; }
              if (b.pfn) { const gPfn = mkB4F32(b.pfn); bgPfn = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT4 } }, { binding: 2, resource: { buffer: gPfn } }, { binding: 3, resource: { buffer: gT24 } }] }); }
              if (b.lsc !== undefined) { const uResLsc4 = mkB4Uni([4 * D, resScBits, _f32Bits(b.lsc), 0]); bgResFfn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResLsc4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: b.pfn ? gT24 : gT4 } }, { binding: 3, resource: { buffer: gDummyRO } }] }); }
              else if (b.pfn) bgResFfn = bgResT24;
              let bgAct = bgActFfn4;
              if (b.g.r !== FF) { const uAL4 = mkB4Uni([4 * b.g.r, M.act === 'gelu' ? 1 : 0]); bgAct = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uAL4 } }, { binding: 1, resource: { buffer: gGate4 } }, { binding: 2, resource: { buffer: gUp4 } }, { binding: 3, resource: { buffer: gFfnIn4 } }] }); }
              b4Layers[l] = { isShared: isShared, copyKv: ly.copyKv, lkvD: lkvD, lHkv: lHkv, qR: ly.qR, kR: ly.kR, vR: ly.vR, ff: ly.ff, bgN1: bgN1, bgN2: bgN2, mQ: mQ, mK: mK, mV: mV, bgQHead: bgQHead, bgKHead: bgKHead, bgVHead: bgVHead, bgAttn: bgAttn, mO: mO, bgPan: bgPan, bgResAttn: bgResAttn, mG: mG, mU: mU, bgAct: bgAct, mD: mD, bgPfn: bgPfn, bgResFfn: bgResFfn };
            }
            if (canB4) {
              for (let k = 0; k < b4Owned.length; k++) owned.push(b4Owned[k]);
              b4 = { gX4: gX4, gK4: gK4, gV4: gV4, layers: b4Layers };
            } else {
              for (let k = 0; k < b4Owned.length; k++) { try { b4Owned[k].destroy(); } catch (e) {} }
            }
          }
        }
        /* Ping-Pong ストリーミング層用オンデマンド重みバインド/解放ヘルパ */
        const bindStreamLayer = (ly) => {
          const b = ly._blk;
          if (!b) return false;
          const eG = getCachedWeight(b.g), eU = getCachedWeight(b.u), eD = getCachedWeight(b.d);
          if (!eG || !eU || !eD) return false;
          ly.mG = _mkMatH(b.g, eG, gH, gGate); ly.mU = _mkMatH(b.u, eU, gH, gUp); ly.mD = _mkMatH(b.d, eD, gFfnIn, gT);
          if (ly.dn) {
            const dn = b.deltanet;
            const eQ = getCachedWeight(dn.qkv), eO = getCachedWeight(dn.outProj);
            const eGt = dn.gate ? getCachedWeight(dn.gate) : null, eA = dn.alpha ? getCachedWeight(dn.alpha) : null, eB = dn.beta ? getCachedWeight(dn.beta) : null;
            if (!eQ || !eO || (dn.gate && !eGt) || (dn.alpha && !eA) || (dn.beta && !eB)) return false;
            ly.dn.mQkv = _mkMatH(dn.qkv, eQ, gH, gDnQkv); ly.dn.mOut = _mkMatH(dn.outProj, eO, gDnY, gT);
            ly.dn.mGate = eGt ? _mkMatH(dn.gate, eGt, gH, gDnGate) : null;
            ly.dn.mAlpha = eA ? _mkMatH(dn.alpha, eA, gH, gDnAlpha) : null;
            ly.dn.mBeta = eB ? _mkMatH(dn.beta, eB, gH, gDnBeta) : null;
          } else {
            const eQ = getCachedWeight(b.q), eO = getCachedWeight(b.o);
            const eK = !ly.isShared && b.k ? getCachedWeight(b.k) : null, eV = !ly.isShared && b.v ? getCachedWeight(b.v) : null;
            const eAG = b.attnGate ? getCachedWeight(b.attnGate) : null;
            if (!eQ || !eO || (!ly.isShared && !eK) || (!ly.isShared && b.v && !eV) || (b.attnGate && !eAG)) return false;
            ly.mQ = _mkMatH(b.q, eQ, gH, b.qGateInterleaved ? gQGate : gQ); ly.mO = _mkMatH(b.o, eO, gA, gT);
            ly.mK = eK ? _mkMatH(b.k, eK, gH, gK) : null; ly.mV = eV ? _mkMatH(b.v, eV, gH, gV) : null;
            ly.mAG = eAG ? _mkMatH(b.attnGate, eAG, gH, gAttnG) : null;
          }
          if (ly.hasPleLayer) {
            const ePG = getCachedWeight(b.pleGate), ePP = getCachedWeight(b.pleProj);
            if (!ePG || !ePP) return false;
            ly.mPleGate = _mkMatH(b.pleGate, ePG, gX, gPleG); ly.mPleProj = _mkMatH(b.pleProj, ePP, gPleG, gT);
          }
          return true;
        };
        const unbindStreamLayer = (ly) => {
          const b = ly._blk;
          if (!b) return;
          releaseWeight(b.g); releaseWeight(b.u); releaseWeight(b.d);
          if (b.deltanet) { releaseWeight(b.deltanet.qkv); releaseWeight(b.deltanet.outProj); releaseWeight(b.deltanet.gate); releaseWeight(b.deltanet.alpha); releaseWeight(b.deltanet.beta); }
          else { releaseWeight(b.q); releaseWeight(b.k); releaseWeight(b.v); releaseWeight(b.o); releaseWeight(b.attnGate); }
          if (ly.hasPleLayer) { releaseWeight(b.pleGate); releaseWeight(b.pleProj); }
          ly.mQ = ly.mK = ly.mV = ly.mO = ly.mAG = ly.mG = ly.mU = ly.mD = ly.mPleGate = ly.mPleProj = null;
          if (ly.dn) { ly.dn.mQkv = ly.dn.mGate = ly.dn.mAlpha = ly.dn.mBeta = ly.dn.mOut = null; }
        };
        return {
          M: M, D: D, L: L, H: H, V: V, FF: FF, pleDim: pleDim, hotL: hotL, streamingLayers: hotL < L, kvQuant: useQ8Kv ? 'q8' : 'f16', vramBudgetMB: vramBudgetBytes ? Math.round(vramBudgetBytes / (1024 * 1024)) : 0, hasGpuPle: !!(mPleModelProj && bgPleFinish), hasBatch4: !!b4, b4: b4, owned: owned, dynArr: new Uint32Array(4), pleF32: pleDim > 0 ? new Float32Array(L * pleDim) : null, _resObj: { ok: true, argmax: -1 },
          gX: gX, gK: gK, gV: gV, gPle: gPle, gPleTok: gPleTok, mPleModelProj: mPleModelProj, bgPleFinish: bgPleFinish, gLogits: gLogits, gLogitsRead: gLogitsRead, gArgBest: gArgBest, gArgRead: gArgRead, uDyn: uDyn, gDynTable: gDynTable, gXPrefill: null, capXPrefill: 0, gPlePrefill: null, capPlePrefill: 0,
          bgActFfn: bgActFfn, layers: layers, bgNf: bgNf, mHead: mHead, bgLogitPost: bgLogitPost, bgArg1: bgArg1, bgArg2: bgArg2, bindStreamLayer: bindStreamLayer, unbindStreamLayer: unbindStreamLayer,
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
      const _encodeOneResidentLayer = (enc, p, rs, ly, wgD) => {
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
        return p;
      };
      const _encodeResidentBody = (enc, rs, hasPle) => {
        const wgD = Math.ceil(rs.D / 64);
        let p = enc.beginComputePass();
        if (rs.hasGpuPle && hasPle) {
          _dispMatH(p, rs.mPleModelProj, rs.L * rs.pleDim);
          p.setPipeline(pipePleFinish); p.setBindGroup(0, rs.bgPleFinish); p.dispatchWorkgroups(rs.L);
        }
        const lim = rs.hotL !== undefined ? rs.hotL : rs.L;
        for (let l = 0; l < lim; l++) p = _encodeOneResidentLayer(enc, p, rs, rs.layers[l], wgD);
        return p;
      };
      /* 低VRAM Ping-Pong ストリーミング実行: 常駐外層 (hotL..L-1) を 1層ずつ GPU 上で完結実行し即解放 (VRAM O(1) 制限) */
      const _runStreamLayersAsync = async (rs, isPrefill) => {
        const wgD = Math.ceil(rs.D / 64);
        for (let l = rs.hotL; l < rs.L; l++) {
          const ly = rs.layers[l];
          if (!rs.bindStreamLayer(ly)) return false;
          const enc = device.createCommandEncoder();
          let p = enc.beginComputePass();
          p = _encodeOneResidentLayer(enc, p, rs, ly, wgD);
          p.end();
          device.queue.submit([enc.finish()]);
          gpuStats.submits++;
          if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
          if (typeof device.queue.onSubmittedWorkDone === 'function') await device.queue.onSubmittedWorkDone();
          rs.unbindStreamLayer(ly);
        }
        return true;
      };
      const _encodeResidentBatch4 = (enc, rs) => {
        const b4 = rs.b4, wgD4 = Math.ceil((4 * rs.D) / 64);
        let p = enc.beginComputePass();
        for (let l = 0; l < rs.L; l++) {
          const ly = b4.layers[l];
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN1); p.dispatchWorkgroups(4);
          _dispMat(p, ly.mQ, ly.qR);
          if (ly.mK) _dispMat(p, ly.mK, ly.kR);
          if (ly.mV) _dispMat(p, ly.mV, ly.vR);
          if (ly.copyKv) {
            p.end();
            enc.copyBufferToBuffer(b4.gK4, 0, b4.gV4, 0, 4 * ly.lkvD * 4);
            p = enc.beginComputePass();
          }
          p.setPipeline(pipeHeadRopeKv);
          p.setBindGroup(0, ly.bgQHead); p.dispatchWorkgroups(rs.H, 4);
          if (!ly.isShared) {
            p.setBindGroup(0, ly.bgKHead); p.dispatchWorkgroups(ly.lHkv, 4);
            p.setBindGroup(0, ly.bgVHead); p.dispatchWorkgroups(ly.lHkv, 4);
          }
          p.setPipeline(pipeGqaAttn); p.setBindGroup(0, ly.bgAttn); p.dispatchWorkgroups(rs.H, 4);
          _dispMat(p, ly.mO, rs.D);
          if (ly.bgPan) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPan); p.dispatchWorkgroups(4); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResAttn); p.dispatchWorkgroups(wgD4);
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN2); p.dispatchWorkgroups(4);
          _dispMat(p, ly.mG, ly.ff);
          _dispMat(p, ly.mU, ly.ff);
          p.setPipeline(pipeActMul); p.setBindGroup(0, ly.bgAct); p.dispatchWorkgroups(Math.ceil((4 * ly.ff) / 64));
          _dispMat(p, ly.mD, rs.D);
          if (ly.bgPfn) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPfn); p.dispatchWorkgroups(4); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResFfn); p.dispatchWorkgroups(wgD4);
        }
        p.end();
      };
      const _finishResidentHead = async (enc, p, rs, greedyArgmax, logitsOut, isPrefill) => {
        p.setPipeline(pipeRms); p.setBindGroup(0, rs.bgNf); p.dispatchWorkgroups(1);
        _dispMatH(p, rs.mHead, rs.V);
        if (rs.bgLogitPost) { p.setPipeline(pipeLogitPost); p.setBindGroup(0, rs.bgLogitPost); p.dispatchWorkgroups(Math.ceil(rs.V / 64)); }
        const res = rs._resObj;
        if (greedyArgmax) {
          p.setPipeline(pipeArgmax1); p.setBindGroup(0, rs.bgArg1); p.dispatchWorkgroups(256);
          p.setPipeline(pipeArgmax2); p.setBindGroup(0, rs.bgArg2); p.dispatchWorkgroups(1);
          p.end();
          enc.copyBufferToBuffer(rs.gArgBest, 0, rs.gArgRead, 0, 8);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
          await rs.gArgRead.mapAsync(GPUMapMode.READ, 0, 8);
          const rawArg = rs.gArgRead.getMappedRange(0, 8);
          const bestId = new Uint32Array(rawArg, 0, 1)[0];
          const bestVal = new Float32Array(rawArg, 4, 1)[0];
          rs.gArgRead.unmap();
          res.ok = Number.isFinite(bestVal) && bestId < rs.V;
          res.argmax = res.ok ? bestId : -1;
          return res;
        }
        p.end();
        enc.copyBufferToBuffer(rs.gLogits, 0, rs.gLogitsRead, 0, rs.V * 4);
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.syncReadbacks++;
        if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
        await rs.gLogitsRead.mapAsync(GPUMapMode.READ, 0, rs.V * 4);
        const view = new Float32Array(rs.gLogitsRead.getMappedRange(0, rs.V * 4));
        const ok = view.length >= rs.V && Number.isFinite(view[0]) && Number.isFinite(view[rs.V - 1]);
        if (ok && logitsOut) for (let i = 0; i < rs.V; i++) logitsOut[i] = view[i];
        rs.gLogitsRead.unmap();
        res.ok = ok; res.argmax = -1;
        return res;
      };
      const _clearResidentRec = (enc, rs) => {
        for (let l = 0; l < rs.L; l++) {
          const dn = rs.layers[l] && rs.layers[l].dn;
          if (dn) { enc.clearBuffer(dn.gConvHist); enc.clearBuffer(dn.gHState); }
        }
      };
      const stepResidentAsync = async (rs, xIn, pos, wantLogits, greedyArgmax, logitsOut, pleIn) => {
        const xArr = _toF32(xIn);
        rs.dynArr[0] = pos >>> 0;
        device.queue.writeBuffer(rs.gX, 0, xArr.buffer, xArr.byteOffset, rs.D * 4);
        device.queue.writeBuffer(rs.uDyn, 0, rs.dynArr);
        if (rs.gPle && pleIn) {
          const pf = rs.pleF32;
          for (let i = 0; i < pf.length; i++) pf[i] = pleIn[i];
          device.queue.writeBuffer(rs.hasGpuPle ? rs.gPleTok : rs.gPle, 0, pf);
        }
        const enc = device.createCommandEncoder();
        if (pos === 0) _clearResidentRec(enc, rs);
        const p = _encodeResidentBody(enc, rs, !!pleIn);
        if (rs.streamingLayers) {
          p.end();
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; if (wantLogits) gpuStats.decodeSubmits++; else gpuStats.prefillSubmits++;
          if (!(await _runStreamLayersAsync(rs, !wantLogits))) { rs._resObj.ok = false; rs._resObj.argmax = -1; return rs._resObj; }
          if (wantLogits) {
            const encH = device.createCommandEncoder();
            return _finishResidentHead(encH, encH.beginComputePass(), rs, greedyArgmax, logitsOut, false);
          }
          rs._resObj.ok = true; rs._resObj.argmax = -1;
          return rs._resObj;
        }
        if (wantLogits) return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, false);
        p.end();
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.prefillSubmits++;
        rs._resObj.ok = true; rs._resObj.argmax = -1;
        return rs._resObj;
      };
      /* 専用 Prefill パイプライン: Batch-4 GEMM (4x 重み再利用) + 単一 Submit 融合 Prefill + 低VRAM Ping-Pong ストリーミング */
      const prefillResidentAsync = async (rs, xFlat, startPos, count, wantLastLogits, greedyArgmax, logitsOut, pleFlat) => {
        if (count <= 0) { rs._resObj.ok = true; rs._resObj.argmax = -1; return rs._resObj; }
        const D = rs.D, tokBytes = D * 4, totBytes = count * tokBytes;
        if (rs.streamingLayers) {
          const pleStep = rs.pleDim > 0 ? rs.L * rs.pleDim : 0;
          for (let t = 0; t < count; t++) {
            const r = await stepResidentAsync(rs, xFlat.subarray(t * D, (t + 1) * D), startPos + t, t === count - 1 && wantLastLogits, greedyArgmax, logitsOut, (pleFlat && pleStep > 0) ? pleFlat.subarray(t * pleStep, (t + 1) * pleStep) : null);
            if (!r || !r.ok) return r;
          }
          return rs._resObj;
        }
        if (!rs.gXPrefill || totBytes > rs.capXPrefill) {
          if (rs.gXPrefill) { try { rs.gXPrefill.destroy(); } catch (e) {} }
          rs.capXPrefill = Math.max(totBytes, rs.capXPrefill * 2, 16 * tokBytes);
          rs.gXPrefill = device.createBuffer({ size: rs.capXPrefill, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
          rs.owned.push(rs.gXPrefill);
        }
        device.queue.writeBuffer(rs.gXPrefill, 0, xFlat.buffer, xFlat.byteOffset, totBytes);
        const pleStepBytes = rs.pleDim > 0 ? rs.L * rs.pleDim * 4 : 0;
        if (pleFlat && pleStepBytes > 0) {
          const totPleBytes = count * pleStepBytes;
          if (!rs.gPlePrefill || totPleBytes > rs.capPlePrefill) {
            if (rs.gPlePrefill) { try { rs.gPlePrefill.destroy(); } catch (e) {} }
            rs.capPlePrefill = Math.max(totPleBytes, rs.capPlePrefill * 2, 16 * pleStepBytes);
            rs.gPlePrefill = device.createBuffer({ size: rs.capPlePrefill, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
            rs.owned.push(rs.gPlePrefill);
          }
          device.queue.writeBuffer(rs.gPlePrefill, 0, pleFlat.buffer, pleFlat.byteOffset, totPleBytes);
        }
        const CHUNK = 16;
        let t = 0;
        while (t < count) {
          const end = Math.min(count, t + CHUNK);
          const enc = device.createCommandEncoder();
          if (t === 0 && startPos === 0) _clearResidentRec(enc, rs);
          let lastWasB4 = false;
          while (t < end) {
            if (rs.b4 && (end - t) >= 4) {
              enc.copyBufferToBuffer(rs.gXPrefill, t * tokBytes, rs.b4.gX4, 0, 4 * tokBytes);
              enc.copyBufferToBuffer(rs.gDynTable, (startPos + t) * 16, rs.uDyn, 0, 16);
              _encodeResidentBatch4(enc, rs);
              gpuStats.batch4Steps++;
              t += 4;
              lastWasB4 = true;
            } else {
              enc.copyBufferToBuffer(rs.gXPrefill, t * tokBytes, rs.gX, 0, tokBytes);
              enc.copyBufferToBuffer(rs.gDynTable, (startPos + t) * 16, rs.uDyn, 0, 16);
              if (pleFlat && pleStepBytes > 0) enc.copyBufferToBuffer(rs.gPlePrefill, t * pleStepBytes, rs.hasGpuPle ? rs.gPleTok : rs.gPle, 0, pleStepBytes);
              const p = _encodeResidentBody(enc, rs, !!pleFlat);
              t++;
              lastWasB4 = false;
              if (t === count && wantLastLogits) return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, true);
              p.end();
            }
          }
          if (t === count && wantLastLogits && lastWasB4) {
            enc.copyBufferToBuffer(rs.b4.gX4, 3 * tokBytes, rs.gX, 0, tokBytes);
            const p = enc.beginComputePass();
            return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, true);
          }
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.prefillSubmits++;
        }
        rs._resObj.ok = true; rs._resObj.argmax = -1;
        return rs._resObj;
      };

      /* ---- 非常駐モデル向け GPU DeltaNet 単一 Submit パイプライン (Qwen4-35B-A3B 等の 30 層 DeltaNet を 100% GPU 実行) ---- */
      let dnScratch = null, dnScratchGen = 0, dnStateMap = new WeakMap();
      const _ensureDnScratch = (qkvB, qkvzB, gateB, hB, baB, yB) => {
        const STG_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        if (!dnScratch) {
          dnScratch = {
            cQkv: 0, cQkvz: 0, cGate: 0, cH: 0, cBa: 0, cY: 0,
            gQkv: null, gQkvz: null, gQkvC: null, gGate: null, gAlpha: null, gBeta: null, gBa: null, gY: null,
            gDummy: track(device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE }))
          };
        }
        const grow = (kBuf, kCap, need) => {
          const sz = Math.max(16, (need + 3) & ~3);
          if (!dnScratch[kBuf] || sz > dnScratch[kCap]) {
            if (dnScratch[kBuf]) { try { dnScratch[kBuf].destroy(); } catch (e) {} liveBufs.delete(dnScratch[kBuf]); }
            dnScratch[kCap] = Math.max(sz, dnScratch[kCap] * 2);
            dnScratch[kBuf] = track(device.createBuffer({ size: dnScratch[kCap], usage: STG_RW }));
            dnScratchGen++;
            return true;
          }
          return false;
        };
        if (grow('gQkv', 'cQkv', qkvB)) {
          if (dnScratch.gQkvC) { try { dnScratch.gQkvC.destroy(); } catch (e) {} liveBufs.delete(dnScratch.gQkvC); }
          dnScratch.gQkvC = track(device.createBuffer({ size: dnScratch.cQkv, usage: STG_RW }));
        }
        grow('gQkvz', 'cQkvz', qkvzB);
        grow('gGate', 'cGate', gateB);
        if (grow('gAlpha', 'cH', hB)) {
          if (dnScratch.gBeta) { try { dnScratch.gBeta.destroy(); } catch (e) {} liveBufs.delete(dnScratch.gBeta); }
          dnScratch.gBeta = track(device.createBuffer({ size: dnScratch.cH, usage: STG_RW }));
        }
        grow('gBa', 'cBa', baB);
        grow('gY', 'cY', yB);
      };
      const deltaNetStepGpuAsync = async (stateObj, layerIdx, dn, eps, h, out) => {
        if (!dn || dn.dk > 256 || (dn.norm && dn.norm.length !== dn.dv) || !dn.outProj || dn.outProj.hdmd) return false;
        if (dn.qkvz) { if (dn.qkvz.hdmd) return false; }
        else if (!dn.qkv || dn.qkv.hdmd || (dn.gate && dn.gate.hdmd)) return false;
        if (dn.betaAlpha) { if (dn.betaAlpha.hdmd) return false; }
        else if ((dn.alpha && dn.alpha.hdmd) || (dn.beta && dn.beta.hdmd)) return false;
        const eOut = getCachedWeight(dn.outProj);
        const eQkvz = dn.qkvz ? getCachedWeight(dn.qkvz) : null;
        const eQkv = !dn.qkvz ? getCachedWeight(dn.qkv) : null;
        const eGate = (!dn.qkvz && dn.gate) ? getCachedWeight(dn.gate) : null;
        const eBa = dn.betaAlpha ? getCachedWeight(dn.betaAlpha) : null;
        const eA = (!dn.betaAlpha && dn.alpha) ? getCachedWeight(dn.alpha) : null;
        const eB = (!dn.betaAlpha && dn.beta) ? getCachedWeight(dn.beta) : null;
        if (!eOut || (dn.qkvz ? !eQkvz : (!eQkv || (dn.gate && !eGate))) || (dn.betaAlpha ? !eBa : ((dn.alpha && !eA) || (dn.beta && !eB)))) return false;
        const nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv || 4;
        const qkvDim = dn.qkvDim || dn.qkv.r, yDim = dn.outProj.c, outD = dn.outProj.r;
        const xArr = _toF32(h);
        ensureIO(xArr.byteLength, outD * 4);
        _ensureDnScratch(qkvDim * 4, dn.qkvz ? dn.qkvz.r * 4 : 16, yDim * 4, Math.max(16, nH * 4), dn.betaAlpha ? dn.betaAlpha.r * 4 : 16, yDim * 4);
        let lMap = dnStateMap.get(stateObj);
        if (!lMap) { lMap = new Map(); dnStateMap.set(stateObj, lMap); }
        let stG = lMap.get(layerIdx);
        if (!stG || stG.dn !== dn) {
          const mkStg = (arr) => {
            const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
            const buf = track(device.createBuffer({ size: Math.max(16, (f32.byteLength + 3) & ~3), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
            device.queue.writeBuffer(buf, 0, f32);
            return buf;
          };
          const mkUni = (vals) => {
            const u32 = new Uint32Array(vals);
            const buf = track(device.createBuffer({ size: u32.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
            device.queue.writeBuffer(buf, 0, u32);
            return buf;
          };
          const gConvHist = track(device.createBuffer({ size: Math.max(16, (dConv - 1) * qkvDim * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const gHState = track(device.createBuffer({ size: Math.max(16, nH * dk * dv * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const gConvW = dn.conv ? mkStg(dn.conv) : dnScratch.gDummy;
          const pArr = new Float32Array(nH * 2 + dv);
          for (let i = 0; i < nH; i++) pArr[i] = dn.ssmA[i];
          if (dn.dtBias) for (let i = 0; i < nH; i++) pArr[nH + i] = dn.dtBias[i];
          if (dn.norm) for (let i = 0; i < dv; i++) pArr[nH * 2 + i] = dn.norm[i];
          const gParams = mkStg(pArr);
          const uConv = mkUni([qkvDim, dConv, dn.conv ? 1 : 0, 0]);
          const hasGate = !!(dn.gate || dn.qkvz), hasA = !!(dn.alpha || dn.betaAlpha), hasB = !!(dn.beta || dn.betaAlpha);
          const rFlags = (dn.dtBias ? 1 : 0) | (dn.norm ? 2 : 0) | (hasGate ? 4 : 0) | (hasA ? 8 : 0) | (hasB ? 16 : 0) | (dn.sigmoidGate ? 32 : 0);
          const uRec = mkUni([nH, nKH, dk, dv, rFlags, _f32Bits(eps), _f32Bits(1 / Math.sqrt(dk)), 0]);
          stG = { dn: dn, gConvHist: gConvHist, gHState: gHState, gConvW: gConvW, gParams: gParams, uConv: uConv, uRec: uRec, gen: -1, ioG: -1, scG: -1 };
          lMap.set(layerIdx, stG);
        }
        if (stG.ioG !== ioGen || stG.scG !== dnScratchGen) {
          const sc = dnScratch;
          stG.mQkvz = eQkvz ? _mkMatBg(eQkvz, uX, sc.gQkvz) : null;
          stG.mQkv = eQkv ? _mkMatBg(eQkv, uX, sc.gQkv) : null;
          stG.mGate = eGate ? _mkMatBg(eGate, uX, sc.gGate) : null;
          stG.mBa = eBa ? _mkMatBg(eBa, uX, sc.gBa) : null;
          stG.mAlpha = eA ? _mkMatBg(eA, uX, sc.gAlpha) : null;
          stG.mBeta = eB ? _mkMatBg(eB, uX, sc.gBeta) : null;
          stG.bgConv = device.createBindGroup({ layout: pipeDnConv.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: stG.uConv } }, { binding: 1, resource: { buffer: sc.gQkv } },
            { binding: 2, resource: { buffer: stG.gConvW } }, { binding: 3, resource: { buffer: stG.gConvHist } },
            { binding: 4, resource: { buffer: sc.gQkvC } }
          ] });
          stG.bgRec = device.createBindGroup({ layout: pipeDnRec.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: stG.uRec } }, { binding: 1, resource: { buffer: sc.gQkvC } },
            { binding: 2, resource: { buffer: sc.gAlpha } }, { binding: 3, resource: { buffer: sc.gBeta } },
            { binding: 4, resource: { buffer: stG.gParams } }, { binding: 5, resource: { buffer: (dn.gate || dn.qkvz) ? sc.gGate : sc.gDummy } },
            { binding: 6, resource: { buffer: stG.gHState } }, { binding: 7, resource: { buffer: sc.gY } }
          ] });
          stG.mOut = _mkMatBg(eOut, sc.gY, uY);
          stG.ioG = ioGen; stG.scG = dnScratchGen;
        }
        device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
        const enc = device.createCommandEncoder();
        const curGen = (stateObj && stateObj._gpuDnGen) || 0;
        if (stG.gen !== curGen) {
          enc.clearBuffer(stG.gConvHist);
          enc.clearBuffer(stG.gHState);
          stG.gen = curGen;
        }
        let pass = enc.beginComputePass();
        if (stG.mQkvz) _dispMat(pass, stG.mQkvz, dn.qkvz.r);
        else { _dispMat(pass, stG.mQkv, qkvDim); if (stG.mGate) _dispMat(pass, stG.mGate, yDim); }
        if (stG.mBa) _dispMat(pass, stG.mBa, dn.betaAlpha.r);
        else { if (stG.mAlpha) _dispMat(pass, stG.mAlpha, nH); if (stG.mBeta) _dispMat(pass, stG.mBeta, nH); }
        if (stG.mQkvz || stG.mBa) {
          pass.end();
          if (stG.mQkvz) {
            enc.copyBufferToBuffer(dnScratch.gQkvz, 0, dnScratch.gQkv, 0, qkvDim * 4);
            enc.copyBufferToBuffer(dnScratch.gQkvz, qkvDim * 4, dnScratch.gGate, 0, yDim * 4);
          }
          if (stG.mBa) {
            enc.copyBufferToBuffer(dnScratch.gBa, 0, dnScratch.gBeta, 0, nH * 4);
            enc.copyBufferToBuffer(dnScratch.gBa, nH * 4, dnScratch.gAlpha, 0, nH * 4);
          }
          pass = enc.beginComputePass();
        }
        pass.setPipeline(pipeDnConv); pass.setBindGroup(0, stG.bgConv); pass.dispatchWorkgroups(Math.ceil(qkvDim / 64));
        pass.setPipeline(pipeDnRec); pass.setBindGroup(0, stG.bgRec); pass.dispatchWorkgroups(nH);
        _dispMat(pass, stG.mOut, outD);
        pass.end();
        enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.syncReadbacks++;
        await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
        const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
        const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
        if (ok && out) for (let i = 0; i < outD; i++) out[i] = view[i];
        uRead.unmap();
        return ok;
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
          gpuStats.submits++; gpuStats.syncReadbacks++;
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
          _batchEnts.length = mats.length;
          let totalRows = 0;
          for (let i = 0; i < mats.length; i++) {
            const ent = getCachedWeight(mats[i]);
            if (!ent) return null;
            _batchEnts[i] = ent;
            totalRows += mats[i].r;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, totalRows * 4);
          for (let i = 0; i < mats.length; i++) ensureBatchY(i, mats[i].r * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          for (let i = 0; i < mats.length; i++) {
            const W = mats[i], pb = _pipeAndBg(_batchEnts[i], batchYs[i], i);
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
          gpuStats.submits++; gpuStats.syncReadbacks++;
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
        /* 異入力複数行列積 (Inkling-2 Full-Attn / Loop Q+Gate+K+V 等) を 1 回の submit + mapAsync へ完全融合 (ゼロアロケ) */
        mvMultiAsync: async (mats, xs, yOuts) => {
          const n = mats ? mats.length : 0;
          if (!n || !xs || !yOuts) return false;
          _batchEnts.length = n; _multiXSlots.length = n; _multiUniqueX.length = 0;
          let totalRows = 0, maxCBytes = 0;
          for (let i = 0; i < n; i++) {
            const ent = getCachedWeight(mats[i]);
            if (!ent) return false;
            _batchEnts[i] = ent;
            totalRows += mats[i].r;
            const cb = mats[i].c * 4;
            if (cb > maxCBytes) maxCBytes = cb;
            let sIdx = -1;
            for (let u = 0; u < _multiUniqueX.length; u++) { if (_multiUniqueX[u] === xs[i]) { sIdx = u; break; } }
            if (sIdx < 0) { sIdx = _multiUniqueX.length; _multiUniqueX.push(xs[i]); }
            _multiXSlots[i] = sIdx;
          }
          ensureIO(maxCBytes, totalRows * 4);
          for (let u = 0; u < _multiUniqueX.length; u++) ensureBatchX(u, maxCBytes);
          for (let i = 0; i < n; i++) ensureBatchY(i, mats[i].r * 4);
          for (let u = 0; u < _multiUniqueX.length; u++) {
            const xa = _toF32(_multiUniqueX[u]);
            const xBuf = u === 0 ? uX : batchXs[u];
            device.queue.writeBuffer(xBuf, 0, xa.buffer, xa.byteOffset, xa.byteLength);
          }
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          for (let i = 0; i < n; i++) {
            const ent = _batchEnts[i], xSlot = _multiXSlots[i], xBuf = xSlot === 0 ? uX : batchXs[xSlot];
            const key = (xSlot << 4) | i;
            let pb;
            if (xSlot === 0) pb = _pipeAndBg(ent, batchYs[i], i);
            else {
              if (!ent._mBgs || ent._mBgsGen !== ioGen) { ent._mBgs = {}; ent._mBgsGen = ioGen; }
              pb = ent._mBgs[key] || (ent._mBgs[key] = _mkMatBg(ent, xBuf, batchYs[i]));
            }
            _dispMat(pass, pb, mats[i].r);
          }
          pass.end();
          let byteOff = 0;
          for (let i = 0; i < n; i++) {
            const rBytes = mats[i].r * 4;
            enc.copyBufferToBuffer(batchYs[i], 0, uRead, byteOff, rBytes);
            byteOff += rBytes;
          }
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, totalRows * 4);
          const all = new Float32Array(uRead.getMappedRange(0, totalRows * 4));
          let off = 0, ok = true;
          for (let m = 0; m < n; m++) {
            const r = mats[m].r;
            if (!Number.isFinite(all[off]) || !Number.isFinite(all[off + r - 1])) { ok = false; break; }
            off += r;
          }
          if (ok) {
            off = 0;
            for (let m = 0; m < n; m++) {
              const r = mats[m].r, dst = yOuts[m];
              for (let i = 0; i < r; i++) dst[i] = all[off + i];
              off += r;
            }
          }
          uRead.unmap();
          return ok;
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
        /* Hyper-Connections Pre-Mix (downInject -> SiLU(1/hc) -> up -> sigmoid-mean) ゼロアロケーション単一 submit */
        hcMixFusedAsync: async (Wdown, Wup, xnArr, hc, D, loLen, outMixed, outInject) => {
          const ed = getCachedWeight(Wdown), eu = getCachedWeight(Wup);
          if (!ed || !eu) return false;
          const xArr = _toF32(xnArr), hcDim = hc * D, dRows = Wdown.r;
          ensureIO(xArr.byteLength, (D + hc) * 4);
          ensureBatchY(0, dRows * 4);
          ensureBatchY(1, loLen * 4);
          ensureBatchY(2, hcDim * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          u32Pair[0] = loLen; u32Pair[1] = _f32Bits(1 / hc);
          device.queue.writeBuffer(uHcSs, 0, u32Pair);
          u32Pair[0] = D; u32Pair[1] = hc;
          device.queue.writeBuffer(uHcHm, 0, u32Pair);
          if (!hcSsBg || hcBgGen !== ioGen) {
            hcSsBg = device.createBindGroup({ layout: pipeSiluScale.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uHcSs } },
              { binding: 1, resource: { buffer: batchYs[0] } },
              { binding: 2, resource: { buffer: batchYs[1] } }
            ] });
            hcHmBg = device.createBindGroup({ layout: pipeHcGateMean.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uHcHm } },
              { binding: 1, resource: { buffer: uX } },
              { binding: 2, resource: { buffer: batchYs[2] } },
              { binding: 3, resource: { buffer: uY } }
            ] });
            hcBgGen = ioGen;
          }
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          _dispMat(pass, _pipeAndBg(ed, batchYs[0], 0), dRows);
          pass.setPipeline(pipeSiluScale); pass.setBindGroup(0, hcSsBg); pass.dispatchWorkgroups(Math.ceil(loLen / 64));
          if (!eu._bgHcUp || eu._bgHcUpGen !== ioGen) { eu._bgHcUp = _mkMatBg(eu, batchYs[1], batchYs[2]); eu._bgHcUpGen = ioGen; }
          _dispMat(pass, eu._bgHcUp, hcDim);
          pass.setPipeline(pipeHcGateMean); pass.setBindGroup(0, hcHmBg); pass.dispatchWorkgroups(Math.ceil(D / 64));
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, D * 4);
          if (outInject && dRows >= loLen + hc) enc.copyBufferToBuffer(batchYs[0], loLen * 4, uRead, D * 4, hc * 4);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          const readLen = (outInject && dRows >= loLen + hc) ? (D + hc) * 4 : D * 4;
          await uRead.mapAsync(GPUMapMode.READ, 0, readLen);
          const view = new Float32Array(uRead.getMappedRange(0, readLen));
          const ok = view.length >= D && Number.isFinite(view[0]) && Number.isFinite(view[D - 1]);
          if (ok) {
            for (let i = 0; i < D; i++) outMixed[i] = view[i];
            if (outInject && dRows >= loLen + hc) { const invHc = 1 / hc; for (let s = 0; s < hc; s++) outInject[s] = view[D + s] * invHc; }
          }
          uRead.unmap();
          return ok;
        },
        /* MoE 全活性 Expert + Shared Expert ゼロアロケーション単一 submit + 単一 ComputePass (GPUバッファ新規確保 0) */
        moeBatchFusedAsync: async (items, x, yOut, count) => {
          const nItems = count !== undefined ? count : (items ? items.length : 0);
          if (!items || !nItems) return false;
          const outD = items[0].d.r;
          let maxFf = 0;
          for (let k = 0; k < nItems; k++) {
            const it = items[k];
            const eg = getCachedWeight(it.g), eu = getCachedWeight(it.u), ed = getCachedWeight(it.d);
            if (!eg || !eu || !ed) return false;
            if (it.g.r > maxFf) maxFf = it.g.r;
            it._eg = eg; it._eu = eu; it._ed = ed;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, outD * 4);
          ensureBatchY(0, maxFf * 4);
          ensureBatchY(1, maxFf * 4);
          ensureBatchY(2, maxFf * 4);
          ensureBatchY(3, outD * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          for (let k = 0; k < nItems; k++) {
            _ensureMoeSlot(k);
            u32Pair[0] = items[k].g.r; u32Pair[1] = 0;
            device.queue.writeBuffer(uMoeActPool[k], 0, u32Pair);
            u32Pair[0] = outD; u32Pair[1] = _f32Bits(items[k].w);
            device.queue.writeBuffer(uMoeAccPool[k], 0, u32Pair);
          }
          const enc = device.createCommandEncoder();
          enc.clearBuffer(uY, 0, outD * 4);
          const pass = enc.beginComputePass();
          for (let k = 0; k < nItems; k++) {
            const it = items[k], ff = it.g.r;
            _dispMat(pass, _pipeAndBg(it._eg, batchYs[0], 0), ff);
            _dispMat(pass, _pipeAndBg(it._eu, batchYs[1], 1), ff);
            pass.setPipeline(pipeActMul); pass.setBindGroup(0, moeActBgs[k]); pass.dispatchWorkgroups(Math.ceil(ff / 64));
            if (!it._ed._bgMoeDown || it._ed._bgMoeDownGen !== ioGen) { it._ed._bgMoeDown = _mkMatBg(it._ed, batchYs[2], batchYs[3]); it._ed._bgMoeDownGen = ioGen; }
            _dispMat(pass, it._ed._bgMoeDown, outD);
            pass.setPipeline(pipeAccum); pass.setBindGroup(0, moeAccBgs[k]); pass.dispatchWorkgroups(Math.ceil(outD / 64));
          }
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
          const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
          const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
          if (ok && yOut) for (let i = 0; i < outD; i++) yOut[i] += view[i];
          uRead.unmap();
          return ok;
        },
        moeSituBatchFusedAsync: async (items, x, yOut, count, beta, lb) => {
          const nItems = count !== undefined ? count : (items ? items.length : 0);
          if (!items || !nItems) return false;
          const outD = items[0].d.r;
          let maxFf = 0;
          for (let k = 0; k < nItems; k++) {
            const it = items[k];
            const egu = getCachedWeight(it.gu), ed = getCachedWeight(it.d);
            if (!egu || !ed) return false;
            const ff = it.gu.r >> 1;
            if (ff > maxFf) maxFf = ff;
            it._egu = egu; it._ed = ed;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, outD * 4);
          ensureBatchY(0, maxFf * 8);
          ensureBatchY(1, 16);
          ensureBatchY(2, maxFf * 4);
          ensureBatchY(3, outD * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          uSituArr[0] = maxFf; uSituArr[1] = _f32Bits(beta || 4); uSituArr[2] = _f32Bits(lb || 25); uSituArr[3] = 0;
          device.queue.writeBuffer(uSituCfg, 0, uSituArr);
          if (!situBgCached || situBgGen !== ioGen) {
            situBgCached = device.createBindGroup({
              layout: pipeSitu.getBindGroupLayout(0),
              entries: [
                { binding: 0, resource: { buffer: uSituCfg } },
                { binding: 1, resource: { buffer: batchYs[0] } },
                { binding: 2, resource: { buffer: batchYs[2] } }
              ]
            });
            situBgGen = ioGen;
          }
          const situBg = situBgCached;
          for (let k = 0; k < nItems; k++) {
            _ensureMoeSlot(k);
            u32Pair[0] = outD; u32Pair[1] = _f32Bits(items[k].w);
            device.queue.writeBuffer(uMoeAccPool[k], 0, u32Pair);
          }
          const enc = device.createCommandEncoder();
          enc.clearBuffer(uY, 0, outD * 4);
          const pass = enc.beginComputePass();
          for (let k = 0; k < nItems; k++) {
            const it = items[k], ff = it.gu.r >> 1;
            _dispMat(pass, _pipeAndBg(it._egu, batchYs[0], 0), ff * 2);
            pass.setPipeline(pipeSitu); pass.setBindGroup(0, situBg); pass.dispatchWorkgroups(Math.ceil(ff / 64));
            if (!it._ed._bgMoeDown || it._ed._bgMoeDownGen !== ioGen) { it._ed._bgMoeDown = _mkMatBg(it._ed, batchYs[2], batchYs[3]); it._ed._bgMoeDownGen = ioGen; }
            _dispMat(pass, it._ed._bgMoeDown, outD);
            pass.setPipeline(pipeAccum); pass.setBindGroup(0, moeAccBgs[k]); pass.dispatchWorkgroups(Math.ceil(outD / 64));
          }
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
          const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
          const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
          if (ok && yOut) for (let i = 0; i < outD; i++) yOut[i] += view[i];
          uRead.unmap();
          return ok;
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
        prefillResidentAsync: prefillResidentAsync,
        deltaNetStepGpuAsync: deltaNetStepGpuAsync,
        stats: () => Object.assign({ liveBuffers: liveBufs.size }, gpuStats),
        resetStats: () => { gpuStats.submits = 0; gpuStats.prefillSubmits = 0; gpuStats.decodeSubmits = 0; gpuStats.batch4Steps = 0; gpuStats.syncReadbacks = 0; },
        releaseWeight: releaseWeight,
        clearCache: clearCache,
        destroy: () => { clearCache(); try { uPtq1Lut.destroy(); } catch (e) {} try { uIq4nlLut.destroy(); } catch (e) {} try { uIqGrids.destroy(); } catch (e) {} try { uIq1Grid.destroy(); } catch (e) {} try { uActCfg.destroy(); } catch (e) {} try { uSituCfg.destroy(); } catch (e) {} try { uHcSs.destroy(); } catch (e) {} try { uHcHm.destroy(); } catch (e) {} for (let i = 0; i < uMoeActPool.length; i++) { try { uMoeActPool[i].destroy(); } catch (e) {} try { uMoeAccPool[i].destroy(); } catch (e) {} } try { device.destroy(); } catch (e) { /* 無視 */ } }
      };
    } catch (e) { return null; }
  };

  /* ---- OpenAI 互換チャットエンジン(ストリーミング + KV プレフィックス再利用 + WebGPU/CPU 自動切替)---- */
  const formatChat = (M, messages, customFmt) => {
    if (typeof customFmt === 'function') return customFmt(messages, M.tok);
    const sp = M.tok.sp || {}, ids = [];
    if (sp.PLAMO_TAG !== undefined && sp.PLAMO_MSG !== undefined && M.arch === 'plamo3') {
      /* Preferred Networks PLaMo-3-Translate PFML3 テンプレート (自動日英判定 / [plamo-translate] 設定 / 手書き PFML3 パススルー対応) */
      const msgs = Array.isArray(messages) ? messages : [];
      const lastMsg = msgs.length ? msgs[msgs.length - 1] : null;
      if (lastMsg && (lastMsg.role || 'user') === 'user' && String(lastMsg.content || '').startsWith('<|plamo:tag|>dataset<|plamo:msg|>translation')) {
        if (sp.BOS !== undefined) ids.push(sp.BOS);
        ids.push(...M.tok.encode(String(lastMsg.content)));
        return ids;
      }
      let targetLang = null, sourceLang = null, form = null;
      const glossary = [], ctxParts = [], transMsgs = [];
      let inLeadingSys = true;
      for (let i = 0; i < msgs.length; i++) {
        const msg = msgs[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        if (inLeadingSys && (role === 'system' || role === 'developer')) {
          const lines = text.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
          if (lines[0].trim().toLowerCase().startsWith('[plamo-translate]')) {
            const restFirst = lines[0].trim().slice('[plamo-translate]'.length).trim();
            const parseKV = (kv) => {
              const eq = kv.indexOf('=');
              if (eq <= 0) return;
              const k = kv.slice(0, eq).trim().toLowerCase(), v = kv.slice(eq + 1).trim();
              if (!v) return;
              if (k === 'target_lang') targetLang = v.toLowerCase();
              else if (k === 'source_lang') sourceLang = v.toLowerCase();
              else if (k === 'form') form = v.toLowerCase();
              else if (k === 'glossary') {
                const ar = v.indexOf('=>');
                if (ar > 0) {
                  const gs = v.slice(0, ar).trim(), gt = v.slice(ar + 2).trim();
                  if (gs && gt) glossary.push({ source: gs, target: gt });
                }
              }
            };
            if (restFirst) for (const tok of restFirst.split(/\s+/)) parseKV(tok);
            let li = 1;
            for (; li < lines.length; li++) {
              const ln = lines[li].trim();
              if (ln === '---') { li++; break; }
              if (ln) parseKV(ln);
            }
            const rem = lines.slice(li).join('\n').trim();
            if (rem) ctxParts.push(rem);
          } else if (text.trim()) {
            ctxParts.push(text.replace(/\r/g, ''));
          }
        } else {
          inLeadingSys = false;
          transMsgs.push({ role: role === 'assistant' ? 'assistant' : 'user', content: text });
        }
      }
      if (!transMsgs.length) transMsgs.push({ role: 'user', content: '' });
      const autoSwitch = !targetLang || targetLang === 'auto';
      if (autoSwitch) sourceLang = 'ja/en';
      let pfml = '<|plamo:tag|>dataset<|plamo:msg|>translation';
      const ctxStr = ctxParts.join('\n\n');
      if (ctxStr) pfml += '<|plamo:tag|>context<|plamo:msg|>' + ctxStr;
      for (let i = 0; i < transMsgs.length - 1; i++) {
        const tm = transMsgs[i];
        if (tm.role === 'user') {
          pfml += '<|plamo:tag|>input';
          if (sourceLang) pfml += '<|plamo:key|>lang<|plamo:val|>' + sourceLang;
        } else {
          pfml += '<|plamo:tag|>output';
          if (!autoSwitch) pfml += '<|plamo:key|>lang<|plamo:val|>' + targetLang;
        }
        pfml += '<|plamo:msg|>' + tm.content;
      }
      if (glossary.length) {
        pfml += '<|plamo:tag|>glossary';
        for (let i = 0; i < glossary.length; i++) pfml += '<|plamo:index|>' + glossary[i].source + '<|plamo:item|>' + glossary[i].target;
      }
      pfml += '<|plamo:tag|>input';
      if (sourceLang) pfml += '<|plamo:key|>lang<|plamo:val|>' + sourceLang;
      pfml += '<|plamo:msg|>' + transMsgs[transMsgs.length - 1].content + '<|plamo:tag|>output';
      if (!autoSwitch) pfml += '<|plamo:key|>lang<|plamo:val|>' + targetLang;
      if (form && targetLang === 'ja' && (form === 'polite' || form === 'plain')) pfml += '<|plamo:key|>form<|plamo:val|>' + form;
      pfml += '<|plamo:msg|>';
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      ids.push(...M.tok.encode(pfml));
      return ids;
    }
    if (sp.HARM_START !== undefined && sp.HARM_END !== undefined && sp.HARM_MSG !== undefined && sp.HARM_CH !== undefined) {
      /* LLM-jp-4.1 Harmony (llm-jp-harmony-v1) テンプレート */
      const msgs = Array.isArray(messages) ? messages : [];
      const enc = (s) => M.tok.encode(s, true);
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      const nowD = new Date();
      const today = nowD.getFullYear() + '-' + String(nowD.getMonth() + 1).padStart(2, '0') + '-' + String(nowD.getDate()).padStart(2, '0');
      const sysBody = 'You are LLM-jp-4, a large language model trained by LLM-jp.\nKnowledge cutoff: 2025-12\nCurrent date: ' + today + '\n\nReasoning: medium\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.';
      ids.push(sp.HARM_START, ...enc('system'), sp.HARM_MSG, ...enc(sysBody), sp.HARM_END);
      let startIdx = 0;
      if (msgs.length && (msgs[0].role === 'system' || msgs[0].role === 'developer')) {
        const devTxt = String(msgs[0].content || '');
        if (devTxt) ids.push(sp.HARM_START, ...enc('developer'), sp.HARM_MSG, ...enc('# Instructions\n\n' + devTxt + '\n\n'), sp.HARM_END);
        startIdx = 1;
      }
      for (let i = startIdx; i < msgs.length; i++) {
        const msg = msgs[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        if (role === 'assistant') {
          ids.push(sp.HARM_START, ...enc('assistant'), sp.HARM_CH, ...enc('final'), sp.HARM_MSG, ...enc(text), sp.HARM_END);
        } else if (role === 'user') {
          ids.push(sp.HARM_START, ...enc('user'), sp.HARM_MSG, ...enc(text), sp.HARM_END);
        }
      }
      ids.push(sp.HARM_START, ...enc('assistant'));
      return ids;
    }
    if (sp.INK_USER !== undefined && sp.INK_MODEL !== undefined && sp.INK_TEXT !== undefined && sp.INK_END !== undefined) {
      /* Thinking Machines Inkling-2 テンプレート */
      let effortEmitted = false;
      const emitEffort = () => {
        if (sp.INK_SYS !== undefined) ids.push(sp.INK_SYS, sp.INK_TEXT, ...M.tok.encode('Thinking effort level: 0'), sp.INK_END);
        effortEmitted = true;
      };
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        if (!effortEmitted && role !== 'system') emitEffort();
        const rTok = role === 'system' ? (sp.INK_SYS !== undefined ? sp.INK_SYS : sp.INK_USER) : (role === 'assistant' ? sp.INK_MODEL : sp.INK_USER);
        ids.push(rTok, sp.INK_TEXT, ...M.tok.encode(text), sp.INK_END);
      }
      if (!effortEmitted) emitEffort();
      ids.push(sp.INK_MODEL, sp.INK_TEXT);
      return ids;
    }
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
  const _isGpuMat = (W) => W && (W.k === 'f' || W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'q2k' || W.k === 'q3k' || W.k === 'q4k' || W.k === 'q5k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 'iq4xs' || W.k === 'iq1s' || W.k === 'iq1m' || W.k === 'iq2xxs' || W.k === 'iq2xs' || W.k === 'iq2s' || W.k === 'iq3xxs' || W.k === 'iq3s' || W.k === 'tq1' || W.k === 'tq2' || W.k === 't158' || W.k === 'q2g64' || W.k === 'mxfp4' || W.k === 'nvfp4') && (W._gpuOnly || W.r * W.c >= 32768);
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
    if (b.hcAttn) { rel(b.hcAttn.downInject); rel(b.hcAttn.down); rel(b.hcAttn.inject); rel(b.hcAttn.up); }
    if (b.hcFfn) { rel(b.hcFfn.downInject); rel(b.hcFfn.down); rel(b.hcFfn.inject); rel(b.hcFfn.up); }
    if (b.q4Ple) { rel(b.q4Ple.key); rel(b.q4Ple.val); }
    if (b.deltanet) { rel(b.deltanet.qkv); rel(b.deltanet.qkvz); rel(b.deltanet.outProj); rel(b.deltanet.gate); rel(b.deltanet.alpha); rel(b.deltanet.beta); rel(b.deltanet.betaAlpha); }
    if (b.moe) {
      rel(b.moe.router);
      if (b.moe.experts) for (let e = 0; e < b.moe.experts.length; e++) { rel(b.moe.experts[e].g); rel(b.moe.experts[e].u); rel(b.moe.experts[e].d); }
      if (b.moe.lazyExps && b.moe.lazyExps.cache) {
        for (const ex of b.moe.lazyExps.cache.values()) { rel(ex.g); rel(ex.u); rel(ex.gu); rel(ex.d); }
        b.moe.lazyExps.cache.clear();
      }
      if (b.moe.shared) { rel(b.moe.shared.g); rel(b.moe.shared.u); rel(b.moe.shared.d); }
    }
  };
  /* ---- 実マルチスレッド SharedArrayBuffer + WASM SIMD128 CPU Worker プール (Node worker_threads / Browser COOP+COEP Worker) ---- */
  const createWorkerPool = (opt) => {
    opt = opt || {};
    const hasSAB = typeof SharedArrayBuffer === 'function' && typeof Atomics === 'object';
    const hasIso = typeof crossOriginIsolated !== 'undefined' ? !!crossOriginIsolated : false;
    const isNode = typeof process !== 'undefined' && process.versions && process.versions.node && typeof require === 'function';
    const hwThreads = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : (isNode ? (require('os').cpus().length || 4) : 4);
    const configuredThreads = Math.max(1, Math.min(opt.threads || Math.min(4, hwThreads), 16));
    const minWork = opt.minWork || 131072;
    let alive = true, singleCalls = 0, parallelCalls = 0;
    const workers = [];
    let activeThreads = 1, modeStr = 'single', blobUrl = null;
    let ioSab = null, ioCap = 0;
    const sabWCache = new WeakMap();

    const workerCode = [
      'let ex=null, mem=null, e8Off=0, ioOff=1024, arenaBase=2*1024*1024+1024, arenaTop=arenaBase;',
      'const wMap=new Map();',
      'const ensure=(n)=>{ if(n<=mem.buffer.byteLength) return true; try{ mem.grow(Math.ceil((n-mem.buffer.byteLength)/65536)); return true; }catch(e){ return false; } };',
      'const onMsg=(m)=>{',
      '  if(m.cmd==="init"){',
      '    const inst=new WebAssembly.Instance(new WebAssembly.Module(m.wasm));',
      '    ex=inst.exports; mem=ex.m; ensure(arenaBase);',
      '    new Float32Array(mem.buffer,e8Off,256).set(m.e8m0);',
      '    post({cmd:"ready"}); return;',
      '  }',
      '  if(m.cmd==="mv"){',
      '    const {id,wid,k,r0,rc,c,xSab,ySab,wSab1,wSab2,b1Off,b1Len,b2Off,b2Len}=m;',
      '    let ent=wMap.get(wid);',
      '    if(!ent){',
      '      const p1=(arenaTop+15)&~15, p2=b2Len?((p1+b1Len+16+15)&~15):0, nt=b2Len?(p2+b2Len):(p1+b1Len+16);',
      '      if(nt>384*1024*1024 || !ensure(nt)){ arenaTop=arenaBase; wMap.clear(); }',
      '      const q1=(arenaTop+15)&~15, q2=b2Len?((q1+b1Len+16+15)&~15):0, nt2=b2Len?(q2+b2Len):(q1+b1Len+16);',
      '      ensure(nt2);',
      '      const u8=new Uint8Array(mem.buffer);',
      '      u8.set(new Uint8Array(wSab1,b1Off,b1Len),q1);',
      '      if(b2Len) u8.set(new Uint8Array(wSab2,b2Off,b2Len),q2);',
      '      arenaTop=nt2; ent={p1:q1,p2:q2}; wMap.set(wid,ent);',
      '    }',
      '    const xOff=ioOff, yOff=(ioOff+c*4+15)&~15;',
      '    new Float32Array(mem.buffer,xOff,c).set(new Float32Array(xSab,0,c));',
      '    if(k==="f") ex.f32(ent.p1,xOff,yOff,rc,c);',
      '    else if(k==="q"||k==="q8") ex.q8(ent.p1,ent.p2,xOff,yOff,rc,c);',
      '    else if(k==="q4") ex.q4(ent.p1,ent.p2,xOff,yOff,rc,c);',
      '    else if(k==="mxfp4") ex.mxfp4(ent.p1,e8Off,xOff,yOff,rc,c);',
      '    new Float32Array(ySab,r0*4,rc).set(new Float32Array(mem.buffer,yOff,rc));',
      '    post({cmd:"done",id:id});',
      '  }',
      '};',
      'if(typeof self!=="undefined"&&typeof self.postMessage==="function"){ var post=(d)=>self.postMessage(d); self.onmessage=(e)=>onMsg(e.data); }',
      'else { const {parentPort}=require("node:worker_threads"); var post=(d)=>parentPort.postMessage(d); parentPort.on("message",onMsg); }'
    ].join('\n');

    let nextWid = 1, nextJobId = 1;
    const pending = new Map();
    const spawnWorkers = () => {
      if (!hasSAB || !_simd || !_simd.wasmBytes || configuredThreads < 2) return;
      try {
        if (isNode) {
          const { Worker: NodeWorker } = require('node:worker_threads');
          for (let i = 0; i < configuredThreads; i++) {
            const w = new NodeWorker(workerCode, { eval: true });
            w.unref && w.unref();
            w.on('message', (msg) => {
              if (msg && msg.cmd === 'done') {
                const fn = pending.get(msg.id);
                if (fn) { pending.delete(msg.id); fn(); }
              }
            });
            w.postMessage({ cmd: 'init', wasm: _simd.wasmBytes, e8m0: E8M0_HALF });
            workers.push(w);
          }
          activeThreads = workers.length;
          modeStr = 'sab-simd';
        } else if (hasIso && typeof Worker === 'function' && typeof Blob === 'function' && typeof URL === 'function') {
          blobUrl = URL.createObjectURL(new Blob([workerCode], { type: 'application/javascript' }));
          for (let i = 0; i < configuredThreads; i++) {
            const w = new Worker(blobUrl);
            w.onmessage = (e) => {
              const msg = e.data;
              if (msg && msg.cmd === 'done') {
                const fn = pending.get(msg.id);
                if (fn) { pending.delete(msg.id); fn(); }
              }
            };
            w.postMessage({ cmd: 'init', wasm: _simd.wasmBytes, e8m0: E8M0_HALF });
            workers.push(w);
          }
          activeThreads = workers.length;
          modeStr = 'sab-simd';
        }
      } catch (e) {
        for (const w of workers) { try { w.terminate(); } catch (_) {} }
        workers.length = 0;
        activeThreads = 1;
        modeStr = 'single';
      }
    };
    spawnWorkers();

    const getSabWeight = (W) => {
      let ent = sabWCache.get(W);
      if (ent) return ent;
      const wid = nextWid++;
      if (W.k === 'f') {
        const s1 = new SharedArrayBuffer(W.w.byteLength);
        new Uint8Array(s1).set(new Uint8Array(W.w.buffer, W.w.byteOffset, W.w.byteLength));
        ent = { wid: wid, s1: s1, s2: null, rB1: W.c * 4, rB2: 0 };
      } else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
        const s1 = new SharedArrayBuffer(W.q.byteLength), s2 = new SharedArrayBuffer(W.s.byteLength);
        new Uint8Array(s1).set(new Uint8Array(W.q.buffer, W.q.byteOffset, W.q.byteLength));
        new Uint8Array(s2).set(new Uint8Array(W.s.buffer, W.s.byteOffset, W.s.byteLength));
        ent = { wid: wid, s1: s1, s2: s2, rB1: W.k === 'q4' ? (W.c >> 1) : W.c, rB2: (W.c >> 5) * 4 };
      } else if (W.k === 'mxfp4') {
        const s1 = new SharedArrayBuffer(W.raw.byteLength);
        new Uint8Array(s1).set(W.raw);
        ent = { wid: wid, s1: s1, s2: null, rB1: (W.c >> 5) * 17, rB2: 0 };
      } else return null;
      sabWCache.set(W, ent);
      return ent;
    };

    const mvParallel = async (W, x, y) => {
      if (!alive) throw new Error('NanoJSLLM: worker pool destroyed');
      const canPar = workers.length > 1 && W && !W.hdmd && (W.r * W.c >= minWork) && W.r >= workers.length * 4
        && (W.k === 'f' ? (W.c & 3) === 0 : ((W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'mxfp4') && (W.c & 31) === 0));
      if (!canPar) {
        singleCalls++;
        mv(W, x, y);
        return y;
      }
      const ent = getSabWeight(W);
      if (!ent) { singleCalls++; mv(W, x, y); return y; }
      const needIO = Math.max(W.c, W.r) * 4;
      if (!ioSab || needIO > ioCap) {
        ioCap = Math.max(needIO, ioCap * 2, 16384);
        ioSab = { x: new SharedArrayBuffer(ioCap), y: new SharedArrayBuffer(ioCap) };
      }
      const xF = new Float32Array(ioSab.x, 0, W.c);
      for (let i = 0; i < W.c; i++) xF[i] = x[i];
      parallelCalls++;
      const nW = workers.length, per = Math.ceil(W.r / nW);
      const jobs = [];
      for (let t = 0; t < nW; t++) {
        const r0 = t * per, rc = Math.min(per, W.r - r0);
        if (rc <= 0) break;
        const jid = nextJobId++;
        const p = new Promise((resolve) => pending.set(jid, resolve));
        workers[t].postMessage({
          cmd: 'mv', id: jid, wid: ent.wid * 32 + t, k: W.k, r0: r0, rc: rc, c: W.c,
          xSab: ioSab.x, ySab: ioSab.y, wSab1: ent.s1, wSab2: ent.s2,
          b1Off: r0 * ent.rB1, b1Len: rc * ent.rB1, b2Off: r0 * ent.rB2, b2Len: rc * ent.rB2
        });
        jobs.push(p);
      }
      await Promise.all(jobs);
      const yF = new Float32Array(ioSab.y, 0, W.r);
      for (let i = 0; i < W.r; i++) y[i] = yF[i];
      return y;
    };
    return {
      mode: () => modeStr,
      threads: () => activeThreads,
      activeThreads: () => activeThreads,
      configuredThreads: () => configuredThreads,
      sharedArrayBuffer: hasSAB,
      crossOriginIsolated: hasIso,
      stats: () => ({ mode: modeStr, configuredThreads: configuredThreads, activeThreads: activeThreads, minWork: minWork, singleCalls: singleCalls, parallelCalls: parallelCalls }),
      mv: (W, x, y) => { singleCalls++; mv(W, x, y); return y; },
      mvAsync: mvParallel,
      destroy: () => {
        alive = false;
        for (const w of workers) { try { w.terminate(); } catch (e) {} }
        workers.length = 0;
        if (blobUrl) { try { URL.revokeObjectURL(blobUrl); } catch (e) {} blobUrl = null; }
      }
    };
  };
  /* ---- ゼロ遅延ブラウザ Yield (MessageChannel FIFO キューで複数同時呼出も安全 & setTimeout(0) 4ms クランプ回避) ---- */
  let _mcYield = null;
  const _mcQueue = [];
  const _fastYield = () => {
    if (typeof setImmediate === 'function') return new Promise((resolve) => setImmediate(resolve));
    if (typeof MessageChannel !== 'undefined') {
      if (!_mcYield) {
        _mcYield = new MessageChannel();
        _mcYield.port1.onmessage = () => { const fn = _mcQueue.shift(); if (fn) fn(); };
        if (typeof _mcYield.port1.unref === 'function') _mcYield.port1.unref();
        if (typeof _mcYield.port2.unref === 'function') _mcYield.port2.unref();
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
    if (W.k === 'ptq1' || W.k === 'q4' || W.k === 'q' || W.k === 'q8' || W.k === 'q4k' || W.k === 'q6k' || W.k === 'q2g64' || W.k === 'mxfp4' || W.k === 'nvfp4' || W.k === 'f') {
      const nb32 = c >> 5, nb64 = c >> 6, nb128 = c >> 7, nb256 = c >> 8;
      const subW = { k: W.k, r: 0, c: c, raw: null, q: null, s: null, w: null, scale: W.scale, _stream: true };
      for (let r0 = 0; r0 < W.r; r0 += chunkRows) {
        if (isAborted && isAborted()) return false;
        const rc = Math.min(chunkRows, W.r - r0);
        const ySub = y.subarray(r0, r0 + rc);
        subW.r = rc;
        if (W.k === 'ptq1') _mvPTQ1(W.raw.subarray(r0 * nb128 * 28, (r0 + rc) * nb128 * 28), rc, c, xIn, ySub);
        else if (W.k === 'q6k') _mvQ6K(W.raw.subarray(r0 * nb256 * 210, (r0 + rc) * nb256 * 210), rc, c, xIn, ySub);
        else if (W.k === 'q2g64') _mvQ2G64(W.raw.subarray(r0 * nb64 * 18, (r0 + rc) * nb64 * 18), rc, c, xIn, ySub);
        else if (W.k === 'mxfp4') { subW.raw = W.raw.subarray(r0 * nb32 * 17, (r0 + rc) * nb32 * 17); mv(subW, xIn, ySub); }
        else if (W.k === 'nvfp4') { subW.raw = W.raw.subarray(r0 * nb64 * 36, (r0 + rc) * nb64 * 36); mv(subW, xIn, ySub); }
        else if (W.k === 'q4k') { subW.raw = W.raw.subarray(r0 * nb256 * 144, (r0 + rc) * nb256 * 144); mv(subW, xIn, ySub); }
        else if (W.k === 'q4') { subW.q = W.q.subarray(r0 * (c >> 1), (r0 + rc) * (c >> 1)); subW.s = W.s.subarray(r0 * nb32, (r0 + rc) * nb32); mv(subW, xIn, ySub); }
        else if (W.k === 'q' || W.k === 'q8') { subW.q = W.q.subarray(r0 * c, (r0 + rc) * c); subW.s = W.s.subarray(r0 * nb32, (r0 + rc) * nb32); mv(subW, xIn, ySub); }
        else { subW.w = W.w.subarray(r0 * c, (r0 + rc) * c); mv(subW, xIn, ySub); }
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
    if (gpu && typeof gpu.deltaNetStepGpuAsync === 'function' && (await gpu.deltaNetStepGpuAsync(S, l, dn, M.eps, h, out))) return true;
    const st = S.rec[l], qkv = st.qkv, qkvC = st.qkvC, hist = st.convHist, H = st.hState, y = st.y;
    const nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv, km1 = dConv - 1, qkvDim = dn.qkvDim || dn.qkv.r;
    const hasGate = !!((dn.gate || dn.qkvz) && st.gBuf);
    if (dn.qkvz && st.qkvz) {
      if (!(await _mvYield(dn.qkvz, h, st.qkvz, gpu, isAborted))) return false;
      for (let i = 0; i < qkvDim; i++) qkv[i] = st.qkvz[i];
      for (let i = 0; i < st.gBuf.length; i++) st.gBuf[i] = st.qkvz[qkvDim + i];
    } else if (gpu && hasGate) {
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
    if (dn.betaAlpha && st.ba) {
      if (!(await _mvYield(dn.betaAlpha, h, st.ba, gpu, isAborted))) return false;
      for (let i = 0; i < nH; i++) { st.beta[i] = st.ba[i]; st.alpha[i] = st.ba[nH + i]; }
    } else {
      if (dn.alpha) mv(dn.alpha, h, st.alpha); else st.alpha.fill(0);
      if (dn.beta) mv(dn.beta, h, st.beta); else st.beta.fill(0);
    }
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
      if (dn.sigmoidGate) {
        for (let i = 0; i < y.length; i++) y[i] *= 1 / (1 + Math.exp(-st.gBuf[i]));
      } else {
        for (let i = 0; i < y.length; i++) { const gv = st.gBuf[i]; y[i] *= gv / (1 + Math.exp(-gv)); }
      }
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
  const _loadLazyExpert = async (lz, e) => {
    const hit = lz.cache.get(e);
    if (hit) {
      lz.cache.delete(e);
      lz.cache.set(e, hit);
      return hit;
    }
    const mk = (t3, raw, expB) => {
      const subT = { name: t3.name + '.' + e, dtype: t3.dtype, shape: [t3.shape[1], t3.shape[2]], n: t3.shape[1] * t3.shape[2], off: 0, nbytes: expB, _u8: raw, run: true };
      const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
      return lz.hm ? lz.hm.attach(qm, subT.name) : qm;
    };
    let ex;
    if (lz.guT) {
      const [guRaw, dRaw] = await Promise.all([
        lz.source.readSlice(lz.guT.off + e * lz.guExpBytes, lz.guExpBytes),
        lz.source.readSlice(lz.dT.off + e * lz.dExpBytes, lz.dExpBytes)
      ]);
      const gu = mk(lz.guT, guRaw, lz.guExpBytes), d = mk(lz.dT, dRaw, lz.dExpBytes);
      if (lz.guScale && gu) gu.scale = lz.guScale[e];
      if (lz.dScale && d) d.scale = lz.dScale[e];
      ex = { gu: gu, d: d };
      if ((lz.lowMem || lz.isBrowser) && lz._gpu && typeof lz._gpu.preuploadWeight === 'function') {
        if (lz._gpu.preuploadWeight(ex.gu)) { ex.gu.raw = null; ex.gu.q = null; ex.gu.s = null; ex.gu.w = null; ex.gu._gpuOnly = true; }
        if (lz._gpu.preuploadWeight(ex.d)) { ex.d.raw = null; ex.d.q = null; ex.d.s = null; ex.d.w = null; ex.d._gpuOnly = true; }
      }
    } else {
      const [gRaw, uRaw, dRaw] = await Promise.all([
        lz.source.readSlice(lz.gT.off + e * lz.gExpBytes, lz.gExpBytes),
        lz.source.readSlice(lz.uT.off + e * lz.uExpBytes, lz.uExpBytes),
        lz.source.readSlice(lz.dT.off + e * lz.dExpBytes, lz.dExpBytes)
      ]);
      ex = { g: mk(lz.gT, gRaw, lz.gExpBytes), u: mk(lz.uT, uRaw, lz.uExpBytes), d: mk(lz.dT, dRaw, lz.dExpBytes) };
      if ((lz.lowMem || lz.isBrowser) && lz._gpu && typeof lz._gpu.preuploadWeight === 'function') {
        if (lz._gpu.preuploadWeight(ex.g)) { ex.g.raw = null; ex.g.q = null; ex.g.s = null; ex.g.w = null; ex.g._gpuOnly = true; }
        if (lz._gpu.preuploadWeight(ex.u)) { ex.u.raw = null; ex.u.q = null; ex.u.s = null; ex.u.w = null; ex.u._gpuOnly = true; }
        if (lz._gpu.preuploadWeight(ex.d)) { ex.d.raw = null; ex.d.q = null; ex.d.s = null; ex.d.w = null; ex.d._gpuOnly = true; }
      }
    }
    lz.cache.set(e, ex);
    if (lz.cache.size > (lz.maxCache || 48)) {
      const oldest = lz.cache.keys().next().value;
      const ev = lz.cache.get(oldest);
      lz.cache.delete(oldest);
      if (ev && lz._gpu && typeof lz._gpu.releaseWeight === 'function') {
        if (ev.g) lz._gpu.releaseWeight(ev.g);
        if (ev.u) lz._gpu.releaseWeight(ev.u);
        if (ev.gu) lz._gpu.releaseWeight(ev.gu);
        if (ev.d) lz._gpu.releaseWeight(ev.d);
      }
    }
    return ex;
  };
  const _moeItemsPool = Array.from({ length: 24 }, () => ({ g: null, u: null, d: null, w: 0, _eg: null, _eu: null, _ed: null }));
  const _moeProms = [];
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
    if (moe.lazyExps && gpu) moe.lazyExps._gpu = gpu;
    let activeExps = null;
    if (moe.lazyExps) {
      _moeProms.length = filled;
      for (let k = 0; k < filled; k++) _moeProms[k] = _loadLazyExpert(moe.lazyExps, topIdx[k]);
      activeExps = await Promise.all(_moeProms);
    }
    if (gpu && typeof gpu.moeBatchFusedAsync === 'function') {
      while (_moeItemsPool.length < filled + 1) _moeItemsPool.push({ g: null, u: null, d: null, w: 0, _eg: null, _eu: null, _ed: null });
      let nItems = 0, allGpu = true;
      for (let k = 0; k < filled; k++) {
        const ex = activeExps ? activeExps[k] : moe.experts[topIdx[k]];
        if (!_isGpuMat(ex.g) || !_isGpuMat(ex.u) || !_isGpuMat(ex.d) || ex.g.hdmd || ex.u.hdmd || ex.d.hdmd) { allGpu = false; break; }
        const it = _moeItemsPool[nItems++];
        it.g = ex.g; it.u = ex.u; it.d = ex.d; it.w = wts[k] * invZ;
      }
      if (allGpu && moe.shared) {
        const sh = moe.shared;
        if (_isGpuMat(sh.g) && _isGpuMat(sh.u) && _isGpuMat(sh.d) && !sh.g.hdmd && !sh.u.hdmd && !sh.d.hdmd) {
          let sg = 1;
          if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
          const it = _moeItemsPool[nItems++];
          it.g = sh.g; it.u = sh.u; it.d = sh.d; it.w = sg;
        } else allGpu = false;
      }
      if (allGpu && nItems > 0) {
        try {
          if (await gpu.moeBatchFusedAsync(_moeItemsPool, S.h, x, nItems)) return true;
        } catch (e) { /* 個別パスへフォールバック */ }
      }
    }
    for (let k = 0; k < filled; k++) {
      if (isAborted && isAborted()) return false;
      const ex = activeExps ? activeExps[k] : moe.experts[topIdx[k]], wk = wts[k] * invZ, eff = ex.g.r;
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
      let sg = 1;
      if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
      for (let i = 0; i < D; i++) x[i] += sg * S.t[i];
    }
    return true;
  };
  /* ---- Qwen4 Hyper-Connections (HC) & N-gram Hashed PLE ヘルパ ---- */
  const _groupedRms = (x, w, hc, D, eps, out) => {
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      let ss = 0;
      for (let i = 0; i < D; i++) { const v = x[base + i]; ss += v * v; }
      const inv = 1 / Math.sqrt(ss / D + eps);
      for (let i = 0; i < D; i++) out[base + i] = x[base + i] * inv * w[base + i];
    }
  };
  const _hcMixAsync = async (S, hcCfg, resHc, hc, D, eps, outMixed, outInject, gpu, isAborted) => {
    const hcDim = hc * D, invHc = 1 / hc;
    _groupedRms(resHc, hcCfg.norm, hc, D, eps, S._hcXn);
    const loLen = S._hcLo.length;
    if (gpu && typeof gpu.hcMixFusedAsync === 'function' && (hcCfg.downInject || (hcCfg.down && !outInject)) && _isGpuMat(hcCfg.downInject || hcCfg.down) && _isGpuMat(hcCfg.up)) {
      try {
        if (await gpu.hcMixFusedAsync(hcCfg.downInject || hcCfg.down, hcCfg.up, S._hcXn, hc, D, loLen, outMixed, outInject)) return true;
      } catch (e) { /* 個別パスへフォールバック */ }
    }
    if (hcCfg.downInject) {
      if (!(await _mvYield(hcCfg.downInject, S._hcXn, S._hcLoInj, gpu, isAborted))) return false;
      for (let i = 0; i < loLen; i++) { const v = S._hcLoInj[i] * invHc; S._hcLo[i] = v / (1 + Math.exp(-v)); }
      if (outInject) for (let s = 0; s < hc; s++) outInject[s] = S._hcLoInj[loLen + s] * invHc;
    } else {
      if (!(await _mvYield(hcCfg.down, S._hcXn, S._hcLo, gpu, isAborted))) return false;
      for (let i = 0; i < loLen; i++) { const v = S._hcLo[i] * invHc; S._hcLo[i] = v / (1 + Math.exp(-v)); }
      if (outInject && hcCfg.inject) {
        if (!(await _mvYield(hcCfg.inject, S._hcXn, outInject, gpu, isAborted))) return false;
        for (let s = 0; s < hc; s++) outInject[s] *= invHc;
      }
    }
    if (!(await _mvYield(hcCfg.up, S._hcLo, S._hcGate, gpu, isAborted))) return false;
    outMixed.fill(0);
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      for (let i = 0; i < D; i++) outMixed[i] += S._hcXn[base + i] / (1 + Math.exp(-S._hcGate[base + i]));
    }
    for (let i = 0; i < D; i++) outMixed[i] *= invHc;
    return true;
  };
  const _hcCombine = (resHc, cur, inject, hc, D) => {
    for (let s = 0; s < hc; s++) {
      const ws = 2 / (1 + Math.exp(-inject[s])), base = s * D;
      for (let i = 0; i < D; i++) resHc[base + i] += cur[i] * ws;
    }
  };
  const _q4PleGatherAsync = async (S, M, tokId) => {
    const qp = M.q4Ple, nGram = qp.ngramSize, perGram = qp.headsPerNgram, eos = qp.eosTok;
    const prev = S.plePrevToks, nPrev = nGram - 1;
    const ctx = S._pleCtx || (S._pleCtx = new Int32Array(nGram));
    ctx[0] = tokId;
    let cut = false;
    for (let s = 1; s < nGram; s++) {
      const t = cut ? -1 : prev[nPrev - s];
      cut = cut || t < 0 || t === eos;
      ctx[s] = cut ? eos : t;
    }
    const rowIds = S._pleRows || (S._pleRows = new Int32Array(qp.nHeads));
    for (let n = 2; n <= nGram; n++) {
      let mixed = BigInt.asUintN(64, BigInt(ctx[0]) * qp.multipliers[0]);
      for (let j = 1; j < n; j++) {
        mixed = BigInt.asUintN(64, mixed ^ BigInt.asUintN(64, BigInt(ctx[j]) * qp.multipliers[j]));
      }
      const base = (n - 2) * perGram;
      for (let g = 0; g < perGram; g++) {
        const hi = base + g;
        rowIds[hi] = Number(mixed % qp.headVocabs[hi]) + qp.headOffsets[hi];
      }
    }
    for (let i = 0; i < nPrev - 1; i++) prev[i] = prev[i + 1];
    if (nPrev > 0) prev[nPrev - 1] = tokId;
    const hd = qp.headDim;
    let subs = S._pleSub;
    if (!subs) {
      subs = new Array(qp.nHeads);
      for (let hi = 0; hi < qp.nHeads; hi++) subs[hi] = S.pleEmb.subarray(hi * hd, (hi + 1) * hd);
      S._pleSub = subs;
    }
    if (M.pleReadRow) {
      const proms = S._pleProms || (S._pleProms = new Array(qp.nHeads));
      for (let hi = 0; hi < qp.nHeads; hi++) proms[hi] = M.pleReadRow(rowIds[hi], subs[hi]);
      await Promise.all(proms);
    } else if (M.pleE) {
      for (let hi = 0; hi < qp.nHeads; hi++) rowOf(M.pleE, rowIds[hi], subs[hi]);
    }
  };
  const _q4PleApplyAsync = async (S, b, M, gpu, isAborted) => {
    const qp = b.q4Ple, hc = M.hcCount, D = M.D, hcDim = hc * D, invSqrtD = 1 / Math.sqrt(D);
    if (!(await _mvYield(qp.key, S.pleEmb, S._pleKey, gpu, isAborted))) return false;
    if (!(await _mvYield(qp.val, S.pleEmb, S._pleVal, gpu, isAborted))) return false;
    _groupedRms(S._pleKey, qp.normKey, hc, D, M.eps, S._pleKey);
    _groupedRms(S.resHc, qp.normQuery, hc, D, M.eps, S._pleQ);
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      let dot = 0;
      for (let i = 0; i < D; i++) dot += S._pleKey[base + i] * S._pleQ[base + i];
      dot *= invSqrtD;
      const mag = Math.sqrt(Math.max(Math.abs(dot), 1e-6));
      const sgn = dot > 0 ? 1 : (dot < 0 ? -1 : 0);
      const gate = 1 / (1 + Math.exp(-(sgn * mag)));
      for (let i = 0; i < D; i++) S._pleGated[base + i] = S._pleVal[i] * gate;
    }
    _groupedRms(S._pleGated, qp.normConv, hc, D, M.eps, S._pleNormed);
    const kern = qp.kern, dil = qp.dil, hist = (kern - 1) * dil, ch = S.pleConvHist, cw = qp.conv;
    for (let c = 0; c < hcDim; c++) {
      let acc = cw[c * kern + (kern - 1)] * S._pleNormed[c];
      for (let k = 0; k < kern - 1; k++) acc += cw[c * kern + k] * ch[k * dil * hcDim + c];
      const convOut = acc / (1 + Math.exp(-acc));
      S.resHc[c] += S._pleGated[c] + convOut;
    }
    if (hist > 1) ch.copyWithin(0, hcDim);
    if (hist > 0) ch.set(S._pleNormed, (hist - 1) * hcDim);
    return true;
  };
  const _runLayerAsync = async (S, M, l, b, pos, gpu, isAborted) => {
    const D = M.D, isGelu = M.act === 'gelu', resSc = M.residualScale || 1, st = S.steering, hasHc = !!(M.hcCount > 1 && b.hcAttn && b.hcFfn);
    if (b.rwkv) { rwkvStep(S, l, b, M, D, S.x, S.h); return true; }
    if (hasHc && b.q4Ple && S.pleEmb) {
      if (!(await _q4PleApplyAsync(S, b, M, gpu, isAborted))) return false;
    }
    if (hasHc) {
      if (!(await _hcMixAsync(S, b.hcAttn, S.resHc, M.hcCount, D, M.eps, S.h, S._hcInj, gpu, isAborted))) return false;
    } else if (b.n1b) _ln(S.x, b.n1, b.n1b, M.eps, S.h); else rms(S.x, b.n1, M.eps, S.h);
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
    if (hasHc) {
      if (b.ob) for (let i = 0; i < D; i++) S.t[i] += b.ob[i];
      _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      if (!(await _hcMixAsync(S, b.hcFfn, S.resHc, M.hcCount, D, M.eps, S.h, S._hcInj, gpu, isAborted))) return false;
      S.x.fill(0);
    } else {
      if (b.ob) for (let i = 0; i < D; i++) S.x[i] += (S.t[i] + b.ob[i]) * resSc;
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
      if (b.n2b) _ln(S.x, b.n2, b.n2b, M.eps, S.h); else rms(S.x, b.n2, M.eps, S.h);
    }
    if (b.moe) {
      if (!(await moeFFNAsync(S, b.moe, D, S.x, gpu, isAborted))) return false;
      if (hasHc) _hcCombine(S.resHc, S.x, S._hcInj, M.hcCount, D);
    } else if (b.fusedSwiglu) {
      /* 融合 Gate+Up SwiGLU (PLaMo-3: ffn_up [2*FF, D] -> 前半 gate, 後半 up) */
      const ff = b.d.c, u2 = S._ffnUp || (S._ffnUp = new Float64Array(b.u.r));
      if (!(await _mvYield(b.u, S.h, u2, gpu, isAborted))) return false;
      const g = S.g;
      for (let i = 0; i < ff; i++) { const z = u2[i]; g[i] = (z / (1 + Math.exp(-z))) * u2[ff + i]; }
      if (!(await _mvYield(b.d, g, S.t, gpu, isAborted))) return false;
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (hasHc) _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    } else if (!b.g) {
      if (!(await _mvYield(b.u, S.h, S.u, gpu, isAborted))) return false;
      const ff = b.u.r;
      if (b.ub) for (let i = 0; i < ff; i++) S.u[i] += b.ub[i];
      for (let i = 0; i < ff; i++) { const g = S.u[i]; S.g[i] = 0.5 * g * (1 + Math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))); }
      if (!(await _mvYield(b.d, S.g, S.t, gpu, isAborted))) return false;
      if (b.db) for (let i = 0; i < D; i++) S.t[i] += b.db[i];
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (hasHc) _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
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
      if (hasHc) _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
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
  /* Inkling-2 / Inkling-2-Loop (Looped MoE + AttnRes + ShortConv + RelBias + Sink + SiTU) 推論パス — ゼロアロケーション & WebGPU 加速 */
  const _inkRmsNoW = (src, dst, n, eps) => {
    let s = 0, i = 0; const n4 = n - 3;
    for (; i < n4; i += 4) s += src[i] * src[i] + src[i + 1] * src[i + 1] + src[i + 2] * src[i + 2] + src[i + 3] * src[i + 3];
    for (; i < n; i++) s += src[i] * src[i];
    const r = 1 / Math.sqrt(s / n + eps);
    for (i = 0; i < n4; i += 4) { dst[i] = src[i] * r; dst[i + 1] = src[i + 1] * r; dst[i + 2] = src[i + 2] * r; dst[i + 3] = src[i + 3] * r; }
    for (; i < n; i++) dst[i] = src[i] * r;
  };
  const _inkMix = (st, blocks, nBlocks, cur, query, nQ, outs, D) => {
    const M = nBlocks + 1, normCur = st.normPool[0], sc = st.mixScores, invSqrtD = 1 / Math.sqrt(D);
    /* blocks[0..nBlocks-1] は格納時に一度だけ RMS 正規化済み (O(L^2) 二重走査を完全排除) */
    _inkRmsNoW(cur, normCur, D, 1e-6);
    for (let q = 0; q < nQ; q++) {
      const qOff = q * D;
      let mx = -Infinity;
      for (let m = 0; m < M; m++) {
        const nm = m < nBlocks ? blocks[m] : normCur;
        let d = 0;
        for (let i = 0; i < D; i++) d += nm[i] * query[qOff + i];
        d *= invSqrtD;
        sc[m] = d;
        if (d > mx) mx = d;
      }
      let z = 0;
      for (let m = 0; m < M; m++) { const e = Math.exp(sc[m] - mx); sc[m] = e; z += e; }
      const invZ = z > 0 ? 1 / z : 1, out = outs[q];
      out.fill(0);
      for (let m = 0; m < M; m++) {
        const w = sc[m] * invZ, nm = m < nBlocks ? blocks[m] : normCur;
        for (let i = 0; i < D; i++) out[i] += w * nm[i];
      }
    }
  };
  const _inkConvolve = (cur, weight, dynamic, hist, nCh, nConv, nHeads) => {
    const cLag = nConv - 1, scale = 1 / Math.sqrt((dynamic ? 2 : 1) * nConv + 1);
    const hd = dynamic ? ((nCh / nHeads) | 0) : 0;
    for (let ch = 0; ch < nCh; ch++) {
      const xCur = cur[ch], hb = ch * cLag, wb = ch * nConv;
      let s = xCur * weight[wb + cLag];
      for (let k = 0; k < cLag; k++) s += hist[hb + k] * weight[wb + k];
      if (dynamic) {
        const db = ((ch / hd) | 0) * nConv;
        s += xCur * dynamic[db];
        for (let lag = 1; lag < nConv; lag++) s += hist[hb + cLag - lag] * dynamic[db + lag];
      }
      for (let k = 0; k < cLag - 1; k++) hist[hb + k] = hist[hb + k + 1];
      if (cLag > 0) hist[hb + cLag - 1] = xCur;
      cur[ch] = (xCur + s) * scale;
    }
  };
  const _inkClip = (vec, scale, nH, dim, thresh) => {
    for (let h = 0; h < nH; h++) {
      const b = h * dim;
      let s2 = 0;
      if (scale) {
        for (let j = 0; j < dim; j++) { const v = vec[b + j] * scale[b + j]; vec[b + j] = v; s2 += v * v; }
      } else {
        for (let j = 0; j < dim; j++) { const v = vec[b + j]; s2 += v * v; }
      }
      const nrm = Math.sqrt(s2);
      if (nrm > thresh) {
        const sc = thresh / nrm;
        for (let j = 0; j < dim; j++) vec[b + j] *= sc;
      }
    }
  };
  const _inkAttn = (S, slot, bl, pos, q, r, sinks, relBias, nRel, nExtent, swaWin, a) => {
    const M = S.M, H = M.H, H_kv = bl.H_kv || M.H_kv, hd = bl.hd || M.hd, kvD = bl.kvDim || M.kvDim;
    const gRatio = Math.max(1, (H / H_kv) | 0), sc1 = 1 / Math.sqrt(hd), sc = S.sc;
    const K = S.K[slot], Vc = S.Vc[slot], kvq = S.kvQuant, T = kvq === 'f16' ? f16tab() : null;
    const Ks = S.Ks ? S.Ks[slot] : null, Vs = S.Vs ? S.Vs[slot] : null;
    const t0 = (bl.swa && swaWin > 0 && pos >= swaWin) ? (pos - swaWin + 1) : 0;
    const hd4 = hd - 3;
    for (let hh = 0; hh < H; hh++) {
      const b = hh * hd, kh = (hh / gRatio) | 0, bkv = kh * hd, rb = hh * nRel;
      const sinkVal = sinks[hh];
      let mx = sinkVal;
      for (let t = t0; t <= pos; t++) {
        let d = 0, i = 0; const o = t * kvD + bkv;
        if (kvq === 'f16') {
          for (; i < hd4; i += 4) d += q[b + i] * T[K[o + i]] + q[b + i + 1] * T[K[o + i + 1]] + q[b + i + 2] * T[K[o + i + 2]] + q[b + i + 3] * T[K[o + i + 3]];
          for (; i < hd; i++) d += q[b + i] * T[K[o + i]];
          d *= sc1;
        } else if (kvq === 'q8') {
          for (; i < hd4; i += 4) d += q[b + i] * K[o + i] + q[b + i + 1] * K[o + i + 1] + q[b + i + 2] * K[o + i + 2] + q[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += q[b + i] * K[o + i];
          d *= Ks[t] * sc1;
        } else {
          for (; i < hd4; i += 4) d += q[b + i] * K[o + i] + q[b + i + 1] * K[o + i + 1] + q[b + i + 2] * K[o + i + 2] + q[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += q[b + i] * K[o + i];
          d *= sc1;
        }
        const dist = pos - t;
        if (dist >= 0 && dist < nExtent && relBias) {
          const bo = dist * nRel;
          let rbv = 0;
          for (let j = 0; j < nRel; j++) rbv += relBias[bo + j] * r[rb + j];
          d += rbv;
        }
        sc[t] = d;
        if (d > mx) mx = d;
      }
      let z = Math.exp(sinkVal - mx);
      for (let t = t0; t <= pos; t++) { const e = Math.exp(sc[t] - mx); sc[t] = e; z += e; }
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
  let _inkProbs = new Float64Array(128), _inkSel = new Float64Array(128);
  const _inkMoeItems = Array.from({ length: 16 }, () => ({ gu: null, d: null, w: 0, _egu: null, _ed: null }));
  const _inkOut1 = [null], _inkOut3 = [null, null, null];
  const _inkBatchM4 = [null, null, null, null], _inkBatchO4 = [null, null, null, null], _inkBatchX4 = [null, null, null, null];
  const _inkBatchM2 = [null, null], _inkBatchO2 = [null, null];
  const stepInkling2Async = async (S, id, want, gpu, isAborted) => {
    const M = S.M, ik = M.inkling2, st = S.ink, D = M.D, H = M.H;
    if (id < 0 || id >= M.V) return false;
    if (S.photon && S.pos >= S.photon.trigger) kvCompactPhoton(S);
    if (S.pos >= M.ctx) {
      if (!(S.photon && kvCompactPhoton(S)) && !kvShiftSink(S)) return false;
    }
    const pos = S.pos;
    if (M.E && M.E._readRow) await M.E._readRow(id, S.x);
    else rowOf(M.E, id, S.x);
    if (ik.tokNorm) rms(S.x, ik.tokNorm, M.eps, st.cur);
    else st.cur.set(S.x);
    const tau = 1 + ik.logScaleAlpha * Math.log(Math.max(1, (pos + 1) / ik.logScaleFloor));
    const blocks = st.blockPool;
    let nBlocks = 0;
    const mvCpuFast = async (W, xVec, yVec) => {
      if (W._gpuOnly) return _mvYield(W, xVec, yVec, gpu, isAborted);
      mv(W, xVec, yVec);
      return true;
    };
    const ctrlApply = async (curVec, msgVec, loop, ctrl, dstVec) => {
      /* 小規模コントローラ (2304x64 = 147K ops) は GPU 往復 IPC を避けて CPU で 0.05ms 即時実行 */
      _inkRmsNoW(curVec, st.ctrlIn.subarray(0, D), D, 1e-6);
      _inkRmsNoW(msgVec, st.ctrlIn.subarray(D, D * 2), D, 1e-6);
      if (!(await mvCpuFast(loop.down[ctrl], st.ctrlIn, st.ctrlLo))) return false;
      if (!(await mvCpuFast(loop.gain[ctrl], st.ctrlLo, st.ctrlGain))) return false;
      if (!(await mvCpuFast(loop.forget[ctrl], st.ctrlLo, st.ctrlForget))) return false;
      for (let i = 0; i < D; i++) {
        const g = Math.tanh(st.ctrlGain[i]), f = Math.tanh(st.ctrlForget[i]);
        dstVec[i] = curVec[i] - f * curVec[i] + g * msgVec[i];
      }
      return true;
    };
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    let lastInkYield = (isBrowser && typeof performance !== 'undefined') ? performance.now() : 0;
    const inkMoeItems = _inkMoeItems;
    _inkOut3[0] = st.inQ; _inkOut3[1] = st.inK; _inkOut3[2] = st.inV;
    _inkBatchO4[0] = S.q; _inkBatchO4[1] = S.k; _inkBatchO4[2] = S.v; _inkBatchO4[3] = S.ag;
    _inkBatchO2[0] = S.q; _inkBatchO2[1] = S.ag;
    const runLayer = async (slot, ip, hasMsg) => {
      if (isAborted && isAborted()) return false;
      if (isBrowser && typeof performance !== 'undefined') {
        const now = performance.now();
        if (now - lastInkYield >= 24) { await _fastYield(); lastInkYield = performance.now(); }
      }
      const bl = M._lazyLayers ? await M._loadLayer(ip) : M.blk[ip];
      if (!bl || bl.ok === false || !bl.ink) return false;
      const bi = bl.ink, cs = st.conv[slot], isSwa = !!bl.swa;
      const hd = bl.hd || M.hd, H_kv = bl.H_kv || M.H_kv, kvD = bl.kvDim || M.kvDim, qD = bl.qDim || (H * hd);
      st.inpSA.set(st.cur);
      if (bi.attnResQ) {
        if (isSwa) {
          _inkOut1[0] = st.inQ;
          _inkMix(st, blocks, nBlocks, st.cur, bi.attnResQ, 1, _inkOut1, D);
          st.inK.set(st.inQ); st.inV.set(st.inQ);
        } else {
          _inkMix(st, blocks, nBlocks, st.cur, bi.attnResQ, 3, _inkOut3, D);
        }
      } else {
        st.inQ.set(st.cur); st.inK.set(st.cur); st.inV.set(st.cur);
      }
      if (hasMsg && bi.loop) {
        if (!(await ctrlApply(st.inQ, st.msg[0], bi.loop, 0, st.inQ))) return false;
        if (!(await ctrlApply(st.inK, st.msg[1], bi.loop, 1, st.inK))) return false;
        if (!(await ctrlApply(st.inV, st.msg[2], bi.loop, 2, st.inV))) return false;
      }
      if (isSwa && hasMsg) {
        rms(st.inQ, bl.n1, M.eps, st.inQ);
        rms(st.inK, bl.n1, M.eps, st.inK);
        rms(st.inV, bl.n1, M.eps, st.inV);
      } else if (isSwa) {
        rms(st.inQ, bl.n1, M.eps, st.inQ);
        st.inK.set(st.inQ); st.inV.set(st.inQ);
      } else {
        rms(st.inQ, bi.qInpN, M.eps, st.inQ);
        rms(st.inK, bi.kInpN, M.eps, st.inK);
        rms(st.inV, bi.vInpN, M.eps, st.inV);
      }
      let gateDone = false;
      if (gpu && typeof gpu.mvBatchAsync === 'function' && isSwa && !hasMsg && bl.attnGate && _isGpuMat(bl.q) && _isGpuMat(bl.k) && _isGpuMat(bl.v) && _isGpuMat(bl.attnGate)) {
        _inkBatchM4[0] = bl.q; _inkBatchM4[1] = bl.k; _inkBatchM4[2] = bl.v; _inkBatchM4[3] = bl.attnGate;
        const bOk = await gpu.mvBatchAsync(_inkBatchM4, st.inQ, _inkBatchO4);
        if (bOk) gateDone = true;
        else {
          if (!(await _mvYield(bl.q, st.inQ, S.q, gpu, isAborted))) return false;
          if (!(await _mvYield(bl.k, st.inK, S.k, gpu, isAborted))) return false;
          if (!(await _mvYield(bl.v, st.inV, S.v, gpu, isAborted))) return false;
        }
      } else if (gpu && typeof gpu.mvMultiAsync === 'function' && bl.attnGate && _isGpuMat(bl.q) && _isGpuMat(bl.k) && _isGpuMat(bl.v) && _isGpuMat(bl.attnGate)) {
        /* Full-Attn / Loop パスも異入力 [inQ, inK, inV, inQ] を 1 回の GPU submit + mapAsync へ完全融合 (72 回/tok の同期ストール削減) */
        _inkBatchM4[0] = bl.q; _inkBatchM4[1] = bl.k; _inkBatchM4[2] = bl.v; _inkBatchM4[3] = bl.attnGate;
        _inkBatchX4[0] = st.inQ; _inkBatchX4[1] = st.inK; _inkBatchX4[2] = st.inV; _inkBatchX4[3] = st.inQ;
        if (await gpu.mvMultiAsync(_inkBatchM4, _inkBatchX4, _inkBatchO4)) gateDone = true;
        else {
          if (!(await _mvYield(bl.q, st.inQ, S.q, gpu, isAborted))) return false;
          if (!(await _mvYield(bl.k, st.inK, S.k, gpu, isAborted))) return false;
          if (!(await _mvYield(bl.v, st.inV, S.v, gpu, isAborted))) return false;
        }
      } else {
        if (gpu && typeof gpu.mvBatchAsync === 'function' && bl.attnGate && _isGpuMat(bl.q) && _isGpuMat(bl.attnGate)) {
          _inkBatchM2[0] = bl.q; _inkBatchM2[1] = bl.attnGate;
          if (await gpu.mvBatchAsync(_inkBatchM2, st.inQ, _inkBatchO2)) gateDone = true;
          else if (!(await _mvYield(bl.q, st.inQ, S.q, gpu, isAborted))) return false;
        } else {
          if (!(await _mvYield(bl.q, st.inQ, S.q, gpu, isAborted))) return false;
        }
        if (!(await _mvYield(bl.k, st.inK, S.k, gpu, isAborted))) return false;
        if (!(await _mvYield(bl.v, st.inV, S.v, gpu, isAborted))) return false;
      }
      /* 小規模射影 (kConvProj/vConvProj/rel/sinkProj) は CPU で 0.01~0.2ms 実行し GPU 同期ストールを回避 */
      if (!isSwa && bi.kConvProj && bi.vConvProj) {
        if (!(await mvCpuFast(bi.kConvProj, st.inK, st.dynK))) return false;
        if (!(await mvCpuFast(bi.vConvProj, st.inV, st.dynV))) return false;
      }
      _inkConvolve(S.k, bi.kConv, isSwa ? null : st.dynK, cs.k, kvD, ik.nConv, H_kv);
      _inkConvolve(S.v, bi.vConv, isSwa ? null : st.dynV, cs.v, kvD, ik.nConv, H_kv);
      if (!(await mvCpuFast(bi.rel, st.inQ, st.r))) return false;
      _inkClip(S.q, bi.qClip, H, hd, ik.qkClip);
      _inkClip(S.k, null, H_kv, hd, ik.qkClip);
      rmsHeadNoWeight(S.v, H_kv, hd, M.eps);
      _inkClip(st.r, bi.relClip, H, ik.nRel, ik.relClip);
      if (!isSwa && tau !== 1) {
        for (let i = 0; i < qD; i++) S.q[i] *= tau;
        for (let i = 0, nR = H * ik.nRel; i < nR; i++) st.r[i] *= tau;
      }
      if (!(await mvCpuFast(bi.sinkProj, st.inQ, st.sinks))) return false;
      kvWrite(S, slot, pos, kvD);
      _inkAttn(S, slot, bl, pos, S.q, st.r, st.sinks, bi.relBias, ik.nRel, isSwa ? ik.swa : ik.relExtent, ik.swa, S.a);
      if (bl.attnGate) {
        if (!gateDone && !(await _mvYield(bl.attnGate, st.inQ, S.ag, gpu, isAborted))) return false;
        for (let i = 0; i < qD; i++) S.a[i] /= (1 + Math.exp(-S.ag[i]));
      }
      if (!(await _mvYield(bl.o, S.a, st.cur, gpu, isAborted))) return false;
      _inkConvolve(st.cur, bi.attnPostConv, null, cs.ap, D, ik.nConv, 0);
      if (ip % ik.blockSize === 0) {
        _inkRmsNoW(st.inpSA, blocks[nBlocks++], D, 1e-6);
      } else {
        for (let i = 0; i < D; i++) st.cur[i] += st.inpSA[i];
      }
      st.ffnInp.set(st.cur);
      _inkOut1[0] = st.cur;
      _inkMix(st, blocks, nBlocks, st.ffnInp, bi.ffnResQ, 1, _inkOut1, D);
      if (hasMsg && bi.loop) {
        if (!(await ctrlApply(st.cur, st.msg[3], bi.loop, 3, st.cur))) return false;
      }
      rms(st.cur, bl.n2, M.eps, S.h);
      /* MoE with Sigmoid + exp_probs_b + expert_weights_scale + fused gate_up + SiTU */
      const moe = bl.moe;
      if (moe.nExp > _moeLogits.length) _moeLogits = new Float64Array(moe.nExp);
      if (moe.nExp > _inkProbs.length) { _inkProbs = new Float64Array(moe.nExp); _inkSel = new Float64Array(moe.nExp); }
      if (moe.topK > _moeIdx.length) { _moeIdx = new Int32Array(moe.topK); _moeWts = new Float64Array(moe.topK); }
      const rLogits = _moeLogits, probs = _inkProbs, sel = _inkSel, topIdx = _moeIdx, wts = _moeWts, K = moe.topK, epb = moe.expProbsB;
      if (!(await mvCpuFast(moe.router, S.h, rLogits))) return false;
      let filled = 0;
      for (let e = 0; e < moe.nExp; e++) {
        const p = 1 / (1 + Math.exp(-rLogits[e]));
        probs[e] = p;
        const s = epb ? (p + epb[e]) : p;
        sel[e] = s;
        if (filled < K) {
          let j = filled++;
          while (j > 0 && sel[topIdx[j - 1]] < s) { topIdx[j] = topIdx[j - 1]; j--; }
          topIdx[j] = e;
        } else if (s > sel[topIdx[K - 1]]) {
          let j = K - 1;
          while (j > 0 && sel[topIdx[j - 1]] < s) { topIdx[j] = topIdx[j - 1]; j--; }
          topIdx[j] = e;
        }
      }
      let wSum = 0;
      for (let k = 0; k < filled; k++) { const p = probs[topIdx[k]]; wts[k] = p; wSum += p; }
      const wMul = ik.expScale / (wSum + 1e-20);
      if (moe.lazyExps && gpu) moe.lazyExps._gpu = gpu;
      let exps;
      if (moe.lazyExps) {
        _moeProms.length = filled;
        for (let k = 0; k < filled; k++) _moeProms[k] = _loadLazyExpert(moe.lazyExps, topIdx[k]);
        exps = await Promise.all(_moeProms);
      } else {
        exps = null;
      }
      st.ffnOut.fill(0);
      const beta = ik.situBeta, invBeta = 1 / beta, lb = ik.situLinearBeta, invLb = lb > 0 ? 1 / lb : 0;
      let usedFusedGpu = false;
      if (gpu && typeof gpu.moeSituBatchFusedAsync === 'function' && filled <= inkMoeItems.length) {
        let allFused = true;
        for (let k = 0; k < filled; k++) {
          const ex = exps ? exps[k] : moe.experts[topIdx[k]];
          if (!ex || !ex.gu || !ex.d || !_isGpuMat(ex.gu) || !_isGpuMat(ex.d)) { allFused = false; break; }
          inkMoeItems[k].gu = ex.gu; inkMoeItems[k].d = ex.d; inkMoeItems[k].w = wts[k] * wMul;
        }
        if (allFused) {
          usedFusedGpu = await gpu.moeSituBatchFusedAsync(inkMoeItems, S.h, st.ffnOut, filled, beta, lb);
        }
      }
      if (!usedFusedGpu) {
        for (let k = 0; k < filled; k++) {
          const ex = exps ? exps[k] : moe.experts[topIdx[k]];
          const w = wts[k] * wMul;
          const ff = ex.gu ? (ex.gu.r >> 1) : ex.g.r;
          if (ex.gu) {
            if (!(await _mvYield(ex.gu, S.h, st.gu, gpu, isAborted))) return false;
            for (let j = 0; j < ff; j++) {
              const gv = st.gu[j], uv = st.gu[ff + j];
              const act = beta * Math.tanh(gv * invBeta) / (1 + Math.exp(-gv));
              st.mid[j] = act * (lb > 0 ? lb * Math.tanh(uv * invLb) : uv);
            }
          } else {
            if (!(await _mvYield(ex.g, S.h, S.g, gpu, isAborted))) return false;
            if (!(await _mvYield(ex.u, S.h, S.u, gpu, isAborted))) return false;
            for (let j = 0; j < ff; j++) {
              const gv = S.g[j], uv = S.u[j];
              const act = beta * Math.tanh(gv * invBeta) / (1 + Math.exp(-gv));
              st.mid[j] = act * (lb > 0 ? lb * Math.tanh(uv * invLb) : uv);
            }
          }
          if (!(await _mvYield(ex.d, st.mid, st.tmpD, gpu, isAborted))) return false;
          for (let i = 0; i < D; i++) st.ffnOut[i] += w * st.tmpD[i];
        }
      }
      _inkConvolve(st.ffnOut, bi.ffnPostConv, null, cs.fp, D, ik.nConv, 0);
      for (let i = 0; i < D; i++) st.cur[i] = st.ffnInp[i] + st.ffnOut[i];
      return true;
    };
    const coreStart = ik.nPasses >= 2 ? ik.coreStart : ik.nPhys;
    const coreEnd = ik.nPasses >= 2 ? ik.coreEnd : ik.nPhys;
    for (let ip = 0; ip < coreStart; ip++) {
      if (!(await runLayer(ip, ip, false))) return false;
    }
    if (ik.nPasses >= 2 && coreEnd > coreStart) {
      st.prelude.set(st.cur);
      const preludeBlocks = nBlocks;
      const bank = st.bankPool;
      let nBank = 0;
      for (let pass = 0; pass < ik.nPasses; pass++) {
        if (pass > 0) {
          nBank = 0;
          for (let m = preludeBlocks + 1; m < nBlocks; m++) bank[nBank++].set(blocks[m]);
          st.bankOut.set(st.cur);
          st.cur.set(st.prelude);
          nBlocks = preludeBlocks;
        }
        for (let ip = coreStart; ip < coreEnd; ip++) {
          const slot = pass === 0 ? ip : (ik.nPhys + (pass - 1) * (coreEnd - coreStart) + (ip - coreStart));
          if (pass === 0) {
            if (!(await runLayer(slot, ip, false))) return false;
          } else {
            const bl = M._lazyLayers ? await M._loadLayer(ip) : M.blk[ip];
            if (!bl || !bl.ink || !bl.ink.loop || !bl.ink.loop.msgQ) return false;
            _inkMix(st, bank, nBank, st.bankOut, bl.ink.loop.msgQ, 4, st.msg, D);
            if (!(await runLayer(slot, ip, true))) return false;
          }
        }
      }
      for (let ip = coreEnd; ip < ik.nPhys; ip++) {
        if (!(await runLayer(ip, ip, false))) return false;
      }
    }
    S.pos = pos + 1; S.seen++;
    if (!want) return true;
    if (ik.outResQuery) {
      _inkOut1[0] = st.tmpD;
      _inkMix(st, blocks, nBlocks, st.cur, ik.outResQuery, 1, _inkOut1, D);
      rms(st.tmpD, M.nf, M.eps, S.h);
    } else {
      rms(st.cur, M.nf, M.eps, S.h);
    }
    if (!(await _mvYield(M.O, S.h, S.logits, gpu, isAborted))) return false;
    const V_unpad = M.V_unpad || M.V;
    if (M.logitSoftCap > 0) {
      const cap = M.logitSoftCap, invCap = 1 / cap;
      for (let v = 0; v < V_unpad; v++) S.logits[v] = cap * Math.tanh(S.logits[v] * invCap);
    }
    for (let v = V_unpad; v < M.V; v++) S.logits[v] = -1e30;
    return true;
  };
  const stepAsync = async (S, id, want, gpu, isAborted, greedyArgmax) => {
    const M = S.M, lazy = !!(M && M._lazyLayers && typeof M._loadLayer === 'function');
    if (M && M.inkling2) {
      S._gpuArgmax = -1;
      return stepInkling2Async(S, id, want, gpu, isAborted);
    }
    const needAsync = !!(gpu || lazy || (M && (M.pleReadRow || (M.E && M.E._readRow) || M.hcCount > 1 || M.q4Ple || (M.blk && M.blk.some((bl) => bl && bl.moe && bl.moe.lazyExps)))));
    S._gpuArgmax = -1;
    if (!needAsync) return step(S, id, want);
    if (id < 0 || id >= M.V) return false;
    if (S.photon && S.pos >= S.photon.trigger) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      kvCompactPhoton(S);
    }
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!(S.photon && kvCompactPhoton(S)) && !kvShiftSink(S)) return false;
    }
    const pos = S.pos, D = M.D;
    if (M.E && M.E._readRow) await M.E._readRow(id, S.x);
    else rowOf(M.E, id, S.x);
    if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) S.x[i] *= M.embScale;
    if (M.q4Ple && S.pleEmb) {
      await _q4PleGatherAsync(S, M, id);
    } else if (M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE)) {
      const tot = M.L * M.pleDim;
      const tv = S._pleTok || (S._pleTok = new Float64Array(tot));
      if (M.pleReadRow) await M.pleReadRow(id, tv); else rowOf(M.pleE, id, tv);
    }
    if (M.hcCount > 1 && S.resHc) {
      for (let s = 0; s < M.hcCount; s++) S.resHc.set(S.x, s * D);
    }
    /* フル GPU 常駐パス: 全層を 1 回の GPU submit で完結 (Prefill 中は同期ゼロ、Gemma4 PLE も 100% GPU、Greedy 時は 8 バイト読戻しのみ) */
    if (gpu && !lazy && !S.steering && typeof gpu.initResident === 'function' && typeof gpu.stepResidentAsync === 'function') {
      if (S._gpuRes === undefined) { S._gpuRes = gpu.initResident(M, S._resOpts); S._gpuResPos = 0; }
      if (S._gpuRes && pos < S._gpuResPos) S._gpuResPos = pos;
      if (S._gpuRes && pos === S._gpuResPos) {
        try {
          let pleArg = null;
          if (M.pleDim > 0 && M.pleProj && S._pleTok) {
            if (S._gpuRes.hasGpuPle) pleArg = S._pleTok;
            else { const pv = S.ple || (S.ple = new Float64Array(M.L * M.pleDim)); _finishPle(M, S._pleTok, S.x, pv); pleArg = pv; }
          }
          const r = await gpu.stepResidentAsync(S._gpuRes, S.x, pos, !!want, !!greedyArgmax, S.logits, pleArg);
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
    if (M.pleDim > 0 && M.pleProj && S._pleTok && !M.q4Ple) {
      const pv = S.ple || (S.ple = new Float64Array(M.L * M.pleDim));
      _finishPle(M, S._pleTok, S.x, pv);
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
      if (M.hcCount > 1 && M.hcHead && S.resHc) {
        if (!(await _hcMixAsync(S, M.hcHead, S.resHc, M.hcCount, D, M.eps, S.h, null, gpu, isAborted))) return false;
      } else if (M.nfb) _ln(S.x, M.nf, M.nfb, M.eps, S.h); else rms(S.x, M.nf, M.eps, S.h);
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
      if (M.E && M.E._readRow) await M.E._readRow(id, xSlice);
      else rowOf(M.E, id, xSlice);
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
    if (S.ink && Array.isArray(S.ink.conv)) {
      for (let i = 0; i < S.ink.conv.length; i++) {
        const c = S.ink.conv[i];
        if (c) { z(c.k); z(c.v); z(c.ap); z(c.fp); }
      }
    }
    if (S.photon) { S.photon.mass.fill(1); S.photon.logMass.fill(0); S.photon.level.fill(0); S.photon.compactions = 0; }
    if (S._gpuRes && typeof S._gpuRes.destroy === 'function') {
      try { S._gpuRes.destroy(); } catch (e) {}
    }
    S._gpuRes = undefined;
    S._gpuResPos = 0;
    S._gpuArgmax = -1;
    S._gpuDnGen = (S._gpuDnGen || 0) + 1;
    S.pos = 0;
    S.seen = 0;
  };
  /* GPU 常駐重み・KV バッファを破棄せず O(1) でセッション状態だけを初期化する再利用ヘルパ (マルチターン VRAM リーク・再アップロード完全防止) */
  const _resetSessionInPlace = (S, steering) => {
    if (!S) return;
    const z = (a) => { if (a && typeof a.fill === 'function') a.fill(0); };
    if (Array.isArray(S.rec)) {
      for (let i = 0; i < S.rec.length; i++) {
        const r = S.rec[i];
        if (r) { z(r.hist); z(r.convHist); z(r.hState); }
      }
    }
    if (S.ink && Array.isArray(S.ink.conv)) {
      for (let i = 0; i < S.ink.conv.length; i++) {
        const c = S.ink.conv[i];
        if (c) { z(c.k); z(c.v); z(c.ap); z(c.fp); }
      }
    }
    if (S.plePrevToks) S.plePrevToks.fill(-1);
    if (S.pleConvHist) S.pleConvHist.fill(0);
    if (S.photon) { S.photon.mass.fill(1); S.photon.logMass.fill(0); S.photon.level.fill(0); S.photon.compactions = 0; }
    S.pos = 0;
    S.seen = 0;
    S._gpuResPos = 0;
    S._gpuArgmax = -1;
    S._gpuDnGen = (S._gpuDnGen || 0) + 1;
    S.steering = steering || null;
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
    const _nowMs = () => (typeof performance !== 'undefined' && typeof performance.now === 'function') ? performance.now() : Date.now();
    const prof = { prefillTokens: 0, prefillMs: 0, prefillBatched: false, decodeTokens: 0, decodeMs: 0, resident: false, hasBatch4: false };
    const kvQuant = opt.kvQuant || 'f32';
    const attentionSink = opt.attentionSink !== undefined ? opt.attentionSink : 4;
    const _devMemGB = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 0;
    const lowMem = opt.lowMem === true || (opt.lowMem === 'auto' && _devMemGB > 0 && _devMemGB <= 4);
    const vramBudgetMB = opt.vramBudgetMB > 0 ? opt.vramBudgetMB : (lowMem ? 1536 : 0);
    const _resOpts = { lowMem: lowMem, vramBudgetMB: vramBudgetMB, kvQuant: (opt.kvQuant === 'q8' || lowMem) ? 'q8' : 'f16' };
    /* 同時リクエストによる KV キャッシュ競合を防ぐ FIFO 直列化ミューテックス */
    let _lockTail = Promise.resolve();
    const acquireLock = () => {
      const prev = _lockTail;
      let rel = null;
      _lockTail = new Promise((r) => { rel = r; });
      return prev.then(() => rel);
    };
    const _calcTpm = () => {
      const decTps = prof.decodeMs > 0 ? (prof.decodeTokens * 1000 / prof.decodeMs) : 0;
      const gSt = gpu && typeof gpu.stats === 'function' ? gpu.stats() : null;
      let memGiB = 0;
      if (gSt && gSt.vramBytes > 0) memGiB += gSt.vramBytes / 1073741824;
      if (kvS && kvS.K && M) {
        const bp = kvS.kvQuant === 'q8' ? 1 : (kvS.kvQuant === 'f16' ? 2 : 4);
        let kvB = 0;
        for (let l = 0; l < kvS.K.length; l++) if (kvS.K[l]) kvB += kvS.pos * ((M.blk[l < M.L ? l : 0] && M.blk[l < M.L ? l : 0].kvDim) || M.kvDim || M.D) * bp * 2;
        memGiB += kvB / 1073741824;
      }
      if (memGiB <= 0 && M) memGiB = Math.max(0.01, (M.L * M.D * M.D * 4) / 1073741824);
      return decTps > 0 && memGiB > 0 ? +(decTps / memGiB).toFixed(2) : 0;
    };
    const _photonStats = () => {
      if (!kvS || !kvS.photon) return { active: !!opt.photonKv, compressionRatio: 1, logicalTokens: kvS ? kvS.seen : 0, physicalSlots: kvS ? kvS.pos : 0, compactions: 0 };
      const ph = kvS.photon;
      return {
        active: true, c1: ph.c1, c2: ph.c2, localWindow: ph.localWindow, sink: ph.sink,
        logicalTokens: kvS.seen, physicalSlots: kvS.pos,
        compressionRatio: kvS.pos > 0 ? +(kvS.seen / kvS.pos).toFixed(2) : 1,
        compactions: ph.compactions
      };
    };
    const eng = {
      backend: () => (gpu ? 'webgpu' : 'cpu'),
      memoryProfile: () => ({
        lowMem: lowMem,
        deviceMemoryGB: _devMemGB || null,
        vramBudgetMB: vramBudgetMB || (kvS && kvS._gpuRes ? kvS._gpuRes.vramBudgetMB : 0),
        kvQuant: (kvS && kvS._gpuRes) ? kvS._gpuRes.kvQuant : _resOpts.kvQuant,
        residentLayers: (kvS && kvS._gpuRes) ? kvS._gpuRes.hotL : 0,
        totalLayers: M ? M.L : 0,
        streamingLayers: !!(kvS && kvS._gpuRes && kvS._gpuRes.streamingLayers),
        photonKv: _photonStats(),
        tpm: _calcTpm(),
        gpu: gpu && typeof gpu.stats === 'function' ? gpu.stats() : null
      }),
      profile: () => ({
        backend: gpu ? (prof.resident ? 'webgpu-resident' : 'webgpu-hybrid') : 'cpu',
        resident: prof.resident,
        hasBatch4: prof.hasBatch4,
        prefill: { tokens: prof.prefillTokens, ms: +prof.prefillMs.toFixed(2), tokPerSec: prof.prefillMs > 0 ? +(prof.prefillTokens * 1000 / prof.prefillMs).toFixed(2) : 0, batched: prof.prefillBatched },
        decode: { tokens: prof.decodeTokens, ms: +prof.decodeMs.toFixed(2), tokPerSec: prof.decodeMs > 0 ? +(prof.decodeTokens * 1000 / prof.decodeMs).toFixed(2) : 0 },
        tpm: _calcTpm(),
        photonKv: _photonStats(),
        gpu: gpu && typeof gpu.stats === 'function' ? gpu.stats() : null
      }),
      info: () => (M ? info(M) : null),
      visionInfo: () => (V ? { D: V.D, outDim: V.outDim, L: V.L, H: V.H, patchSize: V.patchSize, imageSize: V.imageSize, projectorType: V.projectorType } : null),
      contextStats: (msgs) => {
        const maxCtx = M ? M.ctx : 0;
        const physicalSlots = kvS ? kvS.pos : 0;
        const logicalTokens = kvS ? (kvS.seen || kvS.pos) : 0;
        let promptTokens = physicalSlots;
        if (M && Array.isArray(msgs) && msgs.length) {
          try { promptTokens = formatChat(M, msgs, opt.formatPrompt).length; } catch (e) {}
        }
        const effectiveUsed = Math.max(physicalSlots, promptTokens);
        const pct = maxCtx > 0 ? Math.min(100, +((physicalSlots > 0 ? physicalSlots : effectiveUsed) * 100 / maxCtx).toFixed(1)) : 0;
        const ph = _photonStats();
        return {
          usedTokens: effectiveUsed,
          physicalSlots: physicalSlots,
          logicalTokens: logicalTokens,
          maxCtx: maxCtx,
          pct: pct,
          compressionRatio: ph.compressionRatio,
          photonActive: ph.active,
          compactions: ph.compactions
        };
      },
      compactContext: (copt) => {
        copt = copt || {};
        const keepRecent = Math.max(1, (copt.keepRecent | 0) || 4);
        const maxSummaryChars = Math.max(200, (copt.maxSummaryChars | 0) || 900);
        const beforeSlots = kvS ? kvS.pos : 0;
        let kvCompacted = false;
        if (kvS && kvS.photon) {
          const prevW = kvS.photon.localWindow;
          if (copt.aggressive && prevW > 16) kvS.photon.localWindow = Math.max(16, prevW >> 1);
          kvCompacted = kvCompactPhoton(kvS);
          kvS.photon.localWindow = prevW;
        }
        if (Array.isArray(copt.messages) && copt.messages.length > 0) {
          const msgs = copt.messages;
          const sysMsgs = [], convMsgs = [];
          for (let i = 0; i < msgs.length; i++) {
            const m = msgs[i];
            if (m && m.role === 'system') sysMsgs.push(m);
            else if (m) convMsgs.push(m);
          }
          const beforeTokens = M ? formatChat(M, msgs, opt.formatPrompt).length : msgs.reduce((a, m) => a + Math.ceil(String((m && m.content) || '').length / 3.5), 0);
          if (convMsgs.length <= keepRecent) {
            return { ok: true, mode: kvCompacted ? 'photon-kv' : 'noop', beforeTokens: beforeTokens, afterTokens: beforeTokens, savedTokens: 0, savingsPct: 0, beforeSlots: beforeSlots, afterSlots: kvS ? kvS.pos : 0, messages: msgs.slice() };
          }
          const older = convMsgs.slice(0, convMsgs.length - keepRecent);
          const recent = convMsgs.slice(convMsgs.length - keepRecent);
          const perMsgBudget = Math.max(48, Math.floor(maxSummaryChars / Math.max(1, older.length)));
          const lines = [];
          let usedChars = 0;
          for (let i = 0; i < older.length; i++) {
            const role = older[i].role === 'assistant' ? 'A' : 'U';
            const clean = String(older[i].content || '').replace(/\s+/g, ' ').trim();
            if (!clean) continue;
            const snippet = clean.length > perMsgBudget ? (clean.slice(0, perMsgBudget - 1) + '…') : clean;
            const line = role + ': ' + snippet;
            if (usedChars + line.length > maxSummaryChars) break;
            lines.push(line);
            usedChars += line.length + 1;
          }
          const summaryMsg = { role: 'system', content: '[Compacted: ' + older.length + ' msgs]\n' + lines.join('\n') };
          let outMsgs = sysMsgs.concat([summaryMsg], recent);
          let afterTokens = M ? formatChat(M, outMsgs, opt.formatPrompt).length : outMsgs.reduce((a, m) => a + Math.ceil(String((m && m.content) || '').length / 3.5), 0);
          if (afterTokens >= beforeTokens) {
            outMsgs = sysMsgs.concat(recent);
            afterTokens = M ? formatChat(M, outMsgs, opt.formatPrompt).length : outMsgs.reduce((a, m) => a + Math.ceil(String((m && m.content) || '').length / 3.5), 0);
          }
          if (kvS && kvS.M === M) { _resetSessionInPlace(kvS, kvS.steering); kvIds = []; }
          const saved = Math.max(0, beforeTokens - afterTokens);
          return {
            ok: true,
            mode: kvCompacted ? 'photon-kv+messages' : 'messages',
            beforeTokens: beforeTokens,
            afterTokens: afterTokens,
            savedTokens: saved,
            savingsPct: beforeTokens > 0 ? +((saved * 100) / beforeTokens).toFixed(1) : 0,
            beforeSlots: beforeSlots,
            afterSlots: kvS ? kvS.pos : 0,
            compactedCount: older.length,
            messages: outMsgs
          };
        }
        /* メッセージ未指定時は KV レベル圧縮のみ実行 */
        if (!kvCompacted && kvS && kvS.sink > 0 && kvS.pos > kvS.sink + 16) {
          const origPos = kvS.pos;
          kvS.pos = M.ctx;
          kvShiftSink(kvS);
          if (kvS.pos > origPos) kvS.pos = origPos;
          kvCompacted = kvS.pos < origPos;
        }
        const afterSlots = kvS ? kvS.pos : 0;
        const savedS = Math.max(0, beforeSlots - afterSlots);
        return {
          ok: true,
          mode: kvCompacted ? 'kv' : 'noop',
          beforeTokens: beforeSlots,
          afterTokens: afterSlots,
          savedTokens: savedS,
          savingsPct: beforeSlots > 0 ? +((savedS * 100) / beforeSlots).toFixed(1) : 0,
          beforeSlots: beforeSlots,
          afterSlots: afterSlots
        };
      },
      reset: () => { if (kvS && kvS.M === M) _resetSessionInPlace(kvS, null); else if (kvS) { zeroizeSession(kvS); kvS = null; } kvIds = []; },
      unload: () => { abortGen++; if (kvS) zeroizeSession(kvS); M = null; V = null; kvS = null; kvIds = []; if (_simd) _simd.reset(); if (gpu) { gpu.destroy(); gpu = null; } },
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
        if (_simd) _simd.reset();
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
        if (_simd) _simd.reset();
          const loadOpts = Object.assign({}, lopt, { gpu: gpu, lowMem: lopt.lowMem !== undefined ? lopt.lowMem : lowMem, isAborted: () => myLoadGen !== abortGen });
          const loaded = (parsed && parsed.streaming) ? await loadStream(parsed, loadOpts) : load(parsed, loadOpts);
          if (!loaded.ok) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
            return loaded;
          }
          if (myLoadGen !== abortGen) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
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
    const prepareSession = async (promptIds, isAborted, steering, images, onPrefillProgress, greedyArgmax) => {
      if (!M) return null;
      const hasImages = !!(V && Array.isArray(images) && images.length > 0);
      const hasRecurrent = !!M.inkling2 || (Array.isArray(M.blk) && M.blk.some((b) => b && (b.shortconv || b.mamba2 || b.deltanet || b.rwkv)));
      let lcp = 0, keepCompacted = false;
      if (!hasImages && !steering && kvS && !kvS.steering && kvIds.length > 0) {
        const compacted = kvS.pos !== kvS.seen;
        if (compacted) {
          /* PHOTON 圧縮 / Sink シフト済み KV は厳密プレフィックス延長時のみそのまま継続 (途中巻き戻しによるスロット破損を完全防止) */
          if (kvIds.length < promptIds.length) {
            let matchAll = true;
            for (let i = 0; i < kvIds.length; i++) if (kvIds[i] !== promptIds[i]) { matchAll = false; break; }
            if (matchAll) { lcp = kvIds.length; keepCompacted = true; }
          }
        } else if (promptIds.length < M.ctx) {
          const lim = Math.min(kvIds.length, promptIds.length - 1, kvS.pos);
          while (lcp < lim && kvIds[lcp] === promptIds[lcp]) lcp++;
          /* 再帰層 (ShortConv / Mamba-2 / DeltaNet / RWKV / Inkling2) は途中巻き戻しで内部状態がズレるため分岐時は必ず再計算 */
          if (hasRecurrent && lcp < kvS.pos) lcp = 0;
        }
      }
      let S = null, start = 0;
      if (lcp > 0) {
        S = kvS;
        if (!keepCompacted) S.pos = lcp;
        S.steering = steering || null;
        start = lcp;
      } else if (kvS && kvS.M === M && !kvS.photon === !opt.photonKv) {
        /* 同一モデルなら GPU 常駐重み・KV バッファを破棄せずインプレース再利用 (VRAM リーク & 6GB 再転送ゼロ) */
        _resetSessionInPlace(kvS, steering);
        S = kvS;
        if (!attentionSink && !opt.photonKv && promptIds.length >= M.ctx) promptIds = promptIds.slice(promptIds.length - M.ctx + 1);
      } else {
        if (kvS) zeroizeSession(kvS);
        S = session(M, { kvQuant: kvQuant, attentionSink: M.ctx >= 64 ? attentionSink : 0, steering: steering || null, photonKv: opt.photonKv || false });
        S._resOpts = _resOpts;
        if (!attentionSink && !opt.photonKv && promptIds.length >= M.ctx) promptIds = promptIds.slice(promptIds.length - M.ctx + 1);
      }
      if (hasImages) {
        for (let im = 0; im < images.length; im++) {
          const enc = gpu ? await encodeImageAsync(V, images[im], gpu, isAborted) : encodeImage(V, images[im]);
          if (enc && enc.ok && enc.embeddings) {
            for (let e = 0; e < enc.embeddings.length; e++) {
              if (isAborted && isAborted()) return { S: S, promptLen: S.pos, reused: 0, aborted: true };
              stepEmbed(S, enc.embeddings[e], false);
            }
          }
        }
      }
      const _pfCount = promptIds.length - start;
      const _pfT0 = _nowMs();
      let _pfUsedResidentBatch = false;
      if (gpu && !M._lazyLayers && !S.steering && !hasImages && _pfCount > 1 && S.pos + _pfCount <= M.ctx && typeof gpu.initResident === 'function' && typeof gpu.prefillResidentAsync === 'function') {
        if (S._gpuRes === undefined) { S._gpuRes = gpu.initResident(M, S._resOpts || _resOpts); S._gpuResPos = 0; }
        if (S._gpuRes && S.pos < S._gpuResPos) S._gpuResPos = S.pos;
        if (S._gpuRes && S.pos === S._gpuResPos) {
          try {
            const D = M.D, needX = _pfCount * D;
            if (!S._pfX || S._pfX.length < needX) S._pfX = new Float32Array(needX);
            const hasPle = M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE);
            const pleTot = hasPle ? M.L * M.pleDim : 0;
            let pleFlat = null;
            if (hasPle) {
              const needP = _pfCount * pleTot;
              if (!S._pfPle || S._pfPle.length < needP) S._pfPle = new Float32Array(needP);
              pleFlat = S._pfPle;
            }
            const embSc = (M.embScale && M.embScale !== 1) ? M.embScale : 1;
            for (let k = 0; k < _pfCount; k++) {
              const tid = promptIds[start + k];
              if (M.E && M.E._readRow) await M.E._readRow(tid, S.x);
              else rowOf(M.E, tid, S.x);
              const baseX = k * D;
              if (embSc !== 1) { for (let i = 0; i < D; i++) { S.x[i] *= embSc; S._pfX[baseX + i] = S.x[i]; } }
              else { for (let i = 0; i < D; i++) S._pfX[baseX + i] = S.x[i]; }
              if (hasPle) {
                const tv = S._pleTok || (S._pleTok = new Float64Array(pleTot));
                if (M.pleReadRow) await M.pleReadRow(tid, tv); else rowOf(M.pleE, tid, tv);
                const srcP = S._gpuRes.hasGpuPle ? tv : (() => { const pv = S.ple || (S.ple = new Float64Array(pleTot)); _finishPle(M, tv, S.x, pv); return pv; })();
                const baseP = k * pleTot;
                for (let i = 0; i < pleTot; i++) pleFlat[baseP + i] = srcP[i];
              }
            }
            const r = await gpu.prefillResidentAsync(S._gpuRes, S._pfX, S.pos, _pfCount, true, !!greedyArgmax, S.logits, pleFlat);
            if (r && r.ok) {
              S.pos += _pfCount;
              S.seen = (S.seen || 0) + _pfCount;
              S._gpuResPos = S.pos;
              S._gpuArgmax = (greedyArgmax && r.argmax >= 0) ? r.argmax : -1;
              _pfUsedResidentBatch = true;
            } else {
              S._gpuRes.destroy(); S._gpuRes = null;
            }
          } catch (e) {
            try { if (S._gpuRes) S._gpuRes.destroy(); } catch (_) {}
            S._gpuRes = null;
          }
        }
      }
      if (!_pfUsedResidentBatch) {
        if (M._lazyLayers && !M.hcCount && !M.q4Ple && _pfCount > 1 && S.pos + _pfCount <= M.ctx) {
          const ok = await prefillLazyBatch(S, promptIds, start, gpu, isAborted, onPrefillProgress);
          if (!ok || (isAborted && isAborted())) return { S: S, promptLen: S.pos, reused: lcp, aborted: true };
        } else {
          for (let i = start; i < promptIds.length; i++) {
            if (isAborted && isAborted()) return { S: S, promptLen: i, reused: lcp, aborted: true };
            if (typeof onPrefillProgress === 'function' && _pfCount > 1) {
              const done = i - start + 1;
              onPrefillProgress({ layer: done, totalLayers: _pfCount, pct: Math.round((done * 100) / _pfCount), tokens: _pfCount });
            }
            await stepAsync(S, promptIds[i], i === promptIds.length - 1, gpu, isAborted, i === promptIds.length - 1 && !!greedyArgmax);
          }
        }
      }
      prof.prefillTokens = _pfCount;
      prof.prefillMs = _nowMs() - _pfT0;
      prof.prefillBatched = _pfUsedResidentBatch;
      prof.decodeTokens = 0;
      prof.decodeMs = 0;
      prof.resident = !!S._gpuRes;
      prof.hasBatch4 = !!(S._gpuRes && S._gpuRes.hasBatch4);
      kvS = S; kvIds = hasImages ? [] : promptIds.slice();
      return { S: S, promptLen: S.pos, reused: lcp, aborted: false };
    };
    const mkStop = (req) => {
      const sp = M && M.tok && M.tok.sp ? M.tok.sp : {};
      const eos = sp.EOS !== undefined ? sp.EOS : 2;
      const stopIds = Array.isArray(req.stop_token_ids) ? req.stop_token_ids : [eos];
      const stopSet = new Set(stopIds);
      if (!Array.isArray(req.stop_token_ids)) {
        if (sp.IM_END !== undefined) stopSet.add(sp.IM_END);
        if (sp.EOT !== undefined) stopSet.add(sp.EOT);
        if (sp.EOT_ID !== undefined) stopSet.add(sp.EOT_ID);
        if (sp.G_TURN_END !== undefined) stopSet.add(sp.G_TURN_END);
        if (sp.TURN_END !== undefined) stopSet.add(sp.TURN_END);
        if (sp.INK_END !== undefined) stopSet.add(sp.INK_END);
        if (sp.INK_STOP !== undefined) stopSet.add(sp.INK_STOP);
        if (sp.EOM !== undefined) stopSet.add(sp.EOM);
        if (sp.EOT_TOK !== undefined) stopSet.add(sp.EOT_TOK);
        if (sp.HARM_RET !== undefined) stopSet.add(sp.HARM_RET);
      }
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
          let emittedLen = 0, fullClean = '', _decBaseText = '', _decBaseIdx = 0, pendingStepTok = -1;
          const _spGen = M && M.tok && M.tok.sp ? M.tok.sp : {};
          const _isHarm = _spGen.HARM_CH !== undefined && _spGen.HARM_MSG !== undefined && _spGen.HARM_START !== undefined;
          let _harmState = _isHarm ? 'header' : 'body', _harmCh = '', _harmInThink = false, _harmBodyFirst = true;
          const nextStep = async () => {
            if (isAborted()) { finishReason = 'abort'; return null; }
            if (jsonMode && prevText.length > 0 && isJsonPrefix(prevText).complete) { finishReason = 'stop'; return null; }
            if (outIds.length >= maxTok) { finishReason = 'length'; return null; }
            if (pendingStepTok >= 0) {
              if (S.pos >= M.ctx && !(S.sink > 0) && !S.photon) { finishReason = 'length'; return null; }
              const prevTok = pendingStepTok;
              pendingStepTok = -1;
              const _dT0 = _nowMs();
              const ok = await stepAsync(S, prevTok, true, gpu, isAborted, canGpuArgmax);
              prof.decodeTokens++;
              prof.decodeMs += _nowMs() - _dT0;
              prof.resident = !!S._gpuRes;
              if (ok) kvIds.push(prevTok);
              else { finishReason = 'length'; return null; }
            }
            const banMask = jsonMode ? buildJsonBan() : (req.ban || null);
            const tokId = (canGpuArgmax && S._gpuArgmax !== undefined && S._gpuArgmax >= 0)
              ? S._gpuArgmax
              : pick(S.logits, temp, topk, rng, banMask, { topP: topP, repPenalty: repPenalty, recentIds: outIds, repWindow: repWindow });
            S._gpuArgmax = -1;
            if (stopSet.has(tokId)) { finishReason = 'stop'; return null; }
            outIds.push(tokId);
            pendingStepTok = tokId;
            if (_isHarm) {
              if (tokId === _spGen.HARM_START || tokId === _spGen.HARM_END) {
                if (_harmInThink) { _decBaseText += '\n</think>\n\n'; _harmInThink = false; }
                _harmState = 'header';
                _decBaseIdx = outIds.length;
                fullClean = _decBaseText;
                prevText = _decBaseText;
              } else if (tokId === _spGen.HARM_CH) {
                _harmState = 'channel'; _harmCh = '';
                _decBaseIdx = outIds.length;
                return '';
              } else if (tokId === _spGen.HARM_MSG) {
                if (_harmCh.trim() === 'analysis') { _decBaseText += '<think>\n'; _harmInThink = true; }
                _harmState = 'body'; _harmBodyFirst = true;
                _decBaseIdx = outIds.length;
                fullClean = _decBaseText;
                prevText = _decBaseText;
              } else if (_harmState === 'channel') {
                _harmCh += M.tok.decode([tokId], true);
                _decBaseIdx = outIds.length;
                return '';
              } else if (_harmState === 'header') {
                _decBaseIdx = outIds.length;
                return '';
              } else {
                const tailStr = M.tok.decode(outIds.slice(_decBaseIdx), !_harmBodyFirst);
                const fullText = _decBaseText + tailStr;
                if (!tailStr.includes('\ufffd')) { _decBaseText = fullText; _decBaseIdx = outIds.length; _harmBodyFirst = false; }
                prevText = fullText;
                fullClean = fullText;
              }
            } else {
              /* O(1) インクリメンタルデコード (毎トークン全 outIds 再デコードによる O(N^2) 遅延を排除・2トークン目以降は SentencePiece 先頭空白を保持) */
              const tailStr = M.tok.decode(outIds.slice(_decBaseIdx), _decBaseIdx > 0);
              const fullText = _decBaseText + tailStr;
              if (!tailStr.includes('\ufffd')) { _decBaseText = fullText; _decBaseIdx = outIds.length; }
              prevText = fullText;
              fullClean = fullText;
            }
            let hitStop = false;
            for (const ss of stopStrs) {
              const idx = fullClean.indexOf(ss);
              if (idx >= 0) { fullClean = fullClean.slice(0, idx); finishReason = 'stop'; hitStop = true; }
            }
            if (!hitStop && jsonMode && isJsonPrefix(prevText).complete) finishReason = 'stop';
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
                  prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress, canGpuArgmax);
                  if (prep && prep.aborted) { finishReason = 'abort'; }
                  else {
                    S = prep.S;
                    while (!finishReason) {
                      const delta = await nextStep();
                      if (delta !== null && delta.length > 0) {
                        yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { content: delta }, finish_reason: null }] };
                      }
                      await _fastYield();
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
              prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress, canGpuArgmax);
              if (prep && prep.aborted) { finishReason = 'abort'; }
              else {
                S = prep.S;
                while (!finishReason) await nextStep();
              }
              let content = fullClean;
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


/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiI4OWE2ZDc5YTI0Y2FhNjQ5OGI3NmU3MDMzMjExMmIzYyIsImNvbnRlbnRfc2hhMjU2IjoiZjlkMmFiYWQxOTU0MTExOWEyYjVmYmU2YTMzYzBmZTJiYzk3MjM3NDMyNTc2OWZjN2RiZmM5YzhlZTk0NTU0NCIsImZpbGUiOiJzcmMvZW5naW5lLmpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiYTIwNmU2Y2YwMTkyMzg1YzcxYjIyMTc5MzZiN2E0NTE4ZTdmOTYxZTI0YTJjMzg3YzViZTMzODM5YjQ5NTk5YSIsInNpZ25hdHVyZSI6ImRhZmE5NWQ5ZTYzNzcwOWUwYjBiNDNhNmZhOWEzNzM2MjNmODhiOWQ1MzA4MTk1ZmVjM2EyZTMzOWU5NjkzMTJmY2I4OGVlYjNlOTMzNmVhZTBlM2FmNGY2YmMwMmM1NTQyZmJiZmJkMjBmY2Q1ODBhMDk3OWFjZjQ1N2JkNjA4In0 */
