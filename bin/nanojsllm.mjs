#!/usr/bin/env node
// NanoJSLLM CLI — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import NanoJSLLM from '../index.mjs';

const args = process.argv.slice(2);
const cmd = args[0] || 'help';

// termsafe: strip ANSI CSI/OSC escape sequences and dangerous control chars from untrusted model output
function termSafe(s) {
  return String(s || '')
    .replace(/\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)/g, '')
    .replace(/\x1b\[[0-9;?]*[ -/]*[@-~]/g, '')
    .replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '');
}

// atomicio: crash-safe temp file write + atomic rename
function writeAtomic(dst, u8) {
  const tmp = dst + '.tmp.' + process.pid + '.' + Date.now();
  try {
    fs.writeFileSync(tmp, u8);
    fs.renameSync(tmp, dst);
  } catch (e) {
    try { if (fs.existsSync(tmp)) fs.unlinkSync(tmp); } catch (_) {}
    throw e;
  }
}

// 2GB超・分割モデルでも全体を一括読込せずストリーミング解析・ロードするヘルパ (単一シャード指定時は同ディレクトリの全シャードを自動発見)
const CLI_SHARD_RE = /^(.*?)([-_])(\d{3,6})-of-(\d{3,6})\.(gguf|ppuf|safetensors|photon)$/i;
function resolveSiblingShardPaths(filePath) {
  const abs = path.resolve(filePath);
  const base = path.basename(abs);
  const m = CLI_SHARD_RE.exec(base);
  if (!m) return { ok: true, paths: [abs] };
  const pfx = m[1], sep = m[2], padLen = m[3].length, tot = parseInt(m[4], 10), ext = m[5];
  if (!(tot > 1)) return { ok: true, paths: [abs] };
  const dir = path.dirname(abs);
  const totStr = String(tot).padStart(padLen, '0');
  let dirEntries = null;
  const paths = new Array(tot);
  for (let k = 1; k <= tot; k++) {
    const idxStr = String(k).padStart(padLen, '0');
    const candName = `${pfx}${sep}${idxStr}-of-${totStr}.${ext}`;
    const candPath = path.join(dir, candName);
    if (fs.existsSync(candPath)) {
      paths[k - 1] = candPath;
    } else {
      if (!dirEntries) {
        try { dirEntries = fs.readdirSync(dir); } catch (_) { dirEntries = []; }
      }
      const lowCand = candName.toLowerCase();
      const hit = dirEntries.find((en) => en.toLowerCase() === lowCand);
      if (!hit) return { ok: false, why: `missing_shard:${k}/${tot}` };
      paths[k - 1] = path.join(dir, hit);
    }
  }
  return { ok: true, paths };
}

async function parseFileStreaming(filePath) {
  const list = Array.isArray(filePath) ? filePath.map((p) => path.resolve(p)) : (() => {
    const r = resolveSiblingShardPaths(filePath);
    return r.ok ? r : null;
  })();
  if (!list || (list.ok === false)) {
    return { parsed: { ok: false, why: (list && list.why) || 'missing_shard' }, close: () => {} };
  }
  const paths = Array.isArray(list) ? list : list.paths;
  const fds = [];
  const closeAll = () => {
    while (fds.length) {
      const fd = fds.pop();
      try { fs.closeSync(fd); } catch (_) {}
    }
  };
  try {
    const sources = [];
    let totalBytes = 0;
    for (let i = 0; i < paths.length; i++) {
      const p = paths[i];
      const st = fs.statSync(p);
      const fd = fs.openSync(p, 'r');
      fds.push(fd);
      totalBytes += st.size;
      sources.push({
        name: path.basename(p),
        byteLength: st.size,
        readSlice: async (off, len) => {
          const n = Math.max(0, Math.min(len, st.size - off));
          const buf = Buffer.allocUnsafe(n);
          const br = fs.readSync(fd, buf, 0, n, off);
          return new Uint8Array(buf.buffer, buf.byteOffset, br);
        }
      });
    }
    const parsed = sources.length > 1
      ? await NanoJSLLM.parseShardedStream(sources, { maxBytes: totalBytes + sources.length * 2097152 })
      : await NanoJSLLM.parseStream(sources[0], { maxBytes: totalBytes + 1024 });
    return { parsed, close: closeAll };
  } catch (e) {
    closeAll();
    return { parsed: { ok: false, why: 'io_error' }, close: () => {} };
  }
}

async function loadModelStreaming(eng, filePath, opts) {
  const { parsed, close } = await parseFileStreaming(filePath);
  if (!parsed.ok) { close(); return parsed; }
  const res = await eng.load(parsed, opts);
  if (!res || !res.ok) { close(); return res; }
  /* 遅延読み込み層・埋め込みストリーミングのため fd は推論完了/終了時まで保持 */
  res.close = close;
  process.once('exit', close);
  return res;
}

function usage() {
  console.log([
    'NanoJSLLM CLI (kk9287lo (Phoenix_APT))',
    '',
    'Usage:',
    '  nanojsllm probe                                   Show RAM/GPU/edge profile and auto limits',
    '  nanojsllm inspect <model>                         Inspect .gguf / .safetensors metadata & tensors',
    '  nanojsllm chat <model> <prompt> [--max N] [--temp T]  Run local inference',
    '  nanojsllm convert <in> <out>                      Convert .gguf <-> .safetensors (1-pass)',
    '  nanojsllm quantize <in> <out> <Q4_0|Q8_0|F16|BF16|F32> Re-quantize 2D weights (1-pass)',
    '  nanojsllm serve <model> [--host 127.0.0.1] [--port 11435] [--kv f32|f16|q8] [--token <key>] [--cors-origin <url>] [--allowed-hosts <h1,h2>] [--rpm 120]  Hardened OpenAI-compatible HTTP server',
    '  nanojsllm pack <model> <out.html> [--title "My AI"] [--password <pass>]     Pack engine + model into 1 standalone HTML'
  ].join('\n'));
}

async function main() {
  if (cmd === 'help' || cmd === '--help' || cmd === '-h') { usage(); return; }

  if (cmd === 'probe') {
    const res = await NanoJSLLM.probe();
    console.log(JSON.stringify({ profile: NanoJSLLM.edgeProfile(res.hw), hw: res.hw, limits: res.limits }, null, 2));
    return;
  }

  if (cmd === 'inspect') {
    const file = args[1];
    if (!file) { usage(); process.exit(1); }
    const { parsed: p, close } = await parseFileStreaming(file);
    close();
    if (!p.ok) { console.error('Parse error:', p.why); process.exit(1); }
    const meta = {};
    for (const k of Object.keys(p.meta)) {
      const v = p.meta[k];
      meta[termSafe(k)] = (Array.isArray(v) || ArrayBuffer.isView(v))
        ? `[${v.length} items]`
        : (typeof v === 'string' ? termSafe(v) : v);
    }
    console.log(JSON.stringify({ kind: p.kind, bytes: p.bytes, tensors: p.tensors.length, runnable: p.run, meta }, null, 2));
    return;
  }

  if (cmd === 'chat') {
    const file = args[1], prompt = args[2];
    if (!file || !prompt) { usage(); process.exit(1); }
    let max = 64, temp = 0;
    for (let i = 3; i < args.length; i++) {
      if (args[i] === '--max' && args[i + 1]) max = Math.max(1, Math.floor(Number(args[++i]) || 64));
      else if (args[i] === '--temp' && args[i + 1]) temp = Math.max(0, Number(args[++i]) || 0);
    }
    const eng = NanoJSLLM.createEngine();
    const lr = await loadModelStreaming(eng, file);
    if (!lr.ok) { console.error('Load error:', lr.why); process.exit(1); }
    const stream = eng.chat.completions.create({
      messages: [{ role: 'user', content: prompt }],
      stream: true,
      max_tokens: max,
      temperature: temp
    });
    for await (const ch of stream) {
      const d = ch.choices[0].delta.content || '';
      if (d) process.stdout.write(termSafe(d));
    }
    process.stdout.write('\n');
    return;
  }

  if (cmd === 'convert' || cmd === 'quantize') {
    const src = args[1], dst = args[2], dtype = args[3];
    if (!src || !dst || (cmd === 'quantize' && !dtype)) { usage(); process.exit(1); }
    const ed = NanoJSLLM.openEditor(fs.readFileSync(src));
    if (!ed.ok) { console.error('Open error:', ed.why); process.exit(1); }
    if (cmd === 'quantize') {
      const rq = ed.requantize(dtype, { only2D: true });
      if (!rq.ok) { console.error('Quantize error:', rq.why); process.exit(1); }
      console.log(`Re-quantized ${rq.changed} tensors to ${dtype}`);
    }
    const exp = dst.toLowerCase().endsWith('.safetensors') ? ed.exportSafetensors() : ed.exportGGUF();
    if (!exp.ok) { console.error('Export error:', exp.why); process.exit(1); }
    writeAtomic(dst, exp.u8);
    console.log(`Wrote ${dst} (${exp.bytes} bytes in ${exp.ms.toFixed(1)} ms, CRC32 0x${exp.crc32.toString(16).padStart(8, '0')})`);
    return;
  }

  if (cmd === 'serve') {
    const file = args[1];
    if (!file) { usage(); process.exit(1); }
    let host = '127.0.0.1', port = 11435, kvQuant = 'f32', apiToken = process.env.NANOJSLLM_API_KEY || '', rpm = 120;
    const corsOrigins = new Set();
    const allowedHosts = new Set(['127.0.0.1', 'localhost', '[::1]', '::1']);
    for (let i = 2; i < args.length; i++) {
      if (args[i] === '--host' && args[i + 1]) host = args[++i];
      else if (args[i] === '--port' && args[i + 1]) port = Math.max(0, Math.min(65535, Math.floor(Number(args[++i]) || 11435)));
      else if (args[i] === '--kv' && args[i + 1]) kvQuant = args[++i];
      else if (args[i] === '--token' && args[i + 1]) apiToken = args[++i];
      else if (args[i] === '--rpm' && args[i + 1]) rpm = Math.max(1, Math.min(10000, Math.floor(Number(args[++i]) || 120)));
      else if (args[i] === '--cors-origin' && args[i + 1]) { for (const o of args[++i].split(',')) if (o.trim()) corsOrigins.add(o.trim()); }
      else if (args[i] === '--allowed-hosts' && args[i + 1]) { for (const h of args[++i].split(',')) if (h.trim()) allowedHosts.add(h.trim().toLowerCase()); }
    }
    const isLoopbackBind = host === '127.0.0.1' || host === 'localhost' || host === '::1';
    if (!isLoopbackBind) allowedHosts.add(host.toLowerCase());
    const expectedTokenHash = apiToken ? crypto.createHash('sha256').update(apiToken).digest() : null;
    const eng = NanoJSLLM.createEngine({ kvQuant });
    const lr = await loadModelStreaming(eng, file);
    if (!lr.ok) { console.error('Load error:', lr.why); process.exit(1); }
    const modelId = lr.info.name || 'nanojsllm';

    // FalcoNet-grade bounded per-IP auth brute-force cooldown + rate limiter (O(1) Map LRU, max 4096 entries)
    const MAX_TRACK = 4096;
    const authFailMap = new Map(); // ip -> { fails, lockUntil }
    const rateMap = new Map();     // ip -> { count, resetAt }
    const touchCap = (map, k, v) => {
      if (map.has(k)) map.delete(k);
      else if (map.size >= MAX_TRACK) map.delete(map.keys().next().value);
      map.set(k, v);
    };
    const clientIp = (req) => String((req.socket && req.socket.remoteAddress) || 'unknown');
    const hostAllowed = (rawHost) => {
      if (!rawHost || typeof rawHost !== 'string') return false;
      let h = rawHost.trim().toLowerCase();
      if (h.startsWith('[')) { const rb = h.indexOf(']'); if (rb > 0) h = h.slice(0, rb + 1); }
      else { const col = h.indexOf(':'); if (col > 0) h = h.slice(0, col); }
      h = h.replace(/\.+$/, '');
      return allowedHosts.has(h);
    };
    const secHeaders = (origin) => {
      const h = {
        'X-Content-Type-Options': 'nosniff',
        'X-Frame-Options': 'DENY',
        'Referrer-Policy': 'no-referrer',
        'Cross-Origin-Resource-Policy': 'same-origin',
        'Content-Security-Policy': "default-src 'none'"
      };
      if (origin && corsOrigins.has(origin)) {
        h['Access-Control-Allow-Origin'] = origin;
        h['Vary'] = 'Origin';
        h['Access-Control-Allow-Headers'] = 'Content-Type, Authorization';
        h['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS';
      }
      return h;
    };
    const sendJson = (res, code, obj, origin) => {
      const body = JSON.stringify(obj);
      res.writeHead(code, Object.assign({ 'Content-Type': 'application/json; charset=utf-8' }, secHeaders(origin)));
      res.end(body);
    };
    const hasUnsafeJson = (val, depth = 0) => {
      if (depth > 64) return true;
      if (!val || typeof val !== 'object') return false;
      if (Array.isArray(val)) { for (let i = 0; i < val.length; i++) if (hasUnsafeJson(val[i], depth + 1)) return true; return false; }
      for (const k of Object.keys(val)) {
        if (k === '__proto__' || k === 'constructor' || k === 'prototype') return true;
        if (hasUnsafeJson(val[k], depth + 1)) return true;
      }
      return false;
    };
    const readJson = (req, maxBytes = 1048576) => new Promise((resolve, reject) => {
      let total = 0; const chunks = [];
      req.on('data', (c) => { total += c.length; if (total > maxBytes) { reject(new Error('Body too large')); req.destroy(); return; } chunks.push(c); });
      req.on('end', () => {
        try {
          const parsed = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
          if (hasUnsafeJson(parsed, 0)) { reject(new Error('Unsafe or overly deep JSON')); return; }
          resolve(parsed);
        } catch (e) { reject(new Error('Invalid JSON')); }
      });
      req.on('error', reject);
    });
    const server = http.createServer(async (req, res) => {
      const origin = typeof req.headers.origin === 'string' ? req.headers.origin.trim() : '';
      // 1. DNS rebinding protection: reject unexpected Host headers on loopback
      if (isLoopbackBind && !hostAllowed(req.headers.host)) {
        sendJson(res, 403, { error: { message: 'Forbidden host (DNS rebinding protection)' } }, '');
        return;
      }
      // 2. Strict Origin / CSRF protection for cross-site browser requests
      if (origin && !corsOrigins.has(origin)) {
        sendJson(res, 403, { error: { message: 'Cross-origin request denied (pass --cors-origin to allow)' } }, '');
        return;
      }
      if (req.method === 'OPTIONS') {
        res.writeHead(204, secHeaders(origin));
        res.end();
        return;
      }
      const ip = clientIp(req);
      const nowMs = Date.now();
      // 3. Per-IP rate limiting
      let rl = rateMap.get(ip);
      if (!rl || nowMs >= rl.resetAt) rl = { count: 0, resetAt: nowMs + 60000 };
      rl.count++;
      touchCap(rateMap, ip, rl);
      if (rl.count > rpm) {
        sendJson(res, 429, { error: { message: 'Rate limit exceeded' } }, origin);
        return;
      }
      const urlPath = (req.url || '/').split('?')[0];
      if (req.method === 'GET' && urlPath === '/health') { sendJson(res, 200, { ok: true, model: modelId, backend: eng.backend(), kvQuant }, origin); return; }
      // 4. Constant-time Bearer authentication + per-IP brute-force cooldown
      if (expectedTokenHash) {
        const af = authFailMap.get(ip);
        if (af && af.lockUntil > nowMs) {
          sendJson(res, 429, { error: { message: 'Too many authentication failures; retry later' } }, origin);
          return;
        }
        const authHdr = typeof req.headers.authorization === 'string' ? req.headers.authorization.trim() : '';
        const presented = authHdr.toLowerCase().startsWith('bearer ') ? authHdr.slice(7).trim() : '';
        const presentedHash = crypto.createHash('sha256').update(presented).digest();
        const valid = presented.length > 0 && crypto.timingSafeEqual(presentedHash, expectedTokenHash);
        if (!valid) {
          const fails = (af ? af.fails : 0) + 1;
          touchCap(authFailMap, ip, { fails, lockUntil: fails >= 5 ? nowMs + 30000 : 0 });
          sendJson(res, 401, { error: { message: 'Unauthorized' } }, origin);
          return;
        }
        if (af) authFailMap.delete(ip);
      }
      if (req.method === 'GET' && urlPath === '/v1/models') { sendJson(res, 200, { object: 'list', data: [{ id: modelId, object: 'model', owned_by: 'nanojsllm' }] }, origin); return; }
      if (req.method === 'POST' && urlPath === '/v1/embeddings') {
        try { const body = await readJson(req); sendJson(res, 200, await eng.embeddings.create(body), origin); }
        catch (e) { sendJson(res, 400, { error: { message: e.message || 'Bad request' } }, origin); }
        return;
      }
      if (req.method === 'POST' && urlPath === '/v1/chat/completions') {
        try {
          const body = await readJson(req);
          if (body.stream) {
            res.writeHead(200, Object.assign({ 'Content-Type': 'text/event-stream; charset=utf-8', 'Cache-Control': 'no-cache', 'Connection': 'keep-alive' }, secHeaders(origin)));
            const ac = new AbortController();
            req.on('close', () => ac.abort());
            const stream = eng.chat.completions.create(Object.assign({}, body, { stream: true, signal: ac.signal }));
            for await (const chunk of stream) {
              res.write('data: ' + JSON.stringify(chunk) + '\n\n');
            }
            res.write('data: [DONE]\n\n');
            res.end();
          } else {
            const out = await eng.chat.completions.create(Object.assign({}, body, { stream: false }));
            sendJson(res, 200, out, origin);
          }
        } catch (e) { sendJson(res, 400, { error: { message: e.message || 'Bad request' } }, origin); }
        return;
      }
      sendJson(res, 404, { error: { message: 'Not found' } }, origin);
    });
    const shutdown = () => { eng.unload(); server.close(() => process.exit(0)); };
    process.on('SIGINT', shutdown);
    process.on('SIGTERM', shutdown);
    server.listen(port, host, () => {
      const addr = server.address();
      console.log(`NanoJSLLM OpenAI-compatible server listening on http://${host}:${addr.port} (model: ${termSafe(modelId)}, kv: ${kvQuant}, auth: ${expectedTokenHash ? 'bearer' : 'none'}, rpm: ${rpm})`);
    });
    return;
  }

  if (cmd === 'pack') {
    const modelPath = args[1], outPath = args[2];
    if (!modelPath || !outPath) { usage(); process.exit(1); }
    let title = path.basename(modelPath).replace(/\.(gguf|safetensors)$/i, '') + ' — NanoJSLLM Offline';
    let password = '';
    for (let i = 3; i < args.length; i++) {
      if (args[i] === '--title' && args[i + 1]) title = args[++i];
      else if (args[i] === '--password' && args[i + 1]) password = args[++i];
    }
    const here = path.dirname(fileURLToPath(import.meta.url));
    const runtimeJs = fs.readFileSync(path.join(here, '..', 'nanojsllm.js'), 'utf8').replace(/<\/script/gi, '<\\/script');
    let modelU8 = new Uint8Array(fs.readFileSync(modelPath));
    let encrypted = false;
    if (password) {
      const enc = await NanoJSLLM.encryptModel(modelU8, password);
      if (!enc.ok) { console.error('Encrypt error:', enc.why); process.exit(1); }
      modelU8 = enc.u8;
      encrypted = true;
    }
    const b64 = Buffer.from(modelU8).toString('base64');
    const escHtml = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
    const html = `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; worker-src blob: data:; style-src 'unsafe-inline'; connect-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none';">
<title>${escHtml(title)}</title>
<style>
  :root{color-scheme:dark;--bg:#0b0f17;--card:#131a26;--fg:#e6edf7;--muted:#8b9bb4;--ac:#4da3ff;--bd:#233044}
  *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.6 system-ui,-apple-system,sans-serif;display:flex;flex-direction:column;height:100vh}
  header{padding:12px 16px;border-bottom:1px solid var(--bd);display:flex;justify-content:space-between;align-items:center;background:var(--card)}
  header h1{margin:0;font-size:15px;font-weight:600}#st{font-size:12px;color:var(--muted)}
  #log{flex:1;overflow:auto;contain:content;overflow-anchor:none;padding:20px 24px;display:flex;flex-direction:column;gap:12px}
  .msg{max-width:1040px;padding:12px 16px;border-radius:10px;white-space:pre-wrap;word-break:break-word;content-visibility:auto;contain-intrinsic-size:0 48px}
  .u{align-self:flex-end;background:#1e3a5f}.a{align-self:flex-start;background:var(--card);border:1px solid var(--bd)}
  form{display:flex;gap:8px;padding:12px 16px;border-top:1px solid var(--bd);background:var(--card)}
  input{flex:1;background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:8px;padding:10px 12px;font:inherit}
  button{background:var(--ac);color:#04111f;border:0;border-radius:8px;padding:10px 16px;font:600 14px system-ui;cursor:pointer}
  button.sec{background:transparent;color:var(--muted);border:1px solid var(--bd)}
  button:disabled{opacity:.5;cursor:not-allowed}
</style>
</head>
<body>
<header><h1>${escHtml(title)}</h1><span style="display:flex;gap:8px;align-items:center;"><select id="wsel" style="background:var(--bg);color:var(--fg);border:1px solid var(--bd);border-radius:6px;padding:3px 6px;font-size:12px;"><option value="760px">幅: 760px</option><option value="1040px" selected>幅: 1040px</option><option value="100%">幅: 全幅</option></select><button id="clr" type="button" class="sec" style="padding:4px 10px;font-size:12px;" disabled>Clear</button><span id="st">Loading bundled model...</span></span></header>
<div id="log"></div>
<form id="f"><input id="q" placeholder="Type a message (100% offline)..." autocomplete="off" disabled><button id="go" disabled>Send</button></form>
<script>${runtimeJs}</script>
<script>
(async () => {
  const ENCRYPTED = ${encrypted ? 'true' : 'false'};
  const MODEL_B64 = "${b64}";
  const LIVE_DOM_CAP = 60;
  const st = document.getElementById('st'), log = document.getElementById('log'), q = document.getElementById('q'), go = document.getElementById('go'), wsel = document.getElementById('wsel'), clr = document.getElementById('clr');
  let userScrolledUp = false;
  log.addEventListener('scroll', () => { userScrolledUp = (log.scrollHeight - log.scrollTop - log.clientHeight) > 48; }, { passive: true });
  const scrollAuto = (force) => { if (force) userScrolledUp = false; if (force || !userScrolledUp) log.scrollTop = log.scrollHeight; };
  if (wsel) wsel.addEventListener('change', () => { document.querySelectorAll('.msg').forEach(el => { el.style.maxWidth = wsel.value; }); });
  const add = (cls, txt) => {
    const d = document.createElement('div'); d.className = 'msg ' + cls; if (wsel) d.style.maxWidth = wsel.value;
    const tn = document.createTextNode(txt || ''); d.appendChild(tn); d._tn = tn;
    log.appendChild(d);
    while (log.children.length > LIVE_DOM_CAP) log.removeChild(log.firstChild);
    scrollAuto(cls === 'u');
    return d;
  };
  const bin = atob(MODEL_B64); const u8 = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
  const eng = NanoJSLLM.createEngine({ attentionSink: 4 });
  let lr;
  if (ENCRYPTED) {
    const pass = prompt('Enter passphrase to unlock encrypted model:');
    lr = await eng.loadEncrypted(u8, pass || '');
  } else {
    lr = await eng.load(u8);
  }
  if (!lr || !lr.ok) { st.textContent = 'Load failed: ' + (lr && lr.why || 'error'); return; }
  const readyLabel = 'Ready (' + lr.backend + ', ' + lr.info.L + 'L/' + lr.info.D + 'D, 100% offline)';
  st.textContent = readyLabel;
  q.disabled = false; go.disabled = false; if (clr) clr.disabled = false; q.focus();
  let hist = [], turns = 0;
  if (clr) clr.addEventListener('click', () => { hist = []; turns = 0; log.textContent = ''; eng.reset(); if (eng.trimMemory) eng.trimMemory({ aggressive: true }); st.textContent = readyLabel; });
  document.getElementById('f').addEventListener('submit', async (ev) => {
    ev.preventDefault();
    const text = q.value.trim(); if (!text) return;
    q.value = ''; q.disabled = true; go.disabled = true;
    add('u', text); hist.push({ role: 'user', content: text });
    if (eng.contextStats && eng.compactContext) {
      const cs = eng.contextStats(hist);
      if (cs.maxCtx > 0 && cs.pct >= 80) {
        const cr = eng.compactContext({ messages: hist, keepRecent: 4, maxSummaryChars: 700 });
        if (cr && cr.ok && cr.savedTokens > 0) hist = cr.messages;
      }
    }
    const outEl = add('a', '');
    let ans = '', pending = '', raf = false, snap = null, doneGen = false;
    const flush = () => {
      raf = false;
      if (pending) { outEl._tn.appendData(pending); pending = ''; scrollAuto(false); }
      if (!doneGen && snap && snap.tokens > 0) {
        st.textContent = snap.tokens + '/' + snap.maxTokens + ' tok (' + snap.pct + '%) · ' + snap.tps.toFixed(1) + ' tok/s · ETA ' + snap.etaSec.toFixed(1) + 's';
      }
    };
    const sched = () => { if (!raf) { raf = true; if (typeof requestAnimationFrame === 'function') requestAnimationFrame(flush); else flush(); } };
    let hadErr = false;
    try {
      const stream = eng.chat.completions.create({
        messages: hist,
        stream: true,
        max_tokens: 128,
        temperature: 0.7,
        onDecodeProgress: (dp) => {
          snap = { tokens: dp.tokens, maxTokens: dp.maxTokens, pct: dp.pct, tps: dp.tps, etaSec: dp.etaSec };
          sched();
        }
      });
      for await (const ch of stream) {
        const d = ch.choices[0].delta.content || '';
        if (d) {
          ans += d; pending += d;
          sched();
        }
      }
      doneGen = true;
      flush();
    } catch (err) {
      hadErr = true;
      doneGen = true;
      const emsg = (err && err.message) ? err.message : String(err || 'error');
      outEl._tn.appendData('[Error: ' + emsg + ']');
      st.textContent = 'Error: ' + emsg;
      if (!ans && hist.length && hist[hist.length - 1].role === 'user') hist.pop();
    } finally {
      q.disabled = false; go.disabled = false; q.focus();
    }
    if (hadErr) return;
    st.textContent = snap && snap.tokens > 0 ? ('Done (' + snap.tokens + ' tok · ' + snap.tps.toFixed(1) + ' tok/s)') : readyLabel;
    hist.push({ role: 'assistant', content: ans });
    turns++;
    if (eng.trimMemory && (turns % 10 === 0)) eng.trimMemory({ aggressive: false });
  });
})();
</script>
</body>
</html>`;
    writeAtomic(outPath, Buffer.from(html, 'utf8'));
    console.log(`Packed standalone offline HTML: ${outPath} (${Buffer.byteLength(html, 'utf8')} bytes, encrypted=${encrypted})`);
    return;
  }

  usage();
  process.exit(1);
}

main().catch((err) => { console.error(err && err.message ? err.message : err); process.exit(1); });

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJiMGVmNWVlMWVmMWE1ZDEyOGRlYmRjZmJlOTlhOWNkMiIsImNvbnRlbnRfc2hhMjU2IjoiZTQyNzcxZTljNDFiNDc1NTM1Y2RmZDQyOGE5M2QwMDIzYzliYTdhYzdlNjBkMDJiMWZhNDZlNGUwZmI1NGZhMSIsImZpbGUiOiJiaW4vbmFub2pzbGxtLm1qcyIsImZvcm1hdCI6Im5hbm9qc2xsbS1wcm92ZW5hbmNlLXYxIiwicHVibGljX2tleSI6ImUyMWZjNTgyN2YwOTQ0YzI0M2M5OGM4MDc1MzZiOWE4MzM5ZDI3ZGVmNTIwNDE5Y2Y5MmRkZGRlNTljMzU3YmMiLCJzaWduYXR1cmUiOiJlZGMzNDc5NGQ3M2Y1NDRiZmM4ODg1MmNjYmE4Yjk4NmQyOThiZjcyNjhlYjU2ZDlhOGQwOWRjZDlhNDNjNjYxZDNlNDRlMmI4N2QzNTU2ZGNjNzMyOGZiZTc2ZjgzOWFkZjVkZDk3YTExMDk3N2E4YTA1NWMwMDE0OWM0MTgwNyJ9 */
