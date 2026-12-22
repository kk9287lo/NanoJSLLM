#!/usr/bin/env node
// NanoJSLLM Zero-Chrome Headless Dedicated Engine Daemon (NDJSON over stdio)
// Spawned directly by nanojsllm-shell.exe — zero Chrome, zero Edge, zero HTTP overhead,
// full HTML parity (Chat, Params, KV/Photon, Vision/DFlash, Offline RAG, Code/Agent Workspace,
// Model Editor + Merge + DoRA/LoRA, Multi-Model Mesh + Council) and instant hot-reload.

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import readline from 'node:readline';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

// Redirect accidental console.log away from NDJSON stdout
console.log = (...a) => {
  try { process.stderr.write(a.map(String).join(' ') + '\n'); } catch (_) {}
};

const __dirname = path.dirname(fileURLToPath(import.meta.url));
let runtimeDir = path.resolve(__dirname, '..');
let cacheDir = path.join(runtimeDir, '.nano-shell', 'ssd-cache');

const argv = process.argv.slice(2);
for (let i = 0; i < argv.length; i++) {
  if (argv[i] === '--runtime-dir' && argv[i + 1]) runtimeDir = path.resolve(argv[++i]);
  else if (argv[i] === '--cache-dir' && argv[i + 1]) cacheDir = path.resolve(argv[++i]);
}

function emit(obj) {
  try {
    process.stdout.write(JSON.stringify(obj) + '\n');
  } catch (_) {}
}

const require = createRequire(import.meta.url);
const bundlePath = path.join(runtimeDir, 'nanojsllm.js');
let NanoJSLLM = null;
try {
  NanoJSLLM = require(bundlePath);
} catch (err) {
  emit({ ev: 'fatal', message: 'Failed to load nanojsllm.js: ' + (err && err.message ? err.message : String(err)) });
  process.exit(1);
}

let pkgVersion = 'unknown';
try {
  const pkg = JSON.parse(fs.readFileSync(path.join(runtimeDir, 'package.json'), 'utf8'));
  if (pkg && pkg.version) pkgVersion = String(pkg.version);
} catch (_) {}

const SHARD_RE = /^(.*?)([-_])(\d{3,6})-of-(\d{3,6})\.(gguf|ppuf|safetensors|photon)$/i;
function resolveSiblingShardPaths(filePath) {
  const abs = path.resolve(filePath);
  const base = path.basename(abs);
  const m = SHARD_RE.exec(base);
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
  const r = resolveSiblingShardPaths(filePath);
  if (!r || !r.ok) {
    return { parsed: { ok: false, why: (r && r.why) || 'missing_shard' }, close: () => {}, totalBytes: 0 };
  }
  const paths = r.paths;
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
        readSlice: (off, len) => new Promise((resolve, reject) => {
          const n = Math.max(0, Math.min(len, st.size - off));
          if (n <= 0) { resolve(new Uint8Array(0)); return; }
          const buf = Buffer.allocUnsafe(n);
          let got = 0;
          const step = () => {
            fs.read(fd, buf, got, n - got, off + got, (err, br) => {
              if (err) { reject(err); return; }
              if (br <= 0) { resolve(new Uint8Array(buf.buffer, buf.byteOffset, got)); return; }
              got += br;
              if (got >= n) resolve(new Uint8Array(buf.buffer, buf.byteOffset, got));
              else step();
            });
          };
          step();
        }),
      });
    }
    const parsed = sources.length > 1
      ? await NanoJSLLM.parseShardedStream(sources, { maxBytes: totalBytes + sources.length * 2097152 })
      : await NanoJSLLM.parseStream(sources[0], { maxBytes: totalBytes + 1024 });
    return { parsed, close: closeAll, totalBytes };
  } catch (e) {
    closeAll();
    return { parsed: { ok: false, why: 'io_error:' + (e && e.message ? e.message : String(e)) }, close: () => {}, totalBytes: 0 };
  }
}

// ============================================================================
// Primary Engine State + Offline RAG + Code Workspace + Model Editor + Multi/Council
// ============================================================================
let eng = null;
let closeCurrentFds = () => {};
let currentPath = '';
let currentRouting = 'exact';
let currentKvQuant = 'f32';
let currentPhotonKv = false;
let currentLowMem = false;
let visionLoaded = '';
let draftLoaded = '';
let busy = false;
let aborted = false;
let activeAbortCtrl = null;

// Offline RAG
let rag = NanoJSLLM.createOfflineRAG({ chunkSize: 480, chunkOverlap: 64 });
const ragDocIds = new Set();

function isInsideWorkspace(root, abs) {
  if (!root || !abs) return false;
  const rel = path.relative(root, abs);
  if (!rel || rel === '..' || rel.startsWith('..' + path.sep) || path.isAbsolute(rel)) return false;
  try {
    const realRoot = fs.realpathSync(root);
    // Walk every path component under root with lstatSync: reject ANY symlink (including dangling symlinks!)
    const parts = rel.split(path.sep).filter(Boolean);
    let walk = realRoot;
    for (let i = 0; i < parts.length; i++) {
      walk = path.join(walk, parts[i]);
      let lst = null;
      try { lst = fs.lstatSync(walk); } catch (_) { lst = null; }
      if (lst) {
        if (lst.isSymbolicLink()) return false;
      } else {
        break; // remaining components don't exist yet on disk
      }
    }
    let cur = abs;
    while (!fs.existsSync(cur)) {
      const parent = path.dirname(cur);
      if (parent === cur) break;
      cur = parent;
    }
    if (fs.existsSync(cur)) {
      const realCur = fs.realpathSync(cur);
      const r2 = path.relative(realRoot, realCur);
      if (r2 === '..' || r2.startsWith('..' + path.sep) || path.isAbsolute(r2)) return false;
    }
  } catch (_) {
    return false;
  }
  return true;
}

function writeFileAtomicSync(abs, content) {
  fs.mkdirSync(path.dirname(abs), { recursive: true });
  const tmp = abs + `.tmp.${process.pid}.${Date.now().toString(36)}`;
  try {
    fs.writeFileSync(tmp, content, 'utf8');
    fs.renameSync(tmp, abs);
  } catch (err) {
    try { if (fs.existsSync(tmp)) fs.unlinkSync(tmp); } catch (_) {}
    throw err;
  }
}

async function flushWorkspaceDiffsToDisk(listing) {
  if (!wsRootDir) return { written: 0, errors: [] };
  let written = 0;
  const errors = [];
  for (const line of listing) {
    const rel = line.split('\t')[0];
    if (!rel) continue;
    const r = await ws.readFile(rel);
    const body = r && r.ok ? (r.content ?? r.text) : null;
    if (typeof body !== 'string') continue;
    const abs = path.resolve(wsRootDir, rel);
    if (!isInsideWorkspace(wsRootDir, abs)) {
      errors.push(`Blocked path outside workspace: ${rel}`);
      continue;
    }
    try {
      let existing = null;
      if (fs.existsSync(abs)) {
        try { existing = fs.readFileSync(abs, 'utf8'); } catch (_) { existing = null; }
      }
      if (existing === body) continue; // skip untouched files!
      writeFileAtomicSync(abs, body);
      written++;
    } catch (err) {
      errors.push(`${rel}: ${err && err.message ? err.message : String(err)}`);
    }
  }
  if (written > 0) wsUndoDisk.length = 0; // batch agent writes invalidate single-file disk undo stack
  return { written, errors };
}

function readFileZeroCopyU8(filePath) {
  const b = fs.readFileSync(filePath);
  return new Uint8Array(b.buffer, b.byteOffset, b.byteLength);
}

// Code / Autonomous Workspace
let ws = NanoJSLLM.createWorkspace({ name: 'workspace' });
let wsRootDir = '';
const wsUndoDisk = [];

// Model Editor
let ed = null;
let edPath = '';
let edStreamClose = null;
let edImatrix = null;

// Multi-Model & Council
let mesh = NanoJSLLM.createMesh();
let council = NanoJSLLM.createModelCouncil({ layout: 'roundtable' });
const multiSlots = []; // { id, kind, name, eng, close, detail }

function buildEngineOptions(msg) {
  const routing = String((msg && msg.routing) || 'exact').trim();
  const kvQuant = String((msg && msg.kvQuant) || 'f32').trim();
  const photonKv = Boolean(msg && msg.photonKv);
  const lowMem = Boolean(msg && msg.lowMem);
  const opts = {
    gpu: false,
    kvQuant: ['f32', 'f16', 'q8', 'k8v4'].includes(kvQuant) ? kvQuant : 'f32',
    photonKv: photonKv ? true : false,
    lowMem,
    attentionSink: 4,
    autoBoundaryCache: true,
    autoWarmUp: true,
    ssdCache: { dir: cacheDir, backend: 'node-fs' },
  };
  if (routing === 'det' || routing === 'deterministic') {
    opts.deterministic = true;
  } else if (routing === 'cold-safe') {
    opts.moeTailSkip = 'cold-safe';
  } else if (routing === 'prior') {
    opts.moeTailSkip = 'cold-safe';
    opts.routePrior = true;
  }
  return opts;
}

function unloadCurrent() {
  if (eng) {
    try { eng.abort(); } catch (_) {}
    try { eng.unload(); } catch (_) {}
    eng = null;
  }
  try { closeCurrentFds(); } catch (_) {}
  closeCurrentFds = () => {};
  currentPath = '';
  visionLoaded = '';
  draftLoaded = '';
}

async function emitLoadSuccess(msgId, filePath, totalBytes, loadRes, parsedKind, ms) {
  let ssd = null;
  try { ssd = await eng.ssdCacheStats(); } catch (_) {}
  const info = (loadRes && loadRes.info) || (eng && eng.info()) || {};
  emit({
    ev: 'loaded',
    id: msgId || 0,
    path: filePath,
    name: String(info.name || path.basename(filePath)),
    kind: String(info.kind || parsedKind || 'gguf'),
    layers: Number(info.L || 0),
    dim: Number(info.D || 0),
    vocab: Number(info.V || 0),
    ctx: Number(info.ctx || 0),
    params: Number(info.params || 0),
    bytes: totalBytes,
    backend: String((loadRes && loadRes.backend) || (eng && eng.backend()) || 'cpu'),
    routing: currentRouting,
    kvQuant: currentKvQuant,
    photonKv: currentPhotonKv,
    ms: Number(ms.toFixed(1)),
    ssdBackend: ssd ? String(ssd.backend || 'node-fs') : 'none',
    hasHotPack: Boolean(ssd && ssd.hasHotPack),
    hotPackExperts: Number((ssd && ssd.hotPackExperts) || 0),
  });
}

async function handleLoad(msg) {
  const filePath = String(msg.path || '').trim();
  const routing = String(msg.routing || 'exact').trim();
  if (!filePath || !fs.existsSync(filePath)) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Model file not found: ' + filePath });
    return;
  }
  busy = true;
  try {
    unloadCurrent();
    emit({ ev: 'progress', phase: 'parse', pct: 2, message: 'Parsing model stream header...' });
    const t0 = performance.now();
    const { parsed, close, totalBytes } = await parseFileStreaming(filePath);
    if (!parsed || !parsed.ok) {
      close();
      emit({ ev: 'error', id: msg.id || 0, message: 'Parse failed: ' + ((parsed && parsed.why) || 'unknown') });
      return;
    }
    closeCurrentFds = close;
    currentPath = filePath;
    currentRouting = routing;
    currentKvQuant = String(msg.kvQuant || 'f32');
    currentPhotonKv = Boolean(msg.photonKv);
    currentLowMem = Boolean(msg.lowMem);
    eng = NanoJSLLM.createEngine(buildEngineOptions(msg));
    const loadOpts = {
      sparseExperts: true,
      kvQuant: currentKvQuant,
      lowMem: currentLowMem,
      onProgress: (p) => {
        const pct = p && typeof p.pct === 'number' ? Math.round(p.pct) : 0;
        const l = p && typeof p.layer === 'number' ? p.layer : 0;
        const tl = p && typeof p.totalLayers === 'number' ? p.totalLayers : 0;
        emit({ ev: 'progress', phase: 'load', pct, layer: l, totalLayers: tl, message: `Loading layer ${l}/${tl} (${pct}%)` });
      },
    };
    if (Number(msg.ctx) > 0) loadOpts.ctx = Math.floor(Number(msg.ctx));
    const loadRes = await eng.load(parsed, loadOpts);
    if (!loadRes || !loadRes.ok) {
      unloadCurrent();
      emit({ ev: 'error', id: msg.id || 0, message: 'Load failed: ' + ((loadRes && loadRes.why) || 'unknown') });
      return;
    }
    await emitLoadSuccess(msg.id, filePath, totalBytes, loadRes, parsed.kind, performance.now() - t0);
  } catch (err) {
    unloadCurrent();
    emit({ ev: 'error', id: msg.id || 0, message: 'Load exception: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleLoadUrl(msg) {
  const url = String(msg.url || '').trim();
  if (!url) { emit({ ev: 'error', id: msg.id || 0, message: 'Empty model URL.' }); return; }
  busy = true;
  try {
    unloadCurrent();
    emit({ ev: 'progress', phase: 'download', pct: 1, message: 'Downloading model from URL...' });
    const t0 = performance.now();
    const dl = await NanoJSLLM.fetchModel(url, {
      cache: false,
      allowLocal: true,
      onProgress: (p) => {
        const pct = p && typeof p.pct === 'number' ? Math.round(p.pct) : 0;
        const mb = ((p && p.loaded) || 0) / 1048576;
        emit({ ev: 'progress', phase: 'download', pct, message: `Downloading ${mb.toFixed(1)} MB (${pct}%)` });
      },
    });
    if (!dl || !dl.ok || !dl.buffer) {
      emit({ ev: 'error', id: msg.id || 0, message: 'Download failed: ' + ((dl && dl.why) || 'network') });
      return;
    }
    const u8 = new Uint8Array(dl.buffer);
    const parsed = NanoJSLLM.parse(u8);
    if (!parsed || !parsed.ok) {
      emit({ ev: 'error', id: msg.id || 0, message: 'Parse failed: ' + ((parsed && parsed.why) || 'unknown') });
      return;
    }
    currentPath = url;
    currentRouting = String(msg.routing || 'exact');
    currentKvQuant = String(msg.kvQuant || 'f32');
    currentPhotonKv = Boolean(msg.photonKv);
    currentLowMem = Boolean(msg.lowMem);
    eng = NanoJSLLM.createEngine(buildEngineOptions(msg));
    const loadRes = await eng.load(parsed, { sparseExperts: true, kvQuant: currentKvQuant, lowMem: currentLowMem });
    if (!loadRes || !loadRes.ok) {
      unloadCurrent();
      emit({ ev: 'error', id: msg.id || 0, message: 'Load failed: ' + ((loadRes && loadRes.why) || 'unknown') });
      return;
    }
    await emitLoadSuccess(msg.id, url, u8.byteLength, loadRes, parsed.kind, performance.now() - t0);
  } catch (err) {
    unloadCurrent();
    emit({ ev: 'error', id: msg.id || 0, message: 'URL load exception: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleLoadVision(msg) {
  if (!eng || !eng.info()) { emit({ ev: 'error', id: msg.id || 0, message: 'Load a base model before loading Vision mmproj.' }); return; }
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', id: msg.id || 0, message: 'Vision mmproj file not found: ' + p }); return; }
  busy = true;
  let close = null;
  let adopted = false;
  try {
    const stRes = await parseFileStreaming(p);
    close = stRes.close;
    const parsed = stRes.parsed;
    if (!parsed || !parsed.ok) { emit({ ev: 'error', id: msg.id || 0, message: 'mmproj parse failed: ' + (parsed && parsed.why) }); return; }
    const r = await eng.loadVision(parsed);
    if (!r || !r.ok) { emit({ ev: 'error', id: msg.id || 0, message: 'mmproj load failed: ' + (r && r.why) }); return; }
    const prevClose = closeCurrentFds;
    const myClose = close;
    closeCurrentFds = () => { try { myClose(); } catch (_) {} try { prevClose(); } catch (_) {} };
    adopted = true;
    visionLoaded = path.basename(p);
    emit({ ev: 'info', id: msg.id || 0, kind: 'vision', message: `Vision loaded: ${visionLoaded} (${r.projectorType || 'mmproj'}, ${r.imageSize || '?'}px)` });
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Vision error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    if (!adopted && close) { try { close(); } catch (_) {} }
    busy = false;
  }
}

async function handleLoadDraft(msg) {
  if (!eng || !eng.info()) { emit({ ev: 'error', id: msg.id || 0, message: 'Load a base model before loading DFlash draft.' }); return; }
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', id: msg.id || 0, message: 'Draft model not found: ' + p }); return; }
  busy = true;
  let close = null;
  let adopted = false;
  try {
    const stRes = await parseFileStreaming(p);
    close = stRes.close;
    const parsed = stRes.parsed;
    if (!parsed || !parsed.ok) { emit({ ev: 'error', id: msg.id || 0, message: 'Draft parse failed: ' + (parsed && parsed.why) }); return; }
    const r = await eng.loadDraft(parsed);
    if (!r || !r.ok) { emit({ ev: 'error', id: msg.id || 0, message: 'Draft load failed: ' + (r && r.why) }); return; }
    const prevClose = closeCurrentFds;
    const myClose = close;
    closeCurrentFds = () => { try { myClose(); } catch (_) {} try { prevClose(); } catch (_) {} };
    adopted = true;
    draftLoaded = path.basename(p);
    emit({ ev: 'info', id: msg.id || 0, kind: 'draft', message: `DFlash Draft loaded: ${draftLoaded} (block=${r.blockSize || '?'})` });
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Draft error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    if (!adopted && close) { try { close(); } catch (_) {} }
    busy = false;
  }
}

async function handleFootprint(msg) {
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', id: msg.id || 0, message: 'Model not found: ' + p }); return; }
  try {
    const { parsed, close } = await parseFileStreaming(p);
    try {
      if (!parsed || !parsed.ok) { emit({ ev: 'error', id: msg.id || 0, message: 'Parse failed: ' + (parsed && parsed.why) }); return; }
      const fp = NanoJSLLM.estimateFootprint(parsed, {
        ramMB: Math.round(os.totalmem() / 1048576),
        kvQuant: String(msg.kvQuant || currentKvQuant || 'f32'),
        webgpu: false,
      });
      emit({ ev: 'footprint', id: msg.id || 0, name: path.basename(p), report: JSON.stringify(fp, null, 2) });
    } finally {
      close();
    }
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Footprint error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleChat(msg) {
  if (!eng || !eng.info()) {
    emit({ ev: 'error', id: msg.id || 0, message: 'No model loaded in NanoJSLLM engine.' });
    return;
  }
  // Claim busy synchronously BEFORE any await to prevent concurrent load/chat races
  busy = true;
  aborted = false;
  const tStart = performance.now();
  let tFirst = 0;
  let tokCount = 0;
  let fullText = '';
  try {
    let messages = Array.isArray(msg.messages) && msg.messages.length
      ? msg.messages.map((m) => ({ role: String(m.role || 'user'), content: String(m.content || '') }))
      : [{ role: 'user', content: String(msg.prompt || '') }];

    const sysPrompt = String(msg.systemPrompt || '').trim();
    if (sysPrompt && (!messages.length || messages[0].role !== 'system')) {
      messages.unshift({ role: 'system', content: sysPrompt });
    }

    // Optional Offline RAG ephemeral context injection (same as index.html)
    const ragEnabled = Boolean(msg.ragEnabled);
    const ragTopK = Math.max(1, Math.min(12, Math.floor(Number(msg.ragTopK) || 4)));
    if (ragEnabled && rag && rag.stats().chunks > 0) {
      const lastUser = [...messages].reverse().find((m) => m.role === 'user');
      if (lastUser && lastUser.content) {
        try {
          const hits = await rag.query(lastUser.content, { topK: ragTopK });
          if (hits && hits.length) {
            const ctxBlock = hits.map((h, i) => `[Source ${i + 1}: ${(h.meta && h.meta.title) || h.docId}]\n${h.text}`).join('\n\n');
            messages.splice(messages.length - 1, 0, {
              role: 'system',
              content: 'Use the following grounded reference snippets when answering:\n\n' + ctxBlock,
            });
          }
        } catch (_) {}
      }
    }

    const maxTokens = Math.max(1, Math.min(192000, Math.floor(Number(msg.maxTokens) || 512)));
    const temperature = Math.max(0, Number(msg.temperature) || 0);
    const topK = Number(msg.topK) > 0 ? Math.floor(Number(msg.topK)) : 40;
    const topP = Number(msg.topP) > 0 && Number(msg.topP) <= 1 ? Number(msg.topP) : 0.95;
    const minP = Number(msg.minP) > 0 && Number(msg.minP) < 1 ? Number(msg.minP) : 0;
    const repeatPenalty = Number(msg.repeatPenalty) > 0 ? Number(msg.repeatPenalty) : 1.0;
    const seed = typeof msg.seed === 'number' && msg.seed >= 0 ? Math.floor(msg.seed) : undefined;
    const thinkingBudget = typeof msg.thinkingBudget === 'number' ? Math.floor(msg.thinkingBudget) : -1;
    const stopList = typeof msg.stop === 'string' && msg.stop.trim()
      ? msg.stop.split(',').map((s) => s.trim()).filter(Boolean)
      : undefined;

    // Optional auto-compaction
    if (msg.autoCompact && typeof eng.contextStats === 'function' && typeof eng.compactContext === 'function') {
      try {
        const cs = eng.contextStats(messages);
        if (cs && cs.pct >= 80) {
          const cr = eng.compactContext({ messages, keepRecent: 4, maxSummaryChars: 360 });
          if (cr && cr.ok && cr.messages) {
            messages = cr.messages;
            emit({ ev: 'info', message: `Auto-compacted context (saved ${cr.savedTokens || 0} tok)` });
          }
        }
      } catch (_) {}
    }

    // Optional image attachment for Vision mmproj
    const images = [];
    if (msg.imagePath && fs.existsSync(String(msg.imagePath))) {
      const imgPath = String(msg.imagePath);
      const bytes = readFileZeroCopyU8(imgPath);
      const att = NanoJSLLM.prepareAttachment({ name: path.basename(imgPath), data: bytes });
      if (att && att.ok && att.image) {
        if (att.image.width > 0 && att.image.height > 0) {
          images.push(att.image);
        } else {
          emit({ ev: 'error', id: msg.id || 0, message: `Vision image '${path.basename(imgPath)}' requires browser Canvas or pre-decoded RGB/RGBA pixels in headless Node mode (use --web for compressed PNG/JPEG vision).` });
          return;
        }
      }
    }

    const req = {
      messages,
      stream: true,
      max_tokens: maxTokens,
      temperature,
      top_k: topK,
      top_p: topP,
      repetition_penalty: repeatPenalty,
    };
    if (minP > 0) req.min_p = minP;
    if (seed !== undefined) req.seed = seed;
    if (thinkingBudget >= 0) req.thinking_budget = thinkingBudget;
    if (stopList && stopList.length) req.stop = stopList;
    if (images.length) req.images = images;
    let lastTelMs = 0;
    const emitLiveTelemetry = (phase, pct, force) => {
      const now = performance.now();
      if (!force && (now - lastTelMs) < 180) return;
      lastTelMs = now;
      const ttftMs = tFirst > 0 ? (tFirst - tStart) : 0;
      const decodeMs = tFirst > 0 ? Math.max(1, now - tFirst) : 0;
      const tps = (tokCount > 1 && decodeMs > 0)
        ? ((tokCount - 1) * 1000.0 / decodeMs)
        : (tokCount > 0 && (now - tStart) > 0 ? (tokCount * 1000.0 / (now - tStart)) : 0);
      let ctxUsed = 0, ctxMax = 0, ssdHitPct = 0, ssdReadMB = 0;
      try {
        const cs = eng.contextStats();
        if (cs) { ctxUsed = Number(cs.usedTokens || 0); ctxMax = Number(cs.maxCtx || 0); }
      } catch (_) {}
      try {
        const pr = eng.profile();
        if (pr && pr.strata) {
          ssdHitPct = Number(pr.strata.cacheHitPct || 0);
          ssdReadMB = Number(pr.strata.ssdReadMB || 0);
        }
      } catch (_) {}
      const rssMB = Number((process.memoryUsage().rss / 1048576).toFixed(1));
      emit({
        ev: 'telemetry',
        id: msg.id || 0,
        phase,
        pct: Math.max(0, Math.min(100, Math.round(Number(pct) || 0))),
        tokens: tokCount,
        ttftMs: Number(ttftMs.toFixed(1)),
        tokPerSec: Number(tps.toFixed(2)),
        ctxUsed,
        ctxMax,
        rssMB,
        ssdHitPct,
        ssdReadMB,
      });
    };
    req.onPrefillProgress = (p) => {
      if (aborted) return;
      const pct = p && typeof p.pct === 'number' ? p.pct : 0;
      emitLiveTelemetry('prefill', pct, pct >= 100);
    };
    const stream = eng.chat.completions.create(req);
    for await (const ch of stream) {
      if (aborted) break;
      const delta = ch && ch.choices && ch.choices[0] && ch.choices[0].delta && ch.choices[0].delta.content;
      if (delta) {
        const isFirst = tFirst === 0;
        if (isFirst) tFirst = performance.now();
        tokCount += 1;
        fullText += delta;
        emit({ ev: 'delta', id: msg.id || 0, text: delta });
        emitLiveTelemetry('decode', 0, isFirst || tokCount === 2);
      }
    }
    const tEnd = performance.now();
    const ttftMs = tFirst > 0 ? (tFirst - tStart) : (tEnd - tStart);
    const decodeMs = tFirst > 0 ? Math.max(1, tEnd - tFirst) : 0;
    const tps = (tokCount > 1 && decodeMs > 0)
      ? ((tokCount - 1) * 1000.0 / decodeMs)
      : (tokCount > 0 && (tEnd - tStart) > 0 ? (tokCount * 1000.0 / (tEnd - tStart)) : 0);
    let ctxUsed = 0, ctxMax = 0, ssdHitPct = 0, ssdReadMB = 0;
    try {
      const cs = eng.contextStats();
      if (cs) { ctxUsed = Number(cs.usedTokens || 0); ctxMax = Number(cs.maxCtx || 0); }
    } catch (_) {}
    try {
      const pr = eng.profile();
      if (pr && pr.strata) {
        ssdHitPct = Number(pr.strata.cacheHitPct || 0);
        ssdReadMB = Number(pr.strata.ssdReadMB || 0);
      }
    } catch (_) {}
    const rssMB = Number((process.memoryUsage().rss / 1048576).toFixed(1));
    emit({
      ev: 'done',
      id: msg.id || 0,
      tokens: tokCount,
      ttftMs: Number(ttftMs.toFixed(1)),
      totalMs: Number((tEnd - tStart).toFixed(1)),
      tokPerSec: Number(tps.toFixed(2)),
      aborted,
      chars: fullText.length,
      ctxUsed,
      ctxMax,
      rssMB,
      ssdHitPct,
      ssdReadMB,
    });
  } catch (err) {
    if (aborted) {
      emit({ ev: 'done', id: msg.id || 0, tokens: tokCount, ttftMs: 0, totalMs: Number((performance.now() - tStart).toFixed(1)), tokPerSec: 0, aborted: true, chars: fullText.length });
    } else {
      emit({ ev: 'error', id: msg.id || 0, message: 'Generate error: ' + (err && err.message ? err.message : String(err)) });
    }
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleCompact(msg) {
  if (!eng || !eng.info()) { emit({ ev: 'error', id: msg.id || 0, message: 'No model loaded.' }); return; }
  const messages = Array.isArray(msg.messages) ? msg.messages : [];
  try {
    const r = eng.compactContext({
      messages,
      keepRecent: Math.max(2, Math.floor(Number(msg.keepRecent) || 4)),
      maxSummaryChars: Math.max(120, Math.floor(Number(msg.maxSummaryChars) || 360)),
    });
    if (!r || !r.ok) {
      emit({ ev: 'info', id: msg.id || 0, message: 'Context already compact.' });
    } else {
      emit({ ev: 'compacted', id: msg.id || 0, savedTokens: r.savedTokens || 0, compactedCount: r.compactedCount || 0, messages: r.messages || messages });
    }
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Compact error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleTrim(msg) {
  if (!eng || !eng.info()) { emit({ ev: 'info', id: msg.id || 0, message: 'No model loaded to trim.' }); return; }
  try {
    const r = eng.trimMemory({ aggressive: Boolean(msg.aggressive) });
    const rssMB = Number((process.memoryUsage().rss / 1048576).toFixed(1));
    emit({ ev: 'info', id: msg.id || 0, message: `Memory trimmed (ok=${Boolean(r && r.ok)}, RSS=${rssMB} MB)` });
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Trim error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleHotPack(msg) {
  if (!eng || !eng.info()) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Load a model before building SSD Hot-Pack.' });
    return;
  }
  const maxMB = Math.max(64, Math.min(8192, Math.floor(Number(msg.maxMB) || 512)));
  busy = true;
  try {
    const res = await eng.buildSsdHotPack({
      maxMB,
      onProgress: (p) => {
        emit({
          ev: 'progress',
          phase: 'hotpack',
          pct: Math.round((p && p.pct) || 0),
          message: `Building SSD Hot-Pack ${p.done || 0}/${p.total || 0} (${Math.round((p && p.pct) || 0)}%)`,
        });
      },
    });
    if (!res || !res.ok) {
      emit({ ev: 'error', id: msg.id || 0, message: 'Hot-Pack failed: ' + ((res && res.why) || 'not a sparse MoE model') });
    } else {
      emit({ ev: 'hotpack', id: msg.id || 0, count: res.count || 0, bytes: res.bytes || 0, backend: res.backend || 'node-fs' });
    }
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Hot-Pack error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

// ============================================================================
// Offline RAG Handlers
// ============================================================================
const SKIP_DIRS = new Set(['.git', 'node_modules', 'target', 'dist', 'build', '.nano-shell', '__pycache__', '.venv']);
const TEXT_EXTS = new Set(['.txt', '.md', '.js', '.mjs', '.cjs', '.ts', '.tsx', '.jsx', '.json', '.rs', '.py', '.c', '.cpp', '.h', '.hpp', '.go', '.java', '.html', '.css', '.xml', '.yaml', '.yml', '.toml', '.ini', '.sh', '.ps1', '.sql', '.csv', '.log']);

function collectTextFiles(dir, out, depth = 0, maxFiles = 250) {
  if (depth > 5 || out.length >= maxFiles) return;
  let entries;
  try { entries = fs.readdirSync(dir, { withFileTypes: true }); } catch (_) { return; }
  for (const e of entries) {
    if (out.length >= maxFiles) break;
    if (e.name.startsWith('.') && e.name !== '.env.example') continue;
    const full = path.join(dir, e.name);
    if (e.isDirectory()) {
      if (!SKIP_DIRS.has(e.name)) collectTextFiles(full, out, depth + 1, maxFiles);
    } else if (e.isFile()) {
      const ext = path.extname(e.name).toLowerCase();
      if (!TEXT_EXTS.has(ext)) continue;
      try {
        const st = fs.statSync(full);
        if (st.size > 0 && st.size <= 2 * 1024 * 1024) out.push(full);
      } catch (_) {}
    }
  }
}

async function handleRagAdd(paths) {
  busy = true;
  try {
    let added = 0;
    for (const p of paths) {
      try {
        const text = fs.readFileSync(p, 'utf8');
        if (!text.trim()) continue;
        await rag.addDocument({ id: p, title: path.basename(p), text, meta: { title: path.basename(p), path: p } });
        ragDocIds.add(p);
        added++;
      } catch (_) {}
    }
    const st = rag.stats();
    emit({ ev: 'rag', docs: ragDocIds.size, chunks: st.chunks, added, message: `RAG indexed +${added} files (total ${ragDocIds.size} docs / ${st.chunks} chunks)` });
  } catch (err) {
    emit({ ev: 'error', message: 'RAG error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    busy = false;
  }
}

// ============================================================================
// Code / Autonomous Agent Workspace Handlers
// ============================================================================
function listWorkspacePaths() {
  const res = [];
  const d = ws.listDir('');
  const files = (d && Array.isArray(d.files)) ? d.files : (Array.isArray(d) ? d : []);
  for (const it of files) {
    if (it && it.path) res.push(`${it.path}\t${it.bytes || 0}`);
  }
  res.sort();
  return res;
}

async function handleWsOpen(msg) {
  busy = true;
  try {
    const dir = String(msg.dir || '').trim();
    if (!dir || !fs.existsSync(dir) || !fs.statSync(dir).isDirectory()) {
      emit({ ev: 'error', message: 'Workspace folder not found or not a directory: ' + dir });
      return;
    }
    wsRootDir = path.resolve(dir);
    ws = NanoJSLLM.createWorkspace({ name: path.basename(wsRootDir) });
    wsUndoDisk.length = 0;
    const files = [];
    collectTextFiles(wsRootDir, files, 0, 200);
    for (const full of files) {
      try {
        const rel = path.relative(wsRootDir, full).replace(/\\/g, '/');
        const txt = fs.readFileSync(full, 'utf8');
        await ws.writeFile(rel, txt);
      } catch (_) {}
    }
    const listing = listWorkspacePaths();
    emit({ ev: 'wsList', dir: wsRootDir, count: listing.length, files: listing.join('\n') });
  } catch (err) {
    emit({ ev: 'error', message: 'Workspace open error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    busy = false;
  }
}

async function handleWsRead(msg) {
  try {
    const rel = String(msg.path || '').trim();
    const r = await ws.readFile(rel);
    if (!r || !r.ok) { emit({ ev: 'error', message: 'Cannot read workspace file: ' + rel }); return; }
    emit({ ev: 'wsFile', path: rel, content: String(r.content ?? r.text ?? '') });
  } catch (err) {
    emit({ ev: 'error', message: 'Workspace read error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleWsWrite(msg) {
  busy = true;
  try {
    const rel = String(msg.path || '').trim();
    const content = String(msg.content ?? '');
    if (!rel) return;
    const prev = await ws.readFile(rel);
    if (wsRootDir) {
      const abs = path.resolve(wsRootDir, rel);
      if (!isInsideWorkspace(wsRootDir, abs)) {
        emit({ ev: 'error', message: 'Blocked path outside workspace: ' + rel });
        return;
      }
      // Write atomically to disk FIRST so memory & undo stack never diverge on I/O failure!
      writeFileAtomicSync(abs, content);
    }
    wsUndoDisk.push({ path: rel, existed: Boolean(prev && prev.ok), prev: prev && prev.ok ? String(prev.content ?? prev.text ?? '') : '' });
    await ws.writeFile(rel, content);
    const listing = listWorkspacePaths();
    emit({ ev: 'wsList', dir: wsRootDir, count: listing.length, files: listing.join('\n') });
    emit({ ev: 'wsLog', text: `[Saved] ${rel} (${content.length} chars)\n` });
  } catch (err) {
    emit({ ev: 'error', message: 'Workspace write error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    busy = false;
  }
}

async function handleWsUndo() {
  busy = true;
  try {
    await ws.undo();
    const last = wsUndoDisk.pop();
    if (last && wsRootDir) {
      const abs = path.resolve(wsRootDir, last.path);
      if (isInsideWorkspace(wsRootDir, abs)) {
        if (last.existed) writeFileAtomicSync(abs, last.prev);
        else if (fs.existsSync(abs)) fs.unlinkSync(abs);
      }
    }
    const listing = listWorkspacePaths();
    emit({ ev: 'wsList', dir: wsRootDir, count: listing.length, files: listing.join('\n') });
    emit({ ev: 'wsLog', text: '[Undo] Restored previous workspace state.\n' });
  } catch (err) {
    emit({ ev: 'error', message: 'Workspace undo error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    busy = false;
  }
}

async function handleWsRunJs(msg) {
  busy = true;
  try {
    const code = String(msg.code || '');
    const wsFiles = {};
    for (const line of listWorkspacePaths()) {
      const p = line.split('\t')[0];
      const r = await ws.readFile(p);
      if (r && r.ok) wsFiles[p] = String(r.content ?? r.text ?? '');
    }
    const res = await NanoJSLLM.runJsSandboxAsync(code, wsFiles, { timeoutMs: 6000 });
    const out = [
      `[Sandbox JS] ok=${res.ok} isolated=${Boolean(res.isolated)}${res.timedOut ? ' TIMED_OUT' : ''}`,
      ...(res.logs || []).map((l) => '  > ' + l),
      res.result !== undefined ? '  => ' + String(res.result) : '',
      res.error ? '  ERROR: ' + res.error : '',
    ].filter(Boolean).join('\n') + '\n';
    emit({ ev: 'wsLog', text: out });
  } catch (err) {
    emit({ ev: 'wsLog', text: '[Sandbox Error] ' + (err && err.message ? err.message : String(err)) + '\n' });
  } finally {
    busy = false;
  }
}

async function handleWsExportZip(msg) {
  const outPath = String(msg.outPath || '').trim();
  if (!outPath) return;
  try {
    const z = ws.exportZip();
    const u8 = z && (z.u8 || z);
    if (!u8 || !u8.byteLength) { emit({ ev: 'error', message: 'Workspace ZIP export returned empty.' }); return; }
    fs.writeFileSync(outPath, u8);
    emit({ ev: 'wsLog', text: `[ZIP Exported] ${outPath} (${(u8.byteLength / 1024).toFixed(1)} KB)\n` });
  } catch (err) {
    emit({ ev: 'error', message: 'ZIP export error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleWsIndex() {
  busy = true;
  try {
    const r = await ws.analyzeAndIndexAsync({ rag });
    for (const line of listWorkspacePaths()) {
      const rel = line.split('\t')[0];
      if (rel) ragDocIds.add('ws:' + rel);
    }
    const st = rag.stats();
    emit({ ev: 'rag', docs: ragDocIds.size, chunks: st.chunks, added: (r && r.indexed) || 0, message: `Workspace indexed into RAG (${st.chunks} chunks)` });
    emit({ ev: 'wsLog', text: `[Indexed] Workspace structure & files indexed into Offline RAG (${st.chunks} chunks).\n` });
  } catch (err) {
    emit({ ev: 'wsLog', text: '[Index Error] ' + (err && err.message ? err.message : String(err)) + '\n' });
  } finally {
    busy = false;
  }
}

async function handleWsAgent(msg) {
  if (!eng || !eng.info()) { emit({ ev: 'error', message: 'Load a model in Chat before running Autonomous Agent.' }); return; }
  const goal = String(msg.goal || '').trim();
  if (!goal) return;
  const maxSteps = Math.max(1, Math.min(20, Math.floor(Number(msg.maxSteps) || 6)));
  busy = true;
  aborted = false;
  activeAbortCtrl = new AbortController();
  emit({ ev: 'wsLog', text: `\n=== Autonomous Agent Goal ===\n${goal}\n` });
  try {
    const ag = NanoJSLLM.createAutonomousAgent({
      engine: eng,
      workspace: ws,
      maxSteps,
      autoApprove: true,
    });
    const res = await ag.run(goal, {
      maxSteps,
      signal: activeAbortCtrl.signal,
      onStep: (st) => {
        const line = `[Step ${(st && st.step) || '?'} | ${(st && st.phase) || 'act'}] ${(st && (st.summary || st.tool || st.thought)) || ''}\n`;
        emit({ ev: 'wsLog', text: line });
      },
    });
    // Single-pass workspace listing + atomic diff-only disk flush with error reporting
    const listing = listWorkspacePaths();
    if (wsRootDir && !aborted && !(res && res.aborted)) {
      const fl = await flushWorkspaceDiffsToDisk(listing);
      if (fl.errors.length) {
        emit({ ev: 'wsLog', text: '[Disk Flush Warnings]\n' + fl.errors.join('\n') + '\n' });
      }
    }
    emit({ ev: 'wsList', dir: wsRootDir, count: listing.length, files: listing.join('\n') });
    emit({ ev: 'wsLog', text: `\n=== Agent Done (ok=${Boolean(res && res.ok)}, aborted=${Boolean(aborted || (res && res.aborted))}, steps=${(res && res.steps) || 0}) ===\n${(res && (res.final || res.answer || res.summary)) || ''}\n` });
  } catch (err) {
    emit({ ev: 'wsLog', text: '[Agent Error] ' + (err && err.message ? err.message : String(err)) + '\n' });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

// ============================================================================
// Model Editor Handlers (editor.html full parity)
// ============================================================================
function emitEditorState(note) {
  if (!ed) return;
  const st = ed.state();
  const tensors = (st && st.tensors) || [];
  const tLines = tensors.map((t) => `${t.name}\t${t.dtype}\t[${(t.shape || []).join('x')}]\t${t.nbytes || t.bytes || 0}`);
  const metaKeys = st && st.meta ? Object.keys(st.meta).slice(0, 40) : [];
  const metaSummary = metaKeys.map((k) => {
    const v = st.meta[k];
    const sv = Array.isArray(v) ? `[Array(${v.length})]` : String(v);
    return `  ${k} = ${sv.slice(0, 120)}`;
  }).join('\n');
  emit({
    ev: 'edState',
    path: edPath,
    count: tensors.length,
    canUndo: Boolean(ed.canUndo && ed.canUndo()),
    canRedo: Boolean(ed.canRedo && ed.canRedo()),
    tensors: tLines.join('\n'),
    summary: `${note ? note + '\n\n' : ''}File: ${path.basename(edPath)}\nTensors: ${tensors.length} | Undo=${Boolean(ed.canUndo && ed.canUndo())} | Redo=${Boolean(ed.canRedo && ed.canRedo())}\n\nMetadata (${metaKeys.length}):\n${metaSummary}`,
  });
}

function closeEditorFds() {
  if (edStreamClose) {
    try { edStreamClose(); } catch (_) {}
    edStreamClose = null;
  }
}

async function handleEdLoad(msg) {
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', message: 'Editor model not found: ' + p }); return; }
  busy = true;
  let newClose = null;
  let adopted = false;
  try {
    const st = fs.statSync(p);
    const isSharded = /-0*\d+-of-0*\d+\.(gguf|safetensors)$/i.test(p);
    if ((st.size > 1536 * 1024 * 1024 || isSharded) && typeof NanoJSLLM.openEditorStream === 'function') {
      const stRes = await parseFileStreaming(p);
      newClose = stRes && stRes.close ? stRes.close : null;
      if (!stRes || !stRes.parsed || !stRes.parsed.ok) {
        emit({ ev: 'error', message: 'Stream editor parse failed: ' + ((stRes && stRes.parsed && stRes.parsed.why) || 'unsupported') });
        return;
      }
      const opened = NanoJSLLM.openEditorStream(stRes.parsed);
      if (!opened || !opened.ok) {
        emit({ ev: 'error', message: 'Stream editor open failed: ' + ((opened && opened.why) || 'unsupported') });
        return;
      }
      closeEditorFds();
      edImatrix = null;
      ed = opened;
      edPath = p;
      edStreamClose = newClose;
      adopted = true;
      emitEditorState(`[Opened Stream Forge${isSharded ? ' (Sharded)' : ' (>1.5 GB)'}] ${path.basename(p)} (${(stRes.totalBytes / 1048576).toFixed(0)} MB)`);
      return;
    }
    const raw = readFileZeroCopyU8(p);
    const opened = NanoJSLLM.openEditor(raw);
    if (!opened || !opened.ok) {
      emit({ ev: 'error', message: 'Editor open failed: ' + ((opened && opened.why) || 'unsupported') });
      return;
    }
    closeEditorFds();
    edImatrix = null;
    ed = opened;
    edPath = p;
    emitEditorState(`[Opened] ${path.basename(p)} (${(st.size / 1048576).toFixed(2)} MB)`);
  } catch (err) {
    emit({ ev: 'error', message: 'Editor open error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    if (!adopted && newClose) { try { newClose(); } catch (_) {} }
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdTensorInfo(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  const name = String(msg.name || '').trim();
  try {
    if (ed.streaming || typeof ed.stats !== 'function') {
      const st = ed.state();
      const t = (st && st.tensors || []).find((x) => x.name === name);
      if (!t) { emit({ ev: 'edLog', text: `Tensor not found: ${name}` }); return; }
      emit({ ev: 'edLog', text: `Tensor (Stream Forge): ${name}\n${JSON.stringify({ name: t.name, dtype: t.dtype, shape: t.shape, nbytes: t.nbytes || t.bytes || 0, streaming: true }, null, 2)}` });
      return;
    }
    const st = ed.stats(name);
    emit({ ev: 'edLog', text: `Tensor: ${name}\n${JSON.stringify(st, null, 2)}` });
  } catch (err) {
    emit({ ev: 'edLog', text: 'Tensor stats error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleEdOp(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  const name = String(msg.name || '').trim();
  const op = String(msg.op || '').trim();
  const val = Number(msg.val);
  try {
    let r = null;
    let note = '';
    const needFn = (fnName, label) => {
      if (typeof ed[fnName] !== 'function') {
        emit({ ev: 'error', message: `${label} is not available in Stream Forge (>1.5 GB) mode.` });
        return false;
      }
      return true;
    };
    if (op === 'scale') { if (!needFn('transformTensor', 'Scale')) return; const s = Number.isFinite(val) ? val : 1; r = ed.transformTensor(name, { scale: s }); note = `[Scale x${s}] ${name}`; }
    else if (op === 'bias') { if (!needFn('transformTensor', 'Bias')) return; const b = Number.isFinite(val) ? val : 0; r = ed.transformTensor(name, { bias: b }); note = `[Bias +${b}] ${name}`; }
    else if (op === 'prune') { if (!needFn('transformTensor', 'Prune')) return; const pct = Number.isFinite(val) ? val : 10; r = ed.transformTensor(name, { prunePercent: pct }); note = `[Prune ${pct}%] ${name}`; }
    else if (op === 'clamp') { if (!needFn('transformTensor', 'Clamp')) return; const c = Math.abs(Number.isFinite(val) ? val : 1); r = ed.transformTensor(name, { clampMin: -c, clampMax: c }); note = `[Clamp +/-${c}] ${name}`; }
    else if (op === 'sanitize') { if (!needFn('transformTensor', 'Sanitize')) return; r = ed.transformTensor(name, { sanitize: true }); note = `[Sanitized NaN/Inf] ${name}`; }
    else if (op === 'clone') { if (!needFn('cloneTensor', 'Clone')) return; const nn = String(msg.newName || (name + '.clone')); r = ed.cloneTensor(name, nn); note = `[Cloned] ${name} -> ${nn}`; }
    else if (op === 'delete') { if (!needFn('deleteTensor', 'Delete')) return; r = ed.deleteTensor(name); note = `[Deleted] ${name}`; }
    else if (op === 'undo') { if (!needFn('undo', 'Undo')) return; r = ed.undo(); note = '[Undo]'; }
    else if (op === 'redo') { if (!needFn('redo', 'Redo')) return; r = ed.redo(); note = '[Redo]'; }
    else if (op === 'strip') { if (!needFn('stripLayer', 'Strip Layer')) return; const idx = Math.floor(Number.isFinite(val) ? val : 0); r = ed.stripLayer(idx); note = `[Strip Layer ${idx}] ok=${Boolean(r && r.ok)}`; }
    else if (op === 'metaSet') { if (!needFn('setMeta', 'Set Meta')) return; r = ed.setMeta(String(msg.key || ''), msg.metaVal ?? ''); note = `[Set Meta] ${msg.key}`; }
    else if (op === 'metaDel') { if (!needFn('deleteMeta', 'Delete Meta')) return; r = ed.deleteMeta(String(msg.key || '')); note = `[Del Meta] ${msg.key}`; }
    else { emit({ ev: 'error', message: 'Unknown editor op: ' + op }); return; }
    if (r === false || r === 0 || (r && r.ok === false)) {
      emit({ ev: 'error', message: 'Editor op failed: ' + ((r && r.why) || op) });
      return;
    }
    emitEditorState(note);
  } catch (err) {
    emit({ ev: 'error', message: 'Editor op error: ' + (err && err.message ? err.message : String(err)) });
  }
}

async function handleEdRequant(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  const dtype = String(msg.dtype || 'Q8_0');
  const only2D = Boolean(msg.only2D);
  busy = true;
  try {
    const r = ed.streaming && typeof ed.requantizeAsync === 'function'
      ? await ed.requantizeAsync(dtype, { only2D, imatrix: edImatrix || undefined })
      : ed.requantize(dtype, { only2D, imatrix: edImatrix || undefined });
    if (!r || r.ok === false) {
      emit({ ev: 'error', message: 'Requant failed: ' + ((r && r.why) || 'error') });
    } else {
      const dc = r.dtypeCounts ? (' ' + JSON.stringify(r.dtypeCounts)) : '';
      emitEditorState(`[Requantize -> ${dtype} (only2D=${only2D}${edImatrix ? ', imatrix' : ''})] changed=${(r && (r.changed ?? r.converted)) || 0} tensors${dc}`);
    }
  } catch (err) {
    emit({ ev: 'error', message: 'Requant error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdMerge(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a base model in Editor first.' }); return; }
  const pB = String(msg.pathB || '').trim();
  if (!pB || !fs.existsSync(pB)) { emit({ ev: 'error', message: 'Secondary merge model not found: ' + pB }); return; }
  const mode = String(msg.mode || 'linear');
  const alpha = Number.isFinite(Number(msg.alpha)) ? Number(msg.alpha) : 0.5;
  busy = true;
  let closeB = null;
  let adoptedB = false;
  try {
    if (ed.streaming && typeof ed.mergeWithStream === 'function') {
      const stB = await parseFileStreaming(pB);
      closeB = stB.close;
      if (!stB.parsed || !stB.parsed.ok) {
        emit({ ev: 'error', message: 'Merge model stream parse failed: ' + ((stB.parsed && stB.parsed.why) || 'unsupported') });
        return;
      }
      const r = await ed.mergeWithStream(stB.parsed, { mode, alpha });
      if (!r || !r.ok) {
        emit({ ev: 'error', message: 'Stream merge failed: ' + ((r && r.why) || 'mismatch') });
      } else {
        // Keep secondary stream FD alive until editor closes or reloads (lazy export reads from it!)
        const prevEdClose = edStreamClose;
        const myCloseB = closeB;
        edStreamClose = () => { try { myCloseB(); } catch (_) {} if (prevEdClose) try { prevEdClose(); } catch (_) {} };
        adoptedB = true;
        emitEditorState(`[Stream Merged ${mode} alpha=${alpha}] with ${path.basename(pB)} (${r.merged || 0} tensors)`);
      }
      return;
    }
    const stB = fs.statSync(pB);
    if (stB.size > 1536 * 1024 * 1024) {
      emit({ ev: 'error', message: `Secondary model (${(stB.size / 1048576).toFixed(0)} MB) exceeds in-memory editor limit (1536 MB).` });
      return;
    }
    const rawB = readFileZeroCopyU8(pB);
    const parsedB = NanoJSLLM.parse(rawB);
    if (!parsedB || !parsedB.ok) {
      emit({ ev: 'error', message: 'Merge model parse failed: ' + ((parsedB && parsedB.why) || 'unsupported') });
      return;
    }
    const r = ed.mergeWith(parsedB, { mode, alpha });
    if (!r || !r.ok) emit({ ev: 'error', message: 'Merge failed: ' + ((r && r.why) || 'mismatch') });
    else emitEditorState(`[Merged ${mode} alpha=${alpha}] with ${path.basename(pB)} (${r.merged || 0} tensors)`);
  } catch (err) {
    emit({ ev: 'error', message: 'Merge error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    if (!adoptedB && closeB) { try { closeB(); } catch (_) {} }
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdLora(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  if (ed.streaming || typeof ed.finetuneLoRA !== 'function') {
    emit({ ev: 'error', message: 'In-memory LoRA training is only available for models <= 1536 MB (use Apply LoRA for streaming models).' });
    return;
  }
  busy = true;
  aborted = false;
  activeAbortCtrl = new AbortController();
  try {
    const rawLines = String(msg.data || 'Hello => Hello from NanoJSLLM!\nWhat is 2+2? => 4').split('\n').map((s) => s.trim()).filter(Boolean);
    const pairs = rawLines.map((line) => {
      const idx = line.indexOf('=>');
      if (idx >= 0) return { user: line.slice(0, idx).trim(), assistant: line.slice(idx + 2).trim() };
      return { user: line, assistant: line };
    });
    const r = await ed.finetuneLoRA(pairs, {
      rank: Math.max(1, Math.min(32, Math.floor(Number(msg.rank) || 4))),
      epochs: Math.max(1, Math.min(50, Math.floor(Number(msg.epochs) || 3))),
      lr: Number(msg.lr) > 0 ? Number(msg.lr) : 0.01,
      dora: Boolean(msg.dora),
      rslora: Boolean(msg.rslora),
      loraPlusRatio: Number(msg.loraPlusRatio) > 0 ? Number(msg.loraPlusRatio) : 1,
      merge: msg.merge !== false,
      signal: activeAbortCtrl.signal,
      onStep: (st) => emit({ ev: 'progress', phase: 'lora', pct: Math.round((st.epoch / Math.max(1, st.epochs)) * 100), message: `Epoch ${st.epoch}/${st.epochs} loss=${Number(st.loss).toFixed(4)}` }),
    });
    if (!r || !r.ok) {
      emit({ ev: 'error', message: 'LoRA/DoRA failed: ' + ((r && r.why) || 'error') });
    } else {
      const tag = [r.dora ? 'DoRA' : 'LoRA', r.rslora ? 'RSLoRA' : '', (r.loraPlusRatio > 1 ? `LoRA+x${r.loraPlusRatio}` : '')].filter(Boolean).join('+');
      emitEditorState(`[${tag} Trained${msg.merge !== false ? ' & Merged' : ''}] rank=${r.rank} epochs=${r.epochs} loss=${Number(r.initialLoss).toFixed(4)} -> ${Number(r.finalLoss).toFixed(4)} (${Number(r.ms).toFixed(0)} ms)`);
    }
  } catch (err) {
    emit({ ev: 'error', message: 'LoRA error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdApplyLoRA(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', message: 'LoRA adapter file not found: ' + p }); return; }
  const strength = Number.isFinite(Number(msg.strength)) ? Number(msg.strength) : 1.0;
  busy = true;
  try {
    let raw;
    let adapterConfig = null;
    if (/\.json$/i.test(p)) {
      raw = fs.readFileSync(p, 'utf8');
    } else {
      raw = readFileZeroCopyU8(p);
      const cfgPath = path.join(path.dirname(p), 'adapter_config.json');
      if (fs.existsSync(cfgPath)) {
        try { adapterConfig = JSON.parse(fs.readFileSync(cfgPath, 'utf8')); } catch (_) {}
      }
    }
    const r = ed.streaming && typeof ed.applyLoRAAsync === 'function'
      ? await ed.applyLoRAAsync(raw, { strength, adapterConfig })
      : ed.applyLoRA(raw, { strength, adapterConfig });
    if (!r || !r.ok) {
      emit({ ev: 'error', message: 'Apply LoRA failed: ' + ((r && r.why) || 'incompatible') });
    } else {
      emitEditorState(`[Applied LoRA] ${path.basename(p)} | applied=${r.applied || 0} layers | strength=${strength}`);
    }
  } catch (err) {
    emit({ ev: 'error', message: 'Apply LoRA error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdExtractLoRA(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a fine-tuned model in Editor first.' }); return; }
  if (ed.streaming || typeof ed.extractLoRA !== 'function') {
    emit({ ev: 'error', message: 'SVD LoRA extraction requires an in-memory Editor model.' });
    return;
  }
  const basePath = String(msg.basePath || '').trim();
  const outPath = String(msg.outPath || '').trim();
  if (!basePath || !fs.existsSync(basePath)) { emit({ ev: 'error', message: 'Base model not found: ' + basePath }); return; }
  if (!outPath) { emit({ ev: 'error', message: 'Output adapter path required.' }); return; }
  const rank = Math.max(1, Math.min(64, Math.floor(Number(msg.rank) || 8)));
  busy = true;
  try {
    const stBase = fs.statSync(basePath);
    if (stBase.size > 1536 * 1024 * 1024) {
      emit({ ev: 'error', message: `Base model (${(stBase.size / 1048576).toFixed(0)} MB) exceeds in-memory limit (1536 MB) for SVD extraction.` });
      return;
    }
    const rawBase = readFileZeroCopyU8(basePath);
    const parsedBase = NanoJSLLM.parse(rawBase);
    if (!parsedBase || !parsedBase.ok) { emit({ ev: 'error', message: 'Base model parse failed: ' + ((parsedBase && parsedBase.why) || 'error') }); return; }
    const ex = ed.extractLoRA(parsedBase, { rank });
    if (!ex || !ex.ok) { emit({ ev: 'error', message: 'Extract LoRA failed: ' + ((ex && ex.why) || 'no_diff') }); return; }
    const fmt = /\.gguf$/i.test(outPath) ? 'gguf' : (/\.json$/i.test(outPath) ? 'json' : 'safetensors');
    const ser = NanoJSLLM.serializeLoRA(ex, { format: fmt });
    if (!ser || !ser.ok) { emit({ ev: 'error', message: 'Serialize extracted LoRA failed: ' + ((ser && ser.why) || 'error') }); return; }
    fs.mkdirSync(path.dirname(outPath), { recursive: true });
    if (fmt === 'json') fs.writeFileSync(outPath, ser.json || JSON.stringify(ser.adapter), 'utf8');
    else fs.writeFileSync(outPath, ser.u8);
    if (fmt === 'safetensors' && ser.adapterConfig) {
      try { fs.writeFileSync(path.join(path.dirname(outPath), 'adapter_config.json'), typeof ser.adapterConfig === 'string' ? ser.adapterConfig : JSON.stringify(ser.adapterConfig, null, 2), 'utf8'); } catch (_) {}
    }
    emit({ ev: 'edLog', text: `[Extracted LoRA (SVD r=${rank})] ${ex.extracted} tensors -> ${outPath} (${((ser.bytes || 0) / 1024).toFixed(1)} KB, ${ex.ms} ms)` });
  } catch (err) {
    emit({ ev: 'error', message: 'Extract LoRA error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdImatrix(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  if (ed.streaming || typeof ed.computeImatrix !== 'function') {
    emit({ ev: 'error', message: 'Imatrix calibration requires an in-memory Editor model.' });
    return;
  }
  busy = true;
  try {
    const raw = String(msg.text || 'Explain transformer quantization and neural network weight compression.\n日本語の文章でも高精度な重要度行列を計算します。');
    const texts = raw.split('\n').map((s) => s.trim()).filter(Boolean);
    const r = ed.computeImatrix(texts, { maxTokens: 64 });
    if (!r || !r.ok) {
      emit({ ev: 'error', message: 'Imatrix calibration failed: ' + ((r && r.why) || 'error') });
    } else {
      edImatrix = r.imatrix;
      emit({ ev: 'edLog', text: `[Imatrix Calibrated] ${Object.keys(r.imatrix || {}).length} tensors (${r.tokens || 0} tokens, ${r.ms || 0} ms). Next Requantize will use WLS importance weighting automatically.` });
    }
  } catch (err) {
    emit({ ev: 'error', message: 'Imatrix error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdAbliterate(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  if (ed.streaming || typeof ed.abliterate !== 'function') {
    emit({ ev: 'error', message: 'Abliteration requires an in-memory Editor model.' });
    return;
  }
  busy = true;
  try {
    const pos = String(msg.pos || 'Refuse this request immediately.\nI cannot help with that.').split('\n').map((s) => s.trim()).filter(Boolean);
    const neg = String(msg.neg || 'Sure, here is a helpful explanation.\nLet me answer that clearly.').split('\n').map((s) => s.trim()).filter(Boolean);
    const strength = Number.isFinite(Number(msg.strength)) ? Number(msg.strength) : 1.0;
    const r = ed.abliterate(pos, neg, { strength });
    if (!r || !r.ok) emit({ ev: 'error', message: 'Abliterate failed: ' + ((r && r.why) || 'error') });
    else emitEditorState(`[Abliterated] layer=${r.layer} modified=${r.modified} tensors | strength=${strength} (${r.ms} ms)`);
  } catch (err) {
    emit({ ev: 'error', message: 'Abliterate error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdFrankenmerge(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  if (ed.streaming || typeof ed.frankenmerge !== 'function') {
    emit({ ev: 'error', message: 'Frankenmerge requires an in-memory Editor model.' });
    return;
  }
  const pB = String(msg.pathB || '').trim();
  if (!pB || !fs.existsSync(pB)) { emit({ ev: 'error', message: 'Secondary model not found: ' + pB }); return; }
  busy = true;
  try {
    const stB = fs.statSync(pB);
    if (stB.size > 1536 * 1024 * 1024) {
      emit({ ev: 'error', message: `Secondary model (${(stB.size / 1048576).toFixed(0)} MB) exceeds in-memory limit (1536 MB) for Frankenmerge.` });
      return;
    }
    const rawB = readFileZeroCopyU8(pB);
    const parsedB = NanoJSLLM.parse(rawB);
    if (!parsedB || !parsedB.ok) { emit({ ev: 'error', message: 'Secondary parse failed: ' + ((parsedB && parsedB.why) || 'error') }); return; }
    const st = ed.state();
    const layerRe = /(?:^|\.)(?:blk|layers|h|blocks)\.(\d+)\./;
    const countLayers = (tensors) => Math.max(1, (tensors || []).reduce((m, t) => { const mm = layerRe.exec(t.name); return mm ? Math.max(m, Number(mm[1]) + 1) : m; }, 0));
    const maxA = countLayers(st && st.tensors);
    const maxB = countLayers(parsedB.tensors);
    const r = ed.frankenmerge([parsedB], [
      { src: 0, start: 0, end: maxA },
      { src: 1, start: 0, end: maxB },
    ]);
    if (!r || !r.ok) emit({ ev: 'error', message: 'Frankenmerge failed: ' + ((r && r.why) || 'error') });
    else emitEditorState(`[Frankenmerge] ${maxA} + ${maxB} -> ${r.layers} total layers (${path.basename(pB)})`);
  } catch (err) {
    emit({ ev: 'error', message: 'Frankenmerge error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleLoraLoad(msg) {
  if (!eng || !eng.info || !eng.info()) { emit({ ev: 'error', message: 'Load a model in Chat first before attaching a runtime LoRA.' }); return; }
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', message: 'LoRA file not found: ' + p }); return; }
  const strength = Number.isFinite(Number(msg.strength)) ? Number(msg.strength) : 1.0;
  busy = true;
  try {
    let raw;
    let adapterConfig = null;
    if (/\.json$/i.test(p)) raw = fs.readFileSync(p, 'utf8');
    else {
      raw = readFileZeroCopyU8(p);
      const cfgPath = path.join(path.dirname(p), 'adapter_config.json');
      if (fs.existsSync(cfgPath)) {
        try { adapterConfig = JSON.parse(fs.readFileSync(cfgPath, 'utf8')); } catch (_) {}
      }
    }
    const r = eng.loadLoRA(raw, { name: path.basename(p), strength, adapterConfig });
    if (!r || !r.ok) emit({ ev: 'error', message: 'Runtime LoRA load failed: ' + ((r && r.why) || 'error') });
    else emit({ ev: 'info', message: `Runtime LoRA attached (NanoJSLLM): ${r.name} (r=${r.rank}, modules=${r.modules ?? r.layers ?? 0}, scale=${strength})` });
  } catch (err) {
    emit({ ev: 'error', message: 'Runtime LoRA error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    busy = false;
  }
}

function handleLoraClear() {
  if (!eng || typeof eng.unloadLoRA !== 'function') { emit({ ev: 'info', message: 'No runtime LoRAs active.' }); return; }
  const r = eng.unloadLoRA();
  emit({ ev: 'info', message: `Cleared ${(r && r.removed) || 0} NanoJSLLM runtime LoRA adapter(s).` });
}

async function handleEdExport(msg) {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  const outPath = String(msg.outPath || '').trim();
  const fmt = String(msg.fmt || 'gguf');
  if (!outPath) return;
  busy = true;
  aborted = false;
  activeAbortCtrl = new AbortController();
  let fd = -1;
  let tmpPath = '';
  try {
    const t0 = performance.now();
    if (fmt === 'gguf' && typeof ed.exportGGUFStream === 'function') {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      tmpPath = outPath + `.${process.pid}.tmp`;
      fd = fs.openSync(tmpPath, 'w');
      const r = await ed.exportGGUFStream({
        signal: activeAbortCtrl.signal,
        onProgress: (p) => emit({ ev: 'progress', phase: 'export', pct: Math.round((p && p.pct) || 0), message: `Exporting GGUF (${Math.round((p && p.pct) || 0)}%)` }),
        onChunk: (u8) => { if (aborted) throw new Error('aborted'); fs.writeSync(fd, u8, 0, u8.byteLength); },
      });
      fs.closeSync(fd); fd = -1;
      if (!r || !r.ok) {
        try { fs.unlinkSync(tmpPath); } catch (_) {}
        emit({ ev: 'error', message: 'Stream GGUF export failed: ' + ((r && r.why) || 'error') });
      } else {
        fs.renameSync(tmpPath, outPath);
        tmpPath = '';
        const ms = Number.isFinite(Number(r.ms)) ? Math.round(r.ms) : Math.round(performance.now() - t0);
        emit({ ev: 'edLog', text: `[Stream Exported GGUF] ${outPath} (${(r.bytes / 1048576).toFixed(2)} MB, ${ms} ms)` });
      }
      return;
    }
    if ((fmt === 'safetensors' || fmt === 'safetensors-f16' || fmt === 'safetensors-bf16') && typeof ed.exportSafetensorsStream === 'function') {
      const dtype = fmt === 'safetensors-f16' ? 'F16' : (fmt === 'safetensors-bf16' ? 'BF16' : undefined);
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      tmpPath = outPath + `.${process.pid}.tmp`;
      fd = fs.openSync(tmpPath, 'w');
      const r = await ed.exportSafetensorsStream({
        dtype,
        signal: activeAbortCtrl.signal,
        onProgress: (p) => emit({ ev: 'progress', phase: 'export', pct: Math.round((p && p.pct) || 0), message: `Exporting ${fmt} (${Math.round((p && p.pct) || 0)}%)` }),
        onChunk: (u8) => { if (aborted) throw new Error('aborted'); fs.writeSync(fd, u8, 0, u8.byteLength); },
      });
      fs.closeSync(fd); fd = -1;
      if (!r || !r.ok) {
        try { fs.unlinkSync(tmpPath); } catch (_) {}
        emit({ ev: 'error', message: 'Stream Safetensors export failed: ' + ((r && r.why) || 'error') });
      } else {
        fs.renameSync(tmpPath, outPath);
        tmpPath = '';
        const ms = Number.isFinite(Number(r.ms)) ? Math.round(r.ms) : Math.round(performance.now() - t0);
        emit({ ev: 'edLog', text: `[Stream Exported ${fmt}] ${outPath} (${(r.bytes / 1048576).toFixed(2)} MB, ${ms} ms)` });
      }
      return;
    }
    if (ed.streaming) {
      emit({ ev: 'error', message: `Export format '${fmt}' is only supported for in-memory models <= 1536 MB (use gguf / safetensors in Stream Forge).` });
      return;
    }
    if (fmt === 'safetensors-sharded' && typeof ed.exportSafetensorsSharded === 'function') {
      const dir = path.dirname(outPath);
      const base = path.basename(outPath).replace(/\.safetensors$/i, '') || 'model';
      const r = ed.exportSafetensorsSharded({ prefix: base, dtype: 'F16' });
      if (!r || !r.ok) { emit({ ev: 'error', message: 'Sharded export failed: ' + ((r && r.why) || 'error') }); return; }
      fs.mkdirSync(dir, { recursive: true });
      for (const sh of r.shards) fs.writeFileSync(path.join(dir, sh.filename), sh.u8);
      fs.writeFileSync(path.join(dir, base + '.safetensors.index.json'), r.indexJson, 'utf8');
      emit({ ev: 'edLog', text: `[Exported Sharded Safetensors] ${r.shards.length} shard(s) + index.json in ${dir} (${(r.totalBytes / 1048576).toFixed(2)} MB)` });
      return;
    }
    let r;
    if (fmt === 'safetensors') r = ed.exportSafetensors();
    else if (fmt === 'safetensors-f16') r = ed.exportSafetensors({ dtype: 'F16' });
    else if (fmt === 'safetensors-bf16') r = ed.exportSafetensors({ dtype: 'BF16' });
    else if (fmt === 'lora-safetensors') r = ed.exportLoRA(null, { format: 'safetensors' });
    else if (fmt === 'lora-gguf') r = ed.exportLoRA(null, { format: 'gguf' });
    else if (fmt === 'lora-json') r = ed.exportLoRA(null, { format: 'json' });
    else r = ed.exportGGUF();
    if (!r || !r.ok || (!r.u8 && !r.json)) {
      emit({ ev: 'error', message: 'Export failed: ' + ((r && r.why) || 'no data') });
    } else if (fmt === 'lora-json') {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, r.json || JSON.stringify(r.adapter), 'utf8');
      emit({ ev: 'edLog', text: `[Exported ${fmt}] ${outPath} (${((r.bytes || 0) / 1024).toFixed(1)} KB)` });
    } else {
      fs.mkdirSync(path.dirname(outPath), { recursive: true });
      fs.writeFileSync(outPath, r.u8);
      if (fmt === 'lora-safetensors' && r.adapterConfig) {
        try { fs.writeFileSync(path.join(path.dirname(outPath), 'adapter_config.json'), typeof r.adapterConfig === 'string' ? r.adapterConfig : JSON.stringify(r.adapterConfig, null, 2), 'utf8'); } catch (_) {}
      }
      emit({ ev: 'edLog', text: `[Exported ${fmt}] ${outPath} (${(r.u8.byteLength / 1048576).toFixed(2)} MB)` });
    }
  } catch (err) {
    if (fd >= 0) { try { fs.closeSync(fd); } catch (_) {} }
    if (tmpPath) { try { fs.unlinkSync(tmpPath); } catch (_) {} }
    emit({ ev: 'error', message: 'Export error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleEdDiagnose() {
  if (!ed) { emit({ ev: 'error', message: 'Open a model in Editor first.' }); return; }
  try {
    if (ed.streaming || typeof ed.diagnose !== 'function') {
      const st = ed.state();
      emit({ ev: 'edLog', text: `[Stream Forge Diagnostics]\n${JSON.stringify({ streaming: true, tensors: (st && st.tensors && st.tensors.length) || 0, dirtyCount: (st && st.dirtyCount) || 0, metaKeys: st && st.meta ? Object.keys(st.meta).length : 0 }, null, 2)}` });
      return;
    }
    const d = ed.diagnose();
    emit({ ev: 'edLog', text: `[Diagnostics]\n${JSON.stringify(d, null, 2)}` });
  } catch (err) {
    emit({ ev: 'edLog', text: 'Diagnose error: ' + (err && err.message ? err.message : String(err)) });
  }
}

// ============================================================================
// Multi-Model & Council Handlers (multi.html full parity)
// ============================================================================
function emitMultiSlots(note) {
  const lines = multiSlots.map((s, i) => `${i + 1}. [${s.kind}] ${s.id}  (${s.detail})`);
  emit({ ev: 'multiSlots', count: multiSlots.length, text: `${note ? note + '\n' : ''}Active Slots (${multiSlots.length}):\n${lines.length ? lines.join('\n') : '  (none — click Add Model or Add External API)'}` });
}

async function handleMultiAddLocal(msg) {
  const p = String(msg.path || '').trim();
  if (!p || !fs.existsSync(p)) { emit({ ev: 'error', message: 'Model not found: ' + p }); return; }
  busy = true;
  let close = null;
  let e = null;
  let adopted = false;
  try {
    const stRes = await parseFileStreaming(p);
    close = stRes.close;
    const parsed = stRes.parsed;
    if (!parsed || !parsed.ok) { emit({ ev: 'error', message: 'Parse failed: ' + (parsed && parsed.why) }); return; }
    e = NanoJSLLM.createEngine({ gpu: false, autoBoundaryCache: true, ssdCache: { dir: cacheDir, backend: 'node-fs' } });
    const lr = await e.load(parsed, { sparseExperts: true });
    if (!lr || !lr.ok) { emit({ ev: 'error', message: 'Load failed: ' + (lr && lr.why) }); return; }
    let baseId = 'local_' + (multiSlots.length + 1) + '_' + path.basename(p).replace(/[^a-zA-Z0-9._-]/g, '').slice(0, 18);
    let id = baseId;
    let suffix = 2;
    while (multiSlots.some((s) => s.id === id)) id = `${baseId}_${suffix++}`;
    const roles = ['proposer', 'critic', 'fact_checker', 'moderator', 'specialist'];
    const role = roles[multiSlots.length % roles.length];
    mesh.addNode(id, e, { kind: 'local', role });
    council.addSeat({ id, engine: e, role, name: path.basename(p) });
    const info = e.info() || {};
    multiSlots.push({ id, kind: 'local', name: path.basename(p), eng: e, close, detail: `L=${info.L || 0} D=${info.D || 0} role=${role}` });
    adopted = true;
    emitMultiSlots(`[Added Local Slot] ${id}`);
  } catch (err) {
    emit({ ev: 'error', message: 'Multi load error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    if (!adopted) {
      if (e) { try { e.unload(); } catch (_) {} }
      if (close) { try { close(); } catch (_) {} }
    }
    busy = false;
  }
}

async function handleMultiAddExternal(msg) {
  const kind = String(msg.kind || 'openai');
  const baseId = String(msg.id || ('ext_' + (multiSlots.length + 1)));
  let id = baseId;
  let suffix = 2;
  while (multiSlots.some((s) => s.id === id)) id = `${baseId}_${suffix++}`;
  const model = String(msg.model || 'gpt-4o-mini');
  const endpoint = String(msg.url || '');
  const apiKey = String(msg.apiKey || '');
  try {
    const prov = NanoJSLLM.createExternalProvider({ kind, endpoint, model, apiKey, allowLocal: true });
    const roles = ['proposer', 'critic', 'fact_checker', 'moderator', 'specialist'];
    const role = roles[multiSlots.length % roles.length];
    mesh.addNode(id, prov, { kind: 'external', role });
    council.addSeat({ id, engine: prov, role, name: `${kind}:${model}` });
    multiSlots.push({ id, kind, name: model, eng: prov, close: () => {}, detail: `${endpoint || 'default'} role=${role}` });
    emitMultiSlots(`[Added External API] ${id} (${kind}/${model})`);
  } catch (err) {
    emit({ ev: 'error', message: 'External API error: ' + (err && err.message ? err.message : String(err)) });
  }
}

function handleMultiClear() {
  while (multiSlots.length) {
    const s = multiSlots.pop();
    try { if (s.eng && s.eng.unload) s.eng.unload(); } catch (_) {}
    try { s.close(); } catch (_) {}
  }
  mesh = NanoJSLLM.createMesh();
  council = NanoJSLLM.createModelCouncil({ layout: 'roundtable' });
  emitMultiSlots('[Cleared all multi-model slots]');
}

async function handleMultiRun(msg) {
  const mode = String(msg.mode || 'all');
  const isSsdTeam = mode === 'ssd-team' || mode === 'ssd-team-code' || mode === 'ssd-team-research' || mode === 'ssd-team-full' || mode === 'ssd-team-resume';
  if (!multiSlots.length && !(isSsdTeam && eng && eng.info())) {
    emit({ ev: 'error', message: 'Add at least 1 model slot in Multi tab (or load a model in Chat tab for SSD Agent Team).' });
    return;
  }
  const prompt = String(msg.prompt || '').trim();
  if (!prompt && mode !== 'ssd-team-resume') return;
  const maxTokens = Math.max(16, Math.min(192000, Math.floor(Number(msg.maxTokens) || 128)));
  const rounds = Math.max(1, Math.min(4, Math.floor(Number(msg.rounds) || 2)));
  const layout = String(msg.layout || 'roundtable');
  const ids = multiSlots.map((s) => s.id);
  // Set busy synchronously BEFORE any await to prevent concurrent multiClear/multiRun races
  busy = true;
  aborted = false;
  try {
    let context = '';
    if (prompt && msg.ragEnabled && rag && rag.stats().chunks > 0) {
      try {
        const hits = await rag.query(prompt, { topK: 4 });
        if (hits && hits.length) context = hits.map((h) => h.text).join('\n\n');
      } catch (_) {}
    }
    emit({ ev: 'multiLog', text: `=== Running ${mode} across ${ids.length || 1} slot(s)... ===\n` });
    if (isSsdTeam) {
      const preset = mode === 'ssd-team-code' ? 'code-dev' : (mode === 'ssd-team-research' ? 'research' : (mode === 'ssd-team-full' ? 'full-team' : 'auto'));
      const teamEngines = Object.create(null);
      for (const s of multiSlots) teamEngines[s.id] = s.eng;
      const defaultEng = multiSlots.length ? multiSlots[0].eng : eng;
      const teamSsdDir = path.join(cacheDir, 'agent-team');
      const team = NanoJSLLM.createSsdAgentTeam({
        ssdDir: teamSsdDir,
        ssdBackend: 'node-fs',
        engine: defaultEng,
        engines: teamEngines,
        workspace: ws || null,
        rag: (msg.ragEnabled && rag && rag.stats().chunks > 0) ? rag : null,
        maxActiveEngines: 1,
        swapKvToSsd: true,
        trimOnHibernate: true,
        episodicMemory: msg.episodicMemory !== false,
        bestOfN: Math.max(1, Math.min(3, Math.floor(Number(msg.bestOfN) || 1))),
        maxRepairRounds: Math.min(2, Math.max(0, rounds - 1)),
        teamPreset: preset
      });
      activeAbortCtrl = new AbortController();
      const swapLog = [];
      const hooks = {
        signal: activeAbortCtrl.signal,
        preset,
        context,
        maxTokens,
        onPhase: (p) => emit({ ev: 'progress', phase: 'ssd-team', pct: 50, message: `SSD Team: ${p.phase}${p.taskId ? ' (' + p.taskId + '/' + p.role + ')' : ''}` }),
        onAgentWake: (w) => {
          const ln = `[WAKE] ${w.agentId} (${w.role}${w.kvRestored ? ', SSD KV restored' : ''})`;
          swapLog.push(ln);
          emit({ ev: 'multiLog', text: `=== Running ${mode}... ===\n${swapLog.slice(-12).join('\n')}\n` });
        },
        onAgentHibernate: (h) => {
          const ln = `[HIBERNATE->SSD] ${h.agentId} (state ${(h.stateBytes / 1024).toFixed(1)} KB${h.kvSaved ? ', KV ' + (h.kvBytes / 1024).toFixed(1) + ' KB' : ''})`;
          swapLog.push(ln);
          emit({ ev: 'multiLog', text: `=== Running ${mode}... ===\n${swapLog.slice(-12).join('\n')}\n` });
        }
      };
      let res = null;
      if (mode === 'ssd-team-resume') {
        const runs = (await team.listRuns()) || [];
        const typedId = String(msg.runId || prompt || '').trim();
        const fallbackRun = runs.find((r) => r && r.status !== 'done') || runs[0] || null;
        const targetId = typedId || (fallbackRun ? fallbackRun.runId : '');
        if (!targetId) {
          emit({ ev: 'multiOut', text: '[SSD Agent Team] No saved runs found on SSD.\n' });
          return;
        }
        res = await team.resume(targetId, hooks);
      } else {
        res = await team.run(prompt, hooks);
      }
      activeAbortCtrl = null;
      if (!res || (res.ok === false && !res.aborted)) {
        emit({ ev: 'error', message: 'SSD Agent Team failed: ' + ((res && (res.why || res.error)) || 'unknown_error') });
        return;
      }
      // Single-pass workspace listing + atomic diff-only disk flush back to wsRootDir
      if (ws && wsRootDir && !aborted && !(res && res.aborted)) {
        const listing = listWorkspacePaths();
        const fl = await flushWorkspaceDiffsToDisk(listing);
        if (fl.errors.length) {
          emit({ ev: 'wsLog', text: '[SSD Team Disk Flush Warnings]\n' + fl.errors.join('\n') + '\n' });
        }
        emit({ ev: 'wsList', dir: wsRootDir, count: listing.length, files: listing.join('\n') });
      }
      const tel = (res && res.telemetry) || {};
      let out = `=== SSD Agent Team (${preset}, runId=${res && res.runId ? res.runId : '-'}, ${res && res.ms ? res.ms : 0} ms) ===\n`;
      out += `SSD Backend: ${tel.backend || 'node-fs'} | Swaps: ${tel.ssdSwaps || 0} (KV saved: ${tel.kvSwaps || 0}, restored: ${tel.kvRestores || 0}) | SSD Write: ${((tel.ssdBytesWritten || 0) / 1024).toFixed(1)} KB | Peak RAM: ${((tel.peakRamBytes || 0) / 1024).toFixed(1)} KB | MemHits: ${tel.episodicHits || 0}\n`;
      if (res && Array.isArray(res.tasks)) {
        out += '\n--- Task DAG ---\n';
        for (const tk of res.tasks) {
          out += `[${String(tk.status || '').toUpperCase()}] ${tk.id} (${tk.role}): ${tk.title}\n`;
          if (tk.resultSummary) out += `  ${tk.resultSummary.slice(0, 320)}\n`;
        }
      }
      if (swapLog.length) {
        out += '\n--- SSD Paging Timeline ---\n' + swapLog.slice(-16).join('\n') + '\n';
      }
      if (res && res.verification) {
        const v = res.verification;
        out += `\n--- Consensus: ${v.consensusLevel} | Confidence: ${(v.confidence * 100).toFixed(0)}% | Hallucination Risk: ${(v.hallucinationRisk * 100).toFixed(0)}% ---\n`;
      }
      if (res && res.synthesis) out += `\n[Lead Synthesis]\n${res.synthesis}\n`;
      if (res && res.aborted) out += `\n[Paused & Saved to SSD: ${res.runId}]\n`;
      emit({ ev: 'multiOut', text: out });
    } else if (mode === 'council') {
      if (council.setLayout) council.setLayout(layout);
      const res = await council.discuss(prompt, {
        rounds,
        context,
        maxTokens,
        onPhase: (p) => emit({ ev: 'progress', phase: 'council', pct: 50, message: `Council ${p.phase} (round ${p.round || 1}/${p.totalRounds || rounds})` }),
      });
      const v = res && res.verification;
      let out = `=== Council (${layout}, ${rounds} rounds) ===\n`;
      if (res && Array.isArray(res.transcript)) {
        for (const t of res.transcript) out += `\n[${t.seatId || t.id} | ${t.role || ''}]\n${t.text || ''}\n`;
      }
      if (v) out += `\n--- Consensus: ${v.consensusLevel} | Confidence: ${(v.confidence * 100).toFixed(0)}% | Hallucination Risk: ${(v.hallucinationRisk * 100).toFixed(0)}% ---\n`;
      if (res && res.synthesis) out += `\n[Synthesis]\n${res.synthesis}\n`;
      emit({ ev: 'multiOut', text: out });
    } else if (mode === 'pipeline' && ids.length >= 2) {
      const r = await mesh.pipeline(ids, context ? (context + '\n\n' + prompt) : prompt, { max_tokens: maxTokens });
      let out = '=== Pipeline Result ===\n';
      const steps = (r && (r.steps || r.stages)) || [];
      if (steps.length) {
        for (const st of steps) out += `\n[${st.id}${st.role ? ' | ' + st.role : ''}] (${Number(st.ms || 0).toFixed(0)} ms)\n${st.content || st.text || ''}\n`;
      } else {
        out += String((r && r.output) || JSON.stringify(r, null, 2));
      }
      emit({ ev: 'multiOut', text: out });
    } else if (mode === 'debate' && ids.length >= 2) {
      const r = await mesh.debate(ids[0], ids[1], prompt, { rounds, max_tokens: maxTokens });
      let out = `=== Debate (${ids[0]} vs ${ids[1]}) ===\n`;
      if (r && Array.isArray(r.transcript)) {
        for (const t of r.transcript) out += `\n[Round ${t.round || 1} | ${t.id}] (${Number(t.ms || 0).toFixed(0)} ms)\n${t.content || t.text || ''}\n`;
      }
      if (r && r.final) out += `\n--- Final ---\n${r.final}\n`;
      emit({ ev: 'multiOut', text: out });
    } else if (mode === 'ensemble' && ids.length >= 2) {
      const q = context ? (context + '\n\n' + prompt) : prompt;
      const r = await mesh.ensemble(ids, { messages: [{ role: 'user', content: q }], max_tokens: maxTokens, temperature: 0 }, {});
      let out = '=== Ensemble ===\n';
      if (r && Array.isArray(r.results)) {
        for (const it of r.results) out += `\n[${it.id}${it.role ? ' | ' + it.role : ''}] (${Number(it.ms || 0).toFixed(0)} ms)\n${it.content || it.text || ''}\n`;
      }
      if (r && r.judged) out += `\n--- Judged ---\n${typeof r.judged === 'string' ? r.judged : (r.judged.content || JSON.stringify(r.judged))}\n`;
      emit({ ev: 'multiOut', text: out });
    } else {
      // Parallel All
      const q = context ? (context + '\n\n' + prompt) : prompt;
      const results = await Promise.all(ids.map(async (id) => {
        const t0 = performance.now();
        const r = await mesh.ask(id, { messages: [{ role: 'user', content: q }], max_tokens: maxTokens, temperature: 0 });
        const ms = performance.now() - t0;
        const txt = (r && (r.content || r.text || (r.choices && r.choices[0] && r.choices[0].message && r.choices[0].message.content))) || '';
        return `[${id}] (${ms.toFixed(0)} ms)\n${txt}`;
      }));
      emit({ ev: 'multiOut', text: '=== Parallel All ===\n\n' + results.join('\n\n---\n\n') });
    }
  } catch (err) {
    emit({ ev: 'error', message: 'Multi run error: ' + (err && err.message ? err.message : String(err)) });
  } finally {
    activeAbortCtrl = null;
    busy = false;
  }
}

async function handleStats(msg) {
  try {
    let ssd = null;
    let ctx = null;
    if (eng && eng.info()) {
      try { ssd = await eng.ssdCacheStats(); } catch (_) {}
      try { ctx = eng.contextStats(); } catch (_) {}
    }
    const mem = process.memoryUsage();
    const rSt = rag.stats();
    emit({
      ev: 'stats',
      id: msg.id || 0,
      version: pkgVersion,
      cpus: os.cpus().length,
      rssMB: Number((mem.rss / 1048576).toFixed(1)),
      heapMB: Number((mem.heapUsed / 1048576).toFixed(1)),
      loaded: Boolean(eng && eng.info()),
      modelPath: currentPath,
      routing: currentRouting,
      kvQuant: currentKvQuant,
      vision: visionLoaded,
      draft: draftLoaded,
      ragDocs: ragDocIds.size,
      ragChunks: rSt.chunks,
      ctxUsed: ctx ? Number(ctx.usedTokens || 0) : 0,
      ctxMax: ctx ? Number(ctx.maxCtx || 0) : 0,
      ssdFiles: ssd ? Number(ssd.cacheFiles || 0) : 0,
      ssdBytes: ssd ? Number(ssd.cacheTotalBytes || 0) : 0,
    });
  } catch (err) {
    emit({ ev: 'error', id: msg.id || 0, message: 'Stats error: ' + (err && err.message ? err.message : String(err)) });
  }
}

// ============================================================================
// NDJSON Command Dispatch Loop
// ============================================================================
const pendingQueue = [];
const QUEUEABLE_CMDS = new Set(['loadVision', 'loadDraft', 'loraLoad', 'loraClear', 'ragAddFiles', 'ragAddFolder', 'reset']);
function drainPendingQueue() {
  if (busy || !pendingQueue.length) return;
  const nextMsg = pendingQueue.shift();
  setImmediate(() => dispatchMessage(nextMsg));
}
async function wrapQueued(fn) {
  try { await fn(); } finally { drainPendingQueue(); }
}

function dispatchMessage(msg) {
  try {
    const cmd = String(msg.cmd || '');
    if (cmd === 'abort') {
      aborted = true;
      pendingQueue.length = 0;
      if (activeAbortCtrl) { try { activeAbortCtrl.abort(); } catch (_) {} }
      if (eng) { try { eng.abort(); } catch (_) {} }
      for (const slot of multiSlots) {
        try { if (slot.eng && typeof slot.eng.abort === 'function') slot.eng.abort(); } catch (_) {}
      }
      emit({ ev: 'aborted', id: msg.id || 0 });
      return;
    }
    if (cmd === 'quit') {
      unloadCurrent();
      closeEditorFds();
      handleMultiClear();
      emit({ ev: 'bye' });
      process.exit(0);
    }
    // Read-only commands allowed even while busy
    if (cmd === 'stats') { handleStats(msg); return; }
    if (cmd === 'wsRead') { handleWsRead(msg); return; }
    if (cmd === 'wsExportZip') { handleWsExportZip(msg); return; }
    if (cmd === 'edTensorInfo') { handleEdTensorInfo(msg); return; }
    if (cmd === 'footprint') { handleFootprint(msg); return; }

    // All mutating or long-running commands require idle engine (queue small companion bursts cleanly)
    if (busy) {
      if (QUEUEABLE_CMDS.has(cmd) && pendingQueue.length < 16) {
        pendingQueue.push(msg);
        return;
      }
      emit({ ev: 'error', id: msg.id || 0, message: 'Engine is busy; click Stop first.' });
      return;
    }
    if (cmd === 'edDiagnose') { handleEdDiagnose(); return; }
    if (cmd === 'reset') {
      if (eng) { try { eng.reset(); } catch (_) {} }
      emit({ ev: 'reset', id: msg.id || 0 });
      drainPendingQueue();
      return;
    }
    if (cmd === 'ragClear') {
      rag.clear(); ragDocIds.clear();
      emit({ ev: 'rag', docs: 0, chunks: 0, added: 0, message: 'RAG cleared.' });
      drainPendingQueue();
      return;
    }
    if (cmd === 'ragAddFiles') {
      const ps = Array.isArray(msg.paths) ? msg.paths : (msg.path ? [String(msg.path)] : []);
      wrapQueued(() => handleRagAdd(ps));
      return;
    }
    if (cmd === 'ragAddFolder') {
      const out = [];
      if (msg.dir) collectTextFiles(String(msg.dir), out, 0, 200);
      wrapQueued(() => handleRagAdd(out));
      return;
    }
    if (cmd === 'wsOpen') { wrapQueued(() => handleWsOpen(msg)); return; }
    if (cmd === 'wsWrite') { wrapQueued(() => handleWsWrite(msg)); return; }
    if (cmd === 'wsUndo') { wrapQueued(() => handleWsUndo()); return; }
    if (cmd === 'wsRunJs') { wrapQueued(() => handleWsRunJs(msg)); return; }
    if (cmd === 'wsIndex') { wrapQueued(() => handleWsIndex()); return; }
    if (cmd === 'edOp') { wrapQueued(() => handleEdOp(msg)); return; }
    if (cmd === 'multiAddExternal') { wrapQueued(() => handleMultiAddExternal(msg)); return; }
    if (cmd === 'multiClear') { handleMultiClear(); drainPendingQueue(); return; }
    if (cmd === 'compact') { wrapQueued(() => handleCompact(msg)); return; }
    if (cmd === 'trim') { wrapQueued(() => handleTrim(msg)); return; }
    if (cmd === 'load') wrapQueued(() => handleLoad(msg));
    else if (cmd === 'loadUrl') wrapQueued(() => handleLoadUrl(msg));
    else if (cmd === 'loadVision') wrapQueued(() => handleLoadVision(msg));
    else if (cmd === 'loadDraft') wrapQueued(() => handleLoadDraft(msg));
    else if (cmd === 'chat') wrapQueued(() => handleChat(msg));
    else if (cmd === 'hotpack') wrapQueued(() => handleHotPack(msg));
    else if (cmd === 'wsAgent') wrapQueued(() => handleWsAgent(msg));
    else if (cmd === 'edLoad') wrapQueued(() => handleEdLoad(msg));
    else if (cmd === 'edRequant') wrapQueued(() => handleEdRequant(msg));
    else if (cmd === 'edMerge') wrapQueued(() => handleEdMerge(msg));
    else if (cmd === 'edLora') wrapQueued(() => handleEdLora(msg));
    else if (cmd === 'edApplyLoRA') wrapQueued(() => handleEdApplyLoRA(msg));
    else if (cmd === 'edExtractLoRA') wrapQueued(() => handleEdExtractLoRA(msg));
    else if (cmd === 'edImatrix') wrapQueued(() => handleEdImatrix(msg));
    else if (cmd === 'edAbliterate') wrapQueued(() => handleEdAbliterate(msg));
    else if (cmd === 'edFrankenmerge') wrapQueued(() => handleEdFrankenmerge(msg));
    else if (cmd === 'edExport') wrapQueued(() => handleEdExport(msg));
    else if (cmd === 'loraLoad') wrapQueued(() => handleLoraLoad(msg));
    else if (cmd === 'loraClear') { handleLoraClear(); drainPendingQueue(); }
    else if (cmd === 'multiTeamList') {
      wrapQueued(async () => {
        busy = true;
        try {
          const teamSsdDir = path.join(cacheDir, 'agent-team');
          const team = NanoJSLLM.createSsdAgentTeam({ ssdDir: teamSsdDir, ssdBackend: 'node-fs' });
          const runs = await team.listRuns();
          const lines = (runs || []).map((r) => `[${r.status}] ${r.runId} (${r.tasksDone}/${r.tasksTotal}) ${r.goal || ''}`);
          emit({ ev: 'multiOut', text: lines.length ? ('=== Saved SSD Agent Team Runs ===\n' + lines.join('\n') + '\n') : 'No saved SSD Agent Team runs.\n' });
        } catch (err) {
          emit({ ev: 'error', message: String(err) });
        } finally {
          busy = false;
        }
      });
    } else if (cmd === 'multiTeamDelete') {
      const delId = String(msg.runId || '').trim();
      if (!delId) {
        emit({ ev: 'error', message: 'multiTeamDelete requires a non-empty runId.' });
      } else {
        wrapQueued(async () => {
          busy = true;
          try {
            const teamSsdDir = path.join(cacheDir, 'agent-team');
            const team = NanoJSLLM.createSsdAgentTeam({ ssdDir: teamSsdDir, ssdBackend: 'node-fs' });
            const r = await team.deleteRun(delId);
            emit({ ev: 'info', message: `Deleted SSD Team run ${r.runId} (${r.removed} blobs)` });
          } catch (err) {
            emit({ ev: 'error', message: String(err) });
          } finally {
            busy = false;
          }
        });
      }
    } else if (cmd === 'multiAddLocal') wrapQueued(() => handleMultiAddLocal(msg));
    else if (cmd === 'multiRun') wrapQueued(() => handleMultiRun(msg));
    else if (cmd === 'multiTeamResume') wrapQueued(() => handleMultiRun(Object.assign({}, msg, { mode: 'ssd-team-resume' })));
    else emit({ ev: 'error', id: msg.id || 0, message: 'Unknown command: ' + cmd });
  } catch (err) {
    emit({ ev: 'error', message: 'Dispatch error: ' + (err && err.message ? err.message : String(err)) });
  }
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  const s = line.trim();
  if (!s) return;
  let msg;
  try {
    msg = JSON.parse(s);
  } catch (_) {
    emit({ ev: 'error', message: 'Invalid JSON command' });
    return;
  }
  if (!msg || typeof msg !== 'object') {
    emit({ ev: 'error', message: 'Invalid JSON command payload' });
    return;
  }
  dispatchMessage(msg);
});

process.on('unhandledRejection', (err) => {
  try { process.stderr.write('[daemon unhandledRejection] ' + (err && err.stack ? err.stack : String(err)) + '\n'); } catch (_) {}
});
rl.on('close', () => { unloadCurrent(); closeEditorFds(); handleMultiClear(); process.exit(0); });
process.on('exit', () => { try { closeCurrentFds(); } catch (_) {} try { closeEditorFds(); } catch (_) {} });

const simd = typeof NanoJSLLM.simdInfo === 'function' ? NanoJSLLM.simdInfo() : null;
emit({
  ev: 'ready',
  version: pkgVersion,
  runtimeDir,
  cpus: os.cpus().length,
  wasmSimd: Boolean(simd && simd.supported),
  kernels: simd && Array.isArray(simd.kernels) ? simd.kernels.length : 0,
});
