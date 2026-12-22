// NanoJSLLM Multi-Layer Ed25519 Attribution & Provenance Tool
// Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
// Zero-dependency passive ASCII watermarking (no invisible characters, no runtime code).
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import NanoJSLLM from '../index.mjs';

const AUTHORS = ['kk9287lo', 'Phoenix_APT'];
const FORMAT = 'nanojsllm-provenance-v1';
const MODEL_FORMAT = 'nanojsllm-model-provenance-v1';
const DOMAIN = Buffer.from('nanojsllm:provenance:v1\0', 'utf8');
const MODEL_TARGETS = [
  'model/js-nano.q4_0.gguf',
  'model/js-nano.q8_0.gguf',
  'model/js-nano.safetensors'
];
const MODEL_ACROSTIC = [
  'Kernel-ready compact multi-OS CLI weights.',
  'KV-friendly layout for instant browser startup.',
  '9x faster parsing via zero-copy views.',
  '2 formats (GGUF & Safetensors) supported.',
  '8-bit & 4-bit quantized blocks preserved.',
  '7 security checks guard every tensor header.',
  'Lightweight 5.4M-param Transformer architecture.',
  'Open-source MPL-2.0 release for local inference.',
  'Portable across Browser, Worker, and Node.js.',
  'Hardware-aware dynamic memory scaling.',
  'Offline-first execution without external deps.',
  'Engineered for deterministic reproducible logits.',
  'Native byte-level BPE tokenizer included.',
  'Integrity-checked via Ed25519 provenance.',
  'XSS-safe & CSP-hardened studio compatible.',
  'Auditable single-file pure JS runtime.',
  'Practical Windows/Linux/macOS CLI guidance.',
  'Tested against reference FP32 logits.'
].join(' ');
const TARGETS = [
  'nanojsllm.js',
  'i18n.js',
  'index.mjs',
  'index.d.ts',
  'bin/nanojsllm.mjs',
  'index.html',
  'chat.html',
  'editor.html',
  'multi.html',
  'embed.html',
  'embed-kit.js',
  'examples/browser-demo.html',
  'examples/node-demo.js',
  'test/nanojsllm.test.js',
  'src/runtime.js',
  'src/quant.js',
  'src/parser.js',
  'src/engine.js',
  'src/editor.js',
  'src/mesh.js',
  'src/esm/parser.mjs',
  'src/esm/quant.mjs',
  'src/esm/engine.mjs',
  'src/esm/editor.mjs',
  'src/esm/mesh.mjs',
  'scripts/build.mjs',
  'scripts/build-bundles.mjs',
  'scripts/bench.mjs',
  'scripts/watermark.mjs'
];

const B32_ALPHA = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ234567';
function toBase32(buf) {
  let bits = 0, val = 0, out = '';
  for (const b of buf) {
    val = (val << 8) | b;
    bits += 8;
    while (bits >= 5) { out += B32_ALPHA[(val >>> (bits - 5)) & 31]; bits -= 5; }
  }
  if (bits > 0) out += B32_ALPHA[(val << (5 - bits)) & 31];
  return out;
}
function fromBase32(str) {
  let bits = 0, val = 0;
  const out = [];
  for (const ch of str.toUpperCase()) {
    const idx = B32_ALPHA.indexOf(ch);
    if (idx < 0) continue;
    val = (val << 5) | idx;
    bits += 5;
    if (bits >= 8) { out.push((val >>> (bits - 8)) & 0xff); bits -= 8; }
  }
  return Buffer.from(out);
}

function canonical(obj) {
  if (Array.isArray(obj)) return '[' + obj.map(canonical).join(',') + ']';
  if (obj && typeof obj === 'object') {
    return '{' + Object.keys(obj).sort().map((k) => JSON.stringify(k) + ':' + canonical(obj[k])).join(',') + '}';
  }
  return JSON.stringify(obj);
}

function sha256Hex(buf) {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function stripExisting(text, ext) {
  if (ext === '.html') {
    return text
      .replace(/  <!-- NJWM1\|[^|]+\|ENDNJWM1 -->\r?\n/g, '')
      .replace(/  <meta name="x-nanojsllm-provenance" content="[^"]*">\r?\n/g, '')
      .replace(/  <template data-nj-wm="1">[^<]*<\/template>\r?\n/g, '')
      .replace(/ data-nj-wm="[^"]*"/g, '');
  }
  return text.replace(/\r?\n\/\* NJFP1\.[A-Za-z0-9_-]+ \*\/\r?\n?/g, '');
}

function signClaim(privKey, pubHex, buildId, relFile, cleanText) {
  const payload = {
    authors: AUTHORS,
    build_id: buildId,
    content_sha256: sha256Hex(Buffer.from(cleanText, 'utf8')),
    file: relFile,
    format: FORMAT,
    public_key: pubHex
  };
  const msg = Buffer.concat([DOMAIN, Buffer.from(canonical(payload), 'utf8')]);
  const sigHex = crypto.sign(null, msg, privKey).toString('hex');
  return { ...payload, signature: sigHex };
}

function verifyClaim(claim, expectedPubHex, expectedFormat = FORMAT) {
  if (!claim || claim.format !== expectedFormat) return { ok: false, why: 'format' };
  if (expectedPubHex && claim.public_key !== expectedPubHex) return { ok: false, why: 'pubkey' };
  if (!Array.isArray(claim.authors) || claim.authors.join(',') !== AUTHORS.join(',')) return { ok: false, why: 'authors' };
  const { signature, ...payload } = claim;
  if (typeof signature !== 'string' || !/^[0-9a-f]{128}$/.test(signature)) return { ok: false, why: 'sig_format' };
  const spkiPrefix = Buffer.from('302a300506032b6570032100', 'hex');
  const pubKey = crypto.createPublicKey({ key: Buffer.concat([spkiPrefix, Buffer.from(claim.public_key, 'hex')]), format: 'der', type: 'spki' });
  const msg = Buffer.concat([DOMAIN, Buffer.from(canonical(payload), 'utf8')]);
  const ok = crypto.verify(null, msg, pubKey, Buffer.from(signature, 'hex'));
  return { ok, why: ok ? 'ok' : 'invalid_sig' };
}

function hashModelTensors(parsed) {
  const h = crypto.createHash('sha256');
  const sorted = parsed.tensors.slice().sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
  for (const t of sorted) {
    h.update(t.name + '|' + t.dtype + '|' + t.shape.join(',') + '\0');
    h.update(parsed.u8.subarray(t.off, t.off + t.nbytes));
  }
  return h.digest('hex');
}

function applyAll(rootDir) {
  const { publicKey, privateKey } = crypto.generateKeyPairSync('ed25519');
  const spki = publicKey.export({ format: 'der', type: 'spki' });
  const pubHex = spki.subarray(spki.length - 32).toString('hex');
  const buildId = crypto.randomBytes(16).toString('hex');
  const manifest = { format: FORMAT, authors: AUTHORS, build_id: buildId, public_key: pubHex, files: {} };

  for (const rel of TARGETS) {
    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) continue;
    const ext = path.extname(rel).toLowerCase();
    const raw = fs.readFileSync(abs, 'utf8');
    const clean = stripExisting(raw, ext);
    const claim = signClaim(privateKey, pubHex, buildId, rel, clean);
    const claimBuf = Buffer.from(canonical(claim), 'utf8');
    const b64u = claimBuf.toString('base64url');
    const hex = claimBuf.toString('hex');
    const b32 = toBase32(claimBuf);

    let out = clean;
    let layers = 0;
    if (ext === '.html') {
      // Multi-layer ASCII passive carriers (zero invisible chars, zero runtime code)
      // 1. html data attribute (base64url)
      out = out.replace(/<html([^>]*)>/i, `<html$1 data-nj-wm="NJWM1|b64:${b64u}|ENDNJWM1">`);
      layers++;
      // 2. head meta tag (base64url) + head end comment (hex)
      out = out.replace(/<\/head>/i, `  <meta name="x-nanojsllm-provenance" content="NJWM1|b64:${b64u}|ENDNJWM1">\n  <!-- NJWM1|hex:${hex}|ENDNJWM1 -->\n</head>`);
      layers += 2;
      // 3. body inert template (base32) + body end comment (base64url)
      out = out.replace(/<\/body>/i, `  <template data-nj-wm="1">NJWM1|b32:${b32}|ENDNJWM1</template>\n  <!-- NJWM1|b64:${b64u}|ENDNJWM1 -->\n</body>`);
      layers += 2;
    } else {
      // JS / MJS passive ASCII signed provenance comment
      out = clean + `\n/* NJFP1.${b64u} */\n`;
      layers = 1;
    }
    fs.writeFileSync(abs, out, 'utf8');
    manifest.files[rel] = { content_sha256: claim.content_sha256, layers };
  }

  manifest.models = {};
  for (const rel of MODEL_TARGETS) {
    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) continue;
    const parsed = NanoJSLLM.parse(fs.readFileSync(abs));
    if (!parsed.ok) { console.error('Model parse failed:', rel, parsed.why); process.exit(1); }
    const tensorSha = hashModelTensors(parsed);
    const payload = {
      authors: AUTHORS,
      build_id: buildId,
      file: rel,
      format: MODEL_FORMAT,
      public_key: pubHex,
      tensor_sha256: tensorSha
    };
    const msg = Buffer.concat([DOMAIN, Buffer.from(canonical(payload), 'utf8')]);
    const sigHex = crypto.sign(null, msg, privateKey).toString('hex');
    const claim = { ...payload, signature: sigHex };
    const claimBuf = Buffer.from(canonical(claim), 'utf8');
    const b64u = claimBuf.toString('base64url');
    const hex = claimBuf.toString('hex');
    const b32 = toBase32(claimBuf);

    const ed = NanoJSLLM.openEditor(parsed);
    const isGguf = rel.endsWith('.gguf');
    if (isGguf) {
      ed.setMeta('general.maker', 'NanoJSLLM (kk9287lo / Phoenix_APT)');
      ed.setMeta('general.author', 'kk9287lo (Phoenix_APT)');
      ed.setMeta('general.description', MODEL_ACROSTIC);
      ed.setMeta('general.provenance.b64', `NJWM1|b64:${b64u}|ENDNJWM1`);
      ed.setMeta('general.provenance.hex', `NJWM1|hex:${hex}|ENDNJWM1`);
      ed.setMeta('general.provenance.b32', `NJWM1|b32:${b32}|ENDNJWM1`);
      ed.setMeta('general.provenance.build_id', buildId);
      ed.setMeta('general.provenance.public_key', pubHex);
      ed.setMeta('general.provenance.signature', sigHex);
    } else {
      ed.setMeta('maker', 'NanoJSLLM (kk9287lo / Phoenix_APT)');
      ed.setMeta('author', 'kk9287lo (Phoenix_APT)');
      ed.setMeta('note', MODEL_ACROSTIC);
      ed.setMeta('provenance_b64', `NJWM1|b64:${b64u}|ENDNJWM1`);
      ed.setMeta('provenance_hex', `NJWM1|hex:${hex}|ENDNJWM1`);
      ed.setMeta('provenance_b32', `NJWM1|b32:${b32}|ENDNJWM1`);
      ed.setMeta('provenance_build_id', buildId);
      ed.setMeta('provenance_public_key', pubHex);
      ed.setMeta('provenance_signature', sigHex);
    }
    const exp = isGguf ? ed.exportGGUF() : ed.exportSafetensors();
    if (!exp.ok) { console.error('Model export failed:', rel, exp.why); process.exit(1); }
    fs.writeFileSync(abs, exp.u8);
    manifest.models[rel] = { tensor_sha256: tensorSha, layers: 3 };
  }

  fs.writeFileSync(path.join(rootDir, 'PROVENANCE.json'), JSON.stringify(manifest, null, 2) + '\n', 'utf8');
  console.log(`Stamped ${Object.keys(manifest.files).length} source files + ${Object.keys(manifest.models).length} models (Ed25519 pubkey: ${pubHex.slice(0, 16)}..., build: ${buildId})`);
}

function verifyAll(rootDir) {
  const provPath = path.join(rootDir, 'PROVENANCE.json');
  if (!fs.existsSync(provPath)) { console.error('Missing PROVENANCE.json'); process.exit(1); }
  const manifest = JSON.parse(fs.readFileSync(provPath, 'utf8'));
  const pubHex = manifest.public_key;
  let totalLayers = 0;

  for (const [rel, meta] of Object.entries(manifest.files)) {
    const abs = path.join(rootDir, rel);
    const ext = path.extname(rel).toLowerCase();
    const raw = fs.readFileSync(abs, 'utf8');
    const clean = stripExisting(raw, ext);
    const actualHash = sha256Hex(Buffer.from(clean, 'utf8'));
    if (actualHash !== meta.content_sha256) {
      console.error(`Content hash mismatch in ${rel}`);
      process.exit(1);
    }

    const found = [];
    if (ext === '.html') {
      const re = /NJWM1\|(b64|hex|b32):([A-Za-z0-9_-]+)\|ENDNJWM1/g;
      let m;
      while ((m = re.exec(raw)) !== null) {
        const [, enc, body] = m;
        const buf = enc === 'b64' ? Buffer.from(body, 'base64url') : enc === 'hex' ? Buffer.from(body, 'hex') : fromBase32(body);
        found.push(JSON.parse(buf.toString('utf8')));
      }
    } else {
      const re = /\/\* NJFP1\.([A-Za-z0-9_-]+) \*\//g;
      let m;
      while ((m = re.exec(raw)) !== null) {
        found.push(JSON.parse(Buffer.from(m[1], 'base64url').toString('utf8')));
      }
    }

    if (found.length < meta.layers) {
      console.error(`Missing watermark layers in ${rel}: expected ${meta.layers}, found ${found.length}`);
      process.exit(1);
    }
    for (const claim of found) {
      const res = verifyClaim(claim, pubHex);
      if (!res.ok || claim.file !== rel || claim.content_sha256 !== actualHash) {
        console.error(`Invalid Ed25519 watermark in ${rel}: ${res.why}`);
        process.exit(1);
      }
    }
    totalLayers += found.length;
  }

  let modelLayers = 0;
  for (const [rel, meta] of Object.entries(manifest.models || {})) {
    const abs = path.join(rootDir, rel);
    if (!fs.existsSync(abs)) { console.error(`Missing model ${rel}`); process.exit(1); }
    const parsed = NanoJSLLM.parse(fs.readFileSync(abs));
    if (!parsed.ok) { console.error(`Parse failed for model ${rel}: ${parsed.why}`); process.exit(1); }
    const actualTensorSha = hashModelTensors(parsed);
    if (actualTensorSha !== meta.tensor_sha256) {
      console.error(`Model tensor hash mismatch in ${rel}`);
      process.exit(1);
    }
    const isGguf = rel.endsWith('.gguf');
    const keys = isGguf
      ? [['b64', 'general.provenance.b64'], ['hex', 'general.provenance.hex'], ['b32', 'general.provenance.b32']]
      : [['b64', 'provenance_b64'], ['hex', 'provenance_hex'], ['b32', 'provenance_b32']];
    for (const [enc, key] of keys) {
      const val = String(parsed.meta[key] || '');
      const m = new RegExp(`^NJWM1\\|${enc}:([A-Za-z0-9_-]+)\\|ENDNJWM1$`).exec(val);
      if (!m) { console.error(`Missing model watermark layer ${key} in ${rel}`); process.exit(1); }
      const buf = enc === 'b64' ? Buffer.from(m[1], 'base64url') : enc === 'hex' ? Buffer.from(m[1], 'hex') : fromBase32(m[1]);
      const claim = JSON.parse(buf.toString('utf8'));
      const res = verifyClaim(claim, pubHex, MODEL_FORMAT);
      if (!res.ok || claim.file !== rel || claim.tensor_sha256 !== actualTensorSha) {
        console.error(`Invalid Ed25519 model watermark in ${rel} (${key}): ${res.why}`);
        process.exit(1);
      }
      modelLayers++;
    }
  }
  console.log(`Verified ${Object.keys(manifest.files).length} files (${totalLayers} layers) + ${Object.keys(manifest.models || {}).length} models (${modelLayers} layers) for ${manifest.authors.join(' & ')}!`);
}

const cmd = process.argv[2] || 'verify';
const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
if (cmd === 'apply') applyAll(rootDir);
else verifyAll(rootDir);

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJkYWE3Y2Q5YTcwNTlhYTYyZWJmM2Y0M2EwN2U4NzZjZSIsImNvbnRlbnRfc2hhMjU2IjoiZjk2MzE5NTZjZmQ2YWQwNTk4YjQ2MDc2OWNmZTg1NjM3Y2Y1NmEyOWEwYTRmZmU4MDg5NjA0ZjVkMmFjMDhkMSIsImZpbGUiOiJzY3JpcHRzL3dhdGVybWFyay5tanMiLCJmb3JtYXQiOiJuYW5vanNsbG0tcHJvdmVuYW5jZS12MSIsInB1YmxpY19rZXkiOiJhY2UwN2FjN2UzNGE4NTcyNmUxZTg5ODZjMjYzYmNhOWJlYTMwYTY4ODUzMWM5M2QzODM2MjFmZDcyZWFhOThhIiwic2lnbmF0dXJlIjoiNGU3MTFmYzgyNmQzMmNlZWQyMWI4NWRjMjRjZTRiYjNhNjY1NDMxMmRmYjRjNWQ3ZjE4YzE1MTAzOWQyZjFhMzBjMTdiNDUxMWRhNWRjNWJjYjFjODAzY2ZlNDQ3MDA3Y2ZjZGQwN2FmMjU1MjcxMzc4YjNkYjQzNGRiZmIxMDMifQ */
