#!/usr/bin/env node
// NanoJSLLM Offline Single-File HTML Bundle Builder
// Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
// Generates self-contained NanoJSLLM-all.html and NanoJSLLM-chat.html with latest
// i18n.js, nanojsllm.js, and inlined base64 favicon (zero external file dependencies).
import fs from 'node:fs';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const stripJsWm = (s) => s.replace(/\r?\n\/\* NJFP1\.[A-Za-z0-9_-]+ \*\/\r?\n?/g, '');
const stripHtmlWm = (s) => s
  .replace(/  <!-- NJWM1\|[^|]+\|ENDNJWM1 -->\r?\n/g, '')
  .replace(/  <meta name="x-nanojsllm-provenance" content="[^"]*">\r?\n/g, '')
  .replace(/  <template data-nj-wm="1">[^<]*<\/template>\r?\n/g, '')
  .replace(/ data-nj-wm="[^"]*"/g, '');
const escScript = (s) => s.replace(/<\/script/gi, '<\\/script');

const i18nJs = escScript(stripJsWm(fs.readFileSync(path.join(ROOT, 'i18n.js'), 'utf8')));
const nanoJs = escScript(stripJsWm(fs.readFileSync(path.join(ROOT, 'nanojsllm.js'), 'utf8')));
const favPath = path.join(ROOT, 'assets', 'favicon.png');
const favDataUri = fs.existsSync(favPath)
  ? ('data:image/png;base64,' + fs.readFileSync(favPath).toString('base64'))
  : null;

const PAIRS = [
  ['index.html', 'NanoJSLLM-all.html'],
  ['chat.html', 'NanoJSLLM-chat.html']
];

for (const [srcRel, dstRel] of PAIRS) {
  let html = stripHtmlWm(fs.readFileSync(path.join(ROOT, srcRel), 'utf8'));
  if (!/data-nj-offline=/i.test(html)) {
    html = html.replace(/<html([^>]*)>/i, '<html$1 data-nj-offline="1">');
  }
  if (favDataUri) {
    html = html.replace(/\.\/assets\/favicon\.png/g, favDataUri);
  }
  if (!html.includes('<script src="./i18n.js"></script>') || !html.includes('<script src="./nanojsllm.js"></script>')) {
    throw new Error(`Expected script tags not found in ${srcRel}`);
  }
  html = html.replace('<script src="./i18n.js"></script>', () => '<script>\n' + i18nJs + '\n  </script>');
  html = html.replace('<script src="./nanojsllm.js"></script>', () => '<script>\n' + nanoJs + '\n  </script>');
  const dstAbs = path.join(ROOT, dstRel);
  fs.writeFileSync(dstAbs, html, 'utf8');
  console.log(`Built ${dstRel} from ${srcRel} (${Buffer.byteLength(html)} bytes)`);
}

const tinyModel = path.join(ROOT, 'model', 'js-nano.q4_0.gguf');
if (fs.existsSync(tinyModel)) {
  const standaloneOut = path.join(ROOT, 'NanoJSLLM-standalone.html');
  execFileSync(process.execPath, [
    path.join(ROOT, 'bin', 'nanojsllm.mjs'),
    'pack',
    tinyModel,
    standaloneOut,
    '--title',
    'NanoJSLLM Offline AI'
  ], { cwd: ROOT, stdio: 'inherit' });
}

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiI3ODA0NzhmYWFhYmVlMDI5NzE2OGU5NThkMzJlYzUwNSIsImNvbnRlbnRfc2hhMjU2IjoiYmJkOGQ1OWJlMDFjYTk5NGNmNWFlMzg0MTUxM2UzOGI3NzlhNWFhNGI5NDMzYzZhZDI2MTQ3MjgzODg1NDc5ZCIsImZpbGUiOiJzY3JpcHRzL2J1aWxkLWJ1bmRsZXMubWpzIiwiZm9ybWF0IjoibmFub2pzbGxtLXByb3ZlbmFuY2UtdjEiLCJwdWJsaWNfa2V5IjoiZDE1ZmUwMGJlZWMwZGNiZDRkNTllNGViNjc2ZThhNzFmNGVlODgyODkxZGNiNWI3OWNmOWVkYTliYzkzMmNiNiIsInNpZ25hdHVyZSI6IjAxZDliMDJkM2ZkMGJlMTU1YzE5ZDJjNGNmMTM1NmJjNGZjNzNlMDZlZGZhNjU2YzUxYjY5Y2RkYWJmN2IzNTAzZTJlMjE3NzRlMjYzYzg2YmMxYjJjYzRjOGI1MjcwYjEyZDA2NzJkZjg1NmJlYWQyN2U2NjdmNGMyYjQ3MzBmIn0 */
