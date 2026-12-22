#!/usr/bin/env node
// NanoJSLLM Zero-Dependency Static Binding & Contract Verifier
// Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath, pathToFileURL } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

export async function verifyBindings(opts = {}) {
  const quiet = !!opts.quiet;
  const errors = [];
  const check = (cond, msg) => { if (!cond) errors.push(msg); };

  // 1. VM syntax check of built bundle and exact sync check against modular src/*.js
  const bundleSrc = fs.readFileSync(path.join(ROOT, 'nanojsllm.js'), 'utf8');
  try {
    new vm.Script(bundleSrc, { filename: 'nanojsllm.js' });
  } catch (e) {
    errors.push('Syntax error in nanojsllm.js: ' + e.message);
  }
  const stripWm = (s) => s.replace(/\r?\n\/\* NJFP1\.[A-Za-z0-9_-]+ \*\/\r?\n?/g, '');
  const expectedBundle = [
    'src/runtime.js',
    'src/quant.js',
    'src/parser.js',
    'src/engine.js',
    'src/editor.js',
    'src/mesh.js'
  ].map((p) => stripWm(fs.readFileSync(path.join(ROOT, p), 'utf8'))).join('');
  check(
    stripWm(bundleSrc) === expectedBundle,
    'nanojsllm.js is out of sync with src/*.js (run `npm run build && npm run stamp:watermark`)'
  );

  // 2. CJS <-> ESM export surface parity & subpath integrity
  const cjsMod = await import(pathToFileURL(path.join(ROOT, 'index.mjs')).href);
  const NanoJSLLM = cjsMod.default;
  const cjsKeys = Object.keys(NanoJSLLM).sort();
  const esmKeys = Object.keys(cjsMod).filter((k) => k !== 'default').sort();
  for (const k of cjsKeys) {
    check(NanoJSLLM[k] !== undefined, `NanoJSLLM.${k} is undefined`);
    check(esmKeys.includes(k), `NanoJSLLM.${k} is missing from index.mjs named exports`);
  }
  for (const k of esmKeys) {
    check(cjsMod[k] !== undefined, `index.mjs named export '${k}' resolved to undefined`);
  }
  const subUnion = new Set();
  for (const sub of ['parser', 'quant', 'engine', 'editor', 'mesh']) {
    const subMod = await import(pathToFileURL(path.join(ROOT, 'src/esm', sub + '.mjs')).href);
    for (const [k, v] of Object.entries(subMod)) {
      check(v !== undefined, `src/esm/${sub}.mjs export '${k}' is undefined`);
      if (k !== 'default') subUnion.add(k);
    }
  }
  for (const k of cjsKeys) {
    check(subUnion.has(k), `NanoJSLLM.${k} is missing from src/esm/*.mjs subpath exports`);
  }
  const dtsSrc = fs.readFileSync(path.join(ROOT, 'index.d.ts'), 'utf8');
  for (const k of cjsKeys) {
    check(new RegExp(`export\\s+declare\\s+(?:const|function|class)\\s+${k}\\b`).test(dtsSrc), `NanoJSLLM.${k} is missing from index.d.ts declarations`);
  }

  // 3. Special-token key consistency between mkGgufTok and formatChat / mkStop
  const engineSrc = fs.readFileSync(path.join(ROOT, 'src/engine.js'), 'utf8');
  const iTok0 = engineSrc.indexOf('const mkGgufTok =');
  const iTok1 = engineSrc.indexOf('const tokOf =', iTok0);
  const iFmt0 = engineSrc.indexOf('const formatChat =');
  const iFmt1 = engineSrc.indexOf('const createEngine =', iFmt0);
  check(iTok0 > 0 && iTok1 > iTok0 && iFmt0 > 0 && iFmt1 > iFmt0, 'Could not locate mkGgufTok / formatChat regions in src/engine.js');
  if (iTok0 > 0 && iTok1 > iTok0 && iFmt0 > 0 && iFmt1 > iFmt0) {
    const tokRegion = engineSrc.slice(iTok0, iTok1);
    const fmtRegion = engineSrc.slice(iFmt0, iFmt1);
    const specialKeys = Array.isArray(NanoJSLLM.SPECIALS) ? NanoJSLLM.SPECIALS.map((p) => typeof p === 'string' ? p : p[0]) : Object.keys(NanoJSLLM.SPECIALS || {});
    const definedSp = new Set(['BOS', 'EOS', 'PAD', 'UNK', ...specialKeys]);
    for (const m of tokRegion.matchAll(/\bsp\.([A-Z0-9_]+)\s*=/g)) definedSp.add(m[1]);
    for (const m of tokRegion.matchAll(/\[\s*['"]([A-Z0-9_]+)['"]\s*,/g)) definedSp.add(m[1]);
    for (const m of fmtRegion.matchAll(/\bsp\.([A-Z0-9_]+)\b/g)) {
      check(definedSp.has(m[1]), `formatChat references sp.${m[1]} which is never registered in mkGgufTok`);
    }
  }

  // 4. Lazy WGSL pipeline registry & reference consistency in createGpuBackend
  const iGpu0 = engineSrc.indexOf('const createGpuBackend =');
  const iGpu1 = engineSrc.indexOf('const formatChat =', iGpu0);
  check(iGpu0 > 0 && iGpu1 > iGpu0, 'Could not locate createGpuBackend region in src/engine.js');
  let pipelineCount = 0;
  if (iGpu0 > 0 && iGpu1 > iGpu0) {
    const gpuRegion = engineSrc.slice(iGpu0, iGpu1);
    const defPipes = new Set();
    for (const m of gpuRegion.matchAll(/defPipe\(\s*'([A-Za-z0-9_]+)'\s*,\s*([A-Za-z0-9_]+)\s*\)/g)) {
      defPipes.add(m[1]);
      check(gpuRegion.includes('const ' + m[2] + ' ='), `defPipe('${m[1]}') references missing shader source '${m[2]}'`);
    }
    pipelineCount = defPipes.size;
    check(pipelineCount >= 80, `Expected >= 80 lazy WGSL pipelines, found ${pipelineCount}`);
    for (const m of gpuRegion.matchAll(/\b_P\.([A-Za-z0-9_]+)\b/g)) {
      check(defPipes.has(m[1]), `_P.${m[1]} is referenced in createGpuBackend but never registered via defPipe`);
    }
    const iStats = gpuRegion.indexOf('const gpuStats =');
    if (iStats > 0) {
      const afterDefs = gpuRegion.slice(iStats);
      for (const m of afterDefs.matchAll(/(?<![.\w'"])(pipe[A-Z][A-Za-z0-9_]*)\b/g)) {
        check(!defPipes.has(m[1]), `Bare pipeline identifier '${m[1]}' bypassed lazy _P.${m[1]} lookup`);
      }
    }
  }

  // 5. Scoped regression guards for known cross-module binding contracts
  const iInk0 = engineSrc.indexOf('const _inkAttn =');
  const iInk1 = engineSrc.indexOf('const _inkStepLayer =', iInk0);
  if (iInk0 > 0 && iInk1 > iInk0) {
    const inkBody = engineSrc.slice(iInk0, iInk1);
    check(!/_v4Grp\(\s*M\s*,\s*l\s*,/.test(inkBody), '_inkAttn references out-of-scope variable l in _v4Grp(M, l, ...)');
  }
  for (const fnMarker of ['const step = (S, id, want) => {', 'const stepEmbed = (S, embVec, want) => {']) {
    const p0 = engineSrc.indexOf(fnMarker);
    const p1 = engineSrc.indexOf('\n  };', p0);
    if (p0 > 0 && p1 > p0) {
      const body = engineSrc.slice(p0, p1);
      check(!/\bgpu\b/.test(body), `Synchronous '${fnMarker.slice(6, 16)}' references out-of-scope 'gpu' identifier`);
    }
  }
  check(typeof NanoJSLLM.Value.resetTape === 'function' && typeof NanoJSLLM.Value.withTape === 'function', 'Value tape lifecycle APIs missing');
  check(typeof NanoJSLLM.estimateFootprint === 'function', 'estimateFootprint API missing');
  check(typeof NanoJSLLM.runJsSandboxAsync === 'function', 'runJsSandboxAsync API missing');
  for (const line of engineSrc.split('\n')) {
    if (line.includes('instanceof SharedArrayBuffer')) {
      check(
        line.includes('hasSAB') || line.includes("typeof SharedArrayBuffer === 'function'") || line.includes("modeStr !== 'sab-simd'"),
        `Unguarded 'instanceof SharedArrayBuffer' on non-isolated origin: ${line.trim()}`
      );
    }
  }

  if (errors.length) {
    if (!quiet) for (const err of errors) console.error('[verify-bindings FAIL]', err);
    return { ok: false, errors, cjsExports: cjsKeys.length, lazyPipelines: pipelineCount };
  }
  if (!quiet) {
    console.log(`Static binding verification passed (${cjsKeys.length} exports synced, ${pipelineCount} lazy WGSL pipelines verified).`);
  }
  return { ok: true, errors: [], cjsExports: cjsKeys.length, lazyPipelines: pipelineCount };
}

const isCli = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isCli) {
  verifyBindings().then((r) => { if (!r.ok) process.exit(1); });
}
