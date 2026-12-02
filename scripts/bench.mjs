#!/usr/bin/env node
// NanoJSLLM Benchmark & Quantization Accuracy Suite — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
// Usage:
//   npm run bench
//   npm run bench -- --ref path/to/true-f32-model.gguf
//   npm run bench -- --tokens 32 --json
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import NanoJSLLM from '../index.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const now = () => performance.now();

// ---- CLI arguments ----
const argv = process.argv.slice(2);
const argVal = (flag) => {
  const idx = argv.indexOf(flag);
  return idx >= 0 && idx + 1 < argv.length ? argv[idx + 1] : null;
};
const JSON_MODE = argv.includes('--json');
const REF_PATH = argVal('--ref');
const GEN_TOKENS = Math.max(4, Number(argVal('--tokens')) || 24);

// ---- Statistical & Information-Theoretic Metrics ----
function softmaxProbs(logits) {
  const n = logits.length;
  let mx = -Infinity;
  for (let i = 0; i < n; i++) if (logits[i] > mx) mx = logits[i];
  const out = new Float64Array(n);
  let z = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - mx);
    out[i] = e;
    z += e;
  }
  const inv = 1 / (z || 1);
  for (let i = 0; i < n; i++) out[i] *= inv;
  return out;
}

function logSoftmaxAt(logits, idx) {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  let z = 0;
  for (let i = 0; i < logits.length; i++) z += Math.exp(logits[i] - mx);
  return (logits[idx] - mx) - Math.log(z || 1);
}

function topKIndices(vec, k) {
  const top = [];
  for (let i = 0; i < vec.length; i++) {
    const v = vec[i];
    if (top.length < k) {
      top.push(i);
      if (top.length === k) top.sort((a, b) => vec[b] - vec[a]);
    } else if (v > vec[top[k - 1]]) {
      let j = k - 1;
      while (j > 0 && vec[top[j - 1]] < v) { top[j] = top[j - 1]; j--; }
      top[j] = i;
    }
  }
  if (top.length < k) top.sort((a, b) => vec[b] - vec[a]);
  return top;
}

function compareLogits(refVec, testVec) {
  const n = refVec.length;
  let sq = 0, sigSq = 0, mx = 0, dot = 0, na = 0, nb = 0;
  for (let i = 0; i < n; i++) {
    const a = refVec[i], b = testVec[i], d = Math.abs(a - b);
    sq += d * d;
    sigSq += a * a;
    if (d > mx) mx = d;
    dot += a * b;
    na += a * a;
    nb += b * b;
  }
  const p = softmaxProbs(refVec);
  const q = softmaxProbs(testVec);
  let kl = 0, jsd = 0;
  for (let i = 0; i < n; i++) {
    const pi = p[i], qi = q[i], mi = 0.5 * (pi + qi);
    if (pi > 1e-12) {
      kl += pi * Math.log(pi / Math.max(1e-12, qi));
      jsd += 0.5 * pi * Math.log(pi / Math.max(1e-12, mi));
    }
    if (qi > 1e-12) {
      jsd += 0.5 * qi * Math.log(qi / Math.max(1e-12, mi));
    }
  }
  const refTop5 = topKIndices(refVec, 5);
  const testTop5 = topKIndices(testVec, 5);
  const testSet = new Set(testTop5);
  let hit5 = 0;
  for (const id of refTop5) if (testSet.has(id)) hit5++;
  const sqnrDb = sq > 0 ? 10 * Math.log10(sigSq / sq) : Infinity;
  return {
    rmse: Math.sqrt(sq / n),
    maxAbs: mx,
    cos: dot / (Math.sqrt(na) * Math.sqrt(nb) || 1),
    sqnrDb,
    kl,
    jsd,
    top1Match: refTop5[0] === testTop5[0] ? 1 : 0,
    top5Recall: hit5 / 5
  };
}

function compareModelWeights(refParsed, testParsed) {
  let sq = 0, sigSq = 0, count = 0;
  for (const t of refParsed.tensors) {
    if (t.shape.length < 2) continue;
    const ot = testParsed.by[t.name];
    if (!ot || ot.n !== t.n) continue;
    const fa = NanoJSLLM.toF32(refParsed, t);
    const fb = NanoJSLLM.toF32(testParsed, ot);
    if (!fa || !fb) continue;
    for (let i = 0; i < fa.length; i++) {
      const a = fa[i], d = a - fb[i];
      sq += d * d;
      sigSq += a * a;
    }
    count += fa.length;
  }
  return {
    params: count,
    rmse: count ? Math.sqrt(sq / count) : 0,
    sqnrDb: sq > 0 ? 10 * Math.log10(sigSq / sq) : Infinity
  };
}

function detectSourcePrecision(parsed) {
  const dtypes2D = new Set(parsed.tensors.filter((t) => t.shape.length >= 2).map((t) => t.dtype));
  const list = Array.from(dtypes2D);
  const preQuantized = list.some((d) => !['F32', 'F16', 'BF16'].includes(d));
  return { dtypes2D: list, preQuantized };
}

// ---- Deterministic Continuous-F32 Synthetic LLaMA GGUF Builder ----
// Guarantees true continuous Gaussian F32 weights (zero Q8_0/Q4_0 grid bias)
function buildContinuousF32Model({ V = 512, D = 128, L = 4, H = 4, H_kv = 2, FF = 384, ctx = 128, seed = 20261201 } = {}) {
  const rng = NanoJSLLM.rng32(seed);
  // Irwin-Hall CLT (sum of 12 uniforms - 6): mean 0, variance 1, continuous float, zero trig/log
  const cltNorm = () => (rng() + rng() + rng() + rng() + rng() + rng() + rng() + rng() + rng() + rng() + rng() + rng()) - 6.0;
  const makeF32 = (n, std) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = cltNorm() * std;
    return a;
  };
  const makeNorm = (n) => {
    const a = new Float32Array(n);
    for (let i = 0; i < n; i++) a[i] = 1.0 + cltNorm() * 0.05;
    return a;
  };

  const kvDim = (D / H) * H_kv;
  const tensors = [];
  const addT = (name, shape, data) => tensors.push({ name, shape, data });
  const sAttn = 1 / Math.sqrt(D), sFf = 1 / Math.sqrt(FF);

  addT('token_embd.weight', [V, D], makeF32(V * D, 0.25));
  for (let l = 0; l < L; l++) {
    const p = `blk.${l}.`;
    addT(p + 'attn_norm.weight', [D], makeNorm(D));
    addT(p + 'attn_q.weight', [D, D], makeF32(D * D, sAttn));
    addT(p + 'attn_k.weight', [kvDim, D], makeF32(kvDim * D, sAttn));
    addT(p + 'attn_v.weight', [kvDim, D], makeF32(kvDim * D, sAttn));
    addT(p + 'attn_output.weight', [D, D], makeF32(D * D, sAttn));
    addT(p + 'ffn_norm.weight', [D], makeNorm(D));
    addT(p + 'ffn_gate.weight', [FF, D], makeF32(FF * D, sAttn));
    addT(p + 'ffn_up.weight', [FF, D], makeF32(FF * D, sAttn));
    addT(p + 'ffn_down.weight', [D, FF], makeF32(D * FF, sFf));
  }
  addT('output_norm.weight', [D], makeNorm(D));
  addT('output.weight', [V, D], makeF32(V * D, 0.25));

  // Build minimal valid safetensors with continuous F32 weights + 240 BPE merges (V = 16 + 256 + 240 = 512)
  const merges = [];
  for (let i = 0; i < V - 272; i++) merges.push([16 + (i % 96) + 32, 16 + ((i * 7 + 13) % 96) + 32]);
  const header = {
    __metadata__: {
      name: 'synthetic-continuous-f32',
      arch: JSON.stringify({ heads: H, kvHeads: H_kv, ctx, theta: 10000, eps: 1e-5 }),
      merges: JSON.stringify(merges)
    }
  };
  let off = 0;
  for (const t of tensors) {
    const nb = t.data.byteLength;
    header[t.name] = { dtype: 'F32', shape: t.shape, data_offsets: [off, off + nb] };
    off += nb;
  }
  const hBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const out = new Uint8Array(8 + hBytes.length + off);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, hBytes.length >>> 0, true);
  dv.setUint32(4, 0, true);
  out.set(hBytes, 8);
  let p = 8 + hBytes.length;
  for (const t of tensors) {
    out.set(new Uint8Array(t.data.buffer, t.data.byteOffset, t.data.byteLength), p);
    p += t.data.byteLength;
  }
  // Convert to GGUF via openEditor so all requantization targets share one container path
  const ed = NanoJSLLM.openEditor(out);
  const exp = ed.exportGGUF();
  if (!exp.ok) throw new Error(`synthetic exportGGUF failed: ${exp.why}`);
  return exp.u8;
}

// ---- Multi-Prompt & Multi-Step Quantization Evaluator ----
function evaluateQuantSuite(label, baseBuf, prompts, { seqSteps = 12, dtypes = ['F16', 'BF16', 'Q8_0', 'Q4_0'] } = {}) {
  const srcParsed = NanoJSLLM.parse(baseBuf);
  if (!srcParsed.ok) throw new Error(`parse failed (${label}): ${srcParsed.why}`);
  const srcInfo = detectSourcePrecision(srcParsed);

  // Promote 2D weights to F32 for clean reference execution
  const refEd = NanoJSLLM.openEditor(srcParsed);
  refEd.requantize('F32', { only2D: true });
  const refExp = refEd.exportGGUF();
  if (!refExp.ok) throw new Error(`ref export failed (${label}): ${refExp.why}`);
  const refParsed = NanoJSLLM.parse(refExp.u8);
  const refM = NanoJSLLM.load(refParsed);
  if (!refM.ok) throw new Error(`ref load failed (${label}): ${refM.why}`);

  // Precompute reference first-token logits, teacher-forced continuation tokens, and reference NLL
  const refCases = prompts.map((ids) => {
    const S = NanoJSLLM.session(refM);
    for (let i = 0; i < ids.length; i++) NanoJSLLM.step(S, ids[i], i === ids.length - 1);
    const firstLogits = Float32Array.from(S.logits);
    const cont = [];
    let refNll = 0;
    for (let s = 0; s < seqSteps; s++) {
      const nx = NanoJSLLM.pick(S.logits, 0, 40, NanoJSLLM.rng32(1));
      refNll += -logSoftmaxAt(S.logits, nx);
      cont.push(nx);
      if (nx === (refM.tok.sp.EOS || 2)) break;
      if (!NanoJSLLM.step(S, nx, true)) break;
    }
    return { ids, firstLogits, cont, refNll };
  });

  const fmtDb = (v) => (Number.isFinite(v) ? +v.toFixed(2) : 'Inf');
  const rows = [];

  for (const dtype of dtypes) {
    const ed = NanoJSLLM.openEditor(refExp.u8);
    ed.requantize(dtype, { only2D: true });
    const exp = ed.exportGGUF();
    if (!exp.ok) throw new Error(`requantize ${dtype} failed: ${exp.why}`);
    const testParsed = NanoJSLLM.parse(exp.u8);
    const testM = NanoJSLLM.load(testParsed);
    if (!testM.ok) throw new Error(`load ${dtype} failed: ${testM.why}`);

    const wErr = compareModelWeights(refParsed, testParsed);
    let sumRmse = 0, maxAbs = 0, sumCos = 0, sumKl = 0, sumJsd = 0, sumTop1 = 0, sumTop5 = 0;
    let sumLogitSigSq = 0, sumLogitErrSq = 0;
    let totalRefNll = 0, totalTestNll = 0, totalSeqTok = 0;
    let greedyMatch = 0, greedyTotal = 0;

    for (const rc of refCases) {
      // 1) First-token logits + teacher-forced sequence NLL
      const Stf = NanoJSLLM.session(testM);
      for (let i = 0; i < rc.ids.length; i++) NanoJSLLM.step(Stf, rc.ids[i], i === rc.ids.length - 1);
      const cmp = compareLogits(rc.firstLogits, Stf.logits);
      sumRmse += cmp.rmse;
      if (cmp.maxAbs > maxAbs) maxAbs = cmp.maxAbs;
      sumCos += cmp.cos;
      sumKl += cmp.kl;
      sumJsd += cmp.jsd;
      sumTop1 += cmp.top1Match;
      sumTop5 += cmp.top5Recall;
      for (let i = 0; i < rc.firstLogits.length; i++) {
        const d = rc.firstLogits[i] - Stf.logits[i];
        sumLogitSigSq += rc.firstLogits[i] * rc.firstLogits[i];
        sumLogitErrSq += d * d;
      }

      totalRefNll += rc.refNll;
      for (let s = 0; s < rc.cont.length; s++) {
        const target = rc.cont[s];
        totalTestNll += -logSoftmaxAt(Stf.logits, target);
        totalSeqTok++;
        if (s + 1 < rc.cont.length && !NanoJSLLM.step(Stf, target, true)) break;
      }

      // 2) Free-running greedy decode exact token match rate
      const Sfr = NanoJSLLM.session(testM);
      for (let i = 0; i < rc.ids.length; i++) NanoJSLLM.step(Sfr, rc.ids[i], i === rc.ids.length - 1);
      for (let s = 0; s < rc.cont.length; s++) {
        const nx = NanoJSLLM.pick(Sfr.logits, 0, 40, NanoJSLLM.rng32(1));
        if (nx === rc.cont[s]) greedyMatch++;
        greedyTotal++;
        if (nx === (testM.tok.sp.EOS || 2)) break;
        if (!NanoJSLLM.step(Sfr, nx, true)) break;
      }
    }

    const nc = refCases.length;
    const meanKl = sumKl / nc;
    const deltaNll = totalSeqTok ? (totalTestNll - totalRefNll) / totalSeqTok : 0;
    const logitSqnrDb = sumLogitErrSq > 0 ? 10 * Math.log10(sumLogitSigSq / sumLogitErrSq) : Infinity;

    rows.push({
      dtype,
      fileKB: +(exp.bytes / 1024).toFixed(1),
      weightSQNR_dB: fmtDb(wErr.sqnrDb),
      logitsRMSE: +(sumRmse / nc).toFixed(5),
      logitsSQNR_dB: fmtDb(logitSqnrDb),
      maxAbsErr: +maxAbs.toFixed(5),
      cosineSim: +(sumCos / nc).toFixed(6),
      klDiv: +meanKl.toFixed(6),
      jsDiv: +(sumJsd / nc).toFixed(6),
      seqPPLRatio: +Math.exp(deltaNll).toFixed(5),
      top1Pct: +((sumTop1 / nc) * 100).toFixed(1),
      top5Pct: +((sumTop5 / nc) * 100).toFixed(1),
      greedyPct: +(greedyTotal ? (greedyMatch / greedyTotal) * 100 : 100).toFixed(1)
    });
  }

  return {
    label,
    sourceDtypes2D: srcInfo.dtypes2D,
    preQuantizedSource: srcInfo.preQuantized,
    promptCount: prompts.length,
    seqSteps,
    rows
  };
}

// ---- Inference Speed & Golden Regression Benchmark ----
function benchModel(label, filePath, refCases, refField) {
  const buf = fs.readFileSync(filePath);
  const t0 = now();
  const parsed = NanoJSLLM.parse(buf);
  if (!parsed.ok) throw new Error(`parse failed: ${parsed.why}`);
  const M = NanoJSLLM.load(parsed);
  if (!M.ok) throw new Error(`load failed: ${M.why}`);
  const loadMs = now() - t0;

  let totalPrefillTok = 0, totalPrefillMs = 0, totalDecTok = 0, totalDecMs = 0;
  let goldenMaxErr = 0;

  for (const rc of refCases) {
    const S = NanoJSLLM.session(M);
    const tp0 = now();
    for (let i = 0; i < rc.ids.length; i++) NanoJSLLM.step(S, rc.ids[i], i === rc.ids.length - 1);
    totalPrefillMs += now() - tp0;
    totalPrefillTok += rc.ids.length;

    if (refField && Array.isArray(rc[refField])) {
      const exp = rc[refField];
      for (let i = 0; i < exp.length; i++) {
        const d = Math.abs(S.logits[i] - exp[i]);
        if (d > goldenMaxErr) goldenMaxErr = d;
      }
    }

    const td0 = now();
    for (let i = 0; i < GEN_TOKENS; i++) {
      const nx = NanoJSLLM.pick(S.logits, 0, 40, NanoJSLLM.rng32(1));
      totalDecTok++;
      if (nx === (M.tok.sp.EOS || 2)) break;
      if (!NanoJSLLM.step(S, nx, true)) break;
    }
    totalDecMs += now() - td0;
  }

  const mem = process.memoryUsage();
  return {
    model: label,
    fileKB: +(buf.byteLength / 1024).toFixed(1),
    loadMs: +loadMs.toFixed(1),
    prefillTokS: +((totalPrefillTok / Math.max(0.01, totalPrefillMs)) * 1000).toFixed(1),
    decodeTokS: +((totalDecTok / Math.max(0.01, totalDecMs)) * 1000).toFixed(1),
    goldenMaxErr: refField ? +goldenMaxErr.toFixed(5) : null,
    heapMB: +(mem.heapUsed / 1048576).toFixed(1),
    rssMB: +(mem.rss / 1048576).toFixed(1)
  };
}

// ---- Run All Suites ----
const q4Path = path.join(ROOT, 'model', 'js-nano.q4_0.gguf');
const q8Path = path.join(ROOT, 'model', 'js-nano.q8_0.gguf');
const stPath = path.join(ROOT, 'model', 'js-nano.safetensors');
const refJson = JSON.parse(fs.readFileSync(path.join(ROOT, 'model', 'ref.json'), 'utf8'));
const goldenCases = refJson.cases || [];

const speedRows = [
  benchModel('js-nano.q8_0.gguf', q8Path, goldenCases, 'logits8'),
  benchModel('js-nano.q4_0.gguf', q4Path, goldenCases, 'logits4'),
  benchModel('js-nano.safetensors', stPath, goldenCases, 'logits8')
];

// Suite A: Unbiased Continuous-F32 Reference (custom --ref if given, else deterministic continuous-F32 micro-LLaMA)
let unbiasedSuite;
if (REF_PATH) {
  const absRef = path.resolve(REF_PATH);
  const customBuf = fs.readFileSync(absRef);
  const cp = NanoJSLLM.parse(customBuf);
  if (!cp.ok) throw new Error(`--ref parse failed: ${cp.why}`);
  const cm = NanoJSLLM.load(cp);
  if (!cm.ok) throw new Error(`--ref load failed: ${cm.why}`);
  const sampleTexts = [
    'Explain how TCP listening ports work on Linux.',
    'Write a short function to compute Fibonacci numbers.',
    'What is the difference between F16, BF16, Q8_0, and Q4_0?'
  ];
  const customPrompts = sampleTexts.map((t) => {
    const enc = cm.tok.encode(t);
    return [cm.tok.sp.BOS || 1, ...enc.slice(0, Math.max(4, cm.ctx - 20))];
  });
  unbiasedSuite = evaluateQuantSuite(`custom-ref (${path.basename(absRef)})`, customBuf, customPrompts, { seqSteps: 12 });
} else {
  const synBuf = buildContinuousF32Model();
  const synPrompts = [
    [1, 16 + 72, 16 + 101, 16 + 108, 16 + 108, 16 + 111, 280, 315, 342],
    [1, 290, 301, 333, 355, 377, 399, 412, 450, 488],
    [1, 16 + 83, 16 + 81, 16 + 78, 16 + 82, 275, 310, 360, 405, 444, 491],
    [1, 300, 305, 310, 315, 320, 325, 330, 335, 340, 345, 350, 355],
    [1, 499, 420, 380, 340, 299, 272, 16 + 65, 16 + 66, 16 + 67]
  ];
  unbiasedSuite = evaluateQuantSuite('continuous-f32-llama (L=4,D=128,GQA,unbiased)', synBuf, synPrompts, { seqSteps: 12 });
}

// Suite B: Bundled js-nano across all 5 ref.json prompts (Q8_0-derived baseline)
const realSuite = evaluateQuantSuite(
  'js-nano (all 5 ref.json prompts, Q8_0-derived baseline)',
  fs.readFileSync(q8Path),
  goldenCases.map((c) => c.ids),
  { seqSteps: 12 }
);

const report = {
  timestamp: new Date().toISOString(),
  node: process.version,
  genTokensPerPrompt: GEN_TOKENS,
  inferenceSpeed: speedRows,
  quantizationUnbiased: unbiasedSuite,
  quantizationRealModel: realSuite
};

if (JSON_MODE) {
  console.log(JSON.stringify(report, null, 2));
} else {
  console.log('NanoJSLLM Benchmark & Quantization Accuracy Suite');
  console.log('=================================================');
  console.log(`\n[1] Inference Speed & Golden Regression (${goldenCases.length} prompts x ${GEN_TOKENS} decode tokens):`);
  console.table(speedRows);

  console.log(`\n[2] Unbiased Continuous-F32 Quantization Accuracy — ${unbiasedSuite.label}`);
  console.log(`    Source 2D dtypes: [${unbiasedSuite.sourceDtypes2D.join(', ')}] | Pre-quantized source: ${unbiasedSuite.preQuantizedSource ? 'YES (warning: round-trip bias possible)' : 'NO (true continuous float baseline)'}`);
  console.table(unbiasedSuite.rows);

  console.log(`\n[3] Real-Model Multi-Prompt Quantization Accuracy — ${realSuite.label}`);
  console.log(`    Source 2D dtypes: [${realSuite.sourceDtypes2D.join(', ')}] | Note: Q8_0=0 is expected because bundled js-nano originates from Q8_0; pass --ref <f32/f16.gguf> to test a continuous real model.`);
  console.table(realSuite.rows);
}

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJmYWQ4MjdjNzliMTA2OWM4MjgzYWZiNjcxYmRhNDVlZSIsImNvbnRlbnRfc2hhMjU2IjoiNzAxYzVjZTQ5M2E2NDE5NzA2ZWNjY2E3Mjk2NmY3M2E5MzkwNDJkMGZkZGRhZGM1MTYzODc5ODcyOWEyNWQzMiIsImZpbGUiOiJzY3JpcHRzL2JlbmNoLm1qcyIsImZvcm1hdCI6Im5hbm9qc2xsbS1wcm92ZW5hbmNlLXYxIiwicHVibGljX2tleSI6ImRkODAzMTY0YjRlZmJhNGZhOGM3N2I1NDcxZmE5NDVlYTFiNGQxZjdlMzRkN2I5YzlhYTMxYmIyZGJmMDliZmUiLCJzaWduYXR1cmUiOiJlNzk2NDUwNDcwZGNkMzJhYjViMTExYTIxNzY4OGE0MjY4NjI1ZWIxNTg1MmJiM2FiMWY1YjBiNTYzMTBjMmYzNDliMGM2Mjg0OGJiOGZlZGE5ZmJmM2I5NTE4ZDE5ODY1MTQ1MTkzNmFkZTFlZmY0NTU2Y2IyNjAyMmE1ODgwZiJ9 */
