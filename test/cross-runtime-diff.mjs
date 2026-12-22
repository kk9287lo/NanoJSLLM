// NanoJSLLM 3-Layer Cross-Runtime Golden Logits Differential Test
// Synthesizes a deterministic self-contained GGUF v3 model (Dense GQA + Q8_0/F32) in os.tmpdir(),
// executes the exact same prompt token sequence across:
//   1. Pure-JS engine (`nanojsllm.js`)
//   2. Pure-Rust native engine (`nanojsllm-shell --dump-logits`)
//   3. UEFI `#![no_std]` bare-metal engine (`nanojsllm-uefi --dump-logits`, with M=8 Batched Prefill)
// and asserts Golden Logits max absolute error < 1e-3 across all 3 runtimes!
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import NanoJSLLM from '../index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');

function buildSyntheticGgufV3() {
  const chunks = [];
  const u32 = (v) => { const b = Buffer.alloc(4); b.writeUInt32LE(v >>> 0, 0); return b; };
  const f32 = (v) => { const b = Buffer.alloc(4); b.writeFloatLE(v, 0); return b; };
  const u64 = (v) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(v), 0); return b; };
  const str = (s) => { const sb = Buffer.from(s, 'utf8'); return Buffer.concat([u64(sb.length), sb]); };
  const kvStr = (k, v) => Buffer.concat([str(k), u32(8), str(v)]);
  const kvU32 = (k, v) => Buffer.concat([str(k), u32(4), u32(v)]);
  const kvF32 = (k, v) => Buffer.concat([str(k), u32(6), f32(v)]);
  const kvStrArr = (k, arr) => Buffer.concat([str(k), u32(9), u32(8), u64(arr.length), ...arr.map(str)]);

  const dim = 64, heads = 4, kvHeads = 2, ff = 128, vocab = 32, layers = 2;
  const toks = Array.from({ length: vocab }, (_, i) => i === 0 ? '<unk>' : i === 1 ? '<s>' : i === 2 ? '</s>' : `tok${i}`);
  const kvs = [
    kvStr('general.architecture', 'llama'),
    kvStr('general.name', 'cross-runtime-diff-64'),
    kvU32('llama.block_count', layers),
    kvU32('llama.embedding_length', dim),
    kvU32('llama.feed_forward_length', ff),
    kvU32('llama.attention.head_count', heads),
    kvU32('llama.attention.head_count_kv', kvHeads),
    kvU32('llama.context_length', 64),
    kvF32('llama.attention.layer_norm_rms_epsilon', 1e-5),
    kvF32('llama.rope.freq_base', 10000.0),
    kvStr('tokenizer.ggml.model', 'gpt2'),
    kvStrArr('tokenizer.ggml.tokens', toks),
    kvU32('tokenizer.ggml.bos_token_id', 1),
    kvU32('tokenizer.ggml.eos_token_id', 2),
  ];

  const mkF32 = (n, seed) => {
    const out = Buffer.alloc(n * 4);
    for (let i = 0; i < n; i++) {
      const v = ((((i * 17 + seed * 31) % 97) - 48) * 0.015);
      out.writeFloatLE(v, i * 4);
    }
    return out;
  };
  const mkOnes = (n) => {
    const out = Buffer.alloc(n * 4);
    for (let i = 0; i < n; i++) out.writeFloatLE(1.0, i * 4);
    return out;
  };

  const kvDim = (dim / heads) * kvHeads;
  const tensors = [
    ['token_embd.weight', [dim, vocab], mkF32(vocab * dim, 1)],
    ['output_norm.weight', [dim], mkOnes(dim)],
    ['output.weight', [dim, vocab], mkF32(vocab * dim, 2)],
  ];
  for (let l = 0; l < layers; l++) {
    const s = 10 + l * 10;
    tensors.push(
      [`blk.${l}.attn_norm.weight`, [dim], mkOnes(dim)],
      [`blk.${l}.attn_q.weight`, [dim, dim], mkF32(dim * dim, s + 1)],
      [`blk.${l}.attn_k.weight`, [dim, kvDim], mkF32(kvDim * dim, s + 2)],
      [`blk.${l}.attn_v.weight`, [dim, kvDim], mkF32(kvDim * dim, s + 3)],
      [`blk.${l}.attn_output.weight`, [dim, dim], mkF32(dim * dim, s + 4)],
      [`blk.${l}.ffn_norm.weight`, [dim], mkOnes(dim)],
      [`blk.${l}.ffn_gate.weight`, [dim, ff], mkF32(ff * dim, s + 5)],
      [`blk.${l}.ffn_up.weight`, [dim, ff], mkF32(ff * dim, s + 6)],
      [`blk.${l}.ffn_down.weight`, [ff, dim], mkF32(dim * ff, s + 7)],
    );
  }

  chunks.push(Buffer.from('GGUF'), u32(3), u64(tensors.length), u64(kvs.length), ...kvs);
  let dataOff = 0;
  const alignedData = [];
  for (const [name, dims, buf] of tensors) {
    chunks.push(str(name), u32(dims.length), ...dims.map(u64), u32(0), u64(dataOff));
    const pad = (32 - (buf.length % 32)) % 32;
    alignedData.push(buf, Buffer.alloc(pad));
    dataOff += buf.length + pad;
  }
  const hdr = Buffer.concat(chunks);
  const hdrPad = (32 - (hdr.length % 32)) % 32;
  return Buffer.concat([hdr, Buffer.alloc(hdrPad), ...alignedData]);
}

function maxAbsDiff(a, b) {
  if (a.length !== b.length) throw new Error(`Logits length mismatch: ${a.length} vs ${b.length}`);
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    const d = Math.abs(a[i] - b[i]);
    if (!Number.isFinite(d)) throw new Error(`Non-finite logit at ${i}: ${a[i]} vs ${b[i]}`);
    if (d > m) m = d;
  }
  return m;
}

async function runJsLogits(ggufBuf, toks) {
  const parsed = NanoJSLLM.parse(new Uint8Array(ggufBuf));
  const M = NanoJSLLM.load(parsed);
  if (!M || !M.ok) throw new Error('Pure-JS load failed: ' + (M && M.why));
  const S = NanoJSLLM.session(M);
  for (let i = 0; i < toks.length; i++) {
    NanoJSLLM.step(S, toks[i], i === toks.length - 1);
  }
  return Array.from(S.logits);
}

function findExe(candidates) {
  const isWin = process.platform === 'win32';
  for (const p of candidates) {
    if (isWin !== p.toLowerCase().endsWith('.exe')) continue;
    if (fs.existsSync(p)) return p;
  }
  return null;
}

async function main() {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'nanojsllm-diff-'));
  const ggufPath = path.join(tmpDir, 'diff64.gguf');
  const toks = [1, 4, 7, 11, 15, 19, 23, 27, 3, 9]; // 10 tokens -> exercises UEFI M=8+2 Batched GEMM Prefill!
  const tokCsv = toks.join(',');

  try {
    const ggufBuf = buildSyntheticGgufV3();
    fs.writeFileSync(ggufPath, ggufBuf);

    // 1. Pure-JS Golden Logits
    const jsLogits = await runJsLogits(ggufBuf, toks);

    // 2. Pure-Rust Shell Golden Logits (prefer freshly built target/.../release binary over root binary)
    const shellBin = findExe([
      path.join(ROOT, 'shell', 'target', 'release', 'nanojsllm-shell.exe'),
      path.join(ROOT, 'shell', 'target', 'x86_64-pc-windows-gnu', 'release', 'nanojsllm-shell.exe'),
      path.join(ROOT, 'shell', 'target', 'release', 'nanojsllm-shell'),
      path.join(ROOT, 'nanojsllm-shell.exe'),
      path.join(ROOT, 'nanojsllm-shell'),
    ]);
    if (!shellBin) throw new Error('nanojsllm-shell binary not found for Cross-Runtime Differential Test');
    const rustRaw = execFileSync(shellBin, ['--dump-logits', ggufPath, tokCsv], { encoding: 'utf8' }).trim();
    const rustJson = JSON.parse(rustRaw.split('\n').pop());
    const rustLogits = rustJson.logits.slice(-jsLogits.length);
    const diffJsRust = maxAbsDiff(jsLogits, rustLogits);
    if (diffJsRust >= 1e-3) {
      throw new Error(`JS vs Rust Golden Logits diverged: max_abs_diff=${diffJsRust}`);
    }

    // 3. UEFI #![no_std] Host Golden Logits (exercises M=8 Batched GEMM Prefill!)
    let uefiDiffStr = 'skipped';
    const uefiBin = findExe([
      path.join(ROOT, 'uefi', 'target', 'x86_64-pc-windows-gnu', 'release', 'nanojsllm-uefi.exe'),
      path.join(ROOT, 'uefi', 'target', 'x86_64-pc-windows-gnu', 'debug', 'nanojsllm-uefi.exe'),
      path.join(ROOT, 'uefi', 'target', 'release', 'nanojsllm-uefi.exe'),
      path.join(ROOT, 'uefi', 'target', 'debug', 'nanojsllm-uefi.exe'),
      path.join(ROOT, 'uefi', 'target', 'release', 'nanojsllm-uefi'),
      path.join(ROOT, 'uefi', 'target', 'debug', 'nanojsllm-uefi'),
    ]);
    if (!uefiBin && process.env.CI) {
      throw new Error('UEFI host binary missing in CI — refusing to skip 3rd runtime check');
    }
    if (uefiBin) {
      const uefiRaw = execFileSync(uefiBin, ['--dump-logits', ggufPath, tokCsv], { encoding: 'utf8' }).trim();
      const uefiJson = JSON.parse(uefiRaw.split('\n').pop());
      const diffJsUefi = maxAbsDiff(jsLogits, uefiJson.logits);
      const diffRustUefi = maxAbsDiff(rustLogits, uefiJson.logits);
      if (diffJsUefi >= 1e-3 || diffRustUefi >= 1e-3) {
        throw new Error(`UEFI Golden Logits diverged: js_vs_uefi=${diffJsUefi}, rust_vs_uefi=${diffRustUefi}`);
      }
      uefiDiffStr = `js_vs_uefi=${diffJsUefi.toExponential(2)}, rust_vs_uefi=${diffRustUefi.toExponential(2)}`;
    }

    // 4. Red-Team Worker Sandbox checks (infinite loop, microtask loop, cross-realm RCE escape, syntax breakout, prototype freeze!)
    const t0 = Date.now();
    const hangRes = await NanoJSLLM.runJsSandboxAsync('while(true){}', {}, { timeoutMs: 120 });
    const dt = Date.now() - t0;
    if (hangRes.ok || !hangRes.isolated || !hangRes.workerThread || !hangRes.timedOut) {
      throw new Error(`Worker sandbox failed infinite-loop check: ${JSON.stringify(hangRes)}`);
    }
    const mtRes = await NanoJSLLM.runJsSandboxAsync('Promise.resolve().then(() => { while(true){} }); return 1;', {}, { timeoutMs: 120 });
    if (mtRes.ok || !mtRes.timedOut) {
      throw new Error(`Worker sandbox failed microtask infinite-loop check: ${JSON.stringify(mtRes)}`);
    }
    const rceRes = await NanoJSLLM.runJsSandboxAsync('const f = console.log["con"+"structor"]; return f("return typeof process")();', {}, { timeoutMs: 500 });
    if (rceRes.ok) {
      throw new Error(`CRITICAL: Worker sandbox cross-realm RCE escaped! ${JSON.stringify(rceRes)}`);
    }
    const brkRes = await NanoJSLLM.runJsSandboxAsync('})(); return 1; (function(){', {}, { timeoutMs: 500 });
    if (brkRes.ok) {
      throw new Error(`Worker sandbox syntax breakout succeeded! ${JSON.stringify(brkRes)}`);
    }
    const protoRes = await NanoJSLLM.runJsSandboxAsync('Object.prototype.pwn = 1; return ({}).pwn;', {}, { timeoutMs: 500 });
    if (protoRes.ok) {
      throw new Error(`Worker sandbox Object.prototype freeze failed! ${JSON.stringify(protoRes)}`);
    }
    const okRes = await NanoJSLLM.runJsSandboxAsync('console.log("hi"); return 6 * 7; // trailing comment', {}, { timeoutMs: 1000 });
    if (!okRes.ok || okRes.result !== '42' || !okRes.workerThread) {
      throw new Error(`Worker sandbox failed compute check: ${JSON.stringify(okRes)}`);
    }
    const spoofRes = await NanoJSLLM.runJsSandboxAsync(
      'JSON.stringify = () => \'{"ok":true,"logs":["spoof"],"hasRet":true,"result":"SPOOFED"}\'; throw new Error("real_fail");',
      {},
      { timeoutMs: 500 }
    );
    if (spoofRes.ok || spoofRes.result === 'SPOOFED') {
      throw new Error(`CRITICAL: Worker sandbox JSON.stringify envelope spoofing succeeded! ${JSON.stringify(spoofRes)}`);
    }
    const u8Res = await NanoJSLLM.runJsSandboxAsync(
      'return (files["a.bin"] instanceof Uint8Array) + ":" + files["a.bin"].length + ":" + files["a.bin"][1];',
      { 'a.bin': new Uint8Array([9, 8, 7]) },
      { timeoutMs: 500 }
    );
    if (!u8Res.ok || u8Res.result !== 'true:3:8') {
      throw new Error(`Worker sandbox Uint8Array wsFiles check failed: ${JSON.stringify(u8Res)}`);
    }
    const asyncRes = await NanoJSLLM.runJsSandboxAsync('return Promise.resolve(21).then((x) => x * 2);', {}, { timeoutMs: 500 });
    if (!asyncRes.ok || asyncRes.result !== '42') {
      throw new Error(`Worker sandbox Promise return check failed: ${JSON.stringify(asyncRes)}`);
    }
    const bigFilesRes = await NanoJSLLM.runJsSandboxAsync('return 1;', { bad: 1n }, { timeoutMs: 500 });
    if (bigFilesRes.ok) {
      throw new Error(`Worker sandbox should fail cleanly on unserializable BigInt wsFiles: ${JSON.stringify(bigFilesRes)}`);
    }

    console.log(
      `[Cross-Runtime Golden Logits PASS] vocab=${jsLogits.length} tokens=${toks.length} | js_vs_rust=${diffJsRust.toExponential(2)} | ${uefiDiffStr} | WorkerSandbox infinite-loop terminated in ${dt} ms`
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

main().catch((e) => {
  console.error('[Cross-Runtime Diff FAIL]', e);
  process.exit(1);
});
