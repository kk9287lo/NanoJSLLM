// NanoJSLLM Node.js Demo — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
'use strict';

const NanoJSLLM = require('../nanojsllm.js');

// Build a tiny in-memory LLaMA-style .safetensors model (V=272, D=4, L=1, H=1, FF=8)
function makeTinySafetensors() {
  const V = 272; // 16 special tokens + 256 byte tokens
  const D = 4;
  const FF = 8;
  const specs = [
    ['token_embd.weight', [V, D]],
    ['output_norm.weight', [D]],
    ['blk.0.attn_norm.weight', [D]],
    ['blk.0.attn_q.weight', [D, D]],
    ['blk.0.attn_k.weight', [D, D]],
    ['blk.0.attn_v.weight', [D, D]],
    ['blk.0.attn_output.weight', [D, D]],
    ['blk.0.ffn_norm.weight', [D]],
    ['blk.0.ffn_gate.weight', [FF, D]],
    ['blk.0.ffn_up.weight', [FF, D]],
    ['blk.0.ffn_down.weight', [D, FF]]
  ];

  const header = {
    __metadata__: {
      name: 'tiny-demo-model',
      arch: JSON.stringify({ heads: 1, ctx: 32, theta: 10000, eps: 1e-5 }),
      merges: JSON.stringify([])
    }
  };

  let offset = 0;
  const arrays = [];
  for (const [name, shape] of specs) {
    const n = shape.reduce((a, b) => a * b, 1);
    const bytes = n * 4;
    header[name] = { dtype: 'F32', shape, data_offsets: [offset, offset + bytes] };
    const f32 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      f32[i] = name.includes('norm') ? 1.0 : ((i % 7) - 3) * 0.05;
    }
    arrays.push(new Uint8Array(f32.buffer));
    offset += bytes;
  }

  const metaBytes = Buffer.from(JSON.stringify(header), 'utf8');
  const out = Buffer.alloc(8 + metaBytes.length + offset);
  out.writeUInt32LE(metaBytes.length, 0);
  out.writeUInt32LE(0, 4);
  metaBytes.copy(out, 8);
  let p = 8 + metaBytes.length;
  for (const a of arrays) {
    Buffer.from(a).copy(out, p);
    p += a.length;
  }
  return new Uint8Array(out);
}

const u8 = makeTinySafetensors();
const parsed = NanoJSLLM.parse(u8);
if (!parsed.ok) throw new Error('parse failed: ' + parsed.why);

console.log('Parsed tensors:', NanoJSLLM.describe(parsed).length);
const model = NanoJSLLM.load(parsed);
if (!model.ok) throw new Error('load failed: ' + model.why);

console.log('Model info:', NanoJSLLM.info(model));

const promptIds = [1, ...model.tok.encode('Hello!')];
const g = NanoJSLLM.gen(model, promptIds, { max: 8, temp: 0.8, topk: 16, seed: 123 });
g.run();

console.log('Generated token IDs:', g.out);
console.log('Decoded text:', JSON.stringify(model.tok.decode(g.out)));
console.log('Elapsed (ms):', g.ms.toFixed(2));
/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJkYTIzZjkyYzk0OGYyMWU2YTI3ZTU5YWVhZDRlYjFiOSIsImNvbnRlbnRfc2hhMjU2IjoiZWZlMDg5ZDZiNDAxOTBmYTZhNDM1YzQ3YWQ4NGQ2Y2ExNzA0ZTZjNzFhMWMxNGMxZjNhNDczNjU5Y2JiZmE3OCIsImZpbGUiOiJleGFtcGxlcy9ub2RlLWRlbW8uanMiLCJmb3JtYXQiOiJuYW5vanNsbG0tcHJvdmVuYW5jZS12MSIsInB1YmxpY19rZXkiOiJlNGVjMjM4ZGFjZDBkODg2ZDVjOGRiMWYyMTlmZDI0MjMxMTlmNDRkNWQ1YzU5M2MxYzU1Mjk4ZDk4NWI4N2JiIiwic2lnbmF0dXJlIjoiMzdhMGE1NzdjMWM3ZjJjNTlkNzFmODZhZmMzOTAxMzI2MzdkMTgwYjI3ZGYyMDliMGEzOWVmN2ZkMTkzODk4OWY0NmEzMTFjNzU4YjAyYWE4ZmY5YmY4ZmMxZDBiMzk4YWNkNzljZDA2ZTk1N2QwM2E2NWRhMGQzYWJiNDQ1MDAifQ */
