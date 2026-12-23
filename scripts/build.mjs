#!/usr/bin/env node
// NanoJSLLM Single-File Builder — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
// Concatenates modular src/*.js parts into the zero-dependency single-file nanojsllm.js.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PARTS = [
  'src/runtime.js',
  'src/quant.js',
  'src/parser.js',
  'src/engine.js',
  'src/editor.js',
  'src/mesh.js'
];

const stripWm = (s) => s.replace(/\r?\n\/\* NJFP1\.[A-Za-z0-9_-]+ \*\/\r?\n?/g, '');
const out = PARTS.map((p) => stripWm(fs.readFileSync(path.join(ROOT, p), 'utf8'))).join('');
const dst = path.join(ROOT, 'nanojsllm.js');
fs.writeFileSync(dst, out, 'utf8');
console.log(`Built nanojsllm.js from ${PARTS.length} modules (${Buffer.byteLength(out)} bytes)`);

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJmYjlmYzQxM2MwNTcxMWI5NzM3ZjU1ZGZhOTdiNjRlYSIsImNvbnRlbnRfc2hhMjU2IjoiNTA1Zjg0N2FlNmE5YmJjMjU1NGY5MTI0OGQzNDgwZDljMTY3ODI2ZDU5ZjQ0M2E2MzEyZDllZGM2ZTk2ZDI0OSIsImZpbGUiOiJzY3JpcHRzL2J1aWxkLm1qcyIsImZvcm1hdCI6Im5hbm9qc2xsbS1wcm92ZW5hbmNlLXYxIiwicHVibGljX2tleSI6ImI2MjRjOTJiNTMwMjc2ODZjMjVhMTNhNDdlOTU5MjgwMzUwMGVjM2VhN2ZkZTZlYzI2MmFjZWIyODNjZmNhY2EiLCJzaWduYXR1cmUiOiIyZDc3MDMzODlhZTEwYTNiMDNlNzQ5ODlhNmFlOWY4YTEyYWYxYjlmODY5YzM1ZDZmMDUzNjhhM2ZkZGNiNGNiNjMwNWFmZjQzYjc1NWFhNTMxM2RiOGE0NWYxNjM1ODYxODg1NjhjMGFhYjY1YjUxODlkYzdkYTMzNTk4Y2UwZSJ9 */
