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

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJkYWE3Y2Q5YTcwNTlhYTYyZWJmM2Y0M2EwN2U4NzZjZSIsImNvbnRlbnRfc2hhMjU2IjoiNTA1Zjg0N2FlNmE5YmJjMjU1NGY5MTI0OGQzNDgwZDljMTY3ODI2ZDU5ZjQ0M2E2MzEyZDllZGM2ZTk2ZDI0OSIsImZpbGUiOiJzY3JpcHRzL2J1aWxkLm1qcyIsImZvcm1hdCI6Im5hbm9qc2xsbS1wcm92ZW5hbmNlLXYxIiwicHVibGljX2tleSI6ImFjZTA3YWM3ZTM0YTg1NzI2ZTFlODk4NmMyNjNiY2E5YmVhMzBhNjg4NTMxYzkzZDM4MzYyMWZkNzJlYWE5OGEiLCJzaWduYXR1cmUiOiI0ZTZkYzk0MzM4MTUxYjE5MTUwNjAwNTU2ZTE1MWYxOGEzZjNiMGNkMTE5YzRiMzFiZDIzODY3NTEyOGU2MDVmZDY4NDc2NzYwM2JlNWU4ZWJlNTFhZjM3NjZiYzU2NmQ4ZTU5NGU2ZTk3YzFjNTExMGRlNzMxMjZkMjAzOGUwMSJ9 */
