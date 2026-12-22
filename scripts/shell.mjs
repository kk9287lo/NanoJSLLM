#!/usr/bin/env node
import { spawnSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const isWin = process.platform === 'win32';
const isMac = process.platform === 'darwin';
const binName = isWin ? 'nanojsllm-shell.exe' : 'nanojsllm-shell';
const sharedName = isWin ? 'nanojsllm.dll' : isMac ? 'libnanojsllm.dylib' : 'libnanojsllm.so';
const releaseDir = path.join(root, 'shell', 'target', 'release');
const binPath = path.join(releaseDir, binName);
const rootBinPath = path.join(root, binName);

const rawArgs = process.argv.slice(2);
const forceBuild = rawArgs.includes('--rebuild-shell');
const passArgs = rawArgs.filter((a) => a !== '--rebuild-shell');

if (forceBuild || !fs.existsSync(binPath)) {
  console.log(`[NanoJSLLM-Shell] Building zero-crate Rust shell binary (${process.platform}/${process.arch})...`);
  const b = spawnSync('cargo', ['build', '--release', '--manifest-path', path.join(root, 'shell', 'Cargo.toml')], {
    cwd: root,
    stdio: 'inherit'
  });
  if (b.status !== 0) process.exit(b.status || 1);
  try {
    fs.copyFileSync(binPath, rootBinPath);
    if (!isWin) fs.chmodSync(rootBinPath, 0o755);
    const sharedSrc = path.join(releaseDir, sharedName);
    if (fs.existsSync(sharedSrc)) {
      fs.copyFileSync(sharedSrc, path.join(root, sharedName));
    }
  } catch {
    // Non-fatal if root copy is locked
  }
}

const child = spawn(binPath, ['--runtime-dir', root, ...passArgs], {
  cwd: root,
  stdio: 'inherit'
});
for (const sig of ['SIGINT', 'SIGTERM']) {
  process.on(sig, () => {
    try { child.kill(sig); } catch {}
  });
}
child.on('exit', (code, signal) => {
  if (signal) process.exit(128);
  process.exit(code ?? 0);
});
