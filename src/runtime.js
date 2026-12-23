/* =========================================================
 * nanojsllm.js — NanoJSLLM (ゼロ依存・純粋 JS の 小型 Transformer 推論エンジン)
 * @author kk9287lo (Phoenix_APT)
 * @license MPL-2.0 — Copyright (c) 2026 kk9287lo (Phoenix_APT)
 * SPDX-License-Identifier: MPL-2.0
 *   .safetensors / .gguf (.ppuf) / llama2.c .bin を外部依存ゼロの純粋 JS で解析・推論する。
 *   - 実行コードを含みうる形式 (.pt の ZIP・.pkl/.bin の pickle) はヘッダ段階で拒否する。
 *   - ヘッダ長・範囲・型・形状・重なり・上限を検証してから読み込み、異常時は例外を投げず { ok: false, why } を返す。
 *   - F32 はコピーせず TypedArray ビューで参照し、量子化重み（19 形式）は推論時にオンザフライ復号する。
 *   - メインスレッド (window.NanoJSLLM)・WebWorker (self.NanoJSLLM)・Node.js/Bun/Deno/Edge で共通動作する。
 *   - WebGPU 非対応環境（モバイル・組込みブラウザ等）でもタイル化 CPU カーネルへ自動フォールバックする。
 *
 *   Design notes:
 *   KV-cache stays flat in typed arrays for predictable memory locality.
 *   Kernel loops unroll 4-way/32-way without external SIMD/WASM deps.
 *   9 core tensor dtypes (F32, F16, BF16, I8, Q8_0, Q4_0, Q4_K, Q6_K + meta) decode natively.
 *   2 container formats (.safetensors & .gguf) share one strict bounds-checked parser.
 *   8-dimension max tensor rank with overlap & alignment validation.
 *   7 safety guards block executable containers, bad URLs, and prototype pollution.
 *   Layers stream through RMSNorm, RoPE, GQA, and SwiGLU in deterministic order.
 *   OpenAI-compatible chat engine reuses KV prefixes across multi-turn sessions.
 *
 *   Pure JavaScript execution ensures portability across Node.js, Workers, and browsers.
 *   Hardware probing adapts file, header, tensor, and context budgets automatically.
 *   Optional WebGPU compute shader offloads large float matvecs with CPU fallback.
 *   Editor exports GGUF/Safetensors in a single zero-double-scan pass.
 *   Native memcpy copies untouched tensors directly into the output buffer.
 *   Immutable CRC32-verified backups protect original weights during model surgery.
 *   XSS-safe DOM updates and strict CSP policies guard all studio pages.
 *   Auto-caching via Cache API accelerates repeated remote model loads.
 *   Prefix matching skips redundant prompt steps on follow-up turns.
 *   Tiny single-file footprint keeps distribution and auditing effortless.
 * ========================================================= */
(function (G) {
  'use strict';
  /* Default resource limits (adjusted dynamically by probeSync/probe) */
  const BASE_LIM = { file: 512 * 1024 * 1024, head: 16 * 1024 * 1024, tensors: 8192, dims: 8, name: 256, kv: 8192, str: 1 << 20, dim: 0x7fffffff, elems: 1 << 29, depth: 3, ctx: 4096 };
  const LIM = Object.assign({}, BASE_LIM);
  const MB = 1024 * 1024, GB = 1024 * MB;
  let HW_GPU = null;   /* 非同期プローブで 取れた グラボ情報 の 控え */
  let _webglGpuProbed = false, _webglGpuName = null;
  const deferTick = (fn) => (typeof setTimeout === 'function' ? setTimeout(fn, 0) : Promise.resolve().then(fn));
  const detectViewport = (win) => {
    const w = win || (typeof window !== 'undefined' ? window : null);
    if (!w) return { formFactor: 'unknown', orientation: 'unknown', width: 0, height: 0, dpr: 1, touch: false };
    const width = Math.max(0, Number(w.innerWidth || (w.screen && w.screen.width) || 0));
    const height = Math.max(0, Number(w.innerHeight || (w.screen && w.screen.height) || 0));
    const dpr = Number(w.devicePixelRatio || 1) || 1;
    const nav = w.navigator || (typeof navigator !== 'undefined' ? navigator : null);
    const ua = String((nav && nav.userAgent) || '');
    const maxTouch = Number((nav && nav.maxTouchPoints) || 0);
    const coarse = typeof w.matchMedia === 'function' ? !!w.matchMedia('(pointer: coarse)').matches : false;
    const touch = maxTouch > 0 || coarse || ('ontouchstart' in w);
    const shortSide = Math.min(width, height);
    const longSide = Math.max(width, height);
    const isIPadOS = /Macintosh/i.test(ua) && maxTouch > 1;
    const isPhoneUA = /iPhone|iPod|Android.*Mobile|Windows Phone/i.test(ua);
    const isTabletUA = isIPadOS || /iPad|Tablet|PlayBook|Silk/i.test(ua) || (/Android/i.test(ua) && !/Mobile/i.test(ua));
    let formFactor = 'desktop';
    if (width > 0 && height > 0) {
      if (width < 640 || (touch && shortSide < 540) || (isPhoneUA && shortSide < 640)) {
        formFactor = 'phone';
      } else if (isTabletUA || (width <= 1024 && height <= 1366 && (touch || width <= 960)) || (touch && shortSide >= 540 && longSide <= 1366)) {
        formFactor = 'tablet';
      }
    } else if (isPhoneUA) formFactor = 'phone';
    else if (isTabletUA) formFactor = 'tablet';
    let orientation = width >= height ? 'landscape' : 'portrait';
    try {
      if (w.screen && w.screen.orientation && typeof w.screen.orientation.type === 'string') {
        if (w.screen.orientation.type.startsWith('portrait')) orientation = 'portrait';
        else if (w.screen.orientation.type.startsWith('landscape')) orientation = 'landscape';
      }
    } catch (e) { /* 無視 */ }
    return { formFactor: formFactor, orientation: orientation, width: width, height: height, dpr: dpr, touch: touch };
  };
  const probeSync = () => {
    const isBun = typeof Bun !== 'undefined';
    const isDeno = typeof Deno !== 'undefined';
    const isNode = !isBun && !isDeno && typeof process !== 'undefined' && !!(process.versions && process.versions.node);
    const isCF = typeof WebSocketPair !== 'undefined' || (typeof navigator !== 'undefined' && /Cloudflare-Workers/i.test(navigator.userAgent || ''));
    const isWorker = typeof window === 'undefined' && typeof importScripts === 'function';
    const env = isBun ? 'bun' : isDeno ? 'deno' : isNode ? 'node' : isCF ? 'cloudflare-worker' : isWorker ? 'worker' : (typeof window !== 'undefined' ? 'browser' : 'edge');
    const vp = env === 'browser' ? detectViewport() : { formFactor: 'unknown', orientation: 'unknown', width: 0, height: 0, dpr: 1, touch: false };
    const hw = { env: env, ramTotal: null, ramFree: null, heapLimit: null, heapUsed: null, vramTotal: null, vramFree: null, gpuName: null, maxBuffer: null, cores: (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || null, formFactor: vp.formFactor, orientation: vp.orientation, viewport: vp, probed: !!HW_GPU };
    if ((isNode || isBun) && typeof require === 'function') {
      try {
        const os = require('os');
        hw.ramTotal = os.totalmem();
        hw.ramFree = os.freemem();
        if (!hw.cores && os.cpus) hw.cores = os.cpus().length;
      } catch (e) { /* 無視 */ }
      try {
        const v8 = require('v8');
        hw.heapLimit = v8.getHeapStatistics().heap_size_limit;
      } catch (e) { /* 無視 */ }
      try {
        const bufMod = require('buffer');
        if (bufMod && bufMod.constants && bufMod.constants.MAX_LENGTH) hw.maxBuffer = bufMod.constants.MAX_LENGTH;
      } catch (e) { /* 無視 */ }
      if (typeof process !== 'undefined' && process.platform === 'darwin' && hw.ramTotal) {
        hw.vramTotal = hw.ramTotal;
        hw.vramFree = hw.ramFree;
        hw.gpuName = hw.gpuName || 'Apple Unified Memory';
      }
    } else if (isDeno && typeof Deno.systemMemoryInfo === 'function') {
      try {
        const mi = Deno.systemMemoryInfo();
        if (mi && mi.total) hw.ramTotal = mi.total * 1024;
        if (mi && mi.available) hw.ramFree = mi.available * 1024;
      } catch (e) { /* 無視 */ }
    } else if (isCF || env === 'edge') {
      hw.ramTotal = 128 * MB;
      hw.ramFree = 96 * MB;
    } else {
      const nav = typeof navigator !== 'undefined' ? navigator : null;
      if (nav && typeof nav.deviceMemory === 'number' && nav.deviceMemory > 0) hw.ramTotal = nav.deviceMemory * GB;
      const perf = typeof performance !== 'undefined' ? performance : null;
      if (perf && perf.memory) {
        if (typeof perf.memory.jsHeapSizeLimit === 'number') hw.heapLimit = perf.memory.jsHeapSizeLimit;
        if (typeof perf.memory.usedJSHeapSize === 'number') hw.heapUsed = perf.memory.usedJSHeapSize;
      }
      if (typeof document !== 'undefined') {
        if (!_webglGpuProbed) {
          _webglGpuProbed = true;
          try {
            const cv = document.createElement('canvas');
            const gl = cv && (cv.getContext('webgl2') || cv.getContext('webgl'));
            if (gl) {
              const dbg = gl.getExtension('WEBGL_debug_renderer_info');
              if (dbg) _webglGpuName = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || null;
              const lose = gl.getExtension('WEBGL_lose_context');
              if (lose) lose.loseContext();
            }
          } catch (e) { /* 無視 */ }
        }
        if (_webglGpuName) hw.gpuName = _webglGpuName;
      }
    }
    if (HW_GPU) {
      if (HW_GPU.vramTotal) hw.vramTotal = HW_GPU.vramTotal;
      if (HW_GPU.vramFree) hw.vramFree = HW_GPU.vramFree;
      if (HW_GPU.gpuName) hw.gpuName = HW_GPU.gpuName;
      if (HW_GPU.maxBuffer && (!hw.maxBuffer || HW_GPU.maxBuffer < hw.maxBuffer)) hw.maxBuffer = HW_GPU.maxBuffer;
    }
    return hw;
  };
  const calcLimits = (hw) => {
    let ramBudget = 512 * MB;
    const maxSingleBuffer = hw.maxBuffer ? Math.min(hw.maxBuffer, 4 * GB) : 2 * GB;
    if (hw.env === 'node' || hw.env === 'bun' || hw.env === 'deno') {
      const avail = hw.ramFree || (hw.ramTotal ? hw.ramTotal * 0.75 : 512 * MB);
      ramBudget = Math.floor(avail * 0.82);
    } else if (hw.env === 'cloudflare-worker' || hw.env === 'edge') {
      ramBudget = Math.floor((hw.ramFree || 96 * MB) * 0.7);
    } else {
      if (hw.ramTotal) ramBudget = Math.floor(hw.ramTotal * (hw.ramTotal > 16 * GB ? 0.65 : 0.35));
      else if (hw.heapLimit) ramBudget = Math.floor((hw.heapLimit - (hw.heapUsed || 0)) * 0.7);
      if (hw.heapLimit && (!hw.ramTotal || hw.ramTotal <= 16 * GB)) ramBudget = Math.min(ramBudget, Math.floor(hw.heapLimit * 0.85));
      if (!hw.ramTotal || hw.ramTotal <= 8 * GB) ramBudget = Math.min(ramBudget, 2 * GB);
    }
    ramBudget = Math.min(Number.MAX_SAFE_INTEGER, Math.max(32 * MB, ramBudget));
    const vramAvail = hw.vramFree || (hw.vramTotal ? Math.floor(hw.vramTotal * 0.88) : null);
    const vramBudget = vramAvail ? Math.min(Number.MAX_SAFE_INTEGER, Math.max(32 * MB, vramAvail)) : null;
    const file = Math.max(32 * MB, Math.min(ramBudget, maxSingleBuffer));
    const maxStreamBytes = Math.min(Number.MAX_SAFE_INTEGER, ramBudget + (vramBudget || 0));
    const head = Math.min(256 * MB, Math.max(4 * MB, Math.floor(Math.max(file, ramBudget) / 16)));
    const tensors = Math.max(4096, Math.min(262144, Math.floor(Math.max(file, ramBudget) / (16 * 1024))));
    const elems = Math.min(0x1fffffffffffff, Math.max(1 << 28, Math.floor(Math.max(file, maxStreamBytes) * 8)));
    const effScaleB = Math.max(ramBudget, vramBudget || 0);
    const ctx = effScaleB >= 64 * GB ? 131072 : effScaleB >= 16 * GB ? 32768 : effScaleB >= 1024 * MB ? 8192 : effScaleB >= 256 * MB ? 4096 : 2048;
    const recommendedMaxModelBytes = (hw.env === 'cloudflare-worker' || hw.env === 'edge')
      ? file
      : Math.max(ramBudget, vramBudget || 0);
    return {
      file: file, maxSingleBuffer: maxSingleBuffer, maxStreamBytes: maxStreamBytes,
      head: head, tensors: tensors, dims: BASE_LIM.dims, name: BASE_LIM.name,
      kv: tensors, str: BASE_LIM.str, dim: BASE_LIM.dim, elems: elems, depth: BASE_LIM.depth, ctx: ctx,
      ramBudget: ramBudget, vramBudget: vramBudget, recommendedMaxModelBytes: recommendedMaxModelBytes
    };
  };
  const edgeProfile = (hwIn) => {
    const hw = hwIn || probeSync(), lim = calcLimits(hw);
    const mem = hw.ramTotal || lim.ramBudget;
    const tier = (hw.env === 'cloudflare-worker' || hw.env === 'edge' || mem < 256 * MB) ? 'edge-tiny'
      : (mem < 2 * GB || hw.formFactor === 'phone') ? 'mobile'
      : mem < 16 * GB ? 'desktop'
      : 'workstation';
    const maxConcurrentModels = tier === 'edge-tiny' ? 1 : tier === 'mobile' ? 2 : tier === 'desktop' ? 4 : 8;
    const recommendedQuant = (tier === 'edge-tiny' || tier === 'mobile') ? 'Q4_0' : tier === 'desktop' ? 'Q8_0' : 'F16';
    const sliceMs = (tier === 'edge-tiny' || tier === 'mobile') ? 8 : 16;
    return { env: hw.env, tier: tier, formFactor: hw.formFactor || 'unknown', orientation: hw.orientation || 'unknown', maxConcurrentModels: maxConcurrentModels, recommendedQuant: recommendedQuant, maxCtx: lim.ctx, sliceMs: sliceMs, budgetBytes: lim.recommendedMaxModelBytes, ramBudget: lim.ramBudget, vramBudget: lim.vramBudget, gpuName: hw.gpuName };
  };
  const limits = () => {
    const L = calcLimits(probeSync());
    for (const k in L) if (k in BASE_LIM) LIM[k] = L[k];
    return L;
  };
  const probe = async (opt) => {
    if (opt && opt.force) HW_GPU = null;
    const hw = probeSync();
    if (!HW_GPU) {
      const found = { vramTotal: null, vramFree: null, gpuName: null, maxBuffer: null };
      if (hw.env === 'node' && typeof require === 'function') {
        await new Promise((resolve) => {
          try {
            const cp = require('child_process');
            cp.execFile('nvidia-smi', ['--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'], { timeout: 1500 }, (err, stdout) => {
              if (!err && stdout) {
                const lines = String(stdout).trim().split(/\r?\n/);
                let best = 0, sumTot = 0, sumFree = 0, gpuCnt = 0, leadName = null;
                for (const ln of lines) {
                  const ps = ln.split(',').map((s) => s.trim());
                  if (ps.length >= 3) {
                    const tot = Number(ps[1]) * MB, free = Number(ps[2]) * MB;
                    if (isFinite(tot) && tot > 0) {
                      gpuCnt++;
                      sumTot += tot;
                      sumFree += (isFinite(free) && free > 0 ? free : Math.floor(tot * 0.88));
                      if (tot > best) { best = tot; leadName = ps[0]; }
                    }
                  }
                }
                if (gpuCnt > 0) {
                  found.gpuName = gpuCnt > 1 ? (gpuCnt + 'x ' + leadName) : leadName;
                  found.vramTotal = sumTot;
                  found.vramFree = sumFree;
                }
              }
              resolve();
            });
          } catch (e) { resolve(); }
        });
        if (!found.vramTotal && process.platform === 'linux') {
          try {
            const fs = require('fs');
            let sumV = 0;
            for (const c of fs.readdirSync('/sys/class/drm')) {
              const p = '/sys/class/drm/' + c + '/device/mem_info_vram_total';
              if (fs.existsSync(p)) {
                const v = Number(fs.readFileSync(p, 'utf8').trim());
                if (isFinite(v) && v > 0) sumV += v;
              }
            }
            if (sumV > 0) { found.vramTotal = sumV; found.vramFree = Math.floor(sumV * 0.88); }
          } catch (e) { /* 無視 */ }
        }
      } else if (typeof navigator !== 'undefined' && navigator.gpu && typeof navigator.gpu.requestAdapter === 'function') {
        try {
          const ad = await navigator.gpu.requestAdapter();
          if (ad) {
            if (ad.limits && ad.limits.maxBufferSize) found.maxBuffer = ad.limits.maxBufferSize;
            const ai = ad.info || (typeof ad.requestAdapterInfo === 'function' ? await ad.requestAdapterInfo() : null);
            if (ai) found.gpuName = ai.description || ai.device || ai.vendor || null;
          }
        } catch (e) { /* 無視 */ }
      }
      HW_GPU = found;
    }
    const finalHw = probeSync();
    return { hw: finalHw, limits: calcLimits(finalHw) };
  };
  /* 型: b=1 個の バイト数・blk/bb=量子化の 塊(個数/バイト数)・run=この 読み手で 数に 戻せる */

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJmYjlmYzQxM2MwNTcxMWI5NzM3ZjU1ZGZhOTdiNjRlYSIsImNvbnRlbnRfc2hhMjU2IjoiMmI3Mjc1NWJhYjNmM2QzMDJkMzFmZmJjY2QyODIxMmY1M2Y2NjIzNzI3OGE3ZjMxNmIxYTYwNGViOGNlYTQ4ZSIsImZpbGUiOiJzcmMvcnVudGltZS5qcyIsImZvcm1hdCI6Im5hbm9qc2xsbS1wcm92ZW5hbmNlLXYxIiwicHVibGljX2tleSI6ImI2MjRjOTJiNTMwMjc2ODZjMjVhMTNhNDdlOTU5MjgwMzUwMGVjM2VhN2ZkZTZlYzI2MmFjZWIyODNjZmNhY2EiLCJzaWduYXR1cmUiOiIxMzQyN2IxOGMxMWY3YjBiMTk2OGZkOWFlOWIyNDQwNmQ5YjgyMGU2M2Q4YmM0ZDhhZjk2ZTkwNWZkYzc0M2JlMTJhNWJjYzBmZDgxY2VhYWIxZmI5ZDUxZWVkZGYxMDZiNjhhMDI3N2Q4ZmE3YmJiNDRhNTlmZGVkNmNlOGMwOCJ9 */
