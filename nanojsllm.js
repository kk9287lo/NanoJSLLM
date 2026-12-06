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
        try {
          const cv = document.createElement('canvas');
          const gl = cv && (cv.getContext('webgl2') || cv.getContext('webgl'));
          if (gl) {
            const dbg = gl.getExtension('WEBGL_debug_renderer_info');
            if (dbg) hw.gpuName = gl.getParameter(dbg.UNMASKED_RENDERER_WEBGL) || null;
          }
        } catch (e) { /* 無視 */ }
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
    if (hw.env === 'node' || hw.env === 'bun' || hw.env === 'deno') {
      const avail = hw.ramFree || (hw.ramTotal ? hw.ramTotal * 0.5 : 512 * MB);
      ramBudget = Math.floor(avail * 0.65);
      const maxBuf = hw.maxBuffer ? Math.min(hw.maxBuffer, 4 * GB) : 2 * GB;
      ramBudget = Math.min(ramBudget, maxBuf);
    } else if (hw.env === 'cloudflare-worker' || hw.env === 'edge') {
      ramBudget = Math.floor((hw.ramFree || 96 * MB) * 0.7);
    } else {
      if (hw.ramTotal) ramBudget = Math.floor(hw.ramTotal * 0.35);
      else if (hw.heapLimit) ramBudget = Math.floor((hw.heapLimit - (hw.heapUsed || 0)) * 0.7);
      if (hw.heapLimit) ramBudget = Math.min(ramBudget, Math.floor(hw.heapLimit * 0.85));
      ramBudget = Math.min(ramBudget, 2 * GB);
    }
    ramBudget = Math.max(32 * MB, ramBudget);
    const vramAvail = hw.vramFree || (hw.vramTotal ? Math.floor(hw.vramTotal * 0.8) : null);
    const vramBudget = vramAvail ? Math.max(32 * MB, Math.min(vramAvail, hw.maxBuffer || vramAvail)) : null;
    const file = ramBudget;
    const head = Math.min(64 * MB, Math.max(4 * MB, Math.floor(file / 16)));
    const tensors = Math.max(4096, Math.min(65536, Math.floor(file / (16 * 1024))));
    const elems = Math.min(0x1fffffffffffff, Math.max(1 << 28, Math.floor(file * 8)));
    const ctx = file >= 1024 * MB ? 8192 : file >= 256 * MB ? 4096 : 2048;
    const recommendedMaxModelBytes = vramBudget ? Math.min(file, vramBudget) : file;
    return {
      file: file, head: head, tensors: tensors, dims: BASE_LIM.dims, name: BASE_LIM.name,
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
                let best = 0;
                for (const ln of lines) {
                  const ps = ln.split(',').map((s) => s.trim());
                  if (ps.length >= 3) {
                    const tot = Number(ps[1]) * MB, free = Number(ps[2]) * MB;
                    if (isFinite(tot) && tot > best) {
                      best = tot; found.gpuName = ps[0]; found.vramTotal = tot;
                      found.vramFree = isFinite(free) && free > 0 ? free : Math.floor(tot * 0.8);
                    }
                  }
                }
              }
              resolve();
            });
          } catch (e) { resolve(); }
        });
        if (!found.vramTotal && process.platform === 'linux') {
          try {
            const fs = require('fs');
            for (const c of fs.readdirSync('/sys/class/drm')) {
              const p = '/sys/class/drm/' + c + '/device/mem_info_vram_total';
              if (fs.existsSync(p)) {
                const v = Number(fs.readFileSync(p, 'utf8').trim());
                if (isFinite(v) && v > (found.vramTotal || 0)) { found.vramTotal = v; found.vramFree = Math.floor(v * 0.8); }
              }
            }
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
  const TY = {
    F32: { b: 4, run: 1 }, F16: { b: 2, run: 1 }, BF16: { b: 2, run: 1 }, I8: { b: 1, run: 1 },
    Q8_0: { blk: 32, bb: 34, run: 1 }, Q4_0: { blk: 32, bb: 18, run: 1 }, I2_S: { blk: 4, bb: 1, run: 1 },
    /* 読めるが 動かせない(形と 大きさだけ) */
    F64: { b: 8 }, I16: { b: 2 }, I32: { b: 4 }, I64: { b: 8 }, U8: { b: 1 }, U16: { b: 2 }, U32: { b: 4 }, U64: { b: 8 }, BOOL: { b: 1 },
    F8_E4M3: { b: 1, run: 1 }, F8_E5M2: { b: 1, run: 1 },
    Q4_1: { blk: 32, bb: 20, run: 1 }, Q5_0: { blk: 32, bb: 22, run: 1 }, Q5_1: { blk: 32, bb: 24, run: 1 }, Q8_1: { blk: 32, bb: 36, run: 1 },
    Q2_K: { blk: 256, bb: 84, run: 1 }, Q3_K: { blk: 256, bb: 110, run: 1 }, Q4_K: { blk: 256, bb: 144, run: 1 }, Q5_K: { blk: 256, bb: 176, run: 1 }, Q6_K: { blk: 256, bb: 210, run: 1 }, Q8_K: { blk: 256, bb: 292, run: 1 },
    IQ2_XXS: { blk: 256, bb: 66, run: 1 }, IQ2_XS: { blk: 256, bb: 74, run: 1 }, IQ3_XXS: { blk: 256, bb: 98, run: 1 }, IQ1_S: { blk: 256, bb: 50 },
    IQ4_NL: { blk: 32, bb: 18, run: 1 }, IQ3_S: { blk: 256, bb: 110, run: 1 }, IQ2_S: { blk: 256, bb: 82, run: 1 }, IQ4_XS: { blk: 256, bb: 136, run: 1 },
    IQ1_M: { blk: 256, bb: 56 },
    TQ1_0: { blk: 256, bb: 54, run: 1 }, TQ2_0: { blk: 256, bb: 66, run: 1 }, MXFP4: { blk: 32, bb: 17, run: 1 },
    Q2_0_g64: { blk: 64, bb: 18, run: 1 },
    PTQ1_0: { blk: 128, bb: 28, run: 1 },
  };
  const KVALUES_IQ4NL = new Int8Array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]);
  const KVALUES_MXFP4 = new Int8Array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]);
  const E8M0_HALF = new Float32Array(256);
  { E8M0_HALF[0] = Math.pow(2, -128); E8M0_HALF[1] = Math.pow(2, -127); for (let e = 2; e < 256; e++) E8M0_HALF[e] = Math.pow(2, e - 128); }
  const _decB64 = (s) => {
    if (typeof Buffer === 'function') return new Uint8Array(Buffer.from(s, 'base64'));
    const bin = atob(s), o = new Uint8Array(bin.length); for (let i = 0; i < bin.length; i++) o[i] = bin.charCodeAt(i); return o;
  };
  const IQ_GRIDS_RAW = _decB64('CAgICAgICAgrCAgICAgICBkZCAgICAgICCsICAgICAgrKwgICAgICBkIGQgICAgICBkZCAgICAgICCsICAgICCsIKwgICAgICCsrCAgICAgrKysICAgICBkICBkICAgICBkIGQgICAgICBkZCAgICAgrGRkICAgIGQgrGQgICAgIGSsZCAgICAgICCsICAgIKwgIKwgICAgrKwgrCAgICCsIKysICAgIGQgICBkICAgIGQgIGQgICAgIGQgZCAgIGRkZCBkICAgICAgZGQgICAgZCCsZCAgICCsZKxkICAgICAgIKwgICCsICAgrCAgIKwgrCCsICAgrCAgrKwgICBkICAgIGQgICBkICAgZCAgICBkICBkICBkIKwgIGQgICBkrCAgZCAgICAgZCBkICCsICBkIGQgICCsIGQgZCAgICCsZCBkICBkICCsIGQgICBkIKwgZCAgICBkrCBkICAgZKysIGQgICAgICBkZCAgrCAgIGRkICAgrCAgZGQgICAgrCBkZCAgrGQgZGRkICBkrKxkZGQgICAgIKxkZCAgZCBkrGRkICBkrCAgrGQgICAgZCCsZCAgICAgZKxkICAgZCCsrGQgICBkrKysZCAgICAgICCsICBkZCAgIKwgICCsICAgrCAgIGRkICCsICAgrKwgIKwgIGQgIGQgrCAgIGQgZCCsICAgIGRkIKwgIKwgZGQgrCAgIKwgrCCsICAgZCAgZKwgICAgIGRkrCAgrCAgIKysICAgZGQgrKwgIGQgICAgIGQgIGQgICAgZCAgIGQgICBkIGQgrCAgIGQgICAgZCAgZCAgIKxkICBkICBkIKwgIGQgICBkrCAgZCBkZGSsICBkICAgICBkIGQgIKwgIGQgZCAgIKwgZCBkICAgZGRkIGQgrKxkZGQgZCAgICCsZCBkICBkrCCsIGQgZGQgZKwgZCAgICAgIGRkICCsICAgZGQgICCsICBkZCBkZKwgIGRkIGSsIGQgZGQgICAgrCBkZCAgrGQgZGRkIKwgrGRkZGQgICAgIKxkZCCsZGQgrGRkIGQgICAgrGQgIGQgICCsZCAgIGQgIKxkICAgIGQgrGQgZCAgrCCsZCAgICAgZKxkIGRkICBkrGQgICCsrGSsZCBkIGRkrKxkICAgICAgIKwgrCAgICAgrCCsrCAgICCsICBkIGQgIKwgZCCsZCAgrCAgICCsICCsIKwgIKwgIKwgZKysIGQgrCAgrCBkZCCsICAgICCsIKwgrCAgIKwgrCBkICAgIGSsICBkICAgZKwgICBkICBkrCAgICBkIGSsIKxkZGQgZKwgICAgIGRkrCBkICBkZGSsICBkrGRkZKwgICBkrKxkrCAgrCAgIKysICAgrCAgrKwgIGRkrCCsrCAgZCBkrKysIGQgICAgICBkIGQgICAgIGQgIGQgICAgZCCsZCAgICBkZCCsICAgIGQgZKwgICAgZCAgIGQgICBkIKwgZCAgIGSsZGRkICAgZCAgrGQgICBkZCAgrCAgIGQgZCCsICAgZCAgZKwgICBkICAgIGQgIGQgIKwgZCAgZGQgrGRkICBkICAgrGQgIGRkZCCsZCAgZGQgICCsICBkICBkIKwgIGQgrCBkrCAgZKxkZGSsICBkIKysZKwgIGQgICAgIGQgZCCsICAgZCBkICCsICBkIGQgICCsIGQgZGSsZKwgZCBkrCBkIGRkIGQgZKwgZGQgZCAgICCsZCBkZCAgICCsIGQgZCAgIKwgZCAgZCAgrCBkICAgZCCsIGRkZCBkIKwgZCAgICBkrCBkIKxkZGSsIGRkIKxkZKwgZKwgIKxkrCBkZGQgZKysIGQgIGSsrKwgZCAgICAgIGRkIKwgICAgZGRkIGQgICBkZGSsZCAgIGRkICCsICAgZGQgICCsICBkZCCsIKwgIGRkIGQgIGQgZGSsICBkZCBkZCBkrKxkIGRkZCBkrKwgZGQgIGSsIGRkZKwgZKwgZGRkrKwgIGRkZGRkICAgrGRkZCBkZGSsZGRkICAgICCsZGRkIGQgIKxkZGSsZCAgrGRkIGSsZCCsZGQgICBkZKxkZCCsICCsrGRkIGQgICAgrGQgIGQgICCsZCAgIGQgIKxkIKysZCAgrGQgICAgZCCsZGRkZGRkIKxkIKxkIKwgrGQgIKxkrCCsZCAgICAgZKxkZGQgICBkrGQgIGQgZGSsZKwgZCBkZKxkIGQgrGRkrGSsICBkIKysZCAgICAgICCsrCAgICAgIKysrCAgICAgrGQgIGQgICCsrCAgrCAgIKwgZCAgZCAgrCCsZCBkICCsICAgZGQgIKxkIGQgrCAgrGQgICAgZCCsIGQgICBkIKwgIGQgIGQgrGRkZCAgZCCsICAgZCBkIKwgIKxkIGQgrCAgICBkZCCsrGQgZGRkIKwgZGSsZGQgrGSsICCsZCCsICAgZKxkIKwgIKxkrGQgrKwgICAgrCCsIGQgIGSsIKxkIGQgrKwgrCBkICAgIGSsICBkICAgZKwgZKwgICBkrCAgIGQgIGSsZCCsrCAgZKysZGQgZCBkrCAgIKxkIGSsZGQgZKwgZKwgICAgIGRkrKwgrCAgZGSsIGQgZCBkZKxkIGRkZGRkrGQgIKwgrGSsICCsIGSsZKysICAgICCsrCAgZGQgIKysZGQgrCAgrKxkrCAgZCCsrCAgICCsIKysIKxkICBkrKwgIGRkIKysrCBkICBkrKysICAgICAgICCsICAgICAgIGRkICAgICAgIKwgICAgICCsrCAgICAgIGQgZCAgICAgIGRkICAgICCsZGQgICAgIGSsZCAgICAgICCsICAgICCsIKwgICAgIGRkrCAgICAgIKysICAgICBkICBkICAgICBkIGQgICAgrGQgZCAgICBkrCBkICAgICAgZGQgICAgrCBkZCAgICBkZGRkICAgICCsZGQgICAgZCCsZCAgICAgZKxkICAgICAgIKwgICAgrCAgrCAgICBkZCCsICAgICCsIKwgICAgZCBkrCAgICAgZGSsICAgIGSsZKwgICAgICCsrCAgICBkICAgZCAgICBkICBkICAgrGQgIGQgICBkrCAgZCAgICAgZCBkICAgrCBkIGQgICBkZGQgZCAgICCsZCBkICAgrKxkIGQgICBkIKwgZCAgICBkrCBkICAgICAgZGQgICCsICBkZCAgIGRkIGRkICAgIKwgZGQgICBkIGRkZCAgICBkZGRkICAgICCsZGQgICAgrKxkZCAgIGQgIKxkICAgIGQgrGQgICAgIGSsZCAgICAgICCsICAgrCAgIKwgICBkZCAgrCAgICCsICCsICAgZCBkIKwgICAgZGQgrCAgICAgrCCsICAgZCAgZKwgICAgZCBkrCAgICAgZGSsICAgZGRkZKwgICAgICCsrCAgIKysIKysICAgZCAgICBkICAgZCAgIGQgIKxkICAgZCAgZKwgICBkICAgIGQgIGQgIKwgZCAgZCAgZGRkICBkICAgrGQgIGQgIGQgrCAgZCAgIGSsICBkICAgICBkIGQgIKwgIGQgZCAgZGQgZCBkICAgrCBkIGQgIGQgZGQgZCAgIGRkZCBkICCsZGRkIGQgICAgrGQgZCAgZCAgrCBkICAgZCCsIGQgICAgZKwgZCAgICAgIGRkICCsICAgZGQgIGRkICBkZCAgIKwgIGRkICBkIGQgZGQgICBkZCBkZCAgICCsIGRkICBkICBkZGQgICBkIGRkZCAgICBkZGRkICBkIKxkZGQgICAgIKxkZCAgZCAgIKxkICAgZCAgrGQgICAgZCCsZCAgrGSsIKxkICAgICBkrGQgIKwgIGSsZCAgIGQgrKxkICAgICAgIKwgIKwgICAgrCAgZGQgICCsICAgrCAgIKwgIKysICAgrCAgZCBkICCsICAgZGQgIKwgICAgrCAgrCAgZGSsICCsICBkICBkIKwgICBkIGQgrCAgICBkZCCsICAgrGRkIKwgICAgIKwgrCAgICCsrCCsICCsrKysIKwgIGQgICBkrCAgIGQgIGSsICAgIGQgZKwgICAgIGRkrCAgZCAgrGSsICBkrCCsZKwgICAgICCsrCAgICCsIKysICAgrKwgrKwgIKxkZKysrCAgICCsrKysICBkICAgICBkICBkICAgIGQgrGQgICAgZCBkrCAgICBkICAgZCAgIGQgrCBkICAgZCBkZGQgICBkICCsZCAgIGQgZCCsICAgZCAgZKwgICBkICAgIGQgIGQgrCAgZCAgZCBkZCBkICBkICCsIGQgIGQgZCBkZCAgZCAgZGRkICBkICAgrGQgIGQgrKysZCAgZCBkICCsICBkICBkIKwgIGQgICBkrCAgZCAgICAgZCBkIKwgICBkIGQgZGQgIGQgZCAgrCAgZCBkIGQgZCBkIGQgIGRkIGQgZCAgIKwgZCBkIGQgIGRkIGQgIGQgZGQgZCAgIGRkZCBkICAgIKxkIGQgIGRkrGQgZCCsZGSsZCBkIGQgICCsIGQgIGQgIKwgZCCsZCAgrCBkICAgZCCsIGQgICAgZKwgZCAgIKxkrCBkICAgICAgZGQgrCAgICBkZCBkZCAgIGRkICCsICAgZGQgZCBkICBkZCAgZGQgIGRkICAgrCAgZGQgZCAgZCBkZCAgZCBkIGRkIGSsIGQgZGQgICBkZCBkZCAgZKxkIGRkICAgIKwgZGQgZCAgIGRkZCAgZCAgZGRkICAgZCBkZGQgICAgZGRkZCAgICAgrGRkICBkZCCsZGQgZKwgZKxkZCBkICAgIKxkICBkICAgrGQgICBkICCsZCCsIGQgIKxkICAgIGQgrGQgIGRkZCCsZCCsZCCsIKxkICAgICBkrGQgZGQgIGSsZCCsZKxkZKxkIGQgZGSsrGQgZKysrKysZCAgICAgICCsIKwgICAgIKwgZGQgICAgrCAgrCAgICCsIKysICAgIKwgZCBkICAgrCAgZGQgICCsICAgrCAgIKwgZCAgZCAgrCAgZCBkICCsICAgZGQgIKwgICAgrCAgrCAgIKysICCsIGQgICBkIKwgIGQgIGQgrCAgIGQgZCCsICAgIGRkIKwgIKwgZGQgrCBkZKxkZCCsICAgICCsIKwgrCCsIKwgrCAgICCsrCCsICCsrKysIKwgZCAgICBkrCAgZCAgIGSsICAgZCAgZKwgZKysICBkrCAgICBkIGSsICAgICBkZKwgZCAgZGRkrCCsIGRkZGSsIGSsZKxkZKwgZCAgIKxkrCCsrGQgrGSsIKxkrKysZKwgICAgICCsrCAgrCAgIKysIKysICAgrKwgICCsICCsrCBkZGRkIKysICCsIKwgrKwgrCCsrCCsrCAgrKxkZKysICAgZKxkrKwgIKwgIKysrCAgIKwgrKysIKwgIKysrKwgIKwgrKysrCCsrCCsrKysIGQgICAgICBkIGQgICAgIGSsZCAgICAgZGSsICAgICBkICBkICAgIGSsIGQgICAgZGRkZCAgICBkIKxkICAgIGRkIKwgICAgZCBkrCAgICBkICAgZCAgIGSsICBkICAgZGRkIGQgICBkIKwgZCAgIGSsrCBkICAgZGQgZGQgICBkIGRkZCAgIGQgIKxkICAgZGRkrGQgICBkZCAgrCAgIGQgZCCsICAgZCAgZKwgICBkICAgIGQgIGSsICAgZCAgZGRkICBkICBkIKwgIGQgIGRkIGQgZCAgZCBkZCBkICBkICCsIGQgIGRkICBkZCAgZCBkIGRkICBkICBkZGQgIGQgICCsZCAgZGRkIKxkICBkrCCsrGQgIGRkICAgrCAgZCBkICCsICBkICBkIKwgIGSsIGQgrCAgZGSsrCCsICBkICAgZKwgIGQgICAgIGQgZKwgICAgZCBkZGQgICBkIGQgrCAgIGQgZGQgZCAgZCBkIGRkICBkIGRkrGQgIGQgZCAgrCAgZCBkZCAgZCBkIGQgZCBkIGQgZCAgZGQgZCBkICAgrCBkIGQgZGSsIGQgZGQgICBkZCBkIGQgIGRkIGQgIGQgZGQgZCBkrCBkZCBkICAgZGRkIGSsrGSsZGQgZCAgICCsZCBkrKwgIKxkIGQgZCBkrGQgZCAgZGSsZCBkZCAgICCsIGQgZCAgIKwgZCAgZCAgrCBkICAgZCCsIGRkZCBkIKwgZCBkZGQgrCBkrCCsZCCsIGQgICAgZKwgZGQgZCBkrCBkIGQgZGSsIGQgIGRkZKwgZGSsrGRkrCBkIGQgIKysIGQgICAgICBkZKwgICAgIGRkZGQgICAgZGQgrCAgICBkZGQgZCAgIGRkIGRkICAgZGQgIKwgICBkZCCsrCAgIGRkZCAgZCAgZGQgZCBkICBkZCAgZGQgIGRkICAgrCAgZGRkICAgZCBkZCBkICBkIGRkICBkIGQgZGRkZGQgZCBkZCAgIGRkIGRkrCAgZGQgZGQgICAgrCBkZCBkIGSsIGRkrKysrKwgZGRkICAgIGRkZCBkICAgZGRkICBkICBkZGRkIKwgIGRkZCAgIGQgZGRkICCsZCBkZGRkICCsIGRkZGQgrKwgZGRkICAgIGRkZGQgrCAgZGRkZCAgIKxkZGRkIKwgrGRkZGRkIKwgrGRkZCCsrGSsZGRkZCCsrKxkZGQgICAgIKxkZCBkZCAgrGRkZCAgZCCsZGQgIGRkIKxkZGSsZKwgrGRkrKxkIGSsZGQgICBkZKxkZKwgIGRkrGRkZGQgrKysZGRkICAgICCsZCBkICAgIKxkICBkICAgrGQgICBkICCsZCBkZGQgIKxkrCCsZCAgrGSsZCCsICCsZGSsrKwgIKxkICAgIGQgrGQgZKwgrCCsZKysIGSsIKxkrCBkrKwgrGQgICAgIGSsZKxkZCAgZKxkICBkIGRkrGQgICBkZGSsZGRkIGRkZKxkIGSsrGRkrGRkICAgIKysZKysrGQgrKxkZGSsIGSsrGSsZCAgrKysZCBkZGSsrKxkrCCsZKysrGQgICAgICAgrKwgICAgICCsZGQgICAgIKwgrCAgICAgrGQgZCAgICCsIGRkICAgIKwgIKwgICAgrKysrCAgICCsZCAgZCAgIKwgZCBkICAgrCAgZGQgICCsICAgrCAgIKysICCsICAgrCCsrKwgICCsrKysrCAgIKxkICAgZCAgrCBkICBkICCsrGQgIGQgIKwgIGQgZCAgrCAgIGRkICCsZCBkZGQgIKxkrGRkZCAgrCAgICCsICCsICCsIKwgIKwgICCsrCAgrKwgIKysICCsICCsrKwgIKwgrKysrCAgrGQgICAgZCCsIGQgICBkIKwgIGQgIGQgrKwgZCAgZCCsZGRkICBkIKwgICBkIGQgrCAgrGQgZCCsZKwgrCBkIKwgICAgZGQgrCBkIGRkZCCsZGSsrGRkIKwgrGQgrGQgrKysrGSsZCCsICAgICCsIKwgrCAgIKwgrGRkrCAgrCCsrKxkZCCsIKwgICCsIKwgrKwgIKwgrCCsIKysrCCsIKysZCAgZKwgrKwgrCCsrCCsICAgrKysIKwgrCCsrKwgrKxkZKysrCCsIKysrKysIKxkICAgICBkrCBkICAgIGSsICBkICAgZKwgICBkICBkrKxkZGQgIGSsIGQgrCAgZKwgICAgZCBkrKwgrCBkIGSsIGSsZGQgZKysZGRkrCBkrGSsIKysIGSsICAgICBkZKxkZCAgIGRkrCBkIGQgZGSsICBkZCBkZKwgrGRkIGRkrGSsrCBkZGSsICBkrGRkZKysIGSsZGRkrGQgIGSsZGSsZCBkZCCsZKysZKysIKxkrGSsIGRkrGSsZGRkIKysZKwgIKxkrKxkrCAgICAgIKysrCAgICAgrKwgrCAgICCsrKysICAgIKysICCsICAgrKysrKwgICCsrCAgrKwgIKysZCBkZGQgrKxkrGRkZCCsrKxkrKxkIKysICAgIKwgrKysICAgrCCsrCCsICCsIKysrKysIKwgrKwgICCsrCCsrCAgrKysIKysICAgZCBkrKxkZGSsIGSsrGRkrGSsZKysIKxkrKxkrKysrCAgIKysrCAgrCAgrKysrCCsICCsrKwgrKwgIKysrCAgrKwgrKysIKysrCCsrKwgZCAgZKysrCBkIKxkrKysrGQgrGSsrKwgrKwgrKysrKysrCCsrKysZCBkrKysrKysrKysrKysrCAgICAgICAgrCAgICAgICBkZCAgICAgICCsICAgICAgrKwgICAgICBkIGQgICAgICBkZCAgICAgrGRkICAgICBkrGQgICAgICAgrCAgICAgrCCsICAgICBkZKwgICAgICCsrCAgICAgZCAgZCAgICAgZCBkICAgIKxkIGQgICAgZKwgZCAgICAgIGRkICAgIKwgZGQgICAgZGRkZCAgICAgrGRkICAgIGQgrGQgICAgIGSsZCAgICCsZKxkICAgIGSsrGQgICAgICAgrCAgICCsICCsICAgIGRkIKwgICAgIKwgrCAgICBkIGSsICAgICBkZKwgICAgICCsrCAgICBkZKysICAgIKysrKwgICAgZCAgIGQgICAgZCAgZCAgIKxkICBkICAgZKwgIGQgICAgIGQgZCAgIKwgZCBkICAgZGRkIGQgICAgrGQgZCAgIGQgrCBkICAgIGSsIGQgICAgICBkZCAgIKwgIGRkICAgZGQgZGQgICAgrCBkZCAgIGQgZGRkICAgIGRkZGQgICCsZGRkZCAgIGSsZGRkICAgICCsZGQgICBkZKxkZCAgICCsrGRkICAgZCAgrGQgICAgZCCsZCAgICAgZKxkICAgrCBkrGQgICBkZGSsZCAgIGQgrKxkICAgIGSsrGQgICAgICAgrCAgIKwgICCsICAgZGQgIKwgICAgrCAgrCAgIGQgZCCsICAgIGRkIKwgICAgIKwgrCAgIKysrCCsICAgZCAgZKwgICAgZCBkrCAgIKxkIGSsICAgZKwgZKwgICAgIGRkrCAgIGRkZGSsICAgICAgrKwgICBkZCCsrCAgIKysIKysICAgIGRkrKwgICCsIKysrCAgIGQgICAgZCAgIGQgICBkICCsZCAgIGQgIGSsICAgZCAgICBkICBkICCsIGQgIGQgIGRkZCAgZCAgIKxkICBkICBkIKwgIGQgICBkrCAgZCAgrGSsICBkICBkrKwgIGQgICAgIGQgZCAgrCAgZCBkICBkZCBkIGQgICCsIGQgZCAgrKwgZCBkICBkIGRkIGQgICBkZGQgZCAgrGRkZCBkICBkrGRkIGQgICAgrGQgZCAgrCCsZCBkICBkZKxkIGQgIGQgIKwgZCAgIGQgrCBkICCsZCCsIGQgIGSsIKwgZCAgICBkrCBkICBkZGSsIGQgICCsZKwgZCAgZCCsrCBkICAgZKysIGQgICAgICBkZCAgrCAgIGRkICBkZCAgZGQgICCsICBkZCAgrKwgIGRkICBkIGQgZGQgICBkZCBkZCAgrGRkIGRkICBkrGQgZGQgICAgrCBkZCAgZGSsIGRkICAgrKwgZGQgIGQgIGRkZCAgIGQgZGRkICCsZCBkZGQgIGSsIGRkZCAgICBkZGRkICCsIGRkZGQgIGRkZGRkZCAgIKxkZGRkICBkIKxkZGQgICBkrGRkZCAgICAgrGRkICCsICCsZGQgIGRkIKxkZCAgIKwgrGRkICBkIGSsZGQgICBkZKxkZCAgICCsrGRkICBkICAgrGQgICBkICCsZCAgrGQgIKxkICBkrCAgrGQgICAgZCCsZCAgZGRkIKxkICAgICBkrGQgIGRkIGSsZCAgIKwgZKxkICBkIGRkrGQgICBkZGSsZCAgICCsZKxkICBkICCsrGQgICBkIKysZCAgICBkrKxkICAgICAgIKwgIKwgICAgrCAgZGQgICCsICAgrCAgIKwgIGQgZCAgrCAgIGRkICCsICCsZGQgIKwgIGSsZCAgrCAgICCsICCsICBkZKwgIKwgIKysrCAgrCAgZCAgZCCsICAgZCBkIKwgIKxkIGQgrCAgZKwgZCCsICAgIGRkIKwgIKwgZGQgrCAgZGRkZCCsICAgrGRkIKwgIGQgrGQgrCAgIGSsZCCsICAgICCsIKwgIGRkIKwgrCAgIGRkrCCsICCsrKysIKwgIGQgICBkrCAgIGQgIGSsICAgIGQgZKwgIKwgZCBkrCAgZGRkIGSsICAgrGQgZKwgIGQgrCBkrCAgICAgZGSsICBkZCBkZKwgICCsIGRkrCAgZCBkZGSsICAgZGRkZKwgICAgrGRkrCAgZCAgrGSsICAgIGSsZKwgICAgICCsrCAgZCBkIKysICAgZGQgrKwgIKwgrCCsrCAgIKysIKysICCsrKwgrKwgICAgZGSsrCAgZKxkrKysICBkICAgICBkICBkICAgIGQgrGQgICAgZCBkrCAgICBkICAgZCAgIGQgrCBkICAgZCBkZGQgICBkICCsZCAgIGQgZCCsICAgZCAgZKwgICBkIKxkrCAgIGQgICAgZCAgZCCsICBkICBkIGRkIGQgIGQgIKwgZCAgZCBkIGRkICBkICBkZGQgIGQgrGRkZCAgZCBkrGRkICBkICAgrGQgIGQgrCCsZCAgZCBkZKxkICBkICCsrGQgIGQgZCAgrCAgZCAgZCCsICBkIKxkIKwgIGQgICBkrCAgZCBkZGSsICBkICCsZKwgIGQgZCCsrCAgZCAgZKysICBkICAgICBkIGQgrCAgIGQgZCBkZCAgZCBkICCsICBkIGQgrKwgIGQgZCBkIGQgZCBkICBkZCBkIGQgrGRkIGQgZCBkrGQgZCBkICAgrCBkIGQgrCCsIGQgZCBkZKwgZCBkICCsrCBkIGQgZCAgZGQgZCAgZCBkZCBkIKxkIGRkIGQgZKwgZGQgZCAgIGRkZCBkIKwgZGRkIGQgZGRkZGQgZCAgrGRkZCBkIGQgrGRkIGQgIGSsZGQgZCAgICCsZCBkIKwgIKxkIGQgZGQgrGQgZCAgrCCsZCBkIGQgZKxkIGQgIGRkrGQgZCBkICAgrCBkICBkICCsIGQgZKwgIKwgZCAgIGQgrCBkIGRkZCCsIGQgZCCsIKwgZCAgZKwgrCBkICAgIGSsIGQgZGQgZKwgZCBkIGRkrCBkICBkZGSsIGQgZCAgrKwgZCAgZCCsrCBkICAgZKysIGQgICAgICBkZCCsICAgIGRkIGRkICAgZGQgIKwgICBkZCBkIGQgIGRkICBkZCAgZGQgrGRkICBkZCBkrGQgIGRkICAgrCAgZGQgZGSsICBkZCAgrKwgIGRkIGQgIGQgZGQgIGQgZCBkZCCsZCBkIGRkIGSsIGQgZGQgICBkZCBkZCCsIGRkIGRkIGRkZGQgZGQgIKxkZCBkZCBkIKxkIGRkICBkrGQgZGQgICAgrCBkZCCsICCsIGRkIGRkIKwgZGQgIKwgrCBkZCBkIGSsIGRkICBkZKwgZGQgICCsrCBkZCBkICAgZGRkICBkICBkZGQgrGQgIGRkZCBkrCAgZGRkICAgZCBkZGQgrCBkIGRkZCBkZGQgZGRkICCsZCBkZGQgZCCsIGRkZCAgZKwgZGRkICAgIGRkZGQgrCAgZGRkZCBkZCBkZGRkICCsIGRkZGQgZCBkZGRkZCAgZGRkZGRkICAgrGRkZGQgZCAgrGRkZCAgZCCsZGRkICAgZKxkZGQgICAgIKxkZCBkZCAgrGRkICCsICCsZGQgZCBkIKxkZCAgZGQgrGRkICAgrCCsZGQgZCAgZKxkZCAgZCBkrGRkICAgZGSsZGQgICAgrKxkZCCsrKysrGRkIGQgICAgrGQgIGQgICCsZCCsZCAgIKxkIGSsICAgrGQgICBkICCsZCBkZGQgIKxkICCsZCAgrGQgZCCsICCsZCAgICBkIKxkIKwgIGQgrGQgZGQgZCCsZCAgrCBkIKxkIGQgZGQgrGQgIGRkZCCsZCAgIKxkIKxkIGQgIKwgrGQgIGQgrCCsZCAgICAgZKxkIKwgICBkrGQgZGQgIGSsZCAgrCAgZKxkIGQgZCBkrGQgIGRkIGSsZCAgIKwgZKxkIGQgIGRkrGQgIGQgZGSsZCAgIGRkZKxkIGSsrGRkrGQgrCCsrGSsZCAgZCAgrKxkICAgZCCsrGQgICAgZKysZCCsZGRkrKxkICAgICAgIKwgrCAgICAgrCBkZCAgICCsICCsICAgIKwgZCBkICAgrCAgZGQgICCsIKxkZCAgIKwgZKxkICAgrCAgIKwgICCsIGRkrCAgIKwgrKysICAgrCBkICBkICCsICBkIGQgIKwgICBkZCAgrCCsIGRkICCsIGRkZGQgIKwgIGSsZCAgrCAgICCsICCsIKysIKwgIKwgIGRkrCAgrCCsrKysICCsIGQgICBkIKwgIGQgIGQgrCAgIGQgZCCsIKwgZCBkIKwgZGRkIGQgrCBkIKwgZCCsICAgIGRkIKwgrCAgZGQgrCBkZCBkZCCsIGQgZGRkIKwgIGRkZGQgrCAgIKxkZCCsIGQgIKxkIKwgIGQgrGQgrCAgIGSsZCCsICAgICCsIKwgrKwgIKwgrCCsIKwgrCCsICCsrCCsIKwgrKysIKwgrCAgZCBkrCCsICAgZGSsIKwgIKwgrKwgrCCsrCCsrCCsICCsrKysIKwgZCAgICBkrCAgZCAgIGSsIKxkICAgZKwgZKwgICBkrCAgIGQgIGSsIGRkZCAgZKwgIKxkICBkrCBkIKwgIGSsICBkrCAgZKwgICAgZCBkrCCsICBkIGSsIGRkIGQgZKwgIKwgZCBkrCBkIGRkIGSsICBkZGQgZKwgICCsZCBkrCBkICCsIGSsICBkIKwgZKwgICBkrCBkrCAgICAgZGSsIGRkICBkZKwgIKwgIGRkrCBkIGQgZGSsICBkZCBkZKwgICCsIGRkrCBkICBkZGSsICBkIGRkZKwgICBkZGRkrCCsZKxkZGSsICAgIKxkZKwgZCAgIKxkrCAgZCAgrGSsICAgZCCsZKwgICAgZKxkrCBkrGRkrGSsICAgICAgrKwgZGQgICCsrCBkIGQgIKysICBkZCAgrKwgZCAgZCCsrCAgZCBkIKysICAgZGQgrKwgrKwgrCCsrCCsrKysIKysIGQgICBkrKwgIGQgIGSsrCAgIGQgZKysIGRkZKxkrKwgrKwgIKysrCCsIKwgrKysICBkrGSsrKwgIKwgrKysrCCsrCCsrKysIGQgICAgICBkIGQgICAgIGSsZCAgICAgZGSsICAgICBkICBkICAgIGSsIGQgICAgZGRkZCAgICBkIKxkICAgIGSsrGQgICAgZGQgrCAgICBkIGSsICAgIGSsZKwgICAgZCAgIGQgICBkrCAgZCAgIGRkZCBkICAgZCCsIGQgICBkrKwgZCAgIGRkIGRkICAgZCBkZGQgICBkrGRkZCAgIGRkrGRkICAgZCAgrGQgICBkrCCsZCAgIGRkZKxkICAgZGQgIKwgICBkIGQgrCAgIGQgIGSsICAgZGRkZKwgICBkIKxkrCAgIGRkIKysICAgZCBkrKwgICBkICAgIGQgIGSsICAgZCAgZGRkICBkICBkIKwgIGQgIGRkIGQgZCAgZCBkZCBkICBkrGRkIGQgIGRkrGQgZCAgZCAgrCBkICBkrCCsIGQgIGRkZKwgZCAgZGQgIGRkICBkIGQgZGQgIGSsZCBkZCAgZGSsIGRkICBkICBkZGQgIGSsIGRkZCAgZGRkZGRkICBkIKxkZGQgIGRkIKxkZCAgZCBkrGRkICBkICAgrGQgIGSsICCsZCAgZGRkIKxkICBkIKwgrGQgIGRkIGSsZCAgZCBkZKxkICBkICCsrGQgIGRkICAgrCAgZCBkICCsICBkICBkIKwgIGSsIGQgrCAgZGRkZCCsICBkIKxkIKwgIGQgZKwgrCAgZCAgIGSsICBkZGQgZKwgIGQgrCBkrCAgZGQgZGSsICBkIGRkZKwgIGQgIKxkrCAgZGQgIKysICBkIGQgrKwgIGQgICAgIGQgZKwgICAgZCBkZGQgICBkIGQgrCAgIGQgZKysICAgZCBkZCBkICBkIGQgZGQgIGQgZKxkZCAgZCBkZKxkICBkIGQgIKwgIGQgZKwgrCAgZCBkZGSsICBkIGQgrKwgIGQgZGQgIGQgZCBkIGQgZCBkIGSsZCBkIGQgZGSsIGQgZCBkICBkZCBkIGSsIGRkIGQgZGRkZGQgZCBkIKxkZCBkIGRkIKxkIGQgZCBkrGQgZCBkICAgrCBkIGSsICCsIGQgZGRkIKwgZCBkIKwgrCBkIGRkIGSsIGQgZCBkZKwgZCBkICCsrCBkIGRkICAgZGQgZCBkICBkZCBkrGQgIGRkIGRkrCAgZGQgZCAgZCBkZCBkrCBkIGRkIGRkZGQgZGQgZCCsZCBkZCBkZCCsIGRkIGQgZKwgZGQgZCAgIGRkZCBkrCAgZGRkIGRkZCBkZGQgZCCsIGRkZCBkZCBkZGRkIGQgZGRkZGQgZCAgrGRkZCBkrKysZGRkIGRkICCsZGQgZCBkIKxkZCBkICBkrGRkIGQgICAgrGQgZKwgICCsZCBkZGQgIKxkIGQgrCAgrGQgZGQgZCCsZCBkIGRkIKxkIGQgIKwgrGQgZGQgIGSsZCBkIGQgZKxkIGQgIGRkrGQgZCAgIKysZCBkZGSsrKxkIGRkICAgIKwgZCBkICAgrCBkZKwgICCsIGQgIGQgIKwgZKwgZCAgrCBkZGRkICCsIGQgrGQgIKwgZGQgrCAgrCBkIGSsICCsIGQgICBkIKwgZKwgIGQgrCBkZGQgZCCsIGQgrCBkIKwgZGQgZGQgrCBkIGRkZCCsIGQgIKxkIKwgZCBkIKwgrCBkICBkrCCsIGQgICAgZKwgZKwgICBkrCBkZGQgIGSsIGQgrCAgZKwgZGQgZCBkrCBkIGRkIGSsIGQgIKwgZKwgZGQgIGRkrCBkIGQgZGSsIGQgIGRkZKwgZCAgIKxkrCBkrGRkrGSsIGRkICAgrKwgZCBkICCsrCBkICBkIKysIGQgICBkrKwgZCAgICAgIGRkrCAgICAgZGRkZCAgICBkZCCsICAgIGRkZCBkICAgZGQgZGQgICBkZKxkZCAgIGRkZKxkICAgZGQgIKwgICBkZKwgrCAgIGRkZGSsICAgZGQgrKwgICBkZGQgIGQgIGRkIGQgZCAgZGSsZCBkICBkZGSsIGQgIGRkICBkZCAgZGSsIGRkICBkZGRkZGQgIGRkIKxkZCAgZGRkIKxkICBkZCBkrGQgIGRkICAgrCAgZGSsICCsICBkZGRkIKwgIGRkIKwgrCAgZGRkIGSsICBkZCBkZKwgIGRkZCAgIGQgZGQgZCAgZCBkZKxkICBkIGRkZKwgIGQgZGQgIGQgZCBkZKwgZCBkIGRkZGRkIGQgZGQgrGQgZCBkZGQgrCBkIGRkIGSsIGQgZGQgICBkZCBkZKwgIGRkIGRkZGQgZGQgZGQgrCBkZCBkZGQgZGRkIGRkIGRkZGQgZGQgIKxkZCBkZGQgIKxkIGRkIGQgrGQgZGQgIGSsZCBkZCAgICCsIGRkZGQgIKwgZGQgrCAgrCBkZGQgZCCsIGRkIGRkIKwgZGQgIKwgrCBkZGQgIGSsIGRkIGQgZKwgZGQgIGRkrCBkZGSsrGSsIGRkICAgrKwgZGRkICAgIGRkZCBkICAgZGRkrGQgICBkZGRkrCAgIGRkZCAgZCAgZGRkrCBkICBkZGRkZGQgIGRkZCCsZCAgZGRkZCCsICBkZGQgZKwgIGRkZCAgIGQgZGRkrCAgZCBkZGRkZCBkIGRkZCCsIGQgZGRkZCBkZCBkZGQgZGRkIGRkZCAgrGQgZGRkZCAgrCBkZGQgZCCsIGRkZCAgZKwgZGRkICAgIGRkZGSsICAgZGRkZGRkICBkZGRkIKwgIGRkZGRkIGQgZGRkZCBkZCBkZGRkICCsIGRkZGRkICBkZGRkZCBkIGRkZGRkICBkZGRkZGQgICCsZGRkZGQgICCsZGRkIGQgIKxkZGQgIGQgrGRkZKxkrCCsZGRkICAgZKxkZGQgICAgIKxkZKwgICAgrGRkZGQgICCsZGQgrCAgIKxkZGQgZCAgrGRkIGRkICCsZGQgIKwgIKxkZGQgIGQgrGRkIGQgZCCsZGQgIGRkIKxkZKysZGQgrGRkICAgrCCsZGRkICAgZKxkZCBkICBkrGRkICBkIGSsZGQgICBkZKxkZCAgICCsrGRkZKxkIKysZGRkZCCsrKxkZCCsrKysrGRkZCAgICAgrGQgZCAgICCsZKxkICAgIKxkICBkICAgrGSsIGQgICCsZGRkZCAgIKxkIKxkICAgrGRkIKwgICCsZCBkrCAgIKxkICAgZCAgrGRkZCBkICCsZCCsIGQgIKxkZCBkZCAgrGQgZGRkICCsZCAgrGQgIKxkIGQgrCAgrGQgIGSsICCsZCAgICBkIKxkrCAgIGQgrGRkZCAgZCCsZCCsICBkIKxkZCBkIGQgrGQgZGQgZCCsZCAgrCBkIKxkZCAgZGQgrGQgZCBkZCCsZCAgZGRkIKxkICAgrGQgrGRkrGSsZCCsZCBkICCsIKxkICBkIKwgrGQgICBkrCCsZKxkZGSsIKxkZCCsrKwgrGQgICAgIGSsZGRkICAgZKxkIKwgICBkrGRkIGQgIGSsZCBkZCAgZKxkICCsICBkrGRkICBkIGSsZCBkIGQgZKxkICBkZCBkrGQgICCsIGSsZGQgICBkZKxkIGQgIGRkrGQgIGQgZGSsZCAgIGRkZKxkrKwgZGRkrGQgrKxkZGSsZKwgZKxkZKxkICAgIKxkrGQgZGSsrGSsZGQgICAgrKxkIGQgICCsrGQgIGQgIKysZGRkrGQgrKxkIKxkrCCsrGQgICAgZKysZKysrCBkrKxkrCAgZKysrGRkIKysrKysZCAgICAgICCsrCAgICAgIKxkZCAgICAgrCCsICAgICCsZCBkICAgIKwgZGQgICAgrGSsZCAgICCsICCsICAgIKxkZKwgICAgrGQgIGQgICCsIGQgZCAgIKwgIGRkICAgrKwgZGQgICCsZGRkZCAgIKwgrGRkICAgrGQgrGQgICCsICAgrCAgIKxkZCCsICAgrGQgZKwgICCsIGRkrCAgIKxkICAgZCAgrCBkICBkICCsZKwgIGQgIKwgIGQgZCAgrKwgZCBkICCsZGRkIGQgIKwgrGQgZCAgrGQgrCBkICCsIGSsIGQgIKwgICBkZCAgrKwgIGRkICCsZGQgZGQgIKwgrCBkZCAgrGQgZGRkICCsIGRkZGQgIKxkICCsZCAgrCBkIKxkICCsICBkrGQgIKxkrKysZCAgrCAgICCsICCsZGQgIKwgIKysrCAgrCAgrGQgZCCsICCsIGRkIKwgIKxkICBkrCAgrCBkIGSsICCsICBkZKwgIKxkICAgIGQgrCBkICAgZCCsrGQgICBkIKxkrCAgIGQgrCAgZCAgZCCsrCBkICBkIKxkZGQgIGQgrCCsZCAgZCCsZCCsICBkIKwgICBkIGQgrKwgIGQgZCCsZGQgZCBkIKwgrCBkIGQgrGQgZGQgZCCsIGRkZCBkIKwgIKxkIGQgrGQgIKwgZCCsIGQgrCBkIKwgIGSsIGQgrCAgICBkZCCsrCAgIGRkIKxkZCAgZGQgrCCsICBkZCCsZCBkIGRkIKwgZGQgZGQgrCAgrCBkZCCsZCAgZGRkIKwgZCBkZGQgrCAgZGRkZCCsICAgrGRkIKysrCCsZGQgrGQgICCsZCCsIGQgIKxkIKwgIGQgrGQgrGSsrCCsZCCsICAgZKxkIKwgICAgIKwgrGRkICAgrCCsZCBkICCsIKwgZGQgIKwgrGQgIGQgrCCsIGQgZCCsIKwgIGRkIKwgrKwgrKwgrCCsZCAgIGSsIKwgZCAgZKwgrCAgIGRkrCCsZGSsZGSsIKysIKwgrKwgrCCsZGSsrCCsrKxkZKysIKysICCsrKwgrKwgrKysrCCsZCAgICAgZKwgZCAgICBkrGSsICAgIGSsICBkICAgZKysIGQgICBkrGRkZCAgIGSsIKxkICAgZKwgZKwgICBkrCAgIGQgIGSsrCAgZCAgZKxkZCBkICBkrCCsIGQgIGSsZCBkZCAgZKwgZGRkICBkrCAgrGQgIGSsZCAgrCAgZKwgZCCsICBkrCAgZKwgIGSsICAgIGQgZKxkZCAgZCBkrGQgZCBkIGSsIGRkIGQgZKxkICBkZCBkrCBkIGRkIGSsICBkZGQgZKysrGRkZCBkrGQgICCsIGSsIGQgIKwgZKwgIGQgrCBkrCAgIGSsIGSsrGSsrKwgZKwgICAgIGRkrKwgICAgZGSsZGQgICBkZKwgrCAgIGRkrGQgZCAgZGSsIGRkICBkZKwgIKwgIGRkrGQgIGQgZGSsIGQgZCBkZKwgIGRkIGRkrCAgIKwgZGSsrGRkrCBkZKxkICAgZGRkrCBkICBkZGSsICBkIGRkZKwgICBkZGRkrCCsZKxkZGSsZCCsrGRkZKwgICAgrGRkrKxkIGSsZGSsIGSsZKxkZKxkICAgIKxkrCBkICAgrGSsICBkICCsZKysZKwgIKxkrCAgIGQgrGSsZKysrCCsZKwgICAgZKxkrGSsIGRkrGSsrCBkZGSsZKwgIGSsrKxkrCAgICAgIKysZGQgICAgrKysrCAgICCsrCBkZCAgIKysrCCsICAgrKysrKwgICCsrGQgIGQgIKysIGQgZCAgrKwgIGRkICCsrKwgrKwgIKysrKysrCAgrKwgICBkZCCsrGRkrGRkIKysrCAgIKwgrKysrCAgrCCsrKwgrCCsIKysIKysIKwgrKysrKwgrCCsrKwgIKysIKysIKwgrKwgrKysrCCsrCCsrCCsrKysIKysZCAgICBkrKwgZCAgIGSsrCAgZCAgZKysICAgZCBkrKxkrCCsIGSsrCBkrKwgZKysICAgIGRkrKxkrGQgZGSsrGQgZGSsZKysrKwgICCsrKwgrKwgIKysrKwgrKwgrKysIGRkZGSsrKysZCCsZKysrCCsICCsrKysrKwgIKysrKwgIKwgrKysrKwgrCCsrKysIKysIKysrKwgrCCsrKysrKysrKysrKysEBAQEFAQEBCQEBAQMDAQEHAwEBD4MBAQEFAQEFBQEBAwcBAQUJAQEHD4EBCw+BAQMBAwEHAQMBAQMDAQUDAwEDBQMBCwUDAQEHAwEFBwMBAwkDAQkLAwEBD4MBAQEFAQUBBQEJAQUBAwMFAQEFBQEFBQUBAwcFAQcHBQEPhwUBAwsFAQ+LBQELD4UBAwEHAQ+BBwEBAwcBBQMHAQsFBwEBD4cBBwMJAQ+HCQEJCQkBD4sJAQcPiQELD4kBAwELAQ+BCwEFBwsBBQsLAQsHDQEJDQ0BAQMPgQkDD4ENAw+BBwkPgQMND4EDAQEDBwEBAwEDAQMFAwEDAwUBAwcFAQMBBwEDBQcBAwkHAQMPiQEDAQsBAwEBAwMFAQMDAwMDAwEFAwMFBQMDAwEFAwcBBQMBAwUDBQMFAwMFBQMBBwUDBQ+FAwEBBwMFAQcDAQUHAwMHBwMNCQcDDQ0HAwMBCQMLAQkDAQsJAwEFCwMJBQsDDQkLAwMPiwMLAQ0DBQUPgwEJD4MBAQEFBQEBBQMDAQUHAwEFAQUBBQUFAQUNBQEFAwcBBQUJAQUDAQMFBwEDBQsBAwUBAwMFBQMDBQMFAwUBBwMFBw0DBQ+NAwUBD4MFAQEFBQUBBQUDAwUFD4MFBQEFBQUFBQUFD4cFBQEJBQULCwUFAwEHBQEDBwUJAwcFAQ+HBQkPhwULBwkFBwsJBQcBCwUPhQsFAwkLBQkPiwUDAQ+FBwEPhQ0DD4ULCQ+FAwEBBwEDAQcFAwEHAwUBBwcFAQcBCwEHCw0BBwUPgQcBAQMHBQEDBwEFAwcDBwMHCQkDBw0JAwcDAQUHBwEFBwEDBQcLBQUHBQsFBwUPhQcDAwcHBwcHBwEHCQcPiQkHBQ+JBwEBCwcNAQsHBQULBwsLCwcJAw0HDQcNBwcNDQcHBw+HAQ0PhwkBAQkPgwEJCwcBCQ+HAQkHCwEJD4sBCQkPgwkBBQUJD4cFCQEJBQkBDQUJDQ0FCQ+BBwkLCQcJCQEJCQMLCQkJDQkJCwULCQcJCwkBD4sJCwEPiQEDD4kFAw+JAQcPiQUDAQsDCQELAQ+BCwEBAwsNAQMLDQUDCwsLAwsJAwULBQcFCwUPhQsFAQcLBwsHCwEDCQsHBQkLD4UJCwUPiQsFAQsLAwcLCwELDQsJBQ+LBQkPiwkFAQ0JCQENDQkBDQkNAQ0DBQMNAw0DDQ+DBQ0JDQUNAQcHDQ0HBw0JCQkNCwELDQULCw0HBw0NBwEPjQMFD40HAQEPiwEBD4+BAQ+BAwEPhQcBD4ULAQ+NBQMPgQkDD4UDBQ+LCQUPhQsFD4EBBw+LAwcPhwcHD4ENBw+DBQkPgwkJD4EBCw+FAQsPiQULD4EHDQ+AQEBAQMBAQEFAQEBCwEBAQ8BAQEBAwEBAwMBAQUDAQEJAwEBDQMBAQEFAQEDBQEBCwUBAQcHAQEBCQEBBQkBAQsJAQEPCQEBAwsBAQcLAQEBDQEBBQ0BAQMPAQEJDwEBDw8BAQEBAwEDAQMBBQEDAQkBAwEBAwMBAwMDAQsDAwEBBQMBBwUDAQ8FAwEDBwMBCwcDAQkJAwEDDQMBCw0DAQUPAwEBAQUBAwEFAQsBBQEPAQUBAQMFAQcDBQENAwUBAwUFAQsFBQEBBwUBCQcFAQUJBQELCQUBDwkFAQMLBQEHCwUBAQ8FAQcPBQEHAQcBAwMHAQsDBwEBBQcBBQUHAQMHBwEHBwcBDQcHAQkJBwEBCwcBBQsHAQ8NBwEDDwcBCw8HAQEBCQEHAwkBDwMJAQMFCQEJBQkBBQcJAQEJCQEHCQkBAwsJAQEPCQEFAQsBCQELAQEFCwEFBQsBDQULAQcHCwEDCQsBCwkLAQ8JCwENDQsBBw8LAQ0BDQEDAw0BBwMNAQMHDQEFCw0BAw8NAQEBDwEFAQ8BCQEPAQEFDwEFBQ8BDQUPAQcHDwEBCw8BCQsPAQEBAQMDAQEDBQEBAwkBAQMBAwEDAwMBAwcDAQMLAwEDDwMBAwEFAQMFBQEDAwcBAwkHAQMNBwEDCQsBAw0LAQMDDQEDBQ8BAwEBAwMDAQMDBwEDAw0BAwMBAwMDCQMDAwMFAwMBBwMDBwcDAwMJAwMBCwMDBQsDAwEPAwMNDwMDAQEFAwUDBQMLAwUDDwMFAwEFBQMJBQUDBQcFAwEJBQMHCQUDCwsFAwENBQMFDwUDAwEHAwkBBwMPAQcDAQMHAwcDBwMDBQcDDwUHAwEHBwMJBwcDAwkHAwUNBwMBDwcDBwEJAwsBCQMFAwkDCQMJAwMHCQMHBwkDBQkJAw0JCQMBCwkDCQsJAwMBCwMBAwsDBwMLAwMFCwMBBwsDBQcLAwMLCwMBBQ0DCQUNAw8FDQMJCQ0DDQkNAwMBDwMHAQ8DAQMPAwUDDwMDBQ8DCwcPAwMJDwMFDQ8DAQ8PAwEBAQUDAQEFBwEBBQsBAQUPAQEFAQMBBQUDAQUJAwEFDQMBBQMFAQUHBQEFDwUBBQEHAQUFBwEFAwkBBQcJAQULCQEFAQsBBQULAQUPDQEFAQ8BBQcPAQULDwEFAQEDBQUBAwUBAwMFBwMDBQ8DAwUFBQMFCwUDBQMHAwUJBwMFBQkDBQMLAwUDAQUFCQEFBQ8BBQUDBQUFBwUFBQEHBQUPBwUFAwkFBQcLBQUPCwUFAw8FBQkPBQUBAQcFBQEHBQsBBwUDAwcFBQUHBQkFBwUDBwcFBwcHBQUJBwUBCwcFDQ0HBQMBCQUPAQkFAQUJBQcFCQUFBwkFCwcJBQMJCQUFDwkFCw8JBQkBCwUDAwsFBQULBQ8HCwUBCQsFBwsLBQEPCwUBAQ0FBQENBQ8BDQUDBQ0FCwsNBQMNDQULAQ8FAwMPBQ0FDwUBBw8FBwkPBQELDwUFAQEHAwMBBwcDAQcLAwEHDwMBBwUFAQcDBwEHBwcBBwsHAQcFCQEHCQkBBw8JAQcDCwEHBw0BBwMPAQcDAQMHBwEDBwsBAwcJAwMHAwUDBwcFAwcBCQMHAQ0DBwUPAwcNDwMHAQEFBwUDBQcBBQUHBQcFBwkHBQcBCwUHAwEHBwEDBwcJAwcHAwUHBwcFBwcPBQcHAQcHBwMJBwcHCQcHDwkHBwsLBwcHDwcHBwEJBwMDCQcNAwkHBQUJBwMHCQcFCwkHAQ0JBwkNCQcDAQsHAQMLBwUDCwcLBQsHBQcLBwkJCwcNCwsHBw8LBw0DDQcDCQ0HAwEPBwcBDwcBBQ8HBQUPBwsHDwcBAQEJCQEBCQUDAQkBBQEJCQUBCQ8FAQkFBwEJAwkBCQELAQkBDwEJBQEDCQ8BAwkDAwMJBwMDCQUFAwkBBwMJCwcDCQcJAwkDCwMJCwsDCQMBBQkHAQUJAQMFCQsDBQkDBQUJBwcFCQEJBQkPCwUJBQ0FCQEPBQkJAQcJAwMHCQcDBwkBBQcJBQUHCQMHBwkLBwcJAQEJCQUBCQkJBQkJDwcJCQEJCQkDDwkJCwELCQ8BCwkDBQsJBQ0LCQcDDQkJBw0JAQ0NCQEDDwkLAw8JAQcPCQcJDwkDCw8JBQEBCwEDAQsJAwELBQUBCwEJAQsJCQELDwkBCwULAQsNDQELCQ8BCwMBAwsHAQMLCwEDCwUDAwsDBQMLBQcDCwUPAwsBAQULAwMFCwcFBQsBBwULDQcFCwcLBQsFAQcLDwEHCwEDBwsPBQcLCQkHCwMLBwsLDQcLBw8HCwMBCQsJAQkLAQUJCwUHCQsNCQkLBQMLCw0FCwsDCwsLBwsLCwUJDQsFAQ8LCQEPCwUFDwsDAwENBwMBDQsDAQ0DBwENBwcBDQENAQ0BAQMNAQUDDQ8FAw0JDQMNBQMFDQkHBQ0FCQUNCwsFDQUNBQ0BDwUNAQEHDQkDBw0DBQcNAQkHDQsFCQ0HCQkNBQ0JDQEBCw0HAQsNCQcLDQENCw0LAQ0NAQkNDQMDDw0HAw8NAQEBDwkBAQ8PAQEPAQUBDwUFAQ8NBwEPAQkBDwkLAQ8FDQEPBQEDDwMDAw8JBQMPBwkDDwsJAw8DAQUPCQEFDwEDBQ8NAwUPAwUFDwEHBQ8DCwUPBQEHDwUHBw8LBwcPBwsHDwMBCQ8LAQkPBwMJDwEFCQ8BCwkPBQULDwUJCw8FAQ0PAwcNDwEBDw8=');
  const IQ2XXS_GRID = IQ_GRIDS_RAW.subarray(0, 2048);
  const IQ2XS_GRID = IQ_GRIDS_RAW.subarray(2048, 6144);
  const IQ2S_GRID = IQ_GRIDS_RAW.subarray(6144, 14336);
  const IQ3XXS_GRID = IQ_GRIDS_RAW.subarray(14336, 15360);
  const IQ3S_GRID = IQ_GRIDS_RAW.subarray(15360, 17408);
  const KSIGNS_IQ2XS = new Uint8Array(128);
  { for (let i = 0; i < 128; i++) { let p = 0, v = i; while (v) { p ^= v & 1; v >>= 1; } KSIGNS_IQ2XS[i] = i | (p << 7); } }
  const PTQ1_LUT = new Int8Array(256 * 5);
  { const p3 = [1, 3, 9, 27, 81]; for (let b = 0; b < 256; b++) for (let n = 0; n < 5; n++) PTQ1_LUT[b * 5 + n] = ((((b * p3[n]) & 255) * 3) >> 8) - 1; }
  /* safepensor の 型の 名前(safetensors と 同じ 綴り) */
  const ST_TY = { F32: 1, F16: 1, BF16: 1, I8: 1, F64: 1, I16: 1, I32: 1, I64: 1, U8: 1, U16: 1, U32: 1, U64: 1, BOOL: 1, F8_E4M3: 1, F8_E5M2: 1 };
  /* ppuf の 型の 番号(GGUF と 同じ 番号) */
  const PP_TY = { 0: 'F32', 1: 'F16', 2: 'Q4_0', 3: 'Q4_1', 6: 'Q5_0', 7: 'Q5_1', 8: 'Q8_0', 9: 'Q8_1', 10: 'Q2_K', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K', 15: 'Q8_K', 16: 'IQ2_XXS', 17: 'IQ2_XS', 18: 'IQ3_XXS', 19: 'IQ1_S', 20: 'IQ4_NL', 21: 'IQ3_S', 22: 'IQ2_S', 23: 'IQ4_XS', 24: 'I8', 25: 'I16', 26: 'I32', 27: 'I64', 28: 'F64', 29: 'IQ1_M', 30: 'BF16', 34: 'TQ1_0', 35: 'TQ2_0', 36: 'I2_S', 39: 'MXFP4', 42: 'Q2_0_g64', 143: 'PTQ1_0' };
  const PP_NUM = {}; for (const k in PP_TY) PP_NUM[PP_TY[k]] = k | 0;
  const LE = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
  const bad = (why, at) => ({ ok: false, why: why, at: at === undefined ? -1 : at });
  const isInt = (v) => typeof v === 'number' && Number.isInteger(v);

  /* ---- 字(UTF-8)。壊れた 字は 読まない ---- */
  let TD = null;
  try { TD = new TextDecoder('utf-8', { fatal: true }); } catch (e) { TD = null; }
  const utf8 = (u8) => {
    if (TD) return TD.decode(u8);   /* 壊れて いれば 投げる=呼ぶ 側で 受ける */
    let s = '', i = 0;
    while (i < u8.length) {
      const c = u8[i++];
      if (c < 0x80) { s += String.fromCharCode(c); continue; }
      const n = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : -1;
      if (n < 0 || c >= 0xf8 || i + n > u8.length) throw new Error('utf8');
      let cp = c & (0x3f >> n);
      for (let k = 0; k < n; k++) { const d = u8[i++]; if ((d & 0xc0) !== 0x80) throw new Error('utf8'); cp = (cp << 6) | (d & 0x3f); }
      if (cp > 0x10ffff) throw new Error('utf8');
      s += String.fromCodePoint(cp);
    }
    return s;
  };

  /* ---- 半精度 → 単精度(表は 初めて 使う 時に 1 回だけ 作る=256KB) ---- */
  let F16T = null;
  const h2f = (h) => {
    const s = (h & 0x8000) ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    if (e === 0) return s * m * 5.960464477539063e-8;
    if (e === 31) return m ? NaN : s * Infinity;
    return s * Math.pow(2, e - 15) * (1 + m / 1024);
  };
  const f16tab = () => { if (!F16T) { F16T = new Float32Array(65536); for (let h = 0; h < 65536; h++) F16T[h] = h2f(h); } return F16T; };
  const BF_U = new Uint32Array(1), BF_F = new Float32Array(BF_U.buffer);
  const bf2f = (h) => { BF_U[0] = (h & 0xffff) << 16; return BF_F[0]; };
  const f2h = (v) => {
    BF_F[0] = v;
    const x = BF_U[0], s = (x >> 16) & 0x8000, e = ((x >> 23) & 0xff) - 112, m = x & 0x7fffff;
    if (e <= 0) {
      if (e < -10) return s;
      const sig = (m | 0x800000) >> (1 - e);
      return s | ((sig + 0x1000 + ((sig >> 13) & 1)) >> 13);
    }
    if (e === 143) return m ? (s | 0x7e00) : (s | 0x7c00);
    const r = m + 0x1000 + ((m >> 13) & 1);
    if (r & 0x800000) { return e + 1 >= 31 ? (s | 0x7c00) : (s | ((e + 1) << 10)); }
    if (e >= 31) return s | 0x7c00;
    return s | (e << 10) | (r >> 13);
  };
  const f2bf = (v) => { BF_F[0] = v; return (BF_U[0] >>> 16) & 0xffff; };
  let CRC_T = null;
  const crc32 = (u8) => {
    if (!CRC_T) {
      CRC_T = new Uint32Array(256);
      for (let i = 0; i < 256; i++) {
        let c = i;
        for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
        CRC_T[i] = c >>> 0;
      }
    }
    let c = 0xffffffff;
    for (let i = 0; i < u8.length; i++) c = CRC_T[(c ^ u8[i]) & 0xff] ^ (c >>> 8);
    return (c ^ 0xffffffff) >>> 0;
  };
  const encodeTensorTo = (dtype, f32, dstU8, dstOff) => {
    const n = f32.length;
    if (dtype === 'F32') {
      if (LE) { dstU8.set(new Uint8Array(f32.buffer, f32.byteOffset, n * 4), dstOff); return n * 4; }
      const dv = new DataView(dstU8.buffer, dstU8.byteOffset + dstOff, n * 4);
      for (let i = 0; i < n; i++) dv.setFloat32(i * 4, f32[i], true);
      return n * 4;
    }
    if (dtype === 'F16' || dtype === 'BF16') {
      const fn = dtype === 'F16' ? f2h : f2bf;
      for (let i = 0; i < n; i++) { const h = fn(f32[i]); dstU8[dstOff + i * 2] = h & 0xff; dstU8[dstOff + i * 2 + 1] = h >> 8; }
      return n * 2;
    }
    if (dtype === 'Q8_0') {
      const nb = n / 32;
      for (let b = 0; b < nb; b++) {
        const qo = b * 32, bo = dstOff + b * 34;
        let amax = 0;
        for (let j = 0; j < 32; j++) { const a = Math.abs(f32[qo + j]); if (a > amax) amax = a; }
        const d = amax / 127, id = d ? 127 / amax : 0, h = f2h(d);
        dstU8[bo] = h & 0xff; dstU8[bo + 1] = h >> 8;
        for (let j = 0; j < 32; j++) {
          let q = Math.round(f32[qo + j] * id);
          if (q > 127) q = 127; else if (q < -127) q = -127;
          dstU8[bo + 2 + j] = q & 0xff;
        }
      }
      return nb * 34;
    }
    if (dtype === 'Q4_0') {
      const nb = n / 32;
      for (let b = 0; b < nb; b++) {
        const qo = b * 32, bo = dstOff + b * 18;
        let amax = 0, maxv = 0;
        for (let j = 0; j < 32; j++) { const v = f32[qo + j], a = Math.abs(v); if (a > amax) { amax = a; maxv = v; } }
        const d = maxv / -8, id = d ? 1 / d : 0, h = f2h(d);
        dstU8[bo] = h & 0xff; dstU8[bo + 1] = h >> 8;
        for (let j = 0; j < 16; j++) {
          let q0 = Math.round(f32[qo + j] * id) + 8;
          let q1 = Math.round(f32[qo + j + 16] * id) + 8;
          if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
          if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
          dstU8[bo + 2 + j] = q0 | (q1 << 4);
        }
      }
      return nb * 18;
    }
    return -1;
  };

  /* ---- 何の ファイルか(中身を 開く 前に 頭の 数バイトだけ 見る) ---- */
  const sniff = (u8) => {
    if (!u8 || u8.length < 4) return 'unknown';
    const a = u8[0], b = u8[1], c = u8[2], d = u8[3];
    if (a === 0x47 && b === 0x47 && c === 0x55 && d === 0x46) return 'gguf';            /* "GGUF" */
    if (a === 0x50 && b === 0x50 && c === 0x55 && d === 0x46) return 'ppuf';            /* "PPUF" (互換) */
    if (a === 0x50 && b === 0x4b && (c === 3 || c === 5 || c === 7)) return 'code';     /* zip(.pt など=中に pickle) */
    if (a === 0x80 && b >= 1 && b <= 5) return 'code';                                   /* pickle */
    if (u8.length >= 9 && u8[4] === 0 && u8[5] === 0 && u8[6] === 0 && u8[7] === 0 && u8[8] === 0x7b) return 'safepensor';   /* 長さ(u64)の 後に「{」 */
    return 'unknown';
  };

  /* ---- 形の 確かめ(次元・個数・塊の 割り切れ) ---- */
  const elemsOf = (shape, lim) => {
    const L = lim || LIM;
    let n = 1;
    for (let i = 0; i < shape.length; i++) { const v = shape[i]; if (!isInt(v) || v < 0 || v > L.dim) return -1; n *= v; if (n > L.elems) return -1; }
    return n;
  };
  /* 0 個の 次元が あれば 0。塊の 型は いちばん 内の 次元が 塊の 倍数 */
  const bytesOf = (ty, shape, n) => {
    const T = TY[ty]; if (!T) return -1;
    if (T.blk) { const inner = shape.length ? shape[shape.length - 1] : 1; if (inner % T.blk) return -1; return n / T.blk * T.bb; }
    return n * T.b;
  };
  /* 重なりの 確かめ(0 バイトの 物は 数えない) */
  const overlap = (ts) => {
    const o = ts.filter((t) => t.nbytes > 0).sort((x, y) => x.off - y.off);
    for (let i = 1; i < o.length; i++) if (o[i].off < o[i - 1].off + o[i - 1].nbytes) return o[i].name;
    return null;
  };
  const finish = (kind, u8, meta, ts, totalBytes) => {
    const ov = overlap(ts); if (ov !== null) return bad('overlap');
    const by = Object.create(null);
    let total = 0, allRun = true;
    for (let i = 0; i < ts.length; i++) {
      const t = ts[i];
      by[t.name] = t;
      total += t.nbytes;
      if (!t.run) allRun = false;
    }
    return { ok: true, kind: kind, meta: meta, tensors: ts, by: by, u8: u8, bytes: totalBytes || u8.length, dataBytes: total, run: allRun };
  };

  /* ---- safepensor: 8 バイトの 頭の 長さ(u64 LE)→ JSON の 頭 → 生の 数 ---- */
  const parseST = (u8, lim, totalBytes) => {
    const L = lim || LIM;
    const total = totalBytes || u8.length;
    if (u8.length < 10) return bad('short', 0);
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const lo = dv.getUint32(0, true), hi = dv.getUint32(4, true);
    if (hi !== 0 || lo < 2 || lo > L.head || 8 + lo > u8.length) return bad('head', 0);
    let j;
    try { j = JSON.parse(utf8(u8.subarray(8, 8 + lo))); } catch (e) { return bad('json', 8); }
    if (!j || typeof j !== 'object' || Array.isArray(j)) return bad('json', 8);
    const base = 8 + lo, dlen = total - base, meta = Object.create(null), ts = [];
    const keys = Object.keys(j);
    if (keys.length > L.tensors + 1) return bad('many', 8);
    for (const k of keys) {
      const v = j[k];
      if (k === '__metadata__') {
        if (!v || typeof v !== 'object' || Array.isArray(v)) return bad('meta', 8);
        for (const mk of Object.keys(v)) { if (typeof v[mk] !== 'string' || mk.length > L.name || v[mk].length > L.str) return bad('meta', 8); meta[mk] = v[mk]; }
        continue;
      }
      if (!k.length || k.length > L.name) return bad('name', 8);
      if (!v || typeof v !== 'object' || Array.isArray(v)) return bad('entry', 8);
      const ty = v.dtype, sh = v.shape, of = v.data_offsets;
      if (typeof ty !== 'string' || !ST_TY[ty]) return bad('dtype', 8);
      if (!Array.isArray(sh) || sh.length > L.dims) return bad('shape', 8);
      if (!Array.isArray(of) || of.length !== 2 || !isInt(of[0]) || !isInt(of[1]) || of[0] < 0 || of[1] < of[0] || of[1] > dlen) return bad('offsets', 8);
      const n = elemsOf(sh, L); if (n < 0) return bad('shape', 8);
      const nb = bytesOf(ty, sh, n); if (nb < 0 || nb !== of[1] - of[0]) return bad('size', 8);
      ts.push({ name: k, dtype: ty, shape: sh.slice(), n: n, off: base + of[0], nbytes: nb, run: !!TY[ty].run });
    }
    return finish('safepensor', u8, meta, ts, total);
  };

  /* ---- ppuf(と 同じ 並べ方の gguf): 魔法の 字・版・数の 表の 数・鍵と 値の 数 → 鍵と 値 → 数の 表 → 揃えて 生の 数 ---- */
  function Cur(u8) { this.u8 = u8; this.dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength); this.p = 0; this.err = ''; }
  Cur.prototype.need = function (n) { if (this.err) return false; if (n < 0 || this.p + n > this.u8.length) { this.err = 'short'; return false; } return true; };
  Cur.prototype.u8v = function () { if (!this.need(1)) return 0; return this.u8[this.p++]; };
  Cur.prototype.i8v = function () { if (!this.need(1)) return 0; return this.dv.getInt8(this.p++); };
  Cur.prototype.u16 = function () { if (!this.need(2)) return 0; const v = this.dv.getUint16(this.p, true); this.p += 2; return v; };
  Cur.prototype.i16 = function () { if (!this.need(2)) return 0; const v = this.dv.getInt16(this.p, true); this.p += 2; return v; };
  Cur.prototype.u32 = function () { if (!this.need(4)) return 0; const v = this.dv.getUint32(this.p, true); this.p += 4; return v; };
  Cur.prototype.i32 = function () { if (!this.need(4)) return 0; const v = this.dv.getInt32(this.p, true); this.p += 4; return v; };
  Cur.prototype.f32 = function () { if (!this.need(4)) return 0; const v = this.dv.getFloat32(this.p, true); this.p += 4; return v; };
  Cur.prototype.f64 = function () { if (!this.need(8)) return 0; const v = this.dv.getFloat64(this.p, true); this.p += 8; return v; };
  /* 64 ビットの 整数は 2^53 まで(それより 大きい 数は 偽の 頭=読まない) */
  Cur.prototype.u64 = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getUint32(this.p + 4, true); this.p += 8; if (hi > 0x1fffff) { this.err = 'big'; return 0; } return hi * 4294967296 + lo; };
  Cur.prototype.i64 = function () { if (!this.need(8)) return 0; const lo = this.dv.getUint32(this.p, true), hi = this.dv.getInt32(this.p + 4, true); this.p += 8; if (hi > 0x1fffff || hi < -0x200000) { this.err = 'big'; return 0; } return hi * 4294967296 + lo; };
  Cur.prototype.str = function (max) {
    const n = this.u64(); if (this.err) return '';
    if (n > (max || LIM.str)) { this.err = 'str'; return ''; }
    if (!this.need(n)) return '';
    let s = '';
    try { s = utf8(this.u8.subarray(this.p, this.p + n)); } catch (e) { this.err = 'utf8'; return ''; }
    this.p += n; return s;
  };
  /* 値の 型(GGUF と 同じ 番号)・いちばん 小さい バイト数(配列の 数の 言い分を 先に 切る) */
  const VMIN = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 8: 8, 9: 12, 10: 8, 11: 8, 12: 8 };
  const VARR = { 0: Uint8Array, 1: Int8Array, 2: Uint16Array, 3: Int16Array, 4: Uint32Array, 5: Int32Array, 6: Float32Array, 12: Float64Array };
  Cur.prototype.val = function (t, depth) {
    switch (t) {
      case 0: return this.u8v(); case 1: return this.i8v(); case 2: return this.u16(); case 3: return this.i16();
      case 4: return this.u32(); case 5: return this.i32(); case 6: return this.f32();
      case 7: { const b = this.u8v(); if (b > 1) this.err = 'bool'; return b === 1; }
      case 8: return this.str();
      case 9: {
        if (depth >= LIM.depth) { this.err = 'deep'; return null; }
        const at = this.u32(), n = this.u64(); if (this.err) return null;
        if (!(at in VMIN)) { this.err = 'vtype'; return null; }
        if (n * VMIN[at] > this.u8.length - this.p) { this.err = 'short'; return null; }
        if (VARR[at]) { const A = new VARR[at](n); for (let i = 0; i < n && !this.err; i++) A[i] = this.val(at, depth + 1); return A; }
        const A = []; for (let i = 0; i < n && !this.err; i++) A.push(this.val(at, depth + 1)); return A;
      }
      case 10: return this.u64(); case 11: return this.i64(); case 12: return this.f64();
      default: this.err = 'vtype'; return null;
    }
  };
  const parsePP = (u8, kind, lim, totalBytes) => {
    const L = lim || LIM;
    const total = totalBytes || u8.length;
    if (u8.length < 24) return bad('short', 0);
    const C = new Cur(u8); C.p = 4;
    const ver = C.u32(); if (ver < 2 || ver > 3) return bad('version', 4);
    const nt = C.u64(), nkv = C.u64();
    if (C.err) return bad(C.err, C.p);
    if (nt > L.tensors) return bad('many', 8);
    if (nkv > L.kv) return bad('many', 16);
    const meta = Object.create(null);
    for (let i = 0; i < nkv; i++) {
      const k = C.str(L.name); const t = C.u32(); if (C.err) return bad(C.err, C.p);
      if (!k.length) return bad('key', C.p);
      if (k in meta) return bad('dup', C.p);
      const v = C.val(t, 0); if (C.err) return bad(C.err, C.p);
      meta[k] = v;
    }
    let al = 32;
    if ('general.alignment' in meta) { al = meta['general.alignment']; if (!isInt(al) || al < 1 || al > 4096 || (al & (al - 1))) return bad('align', C.p); }
    const infos = [];
    for (let i = 0; i < nt; i++) {
      const nm = C.str(L.name), nd = C.u32(); if (C.err) return bad(C.err, C.p);
      if (!nm.length) return bad('name', C.p);
      if (nd < 1 || nd > L.dims) return bad('shape', C.p);
      const ne = []; for (let d = 0; d < nd; d++) ne.push(C.u64());
      const tc = C.u32(), off = C.u64(); if (C.err) return bad(C.err, C.p);
      const ty = PP_TY[tc]; if (!ty) return bad('dtype', C.p);
      infos.push({ nm: nm, ne: ne, ty: ty, off: off });
    }
    const base = Math.ceil(C.p / al) * al;
    if (base > total) return bad('short', C.p);
    const ts = [], seen = Object.create(null);
    for (const f of infos) {
      if (f.nm in seen) return bad('dup', base); seen[f.nm] = 1;
      const sh = f.ne.slice().reverse();   /* いちばん 内が ne[0]=形は 外から 内の 順(torch と 同じ 見え方)に 並べ直す */
      const n = elemsOf(sh, L); if (n < 0) return bad('shape', base);
      const nb = bytesOf(f.ty, sh, n); if (nb < 0) return bad('size', base);
      if (f.off % al) return bad('align', base);
      if (base + f.off + nb > total) return bad('offsets', base);
      ts.push({ name: f.nm, dtype: f.ty, shape: sh, n: n, off: base + f.off, nbytes: nb, run: !!TY[f.ty].run });
    }
    const r = finish(kind, u8, meta, ts, total); if (r.ok) { r.version = ver; r.align = al; }
    return r;
  };

  /* ---- 入口: 何でも 受けて、例外は 外へ 出さない ---- */
  const parse = (src, opts) => {
    try {
      let u8 = null;
      if (src instanceof Uint8Array) u8 = src;
      else if (src instanceof ArrayBuffer) u8 = new Uint8Array(src);
      else if (src && src.buffer instanceof ArrayBuffer && typeof src.byteLength === 'number') u8 = new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
      if (!u8) return bad('input');
      const L = limits();
      if (opts && typeof opts.maxBytes === 'number') {
        L.file = opts.maxBytes;
        L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(opts.maxBytes * 8)));
        L.head = Math.max(L.head, 64 * 1024 * 1024);
      }
      if (u8.length > L.file) return bad('file');
      const k = sniff(u8);
      if (k === 'code') return bad('code', 0);   /* コードが 入りうる 形は 開かない */
      if (k === 'ppuf' || k === 'gguf') return parsePP(u8, k, L);
      if (k === 'safepensor') return parseST(u8, L);
      return bad('unknown', 0);
    } catch (e) {
      return bad('error');   /* ここへ 来たら 読み手の 落ち度(でたらめ試験で 0 回の はず) */
    }
  };

  /* ---- 数を 見る: 単精度の 配列(F32 で 揃って いれば 写さない 窓)。run:false の 型は null ---- */
  const toF32 = (m, name) => {
    const t = m && m.by && (typeof name === 'string' ? m.by[name] : name);
    if (!t || !t.run) return null;
    const u8 = t._u8 || m.u8, abs = u8.byteOffset + t.off, n = t.n;
    if (t.dtype === 'F32') {
      if (LE && abs % 4 === 0) return new Float32Array(u8.buffer, abs, n);
      const out = new Float32Array(n), dv = new DataView(u8.buffer, abs, n * 4);
      for (let i = 0; i < n; i++) out[i] = dv.getFloat32(i * 4, true);
      return out;
    }
    const out = new Float32Array(n);
    if (t.dtype === 'F8_E4M3' || t.dtype === 'F8_E5M2') {
      const isE5 = t.dtype === 'F8_E5M2';
      for (let i = 0; i < n; i++) {
        const b = u8[t.off + i], sgn = (b & 0x80) ? -1 : 1;
        if (isE5) {
          const e = (b >> 2) & 31, m = b & 3;
          out[i] = e === 31 ? (m ? NaN : sgn * Infinity) : (e === 0 ? sgn * m * Math.pow(2, -16) : sgn * (1 + m * 0.25) * Math.pow(2, e - 15));
        } else {
          const e = (b >> 3) & 15, m = b & 7;
          out[i] = (e === 15 && m === 7) ? NaN : (e === 0 ? sgn * m * Math.pow(2, -9) : sgn * (1 + m * 0.125) * Math.pow(2, e - 7));
        }
      }
      return out;
    }
    if (t.dtype === 'Q8_1') {
      const nb = n >> 5, T = f16tab();
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 36, d = T[u8[o] | (u8[o + 1] << 8)], oo = b << 5;
        for (let j = 0; j < 32; j++) { const v = u8[o + 4 + j]; out[oo + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'F16' || t.dtype === 'BF16') {
      const dv = new DataView(u8.buffer, abs, n * 2), T = t.dtype === 'F16' ? f16tab() : null;
      for (let i = 0; i < n; i++) { const h = dv.getUint16(i * 2, true); out[i] = T ? T[h] : bf2f(h); }
      return out;
    }
    if (t.dtype === 'I8') { const a = new Int8Array(u8.buffer, abs, n); for (let i = 0; i < n; i++) out[i] = a[i]; return out; }
    const T = f16tab(), nb = n / 32;
    if (t.dtype === 'Q8_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 34, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 32; j++) { const v = u8[o + 2 + j]; out[q + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'Q4_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 2 + j]; out[q + j] = ((v & 15) - 8) * d; out[q + j + 16] = ((v >> 4) - 8) * d; }
      }
      return out;
    }
    if (t.dtype === 'Q4_1') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 20, d = T[u8[o] | (u8[o + 1] << 8)], m0 = T[u8[o + 2] | (u8[o + 3] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 4 + j]; out[q + j] = (v & 15) * d + m0; out[q + j + 16] = (v >> 4) * d + m0; }
      }
      return out;
    }
    if (t.dtype === 'Q5_0') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 22, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        const qh = (u8[o + 2] | (u8[o + 3] << 8) | (u8[o + 4] << 16) | (u8[o + 5] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 6 + j];
          out[q + j] = (((v & 15) | (((qh >>> j) & 1) << 4)) - 16) * d;
          out[q + j + 16] = (((v >> 4) | (((qh >>> (j + 16)) & 1) << 4)) - 16) * d;
        }
      }
      return out;
    }
    if (t.dtype === 'Q5_1') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 24, d = T[u8[o] | (u8[o + 1] << 8)], m0 = T[u8[o + 2] | (u8[o + 3] << 8)], q = b * 32;
        const qh = (u8[o + 4] | (u8[o + 5] << 8) | (u8[o + 6] << 16) | (u8[o + 7] << 24)) >>> 0;
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 8 + j];
          out[q + j] = ((v & 15) | (((qh >>> j) & 1) << 4)) * d + m0;
          out[q + j + 16] = ((v >> 4) | (((qh >>> (j + 16)) & 1) << 4)) * d + m0;
        }
      }
      return out;
    }
    if (t.dtype === 'Q8_K') {
      const nbK = n / 256, dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 292, d = dv.getFloat32(o, true), q = b * 256;
        for (let j = 0; j < 256; j++) { const v = u8[o + 4 + j]; out[q + j] = (v > 127 ? v - 256 : v) * d; }
      }
      return out;
    }
    if (t.dtype === 'PTQ1_0') {
      const nb128 = n / 128, lut = PTQ1_LUT;
      for (let b = 0, yo = 0; b < nb128; b++) {
        const o = t.off + b * 28, d = T[u8[o + 26] | (u8[o + 27] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[yo++] = lut[u8[o + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 8; m++) out[yo++] = lut[u8[o + 16 + m] * 5 + tr] * d;
        const h0 = u8[o + 24] * 5, h1 = u8[o + 25] * 5;
        for (let tr = 0; tr < 4; tr++) { out[yo++] = lut[h0 + tr] * d; out[yo++] = lut[h1 + tr] * d; }
      }
      return out;
    }
    if (t.dtype === 'IQ2_XXS') {
      const nbK = n / 256, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 66, d = T[u8[o] | (u8[o + 1] << 8)];
        for (let ib = 0; ib < 8; ib++) {
          const qo = o + 2 + ib * 8;
          const aux1 = (u8[qo + 4] | (u8[qo + 5] << 8) | (u8[qo + 6] << 16) | (u8[qo + 7] << 24)) >>> 0;
          const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const go = u8[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
            for (let j = 0; j < 8; j++) out[yo++] = db * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ2_XS') {
      const nbK = n / 256, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 74, d = T[u8[o] | (u8[o + 1] << 8)], so = o + 66;
        for (let ib = 0; ib < 8; ib++) {
          const sc = u8[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qo = o + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const qv = u8[qo + l * 2] | (u8[qo + l * 2 + 1] << 8);
            const go = (qv & 511) * 8, sg = ks[qv >> 9], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[yo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ2_S') {
      const nbK = n / 256, gr = IQ2S_GRID;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 82, d = T[u8[o] | (u8[o + 1] << 8)], qhO = o + 66, so = o + 74;
        for (let ib = 0; ib < 8; ib++) {
          const sc = u8[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qh = u8[qhO + ib], qo = o + 2 + ib * 4, sgO = o + 34 + ib * 4;
          for (let l = 0; l < 4; l++) {
            const go = (u8[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = u8[sgO + l], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[yo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ3_XXS') {
      const nbK = n / 256, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 98, d = T[u8[o] | (u8[o + 1] << 8)], sso = o + 66;
        for (let ib = 0; ib < 8; ib++) {
          const ao = sso + ib * 4;
          const aux = (u8[ao] | (u8[ao + 1] << 8) | (u8[ao + 2] << 16) | (u8[ao + 3] << 24)) >>> 0;
          const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = o + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const sg = ks[(aux >>> (7 * l)) & 127], g1 = u8[qo + l * 2] * 4, g2 = u8[qo + l * 2 + 1] * 4;
            for (let j = 0; j < 4; j++) out[yo++] = db * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
            for (let j = 0; j < 4; j++) out[yo++] = db * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
          }
        }
      }
      return out;
    }
    if (t.dtype === 'IQ3_S') {
      const nbK = n / 256, gr = IQ3S_GRID;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 110, d = T[u8[o] | (u8[o + 1] << 8)], qhO = o + 66, sgBase = o + 74, scO = o + 106;
        for (let ib = 0; ib < 8; ib += 2) {
          const sc = u8[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
          for (let half = 0; half < 2; half++) {
            const dl = half === 0 ? db1 : db2, qh = u8[qhO + ib + half], qo = o + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
            for (let l = 0; l < 4; l++) {
              const g1 = (u8[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
              const g2 = (u8[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
              const sg = u8[sgO + l];
              for (let j = 0; j < 4; j++) out[yo++] = dl * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
              for (let j = 0; j < 4; j++) out[yo++] = dl * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
            }
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q2_0_g64') {
      const nb64 = n / 64;
      for (let b = 0, yo = 0; b < nb64; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 16; j++) {
          const v = u8[o + 2 + j];
          out[yo++] = ((v & 3) - 1) * d;
          out[yo++] = (((v >> 2) & 3) - 1) * d;
          out[yo++] = (((v >> 4) & 3) - 1) * d;
          out[yo++] = (((v >> 6) & 3) - 1) * d;
        }
      }
      return out;
    }
    if (t.dtype === 'TQ1_0') {
      const nbK = n / 256, lut = PTQ1_LUT;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 54, d = T[u8[o + 52] | (u8[o + 53] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) out[yo++] = lut[u8[o + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[yo++] = lut[u8[o + 32 + m] * 5 + tr] * d;
        for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) out[yo++] = lut[u8[o + 48 + m] * 5 + tr] * d;
      }
      return out;
    }
    if (t.dtype === 'TQ2_0') {
      const nbK = n / 256;
      for (let b = 0, yo = 0; b < nbK; b++) {
        const o = t.off + b * 66, d = T[u8[o + 64] | (u8[o + 65] << 8)];
        for (let g = 0; g < 64; g += 32) {
          for (let sh = 0; sh < 8; sh += 2) {
            for (let m = 0; m < 32; m++) out[yo++] = (((u8[o + g + m] >> sh) & 3) - 1) * d;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'MXFP4') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 17, d = E8M0_HALF[u8[o]], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 1 + j]; out[q + j] = KVALUES_MXFP4[v & 15] * d; out[q + j + 16] = KVALUES_MXFP4[v >> 4] * d; }
      }
      return out;
    }
    if (t.dtype === 'IQ4_NL') {
      for (let b = 0; b < nb; b++) {
        const o = t.off + b * 18, d = T[u8[o] | (u8[o + 1] << 8)], q = b * 32;
        for (let j = 0; j < 16; j++) { const v = u8[o + 2 + j]; out[q + j] = KVALUES_IQ4NL[v & 15] * d; out[q + j + 16] = KVALUES_IQ4NL[v >> 4] * d; }
      }
      return out;
    }
    if (t.dtype === 'IQ4_XS') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 136, d = T[u8[o] | (u8[o + 1] << 8)], sh = u8[o + 2] | (u8[o + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((u8[o + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32), qo = o + 8 + ib * 16, yo = b * 256 + ib * 32;
          for (let j = 0; j < 16; j++) { const v = u8[qo + j]; out[yo + j] = dl * KVALUES_IQ4NL[v & 15]; out[yo + j + 16] = dl * KVALUES_IQ4NL[v >> 4]; }
        }
      }
      return out;
    }
    if (t.dtype === 'Q2_K') {
      const nbK = n / 256;
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 84, d = T[u8[o + 80] | (u8[o + 81] << 8)], dmin = T[u8[o + 82] | (u8[o + 83] << 8)];
        let is = 0, yo = b * 256;
        for (let half = 0; half < 2; half++) {
          const qo = o + 16 + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let sc = u8[o + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((u8[qo + l] >> shift) & 3) - ml;
            sc = u8[o + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((u8[qo + 16 + l] >> shift) & 3) - ml;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q3_K') {
      const nbK = n / 256, sc = new Int8Array(16);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 110, hm = o, qs = o + 32, so = o + 96;
        const d = T[u8[o + 108] | (u8[o + 109] << 8)];
        const a0 = (u8[so] | (u8[so + 1] << 8) | (u8[so + 2] << 16) | (u8[so + 3] << 24)) >>> 0;
        const a1 = (u8[so + 4] | (u8[so + 5] << 8) | (u8[so + 6] << 16) | (u8[so + 7] << 24)) >>> 0;
        const a2 = (u8[so + 8] | (u8[so + 9] << 8) | (u8[so + 10] << 16) | (u8[so + 11] << 24)) >>> 0;
        const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4);
        const p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
        const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4);
        const p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
        for (let k = 0; k < 4; k++) {
          sc[k] = ((p0 >>> (k * 8)) & 63) - 32;
          sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32;
          sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32;
          sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32;
        }
        let is = 0, yo = b * 256, m = 1;
        for (let half = 0; half < 2; half++) {
          const qo = qs + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((u8[qo + l] >> shift) & 3) - ((u8[hm + l] & m) ? 0 : 4));
            dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((u8[qo + 16 + l] >> shift) & 3) - ((u8[hm + 16 + l] & m) ? 0 : 4));
            m <<= 1;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q5_K') {
      const nbK = n / 256, sc = new Uint8Array(8), mn = new Uint8Array(8);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 176, d = T[u8[o] | (u8[o + 1] << 8)], dmin = T[u8[o + 2] | (u8[o + 3] << 8)], so = o + 4, qh = o + 16;
        for (let j = 0; j < 4; j++) { sc[j] = u8[so + j] & 63; mn[j] = u8[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (u8[so + j + 4] & 15) | ((u8[so + j - 4] >> 6) << 4); mn[j] = (u8[so + j + 4] >> 4) | ((u8[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const u1 = 1 << (g * 2), u2 = 1 << (g * 2 + 1), qo = o + 48 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) {
            const v = u8[qo + l], hb = u8[qh + l];
            out[oo + l] = d1 * ((v & 15) + ((hb & u1) ? 16 : 0)) - m1;
            out[oo + 32 + l] = d2 * ((v >> 4) + ((hb & u2) ? 16 : 0)) - m2;
          }
        }
      }
      return out;
    }
    if (t.dtype === 'Q4_K') {
      const nbK = n / 256, sc = new Uint8Array(8), mn = new Uint8Array(8);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 144, d = T[u8[o] | (u8[o + 1] << 8)], dmin = T[u8[o + 2] | (u8[o + 3] << 8)], so = o + 4;
        for (let j = 0; j < 4; j++) { sc[j] = u8[so + j] & 63; mn[j] = u8[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (u8[so + j + 4] & 15) | ((u8[so + j - 4] >> 6) << 4); mn[j] = (u8[so + j + 4] >> 4) | ((u8[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const qo = o + 16 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) { const v = u8[qo + l]; out[oo + l] = d1 * (v & 15) - m1; out[oo + 32 + l] = d2 * (v >> 4) - m2; }
        }
      }
      return out;
    }
    if (t.dtype === 'Q6_K') {
      const nbK = n / 256, i8 = (v) => (v > 127 ? v - 256 : v);
      for (let b = 0; b < nbK; b++) {
        const o = t.off + b * 210, d = T[u8[o + 208] | (u8[o + 209] << 8)];
        for (let half = 0; half < 2; half++) {
          const ql = o + half * 64, qh = o + 128 + half * 32, sc = o + 192 + half * 8, yo = b * 256 + half * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4, qv = u8[qh + l];
            const q1 = ((u8[ql + l] & 15) | ((qv & 3) << 4)) - 32;
            const q2 = ((u8[ql + l + 32] & 15) | (((qv >> 2) & 3) << 4)) - 32;
            const q3 = ((u8[ql + l] >> 4) | (((qv >> 4) & 3) << 4)) - 32;
            const q4 = ((u8[ql + l + 32] >> 4) | (((qv >> 6) & 3) << 4)) - 32;
            out[yo + l] = d * i8(u8[sc + is]) * q1;
            out[yo + l + 32] = d * i8(u8[sc + is + 2]) * q2;
            out[yo + l + 64] = d * i8(u8[sc + is + 4]) * q3;
            out[yo + l + 96] = d * i8(u8[sc + is + 6]) * q4;
          }
        }
      }
      return out;
    }
    return null;
  };

  /* ---- ランダムアクセス・ストリーミング解析 (2GB 超モデルでもヘッダのみ先読み、テンソルは File.slice / OPFS でオンデマンド取得) ---- */
  const _wrapStreamSource = (src) => {
    if (!src) return null;
    if (typeof src.readSlice === 'function' && typeof src.byteLength === 'number') return src;
    if (typeof Blob !== 'undefined' && src instanceof Blob) {
      return {
        byteLength: src.size,
        readSlice: async (off, len) => new Uint8Array(await src.slice(off, off + len).arrayBuffer())
      };
    }
    if (src instanceof Uint8Array || src instanceof ArrayBuffer) {
      const u8 = src instanceof Uint8Array ? src : new Uint8Array(src);
      return {
        byteLength: u8.byteLength,
        readSlice: async (off, len) => u8.subarray(off, Math.min(u8.byteLength, off + len))
      };
    }
    return null;
  };
  const parseStream = async (src, opts) => {
    try {
      const source = _wrapStreamSource(src);
      if (!source || !(source.byteLength >= 10)) return bad('input');
      const L = limits();
      const total = source.byteLength;
      L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(total * 8)));
      L.head = Math.max(L.head, 64 * 1024 * 1024);
      if (opts && typeof opts.maxBytes === 'number') {
        L.file = opts.maxBytes;
        L.elems = Math.max(L.elems, Math.min(0x1fffffffffffff, Math.floor(opts.maxBytes * 8)));
      }
      const probeHead = await source.readSlice(0, Math.min(total, 64));
      const k = sniff(probeHead);
      if (k === 'code') return bad('code', 0);
      let res = null;
      if (k === 'safepensor') {
        const dv = new DataView(probeHead.buffer, probeHead.byteOffset, probeHead.byteLength);
        const lo = dv.getUint32(0, true), hi = dv.getUint32(4, true);
        if (hi !== 0 || lo < 2 || lo > L.head || 8 + lo > total) return bad('head', 0);
        const headU8 = await source.readSlice(0, 8 + lo);
        res = parseST(headU8, L, total);
      } else if (k === 'gguf' || k === 'ppuf') {
        const autoWin = total > 512 * 1024 * 1024 ? 16 * 1024 * 1024 : (total > 64 * 1024 * 1024 ? 4 * 1024 * 1024 : 262144);
        let win = Math.min(total, Math.max(65536, (opts && opts.headerBytes) || autoWin));
        const maxWin = Math.min(total, Math.max(L.head, 64 * 1024 * 1024));
        while (true) {
          const headU8 = await source.readSlice(0, win);
          res = parsePP(headU8, k, L, total);
          if (res.ok || (res.why !== 'short' && res.why !== 'head') || win >= maxWin) break;
          win = Math.min(maxWin, win * 2);
        }
      } else {
        return bad('unknown', 0);
      }
      if (!res || !res.ok) return res || bad('error');
      res.streaming = true;
      res.source = source;
      res.readTensor = async (name) => {
        const t = typeof name === 'string' ? res.by[name] : name;
        if (!t) return null;
        return await source.readSlice(t.off, t.nbytes);
      };
      res.readTensorF32 = async (name) => {
        const t = typeof name === 'string' ? res.by[name] : name;
        if (!t || !t.run) return null;
        const raw = await source.readSlice(t.off, t.nbytes);
        const tmp = Object.assign({}, t, { off: 0, _u8: raw });
        return toF32({ ok: true, u8: raw, by: { [t.name]: tmp } }, t.name);
      };
      return res;
    } catch (e) {
      return bad('error');
    }
  };

  /* ---- OPFS (Origin Private File System) ストア: 2GB 超モデルをブラウザのディスク領域へストリーミング保存し File.slice() で参照 ---- */
  const createOPFSStore = (dirName) => {
    const dir = String(dirName || 'nanojsllm-models').replace(/[^a-zA-Z0-9._-]/g, '_');
    const safeName = (n) => String(n || '').replace(/[^a-zA-Z0-9._-]/g, '_');
    const supported = () => !!(typeof navigator !== 'undefined' && navigator.storage && typeof navigator.storage.getDirectory === 'function');
    const getDir = async () => {
      if (!supported()) throw new Error('OPFS not supported in this environment');
      const root = await navigator.storage.getDirectory();
      return await root.getDirectoryHandle(dir, { create: true });
    };
    const putStream = async (name, urlOrBlob, onProgress) => {
      const fn = safeName(name);
      if (!fn) return bad('name');
      const d = await getDir();
      const fh = await d.getFileHandle(fn, { create: true });
      const ws = await fh.createWritable();
      let loaded = 0, total = 0;
      try {
        if (typeof urlOrBlob === 'string') {
          const resp = await fetch(urlOrBlob);
          if (!resp.ok || !resp.body) throw new Error('HTTP ' + resp.status);
          total = Number(resp.headers.get('content-length') || 0);
          const reader = resp.body.getReader();
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            await ws.write(value);
            loaded += value.byteLength;
            if (typeof onProgress === 'function') onProgress({ loaded: loaded, total: total || null, pct: total ? Math.min(100, Math.round(loaded * 100 / total)) : null });
          }
        } else if (typeof Blob !== 'undefined' && urlOrBlob instanceof Blob) {
          total = urlOrBlob.size;
          await ws.write(urlOrBlob);
          loaded = total;
        } else if (urlOrBlob instanceof Uint8Array || urlOrBlob instanceof ArrayBuffer) {
          const u8 = urlOrBlob instanceof Uint8Array ? urlOrBlob : new Uint8Array(urlOrBlob);
          total = u8.byteLength;
          await ws.write(u8);
          loaded = total;
        } else {
          throw new Error('unsupported source');
        }
        await ws.close();
        return { ok: true, name: fn, bytes: loaded };
      } catch (e) {
        try { await ws.abort(); } catch (_) {}
        return bad('opfs');
      }
    };
    const openSource = async (name) => {
      const d = await getDir();
      const fh = await d.getFileHandle(safeName(name));
      const file = await fh.getFile();
      return {
        name: file.name,
        byteLength: file.size,
        readSlice: async (off, len) => new Uint8Array(await file.slice(off, off + len).arrayBuffer())
      };
    };
    const list = async () => {
      const d = await getDir();
      const out = [];
      for await (const [nm, handle] of d.entries()) {
        if (handle.kind === 'file') { const f = await handle.getFile(); out.push({ name: nm, bytes: f.size }); }
      }
      return out;
    };
    const remove = async (name) => { const d = await getDir(); await d.removeEntry(safeName(name)); return { ok: true }; };
    return { supported: supported, putStream: putStream, openSource: openSource, list: list, remove: remove };
  };

  /* ---- 分割 GGUF / Safetensors (00001-of-00002.gguf 等) のゼロコピー統合読み込み ---- */
  const parseSharded = (shards, opts) => {
    if (!Array.isArray(shards) || !shards.length) return bad('input');
    const parsed = [];
    for (let i = 0; i < shards.length; i++) {
      const s = shards[i];
      const p = (s && typeof s === 'object' && s.ok === true && s.by && s.u8) ? s : parse(s, opts);
      if (!p || !p.ok) return p || bad('shard:' + i);
      parsed.push(p);
    }
    const meta = Object.create(null);
    const ts = [], by = Object.create(null);
    let totalBytes = 0, dataBytes = 0, allRun = true;
    for (let i = 0; i < parsed.length; i++) {
      const p = parsed[i];
      totalBytes += p.bytes;
      for (const k in p.meta) if (!(k in meta)) meta[k] = p.meta[k];
      for (let j = 0; j < p.tensors.length; j++) {
        const t = p.tensors[j];
        if (t.name in by) return bad('dup');
        const entry = Object.assign({}, t, { _u8: t._u8 || p.u8, _shard: i });
        ts.push(entry);
        by[entry.name] = entry;
        dataBytes += entry.nbytes;
        if (!entry.run) allRun = false;
      }
    }
    return {
      ok: true,
      kind: parsed[0].kind,
      sharded: true,
      shards: parsed.length,
      meta: meta,
      tensors: ts,
      by: by,
      u8: parsed[0].u8,
      bytes: totalBytes,
      dataBytes: dataBytes,
      run: allRun
    };
  };

  /* ---- フラットバイナリ (.bin + tokenizer.bin) 宣言的スキーマ・ゼロコピーパーサー ---- */
  const _asU8 = (src) => src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : (ArrayBuffer.isView(src) ? new Uint8Array(src.buffer, src.byteOffset, src.byteLength) : null));
  const parseLlama2CTokenizer = (src, vocabSize) => {
    const u8 = _asU8(src);
    if (!u8 || u8.length < 4) return bad('input');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const maxLen = dv.getInt32(0, true);
    if (maxLen <= 0 || maxLen > 65536) return bad('tok_header');
    const limit = vocabSize && vocabSize > 0 ? vocabSize : 0x7fffffff;
    /* Pass 1: 境界検証と件数確定（動的配列再確保を排除） */
    let cursor = 4, count = 0;
    while (cursor + 8 <= u8.length && count < limit) {
      const sz = dv.getInt32(cursor + 4, true);
      if (sz < 0 || sz > maxLen * 4 || cursor + 8 + sz > u8.length) return bad('tok_entry');
      cursor += 8 + sz;
      count++;
    }
    if (vocabSize && vocabSize > 0 && count < vocabSize) return bad('tok_short');
    /* Pass 2: 固定長配列へ一括展開 */
    const tokens = new Array(count), scores = new Float32Array(count);
    cursor = 4;
    for (let i = 0; i < count; i++) {
      scores[i] = dv.getFloat32(cursor, true);
      const sz = dv.getInt32(cursor + 4, true);
      tokens[i] = utf8Soft(u8.subarray(cursor + 8, cursor + 8 + sz)).s;
      cursor += 8 + sz;
    }
    return { ok: true, maxTokenLength: maxLen, vocabSize: count, tokens: tokens, scores: scores };
  };

  const _compileBinSchema = (u8, baseOff, sections) => {
    const ts = [], by = Object.create(null);
    let off = baseOff, dataBytes = 0;
    for (let s = 0; s < sections.length; s++) {
      const spec = sections[s];
      if (!spec) continue;
      if (spec.skip) {
        if (off + spec.skip <= u8.length) off += spec.skip;
        else if (!spec.opt) return bad('eof:' + (spec.tag || s));
        continue;
      }
      let n = 1;
      for (let d = 0; d < spec.sh.length; d++) n *= spec.sh[d];
      const nbytes = n * 4;
      const rep = spec.rep || 1;
      if (off + nbytes * rep > u8.length) return bad('eof:' + spec.tag);
      for (let i = 0; i < rep; i++) {
        const name = spec.pat.includes('#') ? spec.pat.replace('#', String(i)) : spec.pat;
        const entry = { name: name, dtype: 'F32', shape: spec.sh, n: n, off: off, nbytes: nbytes, run: true };
        ts.push(entry);
        by[name] = entry;
        off += nbytes;
        dataBytes += nbytes;
      }
    }
    return { ok: true, ts: ts, by: by, dataBytes: dataBytes };
  };

  const _BIN_HDR_KEYS = ['dim', 'hiddenDim', 'nLayers', 'nHeads', 'nKvHeads', 'rawVocab', 'seqLen'];
  const _readI32Record = (dv, keys, base) => {
    const rec = Object.create(null);
    for (let i = 0; i < keys.length; i++) rec[keys[i]] = dv.getInt32(base + i * 4, true);
    return rec;
  };
  const parseLlama2C = (src, tokSrc, opt) => {
    opt = opt || {};
    const u8 = _asU8(src);
    if (!u8 || u8.length < _BIN_HDR_KEYS.length * 4) return bad('input');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    const cfg = _readI32Record(dv, _BIN_HDR_KEYS, 0);
    const dim = cfg.dim, hiddenDim = cfg.hiddenDim, nLayers = cfg.nLayers, nHeads = cfg.nHeads, nKvHeads = cfg.nKvHeads, seqLen = cfg.seqLen;
    const vocabSignMask = cfg.rawVocab >> 31;
    const hasSeparateHead = vocabSignMask !== 0;
    const vocabSize = (cfg.rawVocab ^ vocabSignMask) - vocabSignMask;
    if (dim <= 0 || hiddenDim <= 0 || nLayers <= 0 || nHeads <= 0 || nKvHeads <= 0 || vocabSize <= 0 || seqLen <= 0) return bad('header');
    if (dim % nHeads !== 0 || nHeads % nKvHeads !== 0) return bad('heads');
    const headSize = (dim / nHeads) | 0;
    const kvDim = ((dim * nKvHeads) / nHeads) | 0;
    const layout = _compileBinSchema(u8, 28, [
      { pat: 'token_embd.weight', tag: 'embd', rep: 1, sh: [vocabSize, dim] },
      { pat: 'blk.#.attn_norm.weight', tag: 'attn_norm', rep: nLayers, sh: [dim] },
      { pat: 'blk.#.attn_q.weight', tag: 'wq', rep: nLayers, sh: [dim, dim] },
      { pat: 'blk.#.attn_k.weight', tag: 'wk', rep: nLayers, sh: [kvDim, dim] },
      { pat: 'blk.#.attn_v.weight', tag: 'wv', rep: nLayers, sh: [kvDim, dim] },
      { pat: 'blk.#.attn_output.weight', tag: 'wo', rep: nLayers, sh: [dim, dim] },
      { pat: 'blk.#.ffn_norm.weight', tag: 'ffn_norm', rep: nLayers, sh: [dim] },
      { pat: 'blk.#.ffn_gate.weight', tag: 'w1', rep: nLayers, sh: [hiddenDim, dim] },
      { pat: 'blk.#.ffn_down.weight', tag: 'w2', rep: nLayers, sh: [dim, hiddenDim] },
      { pat: 'blk.#.ffn_up.weight', tag: 'w3', rep: nLayers, sh: [hiddenDim, dim] },
      { pat: 'output_norm.weight', tag: 'out_norm', rep: 1, sh: [dim] },
      { skip: seqLen * (headSize >>> 1) * 8, opt: true, tag: 'rope_cis' },
      hasSeparateHead ? { pat: 'output.weight', tag: 'wcls', rep: 1, sh: [vocabSize, dim] } : null
    ]);
    if (!layout.ok) return layout;
    const meta = Object.assign(Object.create(null), {
      'general.architecture': 'llama',
      'general.name': opt.name || 'llama2c-model',
      'llama.embedding_length': dim,
      'llama.feed_forward_length': hiddenDim,
      'llama.block_count': nLayers,
      'llama.attention.head_count': nHeads,
      'llama.attention.head_count_kv': nKvHeads,
      'llama.context_length': seqLen,
      'llama.rope.freq_base': 10000,
      'llama.attention.layer_norm_rms_epsilon': 1e-5,
      'tokenizer.ggml.bos_token_id': 1,
      'tokenizer.ggml.eos_token_id': 2
    });
    if (tokSrc) {
      const tk = (tokSrc && tokSrc.ok && tokSrc.tokens) ? tokSrc : parseLlama2CTokenizer(tokSrc, vocabSize);
      if (!tk.ok) return tk;
      meta['tokenizer.ggml.model'] = 'llama';
      meta['tokenizer.ggml.tokens'] = tk.tokens;
      meta['tokenizer.ggml.scores'] = tk.scores;
    }
    const ts = layout.ts, by = layout.by, dataBytes = layout.dataBytes;
    return {
      ok: true,
      kind: 'llama2c',
      meta: meta,
      tensors: ts,
      by: by,
      u8: u8,
      bytes: u8.length,
      dataBytes: dataBytes,
      run: true
    };
  };

  /* =========================================================
   * C4 推論(素の JS・Float64 で 足し合わせ・WebGPU/WASM/BigInt なし)
   *   形: 前の RMS → 注意(RoPE・頭 h・KV の 控え)→ 足す → RMS → SwiGLU → 足す … → RMS → 埋め込みの 重みで 語の 点(tied)
   *   重みの 持ち方: 2 次は QMat(int8 の q と 32 個ごとの 倍率 s)か FMat(f32)。I8+.scale・Q8_0・Q4_0 は QMat・F32/F16/BF16 は FMat
   * ========================================================= */
  const SPECIALS = ['PAD', 'BOS', 'EOS', 'U', 'A', 'CODE', 'ECODE', 'REF', 'EREF', 'PLAN', 'EPLAN', 'SEP', 'BLOCK', 'EBLOCK', 'CTX', 'ECTX'];
  /* ---- 字の 切り方(_scratch/coldcode/train/bpe.py と 1 字も 違わない)---- */
  const ccls = (o) => {
    if (o === 10) return 'N';
    if (o === 32 || o === 9 || o === 13 || o === 12 || o === 11) return 'S';
    if (o >= 48 && o <= 57) return 'D';
    if ((o >= 65 && o <= 90) || (o >= 97 && o <= 122) || (o >= 0xc0 && o <= 0x24f && o !== 0xd7 && o !== 0xf7) || (o >= 0x1e00 && o <= 0x1eff)) return 'L';
    if ((o >= 0xac00 && o <= 0xd7a3) || (o >= 0x1100 && o <= 0x11ff) || (o >= 0x3130 && o <= 0x318f)) return 'H';
    if ((o >= 0x3040 && o <= 0x30ff) || (o >= 0x31f0 && o <= 0x31ff) || (o >= 0xff66 && o <= 0xff9f)) return 'K';
    if ((o >= 0x4e00 && o <= 0x9fff) || (o >= 0x3400 && o <= 0x4dbf) || (o >= 0xf900 && o <= 0xfaff)) return 'C';
    return 'P';
  };
  const RUNC = { L: 1, H: 1, K: 1, C: 1 };
  const pretok = (s) => {
    const cs = Array.from(s), n = cs.length, k = new Array(n), out = [];
    for (let i = 0; i < n; i++) k[i] = ccls(cs[i].codePointAt(0));
    let i = 0;
    while (i < n) {
      const c = k[i];
      if (c === 'S') {
        let j = i; while (j < n && k[j] === 'S') j++;
        if (j < n && k[j] !== 'N') {
          if (j - i > 1) out.push(cs.slice(i, j - 1).join(''));
          const c2 = k[j]; let e = j + 1;
          if (RUNC[c2]) while (e < n && k[e] === c2) e++;
          out.push(cs.slice(j - 1, e).join('')); i = e;
        } else { out.push(cs.slice(i, j).join('')); i = j; }
        continue;
      }
      let e = i + 1;
      if (RUNC[c]) while (e < n && k[e] === c) e++;
      out.push(cs.slice(i, e).join('')); i = e;
    }
    return out;
  };
  const u8of = (s) => {   /* 字 → UTF-8(TextEncoder が 無い 端末でも) */
    const o = [];
    for (const ch of s) {
      const c = ch.codePointAt(0);
      if (c < 0x80) o.push(c);
      else if (c < 0x800) o.push(0xc0 | (c >> 6), 0x80 | (c & 63));
      else if (c < 0x10000) o.push(0xe0 | (c >> 12), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
      else o.push(0xf0 | (c >> 18), 0x80 | ((c >> 12) & 63), 0x80 | ((c >> 6) & 63), 0x80 | (c & 63));
    }
    return o;
  };
  const utf8Soft = (u8) => {   /* 字に 戻す(壊れた 所は U+FFFD・途中で 切れた 字は 残す=続きを 待つ) */
    let s = '', i = 0; const n = u8.length;
    while (i < n) {
      const c = u8[i];
      if (c < 0x80) { s += String.fromCharCode(c); i++; continue; }
      const m = c >= 0xf0 && c < 0xf8 ? 3 : c >= 0xe0 ? 2 : c >= 0xc2 ? 1 : -1;
      if (m < 0) { s += '�'; i++; continue; }
      if (i + m > n - 1) return { s: s, rest: u8.slice(i) };
      let cp = c & (0x3f >> m), okk = true;
      for (let t = 1; t <= m; t++) { const d = u8[i + t]; if (d === undefined) return { s: s, rest: u8.slice(i) }; if ((d & 0xc0) !== 0x80) { okk = false; break; } cp = (cp << 6) | (d & 63); }
      if (!okk || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) { s += '�'; i++; continue; }
      s += String.fromCodePoint(cp); i += m + 1;
    }
    return { s: s, rest: [] };
  };
  const mkTok = (merges, nb) => {
    nb = nb || 16;
    const rank = new Map(), bytes = [];
    for (let i = 0; i < nb; i++) bytes.push(null);
    for (let b = 0; b < 256; b++) bytes.push([b]);
    for (let i = 0; i < merges.length; i++) { const a = merges[i][0], b = merges[i][1]; rank.set(a * 65536 + b, i); bytes.push((bytes[a] || []).concat(bytes[b] || [])); }
    const cache = new Map();
    const word = (w) => {
      const hit = cache.get(w); if (hit) return hit;
      const raw = u8of(w);
      let len = raw.length;
      const ids = new Array(len);
      for (let i = 0; i < len; i++) ids[i] = nb + raw[i];
      while (len > 1) {
        let br = 1 << 30, ba = -1, bb = -1;
        for (let i = 0; i + 1 < len; i++) {
          const r = rank.get(ids[i] * 65536 + ids[i + 1]);
          if (r !== undefined && r < br) { br = r; ba = ids[i]; bb = ids[i + 1]; }
        }
        if (ba < 0) break;
        const nid = nb + 256 + br;
        let wi = 0;
        for (let i = 0; i < len;) {
          if (i + 1 < len && ids[i] === ba && ids[i + 1] === bb) { ids[wi++] = nid; i += 2; }
          else { ids[wi++] = ids[i]; i++; }
        }
        len = wi;
      }
      ids.length = len;
      if (cache.size < 50000) cache.set(w, ids);
      return ids;
    };
    const encode = (s) => { const o = []; for (const w of pretok(s)) { const a = word(w); for (let i = 0; i < a.length; i++) o.push(a[i]); } return o; };
    const sp = {}; SPECIALS.forEach((n, i) => { sp[n] = i; });
    /* 戻す: 印は 名前で・字は バイトを まとめて */
    const decode = (ids) => { const b = []; for (const id of ids) { const x = bytes[id]; if (x) for (let i = 0; i < x.length; i++) b.push(x[i]); } return utf8Soft(b).s; };
    return { nb: nb, n: bytes.length, rank: rank, bytes: bytes, encode: encode, decode: decode, sp: sp, pretok: pretok };
  };

  /* ---- 標準 GGUF トークナイザー (tokenizer.ggml.tokens + merges) ---- */
  let GPT2_U2B = null, GPT2_B2U = null;
  const initGpt2Map = () => {
    if (GPT2_U2B) return;
    GPT2_U2B = new Map(); GPT2_B2U = new Array(256);
    const bs = [];
    for (let b = 33; b <= 126; b++) bs.push(b);
    for (let b = 161; b <= 172; b++) bs.push(b);
    for (let b = 174; b <= 255; b++) bs.push(b);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) { if (bs.indexOf(b) < 0) { bs.push(b); cs.push(256 + n); n++; } }
    for (let i = 0; i < 256; i++) { const ch = String.fromCodePoint(cs[i]); GPT2_B2U[bs[i]] = ch; GPT2_U2B.set(ch, bs[i]); }
  };
  const mkGgufTok = (tokens, strMerges, md) => {
    initGpt2Map();
    const tokToId = new Map();
    for (let i = 0; i < tokens.length; i++) tokToId.set(tokens[i], i);
    const rank = new Map();
    if (Array.isArray(strMerges)) {
      for (let i = 0; i < strMerges.length; i++) {
        if (typeof strMerges[i] === 'string') rank.set(strMerges[i], i);
      }
    }
    const bos = numMeta(md['tokenizer.ggml.bos_token_id'], 1);
    const eos = numMeta(md['tokenizer.ggml.eos_token_id'], 2);
    const sp = { BOS: bos, EOS: eos };
    if (tokToId.has('<|im_start|>')) sp.IM_START = tokToId.get('<|im_start|>');
    if (tokToId.has('<|im_end|>')) sp.IM_END = tokToId.get('<|im_end|>');
    if (tokToId.has('<|turn>')) sp.TURN_START = tokToId.get('<|turn>');
    if (tokToId.has('<turn|>')) { sp.TURN_END = tokToId.get('<turn|>'); sp.EOS = sp.TURN_END; }
    if (tokToId.has('<|channel>')) sp.CH_START = tokToId.get('<|channel>');
    if (tokToId.has('<channel|>')) sp.CH_END = tokToId.get('<channel|>');
    if (tokToId.has('<start_of_turn>')) sp.G_TURN_START = tokToId.get('<start_of_turn>');
    if (tokToId.has('<end_of_turn>')) { sp.G_TURN_END = tokToId.get('<end_of_turn>'); sp.EOS = sp.G_TURN_END; }
    if (tokToId.has('<|start_of_role|>')) sp.ROLE_START = tokToId.get('<|start_of_role|>');
    if (tokToId.has('<|end_of_role|>')) sp.ROLE_END = tokToId.get('<|end_of_role|>');
    if (tokToId.has('<|end_of_text|>')) { sp.EOT = tokToId.get('<|end_of_text|>'); sp.EOS = sp.EOT; }
    if (tokToId.has('<|begin_of_text|>')) sp.BOT = tokToId.get('<|begin_of_text|>');
    if (tokToId.has('<|start_header_id|>')) sp.HDR_START = tokToId.get('<|start_header_id|>');
    if (tokToId.has('<|end_header_id|>')) sp.HDR_END = tokToId.get('<|end_header_id|>');
    if (tokToId.has('<|endoftext|>')) sp.EOS = tokToId.get('<|endoftext|>');
    if (tokToId.has('<|eot_id|>')) { sp.EOT_ID = tokToId.get('<|eot_id|>'); sp.EOS = sp.EOT_ID; }
    const ttypes = md['tokenizer.ggml.token_type'];
    const scores = md['tokenizer.ggml.scores'];
    const isGemma4Tok = md['tokenizer.ggml.model'] === 'gemma4';
    const isSpm = md['tokenizer.ggml.model'] === 'llama' || isGemma4Tok || (!Array.isArray(strMerges) && (Array.isArray(scores) || ArrayBuffer.isView(scores)));
    const addSpacePrefix = md['tokenizer.ggml.add_space_prefix'] !== false;
    const wCache = new Map();
    /* O(N log N) BPE merge engine (doubly-linked list + binary min-heap) — replaces O(N^2) splice loop */
    const bpeMergeFast = (syms, pairScore) => {
      const n = syms.length;
      if (n < 2) return syms;
      const prev = new Int32Array(n), next = new Int32Array(n), ver = new Int32Array(n);
      const alive = new Uint8Array(n);
      for (let i = 0; i < n; i++) { prev[i] = i - 1; next[i] = i + 1 < n ? i + 1 : -1; alive[i] = 1; }
      const hPri = [], hL = [], hR = [], hVL = [], hVR = [];
      const hPush = (pri, l, r) => {
        let idx = hPri.length;
        hPri.push(pri); hL.push(l); hR.push(r); hVL.push(ver[l]); hVR.push(ver[r]);
        while (idx > 0) {
          const p = (idx - 1) >> 1;
          if (hPri[p] < pri || (hPri[p] === pri && hL[p] <= l)) break;
          hPri[idx] = hPri[p]; hL[idx] = hL[p]; hR[idx] = hR[p]; hVL[idx] = hVL[p]; hVR[idx] = hVR[p];
          idx = p;
        }
        hPri[idx] = pri; hL[idx] = l; hR[idx] = r; hVL[idx] = ver[l]; hVR[idx] = ver[r];
      };
      const hPop = () => {
        const l = hL[0], r = hR[0], vl = hVL[0], vr = hVR[0];
        const last = hPri.length - 1;
        const pri = hPri.pop(), ll = hL.pop(), lr = hR.pop(), lvl = hVL.pop(), lvr = hVR.pop();
        if (last > 0) {
          let idx = 0;
          while (true) {
            const c1 = (idx << 1) + 1, c2 = c1 + 1;
            if (c1 >= last) break;
            let best = c1;
            if (c2 < last && (hPri[c2] < hPri[c1] || (hPri[c2] === hPri[c1] && hL[c2] < hL[c1]))) best = c2;
            if (pri < hPri[best] || (pri === hPri[best] && ll <= hL[best])) break;
            hPri[idx] = hPri[best]; hL[idx] = hL[best]; hR[idx] = hR[best]; hVL[idx] = hVL[best]; hVR[idx] = hVR[best];
            idx = best;
          }
          hPri[idx] = pri; hL[idx] = ll; hR[idx] = lr; hVL[idx] = lvl; hVR[idx] = lvr;
        }
        return [l, r, vl, vr];
      };
      for (let i = 0; i < n - 1; i++) {
        const pri = pairScore(syms[i], syms[i + 1]);
        if (pri < Infinity) hPush(pri, i, i + 1);
      }
      while (hPri.length > 0) {
        const [l, r, vl, vr] = hPop();
        if (!alive[l] || !alive[r] || ver[l] !== vl || ver[r] !== vr || next[l] !== r) continue;
        syms[l] = syms[l] + syms[r];
        ver[l]++;
        alive[r] = 0;
        const nr = next[r];
        next[l] = nr;
        if (nr >= 0) prev[nr] = l;
        const pl = prev[l];
        if (pl >= 0) { const pri = pairScore(syms[pl], syms[l]); if (pri < Infinity) hPush(pri, pl, l); }
        if (nr >= 0) { const pri = pairScore(syms[l], syms[nr]); if (pri < Infinity) hPush(pri, l, nr); }
      }
      const out = [];
      for (let i = 0; i >= 0 && i < n; i = next[i]) if (alive[i]) out.push(syms[i]);
      return out;
    };
    const scoreRank = (a, b) => { const r = rank.get(a + ' ' + b); return r !== undefined ? r : Infinity; };
    const scoreSpm = (a, b) => {
      const mid = tokToId.get(a + b);
      if (mid === undefined) return Infinity;
      const sc = (scores && scores[mid] !== undefined) ? Number(scores[mid]) : -mid;
      return -sc; /* min-heap minimizes -score == maximizes score */
    };
    const encodeSpm = (s) => {
      let text = String(s || '');
      if (!text) return [];
      if (addSpacePrefix && !text.startsWith('\u2581')) text = '\u2581' + text;
      text = text.replace(/ /g, '\u2581');
      let syms = [];
      for (const ch of text) {
        if (tokToId.has(ch)) syms.push(ch);
        else {
          for (const b of u8of(ch)) {
            const hx = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
            if (tokToId.has(hx)) syms.push(hx);
          }
        }
      }
      syms = bpeMergeFast(syms, rank.size > 0 ? scoreRank : scoreSpm);
      const ids = [];
      for (const sym of syms) { const id = tokToId.get(sym); if (id !== undefined) ids.push(id); }
      return ids;
    };
    const encode = (s) => {
      if (isSpm) return encodeSpm(s);
      const out = [];
      for (const piece of pretok(String(s || ''))) {
        const hit = wCache.get(piece);
        if (hit) { for (let i = 0; i < hit.length; i++) out.push(hit[i]); continue; }
        const bs = u8of(piece);
        let syms = new Array(bs.length);
        for (let i = 0; i < bs.length; i++) syms[i] = GPT2_B2U[bs[i]];
        syms = bpeMergeFast(syms, scoreRank);
        const ids = [];
        for (const sym of syms) {
          const id = tokToId.get(sym);
          if (id !== undefined) ids.push(id);
          else {
            for (const b of u8of(sym)) {
              const hx = '<0x' + b.toString(16).toUpperCase().padStart(2, '0') + '>';
              if (tokToId.has(hx)) ids.push(tokToId.get(hx));
            }
          }
        }
        if (wCache.size < 4096) wCache.set(piece, ids);
        for (let i = 0; i < ids.length; i++) out.push(ids[i]);
      }
      return out;
    };
    const decode = (ids) => {
      const bs = [];
      for (const id of ids) {
        if (id < 0 || id >= tokens.length) continue;
        if (ttypes && (ttypes[id] === 3 || ttypes[id] === 4)) continue;
        const t = tokens[id];
        if (!t || (t.startsWith('<|') && t.endsWith('|>')) || t === '<s>' || t === '</s>') continue;
        if (isSpm) {
          if (t.length === 6 && t.startsWith('<0x') && t.endsWith('>')) {
            const bv = parseInt(t.slice(3, 5), 16);
            if (!isNaN(bv)) { bs.push(bv); continue; }
          }
          const str = t.replace(/\u2581/g, ' ');
          for (const u of u8of(str)) bs.push(u);
          continue;
        }
        for (const ch of t) {
          const b = GPT2_U2B.get(ch);
          if (b !== undefined) bs.push(b);
          else for (const u of u8of(ch)) bs.push(u);
        }
      }
      const txt = utf8Soft(bs).s;
      return isSpm && addSpacePrefix && txt.startsWith(' ') ? txt.slice(1) : txt;
    };
    return { n: tokens.length, sp: sp, encode: encode, decode: decode, tokens: tokens, kind: isSpm ? 'spm' : 'bpe' };
  };
  const mkTokAuto = (m, mt, V) => {
    if (mt.merges && V >= 16 + 256) return mkTok(mt.merges, 16);
    const md = (m && m.meta) || {};
    const tokens = md['tokenizer.ggml.tokens'];
    if (Array.isArray(tokens) && tokens.length === V) return mkGgufTok(tokens, md['tokenizer.ggml.merges'], md);
    return null;
  };
  /* ---- 重みを 組む ---- */
  const tens = (m, n) => m.by[n] || null;
  const qmatFrom = (m, wt, st) => {
    /* wt: [r, c] の I8/Q8_0/Q4_0/Q4_K/Q6_K か F32/F16/BF16・st: I8 の 時の .scale(F16 [r, c/32]) */
    const sh = wt.shape, r = sh[0], c = sh[1];
    if (sh.length !== 2) return null;
    const u8 = wt._u8 || m.u8;
    if (wt.dtype === 'I8' && st) {
      if (c % 32 || st.shape[0] !== r || st.shape[1] !== c / 32) return null;
      const q = new Int8Array(u8.buffer, u8.byteOffset + wt.off, r * c).slice(), s = toF32(m, st);
      return s ? { k: 'q', r: r, c: c, q: q, s: Float32Array.from(s) } : null;
    }
    if (wt.dtype === 'Q8_0') {
      if (c % 32) return null;
      const nb = r * c / 32, q = new Int8Array(r * c), s = new Float32Array(nb), T = f16tab();
      for (let b = 0, o = wt.off, qo = 0; b < nb; b++, o += 34, qo += 32) {
        s[b] = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 32; j++) q[qo + j] = u8[o + 2 + j];
      }
      return { k: 'q', r: r, c: c, q: q, s: s };
    }
    if (wt.dtype === 'Q4_0') {
      if (c % 32) return null;
      /* パック済みのまま保持(Int8 展開せずメモリ約半分・WebGPU Q4_0 シェーダとも直結・subarray ゼロアロケーション) */
      const nb = r * c / 32, q = new Uint8Array(nb * 16), s = new Float32Array(nb), T = f16tab();
      for (let b = 0, o = wt.off, qo = 0; b < nb; b++, o += 18, qo += 16) {
        s[b] = T[u8[o] | (u8[o + 1] << 8)];
        for (let j = 0; j < 16; j++) q[qo + j] = u8[o + 2 + j];
      }
      return { k: 'q4', r: r, c: c, q: q, s: s };
    }
    const ownSlice = (off, len) => (m._ownedRaw && off === 0 && u8.length === len) ? u8 : u8.slice(off, off + len);
    if (wt.dtype === 'I2_S' && c % 4 === 0) {
      const raw = ownSlice(wt.off, wt.nbytes);
      const sc = st ? toF32(m, st) : null;
      return { k: 't158', r: r, c: c, raw: raw, scale: sc && sc.length ? sc[0] : 1.0 };
    }
    if (wt.dtype === 'IQ2_XXS' && c % 256 === 0) return { k: 'iq2xxs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 66) };
    if (wt.dtype === 'IQ2_XS' && c % 256 === 0) return { k: 'iq2xs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 74) };
    if (wt.dtype === 'IQ2_S' && c % 256 === 0) return { k: 'iq2s', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 82) };
    if (wt.dtype === 'IQ3_XXS' && c % 256 === 0) return { k: 'iq3xxs', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 98) };
    if (wt.dtype === 'IQ3_S' && c % 256 === 0) return { k: 'iq3s', r: r, c: c, raw: ownSlice(wt.off, (r * c / 256) * 110) };
    if (wt.dtype === 'IQ4_NL' && c % 32 === 0) {
      const nb = r * c / 32;
      return { k: 'iq4nl', r: r, c: c, raw: ownSlice(wt.off, nb * 18) };
    }
    if (wt.dtype === 'IQ4_XS' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'iq4xs', r: r, c: c, raw: ownSlice(wt.off, nbK * 136) };
    }
    if (wt.dtype === 'Q2_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q2k', r: r, c: c, raw: ownSlice(wt.off, nbK * 84) };
    }
    if (wt.dtype === 'Q3_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q3k', r: r, c: c, raw: ownSlice(wt.off, nbK * 110) };
    }
    if (wt.dtype === 'Q5_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q5k', r: r, c: c, raw: ownSlice(wt.off, nbK * 176) };
    }
    if (wt.dtype === 'Q4_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q4k', r: r, c: c, raw: ownSlice(wt.off, nbK * 144) };
    }
    if (wt.dtype === 'Q6_K' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'q6k', r: r, c: c, raw: ownSlice(wt.off, nbK * 210) };
    }
    if (wt.dtype === 'PTQ1_0' && c % 128 === 0) {
      const nb128 = r * c / 128;
      return { k: 'ptq1', r: r, c: c, raw: ownSlice(wt.off, nb128 * 28) };
    }
    if (wt.dtype === 'Q2_0_g64' && c % 64 === 0) {
      const nb64 = r * c / 64;
      return { k: 'q2g64', r: r, c: c, raw: ownSlice(wt.off, nb64 * 18) };
    }
    if (wt.dtype === 'TQ1_0' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'tq1', r: r, c: c, raw: ownSlice(wt.off, nbK * 54) };
    }
    if (wt.dtype === 'TQ2_0' && c % 256 === 0) {
      const nbK = r * c / 256;
      return { k: 'tq2', r: r, c: c, raw: ownSlice(wt.off, nbK * 66) };
    }
    if (wt.dtype === 'MXFP4' && c % 32 === 0) {
      const nb = r * c / 32;
      return { k: 'mxfp4', r: r, c: c, raw: ownSlice(wt.off, nb * 17) };
    }
    const f = toF32(m, wt); if (!f) return null;
    return { k: 'f', r: r, c: c, w: f };
  };
  const _q4kSc = new Uint8Array(8), _q4kMn = new Uint8Array(8), _q3kSc = new Int8Array(16);
  let _xBlkSum = new Float64Array(1024);
  const _ensureBlkSum = (n) => { if (n > _xBlkSum.length) _xBlkSum = new Float64Array(n); return _xBlkSum; };
  let _hdmdBuf = new Float64Array(1024);
  const _ensureHdmd = (n) => { if (n > _hdmdBuf.length) _hdmdBuf = new Float64Array(n); return _hdmdBuf; };
  /* 正規化 Sylvester-Walsh-Hadamard 変換 O(N log B) ゼロアロケーション (PrismML PTQ1_0 / Ternary-Bonsai 用) */
  const _fwhtBlock = (buf, n, bs) => {
    const inv = 1 / Math.sqrt(bs);
    for (let base = 0; base < n; base += bs) {
      for (let h = 1; h < bs; h <<= 1) {
        const step = h << 1;
        for (let i = base; i < base + bs; i += step) {
          for (let j = i, jEnd = i + h; j < jEnd; j++) {
            const u = buf[j], v = buf[j + h];
            buf[j] = u + v; buf[j + h] = u - v;
          }
        }
      }
      for (let i = base, iEnd = base + bs; i < iEnd; i++) buf[i] *= inv;
    }
  };
  /* 単態 PTQ1_0 (2行タイル展開: 27B 巨大モデル用 1.41x 高速化) */
  const _mvPTQ1 = (raw, r, c, x, y) => {
    const T = f16tab(), lut = PTQ1_LUT, nb128 = c >> 7, rowB = nb128 * 28, r2 = r - 1;
    let i = 0, b0Base = 0;
    for (; i < r2; i += 2, b0Base += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = b0Base, bo1 = b0Base + rowB;
      for (let b = 0, xo = 0; b < nb128; b++, bo0 += 28, bo1 += 28, xo += 128) {
        let s0 = 0, s1 = 0;
        for (let m = 0; m < 16; m++) {
          const xm = xo + m, x0 = x[xm], x1 = x[xm + 16], x2 = x[xm + 32], x3 = x[xm + 48], x4 = x[xm + 64];
          const l0 = raw[bo0 + m] * 5, l1 = raw[bo1 + m] * 5;
          s0 += lut[l0] * x0 + lut[l0 + 1] * x1 + lut[l0 + 2] * x2 + lut[l0 + 3] * x3 + lut[l0 + 4] * x4;
          s1 += lut[l1] * x0 + lut[l1 + 1] * x1 + lut[l1 + 2] * x2 + lut[l1 + 3] * x3 + lut[l1 + 4] * x4;
        }
        const xo2 = xo + 80;
        for (let m = 0; m < 8; m++) {
          const xm = xo2 + m, x0 = x[xm], x1 = x[xm + 8], x2 = x[xm + 16], x3 = x[xm + 24], x4 = x[xm + 32];
          const l0 = raw[bo0 + 16 + m] * 5, l1 = raw[bo1 + 16 + m] * 5;
          s0 += lut[l0] * x0 + lut[l0 + 1] * x1 + lut[l0 + 2] * x2 + lut[l0 + 3] * x3 + lut[l0 + 4] * x4;
          s1 += lut[l1] * x0 + lut[l1 + 1] * x1 + lut[l1 + 2] * x2 + lut[l1 + 3] * x3 + lut[l1 + 4] * x4;
        }
        const xo3 = xo + 120;
        const z0 = x[xo3], z1 = x[xo3 + 1], z2 = x[xo3 + 2], z3 = x[xo3 + 3], z4 = x[xo3 + 4], z5 = x[xo3 + 5], z6 = x[xo3 + 6], z7 = x[xo3 + 7];
        const h00 = raw[bo0 + 24] * 5, h01 = raw[bo0 + 25] * 5, h10 = raw[bo1 + 24] * 5, h11 = raw[bo1 + 25] * 5;
        s0 += lut[h00] * z0 + lut[h01] * z1 + lut[h00 + 1] * z2 + lut[h01 + 1] * z3 + lut[h00 + 2] * z4 + lut[h01 + 2] * z5 + lut[h00 + 3] * z6 + lut[h01 + 3] * z7;
        s1 += lut[h10] * z0 + lut[h11] * z1 + lut[h10 + 1] * z2 + lut[h11 + 1] * z3 + lut[h10 + 2] * z4 + lut[h11 + 2] * z5 + lut[h10 + 3] * z6 + lut[h11 + 3] * z7;
        a0 += s0 * T[raw[bo0 + 26] | (raw[bo0 + 27] << 8)];
        a1 += s1 * T[raw[bo1 + 26] | (raw[bo1 + 27] << 8)];
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, b0Base += rowB) {
      let acc = 0, bo = b0Base;
      for (let b = 0, xo = 0; b < nb128; b++, bo += 28, xo += 128) {
        const d = T[raw[bo + 26] | (raw[bo + 27] << 8)];
        let s = 0;
        for (let m = 0; m < 16; m++) {
          const b5 = raw[bo + m] * 5, xm = xo + m;
          s += lut[b5] * x[xm] + lut[b5 + 1] * x[xm + 16] + lut[b5 + 2] * x[xm + 32] + lut[b5 + 3] * x[xm + 48] + lut[b5 + 4] * x[xm + 64];
        }
        const x2 = xo + 80;
        for (let m = 0; m < 8; m++) {
          const b5 = raw[bo + 16 + m] * 5, xm = x2 + m;
          s += lut[b5] * x[xm] + lut[b5 + 1] * x[xm + 8] + lut[b5 + 2] * x[xm + 16] + lut[b5 + 3] * x[xm + 24] + lut[b5 + 4] * x[xm + 32];
        }
        const h0 = raw[bo + 24] * 5, h1 = raw[bo + 25] * 5, x3 = xo + 120;
        s += lut[h0] * x[x3] + lut[h1] * x[x3 + 1] + lut[h0 + 1] * x[x3 + 2] + lut[h1 + 1] * x[x3 + 3]
          + lut[h0 + 2] * x[x3 + 4] + lut[h1 + 2] * x[x3 + 5] + lut[h0 + 3] * x[x3 + 6] + lut[h1 + 3] * x[x3 + 7];
        acc += s * d;
      }
      y[i] = acc;
    }
  };
  /* 単態 Q8_0 (4行タイル×4要素展開: 大規模 Q8_0 モデル 2.85x 高速化) */
  const _mvQ8 = (q, s, r, c, x, y) => {
    const nb = c >> 5, r4 = r - 3, c2 = c * 2, c3 = c * 3, c4 = c * 4, nb2 = nb * 2, nb3 = nb * 3, nb4 = nb * 4;
    let i = 0, qo0 = 0, so0 = 0;
    for (; i < r4; i += 4, qo0 += c4, so0 += nb4) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let p0 = qo0, p1 = qo0 + c, p2 = qo0 + c2, p3 = qo0 + c3;
      let sp0 = so0, sp1 = so0 + nb, sp2 = so0 + nb2, sp3 = so0 + nb3;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, p0 += 32, p1 += 32, p2 += 32, p3 += 32, sp0++, sp1++, sp2++, sp3++) {
        let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        for (let j = 0; j < 32; j += 4) {
          const x0 = x[xo + j], x1 = x[xo + j + 1], x2 = x[xo + j + 2], x3 = x[xo + j + 3];
          d0 += q[p0 + j] * x0 + q[p0 + j + 1] * x1 + q[p0 + j + 2] * x2 + q[p0 + j + 3] * x3;
          d1 += q[p1 + j] * x0 + q[p1 + j + 1] * x1 + q[p1 + j + 2] * x2 + q[p1 + j + 3] * x3;
          d2 += q[p2 + j] * x0 + q[p2 + j + 1] * x1 + q[p2 + j + 2] * x2 + q[p2 + j + 3] * x3;
          d3 += q[p3 + j] * x0 + q[p3 + j + 1] * x1 + q[p3 + j + 2] * x2 + q[p3 + j + 3] * x3;
        }
        a0 += d0 * s[sp0]; a1 += d1 * s[sp1]; a2 += d2 * s[sp2]; a3 += d3 * s[sp3];
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, qo0 += c, so0 += nb) {
      let a0 = 0;
      for (let b = 0, xo = 0, p0 = qo0, sp0 = so0; b < nb; b++, xo += 32, p0 += 32, sp0++) {
        let d0 = 0;
        for (let j = 0; j < 32; j += 4) d0 += q[p0 + j] * x[xo + j] + q[p0 + j + 1] * x[xo + j + 1] + q[p0 + j + 2] * x[xo + j + 2] + q[p0 + j + 3] * x[xo + j + 3];
        a0 += d0 * s[sp0];
      }
      y[i] = a0;
    }
  };
  /* 単態(monomorphic) FP32 行列ベクトル積: 4行タイル×4要素展開で x ロード 1/4 化 & FMA パイプライン飽和 (ビット完全一致) */
  const _mvF32 = (w, r, c, x, y) => {
    const r4 = r - 3, c4 = c - 3, c2 = c * 2, c3 = c * 3, cstep = c * 4;
    let i = 0, o0 = 0;
    for (; i < r4; i += 4, o0 += cstep) {
      const o1 = o0 + c, o2 = o0 + c2, o3 = o0 + c3;
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0, j = 0;
      for (; j < c4; j += 4) {
        const x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        a0 += w[o0 + j] * x0 + w[o0 + j + 1] * x1 + w[o0 + j + 2] * x2 + w[o0 + j + 3] * x3;
        a1 += w[o1 + j] * x0 + w[o1 + j + 1] * x1 + w[o1 + j + 2] * x2 + w[o1 + j + 3] * x3;
        a2 += w[o2 + j] * x0 + w[o2 + j + 1] * x1 + w[o2 + j + 2] * x2 + w[o2 + j + 3] * x3;
        a3 += w[o3 + j] * x0 + w[o3 + j + 1] * x1 + w[o3 + j + 2] * x2 + w[o3 + j + 3] * x3;
      }
      for (; j < c; j++) {
        const x0 = x[j];
        a0 += w[o0 + j] * x0; a1 += w[o1 + j] * x0; a2 += w[o2 + j] * x0; a3 += w[o3 + j] * x0;
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, o0 += c) {
      let a0 = 0, j = 0;
      for (; j < c4; j += 4) a0 += w[o0 + j] * x[j] + w[o0 + j + 1] * x[j + 1] + w[o0 + j + 2] * x[j + 2] + w[o0 + j + 3] * x[j + 3];
      for (; j < c; j++) a0 += w[o0 + j] * x[j];
      y[i] = a0;
    }
  };
  /* 単態 Q4_0 (4行タイル展開: x ロード 1/4 化 & ブロック和共有、1.60x 高速化・ビット互換) */
  const _mvQ4 = (q, s, r, c, x, y) => {
    const nb = c >> 5, rb = nb * 16, r4 = r - 3, rb2 = rb * 2, rb3 = rb * 3, rb4 = rb * 4, nb2 = nb * 2, nb3 = nb * 3, nb4 = nb * 4;
    const x8 = _ensureBlkSum(nb);
    for (let b = 0, xo = 0; b < nb; b++, xo += 32) {
      let sum = 0;
      for (let j = 0; j < 32; j += 4) sum += x[xo + j] + x[xo + j + 1] + x[xo + j + 2] + x[xo + j + 3];
      x8[b] = 8 * sum;
    }
    let i = 0, qo0 = 0, so0 = 0;
    for (; i < r4; i += 4, qo0 += rb4, so0 += nb4) {
      let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
      let p0 = qo0, p1 = qo0 + rb, p2 = qo0 + rb2, p3 = qo0 + rb3;
      let sp0 = so0, sp1 = so0 + nb, sp2 = so0 + nb2, sp3 = so0 + nb3;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, p0 += 16, p1 += 16, p2 += 16, p3 += 16, sp0++, sp1++, sp2++, sp3++) {
        let d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        const xb = x8[b];
        for (let j = 0; j < 16; j += 2) {
          const xl0 = x[xo + j], xh0 = x[xo + 16 + j], xl1 = x[xo + j + 1], xh1 = x[xo + 17 + j];
          const u0 = q[p0 + j], u1 = q[p0 + j + 1]; d0 += (u0 & 15) * xl0 + (u0 >> 4) * xh0 + (u1 & 15) * xl1 + (u1 >> 4) * xh1;
          const v0 = q[p1 + j], v1 = q[p1 + j + 1]; d1 += (v0 & 15) * xl0 + (v0 >> 4) * xh0 + (v1 & 15) * xl1 + (v1 >> 4) * xh1;
          const w0 = q[p2 + j], w1 = q[p2 + j + 1]; d2 += (w0 & 15) * xl0 + (w0 >> 4) * xh0 + (w1 & 15) * xl1 + (w1 >> 4) * xh1;
          const z0 = q[p3 + j], z1 = q[p3 + j + 1]; d3 += (z0 & 15) * xl0 + (z0 >> 4) * xh0 + (z1 & 15) * xl1 + (z1 >> 4) * xh1;
        }
        a0 += (d0 - xb) * s[sp0]; a1 += (d1 - xb) * s[sp1]; a2 += (d2 - xb) * s[sp2]; a3 += (d3 - xb) * s[sp3];
      }
      y[i] = a0; y[i + 1] = a1; y[i + 2] = a2; y[i + 3] = a3;
    }
    for (; i < r; i++, qo0 += rb, so0 += nb) {
      let a0 = 0;
      for (let b = 0, xo = 0, p0 = qo0, sp0 = so0; b < nb; b++, xo += 32, p0 += 16, sp0++) {
        let d0 = 0;
        for (let j = 0; j < 16; j += 2) {
          const u0 = q[p0 + j], u1 = q[p0 + j + 1];
          d0 += (u0 & 15) * x[xo + j] + (u0 >> 4) * x[xo + 16 + j] + (u1 & 15) * x[xo + j + 1] + (u1 >> 4) * x[xo + 17 + j];
        }
        a0 += (d0 - x8[b]) * s[sp0];
      }
      y[i] = a0;
    }
  };
  const _q4kSc1 = new Uint8Array(8), _q4kMn1 = new Uint8Array(8);
  const _mvQ4K = (raw, r, c, x, y) => {
    const T = f16tab(), nbK = c >> 8, rowB = nbK * 144, nSub = c >> 5, xs = _ensureBlkSum(nSub);
    for (let sb = 0, xo = 0; sb < nSub; sb++, xo += 32) {
      let sum = 0;
      for (let l = 0; l < 32; l += 4) sum += x[xo + l] + x[xo + l + 1] + x[xo + l + 2] + x[xo + l + 3];
      xs[sb] = sum;
    }
    const sc0 = _q4kSc, mn0 = _q4kMn, sc1 = _q4kSc1, mn1 = _q4kMn1;
    let i = 0, bBase = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, bBase += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = bBase, bo1 = bBase + rowB;
      for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo0 += 144, bo1 += 144, sb += 8) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)], dm0 = T[raw[bo0 + 2] | (raw[bo0 + 3] << 8)], so0 = bo0 + 4;
        const d1 = T[raw[bo1] | (raw[bo1 + 1] << 8)], dm1 = T[raw[bo1 + 2] | (raw[bo1 + 3] << 8)], so1 = bo1 + 4;
        for (let j = 0; j < 4; j++) {
          sc0[j] = raw[so0 + j] & 63; mn0[j] = raw[so0 + j + 4] & 63;
          sc1[j] = raw[so1 + j] & 63; mn1[j] = raw[so1 + j + 4] & 63;
        }
        for (let j = 4; j < 8; j++) {
          sc0[j] = (raw[so0 + j + 4] & 15) | ((raw[so0 + j - 4] >> 6) << 4); mn0[j] = (raw[so0 + j + 4] >> 4) | ((raw[so0 + j] >> 6) << 4);
          sc1[j] = (raw[so1 + j + 4] & 15) | ((raw[so1 + j - 4] >> 6) << 4); mn1[j] = (raw[so1 + j + 4] >> 4) | ((raw[so1 + j] >> 6) << 4);
        }
        for (let g = 0; g < 4; g++) {
          const g2 = g * 2, qo0 = bo0 + 16 + g * 32, qo1 = bo1 + 16 + g * 32, x0 = xo + g * 64;
          let s01 = 0, s02 = 0, s11 = 0, s12 = 0;
          for (let l = 0; l < 32; l += 2) {
            const xl0 = x[x0 + l], xl1 = x[x0 + l + 1], xh0 = x[x0 + 32 + l], xh1 = x[x0 + 33 + l];
            const u0 = raw[qo0 + l], u1 = raw[qo0 + l + 1], v0 = raw[qo1 + l], v1 = raw[qo1 + l + 1];
            s01 += (u0 & 15) * xl0 + (u1 & 15) * xl1; s02 += (u0 >> 4) * xh0 + (u1 >> 4) * xh1;
            s11 += (v0 & 15) * xl0 + (v1 & 15) * xl1; s12 += (v0 >> 4) * xh0 + (v1 >> 4) * xh1;
          }
          const xsa = xs[sb + g2], xsb = xs[sb + g2 + 1];
          a0 += (d0 * sc0[g2]) * s01 - (dm0 * mn0[g2]) * xsa + (d0 * sc0[g2 + 1]) * s02 - (dm0 * mn0[g2 + 1]) * xsb;
          a1 += (d1 * sc1[g2]) * s11 - (dm1 * mn1[g2]) * xsa + (d1 * sc1[g2 + 1]) * s12 - (dm1 * mn1[g2 + 1]) * xsb;
        }
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, bBase += rowB) {
      let acc = 0, bo = bBase;
      for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo += 144, sb += 8) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dm = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4;
        for (let j = 0; j < 4; j++) { sc0[j] = raw[so + j] & 63; mn0[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc0[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn0[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const g2 = g * 2, qo = bo + 16 + g * 32, x0 = xo + g * 64;
          let s1 = 0, s2 = 0;
          for (let l = 0; l < 32; l += 4) {
            const v0 = raw[qo + l], v1 = raw[qo + l + 1], v2 = raw[qo + l + 2], v3 = raw[qo + l + 3];
            s1 += (v0 & 15) * x[x0 + l] + (v1 & 15) * x[x0 + l + 1] + (v2 & 15) * x[x0 + l + 2] + (v3 & 15) * x[x0 + l + 3];
            s2 += (v0 >> 4) * x[x0 + 32 + l] + (v1 >> 4) * x[x0 + 33 + l] + (v2 >> 4) * x[x0 + 34 + l] + (v3 >> 4) * x[x0 + 35 + l];
          }
          acc += (d * sc0[g2]) * s1 - (dm * mn0[g2]) * xs[sb + g2] + (d * sc0[g2 + 1]) * s2 - (dm * mn0[g2 + 1]) * xs[sb + g2 + 1];
        }
      }
      y[i] = acc;
    }
  };
  const _mvQ6K = (raw, r, c, x, y) => {
    const T = f16tab(), nbK = c >> 8, rowB = nbK * 210;
    let i = 0, bBase = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, bBase += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = bBase, bo1 = bBase + rowB;
      for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo0 += 210, bo1 += 210) {
        const d0 = T[raw[bo0 + 208] | (raw[bo0 + 209] << 8)], d1 = T[raw[bo1 + 208] | (raw[bo1 + 209] << 8)];
        let bAcc0 = 0, bAcc1 = 0;
        for (let half = 0; half < 2; half++) {
          const ql0 = bo0 + half * 64, qh0 = bo0 + 128 + half * 32, sc0 = bo0 + 192 + half * 8;
          const ql1 = bo1 + half * 64, qh1 = bo1 + 128 + half * 32, sc1 = bo1 + 192 + half * 8;
          const xh = xo + half * 128;
          for (let is = 0; is < 2; is++) {
            let s00 = raw[sc0 + is], s02 = raw[sc0 + is + 2], s04 = raw[sc0 + is + 4], s06 = raw[sc0 + is + 6];
            if (s00 > 127) s00 -= 256; if (s02 > 127) s02 -= 256; if (s04 > 127) s04 -= 256; if (s06 > 127) s06 -= 256;
            let s10 = raw[sc1 + is], s12 = raw[sc1 + is + 2], s14 = raw[sc1 + is + 4], s16 = raw[sc1 + is + 6];
            if (s10 > 127) s10 -= 256; if (s12 > 127) s12 -= 256; if (s14 > 127) s14 -= 256; if (s16 > 127) s16 -= 256;
            let p00 = 0, p02 = 0, p04 = 0, p06 = 0, p10 = 0, p12 = 0, p14 = 0, p16 = 0;
            const lStart = is << 4, lEnd = lStart + 16;
            for (let l = lStart; l < lEnd; l++) {
              const x0 = x[xh + l], x1 = x[xh + l + 32], x2 = x[xh + l + 64], x3 = x[xh + l + 96];
              const qv0 = raw[qh0 + l], lo0a = raw[ql0 + l], lo0b = raw[ql0 + l + 32];
              p00 += (((lo0a & 15) | ((qv0 & 3) << 4)) - 32) * x0;
              p02 += (((lo0b & 15) | (((qv0 >> 2) & 3) << 4)) - 32) * x1;
              p04 += (((lo0a >> 4) | (((qv0 >> 4) & 3) << 4)) - 32) * x2;
              p06 += (((lo0b >> 4) | (((qv0 >> 6) & 3) << 4)) - 32) * x3;
              const qv1 = raw[qh1 + l], lo1a = raw[ql1 + l], lo1b = raw[ql1 + l + 32];
              p10 += (((lo1a & 15) | ((qv1 & 3) << 4)) - 32) * x0;
              p12 += (((lo1b & 15) | (((qv1 >> 2) & 3) << 4)) - 32) * x1;
              p14 += (((lo1a >> 4) | (((qv1 >> 4) & 3) << 4)) - 32) * x2;
              p16 += (((lo1b >> 4) | (((qv1 >> 6) & 3) << 4)) - 32) * x3;
            }
            bAcc0 += s00 * p00 + s02 * p02 + s04 * p04 + s06 * p06;
            bAcc1 += s10 * p10 + s12 * p12 + s14 * p14 + s16 * p16;
          }
        }
        a0 += d0 * bAcc0; a1 += d1 * bAcc1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, bBase += rowB) {
      let acc = 0, bo = bBase;
      for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 210) {
        const d = T[raw[bo + 208] | (raw[bo + 209] << 8)];
        let bAcc = 0;
        for (let half = 0; half < 2; half++) {
          const ql = bo + half * 64, qh = bo + 128 + half * 32, sc = bo + 192 + half * 8, xh = xo + half * 128;
          for (let is = 0; is < 2; is++) {
            let s0 = raw[sc + is], s2 = raw[sc + is + 2], s4 = raw[sc + is + 4], s6 = raw[sc + is + 6];
            if (s0 > 127) s0 -= 256; if (s2 > 127) s2 -= 256; if (s4 > 127) s4 -= 256; if (s6 > 127) s6 -= 256;
            let p0 = 0, p2 = 0, p4 = 0, p6 = 0;
            const lStart = is << 4, lEnd = lStart + 16;
            for (let l = lStart; l < lEnd; l++) {
              const qv = raw[qh + l], loa = raw[ql + l], lob = raw[ql + l + 32];
              p0 += (((loa & 15) | ((qv & 3) << 4)) - 32) * x[xh + l];
              p2 += (((lob & 15) | (((qv >> 2) & 3) << 4)) - 32) * x[xh + l + 32];
              p4 += (((loa >> 4) | (((qv >> 4) & 3) << 4)) - 32) * x[xh + l + 64];
              p6 += (((lob >> 4) | (((qv >> 6) & 3) << 4)) - 32) * x[xh + l + 96];
            }
            bAcc += s0 * p0 + s2 * p2 + s4 * p4 + s6 * p6;
          }
        }
        acc += d * bAcc;
      }
      y[i] = acc;
    }
  };
  /* 単相 2行タイリング MXFP4 行列積 (x を 2 行で共有再利用し CPU キャッシュ効率を 2 倍化) */
  const _mvMXFP4 = (raw, r, c, x, y) => {
    const nb = c >> 5, rBytes = nb * 17, lut = KVALUES_MXFP4;
    let i = 0;
    for (; i + 1 < r; i += 2) {
      let a0 = 0, a1 = 0, b0 = i * rBytes, b1 = b0 + rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, b0 += 17, b1 += 17) {
        const d0 = E8M0_HALF[raw[b0]], d1 = E8M0_HALF[raw[b1]];
        let s0 = 0, s1 = 0;
        for (let j = 0; j < 16; j++) {
          const xl = x[xo + j], xh = x[xo + 16 + j];
          const v0 = raw[b0 + 1 + j], v1 = raw[b1 + 1 + j];
          s0 += lut[v0 & 15] * xl + lut[v0 >> 4] * xh;
          s1 += lut[v1 & 15] * xl + lut[v1 >> 4] * xh;
        }
        a0 += d0 * s0; a1 += d1 * s1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    if (i < r) {
      let a0 = 0, b0 = i * rBytes;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, b0 += 17) {
        const d0 = E8M0_HALF[raw[b0]];
        let s0 = 0;
        for (let j = 0; j < 16; j++) { const v0 = raw[b0 + 1 + j]; s0 += lut[v0 & 15] * x[xo + j] + lut[v0 >> 4] * x[xo + 16 + j]; }
        a0 += d0 * s0;
      }
      y[i] = a0;
    }
  };
  const _mvQ2G64 = (raw, r, c, x, y) => {
    const T = f16tab(), nb64 = c >> 6, rowB = nb64 * 18;
    let i = 0, base = 0;
    const r2 = r - 1;
    for (; i < r2; i += 2, base += rowB * 2) {
      let a0 = 0, a1 = 0, bo0 = base, bo1 = base + rowB;
      for (let b = 0, xo = 0; b < nb64; b++, xo += 64, bo0 += 18, bo1 += 18) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)], d1 = T[raw[bo1] | (raw[bo1 + 1] << 8)];
        let s0 = 0, s1 = 0;
        for (let j = 0, jo = xo; j < 16; j++, jo += 4) {
          const x0 = x[jo], x1 = x[jo + 1], x2 = x[jo + 2], x3 = x[jo + 3];
          const u = raw[bo0 + 2 + j], v = raw[bo1 + 2 + j];
          s0 += ((u & 3) - 1) * x0 + (((u >> 2) & 3) - 1) * x1 + (((u >> 4) & 3) - 1) * x2 + (((u >> 6) & 3) - 1) * x3;
          s1 += ((v & 3) - 1) * x0 + (((v >> 2) & 3) - 1) * x1 + (((v >> 4) & 3) - 1) * x2 + (((v >> 6) & 3) - 1) * x3;
        }
        a0 += d0 * s0; a1 += d1 * s1;
      }
      y[i] = a0; y[i + 1] = a1;
    }
    for (; i < r; i++, base += rowB) {
      let a0 = 0, bo0 = base;
      for (let b = 0, xo = 0; b < nb64; b++, xo += 64, bo0 += 18) {
        const d0 = T[raw[bo0] | (raw[bo0 + 1] << 8)];
        let s0 = 0;
        for (let j = 0, jo = xo; j < 16; j++, jo += 4) {
          const u = raw[bo0 + 2 + j];
          s0 += ((u & 3) - 1) * x[jo] + (((u >> 2) & 3) - 1) * x[jo + 1] + (((u >> 4) & 3) - 1) * x[jo + 2] + (((u >> 6) & 3) - 1) * x[jo + 3];
        }
        a0 += d0 * s0;
      }
      y[i] = a0;
    }
  };
  const _prepHdmd = (W, x) => {
    const c = W.c, hm = W.hdmd, hb = _ensureHdmd(c), sg = hm.signs, gp = hm.gdnPerm;
    if (gp) {
      const ghd = gp.hd, gnk = gp.nk, grep = gp.rep;
      for (let r2 = 0; r2 < grep; r2++) {
        for (let k2 = 0; k2 < gnk; k2++) {
          const sOff = (r2 * gnk + k2) * ghd, dOff = (k2 * grep + r2) * ghd;
          if (sg) for (let d2 = 0; d2 < ghd; d2++) hb[dOff + d2] = x[sOff + d2] * sg[dOff + d2];
          else for (let d2 = 0; d2 < ghd; d2++) hb[dOff + d2] = x[sOff + d2];
        }
      }
    } else if (sg) {
      for (let j = 0; j < c; j++) hb[j] = x[j] * sg[j];
    } else {
      for (let j = 0; j < c; j++) hb[j] = x[j];
    }
    _fwhtBlock(hb, c, hm.bs);
    return hb;
  };
  /* ---- ゼロ依存ランタイム生成 WebAssembly SIMD128 (v128 128bit ベクトル演算) 行列積カーネル ---- */
  const _simd = (() => {
    try {
      if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') return null;
      const uleb = (v) => { const o = []; do { let b = v & 127; v >>>= 7; if (v) b |= 128; o.push(b); } while (v); return o; };
      const sleb = (v) => { const o = []; let more = true; while (more) { let b = v & 127; v >>= 7; if ((v === 0 && !(b & 64)) || (v === -1 && (b & 64))) more = false; else b |= 128; o.push(b); } return o; };
      const sec = (id, body) => [id, ...uleb(body.length), ...body];
      const vec = (items) => [...uleb(items.length), ...items.flat()];
      const str = (s) => [...uleb(s.length), ...Array.from(s, (c) => c.charCodeAt(0))];
      const simd = (sub, ...a) => [0xfd, ...uleb(sub), ...a.flat()];
      const lget = (i) => [0x20, ...uleb(i)], lset = (i) => [0x21, ...uleb(i)], ltee = (i) => [0x22, ...uleb(i)];
      const i32c = (v) => [0x41, ...sleb(v)];
      const vload = (align, off) => simd(0, ...uleb(align), ...uleb(off));
      const v128Const = (arr16) => [0xfd, 12, ...arr16];
      const v128Zero = () => v128Const([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
      const f32x4Add = () => simd(228), f32x4Sub = () => simd(229), f32x4Mul = () => simd(230), f32x4Splat = () => simd(19), f32x4Ext = (k) => simd(31, k);
      const i16x8ExtLo = () => simd(135), i16x8ExtHi = () => simd(136), i16x8ExtLoU = () => simd(137), i16x8ExtHiU = () => simd(138);
      const i32x4ExtLo = () => simd(167), i32x4ExtHi = () => simd(168), i32x4ExtLoU = () => simd(169), i32x4ExtHiU = () => simd(170);
      const f32x4CvtI32 = () => simd(250), f32x4CvtU32 = () => simd(251), i8x16Splat = () => simd(15), i8x16Sub = () => simd(113), u8x16ShrU = () => simd(109), v128And = () => simd(78), i8x16Swiz = () => simd(14);
      const loadU8 = (ptr, off) => [...lget(ptr), 0x2d, 0, ...uleb(off)], loadU16 = (ptr, off) => [...lget(ptr), 0x2f, 0, ...uleb(off)];
      const hsum4 = (L) => [...lget(L), ...f32x4Ext(0), ...lget(L), ...f32x4Ext(1), 0x92, ...lget(L), ...f32x4Ext(2), 0x92, ...lget(L), ...f32x4Ext(3), 0x92];
      const dot16i8 = (Q, XP, xOff, BLK, T16) => [
        ...lget(Q), ...i16x8ExtLo(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 16), ...f32x4Mul(), ...f32x4Add(),
        ...lget(Q), ...i16x8ExtHi(), ...ltee(T16),
        ...i32x4ExtLo(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 32), ...f32x4Mul(), ...f32x4Add(),
        ...lget(T16), ...i32x4ExtHi(), ...f32x4CvtI32(), ...lget(XP), ...vload(2, xOff + 48), ...f32x4Mul(), ...f32x4Add(),
        ...lset(BLK)
      ];
      /* Func 0: mv_f32(wPtr=0, xPtr=1, yPtr=2, r=3, c=4) — 2-row tiled f32x4 */
      const bodyF32 = [
        ...vec([[6, 0x7f], [3, 0x7b]]),
        ...lget(4), ...i32c(2), 0x74, ...lset(10), ...i32c(0), ...lset(5),
        0x02, 0x40, 0x03, 0x40,
          ...lget(5), ...i32c(1), 0x6a, ...lget(3), 0x48, 0x45, 0x0d, 1,
          ...lget(0), ...lget(5), ...lget(10), 0x6c, 0x6a, ...ltee(7), ...lget(10), 0x6a, ...lset(8),
          ...lget(1), ...lset(9), ...v128Zero(), ...lset(11), ...v128Zero(), ...lset(12), ...i32c(0), ...lset(6),
          0x02, 0x40, 0x03, 0x40,
            ...lget(6), ...lget(10), 0x49, 0x45, 0x0d, 1,
            ...lget(9), ...vload(2, 0), ...ltee(13), ...lget(7), ...vload(2, 0), ...f32x4Mul(), ...lget(11), ...f32x4Add(), ...lset(11),
            ...lget(13), ...lget(8), ...vload(2, 0), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(7), ...i32c(16), 0x6a, ...lset(7), ...lget(8), ...i32c(16), 0x6a, ...lset(8),
            ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(6), ...i32c(16), 0x6a, ...lset(6), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(2), ...lget(5), ...i32c(2), 0x74, 0x6a, ...hsum4(11), 0x38, 2, 0,
          ...lget(2), ...lget(5), ...i32c(1), 0x6a, ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(5), ...i32c(2), 0x6a, ...lset(5), 0x0c, 0,
        0x0b, 0x0b,
        ...lget(5), ...lget(3), 0x48, 0x04, 0x40,
          ...lget(0), ...lget(5), ...lget(10), 0x6c, 0x6a, ...lset(7),
          ...lget(1), ...lset(9), ...v128Zero(), ...lset(11), ...i32c(0), ...lset(6),
          0x02, 0x40, 0x03, 0x40,
            ...lget(6), ...lget(10), 0x49, 0x45, 0x0d, 1,
            ...lget(9), ...vload(2, 0), ...lget(7), ...vload(2, 0), ...f32x4Mul(), ...lget(11), ...f32x4Add(), ...lset(11),
            ...lget(7), ...i32c(16), 0x6a, ...lset(7), ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(6), ...i32c(16), 0x6a, ...lset(6), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(2), ...lget(5), ...i32c(2), 0x74, 0x6a, ...hsum4(11), 0x38, 2, 0,
        0x0b, 0x0b
      ];
      /* Func 1: mv_q8(qPtr=0, sPtr=1, xPtr=2, yPtr=3, r=4, c=5) */
      const bodyQ8 = [
        ...vec([[6, 0x7f], [4, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8), ...lget(0), ...lset(9), ...lget(1), ...lset(10), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 0), ...lset(14), ...dot16i8(14, 11, 0, 13, 15),
            ...lget(9), ...vload(0, 16), ...lset(14), ...dot16i8(14, 11, 64, 13, 15),
            ...lget(13), ...lget(10), 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(32), 0x6a, ...lset(9), ...lget(10), ...i32c(4), 0x6a, ...lset(10),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 2: mv_q4(qPtr=0, sPtr=1, xPtr=2, yPtr=3, r=4, c=5) */
      const bodyQ4 = [
        ...vec([[6, 0x7f], [7, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8),
        ...i32c(15), ...i8x16Splat(), ...lset(16), ...i32c(8), ...i8x16Splat(), ...lset(17),
        ...lget(0), ...lset(9), ...lget(1), ...lset(10), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 0), ...ltee(14), ...lget(16), ...v128And(), ...lget(17), ...i8x16Sub(), ...lset(18),
            ...dot16i8(18, 11, 0, 13, 15),
            ...lget(14), ...i32c(4), ...u8x16ShrU(), ...lget(17), ...i8x16Sub(), ...lset(18),
            ...dot16i8(18, 11, 64, 13, 15),
            ...lget(13), ...lget(10), 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(16), 0x6a, ...lset(9), ...lget(10), ...i32c(4), 0x6a, ...lset(10),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 3: mv_mxfp4(rawPtr=0, e8m0Ptr=1, xPtr=2, yPtr=3, r=4, c=5) — hardware i8x16.swizzle LUT decode! */
      const kmxBytes = [0, 1, 2, 3, 4, 6, 8, 12, 0, 255, 254, 253, 252, 250, 248, 244];
      const bodyMXFP4 = [
        ...vec([[6, 0x7f], [7, 0x7b]]),
        ...lget(5), ...i32c(5), 0x76, ...lset(8),
        ...i32c(15), ...i8x16Splat(), ...lset(16),
        ...v128Const(kmxBytes), ...lset(17),
        ...lget(0), ...lset(9), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(12), ...lget(2), ...lset(11), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...v128Zero(), ...lset(13),
            ...lget(9), ...vload(0, 1), ...ltee(14),
            ...lget(17), ...lget(14), ...lget(16), ...v128And(), ...i8x16Swiz(), ...lset(18),
            ...dot16i8(18, 11, 0, 13, 15),
            ...lget(17), ...lget(14), ...i32c(4), ...u8x16ShrU(), ...i8x16Swiz(), ...lset(18),
            ...dot16i8(18, 11, 64, 13, 15),
            /* scale = e8m0Ptr[raw[bp] * 4] */
            ...lget(13), ...lget(1), ...lget(9), 0x2d, 0, 0, ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...f32x4Splat(), ...f32x4Mul(), ...lget(12), ...f32x4Add(), ...lset(12),
            ...lget(9), ...i32c(17), 0x6a, ...lset(9),
            ...lget(11), ...i32c(128), 0x6a, ...lset(11), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(12), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      /* Func 4: mv_q4k(rawPtr=0, f16Ptr=1, xPtr=2, yPtr=3, r=4, c=5) — Q4_K 256-elem super-block SIMD128 */
      const dot16u8 = (Q, XP, xOff, BLK, SX, T16, XV) => [
        ...lget(Q), ...i16x8ExtLoU(), ...ltee(T16),
        ...i32x4ExtLoU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff), ...ltee(XV), ...f32x4Mul(), ...lget(BLK), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(T16), ...i32x4ExtHiU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 16), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(Q), ...i16x8ExtHiU(), ...ltee(T16),
        ...i32x4ExtLoU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 32), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lget(T16), ...i32x4ExtHiU(), ...f32x4CvtU32(), ...lget(XP), ...vload(2, xOff + 48), ...ltee(XV), ...f32x4Mul(), ...f32x4Add(),
        ...lget(SX), ...lget(XV), ...f32x4Add(), ...lset(SX),
        ...lset(BLK)
      ];
      const emitQ4kG = (g) => {
        const s1Idx = g * 2, s2Idx = g * 2 + 1;
        const getSc = (j) => j < 4 ? [...loadU8(9, 4 + j), ...i32c(63), 0x71] : [...loadU8(9, 4 + j + 4), ...i32c(15), 0x71, ...loadU8(9, 4 + j - 4), ...i32c(6), 0x76, ...i32c(4), 0x74, 0x72];
        const getMn = (j) => j < 4 ? [...loadU8(9, 4 + j + 4), ...i32c(63), 0x71] : [...loadU8(9, 4 + j + 4), ...i32c(4), 0x76, ...loadU8(9, 4 + j), ...i32c(6), 0x76, ...i32c(4), 0x74, 0x72];
        const qOff = 16 + g * 32, xBase = g * 256;
        return [
          ...v128Zero(), ...lset(21), ...v128Zero(), ...lset(22), ...v128Zero(), ...lset(23), ...v128Zero(), ...lset(24),
          ...lget(9), ...vload(0, qOff), ...ltee(15), ...lget(20), ...v128And(), ...lset(17),
          ...dot16u8(17, 10, xBase, 21, 23, 18, 19),
          ...lget(15), ...i32c(4), ...u8x16ShrU(), ...lset(17),
          ...dot16u8(17, 10, xBase + 128, 22, 24, 18, 19),
          ...lget(9), ...vload(0, qOff + 16), ...ltee(16), ...lget(20), ...v128And(), ...lset(17),
          ...dot16u8(17, 10, xBase + 64, 21, 23, 18, 19),
          ...lget(16), ...i32c(4), ...u8x16ShrU(), ...lset(17),
          ...dot16u8(17, 10, xBase + 192, 22, 24, 18, 19),
          ...lget(14),
          ...lget(21), ...lget(12), ...getSc(s1Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Add(),
          ...lget(23), ...lget(13), ...getMn(s1Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Sub(),
          ...lget(22), ...lget(12), ...getSc(s2Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Add(),
          ...lget(24), ...lget(13), ...getMn(s2Idx), 0xb3, 0x94, ...f32x4Splat(), ...f32x4Mul(), ...f32x4Sub(),
          ...lset(14)
        ];
      };
      const bodyQ4K = [
        ...vec([[6, 0x7f], [2, 0x7d], [11, 0x7b]]),
        ...lget(5), ...i32c(8), 0x76, ...lset(8), ...i32c(15), ...i8x16Splat(), ...lset(20), ...lget(0), ...lset(9), ...i32c(0), ...lset(6),
        0x02, 0x40, 0x03, 0x40,
          ...lget(6), ...lget(4), 0x48, 0x45, 0x0d, 1,
          ...v128Zero(), ...lset(14), ...lget(2), ...lset(10), ...i32c(0), ...lset(7),
          0x02, 0x40, 0x03, 0x40,
            ...lget(7), ...lget(8), 0x48, 0x45, 0x0d, 1,
            ...lget(1), ...loadU16(9, 0), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...lset(12),
            ...lget(1), ...loadU16(9, 2), ...i32c(2), 0x74, 0x6a, 0x2a, 2, 0, ...lset(13),
            ...emitQ4kG(0), ...emitQ4kG(1), ...emitQ4kG(2), ...emitQ4kG(3),
            ...lget(9), ...i32c(144), 0x6a, ...lset(9), ...lget(10), ...i32c(1024), 0x6a, ...lset(10), ...lget(7), ...i32c(1), 0x6a, ...lset(7), 0x0c, 0,
          0x0b, 0x0b,
          ...lget(3), ...lget(6), ...i32c(2), 0x74, 0x6a, ...hsum4(14), 0x38, 2, 0,
          ...lget(6), ...i32c(1), 0x6a, ...lset(6), 0x0c, 0,
        0x0b, 0x0b, 0x0b
      ];
      const wasmBytes = new Uint8Array([
        0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
        ...sec(1, vec([
          [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), 0],
          [0x60, ...vec([0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f]), 0]
        ])),
        ...sec(3, vec([[0], [1], [1], [1], [1]])),
        ...sec(5, vec([[0x00, ...uleb(64)]])),
        ...sec(7, vec([
          [...str('m'), 0x02, 0],
          [...str('f32'), 0x00, 0],
          [...str('q8'), 0x00, 1],
          [...str('q4'), 0x00, 2],
          [...str('mxfp4'), 0x00, 3],
          [...str('q4k'), 0x00, 4]
        ])),
        ...sec(10, vec([
          [...uleb(bodyF32.length), ...bodyF32],
          [...uleb(bodyQ8.length), ...bodyQ8],
          [...uleb(bodyQ4.length), ...bodyQ4],
          [...uleb(bodyMXFP4.length), ...bodyMXFP4],
          [...uleb(bodyQ4K.length), ...bodyQ4K]
        ]))
      ]);
      if (!WebAssembly.validate(wasmBytes)) return null;
      const inst = new WebAssembly.Instance(new WebAssembly.Module(wasmBytes));
      const mem = inst.exports.m, ex = inst.exports;
      const MAX_ARENA = 384 * 1024 * 1024;
      const E8M0_OFF = 0; /* 1024 bytes */
      const F16_OFF = 1024; /* 262144 bytes */
      const IO_OFF = 263168; /* 2 MB reserved for x + y */
      const SCRATCH_OFF = IO_OFF + 2 * 1024 * 1024; /* 2 MB streaming scratch for >384MB models */
      const SCRATCH_BYTES = 2 * 1024 * 1024;
      const ARENA_BASE = SCRATCH_OFF + SCRATCH_BYTES;
      let arenaTop = ARENA_BASE;
      let cache = new WeakMap();
      let cachedBuf = null, cachedF32 = null, cachedU8 = null;
      const syncViews = () => {
        if (mem.buffer !== cachedBuf) {
          cachedBuf = mem.buffer;
          cachedF32 = new Float32Array(cachedBuf);
          cachedU8 = new Uint8Array(cachedBuf);
        }
      };
      const ensurePages = (need) => {
        const cur = mem.buffer.byteLength;
        if (need <= cur) return true;
        const add = Math.ceil((need - cur) / 65536);
        try { mem.grow(add); syncViews(); return true; } catch (e) { return false; }
      };
      ensurePages(ARENA_BASE);
      syncViews();
      cachedF32.set(E8M0_HALF, E8M0_OFF >> 2);
      cachedF32.set(f16tab(), F16_OFF >> 2);
      const allocWeight = (W) => {
        const hit = cache.get(W);
        if (hit) return hit;
        let b1 = 0, b2 = 0, a1 = null, a2 = null;
        if (W.k === 'f') { a1 = new Uint8Array(W.w.buffer, W.w.byteOffset, W.w.byteLength); b1 = a1.byteLength; }
        else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
          a1 = new Uint8Array(W.q.buffer, W.q.byteOffset, W.q.byteLength); b1 = a1.byteLength;
          a2 = new Uint8Array(W.s.buffer, W.s.byteOffset, W.s.byteLength); b2 = a2.byteLength;
        } else if (W.k === 'mxfp4' || W.k === 'q4k') { a1 = W.raw; b1 = a1.byteLength + 16; }
        else return null;
        const p1 = (arenaTop + 15) & ~15;
        const p2 = b2 ? ((p1 + b1 + 15) & ~15) : 0;
        const nextTop = b2 ? (p2 + b2) : (p1 + b1);
        if (nextTop > MAX_ARENA || !ensurePages(nextTop)) return null;
        syncViews();
        cachedU8.set(a1, p1);
        if (a2) cachedU8.set(a2, p2);
        arenaTop = nextTop;
        const ent = { p1: p1, p2: p2 };
        cache.set(W, ent);
        return ent;
      };
      const run = (W, x, y) => {
        const r = W.r, c = W.c;
        if (W.k === 'q4k' ? (c & 255) : (W.k === 'f' ? (c & 3) : (c & 31))) return false;
        const xBytes = c * 4, yBytes = r * 4;
        if (xBytes + yBytes + 64 > 2 * 1024 * 1024) return false;
        const ent = allocWeight(W);
        syncViews();
        const xOff = IO_OFF, yOff = (IO_OFF + xBytes + 15) & ~15;
        const f32 = cachedF32, xBase = xOff >> 2, yBase = yOff >> 2;
        for (let i = 0; i < c; i++) f32[xBase + i] = x[i];
        if (ent) {
          if (W.k === 'f') ex.f32(ent.p1, xOff, yOff, r, c);
          else if (W.k === 'q' || W.k === 'q8') ex.q8(ent.p1, ent.p2, xOff, yOff, r, c);
          else if (W.k === 'q4') ex.q4(ent.p1, ent.p2, xOff, yOff, r, c);
          else if (W.k === 'mxfp4') ex.mxfp4(ent.p1, E8M0_OFF, xOff, yOff, r, c);
          else if (W.k === 'q4k') ex.q4k(ent.p1, F16_OFF, xOff, yOff, r, c);
          else return false;
          for (let i = 0; i < r; i++) y[i] = f32[yBase + i];
          return true;
        }
        /* 384MB 超モデル用 2MB ストリーミング・スクラッチ SIMD 実行 (ゼロ OOM で 4B〜35B も高速化) */
        if (W.k === 'q4k' || W.k === 'mxfp4') {
          const rowB = W.k === 'q4k' ? ((c >> 8) * 144) : ((c >> 5) * 17);
          const maxR = Math.max(1, Math.floor((SCRATCH_BYTES - 32) / rowB));
          const u8 = cachedU8, raw = W.raw;
          for (let r0 = 0; r0 < r; r0 += maxR) {
            const rc = Math.min(maxR, r - r0);
            u8.set(raw.subarray(r0 * rowB, (r0 + rc) * rowB), SCRATCH_OFF);
            if (W.k === 'q4k') ex.q4k(SCRATCH_OFF, F16_OFF, xOff, yOff, rc, c);
            else ex.mxfp4(SCRATCH_OFF, E8M0_OFF, xOff, yOff, rc, c);
            for (let i = 0; i < rc; i++) y[r0 + i] = f32[yBase + i];
          }
          return true;
        }
        return false;
      };
      const reset = () => { cache = new WeakMap(); arenaTop = ARENA_BASE; };
      return { run: run, reset: reset, bytes: wasmBytes.length, wasmBytes: wasmBytes, kernels: ['f32', 'q8', 'q4', 'mxfp4', 'q4k'], info: () => ({ supported: true, kernels: ['f32', 'q8', 'q4', 'mxfp4', 'q4k'], moduleBytes: wasmBytes.length, arenaUsed: arenaTop - ARENA_BASE, arenaMax: MAX_ARENA }) };
    } catch (e) { return null; }
  })();
  const simdInfo = () => _simd ? _simd.info() : { supported: false, kernels: [], moduleBytes: 0, arenaUsed: 0, arenaMax: 0 };

  /* y = W x(W: r×c・x: c・y: r) — WASM SIMD128 自動加速 + ゼロアロケーション & ブロック和前計算 + ループ展開 */
  const mv = (W, x, y) => {
    const r = W.r, c = W.c;
    if (W.hdmd) x = _prepHdmd(W, x);
    if (_simd && r * c >= 16384 && (W.k === 'f' || W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'mxfp4' || W.k === 'q4k')) {
      if (_simd.run(W, x, y)) return;
    }
    if (W.k === 'f') { _mvF32(W.w, r, c, x, y); return; }
    if (W.k === 'q4') { _mvQ4(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'q' || W.k === 'q8') { _mvQ8(W.q, W.s, r, c, x, y); return; }
    if (W.k === 'ptq1') { _mvPTQ1(W.raw, r, c, x, y); return; }
    if (W.k === 'q2g64') { _mvQ2G64(W.raw, r, c, x, y); return; }
    if (W.k === 'iq2xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 66) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)];
          for (let ib = 0; ib < 8; ib++) {
            const qo = bo + 2 + ib * 8;
            const aux1 = (raw[qo + 4] | (raw[qo + 5] << 8) | (raw[qo + 6] << 16) | (raw[qo + 7] << 24)) >>> 0;
            const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
            let s = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const go = raw[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
              s += gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                 + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                 + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                 + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
            }
            acc += db * s;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq2xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 74) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], so = bo + 66;
          for (let ib = 0; ib < 8; ib++) {
            const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25, qo = bo + 2 + ib * 8;
            let s0 = 0, s1 = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const qv = raw[qo + l * 2] | (raw[qo + l * 2 + 1] << 8), go = (qv & 511) * 8, sg = ks[qv >> 9];
              const s = gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                      + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                      + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                      + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              if (l < 2) s0 += s; else s1 += s;
            }
            acc += db0 * s0 + db1 * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq2s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2S_GRID;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 82) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, so = bo + 74;
          for (let ib = 0; ib < 8; ib++) {
            const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
            const qh = raw[qhO + ib], qo = bo + 2 + ib * 4, sgO = bo + 34 + ib * 4;
            let s0 = 0, s1 = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const go = (raw[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = raw[sgO + l];
              const s = gr[go] * ((sg & 1) ? -x[xo] : x[xo]) + gr[go + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                      + gr[go + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[go + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                      + gr[go + 4] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[go + 5] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                      + gr[go + 6] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[go + 7] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              if (l < 2) s0 += s; else s1 += s;
            }
            acc += db0 * s0 + db1 * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq3xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 98) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], sso = bo + 66;
          for (let ib = 0; ib < 8; ib++) {
            const ao = sso + ib * 4;
            const aux = (raw[ao] | (raw[ao + 1] << 8) | (raw[ao + 2] << 16) | (raw[ao + 3] << 24)) >>> 0;
            const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = bo + 2 + ib * 8;
            let s = 0;
            for (let l = 0; l < 4; l++, xo += 8) {
              const sg = ks[(aux >>> (7 * l)) & 127], g1 = raw[qo + l * 2] * 4, g2 = raw[qo + l * 2 + 1] * 4;
              s += gr[g1] * ((sg & 1) ? -x[xo] : x[xo]) + gr[g1 + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                 + gr[g1 + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[g1 + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                 + gr[g2] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[g2 + 1] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                 + gr[g2 + 2] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[g2 + 3] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
            }
            acc += db * s;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq3s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3S_GRID;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, bo += 110) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, sgBase = bo + 74, scO = bo + 106;
          for (let ib = 0; ib < 8; ib += 2) {
            const sc = raw[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
            for (let half = 0; half < 2; half++) {
              const dl = half === 0 ? db1 : db2, qh = raw[qhO + ib + half], qo = bo + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
              let s = 0;
              for (let l = 0; l < 4; l++, xo += 8) {
                const g1 = (raw[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
                const g2 = (raw[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
                const sg = raw[sgO + l];
                s += gr[g1] * ((sg & 1) ? -x[xo] : x[xo]) + gr[g1 + 1] * ((sg & 2) ? -x[xo + 1] : x[xo + 1])
                   + gr[g1 + 2] * ((sg & 4) ? -x[xo + 2] : x[xo + 2]) + gr[g1 + 3] * ((sg & 8) ? -x[xo + 3] : x[xo + 3])
                   + gr[g2] * ((sg & 16) ? -x[xo + 4] : x[xo + 4]) + gr[g2 + 1] * ((sg & 32) ? -x[xo + 5] : x[xo + 5])
                   + gr[g2 + 2] * ((sg & 64) ? -x[xo + 6] : x[xo + 6]) + gr[g2 + 3] * ((sg & 128) ? -x[xo + 7] : x[xo + 7]);
              }
              acc += dl * s;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'tq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 54) {
          const d = T[raw[bo + 52] | (raw[bo + 53] << 8)];
          let s1 = 0, xi = xo;
          for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) s1 += lut[raw[bo + m] * 5 + tr] * x[xi++];
          for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) s1 += lut[raw[bo + 32 + m] * 5 + tr] * x[xi++];
          for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) s1 += lut[raw[bo + 48 + m] * 5 + tr] * x[xi++];
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'tq2') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 66) {
          const d = T[raw[bo + 64] | (raw[bo + 65] << 8)];
          let s1 = 0, xi = xo;
          for (let g = 0; g < 64; g += 32) {
            for (let sh = 0; sh < 8; sh += 2) {
              for (let m = 0; m < 32; m++) s1 += (((raw[bo + g + m] >> sh) & 3) - 1) * x[xi++];
            }
          }
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'mxfp4') {
      _mvMXFP4(W.raw, r, c, x, y);
      return;
    }
    if (W.k === 't158') {
      /* BitNet b1.58 (I2_S) zero-multiply ternary matvec: 00=-1, 01=0, 10=+1, 11=0 */
      const raw = W.raw, sc = W.scale || 1.0, cb = c >> 2;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < cb; b++, xo += 4, bo++) {
          const v = raw[bo];
          const t0 = v & 3, t1 = (v >> 2) & 3, t2 = (v >> 4) & 3, t3 = (v >> 6) & 3;
          if (t0 === 2) acc += x[xo]; else if (t0 === 0) acc -= x[xo];
          if (t1 === 2) acc += x[xo + 1]; else if (t1 === 0) acc -= x[xo + 1];
          if (t2 === 2) acc += x[xo + 2]; else if (t2 === 0) acc -= x[xo + 2];
          if (t3 === 2) acc += x[xo + 3]; else if (t3 === 0) acc -= x[xo + 3];
        }
        y[i] = acc * sc;
      }
      return;
    }
    if (W.k === 'iq4nl') {
      const raw = W.raw, T = f16tab(), nb = c >> 5, lut = KVALUES_IQ4NL;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nb; b++, xo += 32, bo += 18) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)];
          let s1 = 0;
          for (let j = 0; j < 16; j++) { const v = raw[bo + 2 + j]; s1 += lut[v & 15] * x[xo + j] + lut[v >> 4] * x[xo + 16 + j]; }
          acc += d * s1;
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'iq4xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, lut = KVALUES_IQ4NL;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 136) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], sh = raw[bo + 2] | (raw[bo + 3] << 8);
          for (let ib = 0; ib < 8; ib++) {
            const ls = ((raw[bo + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            const dl = d * (ls - 32), qo = bo + 8 + ib * 16, x0 = xo + ib * 32;
            let s1 = 0;
            for (let j = 0; j < 16; j++) { const v = raw[qo + j]; s1 += lut[v & 15] * x[x0 + j] + lut[v >> 4] * x[x0 + 16 + j]; }
            acc += dl * s1;
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q2k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 84) {
          const d = T[raw[bo + 80] | (raw[bo + 81] << 8)], dmin = T[raw[bo + 82] | (raw[bo + 83] << 8)];
          let is = 0, xp = xo;
          for (let half = 0; half < 2; half++) {
            const qo = bo + 16 + half * 32;
            for (let shift = 0; shift < 8; shift += 2) {
              let sc = raw[bo + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4), s1 = 0, xs1 = 0;
              for (let l = 0; l < 16; l++) { const xv = x[xp++]; s1 += ((raw[qo + l] >> shift) & 3) * xv; xs1 += xv; }
              acc += dl * s1 - ml * xs1;
              sc = raw[bo + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4); s1 = 0; xs1 = 0;
              for (let l = 0; l < 16; l++) { const xv = x[xp++]; s1 += ((raw[qo + 16 + l] >> shift) & 3) * xv; xs1 += xv; }
              acc += dl * s1 - ml * xs1;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q3k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q3kSc;
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0; b < nbK; b++, xo += 256, bo += 110) {
          const hm = bo, qs = bo + 32, so = bo + 96, d = T[raw[bo + 108] | (raw[bo + 109] << 8)];
          const a0 = (raw[so] | (raw[so + 1] << 8) | (raw[so + 2] << 16) | (raw[so + 3] << 24)) >>> 0;
          const a1 = (raw[so + 4] | (raw[so + 5] << 8) | (raw[so + 6] << 16) | (raw[so + 7] << 24)) >>> 0;
          const a2 = (raw[so + 8] | (raw[so + 9] << 8) | (raw[so + 10] << 16) | (raw[so + 11] << 24)) >>> 0;
          const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4);
          const p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
          const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4);
          const p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
          for (let k = 0; k < 4; k++) {
            sc[k] = ((p0 >>> (k * 8)) & 63) - 32; sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32;
            sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32; sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32;
          }
          let is = 0, xp = xo, m = 1;
          for (let half = 0; half < 2; half++) {
            const qo = qs + half * 32;
            for (let shift = 0; shift < 8; shift += 2) {
              let dl = d * sc[is++], s1 = 0;
              for (let l = 0; l < 16; l++) s1 += (((raw[qo + l] >> shift) & 3) - ((raw[hm + l] & m) ? 0 : 4)) * x[xp++];
              acc += dl * s1;
              dl = d * sc[is++]; s1 = 0;
              for (let l = 0; l < 16; l++) s1 += (((raw[qo + 16 + l] >> shift) & 3) - ((raw[hm + 16 + l] & m) ? 0 : 4)) * x[xp++];
              acc += dl * s1;
              m <<= 1;
            }
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q5k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn, nSub = c >> 5, xs = _ensureBlkSum(nSub);
      for (let sb = 0, xo = 0; sb < nSub; sb++, xo += 32) {
        let sum = 0; for (let l = 0; l < 32; l++) sum += x[xo + l]; xs[sb] = sum;
      }
      for (let i = 0, bo = 0; i < r; i++) {
        let acc = 0;
        for (let b = 0, xo = 0, sb = 0; b < nbK; b++, xo += 256, bo += 176, sb += 8) {
          const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4, qh = bo + 16;
          for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
          for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
          for (let g = 0; g < 4; g++) {
            const g2 = g * 2, d1 = d * sc[g2], m1 = dmin * mn[g2], d2 = d * sc[g2 + 1], m2 = dmin * mn[g2 + 1];
            const u1 = 1 << g2, u2 = 1 << (g2 + 1), qo = bo + 48 + g * 32, x0 = xo + g * 64;
            let s1 = 0, s2 = 0;
            for (let l = 0; l < 32; l++) {
              const v = raw[qo + l], hb = raw[qh + l];
              s1 += ((v & 15) + ((hb & u1) ? 16 : 0)) * x[x0 + l];
              s2 += ((v >> 4) + ((hb & u2) ? 16 : 0)) * x[x0 + 32 + l];
            }
            acc += d1 * s1 - m1 * xs[sb + g2] + d2 * s2 - m2 * xs[sb + g2 + 1];
          }
        }
        y[i] = acc;
      }
      return;
    }
    if (W.k === 'q4k') { _mvQ4K(W.raw, r, c, x, y); return; }
    if (W.k === 'q6k') { _mvQ6K(W.raw, r, c, x, y); return; }
    const q = W.q, s = W.s, nb = c >> 5;
    for (let i = 0, qo = 0, so = 0; i < r; i++) {
      let acc = 0;
      for (let b = 0, xo = 0; b < nb; b++, xo += 32, qo += 32, so++) {
        const d = q[qo] * x[xo] + q[qo + 1] * x[xo + 1] + q[qo + 2] * x[xo + 2] + q[qo + 3] * x[xo + 3] + q[qo + 4] * x[xo + 4] + q[qo + 5] * x[xo + 5] + q[qo + 6] * x[xo + 6] + q[qo + 7] * x[xo + 7]
          + q[qo + 8] * x[xo + 8] + q[qo + 9] * x[xo + 9] + q[qo + 10] * x[xo + 10] + q[qo + 11] * x[xo + 11] + q[qo + 12] * x[xo + 12] + q[qo + 13] * x[xo + 13] + q[qo + 14] * x[xo + 14] + q[qo + 15] * x[xo + 15]
          + q[qo + 16] * x[xo + 16] + q[qo + 17] * x[xo + 17] + q[qo + 18] * x[xo + 18] + q[qo + 19] * x[xo + 19] + q[qo + 20] * x[xo + 20] + q[qo + 21] * x[xo + 21] + q[qo + 22] * x[xo + 22] + q[qo + 23] * x[xo + 23]
          + q[qo + 24] * x[xo + 24] + q[qo + 25] * x[xo + 25] + q[qo + 26] * x[xo + 26] + q[qo + 27] * x[xo + 27] + q[qo + 28] * x[xo + 28] + q[qo + 29] * x[xo + 29] + q[qo + 30] * x[xo + 30] + q[qo + 31] * x[xo + 31];
        acc += d * s[so];
      }
      y[i] = acc;
    }
  };
  const rowOf = (W, i, out) => {   /* 埋め込みの 1 行 */
    const c = W.c;
    const _finRow = () => {
      if (W.hdmdInv) {
        const hm = W.hdmdInv;
        _fwhtBlock(out, c, hm.bs);
        if (hm.signs) for (let j = 0; j < c; j++) out[j] *= hm.signs[j];
      }
    };
    if (W.k === 'ptq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nb128 = c >> 7;
      for (let b = 0, bo = i * nb128 * 28, oo = 0; b < nb128; b++, bo += 28) {
        const d = T[raw[bo + 26] | (raw[bo + 27] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[oo++] = lut[raw[bo + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 8; m++) out[oo++] = lut[raw[bo + 16 + m] * 5 + tr] * d;
        const h0 = raw[bo + 24] * 5, h1 = raw[bo + 25] * 5;
        for (let tr = 0; tr < 4; tr++) { out[oo++] = lut[h0 + tr] * d; out[oo++] = lut[h1 + tr] * d; }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq2xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 66, oo = 0; b < nbK; b++, bo += 66) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)];
        for (let ib = 0; ib < 8; ib++) {
          const qo = bo + 2 + ib * 8;
          const aux1 = (raw[qo + 4] | (raw[qo + 5] << 8) | (raw[qo + 6] << 16) | (raw[qo + 7] << 24)) >>> 0;
          const db = d * (0.5 + (aux1 >>> 28)) * 0.25;
          for (let l = 0; l < 4; l++) {
            const go = raw[qo + l] * 8, sg = ks[(aux1 >>> (7 * l)) & 127];
            for (let j = 0; j < 8; j++) out[oo++] = db * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq2xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2XS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 74, oo = 0; b < nbK; b++, bo += 74) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], so = bo + 66;
        for (let ib = 0; ib < 8; ib++) {
          const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25, qo = bo + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const qv = raw[qo + l * 2] | (raw[qo + l * 2 + 1] << 8), go = (qv & 511) * 8, sg = ks[qv >> 9], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[oo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq2s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ2S_GRID;
      for (let b = 0, bo = i * nbK * 82, oo = 0; b < nbK; b++, bo += 82) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, so = bo + 74;
        for (let ib = 0; ib < 8; ib++) {
          const sc = raw[so + ib], db0 = d * (0.5 + (sc & 15)) * 0.25, db1 = d * (0.5 + (sc >> 4)) * 0.25;
          const qh = raw[qhO + ib], qo = bo + 2 + ib * 4, sgO = bo + 34 + ib * 4;
          for (let l = 0; l < 4; l++) {
            const go = (raw[qo + l] | ((qh << (8 - 2 * l)) & 0x300)) * 8, sg = raw[sgO + l], dl = l < 2 ? db0 : db1;
            for (let j = 0; j < 8; j++) out[oo++] = dl * gr[go + j] * ((sg & (1 << j)) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq3xxs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3XXS_GRID, ks = KSIGNS_IQ2XS;
      for (let b = 0, bo = i * nbK * 98, oo = 0; b < nbK; b++, bo += 98) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], sso = bo + 66;
        for (let ib = 0; ib < 8; ib++) {
          const ao = sso + ib * 4;
          const aux = (raw[ao] | (raw[ao + 1] << 8) | (raw[ao + 2] << 16) | (raw[ao + 3] << 24)) >>> 0;
          const db = d * (0.5 + (aux >>> 28)) * 0.5, qo = bo + 2 + ib * 8;
          for (let l = 0; l < 4; l++) {
            const sg = ks[(aux >>> (7 * l)) & 127], g1 = raw[qo + l * 2] * 4, g2 = raw[qo + l * 2 + 1] * 4;
            for (let j = 0; j < 4; j++) out[oo++] = db * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
            for (let j = 0; j < 4; j++) out[oo++] = db * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'iq3s') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, gr = IQ3S_GRID;
      for (let b = 0, bo = i * nbK * 110, oo = 0; b < nbK; b++, bo += 110) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], qhO = bo + 66, sgBase = bo + 74, scO = bo + 106;
        for (let ib = 0; ib < 8; ib += 2) {
          const sc = raw[scO + (ib >> 1)], db1 = d * (1 + 2 * (sc & 15)), db2 = d * (1 + 2 * (sc >> 4));
          for (let half = 0; half < 2; half++) {
            const dl = half === 0 ? db1 : db2, qh = raw[qhO + ib + half], qo = bo + 2 + (ib + half) * 8, sgO = sgBase + (ib + half) * 4;
            for (let l = 0; l < 4; l++) {
              const g1 = (raw[qo + l * 2] | ((qh << (8 - 2 * l)) & 256)) * 4;
              const g2 = (raw[qo + l * 2 + 1] | ((qh << (7 - 2 * l)) & 256)) * 4;
              const sg = raw[sgO + l];
              for (let j = 0; j < 4; j++) out[oo++] = dl * gr[g1 + j] * ((sg & (1 << j)) ? -1 : 1);
              for (let j = 0; j < 4; j++) out[oo++] = dl * gr[g2 + j] * ((sg & (1 << (j + 4))) ? -1 : 1);
            }
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'q2g64') {
      const raw = W.raw, T = f16tab(), nb64 = c >> 6;
      for (let b = 0, bo = i * nb64 * 18, oo = 0; b < nb64; b++, bo += 18) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)];
        for (let j = 0; j < 16; j++) {
          const v = raw[bo + 2 + j];
          out[oo++] = ((v & 3) - 1) * d;
          out[oo++] = (((v >> 2) & 3) - 1) * d;
          out[oo++] = (((v >> 4) & 3) - 1) * d;
          out[oo++] = (((v >> 6) & 3) - 1) * d;
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'tq1') {
      const raw = W.raw, T = f16tab(), lut = PTQ1_LUT, nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 54, oo = 0; b < nbK; b++, bo += 54) {
        const d = T[raw[bo + 52] | (raw[bo + 53] << 8)];
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 32; m++) out[oo++] = lut[raw[bo + m] * 5 + tr] * d;
        for (let tr = 0; tr < 5; tr++) for (let m = 0; m < 16; m++) out[oo++] = lut[raw[bo + 32 + m] * 5 + tr] * d;
        for (let tr = 0; tr < 4; tr++) for (let m = 0; m < 4; m++) out[oo++] = lut[raw[bo + 48 + m] * 5 + tr] * d;
      }
      _finRow();
      return;
    }
    if (W.k === 'tq2') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 66, oo = 0; b < nbK; b++, bo += 66) {
        const d = T[raw[bo + 64] | (raw[bo + 65] << 8)];
        for (let g = 0; g < 64; g += 32) {
          for (let sh = 0; sh < 8; sh += 2) {
            for (let m = 0; m < 32; m++) out[oo++] = (((raw[bo + g + m] >> sh) & 3) - 1) * d;
          }
        }
      }
      _finRow();
      return;
    }
    if (W.k === 'mxfp4') {
      const raw = W.raw, nb = c >> 5, lut = KVALUES_MXFP4;
      for (let b = 0, bo = i * nb * 17, oo = 0; b < nb; b++, bo += 17, oo += 32) {
        const d = E8M0_HALF[raw[bo]];
        for (let j = 0; j < 16; j++) { const v = raw[bo + 1 + j]; out[oo + j] = lut[v & 15] * d; out[oo + 16 + j] = lut[v >> 4] * d; }
      }
      _finRow();
      return;
    }
    if (W.k === 'f') { for (let j = 0; j < c; j++) out[j] = W.w[i * c + j]; _finRow(); return; }
    if (W.k === 'q4') {
      const q = W.q, s = W.s, nb = c >> 5, sb = i * nb, qb = sb * 16;
      for (let b = 0; b < nb; b++) {
        const sc = s[sb + b], qo = qb + b * 16, oo = b * 32;
        for (let j = 0; j < 16; j++) { const v = q[qo + j]; out[oo + j] = ((v & 15) - 8) * sc; out[oo + 16 + j] = ((v >> 4) - 8) * sc; }
      }
      return;
    }
    if (W.k === 't158') {
      const raw = W.raw, sc = W.scale || 1.0, cb = c >> 2, base = i * cb;
      for (let b = 0, oo = 0; b < cb; b++, oo += 4) {
        const v = raw[base + b];
        const t0 = v & 3, t1 = (v >> 2) & 3, t2 = (v >> 4) & 3, t3 = (v >> 6) & 3;
        out[oo] = t0 === 2 ? sc : t0 === 0 ? -sc : 0;
        out[oo + 1] = t1 === 2 ? sc : t1 === 0 ? -sc : 0;
        out[oo + 2] = t2 === 2 ? sc : t2 === 0 ? -sc : 0;
        out[oo + 3] = t3 === 2 ? sc : t3 === 0 ? -sc : 0;
      }
      return;
    }
    if (W.k === 'iq4nl') {
      const raw = W.raw, T = f16tab(), nb = c >> 5, lut = KVALUES_IQ4NL;
      for (let b = 0, bo = i * nb * 18; b < nb; b++, bo += 18) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], oo = b * 32;
        for (let j = 0; j < 16; j++) { const v = raw[bo + 2 + j]; out[oo + j] = lut[v & 15] * d; out[oo + 16 + j] = lut[v >> 4] * d; }
      }
      return;
    }
    if (W.k === 'iq4xs') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, lut = KVALUES_IQ4NL;
      for (let b = 0, bo = i * nbK * 136; b < nbK; b++, bo += 136) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], sh = raw[bo + 2] | (raw[bo + 3] << 8);
        for (let ib = 0; ib < 8; ib++) {
          const ls = ((raw[bo + 4 + (ib >> 1)] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
          const dl = d * (ls - 32), qo = bo + 8 + ib * 16, oo = b * 256 + ib * 32;
          for (let j = 0; j < 16; j++) { const v = raw[qo + j]; out[oo + j] = lut[v & 15] * dl; out[oo + 16 + j] = lut[v >> 4] * dl; }
        }
      }
      return;
    }
    if (W.k === 'q2k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 84; b < nbK; b++, bo += 84) {
        const d = T[raw[bo + 80] | (raw[bo + 81] << 8)], dmin = T[raw[bo + 82] | (raw[bo + 83] << 8)];
        let is = 0, yo = b * 256;
        for (let half = 0; half < 2; half++) {
          const qo = bo + 16 + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let sc = raw[bo + is++], dl = d * (sc & 15), ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((raw[qo + l] >> shift) & 3) - ml;
            sc = raw[bo + is++]; dl = d * (sc & 15); ml = dmin * (sc >> 4);
            for (let l = 0; l < 16; l++) out[yo++] = dl * ((raw[qo + 16 + l] >> shift) & 3) - ml;
          }
        }
      }
      return;
    }
    if (W.k === 'q3k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q3kSc;
      for (let b = 0, bo = i * nbK * 110; b < nbK; b++, bo += 110) {
        const hm = bo, qs = bo + 32, so = bo + 96, d = T[raw[bo + 108] | (raw[bo + 109] << 8)];
        const a0 = (raw[so] | (raw[so + 1] << 8) | (raw[so + 2] << 16) | (raw[so + 3] << 24)) >>> 0;
        const a1 = (raw[so + 4] | (raw[so + 5] << 8) | (raw[so + 6] << 16) | (raw[so + 7] << 24)) >>> 0;
        const a2 = (raw[so + 8] | (raw[so + 9] << 8) | (raw[so + 10] << 16) | (raw[so + 11] << 24)) >>> 0;
        const p0 = (a0 & 0x0f0f0f0f) | (((a2 >>> 0) & 0x03030303) << 4), p1 = (a1 & 0x0f0f0f0f) | (((a2 >>> 2) & 0x03030303) << 4);
        const p2 = ((a0 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 4) & 0x03030303) << 4), p3 = ((a1 >>> 4) & 0x0f0f0f0f) | (((a2 >>> 6) & 0x03030303) << 4);
        for (let k = 0; k < 4; k++) { sc[k] = ((p0 >>> (k * 8)) & 63) - 32; sc[4 + k] = ((p1 >>> (k * 8)) & 63) - 32; sc[8 + k] = ((p2 >>> (k * 8)) & 63) - 32; sc[12 + k] = ((p3 >>> (k * 8)) & 63) - 32; }
        let is = 0, yo = b * 256, m = 1;
        for (let half = 0; half < 2; half++) {
          const qo = qs + half * 32;
          for (let shift = 0; shift < 8; shift += 2) {
            let dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((raw[qo + l] >> shift) & 3) - ((raw[hm + l] & m) ? 0 : 4));
            dl = d * sc[is++];
            for (let l = 0; l < 16; l++) out[yo++] = dl * (((raw[qo + 16 + l] >> shift) & 3) - ((raw[hm + 16 + l] & m) ? 0 : 4));
            m <<= 1;
          }
        }
      }
      return;
    }
    if (W.k === 'q5k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn;
      for (let b = 0, bo = i * nbK * 176; b < nbK; b++, bo += 176) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4, qh = bo + 16;
        for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const u1 = 1 << (g * 2), u2 = 1 << (g * 2 + 1), qo = bo + 48 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) {
            const v = raw[qo + l], hb = raw[qh + l];
            out[oo + l] = d1 * ((v & 15) + ((hb & u1) ? 16 : 0)) - m1;
            out[oo + 32 + l] = d2 * ((v >> 4) + ((hb & u2) ? 16 : 0)) - m2;
          }
        }
      }
      return;
    }
    if (W.k === 'q4k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8, sc = _q4kSc, mn = _q4kMn;
      for (let b = 0, bo = i * nbK * 144; b < nbK; b++, bo += 144) {
        const d = T[raw[bo] | (raw[bo + 1] << 8)], dmin = T[raw[bo + 2] | (raw[bo + 3] << 8)], so = bo + 4;
        for (let j = 0; j < 4; j++) { sc[j] = raw[so + j] & 63; mn[j] = raw[so + j + 4] & 63; }
        for (let j = 4; j < 8; j++) { sc[j] = (raw[so + j + 4] & 15) | ((raw[so + j - 4] >> 6) << 4); mn[j] = (raw[so + j + 4] >> 4) | ((raw[so + j] >> 6) << 4); }
        for (let g = 0; g < 4; g++) {
          const d1 = d * sc[g * 2], m1 = dmin * mn[g * 2], d2 = d * sc[g * 2 + 1], m2 = dmin * mn[g * 2 + 1];
          const qo = bo + 16 + g * 32, oo = b * 256 + g * 64;
          for (let l = 0; l < 32; l++) { const v = raw[qo + l]; out[oo + l] = d1 * (v & 15) - m1; out[oo + 32 + l] = d2 * (v >> 4) - m2; }
        }
      }
      return;
    }
    if (W.k === 'q6k') {
      const raw = W.raw, T = f16tab(), nbK = c >> 8;
      for (let b = 0, bo = i * nbK * 210; b < nbK; b++, bo += 210) {
        const d = T[raw[bo + 208] | (raw[bo + 209] << 8)];
        for (let half = 0; half < 2; half++) {
          const ql = bo + half * 64, qh = bo + 128 + half * 32, sc = bo + 192 + half * 8, yo = b * 256 + half * 128;
          for (let l = 0; l < 32; l++) {
            const is = l >> 4, qv = raw[qh + l];
            const q1 = ((raw[ql + l] & 15) | ((qv & 3) << 4)) - 32;
            const q2 = ((raw[ql + l + 32] & 15) | (((qv >> 2) & 3) << 4)) - 32;
            const q3 = ((raw[ql + l] >> 4) | (((qv >> 4) & 3) << 4)) - 32;
            const q4 = ((raw[ql + l + 32] >> 4) | (((qv >> 6) & 3) << 4)) - 32;
            const s0 = raw[sc + is], s2 = raw[sc + is + 2], s4 = raw[sc + is + 4], s6 = raw[sc + is + 6];
            out[yo + l] = d * (s0 > 127 ? s0 - 256 : s0) * q1;
            out[yo + l + 32] = d * (s2 > 127 ? s2 - 256 : s2) * q2;
            out[yo + l + 64] = d * (s4 > 127 ? s4 - 256 : s4) * q3;
            out[yo + l + 96] = d * (s6 > 127 ? s6 - 256 : s6) * q4;
          }
        }
      }
      return;
    }
    const q = W.q, s = W.s, o = i * c, so = i * (c >> 5);
    for (let j = 0; j < c; j++) out[j] = q[o + j] * s[so + (j >> 5)];
  };
  const numMeta = (v, d) => { const n = typeof v === 'string' ? Number(v) : v; return typeof n === 'number' && isFinite(n) ? n : d; };
  /* 読んだ ファイル(parse の 戻り)→ 動かせる 模型。合わなければ {ok:false, why} */
  /* 頭の 言い分 → 形(cfg)と 字の つなぎ(merges)。どちらも 無ければ null */
  const metaOf = (m) => {
    const md = (m && m.meta) || {};
    let cfg = null, merges = null;
    if (m && m.kind === 'safepensor') {
      try { cfg = md.arch ? JSON.parse(md.arch) : null; } catch (e) { cfg = null; }
      try { merges = md.merges ? JSON.parse(md.merges) : null; } catch (e) { merges = null; }
      if (cfg && typeof cfg !== 'object') cfg = null;
      if (merges && !Array.isArray(merges)) merges = null;
    } else if (m) {
      const arch = typeof md['general.architecture'] === 'string' && md['general.architecture'] ? md['general.architecture'] : 'llama';
      const g = (k, fk) => (md[arch + '.' + k] !== undefined ? md[arch + '.' + k] : md['coldcode.' + (fk || k)]);
      const neoxArch = /^(qwen2|qwen3|qwen35|qwen3_next|qwen2moe|qwen4\w*|phi3|gemma\w*|lfm2|lfm2moe|lfm3|granite\w*|gptneox|stablelm|starcoder2|olmo2)$/i.test(arch);
      const rt = g('rope.type');
      const ropeNeox = rt !== undefined ? (rt === 2 || rt === 'neox') : neoxArch;
      const isGemma = /^gemma/i.test(arch);
      const isGemma4 = /^gemma4/i.test(arch);
      const isGpt2 = /^gpt2/i.test(arch);
      const isBert = /^(bert|nomic-bert|jina-bert)/i.test(arch);
      const isRwkv = /^rwkv/i.test(arch);
      const rawKv = g('attention.head_count_kv', 'head_count_kv');
      const kvHeadsArr = (Array.isArray(rawKv) || ArrayBuffer.isView(rawKv)) ? Array.from(rawKv) : null;
      const kvHeads = kvHeadsArr ? Math.max(1, ...kvHeadsArr) : numMeta(rawKv, 0);
      const rawSwa = g('attention.sliding_window_pattern');
      const swaPattern = (Array.isArray(rawSwa) || ArrayBuffer.isView(rawSwa)) ? Array.from(rawSwa).map(Boolean) : null;
      cfg = {
        arch: arch,
        heads: numMeta(g('attention.head_count', 'head_count'), 0),
        kvHeads: kvHeads,
        kvHeadsArr: kvHeadsArr,
        keyLen: numMeta(g('attention.key_length'), 0),
        keyLenSwa: numMeta(g('attention.key_length_swa'), 0),
        swaPattern: swaPattern,
        slidingWindow: numMeta(g('attention.sliding_window'), 0),
        ctx: numMeta(g('context_length'), 0),
        theta: numMeta(g('rope.freq_base'), 10000),
        thetaSwa: numMeta(g('rope.freq_base_swa'), 10000),
        eps: numMeta(g('attention.layer_norm_rms_epsilon'), numMeta(g('attention.layer_norm_epsilon'), 1e-5)),
        ropeNeox: ropeNeox,
        noRope: isGpt2 || isBert || isRwkv,
        bidirectional: isBert,
        embScale: numMeta(g('embedding_scale'), isGemma ? -1 : 1),
        residualScale: numMeta(g('residual_scale'), 1),
        logitScale: numMeta(g('logit_scale'), 1),
        logitSoftCap: numMeta(g('final_logit_softcapping'), 0),
        act: (isGemma || isGpt2 || isBert) ? 'gelu' : 'silu',
        attnScale: numMeta(g('attention.scale', 'attention_scale'), isGemma4 ? 1.0 : 0),
        ropeDim: numMeta(g('rope.dimension_count'), 0),
        ropeDimSwa: numMeta(g('rope.dimension_count_swa'), 0),
        sharedKvLayers: numMeta(g('attention.shared_kv_layers'), 0),
        pleDim: numMeta(g('embedding_length_per_layer_input'), 0),
        vNorm: isGemma4,
        shortconvLCache: numMeta(g('shortconv.l_cache'), 3),
        ssmStateSize: numMeta(g('ssm.state_size'), 128),
        ssmInnerSize: numMeta(g('ssm.inner_size'), 0),
        ssmConvKernel: numMeta(g('ssm.conv_kernel'), 4),
        ssmTimeStepRank: numMeta(g('ssm.time_step_rank'), 0),
        ssmGroupCount: numMeta(g('ssm.group_count'), 1),
        expertCount: numMeta(g('expert_count'), 0),
        expertUsed: numMeta(g('expert_used_count'), 0),
        hcCount: numMeta(g('hyper_connection.count'), 0),
        hcLowRank: numMeta(g('hyper_connection.low_rank'), 0),
        pleLayers: (Array.isArray(g('ple.layers')) || ArrayBuffer.isView(g('ple.layers'))) ? Array.from(g('ple.layers')).map((v) => v | 0) : null,
        pleNgramSize: numMeta(g('ple.ngram_size'), 0),
        pleHeadsPerNgram: numMeta(g('ple.heads_per_ngram'), 0),
        pleConvKernel: numMeta(g('ple.conv_kernel'), 4),
        pleEosTok: numMeta(g('ple.eos_token_id'), 0),
        pleImgTok: numMeta(g('ple.image_token_id'), 0),
        pleMultipliers: (Array.isArray(g('ple.layer_multipliers')) || ArrayBuffer.isView(g('ple.layer_multipliers'))) ? Array.from(g('ple.layer_multipliers')) : null,
        pleHeadOffsets: (Array.isArray(g('ple.head_offsets')) || ArrayBuffer.isView(g('ple.head_offsets'))) ? Array.from(g('ple.head_offsets')) : null,
        pleHeadVocabs: (Array.isArray(g('ple.head_vocab_sizes')) || ArrayBuffer.isView(g('ple.head_vocab_sizes'))) ? Array.from(g('ple.head_vocab_sizes')) : null
      };
      const mm = md['tokenizer.ggml.merges'] !== undefined ? md['tokenizer.ggml.merges'] : md['coldcode.merges'];
      if (mm && (Array.isArray(mm) || ArrayBuffer.isView(mm)) && (mm.length === 0 || typeof mm[0] === 'number') && mm.length % 2 === 0) { merges = []; for (let i = 0; i < mm.length; i += 2) merges.push([mm[i], mm[i + 1]]); }   /* 数の 並びは 型つきの 配列で 来る */
    }
    return { cfg: cfg, merges: merges };
  };
  /* 画面の 側の 字の 切り手(Worker に 模型を 渡した 時も 頼みを 切って 答えを 戻す ため)。合わなければ null */
  const tokOf = (m) => {
    try {
      const mt = metaOf(m), emb = m && m.ok ? tens(m, 'token_embd.weight') : null;
      if (!emb || emb.shape.length !== 2) return null;
      const tk = mkTokAuto(m, mt, emb.shape[0]);
      return tk && tk.n === emb.shape[0] ? tk : null;
    } catch (e) { return null; }
  };
  /* 複素フェーザ漸化式 RoPE テーブル生成 (trig 呼出を O(ctx*half) -> O(half) に削減、64歩毎再正規化で高精度維持) */
  const _buildRope = (ctx, hd, theta, ropeFreqs, ropeDim) => {
    const rotDim = (ropeDim > 0 && ropeDim < hd) ? ropeDim : hd;
    const half = rotDim >> 1, cos = new Float32Array(ctx * half), sin = new Float32Array(ctx * half);
    const invBase = Math.log(theta || 10000) * (-2 / rotDim);
    for (let i = 0; i < half; i++) {
      const rf = (ropeFreqs && i < ropeFreqs.length && ropeFreqs[i] > 0) ? ropeFreqs[i] : 1;
      const omega = Math.exp(i * invBase) / rf;
      const dc = Math.cos(omega), ds = Math.sin(omega);
      let c = 1, s = 0;
      for (let t = 0, off = i; t < ctx; t++, off += half) {
        cos[off] = c; sin[off] = s;
        const nc = c * dc - s * ds;
        const ns = s * dc + c * ds;
        if ((t & 63) === 63) {
          const inv = 1 / Math.hypot(nc, ns);
          c = nc * inv; s = ns * inv;
        } else { c = nc; s = ns; }
      }
    }
    return { cos: cos, sin: sin };
  };
  const _finalizeModel = (m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, extras) => {
    extras = extras || {};
    const md = m.meta || {}, emb = tens(m, 'token_embd.weight');
    const V = emb.shape[0], D = emb.shape[1], L = blk.length;
    const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H;
    const hd = cfg.keyLen || (D / H), kvDim = H_kv * hd;
    const lim = limits();
    const maxCtx = (opts && typeof opts.ctx === 'number' && opts.ctx >= 16) ? opts.ctx : lim.ctx;
    const ctx = Math.min(maxCtx, Math.max(16, cfg.ctx || 512));
    const tok = mkTokAuto(m, mt, V);
    if (!tok || tok.n !== V) return bad('tokenizer');
    const rMain = _buildRope(ctx, hd, cfg.theta || 10000, ropeFreqs, cfg.ropeDim || 0);
    const hasSwa = blk.some((b) => b.swa);
    const swaHd = cfg.keyLenSwa || hd;
    const rSwa = (hasSwa && (swaHd !== hd || (cfg.thetaSwa && cfg.thetaSwa !== cfg.theta))) ? _buildRope(ctx, swaHd, cfg.thetaSwa || 10000, null, cfg.ropeDimSwa || 0) : null;
    const sharedKv = cfg.sharedKvLayers > 0 ? Math.min(L, cfg.sharedKvLayers | 0) : 0;
    const kvSrcMap = sharedKv > 0 ? new Int32Array(L).fill(-1) : null;
    if (sharedKv > 0) {
      const firstShared = L - sharedKv;
      let lastSwa = -1, lastGlobal = -1;
      for (let i = 0; i < firstShared; i++) {
        if (blk[i].swa) lastSwa = i; else lastGlobal = i;
      }
      for (let i = firstShared; i < L; i++) {
        const src = blk[i].swa ? lastSwa : lastGlobal;
        if (src >= 0) { kvSrcMap[i] = src; blk[i].kvSrc = src; }
      }
    }
    let maxQDim = D, maxKvDim = kvDim;
    for (let i = 0; i < L; i++) {
      if (blk[i].qDim > maxQDim) maxQDim = blk[i].qDim;
      if (blk[i].kvDim > maxKvDim) maxKvDim = blk[i].kvDim;
    }
    const ropeNeox = !!(cfg.ropeNeox || cfg.rope_type === 'neox' || cfg.rope_type === 2);
    const embScale = cfg.embScale === -1 ? Math.sqrt(D) : (cfg.embScale || 1);
    const logitSoftCap = cfg.logitSoftCap || 0;
    const residualScale = cfg.residualScale || 1;
    const logitScale = cfg.logitScale || 1;
    const hcCount = cfg.hcCount > 1 ? (cfg.hcCount | 0) : 0;
    const hcLowRank = cfg.hcLowRank > 0 ? (cfg.hcLowRank | 0) : 0;
    const q4Ple = (cfg.pleNgramSize >= 2 && cfg.pleHeadsPerNgram > 0 && cfg.pleMultipliers && cfg.pleHeadOffsets && cfg.pleHeadVocabs) ? {
      layers: new Set(cfg.pleLayers || []),
      ngramSize: cfg.pleNgramSize | 0,
      headsPerNgram: cfg.pleHeadsPerNgram | 0,
      nHeads: ((cfg.pleNgramSize | 0) - 1) * (cfg.pleHeadsPerNgram | 0),
      headDim: cfg.pleDim || 128,
      convKernel: cfg.pleConvKernel || 4,
      eosTok: cfg.pleEosTok | 0,
      imgTok: (cfg.pleImgTok || cfg.pleEosTok) | 0,
      multipliers: cfg.pleMultipliers.map((v) => BigInt(Math.trunc(Number(v)))),
      headOffsets: cfg.pleHeadOffsets.map((v) => Math.trunc(Number(v))),
      headVocabs: cfg.pleHeadVocabs.map((v) => BigInt(Math.trunc(Number(v))))
    } : null;
    return {
      ok: true, arch: cfg.arch || 'llama', V: V, D: D, L: L, H: H, H_kv: H_kv, kvDim: kvDim, maxQDim: maxQDim, maxKvDim: maxKvDim, hd: hd, FF: FF, ctx: ctx,
      eps: cfg.eps || 1e-5, ropeNeox: ropeNeox, ropeDim: cfg.ropeDim || 0, ropeDimSwa: cfg.ropeDimSwa || 0, noRope: !!cfg.noRope, bidirectional: !!cfg.bidirectional,
      embScale: embScale, residualScale: residualScale, logitScale: logitScale, logitSoftCap: logitSoftCap,
      act: cfg.act || 'silu', attnScale: cfg.attnScale || 0, vNorm: !!cfg.vNorm, kvSrcMap: kvSrcMap,
      hcCount: hcCount, hcLowRank: hcLowRank, hcHead: extras.hcHead || null, q4Ple: q4Ple,
      pleDim: cfg.pleDim || 0, pleE: extras.pleE || null, pleReadRow: extras.pleReadRow || null, pleProj: extras.pleProj || null, pleNorm: extras.pleNorm || null,
      E: E, O: O, nf: nf, nfB: extras.nfB || null, posEmb: extras.posEmb || null, embNormW: extras.embNormW || null, embNormB: extras.embNormB || null,
      blk: blk, tok: tok, cos: rMain.cos, sin: rMain.sin,
      cosSwa: rSwa ? rSwa.cos : null, sinSwa: rSwa ? rSwa.sin : null,
      name: md.name || md['general.name'] || '', kind: m.kind
    };
  };
  const _slice3DExps = (m, t3, rawBuf, nExp, hm) => {
    if (!t3 || t3.shape.length !== 3 || t3.shape[0] !== nExp) return null;
    const r = t3.shape[1], c = t3.shape[2], expBytes = t3.nbytes / nExp;
    const baseOff = rawBuf ? 0 : t3.off, u8 = rawBuf || t3._u8 || m.u8;
    const out = new Array(nExp);
    for (let e = 0; e < nExp; e++) {
      const subT = { name: t3.name + '.' + e, dtype: t3.dtype, shape: [r, c], n: r * c, off: baseOff + e * expBytes, nbytes: expBytes, _u8: u8, run: true };
      const qm = qmatFrom({ ok: true, u8: u8, by: { [subT.name]: subT } }, subT, null);
      if (!qm) return null;
      out[e] = hm ? hm.attach(qm, subT.name) : qm;
    }
    return out;
  };
  const _loadBlockSync = (m, cfg, i, D, H, H_kv, hd, W, N, F1, BIAS) => {
    const p = 'blk.' + i + '.';
    const hasFfnNorm = !!tens(m, p + 'ffn_norm.weight');
    const n1 = N(p + 'attn_norm'), n2 = hasFfnNorm ? N(p + 'ffn_norm') : N(p + 'post_attention_norm');
    if (!n1 || !n2) return null;
    const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
    const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
    const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
    const lqDim = H * lhd, lkvDim = lHkv * lhd;
    const b = { n1: n1, n1b: F1(p + 'attn_norm.bias', D), n2: n2, n2b: F1(p + 'ffn_norm.bias', D), swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
    const scIn = W(p + 'shortconv.in_proj');
    const ssmIn = W(p + 'ssm_in');
    const dnQkv = W(p + 'attn_qkv');
    const rwR = W(p + 'time_mix_receptance');
    if (rwR) {
      /* RWKV-6 / RWKV-7 純 RNN 層 (O(1) メモリ) */
      const rwK = W(p + 'time_mix_key'), rwV = W(p + 'time_mix_value'), rwO = W(p + 'time_mix_output');
      const rwDec = F1(p + 'time_mix_decay', D) || F1(p + 'time_mix_w0', D), rwFirst = F1(p + 'time_mix_first', D);
      const ckW = W(p + 'channel_mix_key'), cvW = W(p + 'channel_mix_value'), crW = W(p + 'channel_mix_receptance');
      if (!rwK || !rwV || !rwO || !ckW || !cvW || !crW) return null;
      b.rwkv = { rW: rwR, kW: rwK, vW: rwV, oW: rwO, decay: rwDec, first: rwFirst, ckW: ckW, cvW: cvW, crW: crW };
      b.kvDim = 0;
      return b;
    } else if (scIn) {
      const scConvT = tens(m, p + 'shortconv.conv.weight'), scOut = W(p + 'shortconv.out_proj');
      const scConv = scConvT ? toF32(m, scConvT) : null;
      if (!scConv || !scOut) return null;
      const K = Math.max(1, (scConv.length / D) | 0);
      b.shortconv = { inProj: scIn, conv: Float32Array.from(scConv), outProj: scOut, K: K, transposed: scConvT.shape.length === 2 && scConvT.shape[0] === K };
      b.kvDim = 0;
    } else if (ssmIn) {
      const ssmOut = W(p + 'ssm_out'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
      const ssmConv = ssmConvT ? toF32(m, ssmConvT) : null, ssmConvB = F1(p + 'ssm_conv1d.bias', 0);
      const dtBias = F1(p + 'ssm_dt.bias', 0), ssmA = F1(p + 'ssm_a', 0), ssmD = F1(p + 'ssm_d', 0), ssmNorm = F1(p + 'ssm_norm.weight', 0);
      if (!ssmOut || !ssmConv || !ssmA) return null;
      const dInner = cfg.ssmInnerSize || ssmOut.c;
      const dState = cfg.ssmStateSize || 128;
      const nHeads = ssmA.length;
      const nGroups = cfg.ssmGroupCount || 1;
      const dConv = (ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
      b.mamba2 = { inProj: ssmIn, conv: Float32Array.from(ssmConv), convBias: ssmConvB, dtBias: dtBias, ssmA: ssmA, ssmD: ssmD, norm: ssmNorm, outProj: ssmOut, dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, nGroups: nGroups, headDim: (dInner / nHeads) | 0 };
      b.kvDim = 0;
    } else if (dnQkv && tens(m, p + 'ssm_a')) {
      const ssmOut = W(p + 'ssm_out'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
      const ssmConv = ssmConvT ? toF32(m, ssmConvT) : null, ssmA = F1(p + 'ssm_a', 0), dtBias = F1(p + 'ssm_dt.bias', 0);
      const alphaW = W(p + 'ssm_alpha'), betaW = W(p + 'ssm_beta'), ssmNorm = F1(p + 'ssm_norm.weight', 0), gateW = W(p + 'attn_gate');
      if (!ssmOut || !ssmA) return null;
      const nHeads = ssmA.length, dOut = ssmOut.c, dv = (dOut / nHeads) | 0;
      const qkPerSide = (dnQkv.r - dOut) >> 1;
      const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
      const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
      const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
      b.deltanet = { qkv: dnQkv, conv: ssmConv ? Float32Array.from(ssmConv) : null, ssmA: ssmA, dtBias: dtBias, alpha: alphaW, beta: betaW, norm: ssmNorm, outProj: ssmOut, gate: gateW, nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv };
      b.kvDim = 0;
    } else if (dnQkv && !tens(m, p + 'ssm_a')) {
      /* GPT-2 / BERT 融合 QKV アテンション層 */
      b.qkv = dnQkv; b.qkvB = F1(p + 'attn_qkv.bias', dnQkv.r);
      b.o = W(p + 'attn_output'); b.ob = F1(p + 'attn_output.bias', D);
      if (!b.o) return null;
    } else {
      b.q = W(p + 'attn_q'); b.k = W(p + 'attn_k'); b.v = W(p + 'attn_v'); b.o = W(p + 'attn_output');
      const allowNoKv = cfg.sharedKvLayers > 0;
      if (!b.q || (!b.k && !allowNoKv) || !b.o) return null;
      if (!b.v && !cfg.vNorm && !allowNoKv) return null;
      const gW = W(p + 'attn_gate'); if (gW) b.attnGate = gW;
      const qb = BIAS(p + 'attn_q', lqDim), kb = BIAS(p + 'attn_k', lkvDim), vb = BIAS(p + 'attn_v', lkvDim), ob = BIAS(p + 'attn_output', D);
      if (qb === false || kb === false || vb === false || ob === false) return null;
      if (qb) b.qb = qb; if (kb) b.kb = kb; if (vb) b.vb = vb; if (ob) b.ob = ob;
      const qn = F1(p + 'attn_q_norm.weight', lhd), kn = F1(p + 'attn_k_norm.weight', lhd);
      if (qn) b.qn = qn; if (kn) b.kn = kn;
      const qDouble = b.q.r === lqDim * 2 && b.q.c === D;
      if (qDouble) b.qGateInterleaved = true;
      if ((!qDouble && b.q.r !== lqDim) || b.q.c !== D || (b.k && (b.k.r !== lkvDim || b.k.c !== D)) || (b.v && (b.v.r !== lkvDim || b.v.c !== D)) || b.o.r !== D || b.o.c !== lqDim) return null;
    }
    const router = W(p + 'ffn_gate_inp');
    if (router && router.c === D) {
      const nExp = cfg.expertCount || router.r, topK = Math.max(1, Math.min(nExp, cfg.expertUsed || 2)), experts = [];
      const gExpsT = tens(m, p + 'ffn_gate_exps.weight'), uExpsT = tens(m, p + 'ffn_up_exps.weight'), dExpsT = tens(m, p + 'ffn_down_exps.weight');
      if (gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3) {
        const gArr = _slice3DExps(m, gExpsT, null, nExp, null), uArr = _slice3DExps(m, uExpsT, null, nExp, null), dArr = _slice3DExps(m, dExpsT, null, nExp, null);
        if (!gArr || !uArr || !dArr) return null;
        for (let e = 0; e < nExp; e++) experts.push({ g: gArr[e], u: uArr[e], d: dArr[e] });
      } else {
        for (let e = 0; e < nExp; e++) {
          const eg = W(p + 'ffn_gate.' + e), eu = W(p + 'ffn_up.' + e), ed = W(p + 'ffn_down.' + e);
          if (!eg || !eu || !ed) return null;
          experts.push({ g: eg, u: eu, d: ed });
        }
      }
      const shg = W(p + 'ffn_gate_shexp'), shu = W(p + 'ffn_up_shexp'), shd = W(p + 'ffn_down_shexp');
      b.moe = { router: router, nExp: nExp, topK: topK, experts: experts, shared: (shg && shu && shd) ? { g: shg, u: shu, d: shd } : null };
    } else {
      b.g = W(p + 'ffn_gate'); b.u = W(p + 'ffn_up'); b.d = W(p + 'ffn_down');
      b.uB = F1(p + 'ffn_up.bias', 0); b.dB = F1(p + 'ffn_down.bias', D);
      if (!b.u || !b.d) return null;
      if (b.g && (b.g.c !== D || b.u.r !== b.g.r)) return null;
      if (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r) return null;
    }
    const pan = hasFfnNorm ? F1(p + 'post_attention_norm.weight', D) : null, pfn = F1(p + 'post_ffw_norm.weight', D), lsc = F1(p + 'layer_output_scale.weight', 1);
    if (pan) b.pan = pan; if (pfn) b.pfn = pfn; if (lsc) b.lsc = lsc[0];
    const pleGate = W(p + 'inp_gate'), pleProj = W(p + 'proj'), plePostNorm = F1(p + 'post_norm.weight', D);
    if (pleGate && pleProj) { b.pleGate = pleGate; b.pleProj = pleProj; if (plePostNorm) b.plePostNorm = plePostNorm; }
    return b;
  };
  const _parseHadamard = (m) => {
    const md = (m && m.meta) || {};
    const ver = numMeta(md['prism.hadamard.version'], 0);
    if (!ver) return null;
    const bs = numMeta(md['prism.hadamard.block_size'], 0) | 0;
    if (!bs || (bs & (bs - 1)) !== 0) return null;
    const wNames = new Set(Array.isArray(md['prism.hadamard.weight_names']) ? md['prism.hadamard.weight_names'] : []);
    const invNames = new Set(Array.isArray(md['prism.hadamard.inverse_weight_names']) ? md['prism.hadamard.inverse_weight_names'] : []);
    const signMap = Object.create(null);
    const widths = md['prism.hadamard.sign_widths'], vals = md['prism.hadamard.sign_values'];
    if (widths && vals) {
      let off = 0;
      for (let i = 0; i < widths.length; i++) {
        const w = widths[i] | 0;
        if (w > 0 && off + w <= vals.length) {
          const sv = new Int8Array(w);
          for (let j = 0; j < w; j++) sv[j] = vals[off + j] < 0 ? -1 : 1;
          signMap[w] = sv;
          off += w;
        }
      }
    }
    const gdnVGrouped = !!md['prism.hadamard.gdn_v_grouped'];
    const arch = typeof md['general.architecture'] === 'string' ? md['general.architecture'] : 'qwen35';
    const gdnNk = numMeta(md[arch + '.ssm.group_count'], 0) | 0;
    const gdnNv = numMeta(md[arch + '.ssm.time_step_rank'], 0) | 0;
    const attach = (qm, name) => {
      if (!qm) return qm;
      if (wNames.has(name) && (qm.c % bs) === 0) {
        let gdnPerm = null;
        if (gdnVGrouped && name.includes('.ssm_out.') && gdnNk > 0 && gdnNv > gdnNk && (gdnNv % gdnNk) === 0 && (qm.c % gdnNv) === 0) {
          gdnPerm = { hd: (qm.c / gdnNv) | 0, nk: gdnNk, rep: (gdnNv / gdnNk) | 0 };
        }
        qm.hdmd = { bs: bs, signs: signMap[qm.c] || null, gdnPerm: gdnPerm };
      }
      if (invNames.has(name) && (qm.c % bs) === 0) qm.hdmdInv = { bs: bs, signs: signMap[qm.c] || null };
      return qm;
    };
    return { bs: bs, attach: attach };
  };
  const load = (m, opts) => {
    if (!m || !m.ok) return bad('parse');
    try {
      const mt = metaOf(m), cfg = mt.cfg;
      if (!cfg) return bad('arch');
      const emb = tens(m, 'token_embd.weight'); if (!emb || emb.shape.length !== 2) return bad('shape:token_embd');
      const D = emb.shape[1];
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.hc_attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
      if (!L || L > 128) return bad('shape:blocks');
      const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H, hd = cfg.keyLen || (D / H);
      if (!Number.isInteger(hd) || hd % 2 || H % H_kv) return bad('shape:heads');
      const hm = _parseHadamard(m);
      const W = (n) => { const t = tens(m, n + '.weight'); if (!t) return null; const qm = qmatFrom(m, t, tens(m, n + '.scale')); return hm ? hm.attach(qm, t.name) : qm; };
      const N = (n) => { const t = tens(m, n + '.weight'); if (!t || t.n !== D) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const F1 = (n, len) => { const t = tens(m, n); if (!t || (len && t.n !== len)) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const BIAS = (n, len) => { const t = tens(m, n + '.bias'); if (!t) return null; if (t.n !== len) return false; const f = toF32(m, t); return f ? Float32Array.from(f) : false; };
      const hcDim = cfg.hcCount > 1 ? cfg.hcCount * D : 0;
      const hcHead = (hcDim > 0 && tens(m, 'output_hc_norm.weight')) ? { norm: F1('output_hc_norm.weight', hcDim), down: W('output_hc_down'), up: W('output_hc_up') } : null;
      const E = W('token_embd'), nf = hcHead ? null : N('output_norm'); if (!E || (!nf && !(hcHead && hcHead.norm && hcHead.down && hcHead.up))) return bad('weights');
      const O = tens(m, 'output.weight') ? W('output') : E;
      if (!O) return bad('weights:output');
      const blk = [];
      let FF = 0;
      for (let i = 0; i < L; i++) {
        const b = _loadBlockSync(m, cfg, i, D, H, H_kv, hd, W, N, F1, BIAS);
        if (!b) return bad('weights:blk.' + i);
        if (b.moe) { for (const ex of b.moe.experts) FF = Math.max(FF, ex.g.r); if (b.moe.shared) FF = Math.max(FF, b.moe.shared.g.r); }
        else if (b.rwkv) FF = Math.max(FF, b.rwkv.ckW.r);
        else if (b.u) FF = Math.max(FF, b.u.r);
        blk.push(b);
      }
      const ropeFreqs = F1('rope_freqs.weight', 0);
      const pleE = W('per_layer_token_embd'), pleProj = W('per_layer_model_proj'), pleNorm = F1('per_layer_proj_norm.weight', 0);
      const extras = { hcHead: hcHead, nfB: F1('output_norm.bias', D), posEmb: F1('position_embd.weight', 0), embNormW: F1('token_embd_norm.weight', D), embNormB: F1('token_embd_norm.bias', D), pleE: pleE, pleProj: pleProj, pleNorm: pleNorm };
      return _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, extras);
    } catch (e) { return bad('error'); }
  };
  /* ---- 2GB 超モデル用ストリーミング非同期ローダ (parseStream の結果からテンソル単位で読み込み、単一 ArrayBuffer 上限を回避) ---- */
  const loadStream = async (m, opts) => {
    if (!m || !m.ok) return bad('parse');
    if (!m.streaming || typeof m.readTensor !== 'function') return load(m, opts);
    try {
      const mt = metaOf(m), cfg = mt.cfg;
      if (!cfg) return bad('arch');
      const emb = tens(m, 'token_embd.weight'); if (!emb || emb.shape.length !== 2) return bad('shape:token_embd');
      const D = emb.shape[1];
      let L = 0; while ((tens(m, 'blk.' + L + '.attn_norm.weight') || tens(m, 'blk.' + L + '.hc_attn_norm.weight') || tens(m, 'blk.' + L + '.attn_q.weight')) && !tens(m, 'blk.' + L + '.nextn.eh_proj.weight')) L++;
      if (!L || L > 128) return bad('shape:blocks');
      const H = cfg.heads || Math.max(1, D >> 5), H_kv = cfg.kvHeads || H, hd = cfg.keyLen || (D / H);
      if (!Number.isInteger(hd) || hd % 2 || H % H_kv) return bad('shape:heads');
      const hm = _parseHadamard(m);
      const readW = async (n) => {
        const t = tens(m, n + '.weight'); if (!t) return null;
        const raw = await m.readTensor(t.name); if (!raw) return null;
        const st = tens(m, n + '.scale');
        const tmpBy = {};
        const tLoc = Object.assign({}, t, { off: 0, _u8: raw });
        tmpBy[t.name] = tLoc;
        let stLoc = null;
        if (st) {
          const sRaw = await m.readTensor(st.name);
          if (sRaw) { stLoc = Object.assign({}, st, { off: 0, _u8: sRaw }); tmpBy[st.name] = stLoc; }
        }
        const qm = qmatFrom({ ok: true, u8: raw, by: tmpBy, _ownedRaw: true }, tLoc, stLoc);
        return hm ? hm.attach(qm, t.name) : qm;
      };
      const readF1 = async (name, len) => {
        const t = tens(m, name); if (!t || (len && t.n !== len)) return null;
        const f = await m.readTensorF32(t.name);
        return f ? Float32Array.from(f) : null;
      };
      const readN = (n) => readF1(n + '.weight', D);
      const readBias = async (n, len) => {
        const t = tens(m, n + '.bias'); if (!t) return null;
        if (t.n !== len) return false;
        const f = await m.readTensorF32(t.name);
        return f ? Float32Array.from(f) : false;
      };
      const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
      const paintYield = () => new Promise((r) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(() => r()) : setTimeout(r, 0)));
      const totalFileBytes = (m.source && m.source.byteLength) || 0;
      const pleTableBytes = (tens(m, 'per_layer_token_embd.weight') && tens(m, 'per_layer_token_embd.weight').nbytes) || 0;
      const hasSepOut = !!tens(m, 'output.weight');
      const streamEmb = !!(m.source && hasSepOut && emb.nbytes > 32 * 1024 * 1024);
      let totalExpBytes = 0;
      for (let ti = 0; ti < (m.tensors ? m.tensors.length : 0); ti++) {
        const tt = m.tensors[ti];
        if (tt && tt.shape && tt.shape.length === 3 && tt.name.endsWith('_exps.weight')) totalExpBytes += (tt.nbytes || 0);
      }
      const sparseExperts = !!(m.source && cfg.expertCount >= 32 && totalExpBytes > 256 * 1024 * 1024 && !(opts && opts.eagerExperts === true));
      const effModelBytes = Math.max(0, totalFileBytes - pleTableBytes - (streamEmb ? emb.nbytes : 0) - (sparseExperts ? totalExpBytes : 0));
      const devMemGB = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 0;
      const lazyThreshold = devMemGB >= 8 ? 2560 * 1024 * 1024 : 1536 * 1024 * 1024;
      const streamGpu = (opts && opts.gpu && opts.gpu.kind === 'webgpu' && typeof opts.gpu.preuploadWeight === 'function') ? opts.gpu : null;
      const gpuOffloadLayers = !!(streamGpu && isBrowser && effModelBytes > lazyThreshold && effModelBytes <= 24 * 1024 * 1024 * 1024 && !(opts && opts.lazyLayers === true));
      const lazyLayers = (opts && opts.lazyLayers !== undefined) ? !!opts.lazyLayers : (!gpuOffloadLayers && isBrowser && effModelBytes > lazyThreshold);
      const hcDim = cfg.hcCount > 1 ? cfg.hcCount * D : 0;
      const hasHcHead = hcDim > 0 && !!tens(m, 'output_hc_norm.weight');
      let E = null;
      if (streamEmb) {
        /* 巨大 token_embd (例: 1GB F16 / 278MB PTQ1_0) は RAM に展開せず 1トークン 1行のみゼロRAM直読み */
        const embRowB = emb.nbytes / emb.shape[0];
        const embSubT = { name: emb.name, dtype: emb.dtype, shape: [1, D], n: D, off: 0, nbytes: embRowB, _u8: null, run: true };
        const embWrap = { ok: true, u8: null, by: { [emb.name]: embSubT }, _ownedRaw: true };
        const embReadRow = async (tokId, outF64) => {
          const raw = await m.source.readSlice(emb.off + tokId * embRowB, embRowB);
          embSubT._u8 = raw; embWrap.u8 = raw;
          const qm = qmatFrom(embWrap, embSubT, null);
          if (qm) { if (hm) hm.attach(qm, emb.name); rowOf(qm, 0, outF64); }
        };
        E = { k: 'stream', r: emb.shape[0], c: D, _readRow: embReadRow };
      }
      const [eLoaded, nf, hcHeadNorm, hcHeadDown, hcHeadUp] = await Promise.all([
        streamEmb ? null : readW('token_embd'),
        hasHcHead ? null : readN('output_norm'),
        hasHcHead ? readF1('output_hc_norm.weight', hcDim) : null,
        hasHcHead ? readW('output_hc_down') : null,
        hasHcHead ? readW('output_hc_up') : null
      ]);
      if (!streamEmb) E = eLoaded;
      const hcHead = hasHcHead ? { norm: hcHeadNorm, down: hcHeadDown, up: hcHeadUp } : null;
      if (!E || (!nf && !(hcHead && hcHead.norm && hcHead.down && hcHead.up))) return bad('weights');
      if (isBrowser) await paintYield();
      const O = hasSepOut ? await readW('output') : E;
      if (!O) return bad('weights:output');
      if (isBrowser) await paintYield();
      const loadOneLayer = async (i) => {
        const p = 'blk.' + i + '.';
        const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
        const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
        const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
        const lqDim = H * lhd, lkvDim = lHkv * lhd;
        const hasHc = hcDim > 0 && !!tens(m, p + 'hc_attn_norm.weight');
        const hasFfnNorm = !!tens(m, p + 'ffn_norm.weight');
        const [n1, n2, scIn, ssmIn, dnQkv, dnQkvGate] = await Promise.all([
          hasHc ? null : readN(p + 'attn_norm'),
          hasHc ? null : (hasFfnNorm ? readN(p + 'ffn_norm') : readN(p + 'post_attention_norm')),
          readW(p + 'shortconv.in_proj'),
          readW(p + 'ssm_in'),
          readW(p + 'attn_qkv'),
          readW(p + 'attn_qkv_gate')
        ]);
        const b = { n1: n1, n2: n2, swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
        if (hasHc) {
          const [haN, haDI, haD, haI, haU, hfN, hfDI, hfD, hfI, hfU] = await Promise.all([
            readF1(p + 'hc_attn_norm.weight', hcDim), readW(p + 'hc_attn_down_inject'), readW(p + 'hc_attn_down'), readW(p + 'hc_attn_inject'), readW(p + 'hc_attn_up'),
            readF1(p + 'hc_ffn_norm.weight', hcDim), readW(p + 'hc_ffn_down_inject'), readW(p + 'hc_ffn_down'), readW(p + 'hc_ffn_inject'), readW(p + 'hc_ffn_up')
          ]);
          if (!haN || !haU || (!haDI && (!haD || !haI)) || !hfN || !hfU || (!hfDI && (!hfD || !hfI))) return bad('weights:' + p + 'hc');
          b.hcAttn = { norm: haN, downInject: haDI, down: haD, inject: haI, up: haU };
          b.hcFfn = { norm: hfN, downInject: hfDI, down: hfD, inject: hfI, up: hfU };
        } else if (!b.n1 || !b.n2) return bad('weights:' + p);
        if (tens(m, p + 'ple_key.weight')) {
          const [pk, pv, pnk, pnq, pnc, pconv] = await Promise.all([
            readW(p + 'ple_key'), readW(p + 'ple_value'),
            readF1(p + 'ple_norm_key.weight', hcDim), readF1(p + 'ple_norm_query.weight', hcDim),
            readF1(p + 'ple_norm_conv.weight', hcDim), readF1(p + 'ple_conv1d.weight', 0)
          ]);
          if (pk && pv && pnk && pnq && pnc && pconv) {
            b.q4Ple = { key: pk, val: pv, normKey: pnk, normQuery: pnq, normConv: pnc, conv: pconv, kern: cfg.pleConvKernel || 4, dil: cfg.pleNgramSize || 3 };
          }
        }
        let layerFF = 0;
        if (scIn) {
          const scConvT = tens(m, p + 'shortconv.conv.weight');
          const [scConv, scOut] = await Promise.all([scConvT ? readF1(scConvT.name, 0) : null, readW(p + 'shortconv.out_proj')]);
          if (!scConv || !scOut) return bad('weights:' + p + 'shortconv');
          const K = Math.max(1, (scConv.length / D) | 0);
          b.shortconv = { inProj: scIn, conv: scConv, outProj: scOut, K: K, transposed: scConvT.shape.length === 2 && scConvT.shape[0] === K };
          b.kvDim = 0;
        } else if (ssmIn) {
          const ssmConvT = tens(m, p + 'ssm_conv1d.weight');
          const [ssmOut, ssmConv, ssmConvB, dtBias, ssmA, ssmD, ssmNorm] = await Promise.all([
            readW(p + 'ssm_out'), ssmConvT ? readF1(ssmConvT.name, 0) : null, readF1(p + 'ssm_conv1d.bias', 0),
            readF1(p + 'ssm_dt.bias', 0), readF1(p + 'ssm_a', 0), readF1(p + 'ssm_d', 0), readF1(p + 'ssm_norm.weight', 0)
          ]);
          if (!ssmOut || !ssmConv || !ssmA) return bad('weights:' + p + 'mamba2');
          const dInner = cfg.ssmInnerSize || ssmOut.c, dState = cfg.ssmStateSize || 128, nHeads = ssmA.length, nGroups = cfg.ssmGroupCount || 1;
          const dConv = (ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
          b.mamba2 = { inProj: ssmIn, conv: ssmConv, convBias: ssmConvB, dtBias: dtBias, ssmA: ssmA, ssmD: ssmD, norm: ssmNorm, outProj: ssmOut, dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, nGroups: nGroups, headDim: (dInner / nHeads) | 0 };
          b.kvDim = 0;
        } else if ((dnQkv || dnQkvGate) && tens(m, p + 'ssm_a')) {
          const ssmConvT = tens(m, p + 'ssm_conv1d.weight');
          const [ssmOut, ssmConv, ssmA, dtBias, alphaW, betaW, betaAlphaW, ssmNorm, gateW] = await Promise.all([
            readW(p + 'ssm_out'), ssmConvT ? readF1(ssmConvT.name, 0) : null, readF1(p + 'ssm_a', 0), readF1(p + 'ssm_dt.bias', 0),
            readW(p + 'ssm_alpha'), readW(p + 'ssm_beta'), readW(p + 'ssm_beta_alpha'), readF1(p + 'ssm_norm.weight', 0), readW(p + 'attn_gate')
          ]);
          if (!ssmOut || !ssmA) return bad('weights:' + p + 'deltanet');
          const nHeads = ssmA.length, dOut = ssmOut.c, dv = (dOut / nHeads) | 0;
          const qkvDim = dnQkvGate ? (dnQkvGate.r - dOut) : dnQkv.r;
          const qkPerSide = (qkvDim - dOut) >> 1;
          const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
          const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
          const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
          b.deltanet = { qkv: dnQkv, qkvz: dnQkvGate, qkvDim: qkvDim, conv: ssmConv, ssmA: ssmA, dtBias: dtBias, alpha: alphaW, beta: betaW, betaAlpha: betaAlphaW, norm: ssmNorm, outProj: ssmOut, gate: gateW, sigmoidGate: !!(dnQkvGate || cfg.arch === 'qwen4exp'), nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv };
          b.kvDim = 0;
        } else {
          const [bq, bk, bv, bo, gW, qb, kb, vb, ob, qn, kn] = await Promise.all([
            readW(p + 'attn_q'), readW(p + 'attn_k'), readW(p + 'attn_v'), readW(p + 'attn_output'),
            readW(p + 'attn_gate'), readBias(p + 'attn_q', lqDim), readBias(p + 'attn_k', lkvDim),
            readBias(p + 'attn_v', lkvDim), readBias(p + 'attn_output', D),
            readF1(p + 'attn_q_norm.weight', lhd), readF1(p + 'attn_k_norm.weight', lhd)
          ]);
          b.q = bq; b.k = bk; b.v = bv; b.o = bo;
          const allowNoKv = cfg.sharedKvLayers > 0;
          if (!b.q || (!b.k && !allowNoKv) || !b.o) return bad('weights:' + p);
          if (!b.v && !cfg.vNorm && !allowNoKv) return bad('weights:' + p + 'v');
          if (gW) b.attnGate = gW;
          if (qb === false || kb === false || vb === false || ob === false) return bad('shape:' + p + 'bias');
          if (qb) b.qb = qb; if (kb) b.kb = kb; if (vb) b.vb = vb; if (ob) b.ob = ob;
          if (qn) b.qn = qn; if (kn) b.kn = kn;
          const qDouble = b.q.r === lqDim * 2 && b.q.c === D;
          if (qDouble) b.qGateInterleaved = true;
          if ((!qDouble && b.q.r !== lqDim) || b.q.c !== D || (b.k && (b.k.r !== lkvDim || b.k.c !== D)) || (b.v && (b.v.r !== lkvDim || b.v.c !== D)) || b.o.r !== D || b.o.c !== lqDim) return bad('shape:' + p + 'attn');
        }
        const router = await readW(p + 'ffn_gate_inp');
        if (router && router.c === D) {
          const nExp = cfg.expertCount || router.r, topK = Math.max(1, Math.min(nExp, cfg.expertUsed || 2)), experts = [];
          const gExpsT = tens(m, p + 'ffn_gate_exps.weight'), uExpsT = tens(m, p + 'ffn_up_exps.weight'), dExpsT = tens(m, p + 'ffn_down_exps.weight');
          let lazyExps = null;
          if (sparseExperts && gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3 && gExpsT.shape[0] === nExp) {
            layerFF = Math.max(layerFF, gExpsT.shape[1]);
            lazyExps = {
              gT: gExpsT, uT: uExpsT, dT: dExpsT,
              gExpBytes: gExpsT.nbytes / nExp, uExpBytes: uExpsT.nbytes / nExp, dExpBytes: dExpsT.nbytes / nExp,
              source: m.source, hm: hm, cache: new Map(), maxCache: (opts && opts.lowMem) ? 8 : (devMemGB > 0 && devMemGB <= 4 ? 12 : (devMemGB > 0 && devMemGB <= 8 ? 24 : 48)), lowMem: !!(opts && opts.lowMem)
            };
          } else if (gExpsT && uExpsT && dExpsT && gExpsT.shape.length === 3) {
            const [gRaw, uRaw, dRaw] = await Promise.all([m.readTensor(gExpsT.name), m.readTensor(uExpsT.name), m.readTensor(dExpsT.name)]);
            const gArr = gRaw ? _slice3DExps(m, gExpsT, gRaw, nExp, hm) : null;
            const uArr = uRaw ? _slice3DExps(m, uExpsT, uRaw, nExp, hm) : null;
            const dArr = dRaw ? _slice3DExps(m, dExpsT, dRaw, nExp, hm) : null;
            if (!gArr || !uArr || !dArr) return bad('weights:' + p + 'exps');
            for (let e = 0; e < nExp; e++) { layerFF = Math.max(layerFF, gArr[e].r); experts.push({ g: gArr[e], u: uArr[e], d: dArr[e] }); }
          } else {
            for (let e = 0; e < nExp; e++) {
              const [eg, eu, ed] = await Promise.all([readW(p + 'ffn_gate.' + e), readW(p + 'ffn_up.' + e), readW(p + 'ffn_down.' + e)]);
              if (!eg || !eu || !ed) return bad('weights:' + p + 'expert.' + e);
              layerFF = Math.max(layerFF, eg.r); experts.push({ g: eg, u: eu, d: ed });
            }
          }
          const [shg, shu, shd, shGateW] = await Promise.all([readW(p + 'ffn_gate_shexp'), readW(p + 'ffn_up_shexp'), readW(p + 'ffn_down_shexp'), readF1(p + 'ffn_gate_inp_shexp.weight', D)]);
          b.moe = { router: router, nExp: nExp, topK: topK, experts: experts, lazyExps: lazyExps, shared: (shg && shu && shd) ? { g: shg, u: shu, d: shd, gateW: shGateW } : null };
          if (shg) layerFF = Math.max(layerFF, shg.r);
        } else {
          const [bg, bu, bd] = await Promise.all([readW(p + 'ffn_gate'), readW(p + 'ffn_up'), readW(p + 'ffn_down')]);
          b.g = bg; b.u = bu; b.d = bd;
          if (!b.u || !b.d) return bad('weights:' + p + 'ffn');
          layerFF = Math.max(layerFF, b.u.r);
          if (b.g && (b.g.c !== D || b.u.r !== b.g.r)) return bad('shape:' + p + 'ffn');
          if (b.u.c !== D || b.d.r !== D || b.d.c !== b.u.r) return bad('shape:' + p + 'ffn');
        }
        const [pan, pfn, lsc, pleGate, pleProj, plePostNorm] = await Promise.all([
          hasFfnNorm ? readF1(p + 'post_attention_norm.weight', D) : null,
          readF1(p + 'post_ffw_norm.weight', D),
          readF1(p + 'layer_output_scale.weight', 1),
          readW(p + 'inp_gate'),
          readW(p + 'proj'),
          readF1(p + 'post_norm.weight', D)
        ]);
        if (pan) b.pan = pan; if (pfn) b.pfn = pfn; if (lsc) b.lsc = lsc[0];
        if (pleGate && pleProj) { b.pleGate = pleGate; b.pleProj = pleProj; if (plePostNorm) b.plePostNorm = plePostNorm; }
        b._ff = layerFF;
        return b;
      };
      const blk = [];
      let FF = 0;
      const onProg = opts && typeof opts.onProgress === 'function' ? opts.onProgress : null;
      if (lazyLayers) {
        /* 2GB超ブラウザ省メモリモード: 各層の重みは推論時に File.slice() で1層ずつ先読み・解放 */
        for (let i = 0; i < L; i++) {
          const p = 'blk.' + i + '.';
          const swa = !!(cfg.swaPattern && cfg.swaPattern[i]);
          const lhd = (swa && cfg.keyLenSwa) ? cfg.keyLenSwa : hd;
          const lHkv = (cfg.kvHeadsArr && cfg.kvHeadsArr[i] > 0) ? cfg.kvHeadsArr[i] : H_kv;
          const lqDim = H * lhd, lkvDim = lHkv * lhd;
          const stub = { _lazy: true, swa: swa, hd: lhd, H_kv: lHkv, qDim: lqDim, kvDim: lkvDim, win: swa ? (cfg.slidingWindow || 0) : 0 };
          if (tens(m, p + 'shortconv.in_proj.weight')) {
            const scInT = tens(m, p + 'shortconv.in_proj.weight'), scConvT = tens(m, p + 'shortconv.conv.weight'), scOutT = tens(m, p + 'shortconv.out_proj.weight');
            stub.shortconv = { K: scConvT ? Math.max(1, (scConvT.n / D) | 0) : 4, inProj: { r: scInT.shape[0], c: scInT.shape[1] }, outProj: scOutT ? { r: scOutT.shape[0], c: scOutT.shape[1] } : { r: D, c: D } };
            stub.kvDim = 0;
          } else if (tens(m, p + 'ssm_in.weight')) {
            const ssmInT = tens(m, p + 'ssm_in.weight'), ssmOutT = tens(m, p + 'ssm_out.weight'), ssmAT = tens(m, p + 'ssm_a'), ssmConvT = tens(m, p + 'ssm_conv1d.weight');
            const dInner = cfg.ssmInnerSize || (ssmOutT ? ssmOutT.shape[1] : D), dState = cfg.ssmStateSize || 128, nHeads = ssmAT ? ssmAT.n : H;
            const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
            stub.mamba2 = { dInner: dInner, dState: dState, dConv: dConv, nHeads: nHeads, headDim: (dInner / nHeads) | 0, inProj: { r: ssmInT.shape[0], c: ssmInT.shape[1] }, outProj: ssmOutT ? { r: ssmOutT.shape[0], c: ssmOutT.shape[1] } : { r: D, c: dInner } };
            stub.kvDim = 0;
          } else if ((tens(m, p + 'attn_qkv.weight') || tens(m, p + 'attn_qkv_gate.weight')) && tens(m, p + 'ssm_a')) {
            const dnQkvT = tens(m, p + 'attn_qkv.weight'), dnQkvGateT = tens(m, p + 'attn_qkv_gate.weight');
            const ssmOutT = tens(m, p + 'ssm_out.weight'), ssmAT = tens(m, p + 'ssm_a'), ssmConvT = tens(m, p + 'ssm_conv1d.weight'), gateT = tens(m, p + 'attn_gate.weight'), baT = tens(m, p + 'ssm_beta_alpha.weight');
            const nHeads = ssmAT.n, dOut = ssmOutT ? ssmOutT.shape[1] : D, dv = (dOut / nHeads) | 0;
            const qkvDim = dnQkvGateT ? (dnQkvGateT.shape[0] - dOut) : dnQkvT.shape[0];
            const qkPerSide = (qkvDim - dOut) >> 1;
            const dk = (cfg.ssmStateSize && qkPerSide % cfg.ssmStateSize === 0) ? cfg.ssmStateSize : Math.max(1, (qkPerSide / nHeads) | 0);
            const nKHeads = Math.max(1, (qkPerSide / dk) | 0);
            const dConv = (ssmConvT && ssmConvT.shape.length === 2 ? Math.min(ssmConvT.shape[0], ssmConvT.shape[1]) : cfg.ssmConvKernel) || 4;
            stub.deltanet = { nHeads: nHeads, nKHeads: nKHeads, dk: dk, dv: dv, dConv: dConv, qkvDim: qkvDim, qkv: dnQkvT ? { r: dnQkvT.shape[0], c: dnQkvT.shape[1] } : null, qkvz: dnQkvGateT ? { r: dnQkvGateT.shape[0], c: dnQkvGateT.shape[1] } : null, betaAlpha: baT ? { r: baT.shape[0], c: baT.shape[1] } : null, outProj: { r: ssmOutT ? ssmOutT.shape[0] : D, c: dOut }, gate: gateT ? { r: gateT.shape[0], c: gateT.shape[1] } : null };
            stub.kvDim = 0;
          }
          const gT = tens(m, p + 'ffn_gate.weight') || tens(m, p + 'ffn_gate.0.weight') || tens(m, p + 'ffn_gate_exps.weight');
          if (gT) {
            if (gT.shape.length === 2) FF = Math.max(FF, gT.shape[0]);
            else if (gT.shape.length === 3) FF = Math.max(FF, gT.shape[1]);
          }
          blk.push(stub);
        }
        if (onProg) onProg({ layer: L, totalLayers: L, pct: 100 });
        const [ropeFreqs, pleProj, pleNorm] = await Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
        const pleET = tens(m, 'per_layer_token_embd.weight');
        const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? async (tokId, outF64) => {
          const rowB = pleET.nbytes / pleET.shape[0];
          const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
          const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: raw, run: true };
          const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
          if (qm) rowOf(qm, 0, outF64);
        } : null;
        const outM = _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { hcHead: hcHead, pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm });
        if (outM.ok) {
          const estPerLayer = Math.max(1, totalFileBytes / Math.max(1, L));
          const ramB = (limits().ramBudget) || (devMemGB >= 8 ? 2048 * 1024 * 1024 : 512 * 1024 * 1024);
          const pinBudget = Math.max(384 * 1024 * 1024, Math.min(3200 * 1024 * 1024, Math.floor(ramB * 0.45)));
          const pinnedLayers = Math.max(0, Math.min(L, Math.floor(pinBudget / estPerLayer)));
          const pinCache = new Array(pinnedLayers);
          outM._lazyLayers = true;
          outM._pinnedLayers = pinnedLayers;
          outM._loadLayer = async (li) => {
            if (li < pinnedLayers && pinCache[li]) return pinCache[li];
            const loadedL = await loadOneLayer(li);
            if (loadedL && loadedL.ok !== false && outM.kvSrcMap && outM.kvSrcMap[li] >= 0) loadedL.kvSrc = outM.kvSrcMap[li];
            if (li < pinnedLayers && loadedL && loadedL.ok !== false) pinCache[li] = loadedL;
            return loadedL;
          };
        }
        return outM;
      }
      let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
      const _offloadLayerToGpu = (b) => {
        if (!gpuOffloadLayers || !streamGpu || !b) return;
        const up = (W) => { if (W && _isGpuMat(W) && streamGpu.preuploadWeight(W)) { W.raw = null; W.q = null; W.s = null; W.w = null; W._gpuOnly = true; } };
        up(b.q); up(b.k); up(b.v); up(b.o); up(b.attnGate); up(b.g); up(b.u); up(b.d); up(b.pleGate); up(b.pleProj);
        if (b.hcAttn) { up(b.hcAttn.downInject); up(b.hcAttn.down); up(b.hcAttn.inject); up(b.hcAttn.up); }
        if (b.hcFfn) { up(b.hcFfn.downInject); up(b.hcFfn.down); up(b.hcFfn.inject); up(b.hcFfn.up); }
        if (b.q4Ple) { up(b.q4Ple.key); up(b.q4Ple.val); }
        if (b.deltanet) { up(b.deltanet.qkv); up(b.deltanet.qkvz); up(b.deltanet.outProj); up(b.deltanet.gate); up(b.deltanet.alpha); up(b.deltanet.beta); up(b.deltanet.betaAlpha); }
        if (b.shortconv) { up(b.shortconv.inProj); up(b.shortconv.outProj); }
        if (b.mamba2) { up(b.mamba2.inProj); up(b.mamba2.outProj); }
        if (b.moe) {
          up(b.moe.router);
          if (b.moe.shared) { up(b.moe.shared.g); up(b.moe.shared.u); up(b.moe.shared.d); }
        }
      };
      if (gpuOffloadLayers && streamGpu) {
        streamGpu.preuploadWeight(O);
        if (O !== E && _isGpuMat(O)) { O.raw = null; O.q = null; O.s = null; O.w = null; O._gpuOnly = true; }
        if (hcHead) {
          if (hcHead.down && _isGpuMat(hcHead.down) && streamGpu.preuploadWeight(hcHead.down)) { hcHead.down.raw = null; hcHead.down.q = null; hcHead.down.s = null; hcHead.down.w = null; hcHead.down._gpuOnly = true; }
          if (hcHead.up && _isGpuMat(hcHead.up) && streamGpu.preuploadWeight(hcHead.up)) { hcHead.up.raw = null; hcHead.up.q = null; hcHead.up.s = null; hcHead.up.w = null; hcHead.up._gpuOnly = true; }
        }
      }
      const auxP = Promise.all([readF1('rope_freqs.weight', 0), readW('per_layer_model_proj'), readF1('per_layer_proj_norm.weight', 0)]);
      let nextLayerP = L > 0 ? loadOneLayer(0) : null;
      for (let i = 0; i < L; i++) {
        if (opts && typeof opts.isAborted === 'function' && opts.isAborted()) {
          if (streamGpu && typeof streamGpu.clearCache === 'function') streamGpu.clearCache();
          return bad('aborted');
        }
        const b = await nextLayerP;
        nextLayerP = (i + 1 < L) ? loadOneLayer(i + 1) : null;
        if (!b || b.ok === false) return b || bad('weights:blk.' + i);
        _offloadLayerToGpu(b);
        FF = Math.max(FF, b._ff || 0);
        blk.push(b);
        if (onProg) onProg({ layer: i + 1, totalLayers: L, pct: Math.round(((i + 1) * 100) / L) });
        if (isBrowser) {
          const now = typeof performance !== 'undefined' ? performance.now() : 0;
          if (!lastYield || now - lastYield >= 60) { await paintYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
        }
      }
      const [ropeFreqs, pleProj, pleNorm] = await auxP;
      if (gpuOffloadLayers && streamGpu && pleProj && _isGpuMat(pleProj) && streamGpu.preuploadWeight(pleProj)) {
        pleProj.raw = null; pleProj.q = null; pleProj.s = null; pleProj.w = null; pleProj._gpuOnly = true;
      }
      const pleET = tens(m, 'per_layer_token_embd.weight');
      const pleReadRow = (pleET && pleET.shape.length === 2 && m.source) ? (() => {
        const rowB = pleET.nbytes / pleET.shape[0];
        const subT = { name: pleET.name, dtype: pleET.dtype, shape: [1, pleET.shape[1]], n: pleET.shape[1], off: 0, nbytes: rowB, _u8: null, run: true };
        const wrap = { ok: true, u8: null, by: { [pleET.name]: subT }, _ownedRaw: true };
        return async (tokId, outF64) => {
          const raw = await m.source.readSlice(pleET.off + tokId * rowB, rowB);
          subT._u8 = raw; wrap.u8 = raw;
          const qm = qmatFrom(wrap, subT, null);
          if (qm) rowOf(qm, 0, outF64);
        };
      })() : null;
      return _finalizeModel(m, mt, cfg, opts, E, O, nf, blk, FF, ropeFreqs, { hcHead: hcHead, pleReadRow: pleReadRow, pleProj: pleProj, pleNorm: pleNorm });
    } catch (e) { return bad('error'); }
  };

  /* ---- 1 回の 会話の 控え(KV: f32 / f16 / q8 量子化 + Attention Sink + 層別 KV 次元対応)と 一歩 ---- */
  const session = (M, opt) => {
    opt = opt || {};
    const D = M.D, qD = M.maxQDim || D, kvD = M.maxKvDim || M.kvDim || D, F = M.FF, ctx = M.ctx;
    const kvQuant = (opt.kvQuant === 'f16' || opt.kvQuant === 'q8') ? opt.kvQuant : 'f32';
    const sink = opt.attentionSink ? Math.max(0, Math.min(opt.attentionSink | 0, ctx - 2)) : 0;
    const hasGate = M.blk.some((bl) => bl && bl.attnGate);
    const S = { M: M, pos: 0, seen: 0, sink: sink, steering: opt.steering || null, kvQuant: kvQuant, x: new Float64Array(D), h: new Float64Array(D), q: new Float64Array(qD), k: new Float64Array(kvD), v: new Float64Array(kvD), a: new Float64Array(qD), ag: hasGate ? new Float64Array(qD) : null, t: new Float64Array(D),
      g: new Float64Array(F), u: new Float64Array(F), sc: new Float64Array(ctx), logits: new Float32Array(M.V), K: [], Vc: [], Ks: kvQuant === 'q8' ? [] : null, Vs: kvQuant === 'q8' ? [] : null, rec: [] };
    for (let l = 0; l < M.L; l++) {
      const bl = M.blk[l];
      const lkv = (bl && bl.kvDim !== undefined) ? bl.kvDim : (M.kvDim || D);
      if (lkv > 0) {
        if (kvQuant === 'f16') { S.K.push(new Uint16Array(ctx * lkv)); S.Vc.push(new Uint16Array(ctx * lkv)); }
        else if (kvQuant === 'q8') { S.K.push(new Int8Array(ctx * lkv)); S.Vc.push(new Int8Array(ctx * lkv)); S.Ks.push(new Float32Array(ctx)); S.Vs.push(new Float32Array(ctx)); }
        else { S.K.push(new Float32Array(ctx * lkv)); S.Vc.push(new Float32Array(ctx * lkv)); }
      } else {
        S.K.push(null); S.Vc.push(null);
        if (kvQuant === 'q8') { S.Ks.push(null); S.Vs.push(null); }
      }
      if (bl && bl.shortconv) {
        S.rec.push({ kind: 'shortconv', hist: new Float64Array(Math.max(1, bl.shortconv.K - 1) * D), proj: new Float64Array(bl.shortconv.inProj.r), y: new Float64Array(D) });
      } else if (bl && bl.mamba2) {
        const mb = bl.mamba2, dConvDim = mb.dInner + 2 * mb.nGroups * mb.dState;
        S.rec.push({ kind: 'mamba2', convHist: new Float64Array(Math.max(1, mb.dConv - 1) * dConvDim), hState: new Float64Array(mb.nHeads * mb.headDim * mb.dState), u: new Float64Array(mb.inProj.r), xbc: new Float64Array(dConvDim), y: new Float64Array(mb.dInner) });
      } else if (bl && bl.deltanet) {
        const dn = bl.deltanet, qkvDim = dn.qkvDim || (dn.qkv ? dn.qkv.r : 0);
        S.rec.push({ kind: 'deltanet', convHist: new Float64Array(Math.max(1, dn.dConv - 1) * qkvDim), hState: new Float64Array(dn.nHeads * dn.dk * dn.dv), qkv: new Float64Array(qkvDim), qkvz: dn.qkvz ? new Float64Array(dn.qkvz.r) : null, qkvC: new Float64Array(qkvDim), alpha: new Float64Array(dn.nHeads), beta: new Float64Array(dn.nHeads), ba: dn.betaAlpha ? new Float64Array(dn.betaAlpha.r) : null, y: new Float64Array(dn.outProj.c), gBuf: (dn.gate || dn.qkvz) ? new Float64Array(dn.outProj.c) : null });
      } else if (bl && bl.rwkv) {
        const rw = bl.rwkv;
        S.rec.push({ kind: 'rwkv', prevX: new Float64Array(D), prevC: new Float64Array(D), wkvNum: new Float64Array(D), wkvDen: new Float64Array(D), r: new Float64Array(D), k: new Float64Array(D), v: new Float64Array(D), wkv: new Float64Array(D), ck: new Float64Array(rw.ckW.r) });
      } else {
        S.rec.push(null);
      }
    }
    if (M.hcCount > 1) {
      const hc = M.hcCount, hcDim = hc * D, hcLr = M.hcLowRank || 256;
      S.resHc = new Float64Array(hcDim);
      S._hcXn = new Float64Array(hcDim);
      S._hcLoInj = new Float64Array(hcLr + hc);
      S._hcLo = new Float64Array(hcLr);
      S._hcGate = new Float64Array(hcDim);
      S._hcInj = new Float64Array(hc);
    }
    if (M.q4Ple) {
      const qp = M.q4Ple, hcDim = Math.max(1, M.hcCount || 1) * D, hist = (qp.convKernel - 1) * qp.ngramSize;
      S.plePrevToks = new Int32Array(Math.max(1, qp.ngramSize - 1)).fill(-1);
      S.pleEmb = new Float64Array(qp.nHeads * qp.headDim);
      S.pleConvHist = new Float64Array(Math.max(1, hist) * hcDim);
      S._pleKey = new Float64Array(hcDim);
      S._pleVal = new Float64Array(D);
      S._pleQ = new Float64Array(hcDim);
      S._pleGated = new Float64Array(hcDim);
      S._pleNormed = new Float64Array(hcDim);
    }
    return S;
  };
  /* Attention Sink (StreamingLLM): 先頭 sink トークンを保持しつつ古いウィンドウをシフトし実質無限コンテキスト化 */
  const kvShiftSink = (S) => {
    const M = S.M, ctx = M.ctx, sink = S.sink;
    if (!(sink > 0) || S.pos < ctx) return false;
    const drop = Math.max(1, (ctx - sink) >> 2);
    const keepFrom = sink + drop, keepLen = ctx - keepFrom;
    for (let l = 0; l < M.L; l++) {
      if (!S.K[l]) continue;
      const kvD = (M.blk[l] && M.blk[l].kvDim) || M.kvDim || M.D;
      const dstOff = sink * kvD, srcOff = keepFrom * kvD, endOff = ctx * kvD;
      S.K[l].copyWithin(dstOff, srcOff, endOff);
      S.Vc[l].copyWithin(dstOff, srcOff, endOff);
      if (S.Ks && S.Ks[l]) { S.Ks[l].copyWithin(sink, keepFrom, ctx); S.Vs[l].copyWithin(sink, keepFrom, ctx); }
    }
    S.pos = sink + keepLen;
    return true;
  };
  const kvWrite = (S, l, pos, kvD) => {
    const K = S.K[l], Vc = S.Vc[l], ko = pos * kvD;
    if (S.kvQuant === 'f16') {
      for (let i = 0; i < kvD; i++) { K[ko + i] = f2h(S.k[i]); Vc[ko + i] = f2h(S.v[i]); }
    } else if (S.kvQuant === 'q8') {
      let ak = 0, av = 0;
      for (let i = 0; i < kvD; i++) { const a = Math.abs(S.k[i]), b = Math.abs(S.v[i]); if (a > ak) ak = a; if (b > av) av = b; }
      const sk = ak / 127, ik = sk ? 127 / ak : 0, sv = av / 127, iv = sv ? 127 / av : 0;
      S.Ks[l][pos] = sk; S.Vs[l][pos] = sv;
      for (let i = 0; i < kvD; i++) {
        let qk = Math.round(S.k[i] * ik), qv = Math.round(S.v[i] * iv);
        if (qk > 127) qk = 127; else if (qk < -127) qk = -127;
        if (qv > 127) qv = 127; else if (qv < -127) qv = -127;
        K[ko + i] = qk; Vc[ko + i] = qv;
      }
    } else {
      for (let i = 0; i < kvD; i++) { K[ko + i] = S.k[i]; Vc[ko + i] = S.v[i]; }
    }
  };
  const kvAttn = (S, l, pos, M, kvD, hd, gqa, win) => {
    const K = S.K[l], Vc = S.Vc[l], a = S.a, sq = S.q, sc = S.sc, sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(hd));
    const kvq = S.kvQuant, T = kvq === 'f16' ? f16tab() : null, Ks = S.Ks ? S.Ks[l] : null, Vs = S.Vs ? S.Vs[l] : null;
    const t0 = (win > 0 && pos >= win) ? (pos - win + 1) : 0, hd4 = hd - 3;
    for (let hh = 0; hh < M.H; hh++) {
      const b = hh * hd, bkv = ((hh / gqa) | 0) * hd; let mx = -Infinity;
      if (kvq === 'f16') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * T[K[o + i]] + sq[b + i + 1] * T[K[o + i + 1]] + sq[b + i + 2] * T[K[o + i + 2]] + sq[b + i + 3] * T[K[o + i + 3]];
          for (; i < hd; i++) d += sq[b + i] * T[K[o + i]];
          d *= sc1; sc[t] = d; if (d > mx) mx = d;
        }
      } else if (kvq === 'q8') {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d *= Ks[t] * sc1; sc[t] = d; if (d > mx) mx = d;
        }
      } else {
        for (let t = t0; t <= pos; t++) {
          let d = 0, i = 0; const o = t * kvD + bkv;
          for (; i < hd4; i += 4) d += sq[b + i] * K[o + i] + sq[b + i + 1] * K[o + i + 1] + sq[b + i + 2] * K[o + i + 2] + sq[b + i + 3] * K[o + i + 3];
          for (; i < hd; i++) d += sq[b + i] * K[o + i];
          d *= sc1; sc[t] = d; if (d > mx) mx = d;
        }
      }
      let z = 0; for (let t = t0; t <= pos; t++) { const e = Math.exp(sc[t] - mx); sc[t] = e; z += e; }
      const invZ = 1 / z;
      for (let i = 0; i < hd; i++) a[b + i] = 0;
      if (kvq === 'f16') {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ, o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * T[Vc[o + i]]; a[b + i + 1] += w * T[Vc[o + i + 1]]; a[b + i + 2] += w * T[Vc[o + i + 2]]; a[b + i + 3] += w * T[Vc[o + i + 3]]; }
          for (; i < hd; i++) a[b + i] += w * T[Vc[o + i]];
        }
      } else if (kvq === 'q8') {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ * Vs[t], o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * Vc[o + i]; a[b + i + 1] += w * Vc[o + i + 1]; a[b + i + 2] += w * Vc[o + i + 2]; a[b + i + 3] += w * Vc[o + i + 3]; }
          for (; i < hd; i++) a[b + i] += w * Vc[o + i];
        }
      } else {
        for (let t = t0; t <= pos; t++) {
          const w = sc[t] * invZ, o = t * kvD + bkv; let i = 0;
          for (; i < hd4; i += 4) { a[b + i] += w * Vc[o + i]; a[b + i + 1] += w * Vc[o + i + 1]; a[b + i + 2] += w * Vc[o + i + 2]; a[b + i + 3] += w * Vc[o + i + 3]; }
          for (; i < hd; i++) a[b + i] += w * Vc[o + i];
        }
      }
    }
  };
  const rms = (x, w, eps, out) => {
    const n = x.length, n4 = n - 3;
    let s = 0, i = 0;
    for (; i < n4; i += 4) s += x[i] * x[i] + x[i + 1] * x[i + 1] + x[i + 2] * x[i + 2] + x[i + 3] * x[i + 3];
    for (; i < n; i++) s += x[i] * x[i];
    const r = 1 / Math.sqrt(s / n + eps);
    for (i = 0; i < n4; i += 4) {
      out[i] = x[i] * r * w[i]; out[i + 1] = x[i + 1] * r * w[i + 1];
      out[i + 2] = x[i + 2] * r * w[i + 2]; out[i + 3] = x[i + 3] * r * w[i + 3];
    }
    for (; i < n; i++) out[i] = x[i] * r * w[i];
  };
  const rmsHead = (v, nH, hd, w, eps) => {
    for (let hh = 0; hh < nH; hh++) {
      const b = hh * hd;
      let s = 0;
      for (let i = 0; i < hd; i++) s += v[b + i] * v[b + i];
      const r = 1 / Math.sqrt(s / hd + eps);
      for (let i = 0; i < hd; i++) v[b + i] = v[b + i] * r * w[i];
    }
  };
  const rmsHeadNoWeight = (v, nH, hd, eps) => {
    for (let hh = 0; hh < nH; hh++) {
      const b = hh * hd;
      let s = 0;
      for (let i = 0; i < hd; i++) s += v[b + i] * v[b + i];
      const r = 1 / Math.sqrt(s / hd + eps);
      for (let i = 0; i < hd; i++) v[b + i] *= r;
    }
  };
  /* 統一ストライド・2ペア展開 複素回転カーネル (ゼロアロケーション) */
  const ropeAt = (M, v, pos, nH, hdIn, cosIn, sinIn) => {
    const hd = hdIn || M.hd, rotDim = (M.ropeDim > 0 && M.ropeDim < hd) ? M.ropeDim : hd, half = rotDim >> 1, co = pos * half, H = nH || M.H;
    const cs = cosIn || M.cos, sn = sinIn || M.sin, half2 = half & ~1;
    const stepStride = M.ropeNeox ? 1 : 2;
    const mateDelta = M.ropeNeox ? half : 1;
    const step2 = stepStride << 1;
    for (let h = 0, base = 0; h < H; h++, base += hd) {
      let i = 0, p = base;
      for (; i < half2; i += 2, p += step2) {
        const q = p + stepStride;
        const c0 = cs[co + i], s0 = sn[co + i], re0 = v[p], im0 = v[p + mateDelta];
        const c1 = cs[co + i + 1], s1 = sn[co + i + 1], re1 = v[q], im1 = v[q + mateDelta];
        v[p + mateDelta] = im0 * c0 + re0 * s0;
        v[p] = -(im0 * s0) + re0 * c0;
        v[q + mateDelta] = im1 * c1 + re1 * s1;
        v[q] = -(im1 * s1) + re1 * c1;
      }
      if (i < half) {
        const c = cs[co + i], s = sn[co + i], re = v[p], im = v[p + mateDelta];
        v[p + mateDelta] = im * c + re * s;
        v[p] = -(im * s) + re * c;
      }
    }
  };
  /* MoE (Mixture of Experts) Top-K ルーティング FFN — ゼロアロケーション */
  let _moeLogits = new Float64Array(64), _moeIdx = new Int32Array(16), _moeWts = new Float64Array(16);
  const moeFFN = (S, moe, D, x) => {
    if (moe.nExp > _moeLogits.length) _moeLogits = new Float64Array(moe.nExp);
    if (moe.topK > _moeIdx.length) { _moeIdx = new Int32Array(moe.topK); _moeWts = new Float64Array(moe.topK); }
    const rLogits = _moeLogits, topIdx = _moeIdx, wts = _moeWts, K = moe.topK;
    mv(moe.router, S.h, rLogits);
    let filled = 0;
    for (let e = 0; e < moe.nExp; e++) {
      const v = rLogits[e];
      if (filled < K) {
        let j = filled++;
        while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; }
        topIdx[j] = e;
      } else if (v > rLogits[topIdx[K - 1]]) {
        let j = K - 1;
        while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; }
        topIdx[j] = e;
      }
    }
    const mx = rLogits[topIdx[0]];
    let zSum = 0;
    for (let k = 0; k < filled; k++) { const w = Math.exp(rLogits[topIdx[k]] - mx); wts[k] = w; zSum += w; }
    const invZ = zSum > 0 ? 1 / zSum : 1;
    const g = S.g, u = S.u;
    for (let k = 0; k < filled; k++) {
      const ex = moe.experts[topIdx[k]], wk = wts[k] * invZ, eff = ex.g.r;
      mv(ex.g, S.h, g); mv(ex.u, S.h, u);
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      mv(ex.d, g, S.t);
      for (let i = 0; i < D; i++) x[i] += wk * S.t[i];
    }
    if (moe.shared) {
      const sh = moe.shared, eff = sh.g.r;
      mv(sh.g, S.h, g); mv(sh.u, S.h, u);
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      mv(sh.d, g, S.t);
      let sg = 1;
      if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
      for (let i = 0; i < D; i++) x[i] += sg * S.t[i];
    }
  };
  /* ---- LFM2 / LFM2.5 / LFM3 ShortConv (Gated Causal Depthwise 1D Conv, O(1) メモリ) ---- */
  const shortConvStep = (S, l, sc, D, h, out) => {
    const st = S.rec[l], K = sc.K, hist = st.hist, proj = st.proj, y = st.y, cw = sc.conv, tr = sc.transposed;
    mv(sc.inProj, h, proj);
    const km1 = K - 1;
    for (let d = 0; d < D; d++) {
      const bVal = proj[d], cVal = proj[D + d], xVal = proj[2 * D + d];
      const bx = bVal * xVal;
      let acc = bx * (tr ? cw[km1 * D + d] : cw[d * K + km1]);
      for (let k = 0; k < km1; k++) acc += hist[k * D + d] * (tr ? cw[k * D + d] : cw[d * K + k]);
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * D + d] = hist[(k + 1) * D + d];
        hist[(km1 - 1) * D + d] = bx;
      }
      y[d] = cVal * acc;
    }
    mv(sc.outProj, y, out);
  };
  /* ---- Granite 4 Hybrid Mamba-2 SSM 層 (O(1) 状態更新) ---- */
  const mamba2Step = (S, l, mb, M, h, out) => {
    const st = S.rec[l], u = st.u, xbc = st.xbc, y = st.y, hist = st.convHist, H = st.hState;
    const dInner = mb.dInner, dState = mb.dState, nHeads = mb.nHeads, nGroups = mb.nGroups, pDim = mb.headDim, dConv = mb.dConv;
    const dConvDim = dInner + 2 * nGroups * dState, km1 = dConv - 1;
    mv(mb.inProj, h, u);
    for (let c = 0; c < dConvDim; c++) {
      const cur = u[dInner + c];
      let acc = cur * mb.conv[c * dConv + km1] + (mb.convBias ? mb.convBias[c] : 0);
      for (let k = 0; k < km1; k++) acc += hist[k * dConvDim + c] * mb.conv[c * dConv + k];
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * dConvDim + c] = hist[(k + 1) * dConvDim + c];
        hist[(km1 - 1) * dConvDim + c] = cur;
      }
      xbc[c] = acc / (1 + Math.exp(-acc)); /* SiLU */
    }
    const dtOff = dInner + dConvDim, bOff = dInner, cOff = dInner + nGroups * dState;
    for (let hh = 0; hh < nHeads; hh++) {
      const dtRaw = u[dtOff + hh] + (mb.dtBias ? mb.dtBias[hh] : 0);
      const dt = dtRaw > 20 ? dtRaw : Math.log1p(Math.exp(dtRaw)); /* softplus */
      const dA = Math.exp(dt * mb.ssmA[hh]);
      const dSkip = mb.ssmD ? mb.ssmD[hh] : 0;
      const gIdx = ((hh * nGroups) / nHeads) | 0;
      const bBase = bOff + gIdx * dState, cBase = cOff + gIdx * dState;
      const hBase = hh * pDim * dState, xBase = hh * pDim;
      for (let p = 0; p < pDim; p++) {
        const xv = xbc[xBase + p], dtx = dt * xv, hp = hBase + p * dState;
        let yp = dSkip * xv;
        for (let n = 0; n < dState; n++) {
          const nv = dA * H[hp + n] + dtx * xbc[bBase + n];
          H[hp + n] = nv;
          yp += nv * xbc[cBase + n];
        }
        const zv = u[xBase + p];
        y[xBase + p] = yp * (zv / (1 + Math.exp(-zv)));
      }
    }
    if (mb.norm) rms(y, mb.norm, M.eps, y);
    mv(mb.outProj, y, out);
  };
  /* ---- Qwen 3.5 Gated DeltaNet 線形アテンション層 (O(1) デルタルール状態更新) ---- */
  const deltaNetStep = (S, l, dn, M, h, out) => {
    const st = S.rec[l], qkv = st.qkv, qkvC = st.qkvC, hist = st.convHist, H = st.hState, y = st.y;
    const nH = dn.nHeads, nKH = dn.nKHeads || nH, gqaDN = Math.max(1, (nH / nKH) | 0);
    const dk = dn.dk, dv = dn.dv, dConv = dn.dConv, km1 = dConv - 1, qkvDim = dn.qkv.r;
    mv(dn.qkv, h, qkv);
    if (dn.conv) {
      for (let c = 0; c < qkvDim; c++) {
        const cur = qkv[c];
        let acc = cur * dn.conv[c * dConv + km1];
        for (let k = 0; k < km1; k++) acc += hist[k * qkvDim + c] * dn.conv[c * dConv + k];
        if (km1 > 0) {
          for (let k = 0; k < km1 - 1; k++) hist[k * qkvDim + c] = hist[(k + 1) * qkvDim + c];
          hist[(km1 - 1) * qkvDim + c] = cur;
        }
        qkvC[c] = acc / (1 + Math.exp(-acc));
      }
    } else {
      for (let c = 0; c < qkvDim; c++) qkvC[c] = qkv[c] / (1 + Math.exp(-qkv[c]));
    }
    if (dn.alpha) mv(dn.alpha, h, st.alpha); else st.alpha.fill(0);
    if (dn.beta) mv(dn.beta, h, st.beta); else st.beta.fill(0);
    const qDim = nKH * dk, kOff = qDim, vOff = 2 * qDim, qScale = 1 / Math.sqrt(dk);
    if (!st.qN || st.qN.length < dk) { st.qN = new Float64Array(dk); st.kN = new Float64Array(dk); }
    const qN = st.qN, kN = st.kN, dk4 = dk - 3;
    for (let hh = 0; hh < nH; hh++) {
      const kh = hh % nKH;
      const qb = kh * dk, kb = kOff + kh * dk, vb = vOff + hh * dv, yb = hh * dv, sb = hh * dv * dk;
      let qn = 0, kn = 0, ni = 0;
      for (; ni < dk4; ni += 4) {
        const q0 = qkvC[qb + ni], q1 = qkvC[qb + ni + 1], q2 = qkvC[qb + ni + 2], q3 = qkvC[qb + ni + 3];
        const k0 = qkvC[kb + ni], k1 = qkvC[kb + ni + 1], k2 = qkvC[kb + ni + 2], k3 = qkvC[kb + ni + 3];
        qn += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        kn += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      }
      for (; ni < dk; ni++) { const qv = qkvC[qb + ni], kv = qkvC[kb + ni]; qn += qv * qv; kn += kv * kv; }
      const iq = qScale / Math.sqrt(qn + M.eps), ik = 1 / Math.sqrt(kn + M.eps);
      for (ni = 0; ni < dk4; ni += 4) {
        qN[ni] = qkvC[qb + ni] * iq; qN[ni + 1] = qkvC[qb + ni + 1] * iq; qN[ni + 2] = qkvC[qb + ni + 2] * iq; qN[ni + 3] = qkvC[qb + ni + 3] * iq;
        kN[ni] = qkvC[kb + ni] * ik; kN[ni + 1] = qkvC[kb + ni + 1] * ik; kN[ni + 2] = qkvC[kb + ni + 2] * ik; kN[ni + 3] = qkvC[kb + ni + 3] * ik;
      }
      for (; ni < dk; ni++) { qN[ni] = qkvC[qb + ni] * iq; kN[ni] = qkvC[kb + ni] * ik; }
      const aRaw = st.alpha[hh] + (dn.dtBias ? dn.dtBias[hh] : 0);
      const spA = aRaw > 20 ? aRaw : Math.log1p(Math.exp(aRaw));
      const aVal = dn.ssmA[hh];
      const gDecay = aVal < 0 ? Math.exp(aVal * spA) : Math.exp(-Math.exp(aVal) * spA);
      const beta = 1 / (1 + Math.exp(-st.beta[hh]));
      for (let j = 0; j < dv; j++) {
        const hp = sb + j * dk;
        let pred = 0, i = 0;
        for (; i < dk4; i += 4) {
          const h0 = H[hp + i] * gDecay, h1 = H[hp + i + 1] * gDecay, h2 = H[hp + i + 2] * gDecay, h3 = H[hp + i + 3] * gDecay;
          H[hp + i] = h0; H[hp + i + 1] = h1; H[hp + i + 2] = h2; H[hp + i + 3] = h3;
          pred += h0 * kN[i] + h1 * kN[i + 1] + h2 * kN[i + 2] + h3 * kN[i + 3];
        }
        for (; i < dk; i++) { const hi = H[hp + i] * gDecay; H[hp + i] = hi; pred += hi * kN[i]; }
        const bErr = beta * (qkvC[vb + j] - pred);
        let oy = 0; i = 0;
        for (; i < dk4; i += 4) {
          const n0 = H[hp + i] + bErr * kN[i], n1 = H[hp + i + 1] + bErr * kN[i + 1], n2 = H[hp + i + 2] + bErr * kN[i + 2], n3 = H[hp + i + 3] + bErr * kN[i + 3];
          H[hp + i] = n0; H[hp + i + 1] = n1; H[hp + i + 2] = n2; H[hp + i + 3] = n3;
          oy += n0 * qN[i] + n1 * qN[i + 1] + n2 * qN[i + 2] + n3 * qN[i + 3];
        }
        for (; i < dk; i++) { const nv = H[hp + i] + bErr * kN[i]; H[hp + i] = nv; oy += nv * qN[i]; }
        y[yb + j] = oy;
      }
    }
    if (dn.norm) {
      if (dn.norm.length === dv) rmsHead(y, nH, dv, dn.norm, M.eps);
      else rms(y, dn.norm, M.eps, y);
    }
    if (dn.gate && st.gBuf) {
      mv(dn.gate, h, st.gBuf);
      for (let i = 0; i < y.length; i++) { const gv = st.gBuf[i]; y[i] *= gv / (1 + Math.exp(-gv)); }
    }
    mv(dn.outProj, y, out);
  };
  /* ---- RWKV-6 / RWKV-7 純 RNN 時間・チャネルミキシング (O(1) 状態更新) ---- */
  const rwkvStep = (S, l, B, M, D, x, h) => {
    const rw = B.rwkv, st = S.rec[l], r = st.r, k = st.k, v = st.v, wkv = st.wkv, num = st.wkvNum, den = st.wkvDen;
    if (B.n1b) _ln(x, B.n1, B.n1b, M.eps, h); else rms(x, B.n1, M.eps, h);
    for (let i = 0; i < D; i++) { const cur = h[i]; h[i] = 0.5 * cur + 0.5 * st.prevX[i]; st.prevX[i] = cur; }
    mv(rw.rW, h, r); mv(rw.kW, h, k); mv(rw.vW, h, v);
    for (let i = 0; i < D; i++) {
      const dec = rw.decay ? Math.exp(-Math.exp(rw.decay[i])) : 0.9;
      const fst = rw.first ? Math.exp(rw.first[i] + k[i]) : Math.exp(k[i]);
      const ek = Math.exp(Math.min(30, k[i]));
      const curNum = num[i] + fst * v[i], curDen = den[i] + fst + 1e-6;
      wkv[i] = (1 / (1 + Math.exp(-r[i]))) * (curNum / curDen);
      num[i] = dec * num[i] + ek * v[i];
      den[i] = dec * den[i] + ek;
    }
    mv(rw.oW, wkv, S.t);
    for (let i = 0; i < D; i++) x[i] += S.t[i];
    if (B.n2b) _ln(x, B.n2, B.n2b, M.eps, h); else rms(x, B.n2, M.eps, h);
    for (let i = 0; i < D; i++) { const cur = h[i]; h[i] = 0.5 * cur + 0.5 * st.prevC[i]; st.prevC[i] = cur; }
    mv(rw.crW, h, r); mv(rw.ckW, h, st.ck);
    for (let i = 0; i < st.ck.length; i++) { const z = st.ck[i] > 0 ? st.ck[i] : 0; st.ck[i] = z * z; }
    mv(rw.cvW, st.ck, S.t);
    for (let i = 0; i < D; i++) x[i] += (1 / (1 + Math.exp(-r[i]))) * S.t[i];
  };
  /* ---- BERT 双方向エンコーダ (全トークン同時自己注意 → 平均プーリング正規化埋め込み) ---- */
  const encodeBert = (M, ids) => {
    if (!M || !M.ok || !Array.isArray(ids) || !ids.length) return bad('input');
    const D = M.D, H = M.H, hd = M.hd, N = Math.min(ids.length, M.ctx);
    const seq = Array.from({ length: N }, () => new Float64Array(D));
    for (let t = 0; t < N; t++) {
      rowOf(M.E, ids[t], seq[t]);
      if (M.posEmb) for (let i = 0; i < D; i++) seq[t][i] += M.posEmb[t * D + i];
      if (M.embNormW) _ln(seq[t], M.embNormW, M.embNormB, M.eps, seq[t]);
    }
    const Qs = Array.from({ length: N }, () => new Float64Array(D));
    const Ks = Array.from({ length: N }, () => new Float64Array(D));
    const Vs = Array.from({ length: N }, () => new Float64Array(D));
    const sc = new Float64Array(N), tmpD = new Float64Array(D), attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxFF = M.FF || D * 4, upBuf = new Float64Array(maxFF), qkvBuf = new Float64Array(3 * D);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      for (let t = 0; t < N; t++) {
        if (B.qkv) {
          mv(B.qkv, seq[t], qkvBuf);
          if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
          for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
        } else {
          mv(B.q, seq[t], Qs[t]); mv(B.k, seq[t], Ks[t]); mv(B.v, seq[t], Vs[t]);
          if (B.qb) for (let i = 0; i < D; i++) Qs[t][i] += B.qb[i];
          if (B.kb) for (let i = 0; i < D; i++) Ks[t][i] += B.kb[i];
          if (B.vb) for (let i = 0; i < D; i++) Vs[t][i] += B.vb[i];
        }
      }
      for (let t = 0; t < N; t++) {
        attnOut.fill(0);
        for (let hh = 0; hh < H; hh++) {
          const b = hh * hd; let mx = -Infinity;
          for (let s = 0; s < N; s++) { let d = 0; for (let i = 0; i < hd; i++) d += Qs[t][b + i] * Ks[s][b + i]; d *= sc1; sc[s] = d; if (d > mx) mx = d; }
          let z = 0; for (let s = 0; s < N; s++) { const e = Math.exp(sc[s] - mx); sc[s] = e; z += e; }
          const invZ = 1 / z;
          for (let s = 0; s < N; s++) { const w = sc[s] * invZ; for (let i = 0; i < hd; i++) attnOut[b + i] += w * Vs[s][b + i]; }
        }
        mv(B.o, attnOut, tmpD);
        if (B.ob) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.ob[i]; else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        _ln(seq[t], B.n1, B.n1b, M.eps, seq[t]);
        const ff = B.u.r;
        mv(B.u, seq[t], upBuf);
        if (B.uB) for (let i = 0; i < ff; i++) upBuf[i] += B.uB[i];
        for (let i = 0; i < ff; i++) { const z = upBuf[i]; upBuf[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }
        mv(B.d, upBuf, tmpD);
        if (B.dB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.dB[i]; else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        _ln(seq[t], B.n2, B.n2b, M.eps, seq[t]);
      }
    }
    const mean = new Float64Array(D);
    for (let t = 0; t < N; t++) for (let d = 0; d < D; d++) mean[d] += seq[t][d];
    let nsq = 0; for (let d = 0; d < D; d++) { mean[d] /= N; nsq += mean[d] * mean[d]; }
    const invN = nsq > 1e-12 ? 1 / Math.sqrt(nsq) : 1;
    const out = new Float32Array(D);
    for (let d = 0; d < D; d++) out[d] = mean[d] * invN;
    return { ok: true, embedding: out, tokens: N };
  };
  /* 共通の 1 トークン前進本体 (step / stepEmbed で共有・ゼロアロケーション) */
  const _stepCore = (S, want) => {
    const M = S.M, D = M.D, isGelu = M.act === 'gelu', resSc = M.residualScale || 1;
    const pos = S.pos, x = S.x, h = S.h, st = S.steering;
    if (M.posEmb && (pos + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) x[i] += M.posEmb[pos * D + i];
    if (M.embNormW) _ln(x, M.embNormW, M.embNormB, M.eps, x);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      if (B.rwkv) { rwkvStep(S, l, B, M, D, x, h); continue; }
      if (B.n1b) _ln(x, B.n1, B.n1b, M.eps, h); else rms(x, B.n1, M.eps, h);
      if (B.shortconv) {
        shortConvStep(S, l, B.shortconv, D, h, S.t);
      } else if (B.mamba2) {
        mamba2Step(S, l, B.mamba2, M, h, S.t);
      } else if (B.deltanet) {
        deltaNetStep(S, l, B.deltanet, M, h, S.t);
      } else {
        const lhd = B.hd || M.hd, lHkv = B.H_kv || M.H_kv || M.H, lqD = B.qDim || D, lkvD = B.kvDim || M.kvDim || D, lgqa = (M.H / lHkv) | 0;
        const rCos = (B.swa && M.cosSwa) ? M.cosSwa : M.cos, rSin = (B.swa && M.sinSwa) ? M.sinSwa : M.sin;
        if (B.qkv) {
          const qb = S._qkv || (S._qkv = new Float64Array(B.qkv.r));
          mv(B.qkv, h, qb);
          if (B.qkvB) for (let i = 0; i < B.qkv.r; i++) qb[i] += B.qkvB[i];
          for (let i = 0; i < lqD; i++) S.q[i] = qb[i];
          for (let i = 0; i < lkvD; i++) { S.k[i] = qb[lqD + i]; S.v[i] = qb[lqD + lkvD + i]; }
        } else if (B.qGateInterleaved) {
          const qg = S.qg || (S.qg = new Float64Array(lqD * 2));
          const ag = S.ag || (S.ag = new Float64Array(lqD));
          mv(B.q, h, qg); mv(B.k, h, S.k);
          if (B.v) mv(B.v, h, S.v); else for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i];
          for (let hi = 0; hi < M.H; hi++) {
            const srcBase = hi * lhd * 2, dstBase = hi * lhd;
            for (let j = 0; j < lhd; j++) { S.q[dstBase + j] = qg[srcBase + j]; ag[dstBase + j] = qg[srcBase + lhd + j]; }
          }
        } else if (B.kvSrc !== undefined && B.kvSrc >= 0) {
          mv(B.q, h, S.q);
          if (B.qb) for (let i = 0; i < lqD; i++) S.q[i] += B.qb[i];
          if (B.qn) rmsHead(S.q, M.H, lhd, B.qn, M.eps);
          if (!M.noRope) ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin);
          kvAttn(S, B.kvSrc, pos, M, lkvD, lhd, lgqa, B.win || 0);
        } else {
          mv(B.q, h, S.q); mv(B.k, h, S.k);
          if (B.v) mv(B.v, h, S.v); else for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i];
          if (B.qb) for (let i = 0; i < lqD; i++) S.q[i] += B.qb[i];
          if (B.kb) for (let i = 0; i < lkvD; i++) S.k[i] += B.kb[i];
          if (B.vb) for (let i = 0; i < lkvD; i++) S.v[i] += B.vb[i];
        }
        if (!(B.kvSrc !== undefined && B.kvSrc >= 0)) {
          if (B.qn) rmsHead(S.q, M.H, lhd, B.qn, M.eps);
          if (B.kn) rmsHead(S.k, lHkv, lhd, B.kn, M.eps);
          if (M.vNorm) rmsHeadNoWeight(S.v, lHkv, lhd, M.eps);
          if (!M.noRope) { ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin); ropeAt(M, S.k, pos, lHkv, lhd, rCos, rSin); }
          kvWrite(S, l, pos, lkvD);
          kvAttn(S, l, pos, M, lkvD, lhd, lgqa, B.win || 0);
        }
        if (B.qGateInterleaved && S.ag) {
          for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-S.ag[i]));
        } else if (B.attnGate) {
          const ag = S.ag || (S.ag = new Float64Array(lqD));
          mv(B.attnGate, h, ag);
          for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-ag[i]));
        }
        mv(B.o, S.a, S.t);
      }
      if (B.pan) rms(S.t, B.pan, M.eps, S.t);
      if (B.ob) for (let i = 0; i < D; i++) x[i] += (S.t[i] + B.ob[i]) * resSc;
      else if (resSc !== 1) for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) x[i] += S.t[i];
      if (B.n2b) _ln(x, B.n2, B.n2b, M.eps, h); else rms(x, B.n2, M.eps, h);
      if (B.moe) {
        moeFFN(S, B.moe, D, x);
      } else if (!B.g) {
        /* 2 層標準 MLP (GPT-2 / BERT: ffn_up -> GELU -> ffn_down) */
        const u = S.u, ff = B.u.r;
        mv(B.u, h, u);
        if (B.uB) for (let i = 0; i < ff; i++) u[i] += B.uB[i];
        for (let i = 0; i < ff; i++) { const z = u[i]; u[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))); }
        mv(B.d, u, S.t);
        if (B.dB) for (let i = 0; i < D; i++) x[i] += (S.t[i] + B.dB[i]) * resSc;
        else for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
      } else {
        mv(B.g, h, S.g); mv(B.u, h, S.u);
        const g = S.g, u = S.u, ff = B.g.r;
        if (isGelu) { for (let i = 0; i < ff; i++) { const z = g[i]; g[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * u[i]; } }
        else { for (let i = 0; i < ff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; } }
        mv(B.d, g, S.t);
        if (B.pfn) rms(S.t, B.pfn, M.eps, S.t);
        if (resSc !== 1) for (let i = 0; i < D; i++) x[i] += S.t[i] * resSc;
        else for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      if (B.pleGate && B.pleProj && S.ple && M.pleDim > 0) {
        const pd = M.pleDim, pg = S._pleG || (S._pleG = new Float64Array(pd)), pOff = l * pd;
        mv(B.pleGate, x, pg);
        for (let i = 0; i < pd; i++) { const z = pg[i]; pg[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * S.ple[pOff + i]; }
        mv(B.pleProj, pg, S.t);
        if (B.plePostNorm) rms(S.t, B.plePostNorm, M.eps, S.t);
        for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      if (B.lsc !== undefined) for (let i = 0; i < D; i++) x[i] *= B.lsc;
      if (st && st.layer === l && st.vector) {
        const sv = st.vector, str = st.strength !== undefined ? st.strength : 1;
        for (let i = 0; i < D; i++) x[i] += sv[i] * str;
      }
    }
    S.pos = pos + 1;
    S.seen = (S.seen || 0) + 1;
    if (want) {
      if (M.nfB) _ln(x, M.nf, M.nfB, M.eps, h); else rms(x, M.nf, M.eps, h);
      mv(M.O || M.E, h, S.logits);
      if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
      if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    }
    return true;
  };
  const _finishPle = (M, tokVec, x0, outPle) => {
    const L = M.L, pd = M.pleDim, tot = L * pd;
    const scTok = Math.sqrt(pd), invD = 1 / Math.sqrt(M.D), invSqrt2 = 0.7071067811865475;
    mv(M.pleProj, x0, outPle);
    for (let i = 0; i < tot; i++) outPle[i] *= invD;
    for (let l = 0; l < L; l++) {
      const sl = outPle.subarray(l * pd, (l + 1) * pd);
      if (M.pleNorm) rms(sl, M.pleNorm, M.eps, sl);
      const off = l * pd;
      for (let j = 0; j < pd; j++) outPle[off + j] = (outPle[off + j] + tokVec[off + j] * scTok) * invSqrt2;
    }
  };
  /* 語 id を 1 つ 入れる。want=true なら 次の 語の 点(logits)も 出す。戻り: false=窓が いっぱい */
  const step = (S, id, want) => {
    const M = S.M, D = M.D;
    if (id < 0 || id >= M.V) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    rowOf(M.E, id, S.x);
    if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) S.x[i] *= M.embScale;
    if (M.pleDim > 0 && M.pleE && M.pleProj) {
      const tot = M.L * M.pleDim;
      const tv = S._pleTok || (S._pleTok = new Float64Array(tot));
      const pv = S.ple || (S.ple = new Float64Array(tot));
      rowOf(M.pleE, id, tv);
      _finishPle(M, tv, S.x, pv);
    }
    return _stepCore(S, want);
  };
  /* 埋め込みベクトルを直接 1 トークン分注入して前進 (マルチモーダル Vision / Audio 射影用) */
  const stepEmbed = (S, vec, want) => {
    const M = S.M, D = M.D;
    if (!vec || vec.length < D) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    for (let i = 0; i < D; i++) S.x[i] = vec[i];
    return _stepCore(S, want);
  };

  /* ---- GGUF mmproj Vision Encoder (CLIP / SigLIP / Qwen-VL / Gemma-VL / Granite Vision 5.0) ---- */
  const _ln = (x, w, b, eps, out) => {
    const n = x.length;
    let mean = 0; for (let i = 0; i < n; i++) mean += x[i]; mean /= n;
    let vr = 0; for (let i = 0; i < n; i++) { const d = x[i] - mean; vr += d * d; }
    const inv = 1 / Math.sqrt(vr / n + eps);
    for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * inv * (w ? w[i] : 1) + (b ? b[i] : 0);
  };
  const _geluV = (z, quick) => quick ? (z / (1 + Math.exp(-1.702 * z))) : (0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))));
  const loadVision = (src) => {
    try {
      const m = (src && typeof src === 'object' && src.ok === true && src.by) ? src : parse(src);
      if (!m || !m.ok) return bad('parse');
      const md = m.meta || {};
      const peT = tens(m, 'v.patch_embd.weight');
      if (!peT) return bad('weights:v.patch_embd');
      const peF = toF32(m, peT); if (!peF) return bad('weights:v.patch_embd');
      const D = peT.shape[0];
      const patchSize = numMeta(md['clip.vision.patch_size'], peT.shape.length === 4 ? peT.shape[2] : 14);
      const imageSize = numMeta(md['clip.vision.image_size'], 224);
      const H = numMeta(md['clip.vision.attention.head_count'], Math.max(1, D >> 6));
      const H_kv = numMeta(md['clip.vision.attention.head_count_kv'], H);
      const spatialMerge = Math.max(1, numMeta(md['clip.vision.spatial_merge_size'], 1) | 0);
      const eps = numMeta(md['clip.vision.attention.layer_norm_epsilon'], 1e-6);
      const useQuickGelu = md['clip.use_gelu'] === false && md['clip.vision.use_gelu'] !== true;
      const useSilu = md['clip.use_silu'] === true;
      const rawMean = md['clip.vision.image_mean'], rawStd = md['clip.vision.image_std'];
      const mean = (rawMean && rawMean.length >= 3) ? [Number(rawMean[0]), Number(rawMean[1]), Number(rawMean[2])] : [0.5, 0.5, 0.5];
      const std = (rawStd && rawStd.length >= 3) ? [Number(rawStd[0]), Number(rawStd[1]), Number(rawStd[2])] : [0.5, 0.5, 0.5];
      const W2 = (n) => { const t = tens(m, n + '.weight'); if (!t || t.shape.length !== 2) return null; return qmatFrom(m, t, tens(m, n + '.scale')); };
      const V1 = (n) => { const t = tens(m, n); if (!t) return null; const f = toF32(m, t); return f ? Float32Array.from(f) : null; };
      const peW = Float32Array.from(peF);
      const peT1 = tens(m, 'v.patch_embd.weight.1');
      if (peT1 && peT1.n === peW.length) {
        const peF1 = toF32(m, peT1);
        if (peF1) for (let i = 0; i < peW.length; i++) peW[i] += peF1[i];
      }
      const peFlat = { k: 'f', r: D, c: (peW.length / D) | 0, w: peW };
      const peBias = V1('v.patch_embd.bias');
      const clsEmb = V1('v.class_embd');
      const posT = tens(m, 'v.position_embd.weight');
      const posEmb = posT ? Float32Array.from(toF32(m, posT)) : null;
      const embNormW = V1('v.embedding_norm.weight');
      const preLnW = V1('v.pre_ln.weight'), preLnB = V1('v.pre_ln.bias');
      const postLnW = V1('v.post_ln.weight'), postLnB = V1('v.post_ln.bias');
      let L = 0; while (tens(m, 'v.blk.' + L + '.ln1.weight')) L++;
      const blk = [];
      for (let i = 0; i < L; i++) {
        const p = 'v.blk.' + i + '.';
        const cIn = W2(p + 'conv2d_in_proj');
        const qkv = cIn ? null : W2(p + 'attn_qkv');
        const b = {
          ln1W: V1(p + 'ln1.weight'), ln1B: V1(p + 'ln1.bias'),
          ln2W: V1(p + 'ln2.weight'), ln2B: V1(p + 'ln2.bias'),
          conv2d: cIn ? { inProj: cIn, spatial: V1(p + 'conv2d_spatial.weight'), outProj: W2(p + 'conv2d_out_proj') } : null,
          qkv: qkv, qkvB: qkv ? V1(p + 'attn_qkv.bias') : null,
          q: (cIn || qkv) ? null : W2(p + 'attn_q'), qB: (cIn || qkv) ? null : V1(p + 'attn_q.bias'),
          k: (cIn || qkv) ? null : W2(p + 'attn_k'), kB: (cIn || qkv) ? null : V1(p + 'attn_k.bias'),
          v: (cIn || qkv) ? null : W2(p + 'attn_v'), vB: (cIn || qkv) ? null : V1(p + 'attn_v.bias'),
          qn: cIn ? null : V1(p + 'attn_q_norm.weight'), kn: cIn ? null : V1(p + 'attn_k_norm.weight'),
          o: cIn ? null : W2(p + 'attn_out'), oB: cIn ? null : V1(p + 'attn_out.bias'),
          up: W2(p + 'ffn_up'), upB: V1(p + 'ffn_up.bias'),
          down: W2(p + 'ffn_down'), downB: V1(p + 'ffn_down.bias'),
          gate: W2(p + 'ffn_gate'), gateB: V1(p + 'ffn_gate.bias')
        };
        if (b.conv2d) {
          if (!b.conv2d.spatial || !b.conv2d.outProj || !b.up || !b.down) return bad('weights:v.blk.' + i);
        } else {
          if (!b.o || !b.up || !b.down || (!b.qkv && (!b.q || !b.k || !b.v))) return bad('weights:v.blk.' + i);
        }
        blk.push(b);
      }
      const mm0 = W2('mm.0') || W2('mm.input_projection'), mm0B = V1('mm.0.bias') || V1('mm.input_projection.bias');
      const mm2 = W2('mm.2'), mm2B = V1('mm.2.bias');
      const mmNorm = V1('mm.soft_emb_norm.weight');
      const mmInNormW = V1('mm.input_norm.weight'), mmInNormB = V1('mm.input_norm.bias');
      const outDim = mm2 ? mm2.r : (mm0 ? mm0.r : D);
      return { ok: true, D: D, outDim: outDim, L: L, H: H, H_kv: H_kv, hd: (D / H) | 0, spatialMerge: spatialMerge, eps: eps, patchSize: patchSize, imageSize: imageSize, mean: mean, std: std, useQuickGelu: useQuickGelu, useSilu: useSilu,
        patchW: peFlat, patchB: peBias, clsEmb: clsEmb, posEmb: posEmb, embNormW: embNormW, preLnW: preLnW, preLnB: preLnB, postLnW: postLnW, postLnB: postLnB, blk: blk,
        mm0: mm0, mm0B: mm0B, mm2: mm2, mm2B: mm2B, mmNorm: mmNorm, mmInNormW: mmInNormW, mmInNormB: mmInNormB,
        projectorType: md['clip.projector_type'] || md['clip.vision.projector_type'] || 'mlp' };
    } catch (e) { return bad('error'); }
  };
  const _imageToCHW = (img, sz, mean, std) => {
    let w = 0, h = 0, rgba = null, ch = 4;
    if (img && img.data && img.width && img.height) {
      w = img.width | 0; h = img.height | 0; rgba = img.data; ch = img.channels || ((rgba.length === w * h * 3) ? 3 : 4);
    } else if (typeof OffscreenCanvas === 'function' && img) {
      const cv = new OffscreenCanvas(sz, sz), ctx2 = cv.getContext('2d');
      ctx2.drawImage(img, 0, 0, sz, sz);
      const id = ctx2.getImageData(0, 0, sz, sz);
      w = sz; h = sz; rgba = id.data; ch = 4;
    } else if (typeof document !== 'undefined' && document.createElement && img) {
      const cv = document.createElement('canvas'); cv.width = sz; cv.height = sz;
      const ctx2 = cv.getContext('2d'); ctx2.drawImage(img, 0, 0, sz, sz);
      const id = ctx2.getImageData(0, 0, sz, sz);
      w = sz; h = sz; rgba = id.data; ch = 4;
    } else {
      return null;
    }
    const out = new Float32Array(3 * sz * sz), plane = sz * sz;
    const scaleX = w / sz, scaleY = h / sz;
    const isFloat = rgba instanceof Float32Array;
    for (let y = 0; y < sz; y++) {
      const sy = Math.min(h - 1, Math.floor(y * scaleY));
      for (let x = 0; x < sz; x++) {
        const sx = Math.min(w - 1, Math.floor(x * scaleX));
        const off = (sy * w + sx) * ch, p = y * sz + x;
        for (let c = 0; c < 3; c++) {
          const raw = isFloat ? rgba[off + c] : (rgba[off + c] / 255);
          out[c * plane + p] = (raw - mean[c]) / std[c];
        }
      }
    }
    return out;
  };
  const encodeImage = (V, img) => {
    if (!V || !V.ok) return bad('vision');
    const sz = V.imageSize, P = V.patchSize, grid = (sz / P) | 0, nPatches = grid * grid, D = V.D, H = V.H, hd = V.hd;
    const chw = _imageToCHW(img, sz, V.mean, V.std);
    if (!chw) return bad('image');
    const hasCls = !!V.clsEmb, N = nPatches + (hasCls ? 1 : 0);
    const seq = new Array(N);
    const patchBuf = new Float64Array(3 * P * P), tmpD = new Float64Array(D), plane = sz * sz;
    if (hasCls) { const c0 = new Float64Array(D); for (let i = 0; i < D; i++) c0[i] = V.clsEmb[i]; seq[0] = c0; }
    for (let py = 0; py < grid; py++) {
      for (let px = 0; px < grid; px++) {
        let k = 0;
        for (let c = 0; c < 3; c++) {
          const cOff = c * plane;
          for (let dy = 0; dy < P; dy++) {
            const rowOff = cOff + (py * P + dy) * sz + px * P;
            for (let dx = 0; dx < P; dx++) patchBuf[k++] = chw[rowOff + dx];
          }
        }
        const tok = new Float64Array(D);
        mv(V.patchW, patchBuf, tok);
        if (V.patchB) for (let i = 0; i < D; i++) tok[i] += V.patchB[i];
        seq[(hasCls ? 1 : 0) + py * grid + px] = tok;
      }
    }
    if (V.posEmb) {
      const nPos = (V.posEmb.length / D) | 0;
      for (let t = 0; t < N && t < nPos; t++) for (let i = 0; i < D; i++) seq[t][i] += V.posEmb[t * D + i];
    }
    if (V.embNormW) for (let t = 0; t < N; t++) rms(seq[t], V.embNormW, V.eps, seq[t]);
    if (V.preLnW) for (let t = 0; t < N; t++) _ln(seq[t], V.preLnW, V.preLnB, V.eps, seq[t]);
    const _vNorm = (x, w, b, out) => { if (!b && V.useSilu) rms(x, w, V.eps, out); else _ln(x, w, b, V.eps, out); };
    const _vAct = (z) => V.useSilu ? (z / (1 + Math.exp(-z))) : _geluV(z, V.useQuickGelu);
    const hasAttn = V.blk.some((b2) => !b2.conv2d);
    const hasConv2d = V.blk.some((b2) => !!b2.conv2d);
    const Qs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Ks = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Vs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const sc = hasAttn ? new Float64Array(N) : null, attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxVff = V.blk.reduce((m2, b2) => Math.max(m2, b2.up.r), 0);
    const qkvBuf = V.blk.some((b2) => b2.qkv) ? new Float64Array(3 * D) : null;
    const cInBuf = hasConv2d ? new Float64Array(3 * D) : null;
    const bxGrid = hasConv2d ? new Float64Array(nPatches * D) : null;
    const cGrid = hasConv2d ? new Float64Array(nPatches * D) : null;
    const upBuf = maxVff > 0 ? new Float64Array(maxVff) : null;
    const gBuf = V.blk.some((b2) => b2.gate) ? new Float64Array(maxVff) : null;
    const startIdx = hasCls ? 1 : 0;
    for (let l = 0; l < V.L; l++) {
      const B = V.blk[l];
      if (B.conv2d) {
        const c2 = B.conv2d, kw = c2.spatial;
        for (let p = 0; p < nPatches; p++) {
          _vNorm(seq[startIdx + p], B.ln1W, B.ln1B, tmpD);
          mv(c2.inProj, tmpD, cInBuf);
          const off = p * D;
          for (let d = 0; d < D; d++) {
            bxGrid[off + d] = cInBuf[d] * cInBuf[2 * D + d];
            cGrid[off + d] = cInBuf[D + d];
          }
        }
        for (let py = 0; py < grid; py++) {
          for (let px = 0; px < grid; px++) {
            const p = py * grid + px, pOff = p * D;
            for (let d = 0; d < D; d++) {
              let acc = 0;
              const kBase = d * 9;
              for (let ky = -1; ky <= 1; ky++) {
                const ny = py + ky;
                if (ny < 0 || ny >= grid) continue;
                const rowBase = ny * grid, kRow = kBase + (ky + 1) * 3;
                for (let kx = -1; kx <= 1; kx++) {
                  const nx = px + kx;
                  if (nx < 0 || nx >= grid) continue;
                  acc += bxGrid[(rowBase + nx) * D + d] * kw[kRow + (kx + 1)];
                }
              }
              attnOut[d] = acc * cGrid[pOff + d];
            }
            mv(c2.outProj, attnOut, tmpD);
            const dst = seq[startIdx + p];
            for (let d = 0; d < D; d++) dst[d] += tmpD[d];
          }
        }
      } else {
        const kvDim = B.k ? B.k.r : D;
        const hKv = Math.max(1, (kvDim / hd) | 0);
        const gqaV = Math.max(1, (H / hKv) | 0);
        for (let t = 0; t < N; t++) {
          _vNorm(seq[t], B.ln1W, B.ln1B, tmpD);
          if (B.qkv) {
            mv(B.qkv, tmpD, qkvBuf);
            if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
            for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
          } else {
            mv(B.q, tmpD, Qs[t]); mv(B.k, tmpD, Ks[t]); mv(B.v, tmpD, Vs[t]);
            if (B.qB) for (let i = 0; i < D; i++) Qs[t][i] += B.qB[i];
            if (B.kB) for (let i = 0; i < kvDim; i++) Ks[t][i] += B.kB[i];
            if (B.vB) for (let i = 0; i < kvDim; i++) Vs[t][i] += B.vB[i];
          }
          if (B.qn) rmsHead(Qs[t], H, hd, B.qn, V.eps);
          if (B.kn) rmsHead(Ks[t], hKv, hd, B.kn, V.eps);
        }
        for (let t = 0; t < N; t++) {
          attnOut.fill(0);
          for (let hh = 0; hh < H; hh++) {
            const bq = hh * hd, bkv = ((hh / gqaV) | 0) * hd; let mx = -Infinity;
            for (let s = 0; s < N; s++) { let d = 0; for (let i = 0; i < hd; i++) d += Qs[t][bq + i] * Ks[s][bkv + i]; d *= sc1; sc[s] = d; if (d > mx) mx = d; }
            let z = 0; for (let s = 0; s < N; s++) { const e = Math.exp(sc[s] - mx); sc[s] = e; z += e; }
            const invZ = 1 / z;
            for (let s = 0; s < N; s++) { const w = sc[s] * invZ; for (let i = 0; i < hd; i++) attnOut[bq + i] += w * Vs[s][bkv + i]; }
          }
          mv(B.o, attnOut, tmpD);
          if (B.oB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.oB[i];
          else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
        }
      }
      const ff = B.up.r;
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln2W, B.ln2B, tmpD);
        mv(B.up, tmpD, upBuf);
        if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
        if (B.gate) {
          mv(B.gate, tmpD, gBuf);
          if (B.gateB) for (let i = 0; i < ff; i++) gBuf[i] += B.gateB[i];
          for (let i = 0; i < ff; i++) upBuf[i] *= _vAct(gBuf[i]);
        } else {
          for (let i = 0; i < ff; i++) upBuf[i] = _vAct(upBuf[i]);
        }
        mv(B.down, upBuf, tmpD);
        if (B.downB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.downB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
    }
    const embeds = [];
    const h0 = V.mm0 ? new Float64Array(V.mm0.r) : null;
    const h2 = V.mm2 ? new Float64Array(V.mm2.r) : null;
    const _projTok = (cur) => {
      if (V.mm0) {
        mv(V.mm0, cur, h0);
        if (V.mm0B) for (let i = 0; i < h0.length; i++) h0[i] += V.mm0B[i];
        if (V.mm2) {
          for (let i = 0; i < h0.length; i++) h0[i] = _geluV(h0[i], false);
          mv(V.mm2, h0, h2);
          if (V.mm2B) for (let i = 0; i < h2.length; i++) h2[i] += V.mm2B[i];
          embeds.push(Float32Array.from(h2));
        } else {
          embeds.push(Float32Array.from(h0));
        }
      } else {
        embeds.push(Float32Array.from(cur));
      }
    };
    const mSz = V.spatialMerge || 1;
    if (mSz > 1 && V.mm0 && V.mm0.c === D * mSz * mSz && (grid % mSz) === 0) {
      for (let t = startIdx; t < N; t++) {
        if (V.postLnW) _vNorm(seq[t], V.postLnW, V.postLnB, seq[t]);
        if (V.mmInNormW) _ln(seq[t], V.mmInNormW, V.mmInNormB, V.eps, seq[t]);
      }
      const mGrid = (grid / mSz) | 0;
      const merged = new Float64Array(D * mSz * mSz);
      for (let gy = 0; gy < mGrid; gy++) {
        for (let gx = 0; gx < mGrid; gx++) {
          let off = 0;
          for (let dy = 0; dy < mSz; dy++) {
            for (let dx = 0; dx < mSz; dx++) {
              const src = seq[startIdx + (gy * mSz + dy) * grid + (gx * mSz + dx)];
              for (let d = 0; d < D; d++) merged[off++] = src[d];
            }
          }
          _projTok(merged);
        }
      }
    } else {
      for (let t = startIdx; t < N; t++) {
        let cur = seq[t];
        if (V.postLnW) { _vNorm(cur, V.postLnW, V.postLnB, tmpD); cur = tmpD; }
        if (V.mmInNormW) { _ln(cur, V.mmInNormW, V.mmInNormB, V.eps, tmpD); cur = tmpD; }
        if (V.mmNorm && V.mmNorm.length === cur.length) { rms(cur, V.mmNorm, V.eps, tmpD); cur = tmpD; }
        _projTok(cur);
      }
    }
    return { ok: true, embeddings: embeds, count: embeds.length, dim: V.outDim };
  };
  /* ---- WebGPU 高速化 Vision エンコーダ (Qwen3-VL / Qwen4-VL / CLIP / SigLIP 対応、27層 ViT の行列積を GPU 実行) ---- */
  const encodeImageAsync = async (V, img, gpu, isAborted) => {
    if (!gpu) return encodeImage(V, img);
    if (!V || !V.ok) return bad('vision');
    const sz = V.imageSize, P = V.patchSize, grid = (sz / P) | 0, nPatches = grid * grid, D = V.D, H = V.H, hd = V.hd;
    const chw = _imageToCHW(img, sz, V.mean, V.std);
    if (!chw) return bad('image');
    const hasCls = !!V.clsEmb, N = nPatches + (hasCls ? 1 : 0);
    const seq = new Array(N);
    const patchBuf = new Float64Array(3 * P * P), tmpD = new Float64Array(D), plane = sz * sz;
    if (hasCls) { const c0 = new Float64Array(D); for (let i = 0; i < D; i++) c0[i] = V.clsEmb[i]; seq[0] = c0; }
    for (let py = 0; py < grid; py++) {
      for (let px = 0; px < grid; px++) {
        let k = 0;
        for (let c = 0; c < 3; c++) {
          const cOff = c * plane;
          for (let dy = 0; dy < P; dy++) {
            const rowOff = cOff + (py * P + dy) * sz + px * P;
            for (let dx = 0; dx < P; dx++) patchBuf[k++] = chw[rowOff + dx];
          }
        }
        const tok = new Float64Array(D);
        mv(V.patchW, patchBuf, tok);
        if (V.patchB) for (let i = 0; i < D; i++) tok[i] += V.patchB[i];
        seq[(hasCls ? 1 : 0) + py * grid + px] = tok;
      }
    }
    if (V.posEmb) {
      const nPos = (V.posEmb.length / D) | 0;
      for (let t = 0; t < N && t < nPos; t++) for (let i = 0; i < D; i++) seq[t][i] += V.posEmb[t * D + i];
    }
    if (V.embNormW) for (let t = 0; t < N; t++) rms(seq[t], V.embNormW, V.eps, seq[t]);
    if (V.preLnW) for (let t = 0; t < N; t++) _ln(seq[t], V.preLnW, V.preLnB, V.eps, seq[t]);
    const _vNorm = (x, w, b, out) => { if (!b && V.useSilu) rms(x, w, V.eps, out); else _ln(x, w, b, V.eps, out); };
    const _vAct = (z) => V.useSilu ? (z / (1 + Math.exp(-z))) : _geluV(z, V.useQuickGelu);
    const hasAttn = V.blk.some((b2) => !b2.conv2d);
    const Qs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Ks = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const Vs = hasAttn ? Array.from({ length: N }, () => new Float64Array(D)) : null;
    const sc = hasAttn ? new Float64Array(N) : null, attnOut = new Float64Array(D), sc1 = 1 / Math.sqrt(hd);
    const maxVff = V.blk.reduce((m2, b2) => Math.max(m2, b2.up.r), 0);
    const qkvBuf = V.blk.some((b2) => b2.qkv) ? new Float64Array(3 * D) : null;
    const upBuf = maxVff > 0 ? new Float64Array(maxVff) : null;
    const gBuf = V.blk.some((b2) => b2.gate) ? new Float64Array(maxVff) : null;
    const startIdx = hasCls ? 1 : 0;
    for (let l = 0; l < V.L; l++) {
      if (isAborted && isAborted()) return bad('aborted');
      const B = V.blk[l];
      if (B.conv2d) return encodeImage(V, img);
      const kvDim = B.k ? B.k.r : D, hKv = Math.max(1, (kvDim / hd) | 0), gqaV = Math.max(1, (H / hKv) | 0);
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln1W, B.ln1B, tmpD);
        if (B.qkv) {
          await mvMaybeGpu(B.qkv, tmpD, qkvBuf, gpu);
          if (B.qkvB) for (let i = 0; i < 3 * D; i++) qkvBuf[i] += B.qkvB[i];
          for (let i = 0; i < D; i++) { Qs[t][i] = qkvBuf[i]; Ks[t][i] = qkvBuf[D + i]; Vs[t][i] = qkvBuf[2 * D + i]; }
        } else {
          await mvBatchMaybeGpu([B.q, B.k, B.v], tmpD, [Qs[t], Ks[t], Vs[t]], gpu);
          if (B.qB) for (let i = 0; i < D; i++) Qs[t][i] += B.qB[i];
          if (B.kB) for (let i = 0; i < kvDim; i++) Ks[t][i] += B.kB[i];
          if (B.vB) for (let i = 0; i < kvDim; i++) Vs[t][i] += B.vB[i];
        }
        if (B.qn) rmsHead(Qs[t], H, hd, B.qn, V.eps);
        if (B.kn) rmsHead(Ks[t], hKv, hd, B.kn, V.eps);
      }
      for (let t = 0; t < N; t++) {
        attnOut.fill(0);
        for (let hh = 0; hh < H; hh++) {
          const bq = hh * hd, bkv = ((hh / gqaV) | 0) * hd; let mx = -Infinity;
          for (let s = 0; s < N; s++) { let d = 0; for (let i = 0; i < hd; i++) d += Qs[t][bq + i] * Ks[s][bkv + i]; d *= sc1; sc[s] = d; if (d > mx) mx = d; }
          let z = 0; for (let s = 0; s < N; s++) { const e = Math.exp(sc[s] - mx); sc[s] = e; z += e; }
          const invZ = 1 / z;
          for (let s = 0; s < N; s++) { const w = sc[s] * invZ; for (let i = 0; i < hd; i++) attnOut[bq + i] += w * Vs[s][bkv + i]; }
        }
        await mvMaybeGpu(B.o, attnOut, tmpD, gpu);
        if (B.oB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.oB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
      const ff = B.up.r;
      for (let t = 0; t < N; t++) {
        _vNorm(seq[t], B.ln2W, B.ln2B, tmpD);
        if (B.gate) {
          await mvBatchMaybeGpu([B.up, B.gate], tmpD, [upBuf, gBuf], gpu);
          if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
          if (B.gateB) for (let i = 0; i < ff; i++) gBuf[i] += B.gateB[i];
          for (let i = 0; i < ff; i++) upBuf[i] *= _vAct(gBuf[i]);
        } else {
          await mvMaybeGpu(B.up, tmpD, upBuf, gpu);
          if (B.upB) for (let i = 0; i < ff; i++) upBuf[i] += B.upB[i];
          for (let i = 0; i < ff; i++) upBuf[i] = _vAct(upBuf[i]);
        }
        await mvMaybeGpu(B.down, upBuf, tmpD, gpu);
        if (B.downB) for (let i = 0; i < D; i++) seq[t][i] += tmpD[i] + B.downB[i];
        else for (let i = 0; i < D; i++) seq[t][i] += tmpD[i];
      }
    }
    const embeds = [];
    const h0 = V.mm0 ? new Float64Array(V.mm0.r) : null;
    const h2 = V.mm2 ? new Float64Array(V.mm2.r) : null;
    const _projTok = async (cur) => {
      if (V.mm0) {
        await mvMaybeGpu(V.mm0, cur, h0, gpu);
        if (V.mm0B) for (let i = 0; i < h0.length; i++) h0[i] += V.mm0B[i];
        if (V.mm2) {
          for (let i = 0; i < h0.length; i++) h0[i] = _geluV(h0[i], false);
          await mvMaybeGpu(V.mm2, h0, h2, gpu);
          if (V.mm2B) for (let i = 0; i < h2.length; i++) h2[i] += V.mm2B[i];
          embeds.push(Float32Array.from(h2));
        } else embeds.push(Float32Array.from(h0));
      } else embeds.push(Float32Array.from(cur));
    };
    const mSz = V.spatialMerge || 1;
    if (mSz > 1 && V.mm0 && V.mm0.c === D * mSz * mSz && (grid % mSz) === 0) {
      for (let t = startIdx; t < N; t++) {
        if (V.postLnW) _vNorm(seq[t], V.postLnW, V.postLnB, seq[t]);
        if (V.mmInNormW) _ln(seq[t], V.mmInNormW, V.mmInNormB, V.eps, seq[t]);
      }
      const mGrid = (grid / mSz) | 0, merged = new Float64Array(D * mSz * mSz);
      for (let gy = 0; gy < mGrid; gy++) {
        for (let gx = 0; gx < mGrid; gx++) {
          let off = 0;
          for (let dy = 0; dy < mSz; dy++) {
            for (let dx = 0; dx < mSz; dx++) {
              const src = seq[startIdx + (gy * mSz + dy) * grid + (gx * mSz + dx)];
              for (let d = 0; d < D; d++) merged[off++] = src[d];
            }
          }
          await _projTok(merged);
        }
      }
    } else {
      for (let t = startIdx; t < N; t++) {
        let cur = seq[t];
        if (V.postLnW) { _vNorm(cur, V.postLnW, V.postLnB, tmpD); cur = tmpD; }
        if (V.mmInNormW) { _ln(cur, V.mmInNormW, V.mmInNormB, V.eps, tmpD); cur = tmpD; }
        if (V.mmNorm && V.mmNorm.length === cur.length) { rms(cur, V.mmNorm, V.eps, tmpD); cur = tmpD; }
        await _projTok(cur);
      }
    }
    return { ok: true, embeddings: embeds, count: embeds.length, dim: V.outDim };
  };

  /* ---- ゼロ依存 WAV デコーダ & Log-Mel スペクトログラム (音声マルチモーダル用: Whisper / Granite Speech / Qwen-Audio 互換) ---- */
  const parseWav = (src) => {
    const u8 = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!u8 || u8.byteLength < 44) return bad('wav');
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    if (dv.getUint32(0, false) !== 0x52494646 || dv.getUint32(8, false) !== 0x57415645) return bad('wav');
    let p = 12, fmt = 1, ch = 1, sr = 16000, bps = 16, dataOff = -1, dataLen = 0;
    while (p + 8 <= u8.byteLength) {
      const id = dv.getUint32(p, false), sz = dv.getUint32(p + 4, true);
      p += 8;
      if (id === 0x666d7420 && sz >= 16) {
        fmt = dv.getUint16(p, true); ch = dv.getUint16(p + 2, true);
        sr = dv.getUint32(p + 4, true); bps = dv.getUint16(p + 14, true);
      } else if (id === 0x64617461) {
        dataOff = p; dataLen = Math.min(sz, u8.byteLength - p); break;
      }
      p += sz + (sz & 1);
    }
    if (dataOff < 0 || !ch || !sr) return bad('wav');
    const bytesPerSample = bps >> 3;
    if (!bytesPerSample) return bad('wav');
    const nFrames = (dataLen / (bytesPerSample * ch)) | 0;
    const pcm = new Float32Array(nFrames);
    for (let i = 0; i < nFrames; i++) {
      let acc = 0;
      for (let c = 0; c < ch; c++) {
        const o = dataOff + (i * ch + c) * bytesPerSample;
        if (fmt === 3 && bps === 32) acc += dv.getFloat32(o, true);
        else if (bps === 16) acc += dv.getInt16(o, true) / 32768;
        else if (bps === 8) acc += (u8[o] - 128) / 128;
        else if (bps === 32) acc += dv.getInt32(o, true) / 2147483648;
      }
      pcm[i] = acc / ch;
    }
    return { ok: true, sampleRate: sr, channels: ch, bitsPerSample: bps, durationSec: +(nFrames / sr).toFixed(3), pcm: pcm };
  };
  const computeMelSpectrogram = (pcm, sampleRate, opt) => {
    opt = opt || {};
    if (!pcm || !pcm.length) return bad('audio');
    const sr = sampleRate || 16000, nFft = opt.nFft || 400, hop = opt.hopLength || 160, nMels = opt.nMels || 80;
    const nBins = (nFft >> 1) + 1;
    const nFrames = Math.max(1, Math.floor((pcm.length - nFft) / hop) + 1);
    const win = new Float32Array(nFft);
    for (let i = 0; i < nFft; i++) win[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / nFft));
    const hzToMel = (hz) => 2595 * Math.log10(1 + hz / 700);
    const melToHz = (m) => 700 * (Math.pow(10, m / 2595) - 1);
    const mMin = hzToMel(0), mMax = hzToMel(sr / 2);
    const pts = new Float32Array(nMels + 2);
    for (let i = 0; i < nMels + 2; i++) pts[i] = Math.floor(((nFft + 1) * melToHz(mMin + (i * (mMax - mMin)) / (nMels + 1))) / sr);
    const out = new Float32Array(nFrames * nMels);
    const power = new Float32Array(nBins);
    const twoPiOverN = (2 * Math.PI) / nFft;
    /* 高速 DFT (最大 128 フレームまで直接計算、長尺は間引き) */
    const maxFrames = Math.min(nFrames, opt.maxFrames || 512);
    for (let fr = 0; fr < maxFrames; fr++) {
      const start = fr * hop;
      for (let k = 0; k < nBins; k++) {
        let re = 0, im = 0, angStep = twoPiOverN * k;
        for (let n = 0; n < nFft; n++) {
          const s = (start + n < pcm.length ? pcm[start + n] : 0) * win[n];
          const a = angStep * n;
          re += s * Math.cos(a); im -= s * Math.sin(a);
        }
        power[k] = re * re + im * im;
      }
      for (let m = 0; m < nMels; m++) {
        const left = pts[m] | 0, center = pts[m + 1] | 0, right = pts[m + 2] | 0;
        let e = 0;
        for (let k = left; k < center && k < nBins; k++) if (center > left) e += power[k] * ((k - left) / (center - left));
        for (let k = center; k <= right && k < nBins; k++) if (right > center) e += power[k] * ((right - k) / (right - center));
        out[fr * nMels + m] = Math.log10(Math.max(e, 1e-10));
      }
    }
    return { ok: true, frames: maxFrames, nMels: nMels, sampleRate: sr, durationSec: +(pcm.length / sr).toFixed(3), data: out.subarray(0, maxFrames * nMels) };
  };
  const prepareAttachment = (input) => {
    if (!input || typeof input !== 'object') return bad('input');
    const name = String(input.name || 'file');
    const ext = (name.split('.').pop() || '').toLowerCase();
    const mime = String(input.type || '').toLowerCase();
    if (mime.startsWith('image/') || /^(png|jpe?g|webp|gif|bmp)$/.test(ext) || (input.image || (input.width && input.height && input.data))) {
      return { ok: true, kind: 'image', name: name, image: input.image || input };
    }
    if (mime.startsWith('audio/') || ext === 'wav') {
      const w = input.pcm ? { ok: true, pcm: input.pcm, sampleRate: input.sampleRate || 16000, durationSec: +(input.pcm.length / (input.sampleRate || 16000)).toFixed(3) } : parseWav(input.data || input.buffer);
      if (!w.ok) return w;
      const mel = computeMelSpectrogram(w.pcm, w.sampleRate, { maxFrames: 64 });
      return { ok: true, kind: 'audio', name: name, sampleRate: w.sampleRate, durationSec: w.durationSec, mel: mel.ok ? mel : null };
    }
    let text = typeof input.text === 'string' ? input.text : '';
    if (!text && (input.data instanceof Uint8Array || input.buffer instanceof ArrayBuffer)) {
      const u8 = input.data instanceof Uint8Array ? input.data : new Uint8Array(input.buffer);
      text = utf8Soft(u8).s;
    }
    return { ok: true, kind: 'document', name: name, text: text, chars: text.length };
  };
  /* 128-bit xoshiro128** 擬似乱数生成器 (SplitMix32 初期化・周期 2^128-1・決定論的再現性) */
  const rng32 = (seed) => {
    let z = (seed >>> 0) || 0x9e3779b9;
    const sm = () => { z = (z + 0x9e3779b9) >>> 0; let t = z; t = Math.imul(t ^ (t >>> 16), 0x85ebca6b) >>> 0; t = Math.imul(t ^ (t >>> 13), 0xc2b2ae35) >>> 0; return (t ^ (t >>> 16)) >>> 0; };
    let s0 = sm(), s1 = sm(), s2 = sm(), s3 = sm();
    return () => {
      const r = Math.imul(s1, 5);
      const out = Math.imul((r << 7) | (r >>> 25), 9) >>> 0;
      const t = (s1 << 9) >>> 0;
      s2 ^= s0; s3 ^= s1; s1 ^= s2; s0 ^= s3;
      s2 ^= t;
      s3 = ((s3 << 11) | (s3 >>> 21)) >>> 0;
      return out / 4294967296;
    };
  };
  let _repScores = new Float32Array(0), _repMark = new Uint32Array(0), _repEpoch = 1;
  let _pickIdx = new Int32Array(256), _pickVal = new Float32Array(256), _pickProb = new Float32Array(256);
  const pick = (lg, temp, topk, R, ban, opt) => {
    const n = lg.length;
    if (!n) return 0;
    const topP = (opt && typeof opt.topP === 'number' && Number.isFinite(opt.topP) && opt.topP > 0 && opt.topP < 1) ? opt.topP : 1;
    const rep = (opt && typeof opt.repPenalty === 'number' && Number.isFinite(opt.repPenalty) && opt.repPenalty > 1) ? opt.repPenalty : 1;
    let scores = lg;
    if (rep > 1 && opt && opt.recentIds && opt.recentIds.length) {
      if (_repScores.length < n) { _repScores = new Float32Array(n); _repMark = new Uint32Array(n); _repEpoch = 1; }
      _repScores.set(lg);
      scores = _repScores;
      const ep = ++_repEpoch;
      if (ep === 0) { _repMark.fill(0); _repEpoch = 1; }
      const win = opt.repWindow || 64;
      const start = Math.max(0, opt.recentIds.length - win);
      for (let i = start; i < opt.recentIds.length; i++) {
        const id = opt.recentIds[i];
        if (id >= 0 && id < n && _repMark[id] !== ep) {
          _repMark[id] = ep;
          scores[id] = scores[id] > 0 ? scores[id] / rep : scores[id] * rep;
        }
      }
    }
    if (!(Number.isFinite(temp) && temp > 0)) {
      if (!ban) {
        let bi = 0, bv = scores[0], i = 1;
        const n4 = n - 3;
        for (; i < n4; i += 4) {
          const v0 = scores[i], v1 = scores[i + 1], v2 = scores[i + 2], v3 = scores[i + 3];
          if (v0 > bv) { bv = v0; bi = i; }
          if (v1 > bv) { bv = v1; bi = i + 1; }
          if (v2 > bv) { bv = v2; bi = i + 2; }
          if (v3 > bv) { bv = v3; bi = i + 3; }
        }
        for (; i < n; i++) if (scores[i] > bv) { bv = scores[i]; bi = i; }
        return bi;
      }
      let bi = -1, bv = -Infinity;
      for (let i = 0; i < n; i++) if (!ban[i] && scores[i] > bv) { bv = scores[i]; bi = i; }
      return bi >= 0 ? bi : 0;
    }
    const k = Math.max(1, Math.min((Number.isFinite(topk) && topk > 0 ? topk | 0 : 40), n));
    if (_pickIdx.length < k) { _pickIdx = new Int32Array(k); _pickVal = new Float32Array(k); _pickProb = new Float32Array(k); }
    let tLen = 0;
    for (let i = 0; i < n; i++) {
      if (ban && ban[i]) continue;
      const v = scores[i];
      if (!Number.isFinite(v)) continue;
      if (tLen < k) {
        let j = tLen++;
        while (j > 0 && _pickVal[j - 1] < v) { _pickIdx[j] = _pickIdx[j - 1]; _pickVal[j] = _pickVal[j - 1]; j--; }
        _pickIdx[j] = i; _pickVal[j] = v;
      } else if (v > _pickVal[k - 1]) {
        let j = k - 1;
        while (j > 0 && _pickVal[j - 1] < v) { _pickIdx[j] = _pickIdx[j - 1]; _pickVal[j] = _pickVal[j - 1]; j--; }
        _pickIdx[j] = i; _pickVal[j] = v;
      }
    }
    if (tLen === 0) return 0;
    const mx = _pickVal[0], invT = 1 / temp;
    let cdfSum = 0;
    for (let j = 0; j < tLen; j++) {
      cdfSum += Math.exp((_pickVal[j] - mx) * invT);
      _pickProb[j] = cdfSum;
    }
    let hi = tLen - 1;
    if (topP < 1 && hi > 0 && cdfSum > 0) {
      const pTarget = topP * cdfSum;
      let loP = 0, hiP = hi;
      while (loP < hiP) {
        const mid = (loP + hiP) >>> 1;
        if (_pickProb[mid] < pTarget) loP = mid + 1;
        else hiP = mid;
      }
      hi = loP;
    }
    const target = R() * _pickProb[hi];
    let lo = 0;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (_pickProb[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    return _pickIdx[lo];
  };
  /* 少しずつ 進む 作り手(画面の 1 こまや Worker の 1 切れで 呼ぶ)
   *   g = gen(M, ids, {max, temp, topk, seed, stop:[id…]})・g.run(ms) → { done, why, out:[id…], pos }・why: eos/max/ctx/stop */
  const gen = (M, ids, o) => {
    o = o || {};
    const S = session(M), R = rng32(o.seed == null ? 1 : o.seed), max = o.max || 256, stop = {};
    (o.stop || [2]).forEach((t) => { stop[t] = 1; });
    const G2 = { S: S, out: [], done: false, why: '', i: 0, ms: 0, n: 0 };
    if (!ids.length || ids.length >= M.ctx) { G2.done = true; G2.why = 'ctx'; }
    G2.run = (budget) => {
      if (G2.done) return G2;
      const now = typeof performance !== 'undefined' && performance.now ? () => performance.now() : () => Date.now();
      const t0 = now(), lim = budget == null ? Infinity : budget;
      while (!G2.done && now() - t0 < lim) {
        if (G2.i < ids.length) { const last = G2.i === ids.length - 1; if (!step(S, ids[G2.i], last)) { G2.done = true; G2.why = 'ctx'; break; } G2.i++; continue; }
        const nx = pick(S.logits, o.temp || 0, o.topk || 40, R, o.ban, { topP: o.top_p !== undefined ? o.top_p : o.topP, repPenalty: o.repetition_penalty !== undefined ? o.repetition_penalty : o.repPenalty, recentIds: G2.out, repWindow: o.repeat_last_n || 64 });
        G2.out.push(nx); G2.n++;
        if (stop[nx]) { G2.done = true; G2.why = 'eos'; break; }
        if (G2.out.length >= max) { G2.done = true; G2.why = 'max'; break; }
        if (!step(S, nx, true)) { G2.done = true; G2.why = 'ctx'; break; }
      }
      G2.ms += now() - t0;
      return G2;
    };
    G2.stop = () => { if (!G2.done) { G2.done = true; G2.why = 'stop'; } };
    return G2;
  };

  /* ---- Worker と 画面の どちらでも(Worker が 作れない 端末は 画面で 少しずつ)----
   *   Worker を起動できない・途中で停止した場合はメインスレッドへ自動フォールバックする（モバイル・組込みブラウザ等でも動作）。
   *   起きた 合図は Worker の 頭の 'hi'。opt.hiMs(既定 8 秒)待って 来なければ 画面へ。作り手は 種で 決まる=画面で やり直しても 同じ 字が 出る
   *   (もう 渡した 字は 渡さない)。持ち込みの 大きな 模型(8MB 超)は 写しを 持たない=落ちたら 読み直しを 頼む('worker')。 */
  const SRC = (typeof document !== 'undefined' && document.currentScript && document.currentScript.src) || '';
  const runner = (opt) => {
    opt = opt || {};
    let W = null, M = null, seq = 0, keep = null, hiT = 0; const wait = {};
    const R2 = { mode: () => (W ? 'worker' : 'page'), model: () => M, cur: null, fell: '' };
    const pageLoad = (buf) => { const m = parse(new Uint8Array(buf)); M = m.ok ? load(m) : m; return M.ok ? { ok: true, info: info(M) } : { ok: false, why: M.why }; };
    const pageGen = (ids, o, onTok, res, skip) => {
      if (!M || !M.ok) { res({ ok: false, why: 'noload' }); return; }
      const g = gen(M, ids, o); R2.cur = g; let seen = 0; skip = skip | 0;
      const tick = () => {
        g.run(o && o.slice ? o.slice : 12);
        while (seen < g.out.length) { if (onTok && seen >= skip) onTok(g.out[seen]); seen++; }
        if (g.done) { R2.cur = null; res({ ok: true, out: g.out, why: g.why, ms: g.ms, n: g.n }); } else setTimeout(tick, 0);
      };
      tick();
    };
    /* Worker を やめて 画面で 続ける(待って いる 頼みは 全部 画面で やり直す) */
    const fall = (why) => {
      if (hiT) { clearTimeout(hiT); hiT = 0; }
      if (W) { try { W.terminate(); } catch (e) { /* もう ない */ } }
      W = null; R2.fell = why || 'worker';
      const ks = Object.keys(wait).map(Number).sort((x, y) => x - y);
      for (const k of ks) {
        const f = wait[k]; delete wait[k];
        if (f.op === 'load') { keep = f.buf && f.buf.byteLength <= KEEP ? f.buf : null; f.res(pageLoad(f.buf)); continue; }
        if (!M && keep) pageLoad(keep);
        if (!M || !M.ok) { f.res({ ok: false, why: 'worker' }); continue; }
        if (f.stop) { f.res({ ok: true, out: f.out, why: 'stop', ms: 0, n: f.out.length }); continue; }
        pageGen(f.ids, f.o, f.onTok, f.res, f.out.length);
      }
    };
    const src = opt.src || SRC, WK = opt.Worker || (typeof Worker === 'function' ? Worker : null);
    if (opt.worker !== false && src && WK) {
      try {
        W = new WK(src);
        W.onmessage = (ev) => {
          const d = ev.data || {};
          if (d.op === 'hi') { if (hiT) { clearTimeout(hiT); hiT = 0; } return; }
          const f = wait[d.id]; if (!f) return;
          if (d.op === 'tok') { f.out.push(d.t); if (f.onTok) f.onTok(d.t); return; }
          delete wait[d.id]; if (d.op === 'loaded' && d.ok) keep = f.buf && f.buf.byteLength <= KEEP ? f.buf : null;
          f.res(d);
        };
        W.onerror = (e) => { if (e && e.preventDefault) e.preventDefault(); fall('worker'); };
        hiT = setTimeout(() => { hiT = 0; fall('slow'); }, opt.hiMs || 8000);
      } catch (e) { W = null; R2.fell = 'make'; }
    }
    R2.load = (buf) => new Promise((res) => {
      if (W) { const id = ++seq; wait[id] = { op: 'load', buf: buf, res: res }; try { W.postMessage({ op: 'load', id: id, buf: buf }); } catch (e) { fall('post'); } return; }
      const d = pageLoad(buf); keep = null; res(d);
    });
    R2.loadUrl = async (url, lopt) => {
      const f = await fetchModel(url, lopt);
      if (!f.ok) return f;
      const r = await R2.load(f.buffer);
      if (r && r.ok) r.cached = !!f.cached;
      return r;
    };
    R2.gen = (ids, o, onTok) => new Promise((res) => {
      if (W) { const id = ++seq; R2.cur = id; wait[id] = { op: 'gen', ids: ids, o: o, onTok: onTok, res: res, out: [] }; try { W.postMessage({ op: 'gen', id: id, ids: ids, o: o }); } catch (e) { fall('post'); } return; }
      pageGen(ids, o, onTok, res, 0);
    });
    R2.stop = () => {
      if (W && R2.cur && wait[R2.cur]) { wait[R2.cur].stop = 1; W.postMessage({ op: 'stop', id: R2.cur }); }
      else if (R2.cur && R2.cur.stop) R2.cur.stop();
    };
    R2.close = () => { if (hiT) { clearTimeout(hiT); hiT = 0; } if (W) W.terminate(); W = null; M = null; keep = null; };
    return R2;
  };
  const KEEP = 8 * 1024 * 1024;   /* Worker 異常終了時の フォールバック用 バッファ保持上限 */
  const _matN = (w) => (w ? (w.r * w.c) : 0);
  const _arrN = (a) => (a ? a.length : 0);
  const _countParams = (M) => {
    let n = _matN(M.E) + (M.O && M.O !== M.E ? _matN(M.O) : 0) + _arrN(M.nf) + _arrN(M.nfB) + _arrN(M.posEmb) + _arrN(M.embNormW) + _arrN(M.embNormB);
    if (Array.isArray(M.blk)) {
      for (let i = 0; i < M.blk.length; i++) {
        const b = M.blk[i];
        n += _arrN(b.n1) + _arrN(b.n1b) + _arrN(b.n2) + _arrN(b.n2b) + _arrN(b.pan) + _arrN(b.pfn) + (b.lsc !== undefined ? 1 : 0);
        if (b.shortconv) n += _matN(b.shortconv.inProj) + _arrN(b.shortconv.conv) + _matN(b.shortconv.outProj);
        else if (b.mamba2) n += _matN(b.mamba2.inProj) + _arrN(b.mamba2.conv) + _arrN(b.mamba2.convBias) + _arrN(b.mamba2.dtBias) + _arrN(b.mamba2.ssmA) + _arrN(b.mamba2.ssmD) + _arrN(b.mamba2.norm) + _matN(b.mamba2.outProj);
        else if (b.deltanet) n += _matN(b.deltanet.qkv) + _arrN(b.deltanet.conv) + _arrN(b.deltanet.ssmA) + _arrN(b.deltanet.dtBias) + _matN(b.deltanet.alpha) + _matN(b.deltanet.beta) + _arrN(b.deltanet.norm) + _matN(b.deltanet.outProj) + _matN(b.deltanet.gate);
        else if (b.rwkv) n += _matN(b.rwkv.rW) + _matN(b.rwkv.kW) + _matN(b.rwkv.vW) + _matN(b.rwkv.oW) + _arrN(b.rwkv.decay) + _arrN(b.rwkv.first) + _matN(b.rwkv.ckW) + _matN(b.rwkv.cvW) + _matN(b.rwkv.crW);
        else n += _matN(b.qkv) + _arrN(b.qkvB) + _matN(b.q) + _matN(b.k) + _matN(b.v) + _matN(b.o) + _matN(b.attnGate) + _arrN(b.qb) + _arrN(b.kb) + _arrN(b.vb) + _arrN(b.ob) + _arrN(b.qn) + _arrN(b.kn);
        if (b.moe) {
          n += _matN(b.moe.router);
          for (const ex of b.moe.experts) n += _matN(ex.g) + _matN(ex.u) + _matN(ex.d);
          if (b.moe.shared) n += _matN(b.moe.shared.g) + _matN(b.moe.shared.u) + _matN(b.moe.shared.d);
        } else if (!b.rwkv) {
          n += _matN(b.g) + _matN(b.u) + _arrN(b.uB) + _matN(b.d) + _arrN(b.dB);
        }
      }
    }
    return n;
  };
  const info = (M) => ({ name: M.name, kind: M.kind, V: M.V, D: M.D, L: M.L, H: M.H, H_kv: M.H_kv || M.H, FF: M.FF, ctx: M.ctx, params: _countParams(M) });
  /* Worker の 中(この ファイル 自身を Worker として 読んだ 時) */
  if (typeof window === 'undefined' && typeof importScripts === 'function' && typeof postMessage === 'function' && G === self) {
    let WM = null; const live = {};
    self.onmessage = (ev) => {
      const d = ev.data || {};
      if (d.op === 'load') { const m = parse(new Uint8Array(d.buf)); WM = m.ok ? load(m) : m; postMessage(WM.ok ? { op: 'loaded', id: d.id, ok: true, info: info(WM) } : { op: 'loaded', id: d.id, ok: false, why: WM.why }); return; }
      if (d.op === 'stop') { if (live[d.id]) live[d.id].stop(); return; }
      if (d.op === 'gen') {
        if (!WM || !WM.ok) { postMessage({ op: 'end', id: d.id, ok: false, why: 'noload' }); return; }
        const g = gen(WM, d.ids || [], d.o || {}); live[d.id] = g; let seen = 0;
        const tick = () => {
          g.run(20);
          while (seen < g.out.length) { postMessage({ op: 'tok', id: d.id, t: g.out[seen] }); seen++; }
          if (g.done) { delete live[d.id]; postMessage({ op: 'end', id: d.id, ok: true, out: g.out, why: g.why, ms: g.ms, n: g.n }); } else setTimeout(tick, 0);
        };
        tick();
      }
    };
    postMessage({ op: 'hi' });   /* 起きた 合図(来なければ 画面が 自分で 動かす) */
  }

  /* 「模型の箱」の 一覧の 一行(型・形・大きさ) */
  const describe = (m) => !m || !m.ok ? [] : m.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, bytes: t.nbytes, run: t.run }));

  /* ---- リモートモデル取得(SSRF/Egress境界検証 + リダイレクト再検証 + IPv4-mapped/展開IPv6 + ストリーミング上限 + Cache API)---- */
  const isPrivateHost = (h) => {
    const host = String(h || '').trim().toLowerCase().replace(/^\[|\]$/g, '').split('%')[0].replace(/\.+$/, '');
    if (!host) return true;
    if (host === 'localhost' || host.endsWith('.localhost') || host === 'metadata.google.internal' || host.endsWith('.internal') || host === 'metadata' || host === '0.0.0.0' || host === '::' || host === '::1') return true;
    /* Expanded IPv6 unspecified / loopback (0:0:0:0:0:0:0:0, 0:0:0:0:0:0:0:1) */
    if (/^(?:0{1,4}:){7}0{0,3}[01]$/.test(host)) return true;
    /* IPv4-mapped IPv6 (dotted, compressed ::ffff:7f00:1, or expanded 0:0:0:0:0:ffff:7f00:1) */
    const v4d = /^(?:::|(?:0{1,4}:){5})ffff:(\d+\.\d+\.\d+\.\d+)$/.exec(host);
    if (v4d) return isPrivateHost(v4d[1]);
    const v4h = /^(?:::|(?:0{1,4}:){5})ffff:([0-9a-f]{1,4}):([0-9a-f]{1,4})$/.exec(host);
    if (v4h) {
      const hi = parseInt(v4h[1], 16), lo = parseInt(v4h[2], 16);
      return isPrivateHost(`${(hi >> 8) & 255}.${hi & 255}.${(lo >> 8) & 255}.${lo & 255}`);
    }
    const v4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
    if (v4) {
      const a = Number(v4[1]), b = Number(v4[2]);
      if (a === 0 || a === 10 || a === 127 || a >= 224) return true;
      if (a === 169 && b === 254) return true;
      if (a === 192 && b === 168) return true;
      if (a === 172 && b >= 16 && b <= 31) return true;
      if (a === 100 && b >= 64 && b <= 127) return true;
    }
    /* IPv6 ULA (fc00::/7), link-local (fe80::/10 = fe80..febf), multicast (ff00::/8), NAT64 (64:ff9b::/96) */
    if (/^(fc|fd|fe[89ab]|ff|64:ff9b:)/i.test(host)) return true;
    return false;
  };
  const isSafeUrl = (u, opt) => {
    if (typeof u !== 'string') return false;
    const s = u.trim();
    if (!s || /[\x00-\x1f\x7f]/.test(s)) return false;
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(s)) {
      if (!/^https?:/i.test(s)) return false;
      try {
        const parsed = new URL(s);
        if (parsed.username || parsed.password) return false;
        if (!(opt && opt.allowLocal) && isPrivateHost(parsed.hostname)) return false;
      } catch (e) { return false; }
      return true;
    }
    return !s.startsWith('//');
  };
  const fetchModel = async (url, opt) => {
    opt = opt || {};
    if (!isSafeUrl(url, { allowLocal: !!opt.allowLocal })) return bad('url');
    const maxBytes = typeof opt.maxBytes === 'number' ? opt.maxBytes : limits().file;
    const useCache = opt.cache !== false && typeof caches !== 'undefined' && caches && typeof caches.open === 'function';
    const cacheName = opt.cacheName || 'nanojsllm-models-v1';
    const onProg = typeof opt.onProgress === 'function' ? opt.onProgress : null;
    try {
      let c = null;
      if (useCache) {
        try {
          c = await caches.open(cacheName);
          const hit = await c.match(url);
          if (hit) {
            const buf = await hit.arrayBuffer();
            if (buf.byteLength > maxBytes) return bad('file');
            if (onProg) onProg({ loaded: buf.byteLength, total: buf.byteLength, pct: 100, cached: true });
            return { ok: true, buffer: buf, cached: true };
          }
        } catch (e) { c = null; }
      }
      if (typeof fetch !== 'function') return bad('nofetch');
      const baseInit = opt.fetchInit ? Object.assign({}, opt.fetchInit) : {};
      if (opt.signal) baseInit.signal = opt.signal;
      const maxHops = typeof opt.maxRedirects === 'number' ? Math.max(0, opt.maxRedirects) : 5;
      let curUrl = url, resp = null;
      for (let hop = 0; hop <= maxHops; hop++) {
        const init = Object.assign({}, baseInit, { redirect: 'manual' });
        resp = await fetch(curUrl, init);
        if (!resp) return bad('http:0');
        if (resp.type === 'opaqueredirect') return bad('redirect');
        if (resp.status >= 300 && resp.status < 400) {
          const loc = resp.headers && resp.headers.get && resp.headers.get('location');
          if (!loc || hop === maxHops) return bad('redirect');
          let nextUrl = '';
          try { nextUrl = new URL(loc, curUrl).href; } catch (e) { return bad('url'); }
          if (!isSafeUrl(nextUrl, { allowLocal: !!opt.allowLocal })) return bad('url');
          curUrl = nextUrl;
          continue;
        }
        break;
      }
      if (!resp || !resp.ok) return bad('http:' + (resp ? resp.status : 0));
      const total = Number(resp.headers && resp.headers.get && resp.headers.get('content-length')) || 0;
      if (total > maxBytes) return bad('file');
      if (resp.body && typeof resp.body.getReader === 'function') {
        const reader = resp.body.getReader(), chunks = [];
        let loaded = 0;
        while (true) {
          const rd = await reader.read();
          if (rd.done) break;
          loaded += rd.value.byteLength;
          if (loaded > maxBytes) { try { await reader.cancel(); } catch (e) {} return bad('file'); }
          chunks.push(rd.value);
          if (onProg) onProg({ loaded: loaded, total: total, pct: total ? Math.min(100, Math.round((loaded / total) * 100)) : null, cached: false });
        }
        const out = new Uint8Array(loaded);
        let p = 0;
        for (const ch of chunks) { out.set(ch, p); p += ch.byteLength; }
        const buf = out.buffer;
        if (c && typeof Response === 'function') {
          try { await c.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) { /* 容量超過等は 無視 */ }
        }
        return { ok: true, buffer: buf, cached: false };
      }
      const buf = await resp.arrayBuffer();
      if (buf.byteLength > maxBytes) return bad('file');
      if (onProg) onProg({ loaded: buf.byteLength, total: buf.byteLength, pct: 100, cached: false });
      if (c && typeof Response === 'function') {
        try { await c.put(url, new Response(buf.slice(0), { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) { /* 無視 */ }
      }
      return { ok: true, buffer: buf, cached: false };
    } catch (e) {
      return bad('fetch');
    }
  };

  /* ---- ゼロ依存 WebGPU アクセラレータ(重み常駐キャッシュ + F32/Q8_0/Q4_0 シェーダ・非対応時は CPU フォールバック)---- */
  const createGpuBackend = async () => {
    try {
      if (typeof navigator === 'undefined' || !navigator.gpu || typeof navigator.gpu.requestAdapter !== 'function') return null;
      let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (!adapter) adapter = await navigator.gpu.requestAdapter();
      if (!adapter) return null;
      const reqLimits = {};
      if (adapter.limits) {
        if (adapter.limits.maxStorageBufferBindingSize > 134217728) reqLimits.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 2147483644);
        if (adapter.limits.maxBufferSize > 268435456) reqLimits.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 2147483644);
      }
      let device = null;
      try { device = await adapter.requestDevice(Object.keys(reqLimits).length ? { requiredLimits: reqLimits } : undefined); }
      catch (_) {
        try {
          const fb = {};
          if (adapter.limits && adapter.limits.maxStorageBufferBindingSize > 134217728) fb.maxStorageBufferBindingSize = Math.min(adapter.limits.maxStorageBufferBindingSize, 536870912);
          if (adapter.limits && adapter.limits.maxBufferSize > 268435456) fb.maxBufferSize = Math.min(adapter.limits.maxBufferSize, 1073741824);
          device = await adapter.requestDevice(Object.keys(fb).length ? { requiredLimits: fb } : undefined);
        } catch (_2) { device = await adapter.requestDevice(); }
      }
      if (!device || typeof GPUBufferUsage === 'undefined') return null;
      const maxBindBytes = (device.limits && device.limits.maxStorageBufferBindingSize) || 134217728;
      const maxBufBytes = (device.limits && device.limits.maxBufferSize) || 268435456;

      const wgslReduce = [
        '  sh[tid] = acc;',
        '  workgroupBarrier();',
        '  if (tid < 32u) { sh[tid] = sh[tid] + sh[tid + 32u]; } workgroupBarrier();',
        '  if (tid < 16u) { sh[tid] = sh[tid] + sh[tid + 16u]; } workgroupBarrier();',
        '  if (tid < 8u)  { sh[tid] = sh[tid] + sh[tid + 8u];  } workgroupBarrier();',
        '  if (tid < 4u)  { sh[tid] = sh[tid] + sh[tid + 4u];  } workgroupBarrier();',
        '  if (tid < 2u)  { sh[tid] = sh[tid] + sh[tid + 2u];  } workgroupBarrier();',
        '  if (tid == 0u && i < dims.r) { y[i] = sh[0] + sh[1]; }',
        '}'
      ].join('\n');

      const wgslReduce4 = [
        '  sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2; sh3[tid] = a3;',
        '  workgroupBarrier();',
        '  if (tid < 32u) { sh0[tid] += sh0[tid + 32u]; sh1[tid] += sh1[tid + 32u]; sh2[tid] += sh2[tid + 32u]; sh3[tid] += sh3[tid + 32u]; } workgroupBarrier();',
        '  if (tid < 16u) { sh0[tid] += sh0[tid + 16u]; sh1[tid] += sh1[tid + 16u]; sh2[tid] += sh2[tid + 16u]; sh3[tid] += sh3[tid + 16u]; } workgroupBarrier();',
        '  if (tid < 8u)  { sh0[tid] += sh0[tid + 8u];  sh1[tid] += sh1[tid + 8u];  sh2[tid] += sh2[tid + 8u];  sh3[tid] += sh3[tid + 8u];  } workgroupBarrier();',
        '  if (tid < 4u)  { sh0[tid] += sh0[tid + 4u];  sh1[tid] += sh1[tid + 4u];  sh2[tid] += sh2[tid + 4u];  sh3[tid] += sh3[tid + 4u];  } workgroupBarrier();',
        '  if (tid < 2u)  { sh0[tid] += sh0[tid + 2u];  sh1[tid] += sh1[tid + 2u];  sh2[tid] += sh2[tid + 2u];  sh3[tid] += sh3[tid + 2u];  } workgroupBarrier();',
        '  if (tid == 0u) {',
        '    if (i0 < dims.r) { y[i0] = sh0[0] + sh0[1]; }',
        '    if (i0 + 1u < dims.r) { y[i0 + 1u] = sh1[0] + sh1[1]; }',
        '    if (i0 + 2u < dims.r) { y[i0 + 2u] = sh2[0] + sh2[1]; }',
        '    if (i0 + 3u < dims.r) { y[i0 + 3u] = sh3[0] + sh3[1]; }',
        '  }',
        '}'
      ].join('\n');

      const wgslF32 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> w: array<f32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let c = dims.c; let c4 = c & ~3u;',
        '    let o0 = i0 * c; let o1 = min(i0 + 1u, dims.r - 1u) * c; let o2 = min(i0 + 2u, dims.r - 1u) * c; let o3 = min(i0 + 3u, dims.r - 1u) * c;',
        '    for (var j: u32 = tid * 4u; j < c4; j = j + 256u) {',
        '      let xv = vec4<f32>(x[j], x[j + 1u], x[j + 2u], x[j + 3u]);',
        '      a0 += dot(vec4<f32>(w[o0 + j], w[o0 + j + 1u], w[o0 + j + 2u], w[o0 + j + 3u]), xv);',
        '      a1 += dot(vec4<f32>(w[o1 + j], w[o1 + j + 1u], w[o1 + j + 2u], w[o1 + j + 3u]), xv);',
        '      a2 += dot(vec4<f32>(w[o2 + j], w[o2 + j + 1u], w[o2 + j + 2u], w[o2 + j + 3u]), xv);',
        '      a3 += dot(vec4<f32>(w[o3 + j], w[o3 + j + 1u], w[o3 + j + 2u], w[o3 + j + 3u]), xv);',
        '    }',
        '    for (var j: u32 = c4 + tid; j < c; j = j + 64u) { let xv = x[j]; a0 += w[o0 + j] * xv; a1 += w[o1 + j] * xv; a2 += w[o2 + j] * xv; a3 += w[o3 + j] * xv; }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ8 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u;',
        '    let sb0 = i0 * nb; let sb1 = min(i0 + 1u, rm1) * nb; let sb2 = min(i0 + 2u, rm1) * nb; let sb3 = min(i0 + 3u, rm1) * nb;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 4u;',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let q0 = (sb0 + b) * 8u; let q1 = (sb1 + b) * 8u; let q2 = (sb2 + b) * 8u; let q3 = (sb3 + b) * 8u;',
        '      for (var k: u32 = k0; k < k0 + 4u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let xv = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        d0 += dot(vec4<f32>(unpack4xI8(q[q0 + k])), xv);',
        '        d1 += dot(vec4<f32>(unpack4xI8(q[q1 + k])), xv);',
        '        d2 += dot(vec4<f32>(unpack4xI8(q[q2 + k])), xv);',
        '        d3 += dot(vec4<f32>(unpack4xI8(q[q3 + k])), xv);',
        '      }',
        '      a0 += d0 * sc[sb0 + b]; a1 += d1 * sc[sb1 + b]; a2 += d2 * sc[sb2 + b]; a3 += d3 * sc[sb3 + b];',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u;',
        '    let sb0 = i0 * nb; let sb1 = min(i0 + 1u, rm1) * nb; let sb2 = min(i0 + 2u, rm1) * nb; let sb3 = min(i0 + 3u, rm1) * nb;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 2u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u); let c8 = vec4<f32>(8.0);',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let q0 = (sb0 + b) * 4u; let q1 = (sb1 + b) * 4u; let q2 = (sb2 + b) * 4u; let q3 = (sb3 + b) * 4u;',
        '      for (var k: u32 = k0; k < k0 + 2u; k = k + 1u) {',
        '        let bx = xo + k * 4u;',
        '        let xa = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        let xb = vec4<f32>(x[bx + 16u], x[bx + 17u], x[bx + 18u], x[bx + 19u]);',
        '        let u0 = unpack4xU8(q[q0 + k]); d0 += dot(vec4<f32>(u0 & m15) - c8, xa) + dot(vec4<f32>(u0 >> sh4) - c8, xb);',
        '        let u1 = unpack4xU8(q[q1 + k]); d1 += dot(vec4<f32>(u1 & m15) - c8, xa) + dot(vec4<f32>(u1 >> sh4) - c8, xb);',
        '        let u2 = unpack4xU8(q[q2 + k]); d2 += dot(vec4<f32>(u2 & m15) - c8, xa) + dot(vec4<f32>(u2 >> sh4) - c8, xb);',
        '        let u3 = unpack4xU8(q[q3 + k]); d3 += dot(vec4<f32>(u3 & m15) - c8, xa) + dot(vec4<f32>(u3 >> sh4) - c8, xb);',
        '      }',
        '      a0 += d0 * sc[sb0 + b]; a1 += d1 * sc[sb1 + b]; a2 += d2 * sc[sb2 + b]; a3 += d3 * sc[sb3 + b];',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ4K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn q4k_sc(s0: u32, s1: u32, s2: u32, g: u32) -> vec4<u32> {',
        '  if (g < 2u) { let sh0 = g * 16u; let sh1 = sh0 + 8u; return vec4<u32>((s0 >> sh0) & 63u, (s1 >> sh0) & 63u, (s0 >> sh1) & 63u, (s1 >> sh1) & 63u); }',
        '  let sh0 = (g - 2u) * 16u; let sh1 = sh0 + 8u; let bA = (s2 >> sh0) & 255u; let bB = (s2 >> sh1) & 255u;',
        '  return vec4<u32>((bA & 15u) | ((((s0 >> sh0) >> 6u) & 3u) << 4u), (bA >> 4u) | ((((s1 >> sh0) >> 6u) & 3u) << 4u), (bB & 15u) | ((((s0 >> sh1) >> 6u) & 3u) << 4u), (bB >> 4u) | ((((s1 >> sh1) >> 6u) & 3u) << 4u));',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nbK = dims.c >> 8u; let rm1 = dims.r - 1u; let g = tid & 3u; let b0 = tid >> 2u;',
        '    let rw0 = i0 * nbK * 36u; let rw1 = min(i0 + 1u, rm1) * nbK * 36u; let rw2 = min(i0 + 2u, rm1) * nbK * 36u; let rw3 = min(i0 + 3u, rm1) * nbK * 36u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u);',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = b * 36u; let xo = b * 256u + g * 64u;',
        '      let w0 = rw0 + bo; let w1 = rw1 + bo; let w2 = rw2 + bo; let w3 = rw3 + bo;',
        '      let qo0 = w0 + 4u + g * 8u; let qo1 = w1 + 4u + g * 8u; let qo2 = w2 + 4u + g * 8u; let qo3 = w3 + 4u + g * 8u;',
        '      var p01: f32 = 0.0; var p02: f32 = 0.0; var p11: f32 = 0.0; var p12: f32 = 0.0;',
        '      var p21: f32 = 0.0; var p22: f32 = 0.0; var p31: f32 = 0.0; var p32: f32 = 0.0;',
        '      var xs1: f32 = 0.0; var xs2: f32 = 0.0;',
        '      for (var k: u32 = 0u; k < 8u; k = k + 1u) {',
        '        let bx = xo + k * 4u;',
        '        let xa = vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]);',
        '        let xb = vec4<f32>(x[bx + 32u], x[bx + 33u], x[bx + 34u], x[bx + 35u]);',
        '        xs1 += xa.x + xa.y + xa.z + xa.w; xs2 += xb.x + xb.y + xb.z + xb.w;',
        '        let u0 = unpack4xU8(raw[qo0 + k]); p01 += dot(vec4<f32>(u0 & m15), xa); p02 += dot(vec4<f32>(u0 >> sh4), xb);',
        '        let u1 = unpack4xU8(raw[qo1 + k]); p11 += dot(vec4<f32>(u1 & m15), xa); p12 += dot(vec4<f32>(u1 >> sh4), xb);',
        '        let u2 = unpack4xU8(raw[qo2 + k]); p21 += dot(vec4<f32>(u2 & m15), xa); p22 += dot(vec4<f32>(u2 >> sh4), xb);',
        '        let u3 = unpack4xU8(raw[qo3 + k]); p31 += dot(vec4<f32>(u3 & m15), xa); p32 += dot(vec4<f32>(u3 >> sh4), xb);',
        '      }',
        '      let dp0 = unpack2x16float(raw[w0]); let sc0 = q4k_sc(raw[w0 + 1u], raw[w0 + 2u], raw[w0 + 3u], g);',
        '      a0 += dp0.x * (f32(sc0.x) * p01 + f32(sc0.z) * p02) - dp0.y * (f32(sc0.y) * xs1 + f32(sc0.w) * xs2);',
        '      let dp1 = unpack2x16float(raw[w1]); let sc1 = q4k_sc(raw[w1 + 1u], raw[w1 + 2u], raw[w1 + 3u], g);',
        '      a1 += dp1.x * (f32(sc1.x) * p11 + f32(sc1.z) * p12) - dp1.y * (f32(sc1.y) * xs1 + f32(sc1.w) * xs2);',
        '      let dp2 = unpack2x16float(raw[w2]); let sc2 = q4k_sc(raw[w2 + 1u], raw[w2 + 2u], raw[w2 + 3u], g);',
        '      a2 += dp2.x * (f32(sc2.x) * p21 + f32(sc2.z) * p22) - dp2.y * (f32(sc2.y) * xs1 + f32(sc2.w) * xs2);',
        '      let dp3 = unpack2x16float(raw[w3]); let sc3 = q4k_sc(raw[w3 + 1u], raw[w3 + 2u], raw[w3 + 3u], g);',
        '      a3 += dp3.x * (f32(sc3.x) * p31 + f32(sc3.z) * p32) - dp3.y * (f32(sc3.y) * xs1 + f32(sc3.w) * xs2);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslQ6K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_i8(o: u32) -> f32 { let v = r_u8(o); return f32(select(i32(v), i32(v) - 256, v > 127u)); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        'fn q6k_sub(bo: u32, half: u32, is: u32, l0: u32, xh: u32) -> f32 {',
        '  let d = r_f16(bo + 208u); let ql = bo + half * 64u; let qh = bo + 128u + half * 32u; let sc = bo + 192u + half * 8u;',
        '  let sc0 = r_i8(sc + is); let sc2 = r_i8(sc + is + 2u); let sc4 = r_i8(sc + is + 4u); let sc6 = r_i8(sc + is + 6u);',
        '  var p0: f32 = 0.0; var p2: f32 = 0.0; var p4: f32 = 0.0; var p6: f32 = 0.0;',
        '  for (var l: u32 = l0; l < l0 + 16u; l = l + 1u) {',
        '    let qv = r_u8(qh + l); let loa = r_u8(ql + l); let lob = r_u8(ql + l + 32u);',
        '    p0 += f32(i32((loa & 15u) | ((qv & 3u) << 4u)) - 32) * x[xh + l];',
        '    p2 += f32(i32((lob & 15u) | (((qv >> 2u) & 3u) << 4u)) - 32) * x[xh + l + 32u];',
        '    p4 += f32(i32((loa >> 4u) | (((qv >> 4u) & 3u) << 4u)) - 32) * x[xh + l + 64u];',
        '    p6 += f32(i32((lob >> 4u) | (((qv >> 6u) & 3u) << 4u)) - 32) * x[xh + l + 96u];',
        '  }',
        '  return d * (sc0 * p0 + sc2 * p2 + sc4 * p4 + sc6 * p6);',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nbK = dims.c >> 8u; let rm1 = dims.r - 1u; let rB = nbK * 210u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    let sub = tid & 3u; let half = sub >> 1u; let is = sub & 1u; let b0 = tid >> 2u; let l0 = is << 4u;',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let bo = b * 210u; let xh = b * 256u + half * 128u;',
        '      a0 += q6k_sub(rb0 + bo, half, is, l0, xh); a1 += q6k_sub(rb1 + bo, half, is, l0, xh);',
        '      a2 += q6k_sub(rb2 + bo, half, is, l0, xh); a3 += q6k_sub(rb3 + bo, half, is, l0, xh);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslPTQ1 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn ptq1_blk(wo: u32, xo: u32) -> f32 {',
        '  let w0 = raw[wo]; let w1 = raw[wo + 1u]; let w2 = raw[wo + 2u]; let w3 = raw[wo + 3u];',
        '  let w4 = raw[wo + 4u]; let w5 = raw[wo + 5u]; let w6 = raw[wo + 6u];',
        '  let d = unpack2x16float(w6 >> 16u).x; var s: f32 = 0.0;',
        '  var p = w0;',
        '  for (var m: u32 = 0u; m < 4u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w1;',
        '  for (var m: u32 = 4u; m < 8u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w2;',
        '  for (var m: u32 = 8u; m < 12u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w3;',
        '  for (var m: u32 = 12u; m < 16u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+m] + lut[l0+1u]*x[xo+16u+m] + lut[l0+2u]*x[xo+32u+m] + lut[l0+3u]*x[xo+48u+m] + lut[l0+4u]*x[xo+64u+m]; }',
        '  p = w4;',
        '  for (var m: u32 = 0u; m < 4u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+80u+m] + lut[l0+1u]*x[xo+88u+m] + lut[l0+2u]*x[xo+96u+m] + lut[l0+3u]*x[xo+104u+m] + lut[l0+4u]*x[xo+112u+m]; }',
        '  p = w5;',
        '  for (var m: u32 = 4u; m < 8u; m = m + 1u) { let l0 = (p & 255u) * 5u; p = p >> 8u; s += lut[l0]*x[xo+80u+m] + lut[l0+1u]*x[xo+88u+m] + lut[l0+2u]*x[xo+96u+m] + lut[l0+3u]*x[xo+104u+m] + lut[l0+4u]*x[xo+112u+m]; }',
        '  let h0 = (w6 & 255u) * 5u; let h1 = ((w6 >> 8u) & 255u) * 5u;',
        '  s += lut[h0]*x[xo+120u] + lut[h1]*x[xo+121u] + lut[h0+1u]*x[xo+122u] + lut[h1+1u]*x[xo+123u] + lut[h0+2u]*x[xo+124u] + lut[h1+2u]*x[xo+125u] + lut[h0+3u]*x[xo+126u] + lut[h1+3u]*x[xo+127u];',
        '  return s * d;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb128 = dims.c >> 7u; let rm1 = dims.r - 1u; let rW = nb128 * 7u;',
        '    let rw0 = i0 * rW; let rw1 = min(i0 + 1u, rm1) * rW; let rw2 = min(i0 + 2u, rm1) * rW; let rw3 = min(i0 + 3u, rm1) * rW;',
        '    for (var b: u32 = tid; b < nb128; b = b + 64u) {',
        '      let bo = b * 7u; let xo = b * 128u;',
        '      a0 += ptq1_blk(rw0 + bo, xo); a1 += ptq1_blk(rw1 + bo, xo); a2 += ptq1_blk(rw2 + bo, xo); a3 += ptq1_blk(rw3 + bo, xo);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslActMul = [
        'struct ActCfg { n: u32, mode: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ActCfg;',
        '@group(0) @binding(1) var<storage, read> g: array<f32>;',
        '@group(0) @binding(2) var<storage, read> u: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  let gv = g[i];',
        '  if (cfg.mode == 1u) { out[i] = 0.5 * gv * (1.0 + tanh(0.79788456 * (gv + 0.044715 * gv * gv * gv))) * u[i]; }',
        '  else { out[i] = (gv / (1.0 + exp(-gv))) * u[i]; }',
        '}'
      ].join('\n');

      const wgslT158 = [
        'struct Dims { r: u32, c: u32, scale: f32, _pad: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let cb = dims.c >> 2u; let rbo = i * cb;',
        '    for (var b: u32 = tid; b < cb; b = b + 64u) {',
        '      let byte = r_u8(rbo + b); let xo = b * 4u;',
        '      let t0 = f32(i32(byte & 3u) - 1); let t1 = f32(i32((byte >> 2u) & 3u) - 1);',
        '      let t2 = f32(i32((byte >> 4u) & 3u) - 1); let t3 = f32(i32((byte >> 6u) & 3u) - 1);',
        '      acc = acc + select(t0, 0.0, (byte & 3u) == 3u) * x[xo]',
        '                + select(t1, 0.0, ((byte >> 2u) & 3u) == 3u) * x[xo + 1u]',
        '                + select(t2, 0.0, ((byte >> 4u) & 3u) == 3u) * x[xo + 2u]',
        '                + select(t3, 0.0, ((byte >> 6u) & 3u) == 3u) * x[xo + 3u];',
        '    }',
        '    acc = acc * dims.scale;',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ4NL = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nb = dims.c >> 5u; let rbo = i * nb * 18u;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = rbo + b * 18u; let xo = b * 32u; let d = r_f16(bo); var s: f32 = 0.0;',
        '      for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '        let v = r_u8(bo + 2u + j);',
        '        s = s + lut[v & 15u] * x[xo + j] + lut[v >> 4u] * x[xo + 16u + j];',
        '      }',
        '      acc = acc + d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslMXFP4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'const KMX = array<f32, 16>(0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);',
        'fn mxfp4_blk(bo: u32, xl0: vec4<f32>, xl1: vec4<f32>, xl2: vec4<f32>, xl3: vec4<f32>, xh0: vec4<f32>, xh1: vec4<f32>, xh2: vec4<f32>, xh3: vec4<f32>) -> f32 {',
        '  let e = (raw[bo >> 2u] >> ((bo & 3u) * 8u)) & 255u;',
        '  let d = select(bitcast<f32>((e - 1u) << 23u), select(5.877471754e-39, 2.938735877e-39, e == 0u), e < 2u);',
        '  let bo1 = bo + 1u; let w1 = bo1 >> 2u; let s1 = (bo1 & 3u) * 8u;',
        '  var q0: u32; var q1: u32; var q2: u32; var q3: u32;',
        '  if (s1 == 0u) {',
        '    q0 = raw[w1]; q1 = raw[w1 + 1u]; q2 = raw[w1 + 2u]; q3 = raw[w1 + 3u];',
        '  } else {',
        '    let rs1 = 32u - s1;',
        '    let a0 = raw[w1]; let a1 = raw[w1 + 1u]; let a2 = raw[w1 + 2u]; let a3 = raw[w1 + 3u]; let a4 = raw[w1 + 4u];',
        '    q0 = (a0 >> s1) | (a1 << rs1); q1 = (a1 >> s1) | (a2 << rs1); q2 = (a2 >> s1) | (a3 << rs1); q3 = (a3 >> s1) | (a4 << rs1);',
        '  }',
        '  var s: f32 = dot(vec4<f32>(KMX[q0 & 15u], KMX[(q0 >> 8u) & 15u], KMX[(q0 >> 16u) & 15u], KMX[(q0 >> 24u) & 15u]), xl0)',
        '             + dot(vec4<f32>(KMX[(q0 >> 4u) & 15u], KMX[(q0 >> 12u) & 15u], KMX[(q0 >> 20u) & 15u], KMX[(q0 >> 28u) & 15u]), xh0);',
        '  s += dot(vec4<f32>(KMX[q1 & 15u], KMX[(q1 >> 8u) & 15u], KMX[(q1 >> 16u) & 15u], KMX[(q1 >> 24u) & 15u]), xl1)',
        '     + dot(vec4<f32>(KMX[(q1 >> 4u) & 15u], KMX[(q1 >> 12u) & 15u], KMX[(q1 >> 20u) & 15u], KMX[(q1 >> 28u) & 15u]), xh1);',
        '  s += dot(vec4<f32>(KMX[q2 & 15u], KMX[(q2 >> 8u) & 15u], KMX[(q2 >> 16u) & 15u], KMX[(q2 >> 24u) & 15u]), xl2)',
        '     + dot(vec4<f32>(KMX[(q2 >> 4u) & 15u], KMX[(q2 >> 12u) & 15u], KMX[(q2 >> 20u) & 15u], KMX[(q2 >> 28u) & 15u]), xh2);',
        '  s += dot(vec4<f32>(KMX[q3 & 15u], KMX[(q3 >> 8u) & 15u], KMX[(q3 >> 16u) & 15u], KMX[(q3 >> 24u) & 15u]), xl3)',
        '     + dot(vec4<f32>(KMX[(q3 >> 4u) & 15u], KMX[(q3 >> 12u) & 15u], KMX[(q3 >> 20u) & 15u], KMX[(q3 >> 28u) & 15u]), xh3);',
        '  return d * s;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 5u; let rm1 = dims.r - 1u; let rB = nb * 17u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = b * 17u; let xo = b * 32u;',
        '      let xl0 = vec4<f32>(x[xo], x[xo+1u], x[xo+2u], x[xo+3u]); let xl1 = vec4<f32>(x[xo+4u], x[xo+5u], x[xo+6u], x[xo+7u]);',
        '      let xl2 = vec4<f32>(x[xo+8u], x[xo+9u], x[xo+10u], x[xo+11u]); let xl3 = vec4<f32>(x[xo+12u], x[xo+13u], x[xo+14u], x[xo+15u]);',
        '      let xh0 = vec4<f32>(x[xo+16u], x[xo+17u], x[xo+18u], x[xo+19u]); let xh1 = vec4<f32>(x[xo+20u], x[xo+21u], x[xo+22u], x[xo+23u]);',
        '      let xh2 = vec4<f32>(x[xo+24u], x[xo+25u], x[xo+26u], x[xo+27u]); let xh3 = vec4<f32>(x[xo+28u], x[xo+29u], x[xo+30u], x[xo+31u]);',
        '      a0 += mxfp4_blk(rb0 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a1 += mxfp4_blk(rb1 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a2 += mxfp4_blk(rb2 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '      a3 += mxfp4_blk(rb3 + bo, xl0, xl1, xl2, xl3, xh0, xh1, xh2, xh3);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslAccumScale = [
        'struct AccCfg { n: u32, wBits: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: AccCfg;',
        '@group(0) @binding(1) var<storage, read> src: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> dst: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  dst[i] = dst[i] + src[i] * bitcast<f32>(cfg.wBits);',
        '}'
      ].join('\n');

      const wgslIQ2XXS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 66u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 66u; let d = r_f16(bo); var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let qo = bo + 2u + ib * 8u;',
        '        let aux1 = r_u8(qo+4u) | (r_u8(qo+5u)<<8u) | (r_u8(qo+6u)<<16u) | (r_u8(qo+7u)<<24u);',
        '        let db = d * (0.5 + f32(aux1 >> 28u)) * 0.25; var s: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let go = r_u8(qo + l) * 8u; let sg = g_u8(17408u + ((aux1 >> (7u * l)) & 127u));',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '        }',
        '        acc += db * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ2XS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 74u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 74u; let d = r_f16(bo); let so = bo + 66u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let sc = r_u8(so + ib); let db0 = d * (0.5 + f32(sc & 15u)) * 0.25; let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25; let qo = bo + 2u + ib * 8u;',
        '        var s0: f32 = 0.0; var s1: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let qv = r_u8(qo + l * 2u) | (r_u8(qo + l * 2u + 1u) << 8u);',
        '          let go = 2048u + (qv & 511u) * 8u; let sg = g_u8(17408u + (qv >> 9u)); var s: f32 = 0.0;',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          if (l < 2u) { s0 += s; } else { s1 += s; }',
        '        }',
        '        acc += db0 * s0 + db1 * s1;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ2S = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 82u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 82u; let d = r_f16(bo); let qhO = bo + 66u; let so = bo + 74u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let sc = r_u8(so + ib); let db0 = d * (0.5 + f32(sc & 15u)) * 0.25; let db1 = d * (0.5 + f32(sc >> 4u)) * 0.25;',
        '        let qh = r_u8(qhO + ib); let qo = bo + 2u + ib * 4u; let sgO = bo + 34u + ib * 4u;',
        '        var s0: f32 = 0.0; var s1: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let go = 6144u + (r_u8(qo + l) | ((qh << (8u - 2u * l)) & 0x300u)) * 8u; let sg = r_u8(sgO + l); var s: f32 = 0.0;',
        '          for (var j: u32 = 0u; j < 8u; j = j + 1u) { s += f32(g_u8(go + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          if (l < 2u) { s0 += s; } else { s1 += s; }',
        '        }',
        '        acc += db0 * s0 + db1 * s1;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ3XXS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 98u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 98u; let d = r_f16(bo); let sso = bo + 66u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let ao = sso + ib * 4u;',
        '        let aux = r_u8(ao) | (r_u8(ao+1u)<<8u) | (r_u8(ao+2u)<<16u) | (r_u8(ao+3u)<<24u);',
        '        let db = d * (0.5 + f32(aux >> 28u)) * 0.5; let qo = bo + 2u + ib * 8u; var s: f32 = 0.0;',
        '        for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '          let sg = g_u8(17408u + ((aux >> (7u * l)) & 127u)); let g1 = 14336u + r_u8(qo + l * 2u) * 4u; let g2 = 14336u + r_u8(qo + l * 2u + 1u) * 4u;',
        '          for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g1 + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '          for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g2 + j)) * select(x[xo], -x[xo], (sg & (1u << (j + 4u))) != 0u); xo = xo + 1u; }',
        '        }',
        '        acc += db * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ3S = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> grids: array<u32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn g_u8(o: u32) -> u32 { return (grids[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 110u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 110u; let d = r_f16(bo); let qhO = bo + 66u; let sgBase = bo + 74u; let scO = bo + 106u; var xo = b * 256u;',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 2u) {',
        '        let sc = r_u8(scO + (ib >> 1u)); let db1 = d * f32(1u + 2u * (sc & 15u)); let db2 = d * f32(1u + 2u * (sc >> 4u));',
        '        for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '          let dl = select(db2, db1, half == 0u); let qh = r_u8(qhO + ib + half); let qo = bo + 2u + (ib + half) * 8u; let sgO = sgBase + (ib + half) * 4u; var s: f32 = 0.0;',
        '          for (var l: u32 = 0u; l < 4u; l = l + 1u) {',
        '            let g1 = 15360u + (r_u8(qo + l * 2u) | ((qh << (8u - 2u * l)) & 256u)) * 4u;',
        '            let g2 = 15360u + (r_u8(qo + l * 2u + 1u) | ((qh << (7u - 2u * l)) & 256u)) * 4u;',
        '            let sg = r_u8(sgO + l);',
        '            for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g1 + j)) * select(x[xo], -x[xo], (sg & (1u << j)) != 0u); xo = xo + 1u; }',
        '            for (var j: u32 = 0u; j < 4u; j = j + 1u) { s += f32(g_u8(g2 + j)) * select(x[xo], -x[xo], (sg & (1u << (j + 4u))) != 0u); xo = xo + 1u; }',
        '          }',
        '          acc += dl * s;',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ2K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 84u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 84u; let d = r_f16(bo + 80u); let dm = r_f16(bo + 82u);',
        '      var is: u32 = 0u; var xo = b * 256u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + 16u + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          let sc0 = r_u8(bo + is); is = is + 1u; let d0 = d * f32(sc0 & 15u); let m0 = dm * f32(sc0 >> 4u);',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { acc += (d0 * f32((r_u8(qo + l) >> shift) & 3u) - m0) * x[xo]; xo = xo + 1u; }',
        '          let sc1 = r_u8(bo + is); is = is + 1u; let d1 = d * f32(sc1 & 15u); let m1 = dm * f32(sc1 >> 4u);',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { acc += (d1 * f32((r_u8(qo + 16u + l) >> shift) & 3u) - m1) * x[xo]; xo = xo + 1u; }',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ3K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_u32u(o: u32) -> u32 { return r_u8(o) | (r_u8(o+1u) << 8u) | (r_u8(o+2u) << 16u) | (r_u8(o+3u) << 24u); }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 110u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 110u; let d = r_f16(bo + 108u);',
        '      let a0 = r_u32u(bo + 96u); let a1 = r_u32u(bo + 100u); let a2 = r_u32u(bo + 104u);',
        '      let p0 = (a0 & 0x0f0f0f0fu) | ((a2 & 0x03030303u) << 4u);',
        '      let p1 = (a1 & 0x0f0f0f0fu) | (((a2 >> 2u) & 0x03030303u) << 4u);',
        '      let p2 = ((a0 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 4u) & 0x03030303u) << 4u);',
        '      let p3 = ((a1 >> 4u) & 0x0f0f0f0fu) | (((a2 >> 6u) & 0x03030303u) << 4u);',
        '      var sc: array<f32, 16>;',
        '      for (var k: u32 = 0u; k < 4u; k = k + 1u) {',
        '        sc[k] = f32(i32((p0 >> (k * 8u)) & 63u) - 32); sc[4u + k] = f32(i32((p1 >> (k * 8u)) & 63u) - 32);',
        '        sc[8u + k] = f32(i32((p2 >> (k * 8u)) & 63u) - 32); sc[12u + k] = f32(i32((p3 >> (k * 8u)) & 63u) - 32);',
        '      }',
        '      var is: u32 = 0u; var xo = b * 256u; var m: u32 = 1u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + 32u + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          let dl0 = d * sc[is]; is = is + 1u;',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { let qv = f32(i32((r_u8(qo + l) >> shift) & 3u) - select(4, 0, (r_u8(bo + l) & m) != 0u)); acc += dl0 * qv * x[xo]; xo = xo + 1u; }',
        '          let dl1 = d * sc[is]; is = is + 1u;',
        '          for (var l: u32 = 0u; l < 16u; l = l + 1u) { let qv = f32(i32((r_u8(qo + 16u + l) >> shift) & 3u) - select(4, 0, (r_u8(bo + 16u + l) & m) != 0u)); acc += dl1 * qv * x[xo]; xo = xo + 1u; }',
        '          m = m << 1u;',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslQ5K = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 176u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 176u; let d = r_f16(bo); let dm = r_f16(bo + 2u); let so = bo + 4u; let qh = bo + 16u;',
        '      var sc: array<u32, 8>; var mn: array<u32, 8>;',
        '      for (var j: u32 = 0u; j < 4u; j = j + 1u) { sc[j] = r_u8(so + j) & 63u; mn[j] = r_u8(so + j + 4u) & 63u; }',
        '      for (var j: u32 = 4u; j < 8u; j = j + 1u) { sc[j] = (r_u8(so + j + 4u) & 15u) | ((r_u8(so + j - 4u) >> 6u) << 4u); mn[j] = (r_u8(so + j + 4u) >> 4u) | ((r_u8(so + j) >> 6u) << 4u); }',
        '      for (var g: u32 = 0u; g < 4u; g = g + 1u) {',
        '        let d1 = d * f32(sc[g * 2u]); let m1 = dm * f32(mn[g * 2u]); let d2 = d * f32(sc[g * 2u + 1u]); let m2 = dm * f32(mn[g * 2u + 1u]);',
        '        let u1 = 1u << (g * 2u); let u2 = 1u << (g * 2u + 1u); let qo = bo + 48u + g * 32u; let xo = b * 256u + g * 64u;',
        '        for (var l: u32 = 0u; l < 32u; l = l + 1u) {',
        '          let v = r_u8(qo + l); let hb = r_u8(qh + l);',
        '          acc += (d1 * f32((v & 15u) + select(0u, 16u, (hb & u1) != 0u)) - m1) * x[xo + l] + (d2 * f32((v >> 4u) + select(0u, 16u, (hb & u2) != 0u)) - m2) * x[xo + 32u + l];',
        '        }',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslIQ4XS = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 136u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 136u; let d = r_f16(bo); let sh2 = r_u8(bo + 2u) | (r_u8(bo + 3u) << 8u);',
        '      for (var ib: u32 = 0u; ib < 8u; ib = ib + 1u) {',
        '        let ls = ((r_u8(bo + 4u + (ib >> 1u)) >> (4u * (ib & 1u))) & 15u) | (((sh2 >> (2u * ib)) & 3u) << 4u);',
        '        let dl = d * f32(i32(ls) - 32); let qo = bo + 8u + ib * 16u; let xo = b * 256u + ib * 32u;',
        '        var s: f32 = 0.0;',
        '        for (var j: u32 = 0u; j < 16u; j = j + 1u) { let v = r_u8(qo + j); s += lut[v & 15u] * x[xo + j] + lut[v >> 4u] * x[xo + 16u + j]; }',
        '        acc += dl * s;',
        '      }',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslTQ1 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> lut: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 54u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 54u; let d = r_f16(bo + 52u); var s: f32 = 0.0; var xi = b * 256u;',
        '      for (var tr: u32 = 0u; tr < 5u; tr = tr + 1u) { for (var m: u32 = 0u; m < 32u; m = m + 1u) { s += lut[r_u8(bo + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      for (var tr: u32 = 0u; tr < 5u; tr = tr + 1u) { for (var m: u32 = 0u; m < 16u; m = m + 1u) { s += lut[r_u8(bo + 32u + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      for (var tr: u32 = 0u; tr < 4u; tr = tr + 1u) { for (var m: u32 = 0u; m < 4u; m = m + 1u) { s += lut[r_u8(bo + 48u + m) * 5u + tr] * x[xi]; xi = xi + 1u; } }',
        '      acc += d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslTQ2 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x; var acc: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let nbK = dims.c >> 8u; let rbo = i * nbK * 66u;',
        '    for (var b: u32 = tid; b < nbK; b = b + 64u) {',
        '      let bo = rbo + b * 66u; let d = r_f16(bo + 64u); var s: f32 = 0.0; var xi = b * 256u;',
        '      for (var half: u32 = 0u; half < 2u; half = half + 1u) {',
        '        let qo = bo + half * 32u;',
        '        for (var shift: u32 = 0u; shift < 8u; shift = shift + 2u) {',
        '          for (var l: u32 = 0u; l < 32u; l = l + 1u) { s += (f32((r_u8(qo + l) >> shift) & 3u) - 1.0) * x[xi]; xi = xi + 1u; }',
        '        }',
        '      }',
        '      acc += d * s;',
        '    }',
        '  }',
        wgslReduce
      ].join('\n');

      const wgslSiluScale = [
        'struct SsCfg { n: u32, scBits: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: SsCfg;',
        '@group(0) @binding(1) var<storage, read> src: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> dst: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.n) { return; }',
        '  let v = src[i] * bitcast<f32>(cfg.scBits);',
        '  dst[i] = v / (1.0 + exp(-v));',
        '}'
      ].join('\n');

      const wgslHcGateMean = [
        'struct HcCfg { D: u32, hc: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: HcCfg;',
        '@group(0) @binding(1) var<storage, read> xn: array<f32>;',
        '@group(0) @binding(2) var<storage, read> gate: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i >= cfg.D) { return; }',
        '  var acc: f32 = 0.0;',
        '  for (var s: u32 = 0u; s < cfg.hc; s = s + 1u) { let idx = s * cfg.D + i; acc += xn[idx] / (1.0 + exp(-gate[idx])); }',
        '  out[i] = acc / f32(cfg.hc);',
        '}'
      ].join('\n');

      const wgslQ2G64 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn r_u8(o: u32) -> u32 { return (raw[o >> 2u] >> ((o & 3u) * 8u)) & 255u; }',
        'fn r_f16(o: u32) -> f32 { return unpack2x16float(r_u8(o) | (r_u8(o + 1u) << 8u)).x; }',
        'fn q2g_blk(bo: u32, xo: u32) -> f32 {',
        '  let d = r_f16(bo); var s: f32 = 0.0;',
        '  for (var j: u32 = 0u; j < 16u; j = j + 1u) {',
        '    let v = r_u8(bo + 2u + j); let jo = xo + j * 4u;',
        '    s += dot(vec4<f32>(f32(v & 3u) - 1.0, f32((v >> 2u) & 3u) - 1.0, f32((v >> 4u) & 3u) - 1.0, f32((v >> 6u) & 3u) - 1.0), vec4<f32>(x[jo], x[jo + 1u], x[jo + 2u], x[jo + 3u]));',
        '  }',
        '  return d * s;',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i0 = (wid.y * nwg.x + wid.x) * 4u; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i0 < dims.r) {',
        '    let nb = dims.c >> 6u; let rm1 = dims.r - 1u; let rB = nb * 18u;',
        '    let rb0 = i0 * rB; let rb1 = min(i0 + 1u, rm1) * rB; let rb2 = min(i0 + 2u, rm1) * rB; let rb3 = min(i0 + 3u, rm1) * rB;',
        '    for (var b: u32 = tid; b < nb; b = b + 64u) {',
        '      let bo = b * 18u; let xo = b * 64u;',
        '      a0 += q2g_blk(rb0 + bo, xo); a1 += q2g_blk(rb1 + bo, xo); a2 += q2g_blk(rb2 + bo, xo); a3 += q2g_blk(rb3 + bo, xo);',
        '    }',
        '  }',
        wgslReduce4
      ].join('\n');

      const wgslReduceBatch4 = [
        '  sh0[tid] = a0; sh1[tid] = a1; sh2[tid] = a2; sh3[tid] = a3; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh0[tid] += sh0[tid + st]; sh1[tid] += sh1[tid + st]; sh2[tid] += sh2[tid + st]; sh3[tid] += sh3[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u && i < dims.r) { y[i] = sh0[0]; y[dims.r + i] = sh1[0]; y[dims.r * 2u + i] = sh2[0]; y[dims.r * 3u + i] = sh3[0]; }',
        '}'
      ].join('\n');

      const wgslF32Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> w: array<f32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let base = i * c; let c2 = c * 2u; let c3 = c * 3u;',
        '    for (var j: u32 = tid; j < c; j = j + 64u) {',
        '      let wv = w[base + j];',
        '      a0 += wv * x[j]; a1 += wv * x[c + j]; a2 += wv * x[c2 + j]; a3 += wv * x[c3 + j];',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ8Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 5u; let sb = i * nb; let c2 = c * 2u; let c3 = c * 3u;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 4u;',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let qb = (sb + b) * 8u;',
        '      for (var k: u32 = k0; k < k0 + 4u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let wv = vec4<f32>(unpack4xI8(q[qb + k]));',
        '        d0 += dot(wv, vec4<f32>(x[bx], x[bx + 1u], x[bx + 2u], x[bx + 3u]));',
        '        d1 += dot(wv, vec4<f32>(x[c + bx], x[c + bx + 1u], x[c + bx + 2u], x[c + bx + 3u]));',
        '        d2 += dot(wv, vec4<f32>(x[c2 + bx], x[c2 + bx + 1u], x[c2 + bx + 2u], x[c2 + bx + 3u]));',
        '        d3 += dot(wv, vec4<f32>(x[c3 + bx], x[c3 + bx + 1u], x[c3 + bx + 2u], x[c3 + bx + 3u]));',
        '      }',
        '      let s = sc[sb + b]; a0 += d0 * s; a1 += d1 * s; a2 += d2 * s; a3 += d3 * s;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ4Batch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> q: array<u32>;',
        '@group(0) @binding(2) var<storage, read> sc: array<f32>;',
        '@group(0) @binding(3) var<storage, read> x: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nb = c >> 5u; let sb = i * nb; let c2 = c * 2u; let c3 = c * 3u;',
        '    let sub = tid & 1u; let b0 = tid >> 1u; let k0 = sub * 2u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u); let c8 = vec4<f32>(8.0);',
        '    for (var b: u32 = b0; b < nb; b = b + 32u) {',
        '      var d0: f32 = 0.0; var d1: f32 = 0.0; var d2: f32 = 0.0; var d3: f32 = 0.0;',
        '      let xo = b * 32u; let qb = (sb + b) * 4u;',
        '      for (var k: u32 = k0; k < k0 + 2u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let u = unpack4xU8(q[qb + k]);',
        '        let wl = vec4<f32>(u & m15) - c8; let wh = vec4<f32>(u >> sh4) - c8;',
        '        d0 += dot(wl, vec4<f32>(x[bx], x[bx+1u], x[bx+2u], x[bx+3u])) + dot(wh, vec4<f32>(x[bx+16u], x[bx+17u], x[bx+18u], x[bx+19u]));',
        '        let bx1 = c + bx; d1 += dot(wl, vec4<f32>(x[bx1], x[bx1+1u], x[bx1+2u], x[bx1+3u])) + dot(wh, vec4<f32>(x[bx1+16u], x[bx1+17u], x[bx1+18u], x[bx1+19u]));',
        '        let bx2 = c2 + bx; d2 += dot(wl, vec4<f32>(x[bx2], x[bx2+1u], x[bx2+2u], x[bx2+3u])) + dot(wh, vec4<f32>(x[bx2+16u], x[bx2+17u], x[bx2+18u], x[bx2+19u]));',
        '        let bx3 = c3 + bx; d3 += dot(wl, vec4<f32>(x[bx3], x[bx3+1u], x[bx3+2u], x[bx3+3u])) + dot(wh, vec4<f32>(x[bx3+16u], x[bx3+17u], x[bx3+18u], x[bx3+19u]));',
        '      }',
        '      let s = sc[sb + b]; a0 += d0 * s; a1 += d1 * s; a2 += d2 * s; a3 += d3 * s;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslQ4KBatch4 = [
        'struct Dims { r: u32, c: u32 };',
        '@group(0) @binding(0) var<uniform> dims: Dims;',
        '@group(0) @binding(1) var<storage, read> raw: array<u32>;',
        '@group(0) @binding(2) var<storage, read> x: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> y: array<f32>;',
        'var<workgroup> sh0: array<f32, 64>; var<workgroup> sh1: array<f32, 64>; var<workgroup> sh2: array<f32, 64>; var<workgroup> sh3: array<f32, 64>;',
        'fn q4k_sc(s0: u32, s1: u32, s2: u32, g: u32) -> vec4<u32> {',
        '  if (g < 2u) { let sh0 = g * 16u; let sh1 = sh0 + 8u; return vec4<u32>((s0 >> sh0) & 63u, (s1 >> sh0) & 63u, (s0 >> sh1) & 63u, (s1 >> sh1) & 63u); }',
        '  let sh0 = (g - 2u) * 16u; let sh1 = sh0 + 8u; let bA = (s2 >> sh0) & 255u; let bB = (s2 >> sh1) & 255u;',
        '  return vec4<u32>((bA & 15u) | ((((s0 >> sh0) >> 6u) & 3u) << 4u), (bA >> 4u) | ((((s1 >> sh0) >> 6u) & 3u) << 4u), (bB & 15u) | ((((s0 >> sh1) >> 6u) & 3u) << 4u), (bB >> 4u) | ((((s1 >> sh1) >> 6u) & 3u) << 4u));',
        '}',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let i = wid.y * nwg.x + wid.x; let tid = lid.x;',
        '  var a0: f32 = 0.0; var a1: f32 = 0.0; var a2: f32 = 0.0; var a3: f32 = 0.0;',
        '  if (i < dims.r) {',
        '    let c = dims.c; let nbK = c >> 8u; let g = tid & 3u; let b0 = tid >> 2u; let rw = i * nbK * 36u; let c2 = c * 2u; let c3 = c * 3u;',
        '    let m15 = vec4<u32>(15u); let sh4 = vec4<u32>(4u);',
        '    for (var b: u32 = b0; b < nbK; b = b + 16u) {',
        '      let w0 = rw + b * 36u; let qo = w0 + 4u + g * 8u; let xo = b * 256u + g * 64u;',
        '      var p01: f32 = 0.0; var p02: f32 = 0.0; var xs01: f32 = 0.0; var xs02: f32 = 0.0;',
        '      var p11: f32 = 0.0; var p12: f32 = 0.0; var xs11: f32 = 0.0; var xs12: f32 = 0.0;',
        '      var p21: f32 = 0.0; var p22: f32 = 0.0; var xs21: f32 = 0.0; var xs22: f32 = 0.0;',
        '      var p31: f32 = 0.0; var p32: f32 = 0.0; var xs31: f32 = 0.0; var xs32: f32 = 0.0;',
        '      for (var k: u32 = 0u; k < 8u; k = k + 1u) {',
        '        let bx = xo + k * 4u; let u = unpack4xU8(raw[qo + k]);',
        '        let wl = vec4<f32>(u & m15); let wh = vec4<f32>(u >> sh4);',
        '        let x0a = vec4<f32>(x[bx], x[bx+1u], x[bx+2u], x[bx+3u]); let x0b = vec4<f32>(x[bx+32u], x[bx+33u], x[bx+34u], x[bx+35u]);',
        '        xs01 += x0a.x+x0a.y+x0a.z+x0a.w; xs02 += x0b.x+x0b.y+x0b.z+x0b.w; p01 += dot(wl, x0a); p02 += dot(wh, x0b);',
        '        let bx1 = c + bx; let x1a = vec4<f32>(x[bx1], x[bx1+1u], x[bx1+2u], x[bx1+3u]); let x1b = vec4<f32>(x[bx1+32u], x[bx1+33u], x[bx1+34u], x[bx1+35u]);',
        '        xs11 += x1a.x+x1a.y+x1a.z+x1a.w; xs12 += x1b.x+x1b.y+x1b.z+x1b.w; p11 += dot(wl, x1a); p12 += dot(wh, x1b);',
        '        let bx2 = c2 + bx; let x2a = vec4<f32>(x[bx2], x[bx2+1u], x[bx2+2u], x[bx2+3u]); let x2b = vec4<f32>(x[bx2+32u], x[bx2+33u], x[bx2+34u], x[bx2+35u]);',
        '        xs21 += x2a.x+x2a.y+x2a.z+x2a.w; xs22 += x2b.x+x2b.y+x2b.z+x2b.w; p21 += dot(wl, x2a); p22 += dot(wh, x2b);',
        '        let bx3 = c3 + bx; let x3a = vec4<f32>(x[bx3], x[bx3+1u], x[bx3+2u], x[bx3+3u]); let x3b = vec4<f32>(x[bx3+32u], x[bx3+33u], x[bx3+34u], x[bx3+35u]);',
        '        xs31 += x3a.x+x3a.y+x3a.z+x3a.w; xs32 += x3b.x+x3b.y+x3b.z+x3b.w; p31 += dot(wl, x3a); p32 += dot(wh, x3b);',
        '      }',
        '      let dp = unpack2x16float(raw[w0]); let sc = q4k_sc(raw[w0 + 1u], raw[w0 + 2u], raw[w0 + 3u], g);',
        '      let d1 = dp.x * f32(sc.x); let m1 = dp.y * f32(sc.y); let d2 = dp.x * f32(sc.z); let m2 = dp.y * f32(sc.w);',
        '      a0 += d1 * p01 + d2 * p02 - m1 * xs01 - m2 * xs02;',
        '      a1 += d1 * p11 + d2 * p12 - m1 * xs11 - m2 * xs12;',
        '      a2 += d1 * p21 + d2 * p22 - m1 * xs21 - m2 * xs22;',
        '      a3 += d1 * p31 + d2 * p32 - m1 * xs31 - m2 * xs32;',
        '    }',
        '  }',
        wgslReduceBatch4
      ].join('\n');

      const wgslRmsNorm = [
        'struct RmsCfg { n: u32, eps: f32 };',
        '@group(0) @binding(0) var<uniform> cfg: RmsCfg;',
        '@group(0) @binding(1) var<storage, read> x: array<f32>;',
        '@group(0) @binding(2) var<storage, read> w: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> out: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let n = cfg.n; let base = wid.x * n; var s: f32 = 0.0;',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { let v = x[base + i]; s = s + v * v; }',
        '  sh[tid] = s; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '  let inv = inverseSqrt(sh[0] / f32(n) + cfg.eps);',
        '  for (var i: u32 = tid; i < n; i = i + 64u) { out[base + i] = x[base + i] * inv * w[i]; }',
        '}'
      ].join('\n');
      const wgslHeadRopeKv = [
        'struct HeadCfg { nH: u32, hd: u32, rotDim: u32, flags: u32, kvDim: u32, epsBits: u32, p0: u32, p1: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: HeadCfg;',
        '@group(0) @binding(1) var<uniform> dyn: vec4<u32>;',
        '@group(0) @binding(2) var<storage, read_write> buf: array<f32>;',
        '@group(0) @binding(3) var<storage, read> nw: array<f32>;',
        '@group(0) @binding(4) var<storage, read> cosT: array<f32>;',
        '@group(0) @binding(5) var<storage, read> sinT: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> kvCache: array<u32>;',
        '@group(0) @binding(7) var<storage, read> bias: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tok = wid.y; let tid = lid.x; let hd = cfg.hd; let hBase = hh * hd; let base = tok * cfg.nH * hd + hBase; let fl = cfg.flags;',
        '  if ((fl & 32u) != 0u) {',
        '    for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] + bias[hBase + d]; }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 6u) != 0u) {',
        '    var s: f32 = 0.0;',
        '    for (var d: u32 = tid; d < hd; d = d + 64u) { let v = buf[base + d]; s = s + v * v; }',
        '    sh[tid] = s; workgroupBarrier();',
        '    for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '    let inv = inverseSqrt(sh[0] / f32(hd) + bitcast<f32>(cfg.epsBits));',
        '    if ((fl & 4u) != 0u) { for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] * inv; } }',
        '    else { for (var d: u32 = tid; d < hd; d = d + 64u) { buf[base + d] = buf[base + d] * inv * nw[d]; } }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 8u) != 0u) {',
        '    let half = cfg.rotDim >> 1u; let co = (dyn.x + tok) * half; let neox = (fl & 1u) != 0u;',
        '    for (var p: u32 = tid; p < half; p = p + 64u) {',
        '      let c = cosT[co + p]; let s = sinT[co + p];',
        '      let i0 = select(base + p * 2u, base + p, neox);',
        '      let i1 = select(base + p * 2u + 1u, base + p + half, neox);',
        '      let a = buf[i0]; let b = buf[i1];',
        '      buf[i0] = a * c - b * s; buf[i1] = a * s + b * c;',
        '    }',
        '    workgroupBarrier();',
        '  }',
        '  if ((fl & 16u) != 0u) {',
        '    if ((fl & 64u) != 0u) {',
        '      var amx: f32 = 1e-8;',
        '      for (var d: u32 = tid; d < hd; d = d + 64u) { amx = max(amx, abs(buf[base + d])); }',
        '      sh[tid] = amx; workgroupBarrier();',
        '      for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); } workgroupBarrier(); }',
        '      let sc = sh[0]; let invS = 1.0 / sc; let hd4 = hd >> 2u; let dst = ((dyn.x + tok) * cfg.nH + hh) * (hd4 + 1u);',
        '      for (var d: u32 = tid; d < hd4; d = d + 64u) {',
        '        let s0 = base + d * 4u;',
        '        kvCache[dst + d] = pack4x8snorm(vec4<f32>(buf[s0], buf[s0 + 1u], buf[s0 + 2u], buf[s0 + 3u]) * invS);',
        '      }',
        '      if (tid == 0u) { kvCache[dst + hd4] = bitcast<u32>(sc); }',
        '    } else {',
        '      let dst = ((dyn.x + tok) * cfg.kvDim + hBase) >> 1u; let hd2 = hd >> 1u;',
        '      for (var d: u32 = tid; d < hd2; d = d + 64u) {',
        '        let s0 = base + d * 2u;',
        '        kvCache[dst + d] = pack2x16float(vec2<f32>(buf[s0], buf[s0 + 1u]));',
        '      }',
        '    }',
        '  }',
        '}'
      ].join('\n');
      const wgslGqaAttn = [
        'struct AttnCfg { H: u32, H_kv: u32, hd: u32, kvDim: u32, win: u32, sc1Bits: u32, ctx: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: AttnCfg;',
        '@group(0) @binding(1) var<uniform> dyn: vec4<u32>;',
        '@group(0) @binding(2) var<storage, read> q: array<f32>;',
        '@group(0) @binding(3) var<storage, read> kCache: array<u32>;',
        '@group(0) @binding(4) var<storage, read> vCache: array<u32>;',
        '@group(0) @binding(5) var<storage, read_write> sc: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> out: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        'var<workgroup> shQ: array<f32, 256>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tok = wid.y; let tid = lid.x; let pos = dyn.x + tok; let hd = cfg.hd; let hd2 = hd >> 1u; let kvDim = cfg.kvDim;',
        '  let gqa = cfg.H / cfg.H_kv; let kvH = hh / gqa; let bq = tok * cfg.H * hd + hh * hd; let bkv = kvH * hd; let scBase = (tok * cfg.H + hh) * cfg.ctx;',
        '  let t0 = select(0u, pos - cfg.win + 1u, cfg.win > 0u && pos >= cfg.win);',
        '  let sc1 = bitcast<f32>(cfg.sc1Bits);',
        '  let useShQ = hd <= 256u;',
        '  if (useShQ) { for (var d: u32 = tid; d < hd; d = d + 64u) { shQ[d] = q[bq + d]; } }',
        '  workgroupBarrier();',
        '  let isQ8 = cfg.pad == 1u; let hd4 = hd >> 2u; let q8HeadW = hd4 + 1u;',
        '  var lmax: f32 = -3.4028234e38;',
        '  for (var t: u32 = t0 + tid; t <= pos; t = t + 64u) {',
        '    var dotv: f32 = 0.0;',
        '    if (isQ8) {',
        '      let ko = (t * cfg.H_kv + kvH) * q8HeadW; let kSc = bitcast<f32>(kCache[ko + hd4]);',
        '      if (useShQ) {',
        '        for (var d: u32 = 0u; d < hd4; d = d + 1u) { let d4 = d * 4u; dotv += dot(vec4<f32>(shQ[d4], shQ[d4+1u], shQ[d4+2u], shQ[d4+3u]), unpack4x8snorm(kCache[ko + d])); }',
        '      } else {',
        '        for (var d: u32 = 0u; d < hd4; d = d + 1u) { let d4 = bq + d * 4u; dotv += dot(vec4<f32>(q[d4], q[d4+1u], q[d4+2u], q[d4+3u]), unpack4x8snorm(kCache[ko + d])); }',
        '      }',
        '      dotv *= kSc;',
        '    } else {',
        '      let ko = (t * kvDim + bkv) >> 1u;',
        '      if (useShQ) {',
        '        for (var d: u32 = 0u; d < hd2; d = d + 1u) { let k2 = unpack2x16float(kCache[ko + d]); dotv += shQ[d * 2u] * k2.x + shQ[d * 2u + 1u] * k2.y; }',
        '      } else {',
        '        for (var d: u32 = 0u; d < hd2; d = d + 1u) { let k2 = unpack2x16float(kCache[ko + d]); dotv += q[bq + d * 2u] * k2.x + q[bq + d * 2u + 1u] * k2.y; }',
        '      }',
        '    }',
        '    let s = dotv * sc1; sc[scBase + t] = s; lmax = max(lmax, s);',
        '  }',
        '  sh[tid] = lmax; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = max(sh[tid], sh[tid + st]); } workgroupBarrier(); }',
        '  let mx = sh[0]; var lsum: f32 = 0.0;',
        '  for (var t: u32 = t0 + tid; t <= pos; t = t + 64u) { let e = exp(sc[scBase + t] - mx); sc[scBase + t] = e; lsum = lsum + e; }',
        '  sh[tid] = lsum; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] = sh[tid] + sh[tid + st]; } workgroupBarrier(); }',
        '  let invZ = 1.0 / max(sh[0], 1e-30);',
        '  if (isQ8) {',
        '    for (var d0: u32 = 0u; d0 < hd4; d0 = d0 + 64u) {',
        '      let d = d0 + tid; let valid = d < hd4;',
        '      var acc: vec4<f32> = vec4<f32>(0.0);',
        '      for (var tb: u32 = t0; tb <= pos; tb = tb + 64u) {',
        '        let tk = tb + tid;',
        '        sh[tid] = select(0.0, sc[scBase + tk] * invZ * bitcast<f32>(vCache[(tk * cfg.H_kv + kvH) * q8HeadW + hd4]), tk <= pos);',
        '        workgroupBarrier();',
        '        if (valid) {',
        '          let lim = min(64u, pos - tb + 1u);',
        '          for (var k: u32 = 0u; k < lim; k = k + 1u) {',
        '            acc += sh[k] * unpack4x8snorm(vCache[((tb + k) * cfg.H_kv + kvH) * q8HeadW + d]);',
        '          }',
        '        }',
        '        workgroupBarrier();',
        '      }',
        '      if (valid) { let o4 = bq + d * 4u; out[o4] = acc.x; out[o4+1u] = acc.y; out[o4+2u] = acc.z; out[o4+3u] = acc.w; }',
        '    }',
        '  } else {',
        '    for (var d0: u32 = 0u; d0 < hd2; d0 = d0 + 64u) {',
        '      let d = d0 + tid; let valid = d < hd2;',
        '      var acc: vec2<f32> = vec2<f32>(0.0, 0.0);',
        '      for (var tb: u32 = t0; tb <= pos; tb = tb + 64u) {',
        '        let tk = tb + tid;',
        '        sh[tid] = select(0.0, sc[scBase + tk] * invZ, tk <= pos);',
        '        workgroupBarrier();',
        '        if (valid) {',
        '          let lim = min(64u, pos - tb + 1u);',
        '          for (var k: u32 = 0u; k < lim; k = k + 1u) {',
        '            acc += sh[k] * unpack2x16float(vCache[(((tb + k) * kvDim + bkv) >> 1u) + d]);',
        '          }',
        '        }',
        '        workgroupBarrier();',
        '      }',
        '      if (valid) { out[bq + d * 2u] = acc.x; out[bq + d * 2u + 1u] = acc.y; }',
        '    }',
        '  }',
        '}'
      ].join('\n');
      const wgslResAddScale = [
        'struct ResCfg { n: u32, resSc: f32, lsc: f32, hasBias: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ResCfg;',
        '@group(0) @binding(1) var<storage, read_write> x: array<f32>;',
        '@group(0) @binding(2) var<storage, read> t: array<f32>;',
        '@group(0) @binding(3) var<storage, read> bias: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) { let b = select(0.0, bias[i], cfg.hasBias != 0u); x[i] = (x[i] + (t[i] + b) * cfg.resSc) * cfg.lsc; }',
        '}'
      ].join('\n');
      const wgslSplitQGate = [
        'struct QGCfg { totalQ: u32, hd: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: QGCfg;',
        '@group(0) @binding(1) var<storage, read> qg: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> qOut: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> agOut: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.totalQ) {',
        '    let hi = i / cfg.hd; let j = i - hi * cfg.hd; let src = hi * cfg.hd * 2u + j;',
        '    qOut[i] = qg[src]; agOut[i] = qg[src + cfg.hd];',
        '  }',
        '}'
      ].join('\n');
      const wgslSigGate = [
        'struct SGCfg { n: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: SGCfg;',
        '@group(0) @binding(1) var<storage, read_write> a: array<f32>;',
        '@group(0) @binding(2) var<storage, read> ag: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) { a[i] = a[i] / (1.0 + exp(-ag[i])); }',
        '}'
      ].join('\n');
      const wgslPleFinish = [
        'struct PfCfg { pd: u32, hasNorm: u32, invDBits: u32, scTokBits: u32, epsBits: u32, pad0: u32, pad1: u32, pad2: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: PfCfg;',
        '@group(0) @binding(1) var<storage, read_write> ple: array<f32>;',
        '@group(0) @binding(2) var<storage, read> tok: array<f32>;',
        '@group(0) @binding(3) var<storage, read> normW: array<f32>;',
        'var<workgroup> sh: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let l = wid.x; let tid = lid.x; let pd = cfg.pd; let base = l * pd;',
        '  let invD = bitcast<f32>(cfg.invDBits); let scTok = bitcast<f32>(cfg.scTokBits); let eps = bitcast<f32>(cfg.epsBits);',
        '  var ss: f32 = 0.0;',
        '  for (var j: u32 = tid; j < pd; j = j + 64u) { let v = ple[base + j] * invD; ple[base + j] = v; ss += v * v; }',
        '  sh[tid] = ss; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { sh[tid] += sh[tid + st]; } workgroupBarrier(); }',
        '  let inv = select(1.0, inverseSqrt(sh[0] / f32(pd) + eps), cfg.hasNorm != 0u);',
        '  for (var j: u32 = tid; j < pd; j = j + 64u) {',
        '    let p = ple[base + j] * select(1.0, inv * normW[j], cfg.hasNorm != 0u);',
        '    ple[base + j] = (p + tok[base + j] * scTok) * 0.7071067811865475;',
        '  }',
        '}'
      ].join('\n');

      const wgslPleAct = [
        'struct PleCfg { pd: u32, off: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: PleCfg;',
        '@group(0) @binding(1) var<storage, read_write> pg: array<f32>;',
        '@group(0) @binding(2) var<storage, read> ple: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.pd) {',
        '    let z = pg[i]; pg[i] = 0.5 * z * (1.0 + tanh(0.79788456 * (z + 0.044715 * z * z * z))) * ple[cfg.off + i];',
        '  }',
        '}'
      ].join('\n');
      const wgslLogitPost = [
        'struct LogitCfg { n: u32, invScale: f32, cap: f32, invCap: f32 };',
        '@group(0) @binding(0) var<uniform> cfg: LogitCfg;',
        '@group(0) @binding(1) var<storage, read_write> lg: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let i = gid.x; if (i < cfg.n) {',
        '    var v = lg[i] * cfg.invScale;',
        '    if (cfg.cap > 0.0) { v = tanh(v * cfg.invCap) * cfg.cap; }',
        '    lg[i] = v;',
        '  }',
        '}'
      ].join('\n');
      const wgslArgmax1 = [
        'struct ArgCfg { n: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: ArgCfg;',
        '@group(0) @binding(1) var<storage, read> lg: array<f32>;',
        '@group(0) @binding(2) var<storage, read_write> outVal: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> outIdx: array<u32>;',
        'var<workgroup> shV: array<f32, 64>; var<workgroup> shI: array<u32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let stride = 256u * 64u; let start = wid.x * 64u + tid;',
        '  var bv: f32 = -3.4028234e38; var bi: u32 = 0u;',
        '  for (var i: u32 = start; i < cfg.n; i = i + stride) { let v = lg[i]; if (v > bv) { bv = v; bi = i; } }',
        '  shV[tid] = bv; shI[tid] = bi; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st && shV[tid + st] > shV[tid]) { shV[tid] = shV[tid + st]; shI[tid] = shI[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u) { outVal[wid.x] = shV[0]; outIdx[wid.x] = shI[0]; }',
        '}'
      ].join('\n');
      const wgslArgmax2 = [
        '@group(0) @binding(0) var<storage, read> inVal: array<f32>;',
        '@group(0) @binding(1) var<storage, read> inIdx: array<u32>;',
        '@group(0) @binding(2) var<storage, read_write> outBest: array<u32>;',
        'var<workgroup> shV: array<f32, 64>; var<workgroup> shI: array<u32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; var bv: f32 = -3.4028234e38; var bi: u32 = 0u;',
        '  for (var i: u32 = tid; i < 256u; i = i + 64u) { let v = inVal[i]; if (v > bv) { bv = v; bi = inIdx[i]; } }',
        '  shV[tid] = bv; shI[tid] = bi; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st && shV[tid + st] > shV[tid]) { shV[tid] = shV[tid + st]; shI[tid] = shI[tid + st]; } workgroupBarrier(); }',
        '  if (tid == 0u) { outBest[0] = shI[0]; outBest[1] = bitcast<u32>(shV[0]); }',
        '}'
      ].join('\n');

      const wgslFwht = [
        'struct FwhtCfg { c: u32, bs: u32, hasSigns: u32, ghd: u32, gnk: u32, grep: u32, invSqrtBsBits: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: FwhtCfg;',
        '@group(0) @binding(1) var<storage, read> srcBuf: array<f32>;',
        '@group(0) @binding(2) var<storage, read> signs: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> dstBuf: array<f32>;',
        'var<workgroup> sh: array<f32, 1024>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let tid = lid.x; let bs = cfg.bs; let base = wid.x * bs;',
        '  for (var k: u32 = tid; k < bs; k = k + 64u) {',
        '    let dst = base + k; var v: f32;',
        '    if (cfg.ghd > 0u) {',
        '      let bi = dst / cfg.ghd; let d2 = dst - bi * cfg.ghd; let k2 = bi / cfg.grep; let r2 = bi - k2 * cfg.grep;',
        '      v = srcBuf[(r2 * cfg.gnk + k2) * cfg.ghd + d2];',
        '    } else { v = srcBuf[dst]; }',
        '    if (cfg.hasSigns != 0u) { v = v * signs[dst]; }',
        '    sh[k] = v;',
        '  }',
        '  workgroupBarrier();',
        '  var h: u32 = 1u;',
        '  let halfP = bs >> 1u;',
        '  loop {',
        '    if (h >= bs) { break; }',
        '    for (var p: u32 = tid; p < halfP; p = p + 64u) {',
        '      let grp = p / h; let rem = p - grp * h; let j = grp * (h << 1u) + rem;',
        '      let u = sh[j]; let v = sh[j + h]; sh[j] = u + v; sh[j + h] = u - v;',
        '    }',
        '    workgroupBarrier();',
        '    h = h << 1u;',
        '  }',
        '  let inv = bitcast<f32>(cfg.invSqrtBsBits);',
        '  for (var k: u32 = tid; k < bs; k = k + 64u) { dstBuf[base + k] = sh[k] * inv; }',
        '}'
      ].join('\n');
      const wgslDnConv = [
        'struct DnConvCfg { qkvDim: u32, dConv: u32, hasConv: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: DnConvCfg;',
        '@group(0) @binding(1) var<storage, read> qkv: array<f32>;',
        '@group(0) @binding(2) var<storage, read> convW: array<f32>;',
        '@group(0) @binding(3) var<storage, read_write> hist: array<f32>;',
        '@group(0) @binding(4) var<storage, read_write> qkvC: array<f32>;',
        '@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) gid: vec3<u32>) {',
        '  let c = gid.x; if (c >= cfg.qkvDim) { return; }',
        '  var acc = qkv[c];',
        '  if (cfg.hasConv != 0u) {',
        '    let km1 = cfg.dConv - 1u; let cur = acc;',
        '    acc = cur * convW[c * cfg.dConv + km1];',
        '    for (var k: u32 = 0u; k < km1; k = k + 1u) { acc += hist[k * cfg.qkvDim + c] * convW[c * cfg.dConv + k]; }',
        '    if (km1 > 0u) {',
        '      for (var k: u32 = 0u; k < km1 - 1u; k = k + 1u) { hist[k * cfg.qkvDim + c] = hist[(k + 1u) * cfg.qkvDim + c]; }',
        '      hist[(km1 - 1u) * cfg.qkvDim + c] = cur;',
        '    }',
        '  }',
        '  qkvC[c] = acc / (1.0 + exp(-acc));',
        '}'
      ].join('\n');
      const wgslDnRec = [
        'struct DnRecCfg { nH: u32, nKH: u32, dk: u32, dv: u32, flags: u32, epsBits: u32, qScaleBits: u32, pad: u32 };',
        '@group(0) @binding(0) var<uniform> cfg: DnRecCfg;',
        '@group(0) @binding(1) var<storage, read> qkvC: array<f32>;',
        '@group(0) @binding(2) var<storage, read> alpha: array<f32>;',
        '@group(0) @binding(3) var<storage, read> beta: array<f32>;',
        '@group(0) @binding(4) var<storage, read> params: array<f32>;',
        '@group(0) @binding(5) var<storage, read> gate: array<f32>;',
        '@group(0) @binding(6) var<storage, read_write> hState: array<f32>;',
        '@group(0) @binding(7) var<storage, read_write> yOut: array<f32>;',
        'var<workgroup> shQ: array<f32, 256>; var<workgroup> shK: array<f32, 256>; var<workgroup> shR: array<f32, 64>; var<workgroup> shR2: array<f32, 64>;',
        '@compute @workgroup_size(64) fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {',
        '  let hh = wid.x; let tid = lid.x; let dk = cfg.dk; let dv = cfg.dv; let eps = bitcast<f32>(cfg.epsBits);',
        '  let qDim = cfg.nKH * dk; let kOff = qDim; let vOff = 2u * qDim;',
        '  let kh = hh % cfg.nKH; let qb = kh * dk; let kb = kOff + kh * dk; let vb = vOff + hh * dv; let yb = hh * dv;',
        '  var qn: f32 = 0.0; var kn: f32 = 0.0;',
        '  for (var i: u32 = tid; i < dk; i = i + 64u) { let qv = qkvC[qb + i]; let kv = qkvC[kb + i]; qn += qv * qv; kn += kv * kv; }',
        '  shR[tid] = qn; shR2[tid] = kn; workgroupBarrier();',
        '  for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { shR[tid] += shR[tid + st]; shR2[tid] += shR2[tid + st]; } workgroupBarrier(); }',
        '  let iq = bitcast<f32>(cfg.qScaleBits) * inverseSqrt(shR[0] + eps); let ik = inverseSqrt(shR2[0] + eps);',
        '  for (var i: u32 = tid; i < dk; i = i + 64u) { shQ[i] = qkvC[qb + i] * iq; shK[i] = qkvC[kb + i] * ik; }',
        '  workgroupBarrier();',
        '  let aRaw = select(0.0, alpha[hh], (cfg.flags & 8u) != 0u) + select(0.0, params[cfg.nH + hh], (cfg.flags & 1u) != 0u);',
        '  let spA = select(log(1.0 + exp(aRaw)), aRaw, aRaw > 20.0);',
        '  let aVal = params[hh];',
        '  let gDecay = select(exp(-exp(aVal) * spA), exp(aVal * spA), aVal < 0.0);',
        '  let betaV = 1.0 / (1.0 + exp(-select(0.0, beta[hh], (cfg.flags & 16u) != 0u)));',
        '  let sb = hh * dk * dv;',
        '  for (var j: u32 = tid; j < dv; j = j + 64u) {',
        '    let hp = sb + j * dk; var pred: f32 = 0.0;',
        '    for (var i: u32 = 0u; i < dk; i = i + 1u) { let hv = hState[hp + i] * gDecay; hState[hp + i] = hv; pred += hv * shK[i]; }',
        '    let bErr = betaV * (qkvC[vb + j] - pred); var oy: f32 = 0.0;',
        '    for (var i: u32 = 0u; i < dk; i = i + 1u) { let nv = hState[hp + i] + bErr * shK[i]; hState[hp + i] = nv; oy += nv * shQ[i]; }',
        '    yOut[yb + j] = oy;',
        '  }',
        '  workgroupBarrier();',
        '  if ((cfg.flags & 2u) != 0u) {',
        '    var yn: f32 = 0.0;',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { let v = yOut[yb + j]; yn += v * v; }',
        '    shR[tid] = yn; workgroupBarrier();',
        '    for (var st: u32 = 32u; st > 0u; st = st >> 1u) { if (tid < st) { shR[tid] += shR[tid + st]; } workgroupBarrier(); }',
        '    let ir = inverseSqrt(shR[0] / f32(dv) + eps); let nOff = cfg.nH * 2u;',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { yOut[yb + j] = yOut[yb + j] * ir * params[nOff + j]; }',
        '    workgroupBarrier();',
        '  }',
        '  if ((cfg.flags & 4u) != 0u) {',
        '    for (var j: u32 = tid; j < dv; j = j + 64u) { let gv = gate[yb + j]; let gs = 1.0 / (1.0 + exp(-gv)); yOut[yb + j] *= select(gv * gs, gs, (cfg.flags & 32u) != 0u); }',
        '  }',
        '}'
      ].join('\n');

      const mkPipe = (code) => device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code: code }), entryPoint: 'main' } });
      const pipeF32 = mkPipe(wgslF32), pipeQ8 = mkPipe(wgslQ8), pipeQ4 = mkPipe(wgslQ4), pipeQ2K = mkPipe(wgslQ2K), pipeQ3K = mkPipe(wgslQ3K), pipeQ4K = mkPipe(wgslQ4K), pipeQ5K = mkPipe(wgslQ5K), pipeQ6K = mkPipe(wgslQ6K), pipePTQ1 = mkPipe(wgslPTQ1), pipeT158 = mkPipe(wgslT158), pipeIQ4NL = mkPipe(wgslIQ4NL), pipeIQ4XS = mkPipe(wgslIQ4XS), pipeIQ2XXS = mkPipe(wgslIQ2XXS), pipeIQ2XS = mkPipe(wgslIQ2XS), pipeIQ2S = mkPipe(wgslIQ2S), pipeIQ3XXS = mkPipe(wgslIQ3XXS), pipeIQ3S = mkPipe(wgslIQ3S), pipeTQ1 = mkPipe(wgslTQ1), pipeTQ2 = mkPipe(wgslTQ2), pipeQ2G64 = mkPipe(wgslQ2G64), pipeMXFP4 = mkPipe(wgslMXFP4), pipeActMul = mkPipe(wgslActMul), pipeAccum = mkPipe(wgslAccumScale), pipeSiluScale = mkPipe(wgslSiluScale), pipeHcGateMean = mkPipe(wgslHcGateMean);
      const pipeRms = mkPipe(wgslRmsNorm), pipeHeadRopeKv = mkPipe(wgslHeadRopeKv), pipeGqaAttn = mkPipe(wgslGqaAttn), pipeResAdd = mkPipe(wgslResAddScale), pipeSplitQG = mkPipe(wgslSplitQGate), pipeSigGate = mkPipe(wgslSigGate), pipePleAct = mkPipe(wgslPleAct), pipePleFinish = mkPipe(wgslPleFinish), pipeFwht = mkPipe(wgslFwht), pipeDnConv = mkPipe(wgslDnConv), pipeDnRec = mkPipe(wgslDnRec), pipeLogitPost = mkPipe(wgslLogitPost), pipeArgmax1 = mkPipe(wgslArgmax1), pipeArgmax2 = mkPipe(wgslArgmax2);
      const pipeF32B4 = mkPipe(wgslF32Batch4), pipeQ8B4 = mkPipe(wgslQ8Batch4), pipeQ4B4 = mkPipe(wgslQ4Batch4), pipeQ4KB4 = mkPipe(wgslQ4KBatch4);
      const gpuStats = { submits: 0, prefillSubmits: 0, decodeSubmits: 0, batch4Steps: 0, syncReadbacks: 0 };
      const uActCfg = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const actCfgArr = new Uint32Array(2);
      let actBgCached = null, actBgGen = -1;
      /* ゼロアロケーション用 Uniform & BindGroup プール (hcMixFusedAsync / moeBatchFusedAsync) */
      const uHcSs = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const uHcHm = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const u32Pair = new Uint32Array(2);
      let hcSsBg = null, hcHmBg = null, hcBgGen = -1;
      const uMoeActPool = [], uMoeAccPool = [];
      let moeActBgs = [], moeAccBgs = [], moeBgGen = -1;
      const _ensureMoeSlot = (k) => {
        while (uMoeActPool.length <= k) {
          uMoeActPool.push(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
          uMoeAccPool.push(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
        }
        if (moeBgGen !== ioGen) { moeActBgs.length = 0; moeAccBgs.length = 0; moeBgGen = ioGen; }
        if (!moeActBgs[k]) {
          moeActBgs[k] = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uMoeActPool[k] } },
            { binding: 1, resource: { buffer: batchYs[0] } },
            { binding: 2, resource: { buffer: batchYs[1] } },
            { binding: 3, resource: { buffer: batchYs[2] } }
          ] });
          moeAccBgs[k] = device.createBindGroup({ layout: pipeAccum.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uMoeAccPool[k] } },
            { binding: 1, resource: { buffer: batchYs[3] } },
            { binding: 2, resource: { buffer: uY } }
          ] });
        }
      };
      const uPtq1Lut = device.createBuffer({ size: PTQ1_LUT.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uPtq1Lut, 0, Float32Array.from(PTQ1_LUT));
      const uIq4nlLut = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIq4nlLut, 0, Float32Array.from(KVALUES_IQ4NL));
      const iqGridPack = new Uint8Array(17536);
      iqGridPack.set(IQ_GRIDS_RAW, 0); iqGridPack.set(KSIGNS_IQ2XS, 17408);
      const uIqGrids = device.createBuffer({ size: 17536, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(uIqGrids, 0, iqGridPack);

      /* 重み行列ごとの GPUBuffer 常駐キャッシュ + 使い回し IO バッファ */
      let wCache = new WeakMap();
      const liveBufs = new Set();
      const track = (b) => { liveBufs.add(b); return b; };
      let uX = null, capX = 0, uY = null, uRead = null, capY = 0, ioGen = 0;
      const batchYs = [], batchYCaps = [];

      const ensureIO = (cBytes, rBytes) => {
        if (cBytes > capX) {
          if (uX) { try { uX.destroy(); } catch (e) {} liveBufs.delete(uX); }
          capX = Math.max(cBytes, capX * 2, 1024);
          uX = track(device.createBuffer({ size: capX, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          ioGen++;
        }
        if (rBytes > capY) {
          if (uY) { try { uY.destroy(); } catch (e) {} liveBufs.delete(uY); }
          if (uRead) { try { uRead.destroy(); } catch (e) {} liveBufs.delete(uRead); }
          capY = Math.max(rBytes, capY * 2, 1024);
          uY = track(device.createBuffer({ size: capY, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }));
          uRead = track(device.createBuffer({ size: capY, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
          ioGen++;
        }
      };
      const ensureBatchY = (slot, rBytes) => {
        const need = Math.max(4, rBytes);
        if (!batchYs[slot] || need > batchYCaps[slot]) {
          if (batchYs[slot]) { try { batchYs[slot].destroy(); } catch (e) {} liveBufs.delete(batchYs[slot]); }
          batchYCaps[slot] = Math.max(need, (batchYCaps[slot] || 0) * 2, 1024);
          batchYs[slot] = track(device.createBuffer({ size: batchYCaps[slot], usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC }));
          ioGen++;
        }
        return batchYs[slot];
      };

      const getCachedWeight = (W) => {
        let ent = wCache.get(W);
        if (ent) return ent;
        const exactBytes = W.w ? W.w.byteLength : (W.raw ? W.raw.byteLength : (W.q ? W.q.byteLength : 0));
        const rawBytes = (exactBytes + 3) & ~3;
        if (!exactBytes) return null;
        if (rawBytes > maxBindBytes || rawBytes > maxBufBytes) {
          /* Auto-Sharded GPU Weights: 512MB/1GB 超の巨大 LM Head 等も 64 行アラインで複数 GPUBuffer へ自動分割して 100% GPU 実行 */
          const rowBytes = exactBytes / W.r;
          if (!Number.isInteger(rowBytes) || rowBytes <= 0) return null;
          const minLim = Math.min(maxBindBytes, maxBufBytes);
          const capB = Math.max(256, minLim - Math.min(4096, minLim >> 3));
          const maxRows = Math.floor(capB / rowBytes) & ~63;
          if (maxRows < 64) return null;
          const shards = [];
          for (let r0 = 0; r0 < W.r; r0 += maxRows) {
            const rc = Math.min(maxRows, W.r - r0);
            let subW = null;
            if (W.k === 'f') subW = { k: 'f', r: rc, c: W.c, w: W.w.subarray(r0 * W.c, (r0 + rc) * W.c) };
            else if (W.k === 'q' || W.k === 'q8') { const nb = W.c >> 5; subW = { k: W.k, r: rc, c: W.c, q: W.q.subarray(r0 * W.c, (r0 + rc) * W.c), s: W.s.subarray(r0 * nb, (r0 + rc) * nb) }; }
            else if (W.k === 'q4') { const nb = W.c >> 5; subW = { k: 'q4', r: rc, c: W.c, q: W.q.subarray(r0 * (W.c >> 1), (r0 + rc) * (W.c >> 1)), s: W.s.subarray(r0 * nb, (r0 + rc) * nb) }; }
            else if (W.raw) subW = { k: W.k, r: rc, c: W.c, raw: W.raw.subarray(r0 * rowBytes, (r0 + rc) * rowBytes), scale: W.scale };
            const sEnt = subW ? getCachedWeight(subW) : null;
            if (!sEnt) { for (const prev of shards) releaseWeight(prev.subW); return null; }
            shards.push({ r0: r0, rc: rc, ent: sEnt, subW: subW });
          }
          ent = { k: 'sharded', shards: shards };
          wCache.set(W, ent);
          return ent;
        }
        const uDim = track(device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
        device.queue.writeBuffer(uDim, 0, new Uint32Array([W.r, W.c]));
        if (W.k === 'f') {
          const uW = track(device.createBuffer({ size: W.w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          device.queue.writeBuffer(uW, 0, W.w);
          ent = { k: 'f', uDim: uDim, uW: uW };
        } else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
          const qBytes = W.q.byteLength, qPad = (qBytes + 3) & ~3;
          const uQ = track(device.createBuffer({ size: qPad, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const uS = track(device.createBuffer({ size: Math.max(4, W.s.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const qView = new Uint8Array(W.q.buffer, W.q.byteOffset, qBytes);
          if (qPad === qBytes) device.queue.writeBuffer(uQ, 0, qView);
          else { const padded = new Uint8Array(qPad); padded.set(qView); device.queue.writeBuffer(uQ, 0, padded); }
          device.queue.writeBuffer(uS, 0, W.s);
          ent = { k: W.k, uDim: uDim, uQ: uQ, uS: uS };
        } else if (W.k === 'q2k' || W.k === 'q3k' || W.k === 'q4k' || W.k === 'q5k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 'iq4xs' || W.k === 'iq2xxs' || W.k === 'iq2xs' || W.k === 'iq2s' || W.k === 'iq3xxs' || W.k === 'iq3s' || W.k === 'tq1' || W.k === 'tq2' || W.k === 't158' || W.k === 'q2g64' || W.k === 'mxfp4') {
          const padLen = ((W.raw.byteLength + (W.k === 'mxfp4' ? 4 : 0) + 3) & ~3);
          const uRaw = track(device.createBuffer({ size: padLen, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          if (padLen === W.raw.byteLength) device.queue.writeBuffer(uRaw, 0, W.raw);
          else { const padded = new Uint8Array(padLen); padded.set(W.raw); device.queue.writeBuffer(uRaw, 0, padded); }
          if (W.k === 't158') {
            uDim.destroy(); liveBufs.delete(uDim);
            const uDimT = track(device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
            const ab = new ArrayBuffer(16), dv = new DataView(ab);
            dv.setUint32(0, W.r, true); dv.setUint32(4, W.c, true); dv.setFloat32(8, W.scale || 1.0, true); dv.setUint32(12, 0, true);
            device.queue.writeBuffer(uDimT, 0, ab);
            ent = { k: 't158', uDim: uDimT, uRaw: uRaw };
          } else {
            ent = { k: W.k, uDim: uDim, uRaw: uRaw };
          }
        } else {
          uDim.destroy(); liveBufs.delete(uDim);
          return null;
        }
        wCache.set(W, ent);
        return ent;
      };

      let _gpuX = new Float32Array(4096);
      const _toF32 = (x) => {
        if (x instanceof Float32Array) return x;
        const n = x.length;
        if (_gpuX.length < n) _gpuX = new Float32Array(n);
        for (let i = 0; i < n; i++) _gpuX[i] = x[i];
        return _gpuX.subarray(0, n);
      };
      const dispatch = async (pipe, entries, r, xArr) => {
        const rBytes = r * 4;
        device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
        const bg = device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        const wgN = Math.ceil(r / 4);
        const wgX = Math.min(wgN, 32768), wgY = Math.ceil(wgN / wgX);
        pass.dispatchWorkgroups(wgX, wgY);
        pass.end();
        enc.copyBufferToBuffer(uY, 0, uRead, 0, rBytes);
        device.queue.submit([enc.finish()]);
        await uRead.mapAsync(GPUMapMode.READ, 0, rBytes);
        const res = new Float32Array(uRead.getMappedRange(0, rBytes)).slice();
        uRead.unmap();
        return res;
      };

      const releaseWeight = (W) => {
        if (!W) return;
        const ent = wCache.get(W);
        if (!ent) return;
        wCache.delete(W);
        if (ent.k === 'sharded' && ent.shards) {
          for (const s of ent.shards) releaseWeight(s.subW);
          return;
        }
        const drop = (buf) => { if (buf) { try { buf.destroy(); } catch (e) {} liveBufs.delete(buf); } };
        drop(ent.uDim); drop(ent.uW); drop(ent.uQ); drop(ent.uS); drop(ent.uRaw);
      };
      const clearCache = () => {
        for (const b of liveBufs) { try { b.destroy(); } catch (e) {} }
        liveBufs.clear();
        wCache = new WeakMap();
        uX = null; capX = 0; uY = null; uRead = null; capY = 0;
        batchYs.length = 0; batchYCaps.length = 0; actBgCached = null; actBgGen = -1; hcSsBg = null; hcHmBg = null; hcBgGen = -1; moeActBgs.length = 0; moeAccBgs.length = 0; moeBgGen = -1; dnScratch = null; dnScratchGen++; dnStateMap = new WeakMap(); ioGen++;
      };
      const _pipeForEnt = (ent) => {
        if (ent.k === 'f') return pipeF32;
        if (ent.k === 'ptq1') return pipePTQ1;
        if (ent.k === 'tq1') return pipeTQ1;
        if (ent.k === 'tq2') return pipeTQ2;
        if (ent.k === 'iq4nl') return pipeIQ4NL;
        if (ent.k === 'iq4xs') return pipeIQ4XS;
        if (ent.k === 'iq2xxs') return pipeIQ2XXS;
        if (ent.k === 'iq2xs') return pipeIQ2XS;
        if (ent.k === 'iq2s') return pipeIQ2S;
        if (ent.k === 'iq3xxs') return pipeIQ3XXS;
        if (ent.k === 'iq3s') return pipeIQ3S;
        if (ent.k === 'q2k') return pipeQ2K;
        if (ent.k === 'q3k') return pipeQ3K;
        if (ent.k === 'q4k') return pipeQ4K;
        if (ent.k === 'q5k') return pipeQ5K;
        if (ent.k === 'q6k') return pipeQ6K;
        if (ent.k === 't158') return pipeT158;
        if (ent.k === 'q2g64') return pipeQ2G64;
        if (ent.k === 'mxfp4') return pipeMXFP4;
        return ent.k === 'q4' ? pipeQ4 : pipeQ8;
      };
      const _mkMatBg = (ent, inBuf, outBuf) => {
        if (ent.k === 'sharded') {
          const baseBuf = outBuf.buffer || outBuf, baseOff = outBuf.offset || 0;
          return {
            sharded: true,
            parts: ent.shards.map((s) => ({
              rows: s.rc,
              m: _mkMatBg(s.ent, inBuf, { buffer: baseBuf, offset: baseOff + s.r0 * 4, size: s.rc * 4 })
            }))
          };
        }
        const pipe = _pipeForEnt(ent);
        const r4 = (ent.k === 'f' || ent.k === 'q' || ent.k === 'q8' || ent.k === 'q4' || ent.k === 'q4k' || ent.k === 'q6k' || ent.k === 'q2g64' || ent.k === 'ptq1' || ent.k === 'mxfp4');
        const outRes = outBuf.buffer ? outBuf : { buffer: outBuf };
        let entries;
        if (ent.k === 'f') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uW } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else if (ent.k === 'iq2xxs' || ent.k === 'iq2xs' || ent.k === 'iq2s' || ent.k === 'iq3xxs' || ent.k === 'iq3s') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: uIqGrids } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'ptq1' || ent.k === 'tq1' || ent.k === 'iq4nl' || ent.k === 'iq4xs') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: (ent.k === 'ptq1' || ent.k === 'tq1') ? uPtq1Lut : uIq4nlLut } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        else if (ent.k === 'q2k' || ent.k === 'q3k' || ent.k === 'q4k' || ent.k === 'q5k' || ent.k === 'q6k' || ent.k === 'tq2' || ent.k === 't158' || ent.k === 'q2g64' || ent.k === 'mxfp4') entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: inBuf } }, { binding: 3, resource: outRes }];
        else entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf } }, { binding: 4, resource: outRes }];
        return { pipe: pipe, bg: device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries }), r4: r4 };
      };
      const _mkMatBgB4 = (ent, inBuf4, outBuf4) => {
        if (!ent || ent.sharded) return null;
        let pipe = null, entries = null;
        if (ent.k === 'f') { pipe = pipeF32B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uW } }, { binding: 2, resource: { buffer: inBuf4 } }, { binding: 3, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q8') { pipe = pipeQ8B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf4 } }, { binding: 4, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q4') { pipe = pipeQ4B4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uQ } }, { binding: 2, resource: { buffer: ent.uS } }, { binding: 3, resource: { buffer: inBuf4 } }, { binding: 4, resource: { buffer: outBuf4 } }]; }
        else if (ent.k === 'q4k') { pipe = pipeQ4KB4; entries = [{ binding: 0, resource: { buffer: ent.uDim } }, { binding: 1, resource: { buffer: ent.uRaw } }, { binding: 2, resource: { buffer: inBuf4 } }, { binding: 3, resource: { buffer: outBuf4 } }]; }
        else return null;
        return { pipe: pipe, bg: device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: entries }), r4: false };
      };
      const _pipeAndBg = (ent, outBuf, slot) => {
        if (slot < 0 && ent.bg && ent.bgGen === ioGen) return ent.bg;
        if (slot >= 0 && ent.bgs && ent.bgsGen === ioGen && ent.bgs[slot]) return ent.bgs[slot];
        const res = _mkMatBg(ent, uX, outBuf);
        if (slot < 0) { ent.bg = res; ent.bgGen = ioGen; }
        else { if (!ent.bgs || ent.bgsGen !== ioGen) { ent.bgs = []; ent.bgsGen = ioGen; } ent.bgs[slot] = res; }
        return res;
      };

      /* ---- フル GPU 常駐パイプライン (全層 RMSNorm / QKV / QK-Norm / RoPE / KV-Cache / GQA / FFN / LM-Head / Argmax を 1 submit で完結) ---- */
      const _f32Tmp = new Float32Array(1), _u32Tmp = new Uint32Array(_f32Tmp.buffer);
      const _f32Bits = (v) => { _f32Tmp[0] = v; return _u32Tmp[0]; };
      const initResident = (M, resOpts) => {
        if (!M || !M.ok || M._lazyLayers || M.posEmb || M.embNormW || M.nfB || M.noRope) return null;
        resOpts = resOpts || {};
        const D = M.D, L = M.L, H = M.H, V = M.V, FF = M.FF, ctx = M.ctx;
        const maxQDim = M.maxQDim || D, maxKvDim = M.maxKvDim || M.kvDim || D;
        const scBytes = H * ctx * 4;
        if (scBytes > maxBindBytes || V * 4 > maxBindBytes) return null;
        let maxDnQkv = 0, maxDnY = 0, maxDnH = 0, hasDn = false, allHd4 = true, f16KvTotal = 0;
        const _wB = (W) => W ? (W.w ? W.w.byteLength : (W.raw ? W.raw.byteLength : (W.q ? W.q.byteLength : 0))) : 0;
        const _layerWB = (b) => {
          let s = _wB(b.q) + _wB(b.k) + _wB(b.v) + _wB(b.o) + _wB(b.attnGate) + _wB(b.g) + _wB(b.u) + _wB(b.d) + _wB(b.pleGate) + _wB(b.pleProj);
          if (b.deltanet) s += _wB(b.deltanet.qkv) + _wB(b.deltanet.gate) + _wB(b.deltanet.outProj) + _wB(b.deltanet.alpha) + _wB(b.deltanet.beta);
          return s;
        };
        let totalLayerWB = 0, maxLayerWB = 0;
        for (let l = 0; l < L; l++) {
          const b = M.blk[l];
          if (!b || b.shortconv || b.mamba2 || b.rwkv || b.moe || b.qkv || b.n1b || b.n2b || !b.g || !b.u || !b.d) return null;
          const lwb = _layerWB(b); totalLayerWB += lwb; if (lwb > maxLayerWB) maxLayerWB = lwb;
          if (b.deltanet) {
            const dn = b.deltanet;
            if (!dn.qkv || !dn.outProj || !dn.ssmA || dn.dk > 256 || (dn.norm && dn.norm.length !== dn.dv)) return null;
            hasDn = true;
            if (dn.qkv.r > maxDnQkv) maxDnQkv = dn.qkv.r;
            if (dn.outProj.c > maxDnY) maxDnY = dn.outProj.c;
            if (dn.nHeads > maxDnH) maxDnH = dn.nHeads;
          } else {
            if (!b.q || !b.o) return null;
            const lhd0 = b.hd || M.hd, lkvD0 = b.kvDim || M.kvDim || D;
            if ((lhd0 & 3) !== 0) allHd4 = false;
            if (!(b.kvSrc !== undefined && b.kvSrc >= 0)) f16KvTotal += ctx * lkvD0 * 4;
          }
          const badH = (W) => W && W.hdmd && (W.hdmd.bs > 1024 || (W.hdmd.bs & (W.hdmd.bs - 1)) !== 0);
          if (badH(b.q) || badH(b.k) || badH(b.v) || badH(b.o) || badH(b.g) || badH(b.u) || badH(b.d) || badH(b.attnGate) || badH(b.pleGate) || badH(b.pleProj)) return null;
          if (b.deltanet && (badH(b.deltanet.qkv) || badH(b.deltanet.gate) || badH(b.deltanet.outProj) || badH(b.deltanet.alpha) || badH(b.deltanet.beta))) return null;
        }
        const O = M.O || M.E;
        if (!O || (O.hdmd && (O.hdmd.bs > 1024 || (O.hdmd.bs & (O.hdmd.bs - 1)) !== 0))) return null;
        const lowMem = !!resOpts.lowMem;
        const vramBudgetBytes = resOpts.vramBudgetMB > 0 ? resOpts.vramBudgetMB * 1024 * 1024 : (lowMem ? Math.min(1536 * 1024 * 1024, Math.floor(maxBufBytes * 0.75)) : 0);
        const useQ8Kv = allHd4 && (resOpts.kvQuant === 'q8' || lowMem || (vramBudgetBytes > 0 && f16KvTotal > vramBudgetBytes * 0.25));
        const q8KvBit = useQ8Kv ? 64 : 0;
        const estKvTotal = useQ8Kv ? Math.ceil(f16KvTotal * 0.55) : f16KvTotal;
        let hotL = L;
        if (vramBudgetBytes > 0 && (totalLayerWB + estKvTotal + _wB(O)) > vramBudgetBytes) {
          let accB = estKvTotal + _wB(O) + maxLayerWB * 2 + 32 * 1024 * 1024;
          hotL = 0;
          for (let l = 0; l < L; l++) {
            const b = M.blk[l];
            if (b.g && b.g._gpuOnly) { hotL = l + 1; continue; }
            const lwb = _layerWB(b);
            if (accB + lwb <= vramBudgetBytes) { accB += lwb; hotL = l + 1; } else break;
          }
          /* ストリーミング対象層が CPU 側に元データを持たない場合は常駐維持 */
          for (let l = hotL; l < L; l++) { if (M.blk[l].g && M.blk[l].g._gpuOnly) hotL = l + 1; }
        }
        const owned = [];
        const mkBuf = (size, usage, initData) => {
          const sz = Math.max(4, (size + 3) & ~3);
          const buf = device.createBuffer({ size: sz, usage: usage });
          owned.push(buf);
          if (initData) device.queue.writeBuffer(buf, 0, initData);
          return buf;
        };
        const mkStgF32 = (arr) => {
          const f = arr instanceof Float32Array ? arr : Float32Array.from(arr);
          return mkBuf(f.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, f);
        };
        const mkUniU32 = (vals) => mkBuf(vals.length * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, new Uint32Array(vals));
        const STG_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        const gX = mkBuf(D * 4, STG_RW);
        const gH = mkBuf(D * 4, STG_RW);
        const gT = mkBuf(D * 4, STG_RW);
        const gT2 = mkBuf(D * 4, STG_RW);
        const gQ = mkBuf(maxQDim * 4, STG_RW);
        const gQGate = mkBuf(maxQDim * 2 * 4, STG_RW);
        const gAttnG = mkBuf(maxQDim * 4, STG_RW);
        const gK = mkBuf(maxKvDim * 4, STG_RW);
        const gV = mkBuf(maxKvDim * 4, STG_RW);
        const gA = mkBuf(maxQDim * 4, STG_RW);
        const gGate = mkBuf(FF * 4, STG_RW);
        const gUp = mkBuf(FF * 4, STG_RW);
        const gFfnIn = mkBuf(FF * 4, STG_RW);
        const maxHdmdC = Math.max(D, FF, maxQDim, maxDnY, 1024);
        const gHdmd = mkBuf(maxHdmdC * 4, STG_RW);
        const gDnQkv = hasDn ? mkBuf(maxDnQkv * 4, STG_RW) : null;
        const gDnQkvC = hasDn ? mkBuf(maxDnQkv * 4, STG_RW) : null;
        const gDnGate = hasDn ? mkBuf(maxDnY * 4, STG_RW) : null;
        const gDnAlpha = hasDn ? mkBuf(Math.max(4, maxDnH * 4), STG_RW) : null;
        const gDnBeta = hasDn ? mkBuf(Math.max(4, maxDnH * 4), STG_RW) : null;
        const gDnY = hasDn ? mkBuf(maxDnY * 4, STG_RW) : null;
        const signCache = new Map();
        const _mkMatH = (W, ent, inBuf, outBuf) => {
          if (!W || !W.hdmd) return { mat: _mkMatBg(ent, inBuf, outBuf), fwht: null };
          const hm = W.hdmd, bs = hm.bs, gp = hm.gdnPerm;
          let gSg = gDummyRO;
          if (hm.signs) {
            gSg = signCache.get(hm.signs);
            if (!gSg) { gSg = mkStgF32(hm.signs); signCache.set(hm.signs, gSg); }
          }
          const uFw = mkUniU32([W.c, bs, hm.signs ? 1 : 0, gp ? gp.hd : 0, gp ? gp.nk : 0, gp ? gp.rep : 0, _f32Bits(1 / Math.sqrt(bs)), 0]);
          const bgFw = device.createBindGroup({ layout: pipeFwht.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: uFw } }, { binding: 1, resource: { buffer: inBuf } },
            { binding: 2, resource: { buffer: gSg } }, { binding: 3, resource: { buffer: gHdmd } }
          ] });
          return { mat: _mkMatBg(ent, gHdmd, outBuf), fwht: { bg: bgFw, nBlk: (W.c / bs) | 0 } };
        };
        const pleDim = M.pleDim || 0;
        const gPle = pleDim > 0 ? mkBuf(L * pleDim * 4, STG_RW) : null;
        const gPleTok = (pleDim > 0 && M.pleProj) ? mkBuf(L * pleDim * 4, STG_RW) : null;
        const gPleG = pleDim > 0 ? mkBuf(pleDim * 4, STG_RW) : null;
        let mPleModelProj = null, bgPleFinish = null;
        if (pleDim > 0 && M.pleProj && gPle && gPleTok) {
          const ePmp = getCachedWeight(M.pleProj);
          if (ePmp) {
            mPleModelProj = _mkMatH(M.pleProj, ePmp, gX, gPle);
            const gPleMN = M.pleNorm ? mkStgF32(M.pleNorm) : gDummyRO;
            const uPf = mkUniU32([pleDim, M.pleNorm ? 1 : 0, _f32Bits(1 / Math.sqrt(D)), _f32Bits(Math.sqrt(pleDim)), _f32Bits(M.eps), 0, 0, 0]);
            bgPleFinish = device.createBindGroup({ layout: pipePleFinish.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uPf } }, { binding: 1, resource: { buffer: gPle } },
              { binding: 2, resource: { buffer: gPleTok } }, { binding: 3, resource: { buffer: gPleMN } }
            ] });
          }
        }
        const gSc = mkBuf(scBytes, GPUBufferUsage.STORAGE);
        const gLogits = mkBuf(V * 4, STG_RW);
        const gLogitsRead = mkBuf(V * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const gArgVal = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgIdx = mkBuf(256 * 4, GPUBufferUsage.STORAGE);
        const gArgBest = mkBuf(8, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
        const gArgRead = mkBuf(8, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
        const uDyn = mkBuf(16, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const dynTableArr = new Uint32Array(ctx * 4);
        for (let p = 0; p < ctx; p++) dynTableArr[p * 4] = p >>> 0;
        const gDynTable = mkBuf(dynTableArr.byteLength, GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, dynTableArr);
        const gDummyRO = mkBuf(16, GPUBufferUsage.STORAGE);
        const gDummyRW = mkBuf(16, GPUBufferUsage.STORAGE);
        const gCos = mkStgF32(M.cos), gSin = mkStgF32(M.sin);
        const gCosSwa = M.cosSwa ? mkStgF32(M.cosSwa) : gCos;
        const gSinSwa = M.sinSwa ? mkStgF32(M.sinSwa) : gSin;
        const uRmsD = mkUniU32([D, _f32Bits(M.eps)]);
        const uActFfn = mkUniU32([FF, M.act === 'gelu' ? 1 : 0]);
        const bgActFfn = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uActFfn } },
          { binding: 1, resource: { buffer: gGate } },
          { binding: 2, resource: { buffer: gUp } },
          { binding: 3, resource: { buffer: gFfnIn } }
        ] });
        const gKCache = new Array(L), gVCache = new Array(L);
        const layers = new Array(L);
        const failClean = () => { for (const b of owned) { try { b.destroy(); } catch (e) {} } return null; };
        const epsBits = _f32Bits(M.eps), resScBits = _f32Bits(M.residualScale || 1), oneBits = _f32Bits(1.0);
        const uResPlain = mkUniU32([D, resScBits, oneBits, 0]);
        const bgResT = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const bgResT2 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT2 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const uResPleOne = mkUniU32([D, oneBits, oneBits, 0]);
        const bgResPleT = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleOne } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        const bgResPleT2 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleOne } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gT2 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
        for (let l = 0; l < L; l++) {
          const b = M.blk[l];
          const isStreamL = l >= hotL;
          const lhd = b.hd || M.hd, lHkv = b.H_kv || M.H_kv || H, lqD = b.qDim || D, lkvD = b.kvDim || M.kvDim || D;
          const isShared = b.kvSrc !== undefined && b.kvSrc >= 0;
          const eG = isStreamL ? null : getCachedWeight(b.g), eU = isStreamL ? null : getCachedWeight(b.u), eD = isStreamL ? null : getCachedWeight(b.d);
          const ePleG = (!isStreamL && pleDim > 0 && b.pleGate) ? getCachedWeight(b.pleGate) : null;
          const ePleP = (!isStreamL && pleDim > 0 && b.pleProj) ? getCachedWeight(b.pleProj) : null;
          if (!isStreamL && (!eG || !eU || !eD || (b.pleGate && (!ePleG || !ePleP || !gPle)))) return failClean();
          const gN1 = mkStgF32(b.n1), gN2 = mkStgF32(b.n2);
          const bgN1 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN1 } }, { binding: 3, resource: { buffer: gH } }] });
          const bgN2 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gN2 } }, { binding: 3, resource: { buffer: gH } }] });
          let dnLayer = null, eQ = null, eK = null, eV = null, eO = null, eAG = null;
          let bgQHead = null, bgKHead = null, bgVHead = null, bgSplitQG = null, bgSigGate = null, bgAttn = null;
          if (b.deltanet) {
            const dn = b.deltanet;
            const eDnQkv = isStreamL ? null : getCachedWeight(dn.qkv), eDnOut = isStreamL ? null : getCachedWeight(dn.outProj);
            const eDnGate = (!isStreamL && dn.gate) ? getCachedWeight(dn.gate) : null;
            const eDnA = (!isStreamL && dn.alpha) ? getCachedWeight(dn.alpha) : null;
            const eDnB = (!isStreamL && dn.beta) ? getCachedWeight(dn.beta) : null;
            if (!isStreamL && (!eDnQkv || !eDnOut || (dn.gate && !eDnGate) || (dn.alpha && !eDnA) || (dn.beta && !eDnB))) return failClean();
            const qkvR = dn.qkv.r, yR = dn.outProj.c, nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv || 4;
            const gConvW = dn.conv ? mkStgF32(dn.conv) : gDummyRO;
            const gConvHist = mkBuf(Math.max(1, (dConv - 1) * qkvR) * 4, GPUBufferUsage.STORAGE);
            const uConv = mkUniU32([qkvR, dConv, dn.conv ? 1 : 0, 0]);
            const bgConv = device.createBindGroup({ layout: pipeDnConv.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uConv } }, { binding: 1, resource: { buffer: gDnQkv } },
              { binding: 2, resource: { buffer: gConvW } }, { binding: 3, resource: { buffer: gConvHist } },
              { binding: 4, resource: { buffer: gDnQkvC } }
            ] });
            const pArr = new Float32Array(nH * 2 + dv);
            for (let i = 0; i < nH; i++) pArr[i] = dn.ssmA[i];
            if (dn.dtBias) for (let i = 0; i < nH; i++) pArr[nH + i] = dn.dtBias[i];
            if (dn.norm) for (let i = 0; i < dv; i++) pArr[nH * 2 + i] = dn.norm[i];
            const gParams = mkStgF32(pArr);
            const gHState = mkBuf(nH * dk * dv * 4, GPUBufferUsage.STORAGE);
            const rFlags = (dn.dtBias ? 1 : 0) | (dn.norm ? 2 : 0) | (dn.gate ? 4 : 0) | (dn.alpha ? 8 : 0) | (dn.beta ? 16 : 0) | (dn.sigmoidGate ? 32 : 0);
            const uRec = mkUniU32([nH, nKH, dk, dv, rFlags, epsBits, _f32Bits(1 / Math.sqrt(dk)), 0]);
            const bgRec = device.createBindGroup({ layout: pipeDnRec.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uRec } }, { binding: 1, resource: { buffer: gDnQkvC } },
              { binding: 2, resource: { buffer: gDnAlpha } }, { binding: 3, resource: { buffer: gDnBeta } },
              { binding: 4, resource: { buffer: gParams } }, { binding: 5, resource: { buffer: dn.gate ? gDnGate : gDummyRO } },
              { binding: 6, resource: { buffer: gHState } }, { binding: 7, resource: { buffer: gDnY } }
            ] });
            dnLayer = {
              qkvR: qkvR, yR: yR, nH: nH,
              mQkv: eDnQkv ? _mkMatH(dn.qkv, eDnQkv, gH, gDnQkv) : null,
              mGate: eDnGate ? _mkMatH(dn.gate, eDnGate, gH, gDnGate) : null,
              mAlpha: eDnA ? _mkMatH(dn.alpha, eDnA, gH, gDnAlpha) : null,
              mBeta: eDnB ? _mkMatH(dn.beta, eDnB, gH, gDnBeta) : null,
              bgConv: bgConv, bgRec: bgRec,
              mOut: eDnOut ? _mkMatH(dn.outProj, eDnOut, gDnY, gT) : null
            };
          } else {
            if (!isShared) {
              const kvBytes = useQ8Kv ? (ctx * lHkv * ((lhd >> 2) + 1) * 4) : (ctx * lkvD * 2);
              if (kvBytes > maxBindBytes || kvBytes > maxBufBytes) return failClean();
              gKCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
              gVCache[l] = mkBuf(kvBytes, GPUBufferUsage.STORAGE);
            } else {
              gKCache[l] = gKCache[b.kvSrc];
              gVCache[l] = gVCache[b.kvSrc];
            }
            eQ = isStreamL ? null : getCachedWeight(b.q); eO = isStreamL ? null : getCachedWeight(b.o);
            eK = (!isStreamL && !isShared && b.k) ? getCachedWeight(b.k) : null;
            eV = (!isStreamL && !isShared && b.v) ? getCachedWeight(b.v) : null;
            eAG = (!isStreamL && b.attnGate) ? getCachedWeight(b.attnGate) : null;
            if (!isStreamL && (!eQ || !eO || (!isShared && !eK) || (!isShared && !eV && !M.vNorm) || (b.attnGate && !eAG))) return failClean();
            const cCos = b.swa ? gCosSwa : gCos, cSin = b.swa ? gSinSwa : gSin;
            const rDimCfg = b.swa ? (M.ropeDimSwa || 0) : (M.ropeDim || 0);
            const rotDim = (rDimCfg > 0 && rDimCfg < lhd) ? rDimCfg : lhd;
            const neoxBit = M.ropeNeox ? 1 : 0;
            const gQn = b.qn ? mkStgF32(b.qn) : gDummyRO;
            const gQb = b.qb ? mkStgF32(b.qb) : gDummyRO;
            const uQHead = mkUniU32([H, lhd, rotDim, neoxBit | (b.qn ? 2 : 0) | 8 | (b.qb ? 32 : 0), lkvD, epsBits, 0, 0]);
            bgQHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uQHead } }, { binding: 1, resource: { buffer: uDyn } },
              { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gQn } },
              { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
              { binding: 6, resource: { buffer: gDummyRW } }, { binding: 7, resource: { buffer: gQb } }
            ] });
            if (!isShared) {
              const gKn = b.kn ? mkStgF32(b.kn) : gDummyRO;
              const gKb = b.kb ? mkStgF32(b.kb) : gDummyRO;
              const uKHead = mkUniU32([lHkv, lhd, rotDim, neoxBit | (b.kn ? 2 : 0) | 8 | 16 | (b.kb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
              bgKHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uKHead } }, { binding: 1, resource: { buffer: uDyn } },
                { binding: 2, resource: { buffer: gK } }, { binding: 3, resource: { buffer: gKn } },
                { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
                { binding: 6, resource: { buffer: gKCache[l] } }, { binding: 7, resource: { buffer: gKb } }
              ] });
              const gVb = b.vb ? mkStgF32(b.vb) : gDummyRO;
              const uVHead = mkUniU32([lHkv, lhd, rotDim, (M.vNorm ? 4 : 0) | 16 | (b.vb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
              bgVHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uVHead } }, { binding: 1, resource: { buffer: uDyn } },
                { binding: 2, resource: { buffer: gV } }, { binding: 3, resource: { buffer: gDummyRO } },
                { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } },
                { binding: 6, resource: { buffer: gVCache[l] } }, { binding: 7, resource: { buffer: gVb } }
              ] });
            }
            if (b.qGateInterleaved) {
              const uQG = mkUniU32([lqD, lhd]);
              bgSplitQG = device.createBindGroup({ layout: pipeSplitQG.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uQG } }, { binding: 1, resource: { buffer: gQGate } },
                { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gAttnG } }
              ] });
            }
            if (b.qGateInterleaved || b.attnGate) {
              const uSG = mkUniU32([lqD, 0]);
              bgSigGate = device.createBindGroup({ layout: pipeSigGate.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: uSG } }, { binding: 1, resource: { buffer: gA } },
                { binding: 2, resource: { buffer: gAttnG } }
              ] });
            }
            const sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(lhd));
            const uAttn = mkUniU32([H, lHkv, lhd, lkvD, b.win || 0, _f32Bits(sc1), ctx, useQ8Kv ? 1 : 0]);
            bgAttn = device.createBindGroup({ layout: pipeGqaAttn.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uAttn } }, { binding: 1, resource: { buffer: uDyn } },
              { binding: 2, resource: { buffer: gQ } }, { binding: 3, resource: { buffer: gKCache[l] } },
              { binding: 4, resource: { buffer: gVCache[l] } }, { binding: 5, resource: { buffer: gSc } },
              { binding: 6, resource: { buffer: gA } }
            ] });
          }
          let bgPan = null, bgPfn = null, bgResAttn = bgResT, bgResFfn = bgResT;
          if (b.pan) {
            const gPan = mkStgF32(b.pan);
            bgPan = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPan } }, { binding: 3, resource: { buffer: gT2 } }] });
            bgResAttn = bgResT2;
          }
          if (b.ob) {
            const gOb = mkStgF32(b.ob);
            const uResOb = mkUniU32([D, resScBits, oneBits, 1]);
            bgResAttn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResOb } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: b.pan ? gT2 : gT } }, { binding: 3, resource: { buffer: gOb } }] });
          }
          if (b.pfn) {
            const gPfn = mkStgF32(b.pfn);
            bgPfn = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPfn } }, { binding: 3, resource: { buffer: gT2 } }] });
          }
          const hasPleLayer = !!(pleDim > 0 && b.pleGate && b.pleProj && gPle);
          if (b.lsc !== undefined && !hasPleLayer) {
            const uResLsc = mkUniU32([D, resScBits, _f32Bits(b.lsc), 0]);
            bgResFfn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResLsc } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: b.pfn ? gT2 : gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
          } else if (b.pfn) {
            bgResFfn = bgResT2;
          }
          let mPleGate = null, bgPleAct = null, mPleProj = null, bgPleNorm = null, bgResPle = null;
          if (hasPleLayer) {
            mPleGate = ePleG ? _mkMatH(b.pleGate, ePleG, gX, gPleG) : null;
            const uPle = mkUniU32([pleDim, l * pleDim]);
            bgPleAct = device.createBindGroup({ layout: pipePleAct.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uPle } }, { binding: 1, resource: { buffer: gPleG } }, { binding: 2, resource: { buffer: gPle } }] });
            mPleProj = ePleP ? _mkMatH(b.pleProj, ePleP, gPleG, gT) : null;
            if (b.plePostNorm) {
              const gPlePn = mkStgF32(b.plePostNorm);
              bgPleNorm = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT } }, { binding: 2, resource: { buffer: gPlePn } }, { binding: 3, resource: { buffer: gT2 } }] });
            }
            if (b.lsc !== undefined) {
              const uResPleLsc = mkUniU32([D, oneBits, _f32Bits(b.lsc), 0]);
              bgResPle = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPleLsc } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: bgPleNorm ? gT2 : gT } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            } else {
              bgResPle = bgPleNorm ? bgResPleT2 : bgResPleT;
            }
          }
          let bgActL = bgActFfn;
          if (b.g.r !== FF) {
            const uActL = mkUniU32([b.g.r, M.act === 'gelu' ? 1 : 0]);
            bgActL = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uActL } }, { binding: 1, resource: { buffer: gGate } },
              { binding: 2, resource: { buffer: gUp } }, { binding: 3, resource: { buffer: gFfnIn } }
            ] });
          }
          layers[l] = {
            stream: isStreamL, _blk: isStreamL ? b : null, hasPleLayer: hasPleLayer,
            dn: dnLayer,
            isShared: isShared, copyKv: !dnLayer && !isShared && !b.v, lqD: lqD, lkvD: lkvD, lHkv: lHkv, ff: b.g.r,
            qR: b.q ? b.q.r : 0, kR: b.k ? b.k.r : 0, vR: b.v ? b.v.r : 0,
            bgN1: bgN1, bgN2: bgN2, bgAct: bgActL,
            mQ: eQ ? _mkMatH(b.q, eQ, gH, b.qGateInterleaved ? gQGate : gQ) : null,
            mK: eK ? _mkMatH(b.k, eK, gH, gK) : null, mV: eV ? _mkMatH(b.v, eV, gH, gV) : null,
            mAG: eAG ? _mkMatH(b.attnGate, eAG, gH, gAttnG) : null, bgSplitQG: bgSplitQG, bgSigGate: bgSigGate,
            bgQHead: bgQHead, bgKHead: bgKHead, bgVHead: bgVHead, bgAttn: bgAttn,
            mO: eO ? _mkMatH(b.o, eO, gA, gT) : null, bgPan: bgPan, bgResAttn: bgResAttn,
            mG: eG ? _mkMatH(b.g, eG, gH, gGate) : null, mU: eU ? _mkMatH(b.u, eU, gH, gUp) : null, mD: eD ? _mkMatH(b.d, eD, gFfnIn, gT) : null,
            bgPfn: bgPfn, bgResFfn: bgResFfn,
            mPleGate: mPleGate, bgPleAct: bgPleAct, mPleProj: mPleProj, bgPleNorm: bgPleNorm, bgResPle: bgResPle
          };
        }
        const eOHead = getCachedWeight(O);
        if (!eOHead) return failClean();
        const gNf = mkStgF32(M.nf);
        const bgNf = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX } }, { binding: 2, resource: { buffer: gNf } }, { binding: 3, resource: { buffer: gH } }] });
        const mHead = _mkMatH(O, eOHead, gH, gLogits);
        const hasLogitPost = (M.logitScale > 0 && M.logitScale !== 1) || (M.logitSoftCap > 0);
        let bgLogitPost = null;
        if (hasLogitPost) {
          const invSc = (M.logitScale > 0 && M.logitScale !== 1) ? (1 / M.logitScale) : 1;
          const cap = M.logitSoftCap > 0 ? M.logitSoftCap : 0;
          const uLgPost = mkUniU32([V, _f32Bits(invSc), _f32Bits(cap), _f32Bits(cap > 0 ? 1 / cap : 0)]);
          bgLogitPost = device.createBindGroup({ layout: pipeLogitPost.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uLgPost } }, { binding: 1, resource: { buffer: gLogits } }] });
        }
        const uArgCfg = mkUniU32([V, 0]);
        const bgArg1 = device.createBindGroup({ layout: pipeArgmax1.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: uArgCfg } }, { binding: 1, resource: { buffer: gLogits } },
          { binding: 2, resource: { buffer: gArgVal } }, { binding: 3, resource: { buffer: gArgIdx } }
        ] });
        const bgArg2 = device.createBindGroup({ layout: pipeArgmax2.getBindGroupLayout(0), entries: [
          { binding: 0, resource: { buffer: gArgVal } }, { binding: 1, resource: { buffer: gArgIdx } },
          { binding: 2, resource: { buffer: gArgBest } }
        ] });
        /* 専用 Prefill Batch-4 GEMM パイプライン (Q4_0 / Q4_K / Q8_0 / F32 の重みを1回読込で4トークン同時計算: VRAM帯域 4倍効率化) */
        let b4 = null;
        if (!hasDn && pleDim === 0 && hotL === L && !lowMem && 4 * scBytes <= maxBindBytes) {
          let canB4 = true;
          for (let l = 0; l < L; l++) {
            const b = M.blk[l];
            if (b.qGateInterleaved || b.attnGate || b.ob || (b.q && b.q.hdmd) || (b.k && b.k.hdmd) || (b.v && b.v.hdmd) || (b.o && b.o.hdmd) || b.g.hdmd || b.u.hdmd || b.d.hdmd) { canB4 = false; break; }
            const okK = (W) => !W || (W.k === 'f' || W.k === 'q8' || W.k === 'q4' || W.k === 'q4k');
            if (!okK(b.q) || !okK(b.k) || !okK(b.v) || !okK(b.o) || !okK(b.g) || !okK(b.u) || !okK(b.d)) { canB4 = false; break; }
          }
          if (canB4) {
            const b4Owned = [];
            const mkB4 = (sz, usage, init) => {
              const b2 = device.createBuffer({ size: Math.max(4, (sz + 3) & ~3), usage: usage });
              b4Owned.push(b2);
              if (init) device.queue.writeBuffer(b2, 0, init);
              return b2;
            };
            const mkB4Uni = (vals) => mkB4(vals.length * 4, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, new Uint32Array(vals));
            const mkB4F32 = (arr) => { const f = arr instanceof Float32Array ? arr : Float32Array.from(arr); return mkB4(f.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, f); };
            const gX4 = mkB4(4 * D * 4, STG_RW), gH4 = mkB4(4 * D * 4, STG_RW), gT4 = mkB4(4 * D * 4, STG_RW), gT24 = mkB4(4 * D * 4, STG_RW);
            const gQ4 = mkB4(4 * maxQDim * 4, STG_RW), gK4 = mkB4(4 * maxKvDim * 4, STG_RW), gV4 = mkB4(4 * maxKvDim * 4, STG_RW), gA4 = mkB4(4 * maxQDim * 4, STG_RW);
            const gGate4 = mkB4(4 * FF * 4, STG_RW), gUp4 = mkB4(4 * FF * 4, STG_RW), gFfnIn4 = mkB4(4 * FF * 4, STG_RW);
            const gSc4 = mkB4(4 * scBytes, GPUBufferUsage.STORAGE);
            const uResPlain4 = mkB4Uni([4 * D, resScBits, oneBits, 0]);
            const bgResT4 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gT4 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            const bgResT24 = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResPlain4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gT24 } }, { binding: 3, resource: { buffer: gDummyRO } }] });
            const uActFfn4 = mkB4Uni([4 * FF, M.act === 'gelu' ? 1 : 0]);
            const bgActFfn4 = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uActFfn4 } }, { binding: 1, resource: { buffer: gGate4 } }, { binding: 2, resource: { buffer: gUp4 } }, { binding: 3, resource: { buffer: gFfnIn4 } }] });
            const b4Layers = new Array(L);
            for (let l = 0; l < L; l++) {
              const b = M.blk[l], ly = layers[l];
              const isShared = ly.isShared, lhd = b.hd || M.hd, lHkv = ly.lHkv, lkvD = ly.lkvD;
              const mQ = _mkMatBgB4(getCachedWeight(b.q), gH4, gQ4);
              const mK = (!isShared && b.k) ? _mkMatBgB4(getCachedWeight(b.k), gH4, gK4) : null;
              const mV = (!isShared && b.v) ? _mkMatBgB4(getCachedWeight(b.v), gH4, gV4) : null;
              const mO = _mkMatBgB4(getCachedWeight(b.o), gA4, gT4);
              const mG = _mkMatBgB4(getCachedWeight(b.g), gH4, gGate4);
              const mU = _mkMatBgB4(getCachedWeight(b.u), gH4, gUp4);
              const mD = _mkMatBgB4(getCachedWeight(b.d), gFfnIn4, gT4);
              if (!mQ || !mO || !mG || !mU || !mD || (!isShared && !mK) || (!isShared && b.v && !mV)) { canB4 = false; break; }
              const gN1 = mkB4F32(b.n1);
              const gN2 = mkB4F32(b.n2);
              const bgN1 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gN1 } }, { binding: 3, resource: { buffer: gH4 } }] });
              const bgN2 = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: gN2 } }, { binding: 3, resource: { buffer: gH4 } }] });
              const cCos = b.swa ? gCosSwa : gCos, cSin = b.swa ? gSinSwa : gSin;
              const rDimCfg = b.swa ? (M.ropeDimSwa || 0) : (M.ropeDim || 0), rotDim = (rDimCfg > 0 && rDimCfg < lhd) ? rDimCfg : lhd, neoxBit = M.ropeNeox ? 1 : 0;
              const gQn = b.qn ? mkB4F32(b.qn) : gDummyRO;
              const gQb = b.qb ? mkB4F32(b.qb) : gDummyRO;
              const uQHead = mkB4Uni([H, lhd, rotDim, neoxBit | (b.qn ? 2 : 0) | 8 | (b.qb ? 32 : 0), lkvD, epsBits, 0, 0]);
              const bgQHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uQHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gQ4 } }, { binding: 3, resource: { buffer: gQn } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gDummyRW } }, { binding: 7, resource: { buffer: gQb } }] });
              let bgKHead = null, bgVHead = null;
              if (!isShared) {
                const gKn = b.kn ? mkB4F32(b.kn) : gDummyRO;
                const gKb = b.kb ? mkB4F32(b.kb) : gDummyRO;
                const uKHead = mkB4Uni([lHkv, lhd, rotDim, neoxBit | (b.kn ? 2 : 0) | 8 | 16 | (b.kb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
                bgKHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uKHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gK4 } }, { binding: 3, resource: { buffer: gKn } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gKCache[l] } }, { binding: 7, resource: { buffer: gKb } }] });
                const gVb = b.vb ? mkB4F32(b.vb) : gDummyRO;
                const uVHead = mkB4Uni([lHkv, lhd, rotDim, (M.vNorm ? 4 : 0) | 16 | (b.vb ? 32 : 0) | q8KvBit, lkvD, epsBits, 0, 0]);
                bgVHead = device.createBindGroup({ layout: pipeHeadRopeKv.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uVHead } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gV4 } }, { binding: 3, resource: { buffer: gDummyRO } }, { binding: 4, resource: { buffer: cCos } }, { binding: 5, resource: { buffer: cSin } }, { binding: 6, resource: { buffer: gVCache[l] } }, { binding: 7, resource: { buffer: gVb } }] });
              }
              const sc1 = M.attnScale > 0 ? M.attnScale : (1 / Math.sqrt(lhd));
              const uAttn = mkB4Uni([H, lHkv, lhd, lkvD, b.win || 0, _f32Bits(sc1), ctx, useQ8Kv ? 1 : 0]);
              const bgAttn = device.createBindGroup({ layout: pipeGqaAttn.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uAttn } }, { binding: 1, resource: { buffer: uDyn } }, { binding: 2, resource: { buffer: gQ4 } }, { binding: 3, resource: { buffer: gKCache[l] } }, { binding: 4, resource: { buffer: gVCache[l] } }, { binding: 5, resource: { buffer: gSc4 } }, { binding: 6, resource: { buffer: gA4 } }] });
              let bgPan = null, bgPfn = null, bgResAttn = bgResT4, bgResFfn = bgResT4;
              if (b.pan) { const gPan = mkB4F32(b.pan); bgPan = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT4 } }, { binding: 2, resource: { buffer: gPan } }, { binding: 3, resource: { buffer: gT24 } }] }); bgResAttn = bgResT24; }
              if (b.pfn) { const gPfn = mkB4F32(b.pfn); bgPfn = device.createBindGroup({ layout: pipeRms.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uRmsD } }, { binding: 1, resource: { buffer: gT4 } }, { binding: 2, resource: { buffer: gPfn } }, { binding: 3, resource: { buffer: gT24 } }] }); }
              if (b.lsc !== undefined) { const uResLsc4 = mkB4Uni([4 * D, resScBits, _f32Bits(b.lsc), 0]); bgResFfn = device.createBindGroup({ layout: pipeResAdd.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uResLsc4 } }, { binding: 1, resource: { buffer: gX4 } }, { binding: 2, resource: { buffer: b.pfn ? gT24 : gT4 } }, { binding: 3, resource: { buffer: gDummyRO } }] }); }
              else if (b.pfn) bgResFfn = bgResT24;
              let bgAct = bgActFfn4;
              if (b.g.r !== FF) { const uAL4 = mkB4Uni([4 * b.g.r, M.act === 'gelu' ? 1 : 0]); bgAct = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uAL4 } }, { binding: 1, resource: { buffer: gGate4 } }, { binding: 2, resource: { buffer: gUp4 } }, { binding: 3, resource: { buffer: gFfnIn4 } }] }); }
              b4Layers[l] = { isShared: isShared, copyKv: ly.copyKv, lkvD: lkvD, lHkv: lHkv, qR: ly.qR, kR: ly.kR, vR: ly.vR, ff: ly.ff, bgN1: bgN1, bgN2: bgN2, mQ: mQ, mK: mK, mV: mV, bgQHead: bgQHead, bgKHead: bgKHead, bgVHead: bgVHead, bgAttn: bgAttn, mO: mO, bgPan: bgPan, bgResAttn: bgResAttn, mG: mG, mU: mU, bgAct: bgAct, mD: mD, bgPfn: bgPfn, bgResFfn: bgResFfn };
            }
            if (canB4) {
              for (let k = 0; k < b4Owned.length; k++) owned.push(b4Owned[k]);
              b4 = { gX4: gX4, gK4: gK4, gV4: gV4, layers: b4Layers };
            } else {
              for (let k = 0; k < b4Owned.length; k++) { try { b4Owned[k].destroy(); } catch (e) {} }
            }
          }
        }
        /* Ping-Pong ストリーミング層用オンデマンド重みバインド/解放ヘルパ */
        const bindStreamLayer = (ly) => {
          const b = ly._blk;
          if (!b) return false;
          const eG = getCachedWeight(b.g), eU = getCachedWeight(b.u), eD = getCachedWeight(b.d);
          if (!eG || !eU || !eD) return false;
          ly.mG = _mkMatH(b.g, eG, gH, gGate); ly.mU = _mkMatH(b.u, eU, gH, gUp); ly.mD = _mkMatH(b.d, eD, gFfnIn, gT);
          if (ly.dn) {
            const dn = b.deltanet;
            const eQ = getCachedWeight(dn.qkv), eO = getCachedWeight(dn.outProj);
            const eGt = dn.gate ? getCachedWeight(dn.gate) : null, eA = dn.alpha ? getCachedWeight(dn.alpha) : null, eB = dn.beta ? getCachedWeight(dn.beta) : null;
            if (!eQ || !eO || (dn.gate && !eGt) || (dn.alpha && !eA) || (dn.beta && !eB)) return false;
            ly.dn.mQkv = _mkMatH(dn.qkv, eQ, gH, gDnQkv); ly.dn.mOut = _mkMatH(dn.outProj, eO, gDnY, gT);
            ly.dn.mGate = eGt ? _mkMatH(dn.gate, eGt, gH, gDnGate) : null;
            ly.dn.mAlpha = eA ? _mkMatH(dn.alpha, eA, gH, gDnAlpha) : null;
            ly.dn.mBeta = eB ? _mkMatH(dn.beta, eB, gH, gDnBeta) : null;
          } else {
            const eQ = getCachedWeight(b.q), eO = getCachedWeight(b.o);
            const eK = !ly.isShared && b.k ? getCachedWeight(b.k) : null, eV = !ly.isShared && b.v ? getCachedWeight(b.v) : null;
            const eAG = b.attnGate ? getCachedWeight(b.attnGate) : null;
            if (!eQ || !eO || (!ly.isShared && !eK) || (!ly.isShared && b.v && !eV) || (b.attnGate && !eAG)) return false;
            ly.mQ = _mkMatH(b.q, eQ, gH, b.qGateInterleaved ? gQGate : gQ); ly.mO = _mkMatH(b.o, eO, gA, gT);
            ly.mK = eK ? _mkMatH(b.k, eK, gH, gK) : null; ly.mV = eV ? _mkMatH(b.v, eV, gH, gV) : null;
            ly.mAG = eAG ? _mkMatH(b.attnGate, eAG, gH, gAttnG) : null;
          }
          if (ly.hasPleLayer) {
            const ePG = getCachedWeight(b.pleGate), ePP = getCachedWeight(b.pleProj);
            if (!ePG || !ePP) return false;
            ly.mPleGate = _mkMatH(b.pleGate, ePG, gX, gPleG); ly.mPleProj = _mkMatH(b.pleProj, ePP, gPleG, gT);
          }
          return true;
        };
        const unbindStreamLayer = (ly) => {
          const b = ly._blk;
          if (!b) return;
          releaseWeight(b.g); releaseWeight(b.u); releaseWeight(b.d);
          if (b.deltanet) { releaseWeight(b.deltanet.qkv); releaseWeight(b.deltanet.outProj); releaseWeight(b.deltanet.gate); releaseWeight(b.deltanet.alpha); releaseWeight(b.deltanet.beta); }
          else { releaseWeight(b.q); releaseWeight(b.k); releaseWeight(b.v); releaseWeight(b.o); releaseWeight(b.attnGate); }
          if (ly.hasPleLayer) { releaseWeight(b.pleGate); releaseWeight(b.pleProj); }
          ly.mQ = ly.mK = ly.mV = ly.mO = ly.mAG = ly.mG = ly.mU = ly.mD = ly.mPleGate = ly.mPleProj = null;
          if (ly.dn) { ly.dn.mQkv = ly.dn.mGate = ly.dn.mAlpha = ly.dn.mBeta = ly.dn.mOut = null; }
        };
        return {
          M: M, D: D, L: L, H: H, V: V, FF: FF, pleDim: pleDim, hotL: hotL, streamingLayers: hotL < L, kvQuant: useQ8Kv ? 'q8' : 'f16', vramBudgetMB: vramBudgetBytes ? Math.round(vramBudgetBytes / (1024 * 1024)) : 0, hasGpuPle: !!(mPleModelProj && bgPleFinish), hasBatch4: !!b4, b4: b4, owned: owned, dynArr: new Uint32Array(4), pleF32: pleDim > 0 ? new Float32Array(L * pleDim) : null, _resObj: { ok: true, argmax: -1 },
          gX: gX, gK: gK, gV: gV, gPle: gPle, gPleTok: gPleTok, mPleModelProj: mPleModelProj, bgPleFinish: bgPleFinish, gLogits: gLogits, gLogitsRead: gLogitsRead, gArgBest: gArgBest, gArgRead: gArgRead, uDyn: uDyn, gDynTable: gDynTable, gXPrefill: null, capXPrefill: 0, gPlePrefill: null, capPlePrefill: 0,
          bgActFfn: bgActFfn, layers: layers, bgNf: bgNf, mHead: mHead, bgLogitPost: bgLogitPost, bgArg1: bgArg1, bgArg2: bgArg2, bindStreamLayer: bindStreamLayer, unbindStreamLayer: unbindStreamLayer,
          destroy: () => { for (const b of owned) { try { b.destroy(); } catch (e) {} } owned.length = 0; }
        };
      };
      const _dispMat = (pass, m, rows) => {
        if (m.sharded) {
          for (let k = 0; k < m.parts.length; k++) _dispMat(pass, m.parts[k].m, m.parts[k].rows);
          return;
        }
        const nWgs = m.r4 ? Math.ceil(rows / 4) : rows;
        const wgX = Math.min(nWgs, 32768), wgY = Math.ceil(nWgs / wgX);
        pass.setPipeline(m.pipe); pass.setBindGroup(0, m.bg); pass.dispatchWorkgroups(wgX, wgY);
      };
      const _dispMatH = (pass, mh, rows) => {
        if (mh.fwht) {
          pass.setPipeline(pipeFwht); pass.setBindGroup(0, mh.fwht.bg); pass.dispatchWorkgroups(mh.fwht.nBlk);
        }
        _dispMat(pass, mh.mat, rows);
      };
      const _encodeOneResidentLayer = (enc, p, rs, ly, wgD) => {
        p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN1); p.dispatchWorkgroups(1);
        if (ly.dn) {
          const dn = ly.dn;
          _dispMatH(p, dn.mQkv, dn.qkvR);
          if (dn.mGate) _dispMatH(p, dn.mGate, dn.yR);
          if (dn.mAlpha) _dispMatH(p, dn.mAlpha, dn.nH);
          if (dn.mBeta) _dispMatH(p, dn.mBeta, dn.nH);
          p.setPipeline(pipeDnConv); p.setBindGroup(0, dn.bgConv); p.dispatchWorkgroups(Math.ceil(dn.qkvR / 64));
          p.setPipeline(pipeDnRec); p.setBindGroup(0, dn.bgRec); p.dispatchWorkgroups(dn.nH);
          _dispMatH(p, dn.mOut, rs.D);
        } else {
          _dispMatH(p, ly.mQ, ly.qR);
          if (ly.mK) _dispMatH(p, ly.mK, ly.kR);
          if (ly.mV) _dispMatH(p, ly.mV, ly.vR);
          if (ly.mAG) _dispMatH(p, ly.mAG, ly.lqD);
          if (ly.bgSplitQG) { p.setPipeline(pipeSplitQG); p.setBindGroup(0, ly.bgSplitQG); p.dispatchWorkgroups(Math.ceil(ly.lqD / 64)); }
          if (ly.copyKv) {
            p.end();
            enc.copyBufferToBuffer(rs.gK, 0, rs.gV, 0, ly.lkvD * 4);
            p = enc.beginComputePass();
          }
          p.setPipeline(pipeHeadRopeKv);
          p.setBindGroup(0, ly.bgQHead); p.dispatchWorkgroups(rs.H);
          if (!ly.isShared) {
            p.setBindGroup(0, ly.bgKHead); p.dispatchWorkgroups(ly.lHkv);
            p.setBindGroup(0, ly.bgVHead); p.dispatchWorkgroups(ly.lHkv);
          }
          p.setPipeline(pipeGqaAttn); p.setBindGroup(0, ly.bgAttn); p.dispatchWorkgroups(rs.H);
          if (ly.bgSigGate) { p.setPipeline(pipeSigGate); p.setBindGroup(0, ly.bgSigGate); p.dispatchWorkgroups(Math.ceil(ly.lqD / 64)); }
          _dispMatH(p, ly.mO, rs.D);
        }
        if (ly.bgPan) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPan); p.dispatchWorkgroups(1); }
        p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResAttn); p.dispatchWorkgroups(wgD);
        p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN2); p.dispatchWorkgroups(1);
        _dispMatH(p, ly.mG, ly.ff);
        _dispMatH(p, ly.mU, ly.ff);
        p.setPipeline(pipeActMul); p.setBindGroup(0, ly.bgAct); p.dispatchWorkgroups(Math.ceil(ly.ff / 64));
        _dispMatH(p, ly.mD, rs.D);
        if (ly.bgPfn) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPfn); p.dispatchWorkgroups(1); }
        p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResFfn); p.dispatchWorkgroups(wgD);
        if (ly.mPleGate) {
          _dispMatH(p, ly.mPleGate, rs.pleDim);
          p.setPipeline(pipePleAct); p.setBindGroup(0, ly.bgPleAct); p.dispatchWorkgroups(Math.ceil(rs.pleDim / 64));
          _dispMatH(p, ly.mPleProj, rs.D);
          if (ly.bgPleNorm) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPleNorm); p.dispatchWorkgroups(1); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResPle); p.dispatchWorkgroups(wgD);
        }
        return p;
      };
      const _encodeResidentBody = (enc, rs, hasPle) => {
        const wgD = Math.ceil(rs.D / 64);
        let p = enc.beginComputePass();
        if (rs.hasGpuPle && hasPle) {
          _dispMatH(p, rs.mPleModelProj, rs.L * rs.pleDim);
          p.setPipeline(pipePleFinish); p.setBindGroup(0, rs.bgPleFinish); p.dispatchWorkgroups(rs.L);
        }
        const lim = rs.hotL !== undefined ? rs.hotL : rs.L;
        for (let l = 0; l < lim; l++) p = _encodeOneResidentLayer(enc, p, rs, rs.layers[l], wgD);
        return p;
      };
      /* 低VRAM Ping-Pong ストリーミング実行: 常駐外層 (hotL..L-1) を 1層ずつ GPU 上で完結実行し即解放 (VRAM O(1) 制限) */
      const _runStreamLayersAsync = async (rs, isPrefill) => {
        const wgD = Math.ceil(rs.D / 64);
        for (let l = rs.hotL; l < rs.L; l++) {
          const ly = rs.layers[l];
          if (!rs.bindStreamLayer(ly)) return false;
          const enc = device.createCommandEncoder();
          let p = enc.beginComputePass();
          p = _encodeOneResidentLayer(enc, p, rs, ly, wgD);
          p.end();
          device.queue.submit([enc.finish()]);
          gpuStats.submits++;
          if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
          if (typeof device.queue.onSubmittedWorkDone === 'function') await device.queue.onSubmittedWorkDone();
          rs.unbindStreamLayer(ly);
        }
        return true;
      };
      const _encodeResidentBatch4 = (enc, rs) => {
        const b4 = rs.b4, wgD4 = Math.ceil((4 * rs.D) / 64);
        let p = enc.beginComputePass();
        for (let l = 0; l < rs.L; l++) {
          const ly = b4.layers[l];
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN1); p.dispatchWorkgroups(4);
          _dispMat(p, ly.mQ, ly.qR);
          if (ly.mK) _dispMat(p, ly.mK, ly.kR);
          if (ly.mV) _dispMat(p, ly.mV, ly.vR);
          if (ly.copyKv) {
            p.end();
            enc.copyBufferToBuffer(b4.gK4, 0, b4.gV4, 0, 4 * ly.lkvD * 4);
            p = enc.beginComputePass();
          }
          p.setPipeline(pipeHeadRopeKv);
          p.setBindGroup(0, ly.bgQHead); p.dispatchWorkgroups(rs.H, 4);
          if (!ly.isShared) {
            p.setBindGroup(0, ly.bgKHead); p.dispatchWorkgroups(ly.lHkv, 4);
            p.setBindGroup(0, ly.bgVHead); p.dispatchWorkgroups(ly.lHkv, 4);
          }
          p.setPipeline(pipeGqaAttn); p.setBindGroup(0, ly.bgAttn); p.dispatchWorkgroups(rs.H, 4);
          _dispMat(p, ly.mO, rs.D);
          if (ly.bgPan) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPan); p.dispatchWorkgroups(4); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResAttn); p.dispatchWorkgroups(wgD4);
          p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgN2); p.dispatchWorkgroups(4);
          _dispMat(p, ly.mG, ly.ff);
          _dispMat(p, ly.mU, ly.ff);
          p.setPipeline(pipeActMul); p.setBindGroup(0, ly.bgAct); p.dispatchWorkgroups(Math.ceil((4 * ly.ff) / 64));
          _dispMat(p, ly.mD, rs.D);
          if (ly.bgPfn) { p.setPipeline(pipeRms); p.setBindGroup(0, ly.bgPfn); p.dispatchWorkgroups(4); }
          p.setPipeline(pipeResAdd); p.setBindGroup(0, ly.bgResFfn); p.dispatchWorkgroups(wgD4);
        }
        p.end();
      };
      const _finishResidentHead = async (enc, p, rs, greedyArgmax, logitsOut, isPrefill) => {
        p.setPipeline(pipeRms); p.setBindGroup(0, rs.bgNf); p.dispatchWorkgroups(1);
        _dispMatH(p, rs.mHead, rs.V);
        if (rs.bgLogitPost) { p.setPipeline(pipeLogitPost); p.setBindGroup(0, rs.bgLogitPost); p.dispatchWorkgroups(Math.ceil(rs.V / 64)); }
        const res = rs._resObj;
        if (greedyArgmax) {
          p.setPipeline(pipeArgmax1); p.setBindGroup(0, rs.bgArg1); p.dispatchWorkgroups(256);
          p.setPipeline(pipeArgmax2); p.setBindGroup(0, rs.bgArg2); p.dispatchWorkgroups(1);
          p.end();
          enc.copyBufferToBuffer(rs.gArgBest, 0, rs.gArgRead, 0, 8);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
          await rs.gArgRead.mapAsync(GPUMapMode.READ, 0, 8);
          const rawArg = rs.gArgRead.getMappedRange(0, 8);
          const bestId = new Uint32Array(rawArg, 0, 1)[0];
          const bestVal = new Float32Array(rawArg, 4, 1)[0];
          rs.gArgRead.unmap();
          res.ok = Number.isFinite(bestVal) && bestId < rs.V;
          res.argmax = res.ok ? bestId : -1;
          return res;
        }
        p.end();
        enc.copyBufferToBuffer(rs.gLogits, 0, rs.gLogitsRead, 0, rs.V * 4);
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.syncReadbacks++;
        if (isPrefill) gpuStats.prefillSubmits++; else gpuStats.decodeSubmits++;
        await rs.gLogitsRead.mapAsync(GPUMapMode.READ, 0, rs.V * 4);
        const view = new Float32Array(rs.gLogitsRead.getMappedRange(0, rs.V * 4));
        const ok = view.length >= rs.V && Number.isFinite(view[0]) && Number.isFinite(view[rs.V - 1]);
        if (ok && logitsOut) for (let i = 0; i < rs.V; i++) logitsOut[i] = view[i];
        rs.gLogitsRead.unmap();
        res.ok = ok; res.argmax = -1;
        return res;
      };
      const stepResidentAsync = async (rs, xIn, pos, wantLogits, greedyArgmax, logitsOut, pleIn) => {
        const xArr = _toF32(xIn);
        rs.dynArr[0] = pos >>> 0;
        device.queue.writeBuffer(rs.gX, 0, xArr.buffer, xArr.byteOffset, rs.D * 4);
        device.queue.writeBuffer(rs.uDyn, 0, rs.dynArr);
        if (rs.gPle && pleIn) {
          const pf = rs.pleF32;
          for (let i = 0; i < pf.length; i++) pf[i] = pleIn[i];
          device.queue.writeBuffer(rs.hasGpuPle ? rs.gPleTok : rs.gPle, 0, pf);
        }
        const enc = device.createCommandEncoder();
        const p = _encodeResidentBody(enc, rs, !!pleIn);
        if (rs.streamingLayers) {
          p.end();
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; if (wantLogits) gpuStats.decodeSubmits++; else gpuStats.prefillSubmits++;
          if (!(await _runStreamLayersAsync(rs, !wantLogits))) { rs._resObj.ok = false; rs._resObj.argmax = -1; return rs._resObj; }
          if (wantLogits) {
            const encH = device.createCommandEncoder();
            return _finishResidentHead(encH, encH.beginComputePass(), rs, greedyArgmax, logitsOut, false);
          }
          rs._resObj.ok = true; rs._resObj.argmax = -1;
          return rs._resObj;
        }
        if (wantLogits) return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, false);
        p.end();
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.prefillSubmits++;
        rs._resObj.ok = true; rs._resObj.argmax = -1;
        return rs._resObj;
      };
      /* 専用 Prefill パイプライン: Batch-4 GEMM (4x 重み再利用) + 単一 Submit 融合 Prefill + 低VRAM Ping-Pong ストリーミング */
      const prefillResidentAsync = async (rs, xFlat, startPos, count, wantLastLogits, greedyArgmax, logitsOut, pleFlat) => {
        if (count <= 0) { rs._resObj.ok = true; rs._resObj.argmax = -1; return rs._resObj; }
        const D = rs.D, tokBytes = D * 4, totBytes = count * tokBytes;
        if (rs.streamingLayers) {
          const pleStep = rs.pleDim > 0 ? rs.L * rs.pleDim : 0;
          for (let t = 0; t < count; t++) {
            const r = await stepResidentAsync(rs, xFlat.subarray(t * D, (t + 1) * D), startPos + t, t === count - 1 && wantLastLogits, greedyArgmax, logitsOut, (pleFlat && pleStep > 0) ? pleFlat.subarray(t * pleStep, (t + 1) * pleStep) : null);
            if (!r || !r.ok) return r;
          }
          return rs._resObj;
        }
        if (!rs.gXPrefill || totBytes > rs.capXPrefill) {
          if (rs.gXPrefill) { try { rs.gXPrefill.destroy(); } catch (e) {} }
          rs.capXPrefill = Math.max(totBytes, rs.capXPrefill * 2, 16 * tokBytes);
          rs.gXPrefill = device.createBuffer({ size: rs.capXPrefill, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
          rs.owned.push(rs.gXPrefill);
        }
        device.queue.writeBuffer(rs.gXPrefill, 0, xFlat.buffer, xFlat.byteOffset, totBytes);
        const pleStepBytes = rs.pleDim > 0 ? rs.L * rs.pleDim * 4 : 0;
        if (pleFlat && pleStepBytes > 0) {
          const totPleBytes = count * pleStepBytes;
          if (!rs.gPlePrefill || totPleBytes > rs.capPlePrefill) {
            if (rs.gPlePrefill) { try { rs.gPlePrefill.destroy(); } catch (e) {} }
            rs.capPlePrefill = Math.max(totPleBytes, rs.capPlePrefill * 2, 16 * pleStepBytes);
            rs.gPlePrefill = device.createBuffer({ size: rs.capPlePrefill, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
            rs.owned.push(rs.gPlePrefill);
          }
          device.queue.writeBuffer(rs.gPlePrefill, 0, pleFlat.buffer, pleFlat.byteOffset, totPleBytes);
        }
        const CHUNK = 16;
        let t = 0;
        while (t < count) {
          const end = Math.min(count, t + CHUNK);
          const enc = device.createCommandEncoder();
          let lastWasB4 = false;
          while (t < end) {
            if (rs.b4 && (end - t) >= 4) {
              enc.copyBufferToBuffer(rs.gXPrefill, t * tokBytes, rs.b4.gX4, 0, 4 * tokBytes);
              enc.copyBufferToBuffer(rs.gDynTable, (startPos + t) * 16, rs.uDyn, 0, 16);
              _encodeResidentBatch4(enc, rs);
              gpuStats.batch4Steps++;
              t += 4;
              lastWasB4 = true;
            } else {
              enc.copyBufferToBuffer(rs.gXPrefill, t * tokBytes, rs.gX, 0, tokBytes);
              enc.copyBufferToBuffer(rs.gDynTable, (startPos + t) * 16, rs.uDyn, 0, 16);
              if (pleFlat && pleStepBytes > 0) enc.copyBufferToBuffer(rs.gPlePrefill, t * pleStepBytes, rs.hasGpuPle ? rs.gPleTok : rs.gPle, 0, pleStepBytes);
              const p = _encodeResidentBody(enc, rs, !!pleFlat);
              t++;
              lastWasB4 = false;
              if (t === count && wantLastLogits) return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, true);
              p.end();
            }
          }
          if (t === count && wantLastLogits && lastWasB4) {
            enc.copyBufferToBuffer(rs.b4.gX4, 3 * tokBytes, rs.gX, 0, tokBytes);
            const p = enc.beginComputePass();
            return _finishResidentHead(enc, p, rs, greedyArgmax, logitsOut, true);
          }
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.prefillSubmits++;
        }
        rs._resObj.ok = true; rs._resObj.argmax = -1;
        return rs._resObj;
      };

      /* ---- 非常駐モデル向け GPU DeltaNet 単一 Submit パイプライン (Qwen4-35B-A3B 等の 30 層 DeltaNet を 100% GPU 実行) ---- */
      let dnScratch = null, dnScratchGen = 0, dnStateMap = new WeakMap();
      const _ensureDnScratch = (qkvB, qkvzB, gateB, hB, baB, yB) => {
        const STG_RW = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
        if (!dnScratch) {
          dnScratch = {
            cQkv: 0, cQkvz: 0, cGate: 0, cH: 0, cBa: 0, cY: 0,
            gQkv: null, gQkvz: null, gQkvC: null, gGate: null, gAlpha: null, gBeta: null, gBa: null, gY: null,
            gDummy: track(device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE }))
          };
        }
        const grow = (kBuf, kCap, need) => {
          const sz = Math.max(16, (need + 3) & ~3);
          if (!dnScratch[kBuf] || sz > dnScratch[kCap]) {
            if (dnScratch[kBuf]) { try { dnScratch[kBuf].destroy(); } catch (e) {} liveBufs.delete(dnScratch[kBuf]); }
            dnScratch[kCap] = Math.max(sz, dnScratch[kCap] * 2);
            dnScratch[kBuf] = track(device.createBuffer({ size: dnScratch[kCap], usage: STG_RW }));
            dnScratchGen++;
            return true;
          }
          return false;
        };
        if (grow('gQkv', 'cQkv', qkvB)) {
          if (dnScratch.gQkvC) { try { dnScratch.gQkvC.destroy(); } catch (e) {} liveBufs.delete(dnScratch.gQkvC); }
          dnScratch.gQkvC = track(device.createBuffer({ size: dnScratch.cQkv, usage: STG_RW }));
        }
        grow('gQkvz', 'cQkvz', qkvzB);
        grow('gGate', 'cGate', gateB);
        if (grow('gAlpha', 'cH', hB)) {
          if (dnScratch.gBeta) { try { dnScratch.gBeta.destroy(); } catch (e) {} liveBufs.delete(dnScratch.gBeta); }
          dnScratch.gBeta = track(device.createBuffer({ size: dnScratch.cH, usage: STG_RW }));
        }
        grow('gBa', 'cBa', baB);
        grow('gY', 'cY', yB);
      };
      const deltaNetStepGpuAsync = async (stateObj, layerIdx, dn, eps, h, out) => {
        if (!dn || dn.dk > 256 || (dn.norm && dn.norm.length !== dn.dv) || !dn.outProj || dn.outProj.hdmd) return false;
        if (dn.qkvz) { if (dn.qkvz.hdmd) return false; }
        else if (!dn.qkv || dn.qkv.hdmd || (dn.gate && dn.gate.hdmd)) return false;
        if (dn.betaAlpha) { if (dn.betaAlpha.hdmd) return false; }
        else if ((dn.alpha && dn.alpha.hdmd) || (dn.beta && dn.beta.hdmd)) return false;
        const eOut = getCachedWeight(dn.outProj);
        const eQkvz = dn.qkvz ? getCachedWeight(dn.qkvz) : null;
        const eQkv = !dn.qkvz ? getCachedWeight(dn.qkv) : null;
        const eGate = (!dn.qkvz && dn.gate) ? getCachedWeight(dn.gate) : null;
        const eBa = dn.betaAlpha ? getCachedWeight(dn.betaAlpha) : null;
        const eA = (!dn.betaAlpha && dn.alpha) ? getCachedWeight(dn.alpha) : null;
        const eB = (!dn.betaAlpha && dn.beta) ? getCachedWeight(dn.beta) : null;
        if (!eOut || (dn.qkvz ? !eQkvz : (!eQkv || (dn.gate && !eGate))) || (dn.betaAlpha ? !eBa : ((dn.alpha && !eA) || (dn.beta && !eB)))) return false;
        const nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv || 4;
        const qkvDim = dn.qkvDim || dn.qkv.r, yDim = dn.outProj.c, outD = dn.outProj.r;
        const xArr = _toF32(h);
        ensureIO(xArr.byteLength, outD * 4);
        _ensureDnScratch(qkvDim * 4, dn.qkvz ? dn.qkvz.r * 4 : 16, yDim * 4, Math.max(16, nH * 4), dn.betaAlpha ? dn.betaAlpha.r * 4 : 16, yDim * 4);
        let lMap = dnStateMap.get(stateObj);
        if (!lMap) { lMap = new Map(); dnStateMap.set(stateObj, lMap); }
        let stG = lMap.get(layerIdx);
        if (!stG || stG.dn !== dn) {
          const mkStg = (arr) => {
            const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
            const buf = track(device.createBuffer({ size: Math.max(16, (f32.byteLength + 3) & ~3), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
            device.queue.writeBuffer(buf, 0, f32);
            return buf;
          };
          const mkUni = (vals) => {
            const u32 = new Uint32Array(vals);
            const buf = track(device.createBuffer({ size: u32.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
            device.queue.writeBuffer(buf, 0, u32);
            return buf;
          };
          const gConvHist = track(device.createBuffer({ size: Math.max(16, (dConv - 1) * qkvDim * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const gHState = track(device.createBuffer({ size: Math.max(16, nH * dk * dv * 4), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }));
          const gConvW = dn.conv ? mkStg(dn.conv) : dnScratch.gDummy;
          const pArr = new Float32Array(nH * 2 + dv);
          for (let i = 0; i < nH; i++) pArr[i] = dn.ssmA[i];
          if (dn.dtBias) for (let i = 0; i < nH; i++) pArr[nH + i] = dn.dtBias[i];
          if (dn.norm) for (let i = 0; i < dv; i++) pArr[nH * 2 + i] = dn.norm[i];
          const gParams = mkStg(pArr);
          const uConv = mkUni([qkvDim, dConv, dn.conv ? 1 : 0, 0]);
          const hasGate = !!(dn.gate || dn.qkvz), hasA = !!(dn.alpha || dn.betaAlpha), hasB = !!(dn.beta || dn.betaAlpha);
          const rFlags = (dn.dtBias ? 1 : 0) | (dn.norm ? 2 : 0) | (hasGate ? 4 : 0) | (hasA ? 8 : 0) | (hasB ? 16 : 0) | (dn.sigmoidGate ? 32 : 0);
          const uRec = mkUni([nH, nKH, dk, dv, rFlags, _f32Bits(eps), _f32Bits(1 / Math.sqrt(dk)), 0]);
          stG = { dn: dn, gConvHist: gConvHist, gHState: gHState, gConvW: gConvW, gParams: gParams, uConv: uConv, uRec: uRec, gen: -1, ioG: -1, scG: -1 };
          lMap.set(layerIdx, stG);
        }
        if (stG.ioG !== ioGen || stG.scG !== dnScratchGen) {
          const sc = dnScratch;
          stG.mQkvz = eQkvz ? _mkMatBg(eQkvz, uX, sc.gQkvz) : null;
          stG.mQkv = eQkv ? _mkMatBg(eQkv, uX, sc.gQkv) : null;
          stG.mGate = eGate ? _mkMatBg(eGate, uX, sc.gGate) : null;
          stG.mBa = eBa ? _mkMatBg(eBa, uX, sc.gBa) : null;
          stG.mAlpha = eA ? _mkMatBg(eA, uX, sc.gAlpha) : null;
          stG.mBeta = eB ? _mkMatBg(eB, uX, sc.gBeta) : null;
          stG.bgConv = device.createBindGroup({ layout: pipeDnConv.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: stG.uConv } }, { binding: 1, resource: { buffer: sc.gQkv } },
            { binding: 2, resource: { buffer: stG.gConvW } }, { binding: 3, resource: { buffer: stG.gConvHist } },
            { binding: 4, resource: { buffer: sc.gQkvC } }
          ] });
          stG.bgRec = device.createBindGroup({ layout: pipeDnRec.getBindGroupLayout(0), entries: [
            { binding: 0, resource: { buffer: stG.uRec } }, { binding: 1, resource: { buffer: sc.gQkvC } },
            { binding: 2, resource: { buffer: sc.gAlpha } }, { binding: 3, resource: { buffer: sc.gBeta } },
            { binding: 4, resource: { buffer: stG.gParams } }, { binding: 5, resource: { buffer: (dn.gate || dn.qkvz) ? sc.gGate : sc.gDummy } },
            { binding: 6, resource: { buffer: stG.gHState } }, { binding: 7, resource: { buffer: sc.gY } }
          ] });
          stG.mOut = _mkMatBg(eOut, sc.gY, uY);
          stG.ioG = ioGen; stG.scG = dnScratchGen;
        }
        device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
        const enc = device.createCommandEncoder();
        const curGen = (stateObj && stateObj._gpuDnGen) || 0;
        if (stG.gen !== curGen) {
          enc.clearBuffer(stG.gConvHist);
          enc.clearBuffer(stG.gHState);
          stG.gen = curGen;
        }
        let pass = enc.beginComputePass();
        if (stG.mQkvz) _dispMat(pass, stG.mQkvz, dn.qkvz.r);
        else { _dispMat(pass, stG.mQkv, qkvDim); if (stG.mGate) _dispMat(pass, stG.mGate, yDim); }
        if (stG.mBa) _dispMat(pass, stG.mBa, dn.betaAlpha.r);
        else { if (stG.mAlpha) _dispMat(pass, stG.mAlpha, nH); if (stG.mBeta) _dispMat(pass, stG.mBeta, nH); }
        if (stG.mQkvz || stG.mBa) {
          pass.end();
          if (stG.mQkvz) {
            enc.copyBufferToBuffer(dnScratch.gQkvz, 0, dnScratch.gQkv, 0, qkvDim * 4);
            enc.copyBufferToBuffer(dnScratch.gQkvz, qkvDim * 4, dnScratch.gGate, 0, yDim * 4);
          }
          if (stG.mBa) {
            enc.copyBufferToBuffer(dnScratch.gBa, 0, dnScratch.gBeta, 0, nH * 4);
            enc.copyBufferToBuffer(dnScratch.gBa, nH * 4, dnScratch.gAlpha, 0, nH * 4);
          }
          pass = enc.beginComputePass();
        }
        pass.setPipeline(pipeDnConv); pass.setBindGroup(0, stG.bgConv); pass.dispatchWorkgroups(Math.ceil(qkvDim / 64));
        pass.setPipeline(pipeDnRec); pass.setBindGroup(0, stG.bgRec); pass.dispatchWorkgroups(nH);
        _dispMat(pass, stG.mOut, outD);
        pass.end();
        enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
        device.queue.submit([enc.finish()]);
        gpuStats.submits++; gpuStats.syncReadbacks++;
        await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
        const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
        const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
        if (ok && out) for (let i = 0; i < outD; i++) out[i] = view[i];
        uRead.unmap();
        return ok;
      };

      return {
        kind: 'webgpu',
        device: device,
        mvMatAsync: async (W, x, yOut) => {
          const ent = getCachedWeight(W);
          if (!ent) return null;
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, W.r * 4);
          const pb = _pipeAndBg(ent, uY, -1);
          const rBytes = W.r * 4;
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          _dispMat(pass, pb, W.r);
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, rBytes);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, rBytes);
          const view = new Float32Array(uRead.getMappedRange(0, rBytes));
          if (yOut) {
            const ok = view.length >= W.r && Number.isFinite(view[0]) && Number.isFinite(view[W.r - 1]);
            if (ok) for (let i = 0; i < W.r; i++) yOut[i] = view[i];
            uRead.unmap();
            return ok;
          }
          const res = view.slice();
          uRead.unmap();
          return res;
        },
        /* 複数行列積 (Q/K/V, Gate/Up, DeltaNet QKV+Gate) を 1 回の ComputePass + submit + mapAsync へ融合 (完全ゼロアロケーション) */
        mvBatchAsync: async (mats, x, yOuts) => {
          if (!Array.isArray(mats) || !mats.length) return [];
          const ents = [];
          let totalRows = 0;
          for (let i = 0; i < mats.length; i++) {
            const ent = getCachedWeight(mats[i]);
            if (!ent) return null;
            ents.push(ent);
            totalRows += mats[i].r;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, totalRows * 4);
          for (let i = 0; i < mats.length; i++) ensureBatchY(i, mats[i].r * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          for (let i = 0; i < mats.length; i++) {
            const W = mats[i], pb = _pipeAndBg(ents[i], batchYs[i], i);
            _dispMat(pass, pb, W.r);
          }
          pass.end();
          let byteOff = 0;
          for (let i = 0; i < mats.length; i++) {
            const rBytes = mats[i].r * 4;
            enc.copyBufferToBuffer(batchYs[i], 0, uRead, byteOff, rBytes);
            byteOff += rBytes;
          }
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, totalRows * 4);
          const all = new Float32Array(uRead.getMappedRange(0, totalRows * 4));
          if (yOuts) {
            let off = 0, ok = true;
            for (let m = 0; m < mats.length; m++) {
              const r = mats[m].r;
              if (!Number.isFinite(all[off]) || !Number.isFinite(all[off + r - 1])) { ok = false; break; }
              off += r;
            }
            if (ok) {
              off = 0;
              for (let m = 0; m < mats.length; m++) {
                const r = mats[m].r, dst = yOuts[m];
                for (let i = 0; i < r; i++) dst[i] = all[off + i];
                off += r;
              }
            }
            uRead.unmap();
            return ok;
          }
          const copy = all.slice();
          uRead.unmap();
          const outs = [];
          let off = 0;
          for (let i = 0; i < mats.length; i++) {
            outs.push(copy.subarray(off, off + mats[i].r));
            off += mats[i].r;
          }
          return outs;
        },
        /* FFN 全体 (Gate + Up -> SwiGLU/GeGLU -> Down) を 1 回の submit + mapAsync へ完全融合 (BindGroup キャッシュ + ゼロアロケーション) */
        ffnFusedAsync: async (Wg, Wu, Wd, x, isGelu, yOut) => {
          const eg = getCachedWeight(Wg), eu = getCachedWeight(Wu), ed = getCachedWeight(Wd);
          if (!eg || !eu || !ed) return null;
          const xArr = _toF32(x), ff = Wg.r, outD = Wd.r;
          ensureIO(Math.max(xArr.byteLength, ff * 4), Math.max(outD * 4, ff * 4));
          ensureBatchY(0, ff * 4);
          ensureBatchY(1, ff * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          actCfgArr[0] = ff; actCfgArr[1] = isGelu ? 1 : 0;
          device.queue.writeBuffer(uActCfg, 0, actCfgArr);
          if (!actBgCached || actBgGen !== ioGen) {
            actBgCached = device.createBindGroup({ layout: pipeActMul.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uActCfg } },
              { binding: 1, resource: { buffer: batchYs[0] } },
              { binding: 2, resource: { buffer: batchYs[1] } },
              { binding: 3, resource: { buffer: uX } }
            ] });
            actBgGen = ioGen;
          }
          const enc = device.createCommandEncoder();
          /* Pass 1..3: Gate + Up -> SwiGLU/GeGLU -> Down を単一 ComputePass へ融合 */
          const p1 = enc.beginComputePass();
          const pbg = _pipeAndBg(eg, batchYs[0], 0), pbu = _pipeAndBg(eu, batchYs[1], 1), pbd = _pipeAndBg(ed, uY, -1);
          _dispMat(p1, pbg, ff);
          _dispMat(p1, pbu, ff);
          p1.setPipeline(pipeActMul); p1.setBindGroup(0, actBgCached); p1.dispatchWorkgroups(Math.ceil(ff / 64));
          _dispMat(p1, pbd, outD);
          p1.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
          device.queue.submit([enc.finish()]);
          await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
          const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
          if (yOut) {
            const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
            if (ok) for (let i = 0; i < outD; i++) yOut[i] = view[i];
            uRead.unmap();
            return ok;
          }
          const res = view.slice();
          uRead.unmap();
          return res;
        },
        /* Hyper-Connections Pre-Mix (downInject -> SiLU(1/hc) -> up -> sigmoid-mean) ゼロアロケーション単一 submit */
        hcMixFusedAsync: async (Wdown, Wup, xnArr, hc, D, loLen, outMixed, outInject) => {
          const ed = getCachedWeight(Wdown), eu = getCachedWeight(Wup);
          if (!ed || !eu) return false;
          const xArr = _toF32(xnArr), hcDim = hc * D, dRows = Wdown.r;
          ensureIO(xArr.byteLength, (D + hc) * 4);
          ensureBatchY(0, dRows * 4);
          ensureBatchY(1, loLen * 4);
          ensureBatchY(2, hcDim * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          u32Pair[0] = loLen; u32Pair[1] = _f32Bits(1 / hc);
          device.queue.writeBuffer(uHcSs, 0, u32Pair);
          u32Pair[0] = D; u32Pair[1] = hc;
          device.queue.writeBuffer(uHcHm, 0, u32Pair);
          if (!hcSsBg || hcBgGen !== ioGen) {
            hcSsBg = device.createBindGroup({ layout: pipeSiluScale.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uHcSs } },
              { binding: 1, resource: { buffer: batchYs[0] } },
              { binding: 2, resource: { buffer: batchYs[1] } }
            ] });
            hcHmBg = device.createBindGroup({ layout: pipeHcGateMean.getBindGroupLayout(0), entries: [
              { binding: 0, resource: { buffer: uHcHm } },
              { binding: 1, resource: { buffer: uX } },
              { binding: 2, resource: { buffer: batchYs[2] } },
              { binding: 3, resource: { buffer: uY } }
            ] });
            hcBgGen = ioGen;
          }
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          _dispMat(pass, _pipeAndBg(ed, batchYs[0], 0), dRows);
          pass.setPipeline(pipeSiluScale); pass.setBindGroup(0, hcSsBg); pass.dispatchWorkgroups(Math.ceil(loLen / 64));
          if (!eu._bgHcUp || eu._bgHcUpGen !== ioGen) { eu._bgHcUp = _mkMatBg(eu, batchYs[1], batchYs[2]); eu._bgHcUpGen = ioGen; }
          _dispMat(pass, eu._bgHcUp, hcDim);
          pass.setPipeline(pipeHcGateMean); pass.setBindGroup(0, hcHmBg); pass.dispatchWorkgroups(Math.ceil(D / 64));
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, D * 4);
          if (outInject && dRows >= loLen + hc) enc.copyBufferToBuffer(batchYs[0], loLen * 4, uRead, D * 4, hc * 4);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          const readLen = (outInject && dRows >= loLen + hc) ? (D + hc) * 4 : D * 4;
          await uRead.mapAsync(GPUMapMode.READ, 0, readLen);
          const view = new Float32Array(uRead.getMappedRange(0, readLen));
          const ok = view.length >= D && Number.isFinite(view[0]) && Number.isFinite(view[D - 1]);
          if (ok) {
            for (let i = 0; i < D; i++) outMixed[i] = view[i];
            if (outInject && dRows >= loLen + hc) { const invHc = 1 / hc; for (let s = 0; s < hc; s++) outInject[s] = view[D + s] * invHc; }
          }
          uRead.unmap();
          return ok;
        },
        /* MoE 全活性 Expert + Shared Expert ゼロアロケーション単一 submit + 単一 ComputePass (GPUバッファ新規確保 0) */
        moeBatchFusedAsync: async (items, x, yOut, count) => {
          const nItems = count !== undefined ? count : (items ? items.length : 0);
          if (!items || !nItems) return false;
          const outD = items[0].d.r;
          let maxFf = 0;
          for (let k = 0; k < nItems; k++) {
            const it = items[k];
            const eg = getCachedWeight(it.g), eu = getCachedWeight(it.u), ed = getCachedWeight(it.d);
            if (!eg || !eu || !ed) return false;
            if (it.g.r > maxFf) maxFf = it.g.r;
            it._eg = eg; it._eu = eu; it._ed = ed;
          }
          const xArr = _toF32(x);
          ensureIO(xArr.byteLength, outD * 4);
          ensureBatchY(0, maxFf * 4);
          ensureBatchY(1, maxFf * 4);
          ensureBatchY(2, maxFf * 4);
          ensureBatchY(3, outD * 4);
          device.queue.writeBuffer(uX, 0, xArr.buffer, xArr.byteOffset, xArr.byteLength);
          for (let k = 0; k < nItems; k++) {
            _ensureMoeSlot(k);
            u32Pair[0] = items[k].g.r; u32Pair[1] = 0;
            device.queue.writeBuffer(uMoeActPool[k], 0, u32Pair);
            u32Pair[0] = outD; u32Pair[1] = _f32Bits(items[k].w);
            device.queue.writeBuffer(uMoeAccPool[k], 0, u32Pair);
          }
          const enc = device.createCommandEncoder();
          enc.clearBuffer(uY, 0, outD * 4);
          const pass = enc.beginComputePass();
          for (let k = 0; k < nItems; k++) {
            const it = items[k], ff = it.g.r;
            _dispMat(pass, _pipeAndBg(it._eg, batchYs[0], 0), ff);
            _dispMat(pass, _pipeAndBg(it._eu, batchYs[1], 1), ff);
            pass.setPipeline(pipeActMul); pass.setBindGroup(0, moeActBgs[k]); pass.dispatchWorkgroups(Math.ceil(ff / 64));
            if (!it._ed._bgMoeDown || it._ed._bgMoeDownGen !== ioGen) { it._ed._bgMoeDown = _mkMatBg(it._ed, batchYs[2], batchYs[3]); it._ed._bgMoeDownGen = ioGen; }
            _dispMat(pass, it._ed._bgMoeDown, outD);
            pass.setPipeline(pipeAccum); pass.setBindGroup(0, moeAccBgs[k]); pass.dispatchWorkgroups(Math.ceil(outD / 64));
          }
          pass.end();
          enc.copyBufferToBuffer(uY, 0, uRead, 0, outD * 4);
          device.queue.submit([enc.finish()]);
          gpuStats.submits++; gpuStats.syncReadbacks++;
          await uRead.mapAsync(GPUMapMode.READ, 0, outD * 4);
          const view = new Float32Array(uRead.getMappedRange(0, outD * 4));
          const ok = view.length >= outD && Number.isFinite(view[0]) && Number.isFinite(view[outD - 1]);
          if (ok && yOut) for (let i = 0; i < outD; i++) yOut[i] += view[i];
          uRead.unmap();
          return ok;
        },
        mvAsync: async (w, x, r, c) => {
          const xArr = x instanceof Float32Array ? x : Float32Array.from(x);
          ensureIO(xArr.byteLength, r * 4);
          const uDim = device.createBuffer({ size: 8, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const uW = device.createBuffer({ size: w.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(uDim, 0, new Uint32Array([r, c]));
          device.queue.writeBuffer(uW, 0, w);
          try {
            return await dispatch(pipeF32, [
              { binding: 0, resource: { buffer: uDim } },
              { binding: 1, resource: { buffer: uW } },
              { binding: 2, resource: { buffer: uX } },
              { binding: 3, resource: { buffer: uY } }
            ], r, xArr);
          } finally {
            uDim.destroy(); uW.destroy();
          }
        },
        preuploadWeight: (W) => !!getCachedWeight(W),
        initResident: initResident,
        stepResidentAsync: stepResidentAsync,
        prefillResidentAsync: prefillResidentAsync,
        deltaNetStepGpuAsync: deltaNetStepGpuAsync,
        stats: () => Object.assign({ liveBuffers: liveBufs.size }, gpuStats),
        resetStats: () => { gpuStats.submits = 0; gpuStats.prefillSubmits = 0; gpuStats.decodeSubmits = 0; gpuStats.batch4Steps = 0; gpuStats.syncReadbacks = 0; },
        releaseWeight: releaseWeight,
        clearCache: clearCache,
        destroy: () => { clearCache(); try { uPtq1Lut.destroy(); } catch (e) {} try { uIq4nlLut.destroy(); } catch (e) {} try { uIqGrids.destroy(); } catch (e) {} try { uActCfg.destroy(); } catch (e) {} try { uHcSs.destroy(); } catch (e) {} try { uHcHm.destroy(); } catch (e) {} for (let i = 0; i < uMoeActPool.length; i++) { try { uMoeActPool[i].destroy(); } catch (e) {} try { uMoeAccPool[i].destroy(); } catch (e) {} } try { device.destroy(); } catch (e) { /* 無視 */ } }
      };
    } catch (e) { return null; }
  };

  /* ---- OpenAI 互換チャットエンジン(ストリーミング + KV プレフィックス再利用 + WebGPU/CPU 自動切替)---- */
  const formatChat = (M, messages, customFmt) => {
    if (typeof customFmt === 'function') return customFmt(messages, M.tok);
    const sp = M.tok.sp || {}, ids = [];
    if (sp.ROLE_START !== undefined && sp.ROLE_END !== undefined) {
      /* IBM Granite 3 / 4.0 / 4.2 / 5.0 テンプレート */
      const eot = sp.EOT !== undefined ? sp.EOT : sp.EOS;
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.ROLE_START, ...M.tok.encode(role), sp.ROLE_END, ...M.tok.encode(text), eot, ...M.tok.encode('\n'));
      }
      ids.push(sp.ROLE_START, ...M.tok.encode('assistant'), sp.ROLE_END);
      return ids;
    }
    if (sp.HDR_START !== undefined && sp.HDR_END !== undefined && sp.EOT_ID !== undefined) {
      /* Llama 3 / 4 テンプレート */
      if (sp.BOT !== undefined) ids.push(sp.BOT);
      else if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.HDR_START, ...M.tok.encode(role), sp.HDR_END, ...M.tok.encode('\n\n' + text), sp.EOT_ID);
      }
      ids.push(sp.HDR_START, ...M.tok.encode('assistant'), sp.HDR_END, ...M.tok.encode('\n\n'));
      return ids;
    }
    if (sp.G_TURN_START !== undefined && sp.G_TURN_END !== undefined) {
      /* Gemma 2 / 3 テンプレート */
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role === 'assistant' ? 'model' : (msg.role || 'user'), text = String(msg.content || '');
        ids.push(sp.G_TURN_START, ...M.tok.encode(role + '\n' + text), sp.G_TURN_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.G_TURN_START, ...M.tok.encode('model\n'));
      return ids;
    }
    if (sp.IM_START !== undefined && sp.IM_END !== undefined) {
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
        ids.push(sp.IM_START, ...M.tok.encode(role + '\n' + text), sp.IM_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.IM_START, ...M.tok.encode('assistant\n'));
      return ids;
    }
    if (sp.TURN_START !== undefined && sp.TURN_END !== undefined) {
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {}, role = msg.role === 'assistant' ? 'model' : (msg.role || 'user'), text = String(msg.content || '');
        ids.push(sp.TURN_START, ...M.tok.encode(role + '\n' + text), sp.TURN_END, ...M.tok.encode('\n'));
      }
      ids.push(sp.TURN_START, ...M.tok.encode('model\n'));
      if (sp.CH_START !== undefined && sp.CH_END !== undefined) ids.push(sp.CH_START, ...M.tok.encode('thought\n'), sp.CH_END);
      return ids;
    }
    if (M.ctx <= 256 && sp.U !== undefined && sp.A !== undefined) {
      let lastUser = '', sysParts = [];
      for (let i = 0; i < messages.length; i++) {
        const msg = messages[i] || {};
        if (msg.role === 'system' && msg.content) sysParts.push(String(msg.content));
        else if (msg.role === 'user') lastUser = String(msg.content || '');
      }
      if (sp.BOS !== undefined) ids.push(sp.BOS);
      if (sysParts.length) {
        const sysTxt = sysParts.join('\n');
        if (sp.CTX !== undefined && sp.ECTX !== undefined) ids.push(sp.CTX, ...M.tok.encode(sysTxt), sp.ECTX);
        else ids.push(...M.tok.encode(sysTxt + '\n'));
      }
      ids.push(sp.U, ...M.tok.encode(lastUser), sp.A);
      return ids;
    }
    if (sp.BOS !== undefined) ids.push(sp.BOS);
    for (let i = 0; i < messages.length; i++) {
      const msg = messages[i] || {}, role = msg.role || 'user', text = String(msg.content || '');
      if (role === 'system') {
        if (sp.CTX !== undefined && sp.ECTX !== undefined) { ids.push(sp.CTX, ...M.tok.encode(text), sp.ECTX); }
        else ids.push(...M.tok.encode(text + '\n'));
      } else if (role === 'assistant') {
        if (sp.A !== undefined) ids.push(sp.A);
        ids.push(...M.tok.encode(text));
        if (sp.EOS !== undefined) ids.push(sp.EOS);
      } else {
        if (sp.U !== undefined) ids.push(sp.U);
        ids.push(...M.tok.encode(text));
      }
    }
    if (sp.A !== undefined) ids.push(sp.A);
    if (!ids.length) ids.push(sp.BOS !== undefined ? sp.BOS : 1);
    return ids;
  };
  const _isGpuMat = (W) => W && (W.k === 'f' || W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'q2k' || W.k === 'q3k' || W.k === 'q4k' || W.k === 'q5k' || W.k === 'q6k' || W.k === 'ptq1' || W.k === 'iq4nl' || W.k === 'iq4xs' || W.k === 'iq2xxs' || W.k === 'iq2xs' || W.k === 'iq2s' || W.k === 'iq3xxs' || W.k === 'iq3s' || W.k === 'tq1' || W.k === 'tq2' || W.k === 't158' || W.k === 'q2g64' || W.k === 'mxfp4') && (W._gpuOnly || W.r * W.c >= 32768);
  const mvMaybeGpu = async (W, x, y, gpu) => {
    if (gpu && _isGpuMat(W)) {
      try {
        const xIn = W.hdmd ? _prepHdmd(W, x) : x;
        if (typeof gpu.mvMatAsync === 'function') {
          const ok = await gpu.mvMatAsync(W, xIn, y);
          if (ok === true) return;
          if (ok && ok.length >= W.r && Number.isFinite(ok[0]) && Number.isFinite(ok[W.r - 1])) {
            for (let i = 0; i < W.r; i++) y[i] = ok[i];
            return;
          }
        } else if (W.k === 'f') {
          const res = await gpu.mvAsync(W.w, xIn instanceof Float32Array ? xIn : Float32Array.from(xIn), W.r, W.c);
          if (res && res.length >= W.r && Number.isFinite(res[0]) && Number.isFinite(res[W.r - 1])) {
            for (let i = 0; i < W.r; i++) y[i] = res[i];
            return;
          }
        }
      } catch (e) { /* CPU へ フォールバック */ }
    }
    mv(W, x, y);
  };
  const mvBatchMaybeGpu = async (mats, x, ys, gpu) => {
    const canBatch = gpu && typeof gpu.mvBatchAsync === 'function' && mats.every((W) => _isGpuMat(W)) && mats.every((W) => W.hdmd === mats[0].hdmd);
    if (canBatch) {
      try {
        const xIn = mats[0].hdmd ? _prepHdmd(mats[0], x) : x;
        const ok = await gpu.mvBatchAsync(mats, xIn, ys);
        if (ok === true) return;
        if (ok && ok.length === mats.length && ok.every((o, idx) => o && o.length >= mats[idx].r && Number.isFinite(o[0]))) {
          for (let m = 0; m < mats.length; m++) { const src = ok[m], dst = ys[m]; for (let i = 0; i < mats[m].r; i++) dst[i] = src[i]; }
          return;
        }
      } catch (e) { /* 個別実行へフォールバック */ }
    }
    for (let m = 0; m < mats.length; m++) await mvMaybeGpu(mats[m], x, ys[m], gpu);
  };
  const _releaseLayerGpu = (b, gpu) => {
    if (!b || !gpu || typeof gpu.releaseWeight !== 'function') return;
    const rel = gpu.releaseWeight;
    rel(b.q); rel(b.k); rel(b.v); rel(b.o); rel(b.attnGate); rel(b.g); rel(b.u); rel(b.d); rel(b.pleGate); rel(b.pleProj);
    if (b.deltanet) { rel(b.deltanet.qkv); rel(b.deltanet.outProj); rel(b.deltanet.gate); rel(b.deltanet.alpha); rel(b.deltanet.beta); }
    if (b.shortconv) { rel(b.shortconv.inProj); rel(b.shortconv.outProj); }
    if (b.mamba2) { rel(b.mamba2.inProj); rel(b.mamba2.outProj); }
    if (b.hcAttn) { rel(b.hcAttn.downInject); rel(b.hcAttn.down); rel(b.hcAttn.inject); rel(b.hcAttn.up); }
    if (b.hcFfn) { rel(b.hcFfn.downInject); rel(b.hcFfn.down); rel(b.hcFfn.inject); rel(b.hcFfn.up); }
    if (b.q4Ple) { rel(b.q4Ple.key); rel(b.q4Ple.val); }
    if (b.deltanet) { rel(b.deltanet.qkv); rel(b.deltanet.qkvz); rel(b.deltanet.outProj); rel(b.deltanet.gate); rel(b.deltanet.alpha); rel(b.deltanet.beta); rel(b.deltanet.betaAlpha); }
    if (b.moe) {
      rel(b.moe.router);
      if (b.moe.experts) for (let e = 0; e < b.moe.experts.length; e++) { rel(b.moe.experts[e].g); rel(b.moe.experts[e].u); rel(b.moe.experts[e].d); }
      if (b.moe.lazyExps && b.moe.lazyExps.cache) {
        for (const ex of b.moe.lazyExps.cache.values()) { rel(ex.g); rel(ex.u); rel(ex.d); }
        b.moe.lazyExps.cache.clear();
      }
      if (b.moe.shared) { rel(b.moe.shared.g); rel(b.moe.shared.u); rel(b.moe.shared.d); }
    }
  };
  /* ---- 実マルチスレッド SharedArrayBuffer + WASM SIMD128 CPU Worker プール (Node worker_threads / Browser COOP+COEP Worker) ---- */
  const createWorkerPool = (opt) => {
    opt = opt || {};
    const hasSAB = typeof SharedArrayBuffer === 'function' && typeof Atomics === 'object';
    const hasIso = typeof crossOriginIsolated !== 'undefined' ? !!crossOriginIsolated : false;
    const isNode = typeof process !== 'undefined' && process.versions && process.versions.node && typeof require === 'function';
    const hwThreads = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : (isNode ? (require('os').cpus().length || 4) : 4);
    const configuredThreads = Math.max(1, Math.min(opt.threads || Math.min(4, hwThreads), 16));
    const minWork = opt.minWork || 131072;
    let alive = true, singleCalls = 0, parallelCalls = 0;
    const workers = [];
    let activeThreads = 1, modeStr = 'single', blobUrl = null;
    let ioSab = null, ioCap = 0;
    const sabWCache = new WeakMap();

    const workerCode = [
      'let ex=null, mem=null, e8Off=0, ioOff=1024, arenaBase=2*1024*1024+1024, arenaTop=arenaBase;',
      'const wMap=new Map();',
      'const ensure=(n)=>{ if(n<=mem.buffer.byteLength) return true; try{ mem.grow(Math.ceil((n-mem.buffer.byteLength)/65536)); return true; }catch(e){ return false; } };',
      'const onMsg=(m)=>{',
      '  if(m.cmd==="init"){',
      '    const inst=new WebAssembly.Instance(new WebAssembly.Module(m.wasm));',
      '    ex=inst.exports; mem=ex.m; ensure(arenaBase);',
      '    new Float32Array(mem.buffer,e8Off,256).set(m.e8m0);',
      '    post({cmd:"ready"}); return;',
      '  }',
      '  if(m.cmd==="mv"){',
      '    const {id,wid,k,r0,rc,c,xSab,ySab,wSab1,wSab2,b1Off,b1Len,b2Off,b2Len}=m;',
      '    let ent=wMap.get(wid);',
      '    if(!ent){',
      '      const p1=(arenaTop+15)&~15, p2=b2Len?((p1+b1Len+16+15)&~15):0, nt=b2Len?(p2+b2Len):(p1+b1Len+16);',
      '      if(nt>384*1024*1024 || !ensure(nt)){ arenaTop=arenaBase; wMap.clear(); }',
      '      const q1=(arenaTop+15)&~15, q2=b2Len?((q1+b1Len+16+15)&~15):0, nt2=b2Len?(q2+b2Len):(q1+b1Len+16);',
      '      ensure(nt2);',
      '      const u8=new Uint8Array(mem.buffer);',
      '      u8.set(new Uint8Array(wSab1,b1Off,b1Len),q1);',
      '      if(b2Len) u8.set(new Uint8Array(wSab2,b2Off,b2Len),q2);',
      '      arenaTop=nt2; ent={p1:q1,p2:q2}; wMap.set(wid,ent);',
      '    }',
      '    const xOff=ioOff, yOff=(ioOff+c*4+15)&~15;',
      '    new Float32Array(mem.buffer,xOff,c).set(new Float32Array(xSab,0,c));',
      '    if(k==="f") ex.f32(ent.p1,xOff,yOff,rc,c);',
      '    else if(k==="q"||k==="q8") ex.q8(ent.p1,ent.p2,xOff,yOff,rc,c);',
      '    else if(k==="q4") ex.q4(ent.p1,ent.p2,xOff,yOff,rc,c);',
      '    else if(k==="mxfp4") ex.mxfp4(ent.p1,e8Off,xOff,yOff,rc,c);',
      '    new Float32Array(ySab,r0*4,rc).set(new Float32Array(mem.buffer,yOff,rc));',
      '    post({cmd:"done",id:id});',
      '  }',
      '};',
      'if(typeof self!=="undefined"&&typeof self.postMessage==="function"){ var post=(d)=>self.postMessage(d); self.onmessage=(e)=>onMsg(e.data); }',
      'else { const {parentPort}=require("node:worker_threads"); var post=(d)=>parentPort.postMessage(d); parentPort.on("message",onMsg); }'
    ].join('\n');

    let nextWid = 1, nextJobId = 1;
    const pending = new Map();
    const spawnWorkers = () => {
      if (!hasSAB || !_simd || !_simd.wasmBytes || configuredThreads < 2) return;
      try {
        if (isNode) {
          const { Worker: NodeWorker } = require('node:worker_threads');
          for (let i = 0; i < configuredThreads; i++) {
            const w = new NodeWorker(workerCode, { eval: true });
            w.unref && w.unref();
            w.on('message', (msg) => {
              if (msg && msg.cmd === 'done') {
                const fn = pending.get(msg.id);
                if (fn) { pending.delete(msg.id); fn(); }
              }
            });
            w.postMessage({ cmd: 'init', wasm: _simd.wasmBytes, e8m0: E8M0_HALF });
            workers.push(w);
          }
          activeThreads = workers.length;
          modeStr = 'sab-simd';
        } else if (hasIso && typeof Worker === 'function' && typeof Blob === 'function' && typeof URL === 'function') {
          blobUrl = URL.createObjectURL(new Blob([workerCode], { type: 'application/javascript' }));
          for (let i = 0; i < configuredThreads; i++) {
            const w = new Worker(blobUrl);
            w.onmessage = (e) => {
              const msg = e.data;
              if (msg && msg.cmd === 'done') {
                const fn = pending.get(msg.id);
                if (fn) { pending.delete(msg.id); fn(); }
              }
            };
            w.postMessage({ cmd: 'init', wasm: _simd.wasmBytes, e8m0: E8M0_HALF });
            workers.push(w);
          }
          activeThreads = workers.length;
          modeStr = 'sab-simd';
        }
      } catch (e) {
        for (const w of workers) { try { w.terminate(); } catch (_) {} }
        workers.length = 0;
        activeThreads = 1;
        modeStr = 'single';
      }
    };
    spawnWorkers();

    const getSabWeight = (W) => {
      let ent = sabWCache.get(W);
      if (ent) return ent;
      const wid = nextWid++;
      if (W.k === 'f') {
        const s1 = new SharedArrayBuffer(W.w.byteLength);
        new Uint8Array(s1).set(new Uint8Array(W.w.buffer, W.w.byteOffset, W.w.byteLength));
        ent = { wid: wid, s1: s1, s2: null, rB1: W.c * 4, rB2: 0 };
      } else if (W.k === 'q' || W.k === 'q8' || W.k === 'q4') {
        const s1 = new SharedArrayBuffer(W.q.byteLength), s2 = new SharedArrayBuffer(W.s.byteLength);
        new Uint8Array(s1).set(new Uint8Array(W.q.buffer, W.q.byteOffset, W.q.byteLength));
        new Uint8Array(s2).set(new Uint8Array(W.s.buffer, W.s.byteOffset, W.s.byteLength));
        ent = { wid: wid, s1: s1, s2: s2, rB1: W.k === 'q4' ? (W.c >> 1) : W.c, rB2: (W.c >> 5) * 4 };
      } else if (W.k === 'mxfp4') {
        const s1 = new SharedArrayBuffer(W.raw.byteLength);
        new Uint8Array(s1).set(W.raw);
        ent = { wid: wid, s1: s1, s2: null, rB1: (W.c >> 5) * 17, rB2: 0 };
      } else return null;
      sabWCache.set(W, ent);
      return ent;
    };

    const mvParallel = async (W, x, y) => {
      if (!alive) throw new Error('NanoJSLLM: worker pool destroyed');
      const canPar = workers.length > 1 && W && !W.hdmd && (W.r * W.c >= minWork) && W.r >= workers.length * 4
        && (W.k === 'f' ? (W.c & 3) === 0 : ((W.k === 'q' || W.k === 'q8' || W.k === 'q4' || W.k === 'mxfp4') && (W.c & 31) === 0));
      if (!canPar) {
        singleCalls++;
        mv(W, x, y);
        return y;
      }
      const ent = getSabWeight(W);
      if (!ent) { singleCalls++; mv(W, x, y); return y; }
      const needIO = Math.max(W.c, W.r) * 4;
      if (!ioSab || needIO > ioCap) {
        ioCap = Math.max(needIO, ioCap * 2, 16384);
        ioSab = { x: new SharedArrayBuffer(ioCap), y: new SharedArrayBuffer(ioCap) };
      }
      const xF = new Float32Array(ioSab.x, 0, W.c);
      for (let i = 0; i < W.c; i++) xF[i] = x[i];
      parallelCalls++;
      const nW = workers.length, per = Math.ceil(W.r / nW);
      const jobs = [];
      for (let t = 0; t < nW; t++) {
        const r0 = t * per, rc = Math.min(per, W.r - r0);
        if (rc <= 0) break;
        const jid = nextJobId++;
        const p = new Promise((resolve) => pending.set(jid, resolve));
        workers[t].postMessage({
          cmd: 'mv', id: jid, wid: ent.wid * 32 + t, k: W.k, r0: r0, rc: rc, c: W.c,
          xSab: ioSab.x, ySab: ioSab.y, wSab1: ent.s1, wSab2: ent.s2,
          b1Off: r0 * ent.rB1, b1Len: rc * ent.rB1, b2Off: r0 * ent.rB2, b2Len: rc * ent.rB2
        });
        jobs.push(p);
      }
      await Promise.all(jobs);
      const yF = new Float32Array(ioSab.y, 0, W.r);
      for (let i = 0; i < W.r; i++) y[i] = yF[i];
      return y;
    };
    return {
      mode: () => modeStr,
      threads: () => activeThreads,
      activeThreads: () => activeThreads,
      configuredThreads: () => configuredThreads,
      sharedArrayBuffer: hasSAB,
      crossOriginIsolated: hasIso,
      stats: () => ({ mode: modeStr, configuredThreads: configuredThreads, activeThreads: activeThreads, minWork: minWork, singleCalls: singleCalls, parallelCalls: parallelCalls }),
      mv: (W, x, y) => { singleCalls++; mv(W, x, y); return y; },
      mvAsync: mvParallel,
      destroy: () => {
        alive = false;
        for (const w of workers) { try { w.terminate(); } catch (e) {} }
        workers.length = 0;
        if (blobUrl) { try { URL.revokeObjectURL(blobUrl); } catch (e) {} blobUrl = null; }
      }
    };
  };
  /* ---- ゼロ遅延ブラウザ Yield (MessageChannel FIFO キューで複数同時呼出も安全 & setTimeout(0) 4ms クランプ回避) ---- */
  let _mcYield = null;
  const _mcQueue = [];
  const _fastYield = () => {
    if (typeof MessageChannel !== 'undefined') {
      if (!_mcYield) {
        _mcYield = new MessageChannel();
        _mcYield.port1.onmessage = () => { const fn = _mcQueue.shift(); if (fn) fn(); };
      }
      return new Promise((resolve) => { _mcQueue.push(resolve); _mcYield.port2.postMessage(0); });
    }
    return new Promise((resolve) => setTimeout(resolve, 0));
  };
  /* ---- ブラウザ UI フリーズ防止: 巨大行列積 (output.weight 248k 行等) をゼロコピー行スライスでチャンク実行＋24ms Yield ---- */
  const _mvYield = async (W, x, y, gpu, isAborted) => {
    if (gpu) { await mvMaybeGpu(W, x, y, gpu); return true; }
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    const ops = W.r * W.c;
    if (!isBrowser || ops < 16000000) {
      mv(W, x, y);
      return true;
    }
    const xIn = W.hdmd ? _prepHdmd(W, x) : x;
    const c = W.c, chunkRows = Math.max(256, Math.min(4096, Math.floor(16000000 / Math.max(1, c)) & ~3));
    if (chunkRows >= W.r) { mv(W, x, y); return true; }
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    if (W.k === 'ptq1' || W.k === 'q4' || W.k === 'q' || W.k === 'q8' || W.k === 'q4k' || W.k === 'q6k' || W.k === 'q2g64' || W.k === 'mxfp4' || W.k === 'f') {
      const nb32 = c >> 5, nb64 = c >> 6, nb128 = c >> 7, nb256 = c >> 8;
      for (let r0 = 0; r0 < W.r; r0 += chunkRows) {
        if (isAborted && isAborted()) return false;
        const rc = Math.min(chunkRows, W.r - r0);
        const ySub = y.subarray(r0, r0 + rc);
        if (W.k === 'ptq1') _mvPTQ1(W.raw.subarray(r0 * nb128 * 28, (r0 + rc) * nb128 * 28), rc, c, xIn, ySub);
        else if (W.k === 'mxfp4') _mvMXFP4(W.raw.subarray(r0 * nb32 * 17, (r0 + rc) * nb32 * 17), rc, c, xIn, ySub);
        else if (W.k === 'q4') _mvQ4(W.q.subarray(r0 * (c >> 1), (r0 + rc) * (c >> 1)), W.s.subarray(r0 * nb32, (r0 + rc) * nb32), rc, c, xIn, ySub);
        else if (W.k === 'q' || W.k === 'q8') _mvQ8(W.q.subarray(r0 * c, (r0 + rc) * c), W.s.subarray(r0 * nb32, (r0 + rc) * nb32), rc, c, xIn, ySub);
        else if (W.k === 'q4k') _mvQ4K(W.raw.subarray(r0 * nb256 * 144, (r0 + rc) * nb256 * 144), rc, c, xIn, ySub);
        else if (W.k === 'q6k') _mvQ6K(W.raw.subarray(r0 * nb256 * 210, (r0 + rc) * nb256 * 210), rc, c, xIn, ySub);
        else if (W.k === 'q2g64') _mvQ2G64(W.raw.subarray(r0 * nb64 * 18, (r0 + rc) * nb64 * 18), rc, c, xIn, ySub);
        else _mvF32(W.w.subarray(r0 * c, (r0 + rc) * c), rc, c, xIn, ySub);
        const now = typeof performance !== 'undefined' ? performance.now() : 0;
        if (!lastYield || now - lastYield >= 24) {
          await _fastYield();
          lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
        }
      }
      return true;
    }
    mv(W, x, y);
    return true;
  };
  const deltaNetStepAsync = async (S, l, dn, M, h, out, gpu, isAborted) => {
    if (gpu && typeof gpu.deltaNetStepGpuAsync === 'function' && (await gpu.deltaNetStepGpuAsync(S, l, dn, M.eps, h, out))) return true;
    const st = S.rec[l], qkv = st.qkv, qkvC = st.qkvC, hist = st.convHist, H = st.hState, y = st.y;
    const nH = dn.nHeads, nKH = dn.nKHeads || nH, dk = dn.dk, dv = dn.dv, dConv = dn.dConv, km1 = dConv - 1, qkvDim = dn.qkvDim || dn.qkv.r;
    const hasGate = !!((dn.gate || dn.qkvz) && st.gBuf);
    if (dn.qkvz && st.qkvz) {
      if (!(await _mvYield(dn.qkvz, h, st.qkvz, gpu, isAborted))) return false;
      for (let i = 0; i < qkvDim; i++) qkv[i] = st.qkvz[i];
      for (let i = 0; i < st.gBuf.length; i++) st.gBuf[i] = st.qkvz[qkvDim + i];
    } else if (gpu && hasGate) {
      await mvBatchMaybeGpu([dn.qkv, dn.gate], h, [qkv, st.gBuf], gpu);
    } else {
      if (!(await _mvYield(dn.qkv, h, qkv, gpu, isAborted))) return false;
      if (hasGate && !(await _mvYield(dn.gate, h, st.gBuf, gpu, isAborted))) return false;
    }
    if (dn.conv) {
      for (let c = 0; c < qkvDim; c++) {
        const cur = qkv[c];
        let acc = cur * dn.conv[c * dConv + km1];
        for (let k = 0; k < km1; k++) acc += hist[k * qkvDim + c] * dn.conv[c * dConv + k];
        if (km1 > 0) {
          for (let k = 0; k < km1 - 1; k++) hist[k * qkvDim + c] = hist[(k + 1) * qkvDim + c];
          hist[(km1 - 1) * qkvDim + c] = cur;
        }
        qkvC[c] = acc / (1 + Math.exp(-acc));
      }
    } else {
      for (let c = 0; c < qkvDim; c++) qkvC[c] = qkv[c] / (1 + Math.exp(-qkv[c]));
    }
    if (dn.betaAlpha && st.ba) {
      if (!(await _mvYield(dn.betaAlpha, h, st.ba, gpu, isAborted))) return false;
      for (let i = 0; i < nH; i++) { st.beta[i] = st.ba[i]; st.alpha[i] = st.ba[nH + i]; }
    } else {
      if (dn.alpha) mv(dn.alpha, h, st.alpha); else st.alpha.fill(0);
      if (dn.beta) mv(dn.beta, h, st.beta); else st.beta.fill(0);
    }
    const qDim = nKH * dk, kOff = qDim, vOff = 2 * qDim, qScale = 1 / Math.sqrt(dk);
    if (!st.qN || st.qN.length < dk) { st.qN = new Float64Array(dk); st.kN = new Float64Array(dk); }
    const qN = st.qN, kN = st.kN, dk4 = dk - 3;
    for (let hh = 0; hh < nH; hh++) {
      const kh = hh % nKH;
      const qb = kh * dk, kb = kOff + kh * dk, vb = vOff + hh * dv, yb = hh * dv, sb = hh * dv * dk;
      let qn = 0, kn = 0, ni = 0;
      for (; ni < dk4; ni += 4) {
        const q0 = qkvC[qb + ni], q1 = qkvC[qb + ni + 1], q2 = qkvC[qb + ni + 2], q3 = qkvC[qb + ni + 3];
        const k0 = qkvC[kb + ni], k1 = qkvC[kb + ni + 1], k2 = qkvC[kb + ni + 2], k3 = qkvC[kb + ni + 3];
        qn += q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
        kn += k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
      }
      for (; ni < dk; ni++) { const qv = qkvC[qb + ni], kv = qkvC[kb + ni]; qn += qv * qv; kn += kv * kv; }
      const iq = qScale / Math.sqrt(qn + M.eps), ik = 1 / Math.sqrt(kn + M.eps);
      for (ni = 0; ni < dk4; ni += 4) {
        qN[ni] = qkvC[qb + ni] * iq; qN[ni + 1] = qkvC[qb + ni + 1] * iq; qN[ni + 2] = qkvC[qb + ni + 2] * iq; qN[ni + 3] = qkvC[qb + ni + 3] * iq;
        kN[ni] = qkvC[kb + ni] * ik; kN[ni + 1] = qkvC[kb + ni + 1] * ik; kN[ni + 2] = qkvC[kb + ni + 2] * ik; kN[ni + 3] = qkvC[kb + ni + 3] * ik;
      }
      for (; ni < dk; ni++) { qN[ni] = qkvC[qb + ni] * iq; kN[ni] = qkvC[kb + ni] * ik; }
      const aRaw = st.alpha[hh] + (dn.dtBias ? dn.dtBias[hh] : 0);
      const spA = aRaw > 20 ? aRaw : Math.log1p(Math.exp(aRaw));
      const aVal = dn.ssmA[hh];
      const gDecay = aVal < 0 ? Math.exp(aVal * spA) : Math.exp(-Math.exp(aVal) * spA);
      const beta = 1 / (1 + Math.exp(-st.beta[hh]));
      for (let j = 0; j < dv; j++) {
        const hp = sb + j * dk;
        let pred = 0, i = 0;
        for (; i < dk4; i += 4) {
          const h0 = H[hp + i] * gDecay, h1 = H[hp + i + 1] * gDecay, h2 = H[hp + i + 2] * gDecay, h3 = H[hp + i + 3] * gDecay;
          H[hp + i] = h0; H[hp + i + 1] = h1; H[hp + i + 2] = h2; H[hp + i + 3] = h3;
          pred += h0 * kN[i] + h1 * kN[i + 1] + h2 * kN[i + 2] + h3 * kN[i + 3];
        }
        for (; i < dk; i++) { const hi = H[hp + i] * gDecay; H[hp + i] = hi; pred += hi * kN[i]; }
        const bErr = beta * (qkvC[vb + j] - pred);
        let oy = 0; i = 0;
        for (; i < dk4; i += 4) {
          const n0 = H[hp + i] + bErr * kN[i], n1 = H[hp + i + 1] + bErr * kN[i + 1], n2 = H[hp + i + 2] + bErr * kN[i + 2], n3 = H[hp + i + 3] + bErr * kN[i + 3];
          H[hp + i] = n0; H[hp + i + 1] = n1; H[hp + i + 2] = n2; H[hp + i + 3] = n3;
          oy += n0 * qN[i] + n1 * qN[i + 1] + n2 * qN[i + 2] + n3 * qN[i + 3];
        }
        for (; i < dk; i++) { const nv = H[hp + i] + bErr * kN[i]; H[hp + i] = nv; oy += nv * qN[i]; }
        y[yb + j] = oy;
      }
    }
    if (dn.norm) {
      if (dn.norm.length === dv) rmsHead(y, nH, dv, dn.norm, M.eps);
      else rms(y, dn.norm, M.eps, y);
    }
    if (hasGate) {
      if (dn.sigmoidGate) {
        for (let i = 0; i < y.length; i++) y[i] *= 1 / (1 + Math.exp(-st.gBuf[i]));
      } else {
        for (let i = 0; i < y.length; i++) { const gv = st.gBuf[i]; y[i] *= gv / (1 + Math.exp(-gv)); }
      }
    }
    if (!(await _mvYield(dn.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const shortConvStepAsync = async (S, l, sc, D, h, out, gpu, isAborted) => {
    const st = S.rec[l], K = sc.K, hist = st.hist, proj = st.proj, y = st.y, cw = sc.conv, tr = sc.transposed;
    if (!(await _mvYield(sc.inProj, h, proj, gpu, isAborted))) return false;
    const km1 = K - 1;
    for (let d = 0; d < D; d++) {
      const bVal = proj[d], cVal = proj[D + d], xVal = proj[2 * D + d], bx = bVal * xVal;
      let acc = bx * (tr ? cw[km1 * D + d] : cw[d * K + km1]);
      for (let k = 0; k < km1; k++) acc += hist[k * D + d] * (tr ? cw[k * D + d] : cw[d * K + k]);
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * D + d] = hist[(k + 1) * D + d];
        hist[(km1 - 1) * D + d] = bx;
      }
      y[d] = cVal * acc;
    }
    if (!(await _mvYield(sc.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const mamba2StepAsync = async (S, l, mb, M, h, out, gpu, isAborted) => {
    const st = S.rec[l], u = st.u, xbc = st.xbc, y = st.y, hist = st.convHist, H = st.hState;
    const dInner = mb.dInner, dState = mb.dState, nHeads = mb.nHeads, nGroups = mb.nGroups, pDim = mb.headDim, dConv = mb.dConv;
    const dConvDim = dInner + 2 * nGroups * dState, km1 = dConv - 1;
    if (!(await _mvYield(mb.inProj, h, u, gpu, isAborted))) return false;
    for (let c = 0; c < dConvDim; c++) {
      const cur = u[dInner + c];
      let acc = cur * mb.conv[c * dConv + km1] + (mb.convBias ? mb.convBias[c] : 0);
      for (let k = 0; k < km1; k++) acc += hist[k * dConvDim + c] * mb.conv[c * dConv + k];
      if (km1 > 0) {
        for (let k = 0; k < km1 - 1; k++) hist[k * dConvDim + c] = hist[(k + 1) * dConvDim + c];
        hist[(km1 - 1) * dConvDim + c] = cur;
      }
      xbc[c] = acc / (1 + Math.exp(-acc));
    }
    const dtOff = dInner + dConvDim, bOff = dInner, cOff = dInner + nGroups * dState;
    for (let hh = 0; hh < nHeads; hh++) {
      const dtRaw = u[dtOff + hh] + (mb.dtBias ? mb.dtBias[hh] : 0);
      const dt = dtRaw > 20 ? dtRaw : Math.log1p(Math.exp(dtRaw));
      const dA = Math.exp(dt * mb.ssmA[hh]), dSkip = mb.ssmD ? mb.ssmD[hh] : 0;
      const gIdx = ((hh * nGroups) / nHeads) | 0;
      const bBase = bOff + gIdx * dState, cBase = cOff + gIdx * dState, hBase = hh * pDim * dState, xBase = hh * pDim;
      for (let p = 0; p < pDim; p++) {
        const xv = xbc[xBase + p], dtx = dt * xv, hp = hBase + p * dState;
        let yp = dSkip * xv;
        for (let n = 0; n < dState; n++) { const nv = dA * H[hp + n] + dtx * xbc[bBase + n]; H[hp + n] = nv; yp += nv * xbc[cBase + n]; }
        const zv = u[xBase + p];
        y[xBase + p] = yp * (zv / (1 + Math.exp(-zv)));
      }
    }
    if (mb.norm) rms(y, mb.norm, M.eps, y);
    if (!(await _mvYield(mb.outProj, y, out, gpu, isAborted))) return false;
    return true;
  };
  const _loadLazyExpert = async (lz, e) => {
    const hit = lz.cache.get(e);
    if (hit) {
      lz.cache.delete(e);
      lz.cache.set(e, hit);
      return hit;
    }
    const [gRaw, uRaw, dRaw] = await Promise.all([
      lz.source.readSlice(lz.gT.off + e * lz.gExpBytes, lz.gExpBytes),
      lz.source.readSlice(lz.uT.off + e * lz.uExpBytes, lz.uExpBytes),
      lz.source.readSlice(lz.dT.off + e * lz.dExpBytes, lz.dExpBytes)
    ]);
    const mk = (t3, raw, expB) => {
      const subT = { name: t3.name + '.' + e, dtype: t3.dtype, shape: [t3.shape[1], t3.shape[2]], n: t3.shape[1] * t3.shape[2], off: 0, nbytes: expB, _u8: raw, run: true };
      const qm = qmatFrom({ ok: true, u8: raw, by: { [subT.name]: subT }, _ownedRaw: true }, subT, null);
      return lz.hm ? lz.hm.attach(qm, subT.name) : qm;
    };
    const ex = { g: mk(lz.gT, gRaw, lz.gExpBytes), u: mk(lz.uT, uRaw, lz.uExpBytes), d: mk(lz.dT, dRaw, lz.dExpBytes) };
    if (lz.lowMem && lz._gpu && typeof lz._gpu.preuploadWeight === 'function') {
      if (lz._gpu.preuploadWeight(ex.g)) { ex.g.raw = null; ex.g._gpuOnly = true; }
      if (lz._gpu.preuploadWeight(ex.u)) { ex.u.raw = null; ex.u._gpuOnly = true; }
      if (lz._gpu.preuploadWeight(ex.d)) { ex.d.raw = null; ex.d._gpuOnly = true; }
    }
    lz.cache.set(e, ex);
    if (lz.cache.size > (lz.maxCache || 48)) {
      const oldest = lz.cache.keys().next().value;
      const ev = lz.cache.get(oldest);
      lz.cache.delete(oldest);
      if (ev && lz._gpu && typeof lz._gpu.releaseWeight === 'function') {
        lz._gpu.releaseWeight(ev.g); lz._gpu.releaseWeight(ev.u); lz._gpu.releaseWeight(ev.d);
      }
    }
    return ex;
  };
  const _moeItemsPool = Array.from({ length: 24 }, () => ({ g: null, u: null, d: null, w: 0, _eg: null, _eu: null, _ed: null }));
  const _moeProms = [];
  const moeFFNAsync = async (S, moe, D, x, gpu, isAborted) => {
    if (moe.nExp > _moeLogits.length) _moeLogits = new Float64Array(moe.nExp);
    if (moe.topK > _moeIdx.length) { _moeIdx = new Int32Array(moe.topK); _moeWts = new Float64Array(moe.topK); }
    const rLogits = _moeLogits, topIdx = _moeIdx, wts = _moeWts, K = moe.topK;
    if (!(await _mvYield(moe.router, S.h, rLogits, gpu, isAborted))) return false;
    let filled = 0;
    for (let e = 0; e < moe.nExp; e++) {
      const v = rLogits[e];
      if (filled < K) { let j = filled++; while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; } topIdx[j] = e; }
      else if (v > rLogits[topIdx[K - 1]]) { let j = K - 1; while (j > 0 && rLogits[topIdx[j - 1]] < v) { topIdx[j] = topIdx[j - 1]; j--; } topIdx[j] = e; }
    }
    const mx = rLogits[topIdx[0]];
    let zSum = 0;
    for (let k = 0; k < filled; k++) { const w = Math.exp(rLogits[topIdx[k]] - mx); wts[k] = w; zSum += w; }
    const invZ = zSum > 0 ? 1 / zSum : 1, g = S.g, u = S.u;
    if (moe.lazyExps && gpu) moe.lazyExps._gpu = gpu;
    let activeExps = null;
    if (moe.lazyExps) {
      _moeProms.length = filled;
      for (let k = 0; k < filled; k++) _moeProms[k] = _loadLazyExpert(moe.lazyExps, topIdx[k]);
      activeExps = await Promise.all(_moeProms);
    }
    if (gpu && typeof gpu.moeBatchFusedAsync === 'function') {
      while (_moeItemsPool.length < filled + 1) _moeItemsPool.push({ g: null, u: null, d: null, w: 0, _eg: null, _eu: null, _ed: null });
      let nItems = 0, allGpu = true;
      for (let k = 0; k < filled; k++) {
        const ex = activeExps ? activeExps[k] : moe.experts[topIdx[k]];
        if (!_isGpuMat(ex.g) || !_isGpuMat(ex.u) || !_isGpuMat(ex.d) || ex.g.hdmd || ex.u.hdmd || ex.d.hdmd) { allGpu = false; break; }
        const it = _moeItemsPool[nItems++];
        it.g = ex.g; it.u = ex.u; it.d = ex.d; it.w = wts[k] * invZ;
      }
      if (allGpu && moe.shared) {
        const sh = moe.shared;
        if (_isGpuMat(sh.g) && _isGpuMat(sh.u) && _isGpuMat(sh.d) && !sh.g.hdmd && !sh.u.hdmd && !sh.d.hdmd) {
          let sg = 1;
          if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
          const it = _moeItemsPool[nItems++];
          it.g = sh.g; it.u = sh.u; it.d = sh.d; it.w = sg;
        } else allGpu = false;
      }
      if (allGpu && nItems > 0) {
        try {
          if (await gpu.moeBatchFusedAsync(_moeItemsPool, S.h, x, nItems)) return true;
        } catch (e) { /* 個別パスへフォールバック */ }
      }
    }
    for (let k = 0; k < filled; k++) {
      if (isAborted && isAborted()) return false;
      const ex = activeExps ? activeExps[k] : moe.experts[topIdx[k]], wk = wts[k] * invZ, eff = ex.g.r;
      if (gpu) await mvBatchMaybeGpu([ex.g, ex.u], S.h, [g, u], gpu);
      else { if (!(await _mvYield(ex.g, S.h, g, null, isAborted))) return false; if (!(await _mvYield(ex.u, S.h, u, null, isAborted))) return false; }
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      if (!(await _mvYield(ex.d, g, S.t, gpu, isAborted))) return false;
      for (let i = 0; i < D; i++) x[i] += wk * S.t[i];
    }
    if (moe.shared) {
      const sh = moe.shared, eff = sh.g.r;
      if (gpu) await mvBatchMaybeGpu([sh.g, sh.u], S.h, [g, u], gpu);
      else { if (!(await _mvYield(sh.g, S.h, g, null, isAborted))) return false; if (!(await _mvYield(sh.u, S.h, u, null, isAborted))) return false; }
      for (let i = 0; i < eff; i++) { const z = g[i]; g[i] = (z / (1 + Math.exp(-z))) * u[i]; }
      if (!(await _mvYield(sh.d, g, S.t, gpu, isAborted))) return false;
      let sg = 1;
      if (sh.gateW) { let dot = 0; for (let i = 0; i < D; i++) dot += sh.gateW[i] * S.h[i]; sg = 1 / (1 + Math.exp(-dot)); }
      for (let i = 0; i < D; i++) x[i] += sg * S.t[i];
    }
    return true;
  };
  /* ---- Qwen4 Hyper-Connections (HC) & N-gram Hashed PLE ヘルパ ---- */
  const _groupedRms = (x, w, hc, D, eps, out) => {
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      let ss = 0;
      for (let i = 0; i < D; i++) { const v = x[base + i]; ss += v * v; }
      const inv = 1 / Math.sqrt(ss / D + eps);
      for (let i = 0; i < D; i++) out[base + i] = x[base + i] * inv * w[base + i];
    }
  };
  const _hcMixAsync = async (S, hcCfg, resHc, hc, D, eps, outMixed, outInject, gpu, isAborted) => {
    const hcDim = hc * D, invHc = 1 / hc;
    _groupedRms(resHc, hcCfg.norm, hc, D, eps, S._hcXn);
    const loLen = S._hcLo.length;
    if (gpu && typeof gpu.hcMixFusedAsync === 'function' && (hcCfg.downInject || (hcCfg.down && !outInject)) && _isGpuMat(hcCfg.downInject || hcCfg.down) && _isGpuMat(hcCfg.up)) {
      try {
        if (await gpu.hcMixFusedAsync(hcCfg.downInject || hcCfg.down, hcCfg.up, S._hcXn, hc, D, loLen, outMixed, outInject)) return true;
      } catch (e) { /* 個別パスへフォールバック */ }
    }
    if (hcCfg.downInject) {
      if (!(await _mvYield(hcCfg.downInject, S._hcXn, S._hcLoInj, gpu, isAborted))) return false;
      for (let i = 0; i < loLen; i++) { const v = S._hcLoInj[i] * invHc; S._hcLo[i] = v / (1 + Math.exp(-v)); }
      if (outInject) for (let s = 0; s < hc; s++) outInject[s] = S._hcLoInj[loLen + s] * invHc;
    } else {
      if (!(await _mvYield(hcCfg.down, S._hcXn, S._hcLo, gpu, isAborted))) return false;
      for (let i = 0; i < loLen; i++) { const v = S._hcLo[i] * invHc; S._hcLo[i] = v / (1 + Math.exp(-v)); }
      if (outInject && hcCfg.inject) {
        if (!(await _mvYield(hcCfg.inject, S._hcXn, outInject, gpu, isAborted))) return false;
        for (let s = 0; s < hc; s++) outInject[s] *= invHc;
      }
    }
    if (!(await _mvYield(hcCfg.up, S._hcLo, S._hcGate, gpu, isAborted))) return false;
    outMixed.fill(0);
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      for (let i = 0; i < D; i++) outMixed[i] += S._hcXn[base + i] / (1 + Math.exp(-S._hcGate[base + i]));
    }
    for (let i = 0; i < D; i++) outMixed[i] *= invHc;
    return true;
  };
  const _hcCombine = (resHc, cur, inject, hc, D) => {
    for (let s = 0; s < hc; s++) {
      const ws = 2 / (1 + Math.exp(-inject[s])), base = s * D;
      for (let i = 0; i < D; i++) resHc[base + i] += cur[i] * ws;
    }
  };
  const _q4PleGatherAsync = async (S, M, tokId) => {
    const qp = M.q4Ple, nGram = qp.ngramSize, perGram = qp.headsPerNgram, eos = qp.eosTok;
    const prev = S.plePrevToks, nPrev = nGram - 1;
    const ctx = S._pleCtx || (S._pleCtx = new Int32Array(nGram));
    ctx[0] = tokId;
    let cut = false;
    for (let s = 1; s < nGram; s++) {
      const t = cut ? -1 : prev[nPrev - s];
      cut = cut || t < 0 || t === eos;
      ctx[s] = cut ? eos : t;
    }
    const rowIds = S._pleRows || (S._pleRows = new Int32Array(qp.nHeads));
    for (let n = 2; n <= nGram; n++) {
      let mixed = BigInt.asUintN(64, BigInt(ctx[0]) * qp.multipliers[0]);
      for (let j = 1; j < n; j++) {
        mixed = BigInt.asUintN(64, mixed ^ BigInt.asUintN(64, BigInt(ctx[j]) * qp.multipliers[j]));
      }
      const base = (n - 2) * perGram;
      for (let g = 0; g < perGram; g++) {
        const hi = base + g;
        rowIds[hi] = Number(mixed % qp.headVocabs[hi]) + qp.headOffsets[hi];
      }
    }
    for (let i = 0; i < nPrev - 1; i++) prev[i] = prev[i + 1];
    if (nPrev > 0) prev[nPrev - 1] = tokId;
    const hd = qp.headDim;
    let subs = S._pleSub;
    if (!subs) {
      subs = new Array(qp.nHeads);
      for (let hi = 0; hi < qp.nHeads; hi++) subs[hi] = S.pleEmb.subarray(hi * hd, (hi + 1) * hd);
      S._pleSub = subs;
    }
    if (M.pleReadRow) {
      const proms = S._pleProms || (S._pleProms = new Array(qp.nHeads));
      for (let hi = 0; hi < qp.nHeads; hi++) proms[hi] = M.pleReadRow(rowIds[hi], subs[hi]);
      await Promise.all(proms);
    } else if (M.pleE) {
      for (let hi = 0; hi < qp.nHeads; hi++) rowOf(M.pleE, rowIds[hi], subs[hi]);
    }
  };
  const _q4PleApplyAsync = async (S, b, M, gpu, isAborted) => {
    const qp = b.q4Ple, hc = M.hcCount, D = M.D, hcDim = hc * D, invSqrtD = 1 / Math.sqrt(D);
    if (!(await _mvYield(qp.key, S.pleEmb, S._pleKey, gpu, isAborted))) return false;
    if (!(await _mvYield(qp.val, S.pleEmb, S._pleVal, gpu, isAborted))) return false;
    _groupedRms(S._pleKey, qp.normKey, hc, D, M.eps, S._pleKey);
    _groupedRms(S.resHc, qp.normQuery, hc, D, M.eps, S._pleQ);
    for (let s = 0; s < hc; s++) {
      const base = s * D;
      let dot = 0;
      for (let i = 0; i < D; i++) dot += S._pleKey[base + i] * S._pleQ[base + i];
      dot *= invSqrtD;
      const mag = Math.sqrt(Math.max(Math.abs(dot), 1e-6));
      const sgn = dot > 0 ? 1 : (dot < 0 ? -1 : 0);
      const gate = 1 / (1 + Math.exp(-(sgn * mag)));
      for (let i = 0; i < D; i++) S._pleGated[base + i] = S._pleVal[i] * gate;
    }
    _groupedRms(S._pleGated, qp.normConv, hc, D, M.eps, S._pleNormed);
    const kern = qp.kern, dil = qp.dil, hist = (kern - 1) * dil, ch = S.pleConvHist, cw = qp.conv;
    for (let c = 0; c < hcDim; c++) {
      let acc = cw[c * kern + (kern - 1)] * S._pleNormed[c];
      for (let k = 0; k < kern - 1; k++) acc += cw[c * kern + k] * ch[k * dil * hcDim + c];
      const convOut = acc / (1 + Math.exp(-acc));
      S.resHc[c] += S._pleGated[c] + convOut;
    }
    if (hist > 1) ch.copyWithin(0, hcDim);
    if (hist > 0) ch.set(S._pleNormed, (hist - 1) * hcDim);
    return true;
  };
  const _runLayerAsync = async (S, M, l, b, pos, gpu, isAborted) => {
    const D = M.D, isGelu = M.act === 'gelu', resSc = M.residualScale || 1, st = S.steering, hasHc = !!(M.hcCount > 1 && b.hcAttn && b.hcFfn);
    if (b.rwkv) { rwkvStep(S, l, b, M, D, S.x, S.h); return true; }
    if (hasHc && b.q4Ple && S.pleEmb) {
      if (!(await _q4PleApplyAsync(S, b, M, gpu, isAborted))) return false;
    }
    if (hasHc) {
      if (!(await _hcMixAsync(S, b.hcAttn, S.resHc, M.hcCount, D, M.eps, S.h, S._hcInj, gpu, isAborted))) return false;
    } else if (b.n1b) _ln(S.x, b.n1, b.n1b, M.eps, S.h); else rms(S.x, b.n1, M.eps, S.h);
    if (b.shortconv) {
      if (!(await shortConvStepAsync(S, l, b.shortconv, D, S.h, S.t, gpu, isAborted))) return false;
    } else if (b.mamba2) {
      if (!(await mamba2StepAsync(S, l, b.mamba2, M, S.h, S.t, gpu, isAborted))) return false;
    } else if (b.deltanet) {
      if (!(await deltaNetStepAsync(S, l, b.deltanet, M, S.h, S.t, gpu, isAborted))) return false;
    } else {
      const lhd = b.hd || M.hd, lHkv = b.H_kv || M.H_kv || M.H, lqD = b.qDim || D, lkvD = b.kvDim || M.kvDim || D, lgqa = (M.H / lHkv) | 0;
      const rCos = (b.swa && M.cosSwa) ? M.cosSwa : M.cos, rSin = (b.swa && M.sinSwa) ? M.sinSwa : M.sin;
      if (b.qkv) {
        const qb = S._qkv || (S._qkv = new Float64Array(b.qkv.r));
        if (!(await _mvYield(b.qkv, S.h, qb, gpu, isAborted))) return false;
        if (b.qkvB) for (let i = 0; i < b.qkv.r; i++) qb[i] += b.qkvB[i];
        for (let i = 0; i < lqD; i++) S.q[i] = qb[i];
        for (let i = 0; i < lkvD; i++) { S.k[i] = qb[lqD + i]; S.v[i] = qb[lqD + lkvD + i]; }
      } else if (b.qGateInterleaved) {
        const qg = S.qg || (S.qg = new Float64Array(lqD * 2));
        const ag = S.ag || (S.ag = new Float64Array(lqD));
        if (b.v) await mvBatchMaybeGpu([b.q, b.k, b.v], S.h, [qg, S.k, S.v], gpu);
        else { await mvBatchMaybeGpu([b.q, b.k], S.h, [qg, S.k], gpu); for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i]; }
        for (let hi = 0; hi < M.H; hi++) {
          const srcBase = hi * lhd * 2, dstBase = hi * lhd;
          for (let j = 0; j < lhd; j++) { S.q[dstBase + j] = qg[srcBase + j]; ag[dstBase + j] = qg[srcBase + lhd + j]; }
        }
      } else if (b.kvSrc !== undefined && b.kvSrc >= 0) {
        if (!(await _mvYield(b.q, S.h, S.q, gpu, isAborted))) return false;
        if (b.qb) for (let i = 0; i < lqD; i++) S.q[i] += b.qb[i];
        if (b.qn) rmsHead(S.q, M.H, lhd, b.qn, M.eps);
        if (!M.noRope) ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin);
        kvAttn(S, b.kvSrc, pos, M, lkvD, lhd, lgqa, b.win || 0);
      } else {
        if (b.v) await mvBatchMaybeGpu([b.q, b.k, b.v], S.h, [S.q, S.k, S.v], gpu);
        else { await mvBatchMaybeGpu([b.q, b.k], S.h, [S.q, S.k], gpu); for (let i = 0; i < lkvD; i++) S.v[i] = S.k[i]; }
        if (b.qb) for (let i = 0; i < lqD; i++) S.q[i] += b.qb[i];
        if (b.kb) for (let i = 0; i < lkvD; i++) S.k[i] += b.kb[i];
        if (b.vb) for (let i = 0; i < lkvD; i++) S.v[i] += b.vb[i];
      }
      if (!(b.kvSrc !== undefined && b.kvSrc >= 0)) {
        if (b.qn) rmsHead(S.q, M.H, lhd, b.qn, M.eps);
        if (b.kn) rmsHead(S.k, lHkv, lhd, b.kn, M.eps);
        if (M.vNorm) rmsHeadNoWeight(S.v, lHkv, lhd, M.eps);
        if (!M.noRope) { ropeAt(M, S.q, pos, M.H, lhd, rCos, rSin); ropeAt(M, S.k, pos, lHkv, lhd, rCos, rSin); }
        kvWrite(S, l, pos, lkvD);
        kvAttn(S, l, pos, M, lkvD, lhd, lgqa, b.win || 0);
      }
      if (b.qGateInterleaved && S.ag) {
        for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-S.ag[i]));
      } else if (b.attnGate) {
        const ag = S.ag || (S.ag = new Float64Array(lqD));
        await mvMaybeGpu(b.attnGate, S.h, ag, gpu);
        for (let i = 0; i < lqD; i++) S.a[i] *= 1 / (1 + Math.exp(-ag[i]));
      }
      await mvMaybeGpu(b.o, S.a, S.t, gpu);
    }
    if (b.pan) rms(S.t, b.pan, M.eps, S.t);
    if (hasHc) {
      if (b.ob) for (let i = 0; i < D; i++) S.t[i] += b.ob[i];
      _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      if (!(await _hcMixAsync(S, b.hcFfn, S.resHc, M.hcCount, D, M.eps, S.h, S._hcInj, gpu, isAborted))) return false;
      S.x.fill(0);
    } else {
      if (b.ob) for (let i = 0; i < D; i++) S.x[i] += (S.t[i] + b.ob[i]) * resSc;
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
      if (b.n2b) _ln(S.x, b.n2, b.n2b, M.eps, S.h); else rms(S.x, b.n2, M.eps, S.h);
    }
    if (b.moe) {
      if (!(await moeFFNAsync(S, b.moe, D, S.x, gpu, isAborted))) return false;
      if (hasHc) _hcCombine(S.resHc, S.x, S._hcInj, M.hcCount, D);
    } else if (!b.g) {
      if (!(await _mvYield(b.u, S.h, S.u, gpu, isAborted))) return false;
      const ff = b.u.r;
      if (b.ub) for (let i = 0; i < ff; i++) S.u[i] += b.ub[i];
      for (let i = 0; i < ff; i++) { const g = S.u[i]; S.g[i] = 0.5 * g * (1 + Math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))); }
      if (!(await _mvYield(b.d, S.g, S.t, gpu, isAborted))) return false;
      if (b.db) for (let i = 0; i < D; i++) S.t[i] += b.db[i];
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (hasHc) _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    } else {
      let fusedOk = false;
      if (gpu && typeof gpu.ffnFusedAsync === 'function' && _isGpuMat(b.g) && _isGpuMat(b.u) && _isGpuMat(b.d) && !b.d.hdmd && b.g.hdmd === b.u.hdmd) {
        try {
          const xIn = b.g.hdmd ? _prepHdmd(b.g, S.h) : S.h;
          const outF = await gpu.ffnFusedAsync(b.g, b.u, b.d, xIn, isGelu, S.t);
          if (outF === true) {
            fusedOk = true;
          } else if (outF && outF.length >= D && Number.isFinite(outF[0]) && Number.isFinite(outF[D - 1])) {
            for (let i = 0; i < D; i++) S.t[i] = outF[i];
            fusedOk = true;
          }
        } catch (e) { /* 個別パスへフォールバック */ }
      }
      if (!fusedOk) {
        if (gpu) {
          await mvBatchMaybeGpu([b.g, b.u], S.h, [S.g, S.u], gpu);
        } else {
          if (!(await _mvYield(b.g, S.h, S.g, null, isAborted))) return false;
          if (!(await _mvYield(b.u, S.h, S.u, null, isAborted))) return false;
        }
        const ff = b.g.r;
        if (isGelu) { for (let i = 0; i < ff; i++) { const g = S.g[i]; S.g[i] = 0.5 * g * (1 + Math.tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * S.u[i]; } }
        else { for (let i = 0; i < ff; i++) { const g = S.g[i]; S.g[i] = (g / (1 + Math.exp(-g))) * S.u[i]; } }
        if (!(await _mvYield(b.d, S.g, S.t, gpu, isAborted))) return false;
      }
      if (b.pfn) rms(S.t, b.pfn, M.eps, S.t);
      if (hasHc) _hcCombine(S.resHc, S.t, S._hcInj, M.hcCount, D);
      else if (resSc !== 1) for (let i = 0; i < D; i++) S.x[i] += S.t[i] * resSc;
      else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    }
    if (b.pleGate && b.pleProj && S.ple && M.pleDim > 0) {
      const pd = M.pleDim, pg = S._pleG || (S._pleG = new Float64Array(pd)), pOff = l * pd;
      if (!(await _mvYield(b.pleGate, S.x, pg, gpu, isAborted))) return false;
      for (let i = 0; i < pd; i++) { const z = pg[i]; pg[i] = 0.5 * z * (1 + Math.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z))) * S.ple[pOff + i]; }
      if (!(await _mvYield(b.pleProj, pg, S.t, gpu, isAborted))) return false;
      if (b.plePostNorm) rms(S.t, b.plePostNorm, M.eps, S.t);
      for (let i = 0; i < D; i++) S.x[i] += S.t[i];
    }
    if (b.lsc !== undefined) for (let i = 0; i < D; i++) S.x[i] *= b.lsc;
    if (st && st.layer === l && st.vector) {
      const sv = st.vector, str = st.strength !== undefined ? st.strength : 1;
      for (let i = 0; i < D; i++) S.x[i] += sv[i] * str;
    }
    return true;
  };
  const stepAsync = async (S, id, want, gpu, isAborted, greedyArgmax) => {
    const M = S.M, lazy = !!(M && M._lazyLayers && typeof M._loadLayer === 'function');
    const needAsync = !!(gpu || lazy || (M && (M.pleReadRow || (M.E && M.E._readRow) || M.hcCount > 1 || M.q4Ple || (M.blk && M.blk.some((bl) => bl && bl.moe && bl.moe.lazyExps)))));
    S._gpuArgmax = -1;
    if (!needAsync) return step(S, id, want);
    if (id < 0 || id >= M.V) return false;
    if (S.pos >= M.ctx) {
      if (S._gpuRes) { try { S._gpuRes.destroy(); } catch (e) {} S._gpuRes = null; }
      if (!kvShiftSink(S)) return false;
    }
    const pos = S.pos, D = M.D;
    if (M.E && M.E._readRow) await M.E._readRow(id, S.x);
    else rowOf(M.E, id, S.x);
    if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) S.x[i] *= M.embScale;
    if (M.q4Ple && S.pleEmb) {
      await _q4PleGatherAsync(S, M, id);
    } else if (M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE)) {
      const tot = M.L * M.pleDim;
      const tv = S._pleTok || (S._pleTok = new Float64Array(tot));
      if (M.pleReadRow) await M.pleReadRow(id, tv); else rowOf(M.pleE, id, tv);
    }
    if (M.hcCount > 1 && S.resHc) {
      for (let s = 0; s < M.hcCount; s++) S.resHc.set(S.x, s * D);
    }
    /* フル GPU 常駐パス: 全層を 1 回の GPU submit で完結 (Prefill 中は同期ゼロ、Gemma4 PLE も 100% GPU、Greedy 時は 8 バイト読戻しのみ) */
    if (gpu && !lazy && !S.steering && typeof gpu.initResident === 'function' && typeof gpu.stepResidentAsync === 'function') {
      if (S._gpuRes === undefined) { S._gpuRes = gpu.initResident(M, S._resOpts); S._gpuResPos = 0; }
      if (S._gpuRes && pos < S._gpuResPos) S._gpuResPos = pos;
      if (S._gpuRes && pos === S._gpuResPos) {
        try {
          let pleArg = null;
          if (M.pleDim > 0 && M.pleProj && S._pleTok) {
            if (S._gpuRes.hasGpuPle) pleArg = S._pleTok;
            else { const pv = S.ple || (S.ple = new Float64Array(M.L * M.pleDim)); _finishPle(M, S._pleTok, S.x, pv); pleArg = pv; }
          }
          const r = await gpu.stepResidentAsync(S._gpuRes, S.x, pos, !!want, !!greedyArgmax, S.logits, pleArg);
          if (r && r.ok) {
            S.pos = pos + 1;
            S.seen = (S.seen || 0) + 1;
            S._gpuResPos = S.pos;
            if (greedyArgmax && r.argmax >= 0) S._gpuArgmax = r.argmax;
            return true;
          }
          S._gpuRes.destroy(); S._gpuRes = null;
        } catch (e) {
          try { S._gpuRes.destroy(); } catch (_) {}
          S._gpuRes = null;
        }
      }
    }
    if (M.pleDim > 0 && M.pleProj && S._pleTok && !M.q4Ple) {
      const pv = S.ple || (S.ple = new Float64Array(M.L * M.pleDim));
      _finishPle(M, S._pleTok, S.x, pv);
    }
    if (M.posEmb && (pos + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) S.x[i] += M.posEmb[pos * D + i];
    if (M.embNormW) _ln(S.x, M.embNormW, M.embNormB, M.eps, S.x);
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    let nextLayerP = lazy && M.L > 0 ? M._loadLayer(0) : null;
    for (let l = 0; l < M.L; l++) {
      if (isAborted && isAborted()) return false;
      let b;
      if (lazy) {
        b = await nextLayerP;
        nextLayerP = (l + 1 < M.L) ? M._loadLayer(l + 1) : null;
        if (!b || b.ok === false) return false;
      } else {
        b = M.blk[l];
      }
      if (!(await _runLayerAsync(S, M, l, b, pos, gpu, isAborted))) { if (lazy && l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
      if (lazy && l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu);
      if (isBrowser && lazy) {
        const now = typeof performance !== 'undefined' ? performance.now() : 0;
        if (!lastYield || now - lastYield >= 24) { await _fastYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
      }
    }
    S.pos = pos + 1;
    S.seen = (S.seen || 0) + 1;
    if (want) {
      if (M.hcCount > 1 && M.hcHead && S.resHc) {
        if (!(await _hcMixAsync(S, M.hcHead, S.resHc, M.hcCount, D, M.eps, S.h, null, gpu, isAborted))) return false;
      } else if (M.nfb) _ln(S.x, M.nf, M.nfb, M.eps, S.h); else rms(S.x, M.nf, M.eps, S.h);
      if (!(await _mvYield(M.O || M.E, S.h, S.logits, gpu, isAborted))) return false;
      if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
      if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    }
    return true;
  };
  /* ---- Layer-Major Batch Prefill: 省メモリ層ストリーミング時に全プロンプトトークンを各層 1 回のディスク読込で一括処理 (N 倍高速化) ---- */
  const prefillLazyBatch = async (S, ids, startIdx, gpu, isAborted, onProgress) => {
    const M = S.M, D = M.D, count = ids.length - startIdx;
    if (count <= 0) return true;
    const basePos = S.pos;
    if (basePos + count > M.ctx) return false;
    const X = new Float64Array(count * D);
    const hasPle = M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE);
    const pleTot = hasPle ? M.L * M.pleDim : 0;
    const pleAll = hasPle ? new Float64Array(count * pleTot) : null;
    const pleTokTmp = hasPle ? new Float64Array(pleTot) : null;
    for (let k = 0; k < count; k++) {
      const id = ids[startIdx + k];
      if (id < 0 || id >= M.V) return false;
      const xSlice = X.subarray(k * D, (k + 1) * D);
      if (M.E && M.E._readRow) await M.E._readRow(id, xSlice);
      else rowOf(M.E, id, xSlice);
      if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) xSlice[i] *= M.embScale;
      if (M.posEmb && (basePos + k + 1) * D <= M.posEmb.length) for (let i = 0; i < D; i++) xSlice[i] += M.posEmb[(basePos + k) * D + i];
      if (M.embNormW) _ln(xSlice, M.embNormW, M.embNormB, M.eps, xSlice);
      if (hasPle) {
        if (M.pleReadRow) await M.pleReadRow(id, pleTokTmp); else rowOf(M.pleE, id, pleTokTmp);
        _finishPle(M, pleTokTmp, xSlice, pleAll.subarray(k * pleTot, (k + 1) * pleTot));
      }
    }
    const isBrowser = typeof window !== 'undefined' && typeof document !== 'undefined';
    let lastYield = typeof performance !== 'undefined' ? performance.now() : 0;
    const savedX = S.x, savedPle = S.ple;
    let nextLayerP = M.L > 0 ? M._loadLayer(0) : null;
    try {
      for (let l = 0; l < M.L; l++) {
        if (isAborted && isAborted()) return false;
        const b = await nextLayerP;
        nextLayerP = (l + 1 < M.L) ? M._loadLayer(l + 1) : null;
        if (!b || b.ok === false) return false;
        for (let k = 0; k < count; k++) {
          if (isAborted && isAborted()) { if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
          S.x = X.subarray(k * D, (k + 1) * D);
          if (hasPle) S.ple = pleAll.subarray(k * pleTot, (k + 1) * pleTot);
          if (!(await _runLayerAsync(S, M, l, b, basePos + k, gpu, isAborted))) { if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu); return false; }
          if (isBrowser) {
            const now = typeof performance !== 'undefined' ? performance.now() : 0;
            if (!lastYield || now - lastYield >= 24) { await _fastYield(); lastYield = typeof performance !== 'undefined' ? performance.now() : 0; }
          }
        }
        if (l >= (M._pinnedLayers || 0)) _releaseLayerGpu(b, gpu);
        if (onProgress) onProgress({ layer: l + 1, totalLayers: M.L, pct: Math.round(((l + 1) * 100) / M.L), tokens: count });
      }
      savedX.set(X.subarray((count - 1) * D, count * D));
    } finally {
      S.x = savedX;
      S.ple = savedPle;
    }
    S.pos = basePos + count;
    S.seen = (S.seen || 0) + count;
    if (M.nfb) _ln(S.x, M.nf, M.nfb, M.eps, S.h); else rms(S.x, M.nf, M.eps, S.h);
    if (!(await _mvYield(M.O || M.E, S.h, S.logits, gpu, isAborted))) return false;
    if (M.logitScale > 0 && M.logitScale !== 1) { const invS = 1 / M.logitScale; for (let i = 0; i < M.V; i++) S.logits[i] *= invS; }
    if (M.logitSoftCap > 0) { const cap = M.logitSoftCap, inv = 1 / cap; for (let i = 0; i < M.V; i++) S.logits[i] = Math.tanh(S.logits[i] * inv) * cap; }
    return true;
  };
  /* ---- 制約付き JSON プレフィックス検証器 (JSON Schema / json_object モード用) ---- */
  const isJsonPrefix = (str, opt) => {
    const maxDepth = (opt && opt.maxDepth) || 6;
    const s = String(str || '');
    const stack = [];
    let started = false, done = false, prim = null;
    const isWs = (c) => c === ' ' || c === '\n' || c === '\r' || c === '\t';
    const finishVal = () => {
      if (!stack.length) { done = true; return true; }
      const top = stack[stack.length - 1];
      if (top === 'OBJ_VAL') stack[stack.length - 1] = 'OBJ_COMMA_OR_END';
      else if (top === 'ARR_VAL_OR_END' || top === 'ARR_VAL') stack[stack.length - 1] = 'ARR_COMMA_OR_END';
      else if (top === 'OBJ_KEY_OR_END' || top === 'OBJ_KEY') stack[stack.length - 1] = 'OBJ_COLON';
      else return false;
      return true;
    };
    const startVal = (c) => {
      if (c === '{') { if (stack.length >= maxDepth) return false; stack.push('OBJ_KEY_OR_END'); return true; }
      if (c === '[') { if (stack.length >= maxDepth) return false; stack.push('ARR_VAL_OR_END'); return true; }
      if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; return true; }
      if (c === 't') { prim = { k: 'lit', w: 'true', p: 1 }; return true; }
      if (c === 'f') { prim = { k: 'lit', w: 'false', p: 1 }; return true; }
      if (c === 'n') { prim = { k: 'lit', w: 'null', p: 1 }; return true; }
      if (c === '-' || (c >= '0' && c <= '9')) { prim = { k: 'num', hasDigit: c !== '-', dot: false, exp: false, expSign: false, afterExp: false }; return true; }
      return false;
    };
    for (let i = 0; i < s.length; i++) {
      const c = s[i];
      if (prim) {
        if (prim.k === 'str') {
          if (prim.esc) { if (!'"\\/bfnrtu'.includes(c)) return { valid: false, complete: false }; prim.esc = false; continue; }
          if (c === '\\') { prim.esc = true; continue; }
          if (c === '"') { prim = null; if (!finishVal()) return { valid: false, complete: false }; continue; }
          if (c.charCodeAt(0) < 0x20) return { valid: false, complete: false };
          prim.len++; if (prim.len > 256) return { valid: false, complete: false };
          continue;
        }
        if (prim.k === 'lit') {
          if (c === prim.w[prim.p]) { prim.p++; if (prim.p === prim.w.length) { prim = null; if (!finishVal()) return { valid: false, complete: false }; } continue; }
          return { valid: false, complete: false };
        }
        if (prim.k === 'num') {
          if (c >= '0' && c <= '9') { prim.hasDigit = true; prim.afterExp = false; continue; }
          if (c === '.' && !prim.dot && !prim.exp && prim.hasDigit) { prim.dot = true; prim.hasDigit = false; continue; }
          if ((c === 'e' || c === 'E') && !prim.exp && prim.hasDigit) { prim.exp = true; prim.afterExp = true; prim.hasDigit = false; continue; }
          if ((c === '+' || c === '-') && prim.afterExp && !prim.expSign) { prim.expSign = true; prim.afterExp = false; continue; }
          if (!prim.hasDigit) return { valid: false, complete: false };
          prim = null;
          if (!finishVal()) return { valid: false, complete: false };
          i--; continue;
        }
      }
      if (isWs(c)) continue;
      if (done) return { valid: false, complete: false };
      if (!started) {
        if (c !== '{') return { valid: false, complete: false };
        started = true; stack.push('OBJ_KEY_OR_END'); continue;
      }
      const top = stack[stack.length - 1];
      if (top === 'OBJ_KEY_OR_END') {
        if (c === '}') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_KEY') {
        if (c === '"') { prim = { k: 'str', esc: false, len: 0 }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_COLON') {
        if (c === ':') { stack[stack.length - 1] = 'OBJ_VAL'; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'OBJ_VAL') {
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'OBJ_COMMA_OR_END') {
        if (c === ',') { stack[stack.length - 1] = 'OBJ_KEY'; continue; }
        if (c === '}') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        return { valid: false, complete: false };
      }
      if (top === 'ARR_VAL_OR_END') {
        if (c === ']') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'ARR_VAL') {
        if (!startVal(c)) return { valid: false, complete: false };
        continue;
      }
      if (top === 'ARR_COMMA_OR_END') {
        if (c === ',') { stack[stack.length - 1] = 'ARR_VAL'; continue; }
        if (c === ']') { stack.pop(); if (!finishVal()) return { valid: false, complete: false }; continue; }
        return { valid: false, complete: false };
      }
      return { valid: false, complete: false };
    }
    return { valid: true, complete: done && !prim, inStr: !!(prim && prim.k === 'str') };
  };

  /* ---- Logit Lens (各中間層でモデルが予測している次トークンを可視化) ---- */
  const logitLens = (M, ids, opt) => {
    opt = opt || {};
    if (!M || !M.ok || !Array.isArray(ids) || !ids.length) return bad('input');
    const topK = Math.max(1, Math.min(20, opt.topK || 5));
    const S = session(M, { kvQuant: opt.kvQuant || 'f32' });
    const D = M.D, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
    const len = Math.min(ids.length, M.ctx);
    for (let i = 0; i < len - 1; i++) step(S, ids[i], false);
    const pos = S.pos, id = ids[len - 1];
    const x = S.x, h = S.h, tmpH = new Float64Array(D), tmpLg = new Float32Array(M.V);
    const layers = [];
    const topFromLogits = (lg) => {
      const top = [];
      for (let i = 0; i < lg.length; i++) {
        const v = lg[i];
        if (top.length < topK) { top.push(i); if (top.length === topK) top.sort((a, b) => lg[b] - lg[a]); }
        else if (v > lg[top[topK - 1]]) { let j = topK - 1; while (j > 0 && lg[top[j - 1]] < v) { top[j] = top[j - 1]; j--; } top[j] = i; }
      }
      if (top.length < topK) top.sort((a, b) => lg[b] - lg[a]);
      let mx = -Infinity; for (let i = 0; i < lg.length; i++) if (lg[i] > mx) mx = lg[i];
      let z = 0; for (let i = 0; i < lg.length; i++) z += Math.exp(lg[i] - mx);
      return top.map((tid) => ({ id: tid, token: M.tok.decode([tid]), prob: +(Math.exp(lg[tid] - mx) / z).toFixed(4), logit: +lg[tid].toFixed(3) }));
    };
    rowOf(M.E, id, x);
    for (let l = 0; l < M.L; l++) {
      const B = M.blk[l];
      rms(x, B.n1, M.eps, h);
      mv(B.q, h, S.q); mv(B.k, h, S.k); mv(B.v, h, S.v);
      if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
      if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
      if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
      ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
      kvWrite(S, l, pos, kvD);
      kvAttn(S, l, pos, M, kvD, hd, gqa);
      mv(B.o, S.a, S.t);
      if (B.ob) for (let i = 0; i < D; i++) x[i] += S.t[i] + B.ob[i];
      else for (let i = 0; i < D; i++) x[i] += S.t[i];
      rms(x, B.n2, M.eps, h);
      mv(B.g, h, S.g); mv(B.u, h, S.u);
      for (let i = 0; i < M.FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
      mv(B.d, S.g, S.t); for (let i = 0; i < D; i++) x[i] += S.t[i];
      rms(x, M.nf, M.eps, tmpH);
      mv(M.O || M.E, tmpH, tmpLg);
      layers.push({ layer: l, top: topFromLogits(tmpLg) });
    }
    zeroizeSession(S);
    return { ok: true, promptLen: len, layers: layers };
  };

  /* ---- Activation Steering (対照ペアから中間層の概念ベクトルを抽出し、推論時の残差ストリームへ注入) ---- */
  const extractSteeringVector = (M, posInput, negInput, layer) => {
    if (!M || !M.ok) return bad('model');
    const toIds = (v) => {
      if (Array.isArray(v)) return v;
      if (typeof v === 'string' && M.tok) return M.tok.encode(v);
      return [];
    };
    const posIds = toIds(posInput), negIds = toIds(negInput);
    if (!posIds.length || !negIds.length) return bad('input');
    const targetL = layer !== undefined ? Math.max(0, Math.min(M.L - 1, layer | 0)) : Math.floor(M.L / 2);
    const D = M.D, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
    const capture = (ids) => {
      const S = session(M);
      const len = Math.min(ids.length, M.ctx);
      for (let i = 0; i < len - 1; i++) step(S, ids[i], false);
      const pos = S.pos, id = ids[len - 1];
      const x = S.x, h = S.h;
      rowOf(M.E, id, x);
      if (M.embScale && M.embScale !== 1) for (let i = 0; i < D; i++) x[i] *= M.embScale;
      for (let l = 0; l <= targetL; l++) {
        const B = M.blk[l];
        rms(x, B.n1, M.eps, h);
        mv(B.q, h, S.q); mv(B.k, h, S.k); mv(B.v, h, S.v);
        if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
        if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
        if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
        if (B.qn) rmsHead(S.q, M.H, hd, B.qn, M.eps);
        if (B.kn) rmsHead(S.k, M.H_kv || M.H, hd, B.kn, M.eps);
        ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
        kvWrite(S, l, pos, kvD);
        kvAttn(S, l, pos, M, kvD, hd, gqa);
        mv(B.o, S.a, S.t);
        if (B.ob) for (let i = 0; i < D; i++) x[i] += S.t[i] + B.ob[i];
        else for (let i = 0; i < D; i++) x[i] += S.t[i];
        rms(x, B.n2, M.eps, h);
        mv(B.g, h, S.g); mv(B.u, h, S.u);
        for (let i = 0; i < M.FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
        mv(B.d, S.g, S.t); for (let i = 0; i < D; i++) x[i] += S.t[i];
      }
      const out = Float32Array.from(x);
      zeroizeSession(S);
      return out;
    };
    const pVec = capture(posIds), nVec = capture(negIds);
    const vec = new Float32Array(D);
    let nsq = 0;
    for (let i = 0; i < D; i++) { const d = pVec[i] - nVec[i]; vec[i] = d; nsq += d * d; }
    return { ok: true, layer: targetL, vector: vec, norm: +Math.sqrt(nsq).toFixed(6) };
  };

  /* ---- AES-256-GCM 暗号化モデル (Web Crypto API: PBKDF2-SHA256 + AES-256-GCM, Header 'NJENC1') ---- */
  const _getCrypto = () => (typeof globalThis !== 'undefined' && globalThis.crypto && globalThis.crypto.subtle) ? globalThis.crypto : null;
  const encryptModel = async (src, passphrase, opt) => {
    opt = opt || {};
    const cr = _getCrypto();
    if (!cr) return bad('crypto');
    const pass = String(passphrase || '');
    if (!pass) return bad('passphrase');
    const plain = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!plain || !plain.byteLength) return bad('input');
    const iters = Math.max(10000, (opt.iterations | 0) || 100000);
    const salt = new Uint8Array(16), iv = new Uint8Array(12);
    cr.getRandomValues(salt); cr.getRandomValues(iv);
    const enc = new TextEncoder();
    const baseKey = await cr.subtle.importKey('raw', enc.encode(pass), 'PBKDF2', false, ['deriveKey']);
    const aesKey = await cr.subtle.deriveKey({ name: 'PBKDF2', salt: salt, iterations: iters, hash: 'SHA-256' }, baseKey, { name: 'AES-GCM', length: 256 }, false, ['encrypt']);
    const cipherBuf = await cr.subtle.encrypt({ name: 'AES-GCM', iv: iv }, aesKey, plain);
    const cipher = new Uint8Array(cipherBuf);
    const out = new Uint8Array(6 + 4 + 16 + 12 + cipher.byteLength);
    out.set([0x4e, 0x4a, 0x45, 0x4e, 0x43, 0x31], 0); /* 'NJENC1' */
    new DataView(out.buffer, out.byteOffset, out.byteLength).setUint32(6, iters, true);
    out.set(salt, 10);
    out.set(iv, 26);
    out.set(cipher, 38);
    return { ok: true, u8: out, bytes: out.byteLength, iterations: iters };
  };
  const decryptModel = async (src, passphrase) => {
    const cr = _getCrypto();
    if (!cr) return bad('crypto');
    const pass = String(passphrase || '');
    if (!pass) return bad('passphrase');
    const raw = src instanceof Uint8Array ? src : (src instanceof ArrayBuffer ? new Uint8Array(src) : null);
    if (!raw || raw.byteLength < 54) return bad('magic');
    if (raw[0] !== 0x4e || raw[1] !== 0x4a || raw[2] !== 0x45 || raw[3] !== 0x4e || raw[4] !== 0x43 || raw[5] !== 0x31) return bad('magic');
    const iters = new DataView(raw.buffer, raw.byteOffset, raw.byteLength).getUint32(6, true);
    const salt = raw.subarray(10, 26);
    const iv = raw.subarray(26, 38);
    const cipher = raw.subarray(38);
    try {
      const enc = new TextEncoder();
      const baseKey = await cr.subtle.importKey('raw', enc.encode(pass), 'PBKDF2', false, ['deriveKey']);
      const aesKey = await cr.subtle.deriveKey({ name: 'PBKDF2', salt: salt, iterations: iters, hash: 'SHA-256' }, baseKey, { name: 'AES-GCM', length: 256 }, false, ['decrypt']);
      const plainBuf = await cr.subtle.decrypt({ name: 'AES-GCM', iv: iv }, aesKey, cipher);
      const u8 = new Uint8Array(plainBuf);
      return { ok: true, u8: u8, bytes: u8.byteLength };
    } catch (e) {
      return bad('decrypt');
    }
  };

  const zeroizeSession = (S) => {
    if (!S) return;
    const z = (a) => { if (a && typeof a.fill === 'function') a.fill(0); };
    z(S.x); z(S.h); z(S.q); z(S.k); z(S.v); z(S.a); z(S.ag); z(S.t); z(S.g); z(S.u); z(S.sc); z(S.logits);
    if (Array.isArray(S.K)) for (let i = 0; i < S.K.length; i++) z(S.K[i]);
    if (Array.isArray(S.Vc)) for (let i = 0; i < S.Vc.length; i++) z(S.Vc[i]);
    if (Array.isArray(S.Ks)) for (let i = 0; i < S.Ks.length; i++) z(S.Ks[i]);
    if (Array.isArray(S.Vs)) for (let i = 0; i < S.Vs.length; i++) z(S.Vs[i]);
    if (Array.isArray(S.rec)) {
      for (let i = 0; i < S.rec.length; i++) {
        const r = S.rec[i];
        if (r) { z(r.hist); z(r.convHist); z(r.hState); z(r.proj); z(r.u); z(r.xbc); z(r.qkv); z(r.qkvC); z(r.y); }
      }
    }
    if (S._gpuRes && typeof S._gpuRes.destroy === 'function') {
      try { S._gpuRes.destroy(); } catch (e) {}
    }
    S._gpuRes = undefined;
    S._gpuResPos = 0;
    S._gpuArgmax = -1;
    S._gpuDnGen = (S._gpuDnGen || 0) + 1;
    S.pos = 0;
  };
  /* ---- ネイティブ Function Calling / Tool Calling パーサ (Granite 4.0 Nano / Qwen 3.5 / LFM / OpenAI 互換) ---- */
  const parseToolCalls = (text, tools) => {
    const s = String(text || '').trim();
    if (!s) return [];
    const allowed = Array.isArray(tools) && tools.length ? new Set(tools.map((t) => (t && t.function && t.function.name) || (t && t.name)).filter(Boolean)) : null;
    const calls = [];
    const pushObj = (obj) => {
      if (!obj || typeof obj !== 'object') return;
      const fn = obj.function && typeof obj.function === 'object' ? obj.function : obj;
      const name = typeof fn.name === 'string' ? fn.name.trim() : '';
      if (!name || (allowed && !allowed.has(name))) return;
      const rawArgs = fn.arguments !== undefined ? fn.arguments : (fn.parameters !== undefined ? fn.parameters : {});
      const argsStr = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs);
      calls.push({ id: 'call_' + Date.now().toString(36) + '_' + calls.length, type: 'function', function: { name: name, arguments: argsStr } });
    };
    const tagRe = /<tool_call>\s*([\s\S]*?)\s*<\/tool_call>/gi;
    let m;
    while ((m = tagRe.exec(s)) !== null) {
      try {
        const parsed = JSON.parse(m[1]);
        if (Array.isArray(parsed)) parsed.forEach(pushObj); else pushObj(parsed);
      } catch (e) { /* 無効JSONは無視 */ }
    }
    if (!calls.length) {
      const fb = s.indexOf('{'), lb = s.lastIndexOf('}');
      if (fb >= 0 && lb > fb) {
        try {
          const parsed = JSON.parse(s.slice(fb, lb + 1));
          if (Array.isArray(parsed)) parsed.forEach(pushObj);
          else if (Array.isArray(parsed.tool_calls)) parsed.tool_calls.forEach(pushObj);
          else pushObj(parsed);
        } catch (e) { /* 通常テキスト */ }
      }
    }
    return calls;
  };
  /* ---- JSON Schema バリデータ (json_schema 契約の厳密検証 + 未対応キーワード検出) ---- */
  const _SCHEMA_SUPPORTED = new Set(['type', 'properties', 'required', 'additionalProperties', 'enum', 'const', 'items', 'minItems', 'maxItems', 'minimum', 'maximum', 'minLength', 'maxLength', 'pattern', 'title', 'description', 'default', '$schema', 'examples']);
  const _checkSchemaSupported = (schema, path) => {
    path = path || '$';
    if (!schema || typeof schema !== 'object') return { ok: true };
    for (const k of Object.keys(schema)) {
      if (!_SCHEMA_SUPPORTED.has(k)) return { ok: false, error: path + ': unsupported json_schema keyword "' + k + '"' };
    }
    if (schema.pattern !== undefined) {
      try { new RegExp(schema.pattern); } catch (e) { return { ok: false, error: path + ': invalid pattern RegExp' }; }
    }
    if (schema.properties && typeof schema.properties === 'object') {
      for (const k of Object.keys(schema.properties)) {
        const r = _checkSchemaSupported(schema.properties[k], path + '.' + k);
        if (!r.ok) return r;
      }
    }
    if (schema.items && typeof schema.items === 'object') {
      const r = _checkSchemaSupported(schema.items, path + '[]');
      if (!r.ok) return r;
    }
    if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
      const r = _checkSchemaSupported(schema.additionalProperties, path + '.*');
      if (!r.ok) return r;
    }
    return { ok: true };
  };
  const validateJsonSchema = (val, schema, path) => {
    path = path || '$';
    if (!schema || typeof schema !== 'object') return { ok: true };
    const sup = _checkSchemaSupported(schema, path);
    if (!sup.ok) return sup;
    if ('const' in schema && val !== schema.const) return { ok: false, error: path + ': expected const ' + JSON.stringify(schema.const) };
    if (Array.isArray(schema.enum) && !schema.enum.some((e) => e === val)) return { ok: false, error: path + ': value not in enum' };
    if (schema.type !== undefined) {
      const types = Array.isArray(schema.type) ? schema.type : [schema.type];
      const okType = types.some((t) => {
        if (t === 'null') return val === null;
        if (t === 'array') return Array.isArray(val);
        if (t === 'object') return val !== null && typeof val === 'object' && !Array.isArray(val);
        if (t === 'integer') return typeof val === 'number' && Number.isInteger(val);
        if (t === 'number') return typeof val === 'number' && isFinite(val);
        if (t === 'string') return typeof val === 'string';
        if (t === 'boolean') return typeof val === 'boolean';
        return true;
      });
      if (!okType) return { ok: false, error: path + ': expected type ' + types.join('|') };
    }
    if (typeof val === 'string') {
      if (typeof schema.minLength === 'number' && val.length < schema.minLength) return { ok: false, error: path + ': string shorter than minLength' };
      if (typeof schema.maxLength === 'number' && val.length > schema.maxLength) return { ok: false, error: path + ': string longer than maxLength' };
      if (typeof schema.pattern === 'string' && !new RegExp(schema.pattern).test(val)) return { ok: false, error: path + ': string does not match pattern ' + schema.pattern };
    }
    if (typeof val === 'number') {
      if (typeof schema.minimum === 'number' && val < schema.minimum) return { ok: false, error: path + ': number below minimum' };
      if (typeof schema.maximum === 'number' && val > schema.maximum) return { ok: false, error: path + ': number above maximum' };
    }
    if (Array.isArray(val)) {
      if (typeof schema.minItems === 'number' && val.length < schema.minItems) return { ok: false, error: path + ': array shorter than minItems' };
      if (typeof schema.maxItems === 'number' && val.length > schema.maxItems) return { ok: false, error: path + ': array longer than maxItems' };
      if (schema.items && typeof schema.items === 'object') {
        for (let i = 0; i < val.length; i++) {
          const r = validateJsonSchema(val[i], schema.items, path + '[' + i + ']');
          if (!r.ok) return r;
        }
      }
    }
    if (val !== null && typeof val === 'object' && !Array.isArray(val)) {
      if (Array.isArray(schema.required)) {
        for (let i = 0; i < schema.required.length; i++) {
          const k = schema.required[i];
          if (!Object.prototype.hasOwnProperty.call(val, k)) return { ok: false, error: path + ': missing required property "' + k + '"' };
        }
      }
      const props = schema.properties && typeof schema.properties === 'object' ? schema.properties : null;
      for (const k of Object.keys(val)) {
        if (props && Object.prototype.hasOwnProperty.call(props, k)) {
          const r = validateJsonSchema(val[k], props[k], path + '.' + k);
          if (!r.ok) return r;
        } else if (schema.additionalProperties === false) {
          return { ok: false, error: path + ': unexpected property "' + k + '"' };
        } else if (schema.additionalProperties && typeof schema.additionalProperties === 'object') {
          const r = validateJsonSchema(val[k], schema.additionalProperties, path + '.' + k);
          if (!r.ok) return r;
        }
      }
    }
    return { ok: true };
  };
  const createEngine = (opt) => {
    opt = opt || {};
    let M = null, V = null, gpu = null, kvS = null, kvIds = [], abortGen = 0;
    const _nowMs = () => (typeof performance !== 'undefined' && typeof performance.now === 'function') ? performance.now() : Date.now();
    const prof = { prefillTokens: 0, prefillMs: 0, prefillBatched: false, decodeTokens: 0, decodeMs: 0, resident: false, hasBatch4: false };
    const kvQuant = opt.kvQuant || 'f32';
    const attentionSink = opt.attentionSink || 0;
    const _devMemGB = (typeof navigator !== 'undefined' && typeof navigator.deviceMemory === 'number') ? navigator.deviceMemory : 0;
    const lowMem = opt.lowMem === true || (opt.lowMem === 'auto' && _devMemGB > 0 && _devMemGB <= 4);
    const vramBudgetMB = opt.vramBudgetMB > 0 ? opt.vramBudgetMB : (lowMem ? 1536 : 0);
    const _resOpts = { lowMem: lowMem, vramBudgetMB: vramBudgetMB, kvQuant: (opt.kvQuant === 'q8' || lowMem) ? 'q8' : 'f16' };
    /* 同時リクエストによる KV キャッシュ競合を防ぐ FIFO 直列化ミューテックス */
    let _lockTail = Promise.resolve();
    const acquireLock = () => {
      const prev = _lockTail;
      let rel = null;
      _lockTail = new Promise((r) => { rel = r; });
      return prev.then(() => rel);
    };
    const eng = {
      backend: () => (gpu ? 'webgpu' : 'cpu'),
      memoryProfile: () => ({
        lowMem: lowMem,
        deviceMemoryGB: _devMemGB || null,
        vramBudgetMB: vramBudgetMB || (kvS && kvS._gpuRes ? kvS._gpuRes.vramBudgetMB : 0),
        kvQuant: (kvS && kvS._gpuRes) ? kvS._gpuRes.kvQuant : _resOpts.kvQuant,
        residentLayers: (kvS && kvS._gpuRes) ? kvS._gpuRes.hotL : 0,
        totalLayers: M ? M.L : 0,
        streamingLayers: !!(kvS && kvS._gpuRes && kvS._gpuRes.streamingLayers),
        gpu: gpu && typeof gpu.stats === 'function' ? gpu.stats() : null
      }),
      profile: () => ({
        backend: gpu ? (prof.resident ? 'webgpu-resident' : 'webgpu-hybrid') : 'cpu',
        resident: prof.resident,
        hasBatch4: prof.hasBatch4,
        prefill: { tokens: prof.prefillTokens, ms: +prof.prefillMs.toFixed(2), tokPerSec: prof.prefillMs > 0 ? +(prof.prefillTokens * 1000 / prof.prefillMs).toFixed(2) : 0, batched: prof.prefillBatched },
        decode: { tokens: prof.decodeTokens, ms: +prof.decodeMs.toFixed(2), tokPerSec: prof.decodeMs > 0 ? +(prof.decodeTokens * 1000 / prof.decodeMs).toFixed(2) : 0 },
        gpu: gpu && typeof gpu.stats === 'function' ? gpu.stats() : null
      }),
      info: () => (M ? info(M) : null),
      visionInfo: () => (V ? { D: V.D, outDim: V.outDim, L: V.L, H: V.H, patchSize: V.patchSize, imageSize: V.imageSize, projectorType: V.projectorType } : null),
      reset: () => { if (kvS) zeroizeSession(kvS); kvS = null; kvIds = []; },
      unload: () => { abortGen++; if (kvS) zeroizeSession(kvS); M = null; V = null; kvS = null; kvIds = []; if (_simd) _simd.reset(); if (gpu) { gpu.destroy(); gpu = null; } },
      abort: () => { abortGen++; },
      loadVision: async (srcOrUrl, vopt) => {
        vopt = vopt || {};
        let buf = srcOrUrl;
        if (typeof srcOrUrl === 'string') {
          const f = await fetchModel(srcOrUrl, vopt);
          if (!f.ok) return f;
          buf = f.buffer;
        }
        const loadedV = loadVision(buf);
        if (!loadedV.ok) return loadedV;
        V = loadedV;
        return { ok: true, vision: eng.visionInfo() };
      },
      load: async (srcOrUrl, lopt) => {
        const myLoadGen = ++abortGen;
        const release = await acquireLock();
        try {
          if (myLoadGen !== abortGen) return bad('aborted');
          lopt = lopt || {};
          /* 既存モデルの CPU RAM・GPU VRAM・KV キャッシュを新モデル読込前に完全アンロード */
          if (kvS) { zeroizeSession(kvS); kvS = null; }
          kvIds = [];
          M = null;
          if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
          let parsed = null, cached = false;
          if (srcOrUrl && typeof srcOrUrl === 'object' && srcOrUrl.ok === true && srcOrUrl.by && (srcOrUrl.u8 || srcOrUrl.streaming)) {
            parsed = srcOrUrl;
          } else {
            let buf = srcOrUrl;
            if (typeof srcOrUrl === 'string') {
              const f = await fetchModel(srcOrUrl, lopt);
              if (!f.ok) return f;
              buf = f.buffer; cached = !!f.cached;
            }
            if (myLoadGen !== abortGen) return bad('aborted');
            parsed = parse(buf, lopt);
            if (!parsed.ok) return parsed;
          }
          if (myLoadGen !== abortGen) return bad('aborted');
          if (opt.gpu !== false && lopt.gpu !== false && !gpu) gpu = await createGpuBackend();
          if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
          const loadOpts = Object.assign({}, lopt, { gpu: gpu, lowMem: lopt.lowMem !== undefined ? lopt.lowMem : lowMem, isAborted: () => myLoadGen !== abortGen });
          const loaded = (parsed && parsed.streaming) ? await loadStream(parsed, loadOpts) : load(parsed, loadOpts);
          if (!loaded.ok) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
            return loaded;
          }
          if (myLoadGen !== abortGen) {
            if (gpu && typeof gpu.clearCache === 'function') gpu.clearCache();
        if (_simd) _simd.reset();
            return bad('aborted');
          }
          M = loaded; kvS = null; kvIds = [];
          return { ok: true, info: info(M), backend: eng.backend(), cached: cached };
        } finally {
          release();
        }
      },
      loadEncrypted: async (srcOrUrl, passphrase, lopt) => {
        lopt = lopt || {};
        let encBuf = srcOrUrl;
        if (typeof srcOrUrl === 'string') {
          const f = await fetchModel(srcOrUrl, lopt);
          if (!f.ok) return f;
          encBuf = f.buffer;
        }
        const dec = await decryptModel(encBuf, passphrase);
        if (!dec.ok) return dec;
        const res = await eng.load(dec.u8, lopt);
        dec.u8.fill(0);
        return res;
      }
    };
    const prepareSession = async (promptIds, isAborted, steering, images, onPrefillProgress) => {
      if (!M) return null;
      const hasImages = !!(V && Array.isArray(images) && images.length > 0);
      const hasRecurrent = Array.isArray(M.blk) && M.blk.some((b) => b && (b.shortconv || b.mamba2 || b.deltanet || b.rwkv));
      let lcp = 0;
      if (!hasImages && !steering && kvS && !kvS.steering && kvIds.length > 0 && promptIds.length < M.ctx) {
        const lim = Math.min(kvIds.length, promptIds.length - 1, kvS.pos);
        while (lcp < lim && kvIds[lcp] === promptIds[lcp]) lcp++;
        /* 再帰層 (ShortConv / Mamba-2 / DeltaNet / RWKV) は途中巻き戻しで内部状態がズレるため分岐時は必ず再計算 */
        if (hasRecurrent && lcp < kvS.pos) lcp = 0;
      }
      let S = null, start = 0;
      if (lcp > 0) { S = kvS; S.pos = lcp; S.steering = steering || null; start = lcp; }
      else { S = session(M, { kvQuant: kvQuant, attentionSink: attentionSink, steering: steering || null }); S._resOpts = _resOpts; if (!attentionSink && promptIds.length >= M.ctx) promptIds = promptIds.slice(promptIds.length - M.ctx + 1); }
      if (hasImages) {
        for (let im = 0; im < images.length; im++) {
          const enc = gpu ? await encodeImageAsync(V, images[im], gpu, isAborted) : encodeImage(V, images[im]);
          if (enc && enc.ok && enc.embeddings) {
            for (let e = 0; e < enc.embeddings.length; e++) {
              if (isAborted && isAborted()) return { S: S, promptLen: S.pos, reused: 0, aborted: true };
              stepEmbed(S, enc.embeddings[e], false);
            }
          }
        }
      }
      const _pfCount = promptIds.length - start;
      const _pfT0 = _nowMs();
      let _pfUsedResidentBatch = false;
      if (gpu && !M._lazyLayers && !S.steering && !hasImages && _pfCount > 1 && S.pos + _pfCount <= M.ctx && typeof gpu.initResident === 'function' && typeof gpu.prefillResidentAsync === 'function') {
        if (S._gpuRes === undefined) { S._gpuRes = gpu.initResident(M, S._resOpts || _resOpts); S._gpuResPos = 0; }
        if (S._gpuRes && S.pos < S._gpuResPos) S._gpuResPos = S.pos;
        if (S._gpuRes && S.pos === S._gpuResPos) {
          try {
            const D = M.D, needX = _pfCount * D;
            if (!S._pfX || S._pfX.length < needX) S._pfX = new Float32Array(needX);
            const hasPle = M.pleDim > 0 && M.pleProj && (M.pleReadRow || M.pleE);
            const pleTot = hasPle ? M.L * M.pleDim : 0;
            let pleFlat = null;
            if (hasPle) {
              const needP = _pfCount * pleTot;
              if (!S._pfPle || S._pfPle.length < needP) S._pfPle = new Float32Array(needP);
              pleFlat = S._pfPle;
            }
            const embSc = (M.embScale && M.embScale !== 1) ? M.embScale : 1;
            for (let k = 0; k < _pfCount; k++) {
              const tid = promptIds[start + k];
              if (M.E && M.E._readRow) await M.E._readRow(tid, S.x);
              else rowOf(M.E, tid, S.x);
              const baseX = k * D;
              if (embSc !== 1) { for (let i = 0; i < D; i++) { S.x[i] *= embSc; S._pfX[baseX + i] = S.x[i]; } }
              else { for (let i = 0; i < D; i++) S._pfX[baseX + i] = S.x[i]; }
              if (hasPle) {
                const tv = S._pleTok || (S._pleTok = new Float64Array(pleTot));
                if (M.pleReadRow) await M.pleReadRow(tid, tv); else rowOf(M.pleE, tid, tv);
                const srcP = S._gpuRes.hasGpuPle ? tv : (() => { const pv = S.ple || (S.ple = new Float64Array(pleTot)); _finishPle(M, tv, S.x, pv); return pv; })();
                const baseP = k * pleTot;
                for (let i = 0; i < pleTot; i++) pleFlat[baseP + i] = srcP[i];
              }
            }
            const r = await gpu.prefillResidentAsync(S._gpuRes, S._pfX, S.pos, _pfCount, true, false, S.logits, pleFlat);
            if (r && r.ok) {
              S.pos += _pfCount;
              S.seen = (S.seen || 0) + _pfCount;
              S._gpuResPos = S.pos;
              _pfUsedResidentBatch = true;
            } else {
              S._gpuRes.destroy(); S._gpuRes = null;
            }
          } catch (e) {
            try { if (S._gpuRes) S._gpuRes.destroy(); } catch (_) {}
            S._gpuRes = null;
          }
        }
      }
      if (!_pfUsedResidentBatch) {
        if (M._lazyLayers && !M.hcCount && !M.q4Ple && _pfCount > 1 && S.pos + _pfCount <= M.ctx) {
          const ok = await prefillLazyBatch(S, promptIds, start, gpu, isAborted, onPrefillProgress);
          if (!ok || (isAborted && isAborted())) return { S: S, promptLen: S.pos, reused: lcp, aborted: true };
        } else {
          for (let i = start; i < promptIds.length; i++) {
            if (isAborted && isAborted()) return { S: S, promptLen: i, reused: lcp, aborted: true };
            await stepAsync(S, promptIds[i], i === promptIds.length - 1, gpu, isAborted);
          }
        }
      }
      prof.prefillTokens = _pfCount;
      prof.prefillMs = _nowMs() - _pfT0;
      prof.prefillBatched = _pfUsedResidentBatch;
      prof.decodeTokens = 0;
      prof.decodeMs = 0;
      prof.resident = !!S._gpuRes;
      prof.hasBatch4 = !!(S._gpuRes && S._gpuRes.hasBatch4);
      kvS = S; kvIds = hasImages ? [] : promptIds.slice();
      return { S: S, promptLen: S.pos, reused: lcp, aborted: false };
    };
    const mkStop = (req) => {
      const eos = M && M.tok && M.tok.sp && M.tok.sp.EOS !== undefined ? M.tok.sp.EOS : 2;
      const stopIds = Array.isArray(req.stop_token_ids) ? req.stop_token_ids : [eos];
      const stopSet = new Set(stopIds);
      const stopStrs = typeof req.stop === 'string' ? [req.stop] : Array.isArray(req.stop) ? req.stop : [];
      return { stopSet: stopSet, stopStrs: stopStrs };
    };
    eng.chat = {
      completions: {
        create: (req) => {
          req = req || {};
          if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
          const myAbortGen = abortGen;
          const sig = req.signal || null;
          const isAborted = () => (myAbortGen !== abortGen) || !!(sig && sig.aborted);
          const tools = Array.isArray(req.tools) && req.tools.length ? req.tools : null;
          let msgsIn = Array.isArray(req.messages) ? req.messages.slice() : [];
          if (tools) {
            const toolSpec = tools.map((t) => {
              const fn = (t && t.function) || t || {};
              return { name: fn.name || '', description: fn.description || '', parameters: fn.parameters || {} };
            });
            const toolSys = 'You may call functions by outputting <tool_call>{"name":"...","arguments":{...}}</tool_call>. Available tools: ' + JSON.stringify(toolSpec);
            msgsIn = [{ role: 'system', content: toolSys }].concat(msgsIn);
          }
          const promptIds = formatChat(M, msgsIn, opt.formatPrompt || req.formatPrompt);
          const maxTok = Math.max(1, req.max_tokens || req.max || 128);
          const temp = req.temperature !== undefined ? req.temperature : (req.temp !== undefined ? req.temp : 0.7);
          const topk = req.top_k !== undefined ? req.top_k : (req.topk !== undefined ? req.topk : 40);
          const topP = req.top_p !== undefined ? req.top_p : (req.topP !== undefined ? req.topP : 1);
          const repPenalty = req.repetition_penalty !== undefined ? req.repetition_penalty : (req.repPenalty !== undefined ? req.repPenalty : 1);
          const repWindow = req.repeat_last_n || 64;
          const rng = rng32(req.seed !== undefined ? req.seed : 1);
          const { stopSet, stopStrs } = mkStop(req);
          const jsonMode = !!(req.response_format && (req.response_format.type === 'json_object' || req.response_format.type === 'json_schema'));
          const jsonSchema = (req.response_format && req.response_format.type === 'json_schema')
            ? ((req.response_format.json_schema && (req.response_format.json_schema.schema || req.response_format.json_schema)) || null)
            : null;
          if (jsonSchema) {
            const supCheck = _checkSchemaSupported(jsonSchema, '$');
            if (!supCheck.ok) throw new Error('NanoJSLLM: ' + supCheck.error);
          }
          let tokStrs = null;
          if (jsonMode) {
            if (!M._tokStrs) {
              M._tokStrs = new Array(M.V);
              for (let ti = 0; ti < M.V; ti++) M._tokStrs[ti] = M.tok.decode([ti]);
            }
            tokStrs = M._tokStrs;
          }
          const cid = 'nanojsllm-' + Date.now().toString(36), modelName = M.name || 'nanojsllm';
          const outIds = []; let prevText = '', finishReason = null, prep = null, S = null;

          const jsonBan = jsonMode ? new Uint8Array(M.V) : null;
          const buildJsonBan = () => {
            const ban = jsonBan;
            ban.fill(0);
            let allowed = 0;
            const nearEnd = outIds.length >= maxTok - 5;
            const lastWs = prevText.length > 0 && /\s$/.test(prevText);
            let forceCloseRe = null;
            if (nearEnd && prevText.length > 0) {
              const curSt = isJsonPrefix(prevText);
              if (curSt.inStr) forceCloseRe = /^"$/;
              else if (isJsonPrefix(prevText + '}').valid) forceCloseRe = /^\}$/;
              else if (isJsonPrefix(prevText + ']').valid) forceCloseRe = /^\]$/;
              else if (isJsonPrefix(prevText + ':').valid) forceCloseRe = /^:$/;
              else if (isJsonPrefix(prevText + '0').valid) forceCloseRe = /^[0-9]$/;
              else if (isJsonPrefix(prevText + 'true').valid) forceCloseRe = /^true$/;
            }
            for (let ti = 0; ti < M.V; ti++) {
              if (stopSet.has(ti)) { ban[ti] = 1; continue; }
              const piece = tokStrs[ti];
              if (!piece || piece.includes('\ufffd')) { ban[ti] = 1; continue; }
              if (prevText.length === 0 && !piece.startsWith('{')) { ban[ti] = 1; continue; }
              if (lastWs && /^\s/.test(piece)) { ban[ti] = 1; continue; }
              if (/[\r\n\t]/.test(piece)) { ban[ti] = 1; continue; }
              if (forceCloseRe && !forceCloseRe.test(piece)) { ban[ti] = 1; continue; }
              const st = isJsonPrefix(prevText + piece);
              if (!st.valid) { ban[ti] = 1; continue; }
              allowed++;
            }
            if (allowed === 0) {
              ban.fill(1);
              for (let ti = 0; ti < M.V; ti++) {
                const piece = tokStrs[ti];
                if (piece && !piece.includes('\ufffd') && isJsonPrefix(prevText + piece).valid) { ban[ti] = 0; allowed++; }
              }
            }
            return allowed > 0 ? ban : null;
          };

          const maxStopLen = stopStrs.reduce((m2, ss) => Math.max(m2, ss.length), 0);
          const canGpuArgmax = !(Number.isFinite(temp) && temp > 0) && !jsonMode && !req.ban && !(repPenalty > 1);
          let emittedLen = 0, fullClean = '';
          const nextStep = async () => {
            if (isAborted()) { finishReason = 'abort'; return null; }
            if (jsonMode && prevText.length > 0 && isJsonPrefix(prevText).complete) { finishReason = 'stop'; return null; }
            if (outIds.length >= maxTok) { finishReason = 'length'; return null; }
            if (S.pos >= M.ctx && !(S.sink > 0)) { finishReason = 'length'; return null; }
            const banMask = jsonMode ? buildJsonBan() : (req.ban || null);
            const tokId = (canGpuArgmax && S._gpuArgmax !== undefined && S._gpuArgmax >= 0)
              ? S._gpuArgmax
              : pick(S.logits, temp, topk, rng, banMask, { topP: topP, repPenalty: repPenalty, recentIds: outIds, repWindow: repWindow });
            if (stopSet.has(tokId)) { finishReason = 'stop'; return null; }
            outIds.push(tokId);
            const _dT0 = _nowMs();
            const ok = await stepAsync(S, tokId, outIds.length < maxTok && (S.pos < M.ctx || S.sink > 0), gpu, isAborted, canGpuArgmax);
            prof.decodeTokens++;
            prof.decodeMs += _nowMs() - _dT0;
            prof.resident = !!S._gpuRes;
            if (ok) kvIds.push(tokId);
            const fullText = M.tok.decode(outIds);
            prevText = fullText;
            fullClean = fullText;
            let hitStop = false;
            for (const ss of stopStrs) {
              const idx = fullClean.indexOf(ss);
              if (idx >= 0) { fullClean = fullClean.slice(0, idx); finishReason = 'stop'; hitStop = true; }
            }
            if (!hitStop && jsonMode && isJsonPrefix(fullText).complete) finishReason = 'stop';
            if (!ok && !finishReason) finishReason = 'length';
            /* ストリーム時は停止文字列の候補長 (maxStopLen - 1) 分だけ末尾を一時保留して通常回答と完全一致させる */
            const safeEnd = (finishReason || maxStopLen <= 1) ? fullClean.length : Math.max(emittedLen, fullClean.length - (maxStopLen - 1));
            const delta = fullClean.slice(emittedLen, safeEnd);
            emittedLen = safeEnd;
            return delta;
          };

          const verifySchemaOrThrow = (content) => {
            if (!jsonSchema || finishReason === 'abort') return;
            let parsedObj;
            try { parsedObj = JSON.parse(content); } catch (e) { throw new Error('NanoJSLLM: json_schema violation: output is not valid JSON'); }
            const v = validateJsonSchema(parsedObj, jsonSchema);
            if (!v.ok) throw new Error('NanoJSLLM: json_schema violation: ' + v.error);
          };

          const steering = req.steering || opt.steering || null;
          const images = Array.isArray(req.images) ? req.images : null;
          if (req.stream) {
            return {
              [Symbol.asyncIterator]: async function* () {
                const release = await acquireLock();
                try {
                  if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
                  prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress);
                  if (prep && prep.aborted) { finishReason = 'abort'; }
                  else {
                    S = prep.S;
                    while (!finishReason) {
                      const delta = await nextStep();
                      if (delta !== null && delta.length > 0) {
                        yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { content: delta }, finish_reason: null }] };
                      }
                      await new Promise((r) => deferTick(r));
                    }
                    if (emittedLen < fullClean.length) {
                      const rem = fullClean.slice(emittedLen);
                      emittedLen = fullClean.length;
                      if (rem.length > 0) yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { content: rem }, finish_reason: null }] };
                    }
                  }
                  if (jsonSchema && finishReason !== 'abort') verifySchemaOrThrow(fullClean);
                  const streamToolCalls = tools ? parseToolCalls(fullClean, tools) : [];
                  if (streamToolCalls.length) {
                    yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: { tool_calls: streamToolCalls }, finish_reason: 'tool_calls' }] };
                  } else {
                    yield { id: cid, object: 'chat.completion.chunk', model: modelName, choices: [{ index: 0, delta: {}, finish_reason: finishReason || 'stop' }] };
                  }
                } finally {
                  release();
                }
              }
            };
          }

          return (async () => {
            const release = await acquireLock();
            try {
              if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
              prep = await prepareSession(promptIds, isAborted, steering, images, req.onPrefillProgress);
              if (prep && prep.aborted) { finishReason = 'abort'; }
              else {
                S = prep.S;
                while (!finishReason) await nextStep();
              }
              let content = M.tok.decode(outIds);
              for (const ss of stopStrs) { const idx = content.indexOf(ss); if (idx >= 0) content = content.slice(0, idx); }
              verifySchemaOrThrow(content);
              const toolCalls = tools ? parseToolCalls(content, tools) : [];
              const msgOut = toolCalls.length
                ? { role: 'assistant', content: null, tool_calls: toolCalls }
                : { role: 'assistant', content: content };
              return {
                id: cid, object: 'chat.completion', model: modelName,
                choices: [{ index: 0, message: msgOut, finish_reason: toolCalls.length ? 'tool_calls' : (finishReason || 'stop') }],
                usage: { prompt_tokens: prep.promptLen, completion_tokens: outIds.length, total_tokens: prep.promptLen + outIds.length, cached_prefix_tokens: prep.reused }
              };
            } finally {
              release();
            }
          })();
        }
      }
    };
    eng.embeddings = {
      create: async (req) => {
        const release = await acquireLock();
        try {
          req = req || {};
          if (!M || !M.ok) throw new Error('NanoJSLLM: model not loaded');
          const inputs = Array.isArray(req.input) ? req.input : [req.input !== undefined ? req.input : ''];
          const data = [];
          let totalTok = 0;
          for (let idx = 0; idx < inputs.length; idx++) {
            const text = String(inputs[idx] || '');
            const enc = M.tok.encode(text);
            const bos = M.tok.sp && M.tok.sp.BOS !== undefined ? [M.tok.sp.BOS] : [];
            let ids = bos.concat(enc);
            if (!ids.length) ids = [1];
            if (ids.length > M.ctx) ids = ids.slice(0, M.ctx);
            totalTok += ids.length;
            if (M.bidirectional) {
              const br = encodeBert(M, ids);
              const emb = new Array(M.D);
              for (let d = 0; d < M.D; d++) emb[d] = +br.embedding[d].toFixed(6);
              data.push({ object: 'embedding', index: idx, embedding: emb });
              continue;
            }
            const S = session(M, { kvQuant: kvQuant });
            const mean = new Float64Array(M.D);
            for (let i = 0; i < ids.length; i++) {
              await stepAsync(S, ids[i], false, gpu);
              rms(S.x, M.nf, M.eps, S.h);
              for (let d = 0; d < M.D; d++) mean[d] += S.h[d];
            }
            zeroizeSession(S);
            const invN = 1 / ids.length;
            let normSq = 0;
            for (let d = 0; d < M.D; d++) { mean[d] *= invN; normSq += mean[d] * mean[d]; }
            const invNorm = normSq > 1e-12 ? 1 / Math.sqrt(normSq) : 1;
            const emb = new Array(M.D);
            for (let d = 0; d < M.D; d++) emb[d] = +(mean[d] * invNorm).toFixed(6);
            data.push({ object: 'embedding', index: idx, embedding: emb });
          }
          return { object: 'list', data: data, model: M.name || 'nanojsllm', usage: { prompt_tokens: totalTok, total_tokens: totalTok } };
        } finally {
          release();
        }
      }
    };
    eng.model = () => M;
    return eng;
  };

  /* ---- 二重走査なし・絶対バックアップ付き高度モデル編集エンジン ---- */
  const openEditor = (src) => {
    const parsed = (src && typeof src === 'object' && src.ok === true && src.by && src.u8) ? src : parse(src);
    if (!parsed || !parsed.ok) return bad((parsed && parsed.why) || 'parse');
    const origU8 = parsed.u8;
    const origCrc = crc32(origU8);
    const cloneMeta = (md) => {
      const o = Object.create(null);
      for (const k of Object.keys(md || {})) {
        const v = md[k];
        if (Array.isArray(v)) o[k] = v.slice();
        else if (ArrayBuffer.isView(v)) o[k] = new v.constructor(v);
        else o[k] = v;
      }
      return o;
    };
    const cloneEntry = (e) => ({ name: e.name, dtype: e.dtype, shape: e.shape.slice(), n: e.n, off: e.off, nbytes: e.nbytes, run: e.run, srcOff: e.srcOff, _u8: e._u8, f32: e.f32, raw: e.raw, dirty: e.dirty });
    const makeOrigState = () => {
      const ts = parsed.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, off: t.off, nbytes: t.nbytes, run: t.run, srcOff: t.off, _u8: t._u8 || origU8, f32: null, raw: null, dirty: false }));
      const by = Object.create(null);
      for (let i = 0; i < ts.length; i++) by[ts[i].name] = ts[i];
      return { kind: parsed.kind, meta: cloneMeta(parsed.meta), tensors: ts, by: by };
    };
    let st = makeOrigState();
    const undoStack = [], redoStack = [];
    const snap = () => ({ kind: st.kind, meta: cloneMeta(st.meta), tensors: st.tensors.map(cloneEntry) });
    const restoreSnap = (sn) => {
      const ts = sn.tensors.map(cloneEntry), by = Object.create(null);
      for (let i = 0; i < ts.length; i++) by[ts[i].name] = ts[i];
      st = { kind: sn.kind, meta: cloneMeta(sn.meta), tensors: ts, by: by };
    };
    const pushUndo = () => { undoStack.push(snap()); if (undoStack.length > 32) undoStack.shift(); redoStack.length = 0; };
    const getF32 = (t) => {
      if (t.f32) return t.f32;
      if (t.raw) return toF32({ u8: t.raw, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: 0, nbytes: t.raw.length, run: !!TY[t.dtype].run } } }, 'x');
      if (t.srcOff >= 0) return toF32({ u8: t._u8 || origU8, by: { x: { name: 'x', dtype: t.dtype, shape: t.shape, n: t.n, off: t.srcOff, nbytes: t.nbytes, run: t.run } } }, 'x');
      return null;
    };
    let TE = null;
    try { if (typeof TextEncoder === 'function') TE = new TextEncoder(); } catch (e) { TE = null; }
    const utf8BytesOf = (s) => TE ? TE.encode(String(s)) : new Uint8Array(u8of(String(s)));

    const isSafeKey = (k) => typeof k === 'string' && k.length > 0 && k.length <= LIM.name && k !== '__proto__' && k !== 'constructor' && k !== 'prototype';
    let lastLoRAAdapter = null;
    const ed = {
      ok: true,
      verifyBackup: () => { const cur = crc32(origU8); return { ok: cur === origCrc, crc32: cur, expected: origCrc, bytes: origU8.length }; },
      backup: () => ({ u8: origU8.slice(), crc32: origCrc, bytes: origU8.length, kind: parsed.kind }),
      restoreBackup: () => { if (crc32(origU8) !== origCrc) return false; pushUndo(); st = makeOrigState(); return true; },
      canUndo: () => undoStack.length > 0,
      canRedo: () => redoStack.length > 0,
      undo: () => { if (!undoStack.length) return false; redoStack.push(snap()); restoreSnap(undoStack.pop()); return true; },
      redo: () => { if (!redoStack.length) return false; undoStack.push(snap()); restoreSnap(redoStack.pop()); return true; },
      state: () => ({ kind: st.kind, meta: st.meta, tensors: st.tensors.map((t) => ({ name: t.name, dtype: t.dtype, shape: t.shape.slice(), n: t.n, nbytes: t.nbytes, run: t.run, dirty: t.dirty })), dirtyCount: st.tensors.filter((t) => t.dirty).length, origCrc: origCrc, origBytes: origU8.length }),
      stats: (name) => {
        const t = st.by[name]; if (!t) return null;
        const f = getF32(t); if (!f) return null;
        let mn = Infinity, mx = -Infinity, sum = 0, sq = 0, zeros = 0, nans = 0, infs = 0;
        for (let i = 0; i < f.length; i++) {
          const v = f[i];
          if (Number.isNaN(v)) { nans++; continue; }
          if (!isFinite(v)) { infs++; continue; }
          if (v < mn) mn = v;
          if (v > mx) mx = v;
          if (v === 0) zeros++;
          sum += v; sq += v * v;
        }
        const valid = f.length - nans - infs;
        const hist = new Array(16).fill(0);
        if (valid > 0 && mx > mn) {
          const inv = 15.9999 / (mx - mn);
          for (let i = 0; i < f.length; i++) { const v = f[i]; if (isFinite(v)) hist[(v - mn) * inv | 0]++; }
        } else if (valid > 0) hist[0] = valid;
        return { n: f.length, dtype: t.dtype, shape: t.shape.slice(), min: valid ? mn : 0, max: valid ? mx : 0, mean: valid ? sum / valid : 0, rms: valid ? Math.sqrt(sq / valid) : 0, l2: Math.sqrt(sq), sparsity: f.length ? zeros / f.length : 0, nanCount: nans, infCount: infs, hist: hist };
      },
      setMeta: (k, v) => { if (!isSafeKey(k)) return false; pushUndo(); st.meta[k] = v; return true; },
      deleteMeta: (k) => { if (!isSafeKey(k) || !(k in st.meta)) return false; pushUndo(); delete st.meta[k]; return true; },
      renameTensor: (oldName, newName) => {
        if (!isSafeKey(oldName) || !isSafeKey(newName) || oldName === newName || !st.by[oldName] || st.by[newName]) return false;
        pushUndo();
        const t = st.by[oldName]; delete st.by[oldName]; t.name = newName; t.dirty = true; st.by[newName] = t;
        return true;
      },
      deleteTensor: (name) => {
        const t = st.by[name]; if (!t) return false;
        pushUndo(); delete st.by[name];
        st.tensors = st.tensors.filter((x) => x.name !== name);
        return true;
      },
      cloneTensor: (srcName, dstName) => {
        const t = st.by[srcName]; if (!t || !isSafeKey(dstName) || st.by[dstName]) return false;
        pushUndo();
        const cp = cloneEntry(t); cp.name = dstName; cp.dirty = true;
        if (t.f32) cp.f32 = Float32Array.from(t.f32);
        else if (t.raw) cp.raw = Uint8Array.from(t.raw);
        else cp.raw = (t._u8 || origU8).slice(t.srcOff, t.srcOff + t.nbytes);
        st.tensors.push(cp); st.by[dstName] = cp;
        return true;
      },
      stripLayer: (idx) => {
        const pfx = 'blk.' + idx + '.';
        const rem = st.tensors.filter((t) => !t.name.startsWith(pfx));
        if (rem.length === st.tensors.length) return 0;
        const removed = st.tensors.length - rem.length;
        pushUndo();
        st.tensors = rem; st.by = Object.create(null);
        for (const t of st.tensors) {
          const m = /^blk\.(\d+)\.(.+)$/.exec(t.name);
          if (m) {
            const bi = Number(m[1]);
            if (bi > idx) { t.name = 'blk.' + (bi - 1) + '.' + m[2]; t.dirty = true; }
          }
          st.by[t.name] = t;
        }
        if ('llama.block_count' in st.meta) {
          let maxL = 0;
          for (const t of st.tensors) { const m = /^blk\.(\d+)\./.exec(t.name); if (m) maxL = Math.max(maxL, Number(m[1]) + 1); }
          st.meta['llama.block_count'] = maxL;
        }
        return removed;
      },
      transformTensor: (name, op) => {
        const t = st.by[name]; if (!t) return bad('missing');
        const srcF = getF32(t); if (!srcF) return bad('dtype');
        pushUndo();
        const out = Float32Array.from(srcF);
        op = op || {};
        if (op.sanitize) {
          let sum = 0, vc = 0;
          for (let i = 0; i < out.length; i++) if (isFinite(out[i])) { sum += out[i]; vc++; }
          const fill = op.sanitize === 'mean' && vc ? sum / vc : 0;
          for (let i = 0; i < out.length; i++) if (!isFinite(out[i])) out[i] = fill;
        }
        if (typeof op.scale === 'number' && op.scale !== 1) for (let i = 0; i < out.length; i++) out[i] *= op.scale;
        if (typeof op.bias === 'number' && op.bias !== 0) for (let i = 0; i < out.length; i++) out[i] += op.bias;
        if (typeof op.clampMin === 'number' || typeof op.clampMax === 'number') {
          const lo = typeof op.clampMin === 'number' ? op.clampMin : -Infinity;
          const hi = typeof op.clampMax === 'number' ? op.clampMax : Infinity;
          for (let i = 0; i < out.length; i++) { if (out[i] < lo) out[i] = lo; else if (out[i] > hi) out[i] = hi; }
        }
        if (typeof op.pruneThreshold === 'number' && op.pruneThreshold > 0) {
          const th = op.pruneThreshold;
          for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) < th) out[i] = 0;
        }
        if (typeof op.prunePercent === 'number' && op.prunePercent > 0 && op.prunePercent < 100) {
          const mags = new Float32Array(out.length);
          for (let i = 0; i < out.length; i++) mags[i] = Math.abs(out[i]);
          mags.sort();
          const th = mags[Math.min(out.length - 1, Math.floor((out.length * op.prunePercent) / 100))];
          for (let i = 0; i < out.length; i++) if (Math.abs(out[i]) <= th) out[i] = 0;
        }
        if (typeof op.noise === 'number' && op.noise > 0) {
          const rng = rng32(op.seed || 42), ep = op.noise;
          for (let i = 0; i < out.length; i++) out[i] += (rng() * 2 - 1) * ep;
        }
        const targetTy = op.dtype && encodeCheck(op.dtype, t.shape) ? op.dtype : (TY[t.dtype] && encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32');
        t.dtype = targetTy;
        t.nbytes = bytesOf(targetTy, t.shape, t.n);
        t.f32 = out; t.raw = null; t.run = true; t.dirty = true;
        return { ok: true, name: name, dtype: t.dtype, nbytes: t.nbytes };
      },
      requantize: (dtype, opt) => {
        opt = opt || {};
        if (!['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0'].includes(dtype)) return bad('dtype');
        const only2D = opt.only2D !== false;
        const nameSet = Array.isArray(opt.names) ? new Set(opt.names) : null;
        let changed = 0;
        pushUndo();
        for (const t of st.tensors) {
          if (nameSet && !nameSet.has(t.name)) continue;
          if (!nameSet && only2D && t.shape.length < 2) continue;
          if (!encodeCheck(dtype, t.shape)) continue;
          const f = getF32(t); if (!f) continue;
          const nb = bytesOf(dtype, t.shape, t.n);
          if (nb < 0) continue;
          t.dtype = dtype; t.nbytes = nb; t.f32 = Float32Array.from(f); t.raw = null; t.run = true; t.dirty = true;
          changed++;
        }
        if (!changed) { undoStack.pop(); return { ok: true, changed: 0 }; }
        return { ok: true, changed: changed };
      },
      mergeWith: (otherSrc, opt) => {
        opt = opt || {};
        const other = (otherSrc && otherSrc.ok && otherSrc.by && otherSrc.u8) ? otherSrc : parse(otherSrc);
        if (!other || !other.ok) return bad('other');
        const alpha = typeof opt.alpha === 'number' ? Math.max(0, Math.min(1, opt.alpha)) : 0.5;
        const mode = (opt.mode === 'slerp' || opt.mode === 'ties' || opt.mode === 'dare') ? opt.mode : 'linear';
        const density = typeof opt.density === 'number' ? Math.max(0.05, Math.min(1, opt.density)) : 0.7;
        const skip1D = !!opt.skip1D;
        const dareRng = mode === 'dare' ? rng32(opt.seed || 42) : null;
        pushUndo();
        let merged = 0;
        const shapeEq = (a, b) => Array.isArray(a) && Array.isArray(b) && a.length === b.length && a.every((v, i) => v === b[i]);
        for (const t of st.tensors) {
          if (skip1D && t.shape.length < 2) continue;
          const ob = other.by[t.name];
          if (!ob || ob.n !== t.n || !shapeEq(t.shape, ob.shape)) continue;
          const fa = getF32(t), fb = toF32(other, ob);
          if (!fa || !fb) continue;
          const out = new Float32Array(t.n);
          if (mode === 'slerp') {
            let na = 0, nb = 0, dot = 0;
            for (let i = 0; i < t.n; i++) { na += fa[i] * fa[i]; nb += fb[i] * fb[i]; dot += fa[i] * fb[i]; }
            na = Math.sqrt(na); nb = Math.sqrt(nb);
            if (na > 1e-12 && nb > 1e-12) {
              let cosT = Math.max(-1, Math.min(1, dot / (na * nb)));
              if (cosT > 0.9995) {
                for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
              } else {
                const theta = Math.acos(cosT), sinT = Math.sin(theta);
                const w0 = Math.sin((1 - alpha) * theta) / sinT, w1 = Math.sin(alpha * theta) / sinT;
                const mag = na * (1 - alpha) + nb * alpha;
                for (let i = 0; i < t.n; i++) out[i] = (fa[i] / na * w0 + fb[i] / nb * w1) * mag;
              }
            } else {
              for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
            }
          } else if (mode === 'ties') {
            /* TIES-Merging: Trim bottom (1-density) magnitudes, Elect weighted sign, Disjoint merge */
            const magsA = new Float32Array(t.n), magsB = new Float32Array(t.n);
            for (let i = 0; i < t.n; i++) { magsA[i] = Math.abs(fa[i]); magsB[i] = Math.abs(fb[i]); }
            magsA.sort(); magsB.sort();
            const cutIdx = Math.min(t.n - 1, Math.floor(t.n * (1 - density)));
            const thA = density < 1 ? magsA[cutIdx] : 0, thB = density < 1 ? magsB[cutIdx] : 0;
            const wA = 1 - alpha, wB = alpha;
            for (let i = 0; i < t.n; i++) {
              const va = Math.abs(fa[i]) >= thA ? fa[i] : 0;
              const vb = Math.abs(fb[i]) >= thB ? fb[i] : 0;
              const elected = va * wA + vb * wB >= 0 ? 1 : -1;
              let num = 0, den = 0;
              if (va !== 0 && (va > 0 ? 1 : -1) === elected) { num += va * wA; den += wA; }
              if (vb !== 0 && (vb > 0 ? 1 : -1) === elected) { num += vb * wB; den += wB; }
              out[i] = den > 0 ? num / den : (fa[i] * wA + fb[i] * wB);
            }
          } else if (mode === 'dare') {
            /* DARE: Drop (1-density) of delta (fb - fa) randomly, rescale surviving deltas by 1/density */
            const invD = 1 / density;
            for (let i = 0; i < t.n; i++) {
              const delta = fb[i] - fa[i];
              out[i] = dareRng() < density ? (fa[i] + alpha * delta * invD) : fa[i];
            }
          } else {
            for (let i = 0; i < t.n; i++) out[i] = fa[i] * (1 - alpha) + fb[i] * alpha;
          }
          const targetTy = encodeCheck(t.dtype, t.shape) ? t.dtype : 'F32';
          t.dtype = targetTy; t.nbytes = bytesOf(targetTy, t.shape, t.n);
          t.f32 = out; t.raw = null; t.run = true; t.dirty = true;
          merged++;
        }
        if (!merged) undoStack.pop();
        return { ok: true, merged: merged, mode: mode, alpha: alpha, density: density };
      },
      appendLayersFrom: (otherSrc, layerIndices) => {
        const other = (otherSrc && otherSrc.ok && otherSrc.by && otherSrc.u8) ? otherSrc : parse(otherSrc);
        if (!other || !other.ok) return bad('other');
        const idxs = Array.isArray(layerIndices) && layerIndices.length ? layerIndices : [0];
        let curL = 0;
        for (const t of st.tensors) { const m = /^blk\.(\d+)\./.exec(t.name); if (m) curL = Math.max(curL, Number(m[1]) + 1); }
        pushUndo();
        let addedLayers = 0;
        for (const srcIdx of idxs) {
          const pfx = 'blk.' + srcIdx + '.';
          const srcTensors = other.tensors.filter((t) => t.name.startsWith(pfx));
          if (!srcTensors.length) continue;
          const dstIdx = curL + addedLayers;
          for (const ot of srcTensors) {
            const dstName = 'blk.' + dstIdx + '.' + ot.name.slice(pfx.length);
            if (st.by[dstName]) continue;
            const srcU8 = ot._u8 || other.u8;
            const rawCopy = srcU8.slice(ot.off, ot.off + ot.nbytes);
            const ent = { name: dstName, dtype: ot.dtype, shape: ot.shape.slice(), n: ot.n, off: 0, nbytes: ot.nbytes, run: ot.run, srcOff: 0, f32: null, raw: rawCopy, dirty: true };
            st.tensors.push(ent);
            st.by[dstName] = ent;
          }
          addedLayers++;
        }
        if (!addedLayers) { undoStack.pop(); return bad('nolayers'); }
        const totalL = curL + addedLayers;
        if ('llama.block_count' in st.meta) st.meta['llama.block_count'] = totalL;
        return { ok: true, addedLayers: addedLayers, totalLayers: totalL };
      },
      finetuneLoRA: async (pairs, opt) => {
        opt = opt || {};
        if (!Array.isArray(pairs) || !pairs.length) return bad('pairs');
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const curExp = ed.exportGGUF();
        if (!curExp.ok) return curExp;
        const curP = parse(curExp.u8);
        const M = curP.ok ? load(curP) : curP;
        if (!M || !M.ok) return bad((M && M.why) || 'load');

        const D = M.D, FF = M.FF, V = M.V, L = M.L, kvD = M.kvDim || D, hd = M.hd, gqa = (M.H / (M.H_kv || M.H)) | 0;
        const rank = Math.max(1, Math.min(32, opt.rank || 4));
        const alpha = typeof opt.alpha === 'number' ? opt.alpha : rank * 2;
        const scale = alpha / rank;
        const lr = typeof opt.lr === 'number' ? opt.lr : 0.02;
        const weightDecay = typeof opt.weightDecay === 'number' ? opt.weightDecay : 0.01;
        const epochs = Math.max(1, Math.min(200, opt.epochs || 35));
        const onStep = typeof opt.onStep === 'function' ? opt.onStep : null;
        const allPairs = Array.isArray(opt.replayPairs) && opt.replayPairs.length ? pairs.concat(opt.replayPairs) : pairs;

        /* Step A: Cache frozen prefix activations right before blk[L-1].ffn_down */
        const cached = [];
        const eosId = (M.tok.sp && M.tok.sp.EOS !== undefined) ? M.tok.sp.EOS : 2;
        for (const item of allPairs) {
          const uTxt = String((item && (item.user !== undefined ? item.user : item.q !== undefined ? item.q : item.prompt)) || '');
          const aTxt = String((item && (item.assistant !== undefined ? item.assistant : item.a !== undefined ? item.a : item.completion)) || '');
          if (!aTxt) continue;
          const uIds = formatChat(M, [{ role: 'user', content: uTxt }]);
          const aIds = M.tok.encode(aTxt).concat([eosId]);
          const seq = uIds.concat(aIds);
          if (seq.length > M.ctx) seq.length = M.ctx;
          const startTargetPos = uIds.length - 1;
          if (startTargetPos < 0 || startTargetPos >= seq.length - 1) continue;
          const S = session(M);
          for (let pos = 0; pos < seq.length - 1; pos++) {
            const id = seq[pos];
            rowOf(M.E, id, S.x);
            for (let l = 0; l < L; l++) {
              const B = M.blk[l];
              rms(S.x, B.n1, M.eps, S.h);
              mv(B.q, S.h, S.q); mv(B.k, S.h, S.k); mv(B.v, S.h, S.v);
              if (B.qb) for (let i = 0; i < D; i++) S.q[i] += B.qb[i];
              if (B.kb) for (let i = 0; i < kvD; i++) S.k[i] += B.kb[i];
              if (B.vb) for (let i = 0; i < kvD; i++) S.v[i] += B.vb[i];
              ropeAt(M, S.q, pos, M.H); ropeAt(M, S.k, pos, M.H_kv || M.H);
              kvWrite(S, l, pos, kvD);
              kvAttn(S, l, pos, M, kvD, hd, gqa);
              mv(B.o, S.a, S.t);
              if (B.ob) for (let i = 0; i < D; i++) S.x[i] += S.t[i] + B.ob[i];
              else for (let i = 0; i < D; i++) S.x[i] += S.t[i];
              rms(S.x, B.n2, M.eps, S.h);
              mv(B.g, S.h, S.g); mv(B.u, S.h, S.u);
              for (let i = 0; i < FF; i++) { const z = S.g[i]; S.g[i] = (z / (1 + Math.exp(-z))) * S.u[i]; }
              mv(B.d, S.g, S.t);
              if (l === L - 1 && pos >= startTargetPos) {
                cached.push({
                  xPre: Float32Array.from(S.x),
                  ffIn: Float32Array.from(S.g),
                  baseDown: Float32Array.from(S.t),
                  target: seq[pos + 1]
                });
              }
              for (let i = 0; i < D; i++) S.x[i] += S.t[i];
            }
            S.pos = pos + 1;
          }
          zeroizeSession(S);
        }
        if (!cached.length) return bad('notokens');

        /* Materialize base output matrix [V, D] as Float32 for fast forward & exact backward */
        const outName = st.by['output.weight'] ? 'output.weight' : 'token_embd.weight';
        const downName = 'blk.' + (L - 1) + '.ffn_down.weight';
        const wOutF32 = getF32(st.by[outName]);
        const wDownF32 = getF32(st.by[downName]);
        if (!wOutF32 || !wDownF32) return bad('weights');

        /* Step B: Initialize LoRA A (Kaiming-like) & B (zeros) + Adam state */
        const rng = rng32(opt.seed || 2026);
        const mkParam = (n, initStd) => {
          const w = new Float32Array(n);
          if (initStd > 0) for (let i = 0; i < n; i++) w[i] = (rng() * 2 - 1) * initStd;
          return { w: w, g: new Float32Array(n), m: new Float32Array(n), v: new Float32Array(n) };
        };
        const Ad = mkParam(rank * FF, 1 / Math.sqrt(FF));
        const Bd = mkParam(D * rank, 0);
        const Ao = mkParam(rank * D, 1 / Math.sqrt(D));
        const Bo = mkParam(V * rank, 0);
        const params = [Ad, Bd, Ao, Bo];
        const adamStep = (stepNum) => {
          const b1 = 0.9, b2 = 0.999, epsA = 1e-8;
          const bc1 = 1 - Math.pow(b1, stepNum), bc2 = 1 - Math.pow(b2, stepNum);
          for (const P of params) {
            const w = P.w, g = P.g, m = P.m, v = P.v;
            for (let i = 0; i < w.length; i++) {
              const gi = g[i];
              m[i] = b1 * m[i] + (1 - b1) * gi;
              v[i] = b2 * v[i] + (1 - b2) * gi * gi;
              w[i] -= lr * ((m[i] / bc1) / (Math.sqrt(v[i] / bc2) + epsA) + weightDecay * w[i]);
              g[i] = 0;
            }
          }
        };

        const hdBuf = new Float32Array(rank), hoBuf = new Float32Array(rank);
        const xFin = new Float32Array(D), hNorm = new Float32Array(D);
        const lg = new Float32Array(V), probs = new Float32Array(V);
        const dHo = new Float32Array(rank), dHNorm = new Float32Array(D), dXFin = new Float32Array(D), dHd = new Float32Array(rank);
        const invTok = 1 / cached.length;
        let initialLoss = 0, finalLoss = 0;

        for (let ep = 1; ep <= epochs; ep++) {
          let totalLoss = 0;
          for (let si = 0; si < cached.length; si++) {
            const ex = cached[si], xPre = ex.xPre, ffIn = ex.ffIn, baseDown = ex.baseDown, target = ex.target;
            /* Forward: LoRA down */
            for (let k = 0; k < rank; k++) {
              let s = 0, o = k * FF;
              for (let f = 0; f < FF; f++) s += Ad.w[o + f] * ffIn[f];
              hdBuf[k] = s;
            }
            for (let d = 0; d < D; d++) {
              let dx = 0, o = d * rank;
              for (let k = 0; k < rank; k++) dx += Bd.w[o + k] * hdBuf[k];
              xFin[d] = xPre[d] + baseDown[d] + scale * dx;
            }
            /* RMSNorm */
            let sq = 0;
            for (let d = 0; d < D; d++) sq += xFin[d] * xFin[d];
            const invR = 1 / Math.sqrt(sq / D + M.eps);
            for (let d = 0; d < D; d++) hNorm[d] = xFin[d] * invR * M.nf[d];
            /* Output projection + LoRA out */
            for (let k = 0; k < rank; k++) {
              let s = 0, o = k * D;
              for (let d = 0; d < D; d++) s += Ao.w[o + d] * hNorm[d];
              hoBuf[k] = s;
            }
            let mx = -Infinity;
            for (let v = 0; v < V; v++) {
              let acc = 0, ow = v * D, ob = v * rank;
              for (let d = 0; d < D; d++) acc += wOutF32[ow + d] * hNorm[d];
              let dl = 0;
              for (let k = 0; k < rank; k++) dl += Bo.w[ob + k] * hoBuf[k];
              const val = acc + scale * dl;
              lg[v] = val;
              if (val > mx) mx = val;
            }
            let z = 0;
            for (let v = 0; v < V; v++) { const e = Math.exp(lg[v] - mx); probs[v] = e; z += e; }
            const invZ = 1 / z;
            const pTgt = Math.max(1e-12, probs[target] * invZ);
            totalLoss += -Math.log(pTgt);

            /* Backward: dLogits = (probs - one_hot) / N */
            dHo.fill(0); dHNorm.fill(0);
            for (let v = 0; v < V; v++) {
              const gLg = (probs[v] * invZ - (v === target ? 1 : 0)) * invTok;
              const ob = v * rank, ow = v * D;
              for (let k = 0; k < rank; k++) {
                Bo.g[ob + k] += scale * gLg * hoBuf[k];
                dHo[k] += scale * gLg * Bo.w[ob + k];
              }
              if (Math.abs(gLg) > 1e-7) {
                for (let d = 0; d < D; d++) dHNorm[d] += gLg * wOutF32[ow + d];
              }
            }
            for (let k = 0; k < rank; k++) {
              const o = k * D, dk = dHo[k];
              for (let d = 0; d < D; d++) {
                Ao.g[o + d] += dk * hNorm[d];
                dHNorm[d] += dk * Ao.w[o + d];
              }
            }
            /* Backward through RMSNorm */
            let dotRx = 0;
            for (let d = 0; d < D; d++) dotRx += dHNorm[d] * M.nf[d] * xFin[d];
            const cR = dotRx * (invR * invR * invR) / D;
            for (let d = 0; d < D; d++) dXFin[d] = dHNorm[d] * M.nf[d] * invR - cR * xFin[d];
            /* Backward through LoRA down */
            dHd.fill(0);
            for (let d = 0; d < D; d++) {
              const ob = d * rank, gd = scale * dXFin[d];
              for (let k = 0; k < rank; k++) {
                Bd.g[ob + k] += gd * hdBuf[k];
                dHd[k] += gd * Bd.w[ob + k];
              }
            }
            for (let k = 0; k < rank; k++) {
              const o = k * FF, dk = dHd[k];
              for (let f = 0; f < FF; f++) Ad.g[o + f] += dk * ffIn[f];
            }
          }
          const avgLoss = totalLoss * invTok;
          if (ep === 1) initialLoss = avgLoss;
          finalLoss = avgLoss;
          adamStep(ep);
          if (onStep) onStep({ epoch: ep, epochs: epochs, loss: avgLoss, ms: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0 });
          if (ep % 3 === 0) await new Promise((r) => deferTick(r));
        }

        const adapter = {
          format: 'nanojsllm-lora-v1',
          name: String(opt.name || 'adapter'),
          baseModel: String(st.meta['general.name'] || st.meta.name || ''),
          rank: rank, alpha: alpha, scale: scale,
          layer: L - 1, D: D, FF: FF, V: V,
          downName: downName,
          Ad: Array.from(Ad.w), Bd: Array.from(Bd.w),
          Ao: Array.from(Ao.w), Bo: Array.from(Bo.w)
        };
        lastLoRAAdapter = adapter;

        /* Step C: Merge LoRA deltas back into editor tensors (with full Undo support) */
        if (opt.merge !== false) {
          pushUndo();
          const tDown = st.by[downName];
          const mergedDown = Float32Array.from(wDownF32);
          for (let d = 0; d < D; d++) {
            const ob = d * rank, ow = d * FF;
            for (let k = 0; k < rank; k++) {
              const bVal = scale * Bd.w[ob + k], oa = k * FF;
              for (let f = 0; f < FF; f++) mergedDown[ow + f] += bVal * Ad.w[oa + f];
            }
          }
          const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
          tDown.dtype = dTy; tDown.nbytes = bytesOf(dTy, tDown.shape, tDown.n);
          tDown.f32 = mergedDown; tDown.raw = null; tDown.run = true; tDown.dirty = true;

          const mergedOut = Float32Array.from(wOutF32);
          for (let v = 0; v < V; v++) {
            const ob = v * rank, ow = v * D;
            for (let k = 0; k < rank; k++) {
              const bVal = scale * Bo.w[ob + k], oa = k * D;
              for (let d = 0; d < D; d++) mergedOut[ow + d] += bVal * Ao.w[oa + d];
            }
          }
          if (st.by['output.weight']) {
            const tOut = st.by['output.weight'];
            const oTy = encodeCheck(tOut.dtype, tOut.shape) ? tOut.dtype : 'F32';
            tOut.dtype = oTy; tOut.nbytes = bytesOf(oTy, tOut.shape, tOut.n);
            tOut.f32 = mergedOut; tOut.raw = null; tOut.run = true; tOut.dirty = true;
          } else {
            const tEmb = st.by['token_embd.weight'];
            const oTy = encodeCheck(tEmb.dtype, [V, D]) ? tEmb.dtype : 'F32';
            const newOut = { name: 'output.weight', dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: bytesOf(oTy, [V, D], V * D), run: true, srcOff: 0, f32: mergedOut, raw: null, dirty: true };
            st.tensors.push(newOut);
            st.by['output.weight'] = newOut;
          }
        }

        const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
        const adapterBytes = (Ad.w.length + Bd.w.length + Ao.w.length + Bo.w.length) * 4;
        return { ok: true, initialLoss: +initialLoss.toFixed(4), finalLoss: +finalLoss.toFixed(4), epochs: epochs, rank: rank, tokens: cached.length, ms: +ms.toFixed(1), adapter: adapter, adapterBytes: adapterBytes };
      },
      exportLoRA: (adapterIn) => {
        const ad = adapterIn || lastLoRAAdapter;
        if (!ad || ad.format !== 'nanojsllm-lora-v1') return bad('no_adapter');
        const json = JSON.stringify(ad);
        const u8 = utf8BytesOf(json);
        return { ok: true, u8: u8, json: json, bytes: u8.length, name: ad.name, rank: ad.rank };
      },
      applyLoRA: (adapterSrc, opt) => {
        opt = opt || {};
        let ad = adapterSrc;
        try {
          if (ad instanceof Uint8Array || ad instanceof ArrayBuffer || ArrayBuffer.isView(ad)) {
            const u8 = ad instanceof Uint8Array ? ad : (ad instanceof ArrayBuffer ? new Uint8Array(ad) : new Uint8Array(ad.buffer, ad.byteOffset, ad.byteLength));
            ad = JSON.parse(utf8Soft(u8).s);
          } else if (typeof ad === 'string') {
            ad = JSON.parse(ad);
          }
        } catch (e) { return bad('adapter_json'); }
        if (!ad || ad.format !== 'nanojsllm-lora-v1') return bad('adapter_format');
        const tDown = st.by[ad.downName];
        if (!tDown || tDown.shape[0] !== ad.D || tDown.shape[1] !== ad.FF) return bad('adapter_shape_down');
        const wDownF32 = getF32(tDown);
        const tOutSrc = st.by['output.weight'] || st.by['token_embd.weight'];
        if (!tOutSrc || tOutSrc.shape[0] !== ad.V || tOutSrc.shape[1] !== ad.D) return bad('adapter_shape_out');
        const wOutF32 = getF32(tOutSrc);
        if (!wDownF32 || !wOutF32) return bad('adapter_dtype');
        const strength = typeof opt.strength === 'number' ? opt.strength : 1.0;
        const sc = (ad.scale || (ad.alpha / ad.rank)) * strength;
        const rank = ad.rank | 0, D = ad.D | 0, FF = ad.FF | 0, V = ad.V | 0;
        pushUndo();
        const mergedDown = Float32Array.from(wDownF32);
        for (let d = 0; d < D; d++) {
          const ob = d * rank, ow = d * FF;
          for (let k = 0; k < rank; k++) {
            const bVal = sc * ad.Bd[ob + k], oa = k * FF;
            for (let f = 0; f < FF; f++) mergedDown[ow + f] += bVal * ad.Ad[oa + f];
          }
        }
        const dTy = encodeCheck(tDown.dtype, tDown.shape) ? tDown.dtype : 'F32';
        tDown.dtype = dTy; tDown.nbytes = bytesOf(dTy, tDown.shape, tDown.n);
        tDown.f32 = mergedDown; tDown.raw = null; tDown.run = true; tDown.dirty = true;

        const mergedOut = Float32Array.from(wOutF32);
        for (let v = 0; v < V; v++) {
          const ob = v * rank, ow = v * D;
          for (let k = 0; k < rank; k++) {
            const bVal = sc * ad.Bo[ob + k], oa = k * D;
            for (let d = 0; d < D; d++) mergedOut[ow + d] += bVal * ad.Ao[oa + d];
          }
        }
        if (st.by['output.weight']) {
          const tOut = st.by['output.weight'];
          const oTy = encodeCheck(tOut.dtype, tOut.shape) ? tOut.dtype : 'F32';
          tOut.dtype = oTy; tOut.nbytes = bytesOf(oTy, tOut.shape, tOut.n);
          tOut.f32 = mergedOut; tOut.raw = null; tOut.run = true; tOut.dirty = true;
        } else {
          const tEmb = st.by['token_embd.weight'];
          const oTy = encodeCheck(tEmb.dtype, [V, D]) ? tEmb.dtype : 'F32';
          const newOut = { name: 'output.weight', dtype: oTy, shape: [V, D], n: V * D, off: 0, nbytes: bytesOf(oTy, [V, D], V * D), run: true, srcOff: 0, f32: mergedOut, raw: null, dirty: true };
          st.tensors.push(newOut);
          st.by['output.weight'] = newOut;
        }
        lastLoRAAdapter = ad;
        return { ok: true, name: ad.name, rank: rank, strength: strength };
      },
      exportGGUF: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const al = 32;
        const md = cloneMeta(st.meta);
        if (st.kind === 'safepensor') {
          let arch = null, merges = null;
          try { arch = md.arch ? JSON.parse(md.arch) : null; } catch (e) { arch = null; }
          try { merges = md.merges ? JSON.parse(md.merges) : null; } catch (e) { merges = null; }
          if (!('general.architecture' in md)) md['general.architecture'] = 'llama';
          if (md.name && !('general.name' in md)) md['general.name'] = md.name;
          if (arch) {
            if (arch.heads && !('llama.attention.head_count' in md)) md['llama.attention.head_count'] = arch.heads >>> 0;
            if (arch.kvHeads && !('llama.attention.head_count_kv' in md)) md['llama.attention.head_count_kv'] = arch.kvHeads >>> 0;
            if (arch.ctx && !('llama.context_length' in md)) md['llama.context_length'] = arch.ctx >>> 0;
            if (arch.theta && !('llama.rope.freq_base' in md)) md['llama.rope.freq_base'] = Number(arch.theta);
            if (arch.eps && !('llama.attention.layer_norm_rms_epsilon' in md)) md['llama.attention.layer_norm_rms_epsilon'] = Number(arch.eps);
          }
          if (Array.isArray(merges) && !('tokenizer.ggml.merges' in md)) {
            const flat = new Uint32Array(merges.length * 2);
            for (let i = 0; i < merges.length; i++) { flat[i * 2] = merges[i][0] >>> 0; flat[i * 2 + 1] = merges[i][1] >>> 0; }
            md['tokenizer.ggml.merges'] = flat;
          }
          delete md.arch; delete md.merges; delete md.name;
        }
        md['general.alignment'] = al;
        if (!('general.maker' in md)) md['general.maker'] = 'NanoJSLLM (kk9287lo / Phoenix_APT)';
        const kvEnc = [];
        let headLen = 24;
        const encKvVal = (v) => {
          if (typeof v === 'boolean') return { t: 7, b: 1, v: v };
          if (typeof v === 'string') { const sb = utf8BytesOf(v); return { t: 8, b: 8 + sb.length, sb: sb }; }
          if (Array.isArray(v)) {
            const items = v.map((s) => utf8BytesOf(s));
            let b = 12; for (const it of items) b += 8 + it.length;
            return { t: 9, at: 8, b: b, items: items };
          }
          if (ArrayBuffer.isView(v)) {
            const at = v instanceof Float32Array ? 6 : v instanceof Int32Array ? 5 : v instanceof Uint16Array ? 2 : v instanceof Int16Array ? 3 : v instanceof Uint8Array ? 0 : v instanceof Int8Array ? 1 : 4;
            const esz = at <= 1 ? 1 : at <= 3 ? 2 : 4;
            return { t: 9, at: at, b: 12 + v.length * esz, arr: v };
          }
          if (typeof v === 'number') {
            if (Number.isInteger(v) && v >= 0 && v <= 0xffffffff) return { t: 4, b: 4, v: v >>> 0 };
            if (Number.isInteger(v) && v >= -0x80000000 && v <= 0x7fffffff) return { t: 5, b: 4, v: v | 0 };
            return { t: 6, b: 4, v: v };
          }
          const sb = utf8BytesOf(String(v));
          return { t: 8, b: 8 + sb.length, sb: sb };
        };
        for (const k of Object.keys(md)) {
          const kb = utf8BytesOf(k), ev = encKvVal(md[k]);
          kvEnc.push({ kb: kb, ev: ev });
          headLen += 8 + kb.length + 4 + ev.b;
        }
        const tEnc = [];
        let dataOff = 0;
        for (const t of st.tensors) {
          if (!(t.dtype in PP_NUM)) return bad('dtype:' + t.dtype);
          const nb = utf8BytesOf(t.name), nd = t.shape.length;
          tEnc.push({ t: t, nb: nb, tc: PP_NUM[t.dtype], off: dataOff });
          headLen += 8 + nb.length + 4 + nd * 8 + 4 + 8;
          dataOff += Math.ceil(t.nbytes / al) * al;
        }
        const base = Math.ceil(headLen / al) * al;
        const out = new Uint8Array(base + dataOff);
        const dv = new DataView(out.buffer);
        let p = 0;
        const wU32 = (v) => { dv.setUint32(p, v >>> 0, true); p += 4; };
        const wI32 = (v) => { dv.setInt32(p, v | 0, true); p += 4; };
        const wF32 = (v) => { dv.setFloat32(p, v, true); p += 4; };
        const wU64 = (v) => { dv.setUint32(p, v >>> 0, true); dv.setUint32(p + 4, Math.floor(v / 4294967296) >>> 0, true); p += 8; };
        const wBytes = (b) => { out.set(b, p); p += b.length; };
        out[0] = 0x47; out[1] = 0x47; out[2] = 0x55; out[3] = 0x46; p = 4;
        wU32(3); wU64(tEnc.length); wU64(kvEnc.length);
        for (const kv of kvEnc) {
          wU64(kv.kb.length); wBytes(kv.kb); wU32(kv.ev.t);
          const ev = kv.ev;
          if (ev.t === 7) out[p++] = ev.v ? 1 : 0;
          else if (ev.t === 8) { wU64(ev.sb.length); wBytes(ev.sb); }
          else if (ev.t === 4) wU32(ev.v);
          else if (ev.t === 5) wI32(ev.v);
          else if (ev.t === 6) wF32(ev.v);
          else if (ev.t === 9 && ev.at === 8) {
            wU32(8); wU64(ev.items.length);
            for (const it of ev.items) { wU64(it.length); wBytes(it); }
          } else if (ev.t === 9) {
            wU32(ev.at); wU64(ev.arr.length);
            if (LE && ArrayBuffer.isView(ev.arr)) {
              const rawArr = new Uint8Array(ev.arr.buffer, ev.arr.byteOffset, ev.arr.byteLength);
              wBytes(rawArr);
            } else {
              for (let i = 0; i < ev.arr.length; i++) {
                if (ev.at === 0 || ev.at === 1) out[p++] = ev.arr[i] & 0xff;
                else if (ev.at === 2 || ev.at === 3) { dv.setUint16(p, ev.arr[i] & 0xffff, true); p += 2; }
                else if (ev.at === 5) wI32(ev.arr[i]);
                else if (ev.at === 6) wF32(ev.arr[i]);
                else wU32(ev.arr[i]);
              }
            }
          }
        }
        for (const te of tEnc) {
          const t = te.t;
          wU64(te.nb.length); wBytes(te.nb);
          wU32(t.shape.length);
          for (let d = t.shape.length - 1; d >= 0; d--) wU64(t.shape[d]);
          wU32(te.tc); wU64(te.off);
          const dst = base + te.off;
          if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      },
      exportSafetensors: () => {
        const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        const header = Object.create(null);
        const mdOut = Object.create(null);
        if (st.kind === 'safepensor') {
          for (const k of Object.keys(st.meta)) mdOut[k] = String(st.meta[k]);
        } else {
          const mt = metaOf({ kind: st.kind, meta: st.meta });
          if (st.meta['general.name']) mdOut.name = String(st.meta['general.name']);
          if (mt.cfg) {
            const aOut = { heads: mt.cfg.heads, ctx: mt.cfg.ctx, theta: mt.cfg.theta, eps: mt.cfg.eps };
            if (mt.cfg.kvHeads) aOut.kvHeads = mt.cfg.kvHeads;
            mdOut.arch = JSON.stringify(aOut);
          }
          if (mt.merges) mdOut.merges = JSON.stringify(mt.merges);
        }
        if (!('maker' in mdOut)) mdOut.maker = 'NanoJSLLM (kk9287lo / Phoenix_APT)';
        if (Object.keys(mdOut).length) header.__metadata__ = mdOut;
        let dataOff = 0;
        const plan = [];
        for (const t of st.tensors) {
          let outTy = t.dtype, outNb = t.nbytes, needTrans = false;
          if (!ST_TY[t.dtype]) { outTy = 'F32'; outNb = t.n * 4; needTrans = true; }
          header[t.name] = { dtype: outTy, shape: t.shape.slice(), data_offsets: [dataOff, dataOff + outNb] };
          plan.push({ t: t, outTy: outTy, off: dataOff, needTrans: needTrans });
          dataOff += outNb;
        }
        const metaBytes = utf8BytesOf(JSON.stringify(header));
        const base = 8 + metaBytes.length;
        const out = new Uint8Array(base + dataOff);
        const dv = new DataView(out.buffer);
        dv.setUint32(0, metaBytes.length >>> 0, true); dv.setUint32(4, 0, true);
        out.set(metaBytes, 8);
        for (const item of plan) {
          const t = item.t, dst = base + item.off;
          if (item.needTrans) { const f = getF32(t); if (!f) return bad('dtype:' + t.dtype); encodeTensorTo('F32', f, out, dst); }
          else if (t.raw) out.set(t.raw, dst);
          else if (t.f32) encodeTensorTo(t.dtype, t.f32, out, dst);
          else out.set((t._u8 || origU8).subarray(t.srcOff, t.srcOff + t.nbytes), dst);
        }
        const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
        return { ok: true, u8: out, bytes: out.length, crc32: crc32(out), ms: t1 - t0 };
      }
    };
    return ed;
  };
  const encodeCheck = (ty, shape) => {
    if (!['F32', 'F16', 'BF16', 'Q8_0', 'Q4_0'].includes(ty)) return false;
    if (ty === 'Q8_0' || ty === 'Q4_0') { const inner = shape.length ? shape[shape.length - 1] : 1; return inner % 32 === 0; }
    return true;
  };

  /* ---- フラット SoA TypedArray Wengert テープ自動微分 (ゼロ再帰・ゼロオブジェクトグラフ) ---- */
  const _OP_LEAF = 0, _OP_ADD = 1, _OP_SUB = 2, _OP_MUL = 3, _OP_DIV = 4, _OP_POW = 5, _OP_NEG = 6, _OP_RELU = 7, _OP_TANH = 8, _OP_EXP = 9, _OP_LOG = 10;
  class _WengertTape {
    constructor(cap) {
      const c = Math.max(64, cap | 0);
      this.cap = c;
      this.len = 0;
      this.val = new Float64Array(c);
      this.grad = new Float64Array(c);
      this.op = new Uint8Array(c);
      this.lhs = new Int32Array(c);
      this.rhs = new Int32Array(c);
      this.aux = new Float64Array(c);
    }
    _grow() {
      const nc = this.cap * 2;
      const growF = (a) => { const b = new Float64Array(nc); b.set(a); return b; };
      const growI = (a) => { const b = new Int32Array(nc); b.set(a); return b; };
      const growU = (a) => { const b = new Uint8Array(nc); b.set(a); return b; };
      this.val = growF(this.val); this.grad = growF(this.grad); this.aux = growF(this.aux);
      this.lhs = growI(this.lhs); this.rhs = growI(this.rhs); this.op = growU(this.op);
      this.cap = nc;
    }
    push(v, op, l, r, aux) {
      if (this.len >= this.cap) this._grow();
      const id = this.len++;
      this.val[id] = v; this.grad[id] = 0; this.op[id] = op;
      this.lhs[id] = l; this.rhs[id] = r; this.aux[id] = aux || 0;
      return id;
    }
    reverse(rootId) {
      const val = this.val, g = this.grad, op = this.op, lhs = this.lhs, rhs = this.rhs, aux = this.aux;
      g.fill(0, 0, rootId + 1);
      g[rootId] = 1;
      for (let k = rootId; k >= 0; k--) {
        const gk = g[k];
        if (gk === 0) continue;
        const code = op[k];
        if (code === _OP_LEAF) continue;
        const l = lhs[k], r = rhs[k];
        if (code === _OP_ADD) { g[l] += gk; g[r] += gk; }
        else if (code === _OP_SUB) { g[l] += gk; g[r] -= gk; }
        else if (code === _OP_MUL) { g[l] += val[r] * gk; g[r] += val[l] * gk; }
        else if (code === _OP_DIV) { const rv = val[r]; g[l] += gk / rv; g[r] -= (val[l] / (rv * rv)) * gk; }
        else if (code === _OP_POW) { const e = aux[k]; g[l] += e * Math.pow(val[l], e - 1) * gk; }
        else if (code === _OP_NEG) { g[l] -= gk; }
        else if (code === _OP_RELU) { if (val[l] > 0) g[l] += gk; }
        else if (code === _OP_TANH) { const t = val[k]; g[l] += (1 - t * t) * gk; }
        else if (code === _OP_EXP) { g[l] += val[k] * gk; }
        else if (code === _OP_LOG) { g[l] += gk / Math.max(val[l], 1e-12); }
      }
    }
  }
  const _defaultTape = new _WengertTape(256);

  class Value {
    constructor(data, _tape, _id) {
      if (_tape && _id !== undefined) {
        this._tape = _tape;
        this._id = _id;
      } else {
        this._tape = _defaultTape;
        this._id = _defaultTape.push(Number(data), _OP_LEAF, -1, -1, 0);
      }
    }
    get data() { return this._tape.val[this._id]; }
    set data(v) { this._tape.val[this._id] = Number(v); }
    get grad() { return this._tape.grad[this._id]; }
    set grad(v) { this._tape.grad[this._id] = Number(v); }
    _lift(other) {
      if (other instanceof Value && other._tape === this._tape) return other._id;
      const v = other instanceof Value ? other.data : Number(other);
      return this._tape.push(v, _OP_LEAF, -1, -1, 0);
    }
    add(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] + t.val[r], _OP_ADD, this._id, r, 0));
    }
    sub(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] - t.val[r], _OP_SUB, this._id, r, 0));
    }
    mul(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] * t.val[r], _OP_MUL, this._id, r, 0));
    }
    div(other) {
      const r = this._lift(other), t = this._tape;
      return new Value(0, t, t.push(t.val[this._id] / t.val[r], _OP_DIV, this._id, r, 0));
    }
    pow(exp) {
      const e = Number(exp), t = this._tape;
      return new Value(0, t, t.push(Math.pow(t.val[this._id], e), _OP_POW, this._id, -1, e));
    }
    neg() {
      const t = this._tape;
      return new Value(0, t, t.push(-t.val[this._id], _OP_NEG, this._id, -1, 0));
    }
    relu() {
      const t = this._tape, x = t.val[this._id];
      return new Value(0, t, t.push(x > 0 ? x : 0, _OP_RELU, this._id, -1, 0));
    }
    tanh() {
      const t = this._tape;
      return new Value(0, t, t.push(Math.tanh(t.val[this._id]), _OP_TANH, this._id, -1, 0));
    }
    exp() {
      const t = this._tape;
      return new Value(0, t, t.push(Math.exp(t.val[this._id]), _OP_EXP, this._id, -1, 0));
    }
    log() {
      const t = this._tape, x = Math.max(t.val[this._id], 1e-12);
      return new Value(0, t, t.push(Math.log(x), _OP_LOG, this._id, -1, 0));
    }
    backward() {
      this._tape.reverse(this._id);
    }
  }

  /* ---- ベクトル化 Float64 行列エンジン & 解析的逆伝播 Transformer スクラッチ学習器 (ゼロオブジェクト生成) ---- */
  const createMicroGPT = (opt) => {
    opt = opt || {};
    const nEmbd = Math.max(4, (opt.nEmbd || 16) | 0);
    const nHead = Math.max(1, (opt.nHead || 2) | 0);
    const nLayer = Math.max(1, (opt.nLayer || 1) | 0);
    const blockSize = Math.max(4, (opt.blockSize || 16) | 0);
    const headDim = (nEmbd / nHead) | 0;
    const ffnDim = nEmbd * 2;
    if (nEmbd % nHead !== 0) throw new Error('NanoJSLLM.createMicroGPT: nEmbd must be divisible by nHead');
    const rand = rng32(opt.seed !== undefined ? opt.seed : 42);
    const chars = Array.isArray(opt.vocab) && opt.vocab.length
      ? opt.vocab.slice()
      : Array.from(new Set(String(opt.corpus || 'abcdefghijklmnopqrstuvwxyz ').split(''))).sort();
    const BOS = chars.length;
    const EOS = chars.length + 1;
    const vocabSize = chars.length + 2;
    const stoi = Object.create(null);
    for (let i = 0; i < chars.length; i++) stoi[chars[i]] = i;

    /* 全重みを単一連続 Float64Array にパッキング + 層別 Fan-in Xavier/残差スケーリング一様初期化 (Box-Muller 不使用) */
    let totalParams = 0;
    const allocSlice = (n) => { const off = totalParams; totalParams += n; return off; };
    const offWte = allocSlice(vocabSize * nEmbd);
    const offWpe = allocSlice(blockSize * nEmbd);
    const offLm = allocSlice(vocabSize * nEmbd);
    const layerOffs = [];
    for (let l = 0; l < nLayer; l++) {
      layerOffs.push({
        wq: allocSlice(nEmbd * nEmbd), wk: allocSlice(nEmbd * nEmbd),
        wv: allocSlice(nEmbd * nEmbd), wo: allocSlice(nEmbd * nEmbd),
        fc1: allocSlice(ffnDim * nEmbd), fc2: allocSlice(nEmbd * ffnDim)
      });
    }
    const P = new Float64Array(totalParams);
    const fillUniform = (off, len, fanIn, resScale) => {
      const lim = Math.sqrt(3 / Math.max(1, fanIn)) * (resScale || 1);
      const span = 2 * lim;
      for (let i = 0; i < len; i++) P[off + i] = rand() * span - lim;
    };
    const resInv = 1 / Math.sqrt(2 * nLayer);
    fillUniform(offWte, vocabSize * nEmbd, nEmbd, 0.5);
    fillUniform(offWpe, blockSize * nEmbd, nEmbd, 0.5);
    fillUniform(offLm, vocabSize * nEmbd, nEmbd, 0.5);
    for (let l = 0; l < nLayer; l++) {
      const lo = layerOffs[l];
      fillUniform(lo.wq, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wk, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wv, nEmbd * nEmbd, nEmbd, 1);
      fillUniform(lo.wo, nEmbd * nEmbd, nEmbd, resInv);
      fillUniform(lo.fc1, ffnDim * nEmbd, nEmbd, 1);
      fillUniform(lo.fc2, nEmbd * ffnDim, ffnDim, resInv);
    }
    const G = new Float64Array(totalParams);
    const mAdam = new Float64Array(totalParams);
    const vAdam = new Float64Array(totalParams);
    let stepNum = 0;

    /* 事前確保アクティベーション & 逆伝播スクラッチバッファ (ステップ毎アロケーション 0) */
    const invSqrtHd = 1 / Math.sqrt(headDim);
    const rmsEps = 1e-5;
    const xRaw = new Float64Array(blockSize * nEmbd);
    const xN0 = new Float64Array(blockSize * nEmbd);
    const r0Inv = new Float64Array(blockSize);
    const logitsAll = new Float64Array(blockSize * vocabSize);
    const probsAll = new Float64Array(blockSize * vocabSize);
    const layersBuf = [];
    for (let l = 0; l < nLayer; l++) {
      layersBuf.push({
        xIn: new Float64Array(blockSize * nEmbd),
        xN1: new Float64Array(blockSize * nEmbd), r1Inv: new Float64Array(blockSize),
        q: new Float64Array(blockSize * nEmbd), k: new Float64Array(blockSize * nEmbd), v: new Float64Array(blockSize * nEmbd),
        attW: new Float64Array(blockSize * nHead * blockSize),
        attOut: new Float64Array(blockSize * nEmbd),
        xRes1: new Float64Array(blockSize * nEmbd),
        xN2: new Float64Array(blockSize * nEmbd), r2Inv: new Float64Array(blockSize),
        ffPre: new Float64Array(blockSize * ffnDim),
        ffAct: new Float64Array(blockSize * ffnDim),
        dq: new Float64Array(blockSize * nEmbd), dk: new Float64Array(blockSize * nEmbd), dv: new Float64Array(blockSize * nEmbd)
      });
    }
    const dxCur = new Float64Array(blockSize * nEmbd);
    const dxTmp = new Float64Array(nEmbd);
    const dAtt = new Float64Array(nEmbd);
    const dFf = new Float64Array(ffnDim);
    const dLog = new Float64Array(vocabSize);
    const dSc = new Float64Array(blockSize);

    const rmsFwd = (src, sOff, dst, dOff, D) => {
      let ss = 0;
      for (let i = 0; i < D; i++) { const v = src[sOff + i]; ss += v * v; }
      const inv = 1 / Math.sqrt(ss / D + rmsEps);
      for (let i = 0; i < D; i++) dst[dOff + i] = src[sOff + i] * inv;
      return inv;
    };
    const rmsBwd = (x, xOff, inv, dy, dyOff, dx, dxOff, D) => {
      let dot = 0;
      for (let i = 0; i < D; i++) dot += dy[dyOff + i] * x[xOff + i];
      const scale = (dot * inv * inv * inv) / D;
      for (let i = 0; i < D; i++) dx[dxOff + i] += dy[dyOff + i] * inv - x[xOff + i] * scale;
    };
    const matFwd = (wOff, r, c, x, xOff, y, yOff) => {
      for (let i = 0; i < r; i++) {
        let s = 0; const ro = wOff + i * c;
        for (let j = 0; j < c; j++) s += P[ro + j] * x[xOff + j];
        y[yOff + i] = s;
      }
    };
    const matBwd = (wOff, r, c, x, xOff, dy, dyOff, dx, dxOff) => {
      for (let i = 0; i < r; i++) {
        const g = dy[dyOff + i]; if (g === 0) continue;
        const ro = wOff + i * c;
        for (let j = 0; j < c; j++) {
          G[ro + j] += g * x[xOff + j];
          dx[dxOff + j] += P[ro + j] * g;
        }
      }
    };
    const softmaxVec = (src, sOff, dst, dOff, len) => {
      let mx = -Infinity;
      for (let i = 0; i < len; i++) if (src[sOff + i] > mx) mx = src[sOff + i];
      let z = 0;
      for (let i = 0; i < len; i++) { const e = Math.exp(src[sOff + i] - mx); dst[dOff + i] = e; z += e; }
      const iz = 1 / z;
      for (let i = 0; i < len; i++) dst[dOff + i] *= iz;
    };

    const forwardPos = (tokenId, pos, capture) => {
      const pOff = pos * nEmbd;
      const te = offWte + tokenId * nEmbd, pe = offWpe + pos * nEmbd;
      for (let i = 0; i < nEmbd; i++) xRaw[pOff + i] = P[te + i] + P[pe + i];
      r0Inv[pos] = rmsFwd(xRaw, pOff, xN0, pOff, nEmbd);
      if (capture) {
        const emb = new Array(nEmbd);
        for (let i = 0; i < nEmbd; i++) emb[i] = +xN0[pOff + i].toFixed(4);
        capture.embeddings.push(emb);
      }
      let curBuf = xN0;
      for (let l = 0; l < nLayer; l++) {
        const lo = layerOffs[l], lb = layersBuf[l];
        for (let i = 0; i < nEmbd; i++) lb.xIn[pOff + i] = curBuf[pOff + i];
        lb.r1Inv[pos] = rmsFwd(lb.xIn, pOff, lb.xN1, pOff, nEmbd);
        matFwd(lo.wq, nEmbd, nEmbd, lb.xN1, pOff, lb.q, pOff);
        matFwd(lo.wk, nEmbd, nEmbd, lb.xN1, pOff, lb.k, pOff);
        matFwd(lo.wv, nEmbd, nEmbd, lb.xN1, pOff, lb.v, pOff);
        const layerWeights = capture ? [] : null;
        for (let headOff = 0, awBase = pos * nHead * blockSize; headOff < nEmbd; headOff += headDim, awBase += blockSize) {
          const qOff = pOff + headOff;
          let mx = -Infinity;
          for (let t = 0, kOff = headOff; t <= pos; t++, kOff += nEmbd) {
            let dot = 0;
            for (let j = 0; j < headDim; j++) dot += lb.q[qOff + j] * lb.k[kOff + j];
            const sc = dot * invSqrtHd;
            lb.attW[awBase + t] = sc;
            if (sc > mx) mx = sc;
          }
          let z = 0;
          for (let t = 0; t <= pos; t++) { const e = Math.exp(lb.attW[awBase + t] - mx); lb.attW[awBase + t] = e; z += e; }
          const iz = 1 / z;
          for (let t = 0; t <= pos; t++) lb.attW[awBase + t] *= iz;
          if (layerWeights) {
            const hw = new Array(pos + 1);
            for (let t = 0; t <= pos; t++) hw[t] = +lb.attW[awBase + t].toFixed(4);
            layerWeights.push(hw);
          }
          for (let j = 0; j < headDim; j++) {
            let acc = 0;
            for (let t = 0, vOff = headOff + j; t <= pos; t++, vOff += nEmbd) acc += lb.attW[awBase + t] * lb.v[vOff];
            lb.attOut[qOff + j] = acc;
          }
        }
        if (capture) capture.attnWeights[l].push(layerWeights);
        matFwd(lo.wo, nEmbd, nEmbd, lb.attOut, pOff, lb.xRes1, pOff);
        for (let i = 0; i < nEmbd; i++) lb.xRes1[pOff + i] += lb.xIn[pOff + i];
        lb.r2Inv[pos] = rmsFwd(lb.xRes1, pOff, lb.xN2, pOff, nEmbd);
        matFwd(lo.fc1, ffnDim, nEmbd, lb.xN2, pOff, lb.ffPre, pos * ffnDim);
        const fOff = pos * ffnDim;
        for (let i = 0; i < ffnDim; i++) { const z = lb.ffPre[fOff + i]; lb.ffAct[fOff + i] = z / (1 + Math.exp(-z)); } /* SiLU */
        matFwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxTmp, 0);
        for (let i = 0; i < nEmbd; i++) lb.xRes1[pOff + i] += dxTmp[i];
        /* xRes1 をそのまま次層の入力として保持するため、xN2 の直前に保存済み残差は次層の xIn へ渡す */
        curBuf = lb.xRes1;
      }
      matFwd(offLm, vocabSize, nEmbd, curBuf, pOff, logitsAll, pos * vocabSize);
      softmaxVec(logitsAll, pos * vocabSize, probsAll, pos * vocabSize, vocabSize);
    };

    /* ゼロアロケーション BOS..EOS エンコーダ (事前確保 Int32Array へ直接書込) */
    const docBuf = new Int32Array(blockSize + 1);
    const encodeDocInto = (doc) => {
      let len = 0;
      docBuf[len++] = BOS;
      const s = String(doc || '');
      for (let i = 0; i < s.length && len < blockSize; i++) if (s[i] in stoi) docBuf[len++] = stoi[s[i]];
      docBuf[len++] = EOS;
      return len;
    };

    const trainStep = (doc, sopt) => {
      sopt = sopt || {};
      const lr = sopt.lr !== undefined ? sopt.lr : 0.02;
      const beta1 = 0.9, beta2 = 0.999, eps = 1e-8, wd = sopt.weightDecay !== undefined ? sopt.weightDecay : 0.01, gradClip = 1.0;
      const seqLen = encodeDocInto(doc);
      const n = Math.min(blockSize, seqLen - 1);
      if (n <= 0) return { step: stepNum, loss: 0, lr: lr };
      G.fill(0);
      dxCur.fill(0, 0, n * nEmbd);
      let totalLoss = 0;
      for (let pos = 0; pos < n; pos++) {
        forwardPos(docBuf[pos], pos, null);
        const tgt = docBuf[pos + 1];
        totalLoss -= Math.log(Math.max(probsAll[pos * vocabSize + tgt], 1e-12));
      }
      const invN = 1 / n;
      const lossVal = totalLoss * invN;
      /* 解析的逆伝播: LM head -> 各層 (FFN -> Attention -> RMSNorm) -> 埋め込み */
      const lastBuf = nLayer > 0 ? layersBuf[nLayer - 1].xRes1 : xN0;
      for (let pos = 0; pos < n; pos++) {
        const tgt = docBuf[pos + 1], lOff = pos * vocabSize;
        for (let i = 0; i < vocabSize; i++) dLog[i] = (probsAll[lOff + i] - (i === tgt ? 1 : 0)) * invN;
        matBwd(offLm, vocabSize, nEmbd, lastBuf, pos * nEmbd, dLog, 0, dxCur, pos * nEmbd);
      }
      for (let l = nLayer - 1; l >= 0; l--) {
        const lo = layerOffs[l], lb = layersBuf[l];
        lb.dq.fill(0, 0, n * nEmbd); lb.dk.fill(0, 0, n * nEmbd); lb.dv.fill(0, 0, n * nEmbd);
        for (let pos = 0; pos < n; pos++) {
          const pOff = pos * nEmbd, fOff = pos * ffnDim;
          /* FFN residual + fc2 -> SiLU -> fc1 -> rmsNorm2 */
          dFf.fill(0);
          matBwd(lo.fc2, nEmbd, ffnDim, lb.ffAct, fOff, dxCur, pOff, dFf, 0);
          for (let i = 0; i < ffnDim; i++) {
            const z = lb.ffPre[fOff + i], sig = 1 / (1 + Math.exp(-z));
            dFf[i] *= sig * (1 + z * (1 - sig));
          }
          dxTmp.fill(0);
          matBwd(lo.fc1, ffnDim, nEmbd, lb.xN2, pOff, dFf, 0, dxTmp, 0);
          /* xRes1 before FFN add = xRes1 - fc2(ffAct); exact rms2 input is xN2 / r2Inv */
          const r2 = lb.r2Inv[pos], invR2 = 1 / r2;
          let dot2 = 0;
          for (let i = 0; i < nEmbd; i++) dot2 += dxTmp[i] * (lb.xN2[pOff + i] * invR2);
          const sc2 = (dot2 * r2 * r2 * r2) / nEmbd;
          for (let i = 0; i < nEmbd; i++) dxCur[pOff + i] += dxTmp[i] * r2 - (lb.xN2[pOff + i] * invR2) * sc2;
          /* Attention output projection wo */
          dAtt.fill(0);
          matBwd(lo.wo, nEmbd, nEmbd, lb.attOut, pOff, dxCur, pOff, dAtt, 0);
          /* Multi-head causal attention backward */
          for (let headOff = 0, awBase = pos * nHead * blockSize; headOff < nEmbd; headOff += headDim, awBase += blockSize) {
            const qOff = pOff + headOff;
            let dotW = 0;
            for (let t = 0, vOff = headOff; t <= pos; t++, vOff += nEmbd) {
              let dw = 0;
              const w = lb.attW[awBase + t];
              for (let j = 0; j < headDim; j++) {
                const da = dAtt[headOff + j];
                dw += da * lb.v[vOff + j];
                lb.dv[vOff + j] += w * da;
              }
              dSc[t] = dw;
              dotW += w * dw;
            }
            for (let t = 0, kOff = headOff; t <= pos; t++, kOff += nEmbd) {
              const gSc = lb.attW[awBase + t] * (dSc[t] - dotW) * invSqrtHd;
              for (let j = 0; j < headDim; j++) {
                lb.dq[qOff + j] += gSc * lb.k[kOff + j];
                lb.dk[kOff + j] += gSc * lb.q[qOff + j];
              }
            }
          }
        }
        /* Q/K/V projections + rmsNorm1 backward */
        for (let pos = 0; pos < n; pos++) {
          const pOff = pos * nEmbd;
          dxTmp.fill(0);
          matBwd(lo.wq, nEmbd, nEmbd, lb.xN1, pOff, lb.dq, pOff, dxTmp, 0);
          matBwd(lo.wk, nEmbd, nEmbd, lb.xN1, pOff, lb.dk, pOff, dxTmp, 0);
          matBwd(lo.wv, nEmbd, nEmbd, lb.xN1, pOff, lb.dv, pOff, dxTmp, 0);
          rmsBwd(lb.xIn, pOff, lb.r1Inv[pos], dxTmp, 0, dxCur, pOff, nEmbd);
        }
      }
      /* Initial rmsNorm0 + token/position embeddings backward */
      for (let pos = 0; pos < n; pos++) {
        const pOff = pos * nEmbd;
        dxTmp.fill(0);
        rmsBwd(xRaw, pOff, r0Inv[pos], dxCur, pOff, dxTmp, 0, nEmbd);
        const te = offWte + docBuf[pos] * nEmbd, pe = offWpe + pos * nEmbd;
        for (let i = 0; i < nEmbd; i++) { G[te + i] += dxTmp[i]; G[pe + i] += dxTmp[i]; }
      }
      /* L2 勾配クリッピング + 単一連続ループ AdamW (decoupled weight decay) 更新 */
      let gNormSq = 0;
      for (let i = 0; i < totalParams; i++) gNormSq += G[i] * G[i];
      const gScale = gNormSq > gradClip * gradClip ? (gradClip / Math.sqrt(gNormSq)) : 1;
      stepNum++;
      const bc1 = 1 - Math.pow(beta1, stepNum), bc2 = 1 - Math.pow(beta2, stepNum);
      for (let i = 0; i < totalParams; i++) {
        const gi = G[i] * gScale;
        mAdam[i] = beta1 * mAdam[i] + (1 - beta1) * gi;
        vAdam[i] = beta2 * vAdam[i] + (1 - beta2) * gi * gi;
        P[i] = P[i] * (1 - lr * wd) - lr * (mAdam[i] / bc1) / (Math.sqrt(vAdam[i] / bc2) + eps);
      }
      return { step: stepNum, loss: +lossVal.toFixed(4), lr: +lr.toFixed(6) };
    };

    const train = (docs, topt) => {
      topt = topt || {};
      const list = Array.isArray(docs) && docs.length ? docs : [String(opt.corpus || 'nano')];
      const steps = Math.max(1, (topt.steps || 20) | 0);
      const baseLr = topt.lr !== undefined ? topt.lr : 0.02;
      const minLr = baseLr * 0.05;
      const warmup = Math.max(1, Math.min(steps - 1, (steps * 0.1) | 0));
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      let initialLoss = 0, finalLoss = 0;
      for (let s = 0; s < steps; s++) {
        let lr;
        if (s < warmup && steps > 2) {
          lr = baseLr * ((s + 1) / warmup);
        } else {
          const prog = steps > warmup ? (s - warmup) / Math.max(1, steps - warmup) : 1;
          lr = minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos(Math.PI * prog));
        }
        const r = trainStep(list[s % list.length], { lr: lr });
        if (s === 0) initialLoss = r.loss;
        finalLoss = r.loss;
        if (typeof topt.onStep === 'function') topt.onStep(r);
      }
      const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return { ok: true, steps: steps, initialLoss: initialLoss, finalLoss: finalLoss, vocabSize: vocabSize, paramCount: totalParams, ms: +ms.toFixed(1) };
    };

    const inspect = (text) => {
      const ids = [BOS];
      const s = String(text || '');
      for (let i = 0; i < s.length && ids.length < blockSize; i++) if (s[i] in stoi) ids.push(stoi[s[i]]);
      const capture = { embeddings: [], attnWeights: Array.from({ length: nLayer }, () => []) };
      for (let pos = 0; pos < ids.length; pos++) forwardPos(ids[pos], pos, capture);
      const last = ids.length - 1, lOff = last * vocabSize;
      const logits = new Array(vocabSize), probs = new Array(vocabSize);
      for (let i = 0; i < vocabSize; i++) { logits[i] = +logitsAll[lOff + i].toFixed(4); probs[i] = +probsAll[lOff + i].toFixed(4); }
      return {
        tokens: ids,
        chars: ids.map((id) => (id === BOS ? '<BOS>' : chars[id])),
        embeddings: capture.embeddings,
        attnWeights: capture.attnWeights,
        logits: logits,
        probs: probs
      };
    };

    const genCdf = new Float64Array(vocabSize);
    const generate = (prompt, gopt) => {
      gopt = gopt || {};
      const maxTok = Math.min(blockSize, Math.max(1, (gopt.max_tokens || 12) | 0));
      const temp = gopt.temperature !== undefined ? gopt.temperature : 0.8;
      const gr = rng32(gopt.seed !== undefined ? gopt.seed : 7);
      const pStr = String(prompt || '');
      let pos = 0, tok = BOS, out = '';
      for (let i = 0; i < pStr.length && pos < blockSize - 1; i++) {
        forwardPos(tok, pos++, null);
        if (pStr[i] in stoi) { tok = stoi[pStr[i]]; out += pStr[i]; }
      }
      for (let k = 0; k < maxTok && pos < blockSize; k++) {
        const curPos = pos++;
        forwardPos(tok, curPos, null);
        const lOff = curPos * vocabSize;
        let maxLogit = logitsAll[lOff], bestIdx = 0;
        for (let i = 1; i < vocabSize; i++) {
          const lv = logitsAll[lOff + i];
          if (lv > maxLogit) { maxLogit = lv; bestIdx = i; }
        }
        let next = bestIdx;
        if (temp > 1e-4) {
          const invT = 1 / temp;
          let sum = 0;
          for (let i = 0; i < vocabSize; i++) {
            sum += Math.exp((logitsAll[lOff + i] - maxLogit) * invT);
            genCdf[i] = sum;
          }
          const target = gr() * sum;
          let lo = 0, hi = vocabSize - 1;
          while (lo < hi) {
            const mid = (lo + hi) >>> 1;
            if (genCdf[mid] < target) lo = mid + 1;
            else hi = mid;
          }
          next = lo;
        }
        if (next === EOS || next === BOS) break;
        out += chars[next];
        tok = next;
      }
      return out;
    };

    return {
      trainStep: trainStep,
      train: train,
      inspect: inspect,
      generate: generate,
      vocab: () => chars.slice(),
      paramCount: () => totalParams,
      config: () => ({ nEmbd: nEmbd, nHead: nHead, nLayer: nLayer, blockSize: blockSize, vocabSize: vocabSize })
    };
  };

  /* ---- メモリ・GPU容量に基づく 複数モデル マルチローダー (O(1) LRU自動退避 + 並行ロード予算排他制御 + 並列比較) ---- */
  const createMultiLoader = (opt) => {
    opt = opt || {};
    const slots = new Map(); // insertion order = LRU order (oldest first, O(1) touch via delete+set)
    const autoEvict = opt.autoEvict !== false;
    let lruTick = 0;
    let totalBytes = 0;
    let addChain = Promise.resolve();
    const withAddLock = (fn) => {
      const next = addChain.then(fn, fn);
      addChain = next.then(() => {}, () => {});
      return next;
    };
    const getBudget = () => {
      const prof = edgeProfile();
      return {
        budgetBytes: typeof opt.budgetBytes === 'number' ? opt.budgetBytes : prof.budgetBytes,
        maxModels: typeof opt.maxModels === 'number' ? opt.maxModels : prof.maxConcurrentModels,
        profile: prof
      };
    };
    const usedBytes = () => totalBytes;
    const evictFor = (needBytes, maxModels, budgetBytes, skipId) => {
      const evicted = [];
      for (const v of slots.values()) {
        if (totalBytes + needBytes <= budgetBytes && slots.size < maxModels) break;
        if (v.pinned || v.id === skipId) continue;
        v.eng.unload();
        slots.delete(v.id);
        totalBytes -= v.bytes;
        evicted.push(v.id);
      }
      return evicted;
    };
    const ml = {
      status: () => {
        const b = getBudget(), u = usedBytes();
        return {
          usedBytes: u, budgetBytes: b.budgetBytes, freeBytes: Math.max(0, b.budgetBytes - u),
          count: slots.size, maxModels: b.maxModels, profile: b.profile,
          models: Array.from(slots.values()).map((v) => ({ id: v.id, bytes: v.bytes, backend: v.backend, pinned: v.pinned, info: v.info, lastUsed: v.lastUsed }))
        };
      },
      list: () => Array.from(slots.keys()),
      get: (id) => {
        const v = slots.get(id);
        if (!v) return null;
        v.lastUsed = ++lruTick;
        slots.delete(id);
        slots.set(id, v);
        return v.eng;
      },
      remove: (id) => {
        const v = slots.get(id);
        if (!v) return false;
        v.eng.unload();
        slots.delete(id);
        totalBytes -= v.bytes;
        return true;
      },
      clear: () => { for (const v of slots.values()) v.eng.unload(); slots.clear(); totalBytes = 0; },
      add: (id, srcOrUrl, aopt) => withAddLock(async () => {
        aopt = aopt || {};
        if (!id || typeof id !== 'string') return bad('id');
        const prevSlot = slots.get(id) || null;
        let parsed = null, cached = false;
        if (srcOrUrl && typeof srcOrUrl === 'object' && srcOrUrl.ok && srcOrUrl.by && (srcOrUrl.u8 || srcOrUrl.streaming)) parsed = srcOrUrl;
        else {
          let buf = srcOrUrl;
          if (typeof srcOrUrl === 'string') {
            const f = await fetchModel(srcOrUrl, aopt);
            if (!f.ok) return f;
            buf = f.buffer; cached = !!f.cached;
          }
          parsed = parse(buf, aopt);
          if (!parsed.ok) return parsed;
        }
        const estBytes = Math.ceil(parsed.bytes * 1.25);
        const b = getBudget();
        const prevBytes = prevSlot ? prevSlot.bytes : 0;
        const effectiveUsed = totalBytes - prevBytes;
        const effectiveCount = slots.size - (prevSlot ? 1 : 0);
        let evicted = [];
        if (effectiveUsed + estBytes > b.budgetBytes || effectiveCount >= b.maxModels) {
          if (!autoEvict) return { ok: false, why: 'budget', needed: estBytes, available: Math.max(0, b.budgetBytes - effectiveUsed) };
          evicted = evictFor(estBytes - prevBytes, b.maxModels + (prevSlot ? 1 : 0), b.budgetBytes, id);
          if ((totalBytes - prevBytes) + estBytes > b.budgetBytes && (slots.size - (prevSlot ? 1 : 0)) > 0) {
            return { ok: false, why: 'budget', needed: estBytes, available: Math.max(0, b.budgetBytes - (totalBytes - prevBytes)) };
          }
          if ((slots.size - (prevSlot ? 1 : 0)) >= b.maxModels) {
            return { ok: false, why: 'budget', needed: estBytes, available: Math.max(0, b.budgetBytes - (totalBytes - prevBytes)) };
          }
        }
        /* 先に新モデルをロード完了してから旧モデルを差し替え（失敗時は旧モデルを無傷で保持） */
        const eng = createEngine({ gpu: aopt.gpu !== undefined ? aopt.gpu : opt.gpu });
        const lr = await eng.load(parsed, aopt);
        if (!lr.ok) { eng.unload(); return lr; }
        if (prevSlot) { prevSlot.eng.unload(); slots.delete(id); totalBytes -= prevSlot.bytes; }
        slots.set(id, { id: id, eng: eng, bytes: estBytes, info: lr.info, backend: lr.backend, lastUsed: ++lruTick, pinned: !!aopt.pinned, src: srcOrUrl });
        totalBytes += estBytes;
        return { ok: true, id: id, info: lr.info, backend: lr.backend, bytes: estBytes, cached: cached, evicted: evicted };
      }),
      route: async (id, req) => {
        const eng = ml.get(id);
        if (!eng) return bad('notfound:' + id);
        return eng.chat.completions.create(req);
      },
      broadcast: async (req, ids) => {
        const targets = Array.isArray(ids) && ids.length ? ids : ml.list();
        const out = [];
        const now = typeof performance !== 'undefined' && performance.now ? () => performance.now() : () => Date.now();
        for (const id of targets) {
          const eng = ml.get(id);
          if (!eng) { out.push({ id: id, ok: false, why: 'notfound' }); continue; }
          const t0 = now();
          const res = await eng.chat.completions.create(Object.assign({}, req, { stream: false }));
          out.push({ id: id, ok: true, ms: now() - t0, reply: res.choices[0].message.content, usage: res.usage, backend: eng.backend() });
        }
        return out;
      }
    };
    return ml;
  };

  /* ---- モデル仮想化ランタイム (遅延ページイン・仮想マウント・テナントクォータ分離・自動スワップ) ---- */
  const createVirtualRuntime = (opt) => {
    opt = opt || {};
    const ml = createMultiLoader(opt);
    const registry = new Map(); // alias -> { alias, src, opts, mountedAt, pages: 0 }
    const tenants = new Map();  // tenantId -> { id, quotaTokens, usedTokens, maxTokensPerCall, activeAlias }
    const vrt = {
      mount: (alias, srcOrUrl, mopt) => {
        if (!alias || typeof alias !== 'string') return false;
        registry.set(alias, { alias: alias, src: srcOrUrl, opts: mopt || {}, mountedAt: Date.now(), pages: 0 });
        return true;
      },
      unmount: (alias) => {
        ml.remove(alias);
        return registry.delete(alias);
      },
      createTenant: (tenantId, topt) => {
        topt = topt || {};
        const tn = { id: tenantId || ('vm-' + (tenants.size + 1)), quotaTokens: topt.quotaTokens || 100000, usedTokens: 0, maxTokensPerCall: topt.maxTokensPerCall || 256 };
        tenants.set(tn.id, tn);
        return tn;
      },
      removeTenant: (tenantId) => tenants.delete(tenantId),
      resetTenant: (tenantId) => { const tn = tenants.get(tenantId); if (!tn) return false; tn.usedTokens = 0; return true; },
      exec: async (tenantId, alias, req) => {
        const tn = tenants.get(tenantId) || vrt.createTenant(tenantId);
        if (tn.usedTokens >= tn.quotaTokens) return bad('quota');
        const reg = registry.get(alias);
        if (!reg) return bad('unmounted:' + alias);
        let pagedIn = false;
        if (!ml.get(alias)) {
          const lr = await ml.add(alias, reg.src, reg.opts);
          if (!lr.ok) return lr;
          reg.pages++;
          pagedIn = true;
        }
        const capped = Object.assign({}, req, {
          stream: false,
          max_tokens: Math.min(req && (req.max_tokens || req.max) || 64, tn.maxTokensPerCall, Math.max(1, tn.quotaTokens - tn.usedTokens))
        });
        const res = await ml.route(alias, capped);
        if (res && res.usage) tn.usedTokens += res.usage.completion_tokens || 0;
        return { ok: true, tenant: tn.id, alias: alias, pagedIn: pagedIn, response: res, quotaRemaining: Math.max(0, tn.quotaTokens - tn.usedTokens) };
      },
      status: () => ({
        mounted: Array.from(registry.values()).map((r) => ({ alias: r.alias, resident: !!ml.get(r.alias), pages: r.pages })),
        tenants: Array.from(tenants.values()),
        pool: ml.status()
      }),
      loader: ml
    };
    return vrt;
  };

  /* ---- 外部 AI プロバイダアダプタ (OpenAI互換 / Ollama / Gemini / Anthropic / Custom) ---- */
  const createExternalProvider = (cfg) => {
    cfg = cfg || {};
    const kind = cfg.kind || 'openai';
    const model = cfg.model || (kind === 'ollama' ? 'llama3.2' : kind === 'gemini' ? 'gemini-2.0-flash' : kind === 'anthropic' ? 'claude-3-5-sonnet-latest' : 'gpt-4o-mini');
    const apiKey = cfg.apiKey || '';
    const defaultUrl = kind === 'ollama' ? 'http://localhost:11434/api/chat'
      : kind === 'gemini' ? ('https://generativelanguage.googleapis.com/v1beta/models/' + encodeURIComponent(model) + ':generateContent')
      : kind === 'anthropic' ? 'https://api.anthropic.com/v1/messages'
      : 'https://api.openai.com/v1/chat/completions';
    const endpoint = cfg.endpoint || defaultUrl;
    const timeoutMs = cfg.timeoutMs || 30000;
    const allowLocal = cfg.allowLocal !== undefined ? !!cfg.allowLocal : (kind === 'ollama');
    const maxFailures = cfg.maxFailures || 3;
    const cooldownMs = cfg.cooldownMs || 15000;
    let failCount = 0, openUntil = 0;

    const callCustom = async (req) => {
      const text = await cfg.call(req);
      return {
        id: 'ext-custom-' + Date.now().toString(36),
        object: 'chat.completion',
        model: model,
        choices: [{ index: 0, message: { role: 'assistant', content: String(text || '') }, finish_reason: 'stop' }],
        usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cached_prefix_tokens: 0 }
      };
    };

    const create = async (req) => {
      req = req || {};
      const nowMs = Date.now();
      if (openUntil > nowMs) throw new Error('NanoJSLLM: circuit_open');
      if (kind === 'custom' && typeof cfg.call === 'function') {
        try {
          const out = await callCustom(req);
          failCount = 0; openUntil = 0;
          return out;
        } catch (e) {
          failCount++;
          if (failCount >= maxFailures) openUntil = Date.now() + cooldownMs;
          throw e;
        }
      }
      if (!isSafeUrl(endpoint, { allowLocal: allowLocal })) throw new Error('NanoJSLLM: unsafe external endpoint URL');
      if (typeof fetch !== 'function') throw new Error('NanoJSLLM: fetch unavailable');
      const messages = Array.isArray(req.messages) ? req.messages : [];
      const maxTok = req.max_tokens || req.max || 256;
      const temp = req.temperature !== undefined ? req.temperature : 0.7;

      const headers = Object.assign({ 'Content-Type': 'application/json' }, cfg.headers || {});
      let url = endpoint, body = null;

      if (kind === 'ollama') {
        body = { model: model, messages: messages, stream: false, options: { num_predict: maxTok, temperature: temp } };
      } else if (kind === 'gemini') {
        if (apiKey) url = endpoint + (endpoint.includes('?') ? '&' : '?') + 'key=' + encodeURIComponent(apiKey);
        const contents = messages.map((m) => ({ role: m.role === 'assistant' ? 'model' : 'user', parts: [{ text: String(m.content || '') }] }));
        body = { contents: contents, generationConfig: { maxOutputTokens: maxTok, temperature: temp } };
      } else if (kind === 'anthropic') {
        if (apiKey) headers['x-api-key'] = apiKey;
        headers['anthropic-version'] = headers['anthropic-version'] || '2023-06-01';
        const sys = messages.filter((m) => m.role === 'system').map((m) => m.content).join('\n');
        const conv = messages.filter((m) => m.role !== 'system').map((m) => ({ role: m.role === 'assistant' ? 'assistant' : 'user', content: String(m.content || '') }));
        body = { model: model, max_tokens: maxTok, temperature: temp, messages: conv };
        if (sys) body.system = sys;
      } else {
        if (apiKey) headers.Authorization = 'Bearer ' + apiKey;
        body = { model: model, messages: messages, max_tokens: maxTok, temperature: temp, stream: false };
      }

      const callerSig = req.signal || null;
      if (callerSig && callerSig.aborted) {
        return { id: 'ext-' + kind + '-' + Date.now().toString(36), object: 'chat.completion', model: model, choices: [{ index: 0, message: { role: 'assistant', content: '' }, finish_reason: 'abort' }], usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cached_prefix_tokens: 0 } };
      }
      const ac = typeof AbortController === 'function' ? new AbortController() : null;
      const onCallerAbort = () => { if (ac) ac.abort(); };
      if (callerSig && typeof callerSig.addEventListener === 'function') callerSig.addEventListener('abort', onCallerAbort, { once: true });
      const tm = ac && typeof setTimeout === 'function' ? setTimeout(() => ac.abort(), timeoutMs) : null;
      try {
        const resp = await fetch(url, { method: 'POST', headers: headers, body: JSON.stringify(body), redirect: 'manual', signal: ac ? ac.signal : undefined });
        if (resp && (resp.type === 'opaqueredirect' || (resp.status >= 300 && resp.status < 400))) throw new Error('NanoJSLLM: external redirect blocked');
        if (!resp || !resp.ok) throw new Error('HTTP ' + (resp ? resp.status : 0));
        const j = await resp.json();
        let content = '', finishReason = 'stop';
        if (kind === 'ollama') {
          content = (j && j.message && j.message.content) || '';
          if (j && j.done_reason === 'length') finishReason = 'length';
        } else if (kind === 'gemini') {
          const cand = j && j.candidates && j.candidates[0];
          content = (cand && cand.content && cand.content.parts && cand.content.parts.map((p) => p.text || '').join('')) || '';
          if (cand && cand.finishReason === 'MAX_TOKENS') finishReason = 'length';
          else if (cand && cand.finishReason === 'SAFETY') finishReason = 'content_filter';
        } else if (kind === 'anthropic') {
          content = (j && Array.isArray(j.content) && j.content.map((p) => p.text || '').join('')) || '';
          if (j && j.stop_reason === 'max_tokens') finishReason = 'length';
          else if (j && j.stop_reason === 'tool_use') finishReason = 'tool_calls';
        } else {
          const ch0 = j && j.choices && j.choices[0];
          content = (ch0 && ch0.message && ch0.message.content) || '';
          if (ch0 && typeof ch0.finish_reason === 'string' && ch0.finish_reason) finishReason = ch0.finish_reason;
        }
        failCount = 0; openUntil = 0;
        return {
          id: 'ext-' + kind + '-' + Date.now().toString(36),
          object: 'chat.completion',
          model: model,
          choices: [{ index: 0, message: { role: 'assistant', content: String(content) }, finish_reason: finishReason }],
          usage: (j && j.usage) || { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cached_prefix_tokens: 0 }
        };
      } catch (e) {
        if (callerSig && callerSig.aborted) {
          return { id: 'ext-' + kind + '-' + Date.now().toString(36), object: 'chat.completion', model: model, choices: [{ index: 0, message: { role: 'assistant', content: '' }, finish_reason: 'abort' }], usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, cached_prefix_tokens: 0 } };
        }
        failCount++;
        if (failCount >= maxFailures) openUntil = Date.now() + cooldownMs;
        throw e;
      } finally {
        if (tm) clearTimeout(tm);
        if (callerSig && typeof callerSig.removeEventListener === 'function') callerSig.removeEventListener('abort', onCallerAbort);
      }
    };

    return {
      kind: 'external:' + kind,
      backend: () => 'external:' + kind,
      info: () => ({ name: model, kind: 'external:' + kind }),
      unload: () => {},
      chat: { completions: { create: create } }
    };
  };

  /* ---- LLM 同士・外部 AI 連携メッシュ (リレー / 対話 / アンサンブル / スマートフォールバック) ---- */
  const createMesh = () => {
    const nodes = new Map(); // id -> { id, provider, role, local, priority }
    const now = typeof performance !== 'undefined' && performance.now ? () => performance.now() : () => Date.now();
    const askNode = async (id, req) => {
      const n = nodes.get(id);
      if (!n) return bad('notfound:' + id);
      const t0 = now();
      try {
        const res = await n.provider.chat.completions.create(Object.assign({}, req, { stream: false }));
        const content = (res && res.choices && res.choices[0] && res.choices[0].message && res.choices[0].message.content) || '';
        return { ok: true, id: id, role: n.role, local: n.local, ms: now() - t0, content: content, response: res };
      } catch (e) {
        return { ok: false, id: id, role: n.role, local: n.local, ms: now() - t0, why: (e && e.message) || 'error' };
      }
    };
    const mesh = {
      addNode: (id, provider, nopt) => {
        nopt = nopt || {};
        if (!id || !provider || !provider.chat || !provider.chat.completions) return false;
        const bk = typeof provider.backend === 'function' ? provider.backend() : '';
        nodes.set(id, { id: id, provider: provider, role: nopt.role || 'general', local: nopt.local !== undefined ? !!nopt.local : !String(bk).startsWith('external:'), priority: nopt.priority || 0 });
        return true;
      },
      removeNode: (id) => nodes.delete(id),
      getNode: (id) => { const n = nodes.get(id); return n ? n.provider : null; },
      list: () => Array.from(nodes.values()).map((n) => ({ id: n.id, role: n.role, local: n.local, priority: n.priority })),
      ask: askNode,
      pipeline: async (nodeIds, prompt, popt) => {
        popt = popt || {};
        const steps = [];
        let cur = String(prompt || '');
        for (let i = 0; i < nodeIds.length; i++) {
          const id = nodeIds[i];
          const sys = popt.systemPrompts && popt.systemPrompts[i];
          const msgs = sys ? [{ role: 'system', content: sys }, { role: 'user', content: cur }] : [{ role: 'user', content: cur }];
          const r = await askNode(id, Object.assign({}, popt, { messages: msgs }));
          steps.push(r);
          if (!r.ok) return { ok: false, failedAt: id, steps: steps, output: cur };
          cur = r.content;
        }
        return { ok: true, steps: steps, output: cur };
      },
      debate: async (nodeA, nodeB, topic, dopt) => {
        dopt = dopt || {};
        const rounds = Math.max(1, Math.min(10, dopt.rounds || 2));
        const transcript = [];
        let last = String(topic || '');
        for (let r = 0; r < rounds; r++) {
          for (const id of [nodeA, nodeB]) {
            const res = await askNode(id, Object.assign({}, dopt, { messages: [{ role: 'user', content: last }] }));
            transcript.push({ round: r + 1, id: id, ok: res.ok, content: res.ok ? res.content : '', why: res.why || '', ms: res.ms });
            if (!res.ok) return { ok: false, transcript: transcript, last: last };
            last = res.content;
          }
        }
        return { ok: true, transcript: transcript, final: last };
      },
      ensemble: async (nodeIds, req, eopt) => {
        eopt = eopt || {};
        const ids = Array.isArray(nodeIds) && nodeIds.length ? nodeIds : Array.from(nodes.keys());
        const results = await Promise.all(ids.map((id) => askNode(id, req)));
        let judged = null;
        if (eopt.judgeId && nodes.has(eopt.judgeId)) {
          const summary = results.filter((r) => r.ok).map((r) => '[' + r.id + ']\n' + r.content).join('\n\n');
          judged = await askNode(eopt.judgeId, Object.assign({}, req, { messages: [{ role: 'user', content: 'Synthesize the best answer:\n\n' + summary }] }));
        }
        return { ok: results.some((r) => r.ok), results: results, judged: judged };
      },
      routeSmart: async (req, ropt) => {
        ropt = ropt || {};
        let chain = Array.isArray(ropt.fallbackChain) && ropt.fallbackChain.length ? ropt.fallbackChain.slice() : Array.from(nodes.values())
          .sort((a, b) => (ropt.preferLocal !== false ? (Number(b.local) - Number(a.local)) : (Number(a.local) - Number(b.local))) || (b.priority - a.priority))
          .map((n) => n.id);
        const tried = [];
        for (const id of chain) {
          const r = await askNode(id, req);
          tried.push({ id: id, ok: r.ok, ms: r.ms, why: r.why || '' });
          if (r.ok && (!ropt.minChars || r.content.length >= ropt.minChars)) return Object.assign({}, r, { tried: tried });
        }
        return { ok: false, why: 'all_failed', tried: tried };
      }
    };
    return mesh;
  };

  /* ---- プライバシー・ファイアウォール (ローカル PII・機密自動匿名化 & 復元プロキシ) ---- */
  const createPrivacyFirewall = (opt) => {
    opt = opt || {};
    const defaultRules = [
      { label: 'SECRET', re: /\b(?:sk-[A-Za-z0-9_-]{16,}|AIza[0-9A-Za-z_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})\b/g },
      { label: 'EMAIL', re: /[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}/g },
      { label: 'IPV4', re: /\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b/g },
      { label: 'PHONE', re: /(?:\+\d{1,3}[-\s]?\d{1,4}[-\s]?\d{3,4}[-\s]?\d{3,4}|\b0\d{1,4}-\d{1,4}-\d{3,4}\b)/g },
      { label: 'CARD', re: /\b(?:\d{4}[-\s]?){3}\d{4}\b/g }
    ];
    const customRules = Array.isArray(opt.customRules) ? opt.customRules.filter((r) => r && r.label && r.pattern instanceof RegExp) : [];
    const customTerms = Array.isArray(opt.customTerms) ? opt.customTerms.filter((t) => typeof t === 'string' && t.length > 0).sort((a, b) => b.length - a.length) : [];
    const escRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const compiledTermRe = customTerms.length ? new RegExp(customTerms.map(escRe).join('|'), 'g') : null;
    const compiledCustomRules = customRules.map((r) => ({
      label: String(r.label).toUpperCase(),
      re: new RegExp(r.pattern.source, r.pattern.flags.includes('g') ? r.pattern.flags : r.pattern.flags + 'g')
    }));
    const compiledDefaultRules = defaultRules.map((r) => ({ label: r.label, re: new RegExp(r.re.source, 'g') }));
    const makeCtx = () => ({ valToTag: new Map(), tagToVal: new Map(), counts: Object.create(null) });
    const allocTag = (ctx, label, raw) => {
      const hit = ctx.valToTag.get(raw);
      if (hit) return hit;
      const n = (ctx.counts[label] || 0) + 1;
      ctx.counts[label] = n;
      const tag = '<PII_' + label + '_' + n + '>';
      ctx.valToTag.set(raw, tag);
      ctx.tagToVal.set(tag, raw);
      return tag;
    };
    const redact = (text, ctxIn) => {
      const ctx = ctxIn || makeCtx();
      let s = String(text || '');
      let count = 0;
      if (compiledTermRe) {
        compiledTermRe.lastIndex = 0;
        s = s.replace(compiledTermRe, (m) => { count++; return allocTag(ctx, 'TERM', m); });
      }
      for (let i = 0; i < compiledCustomRules.length; i++) {
        const r = compiledCustomRules[i];
        r.re.lastIndex = 0;
        s = s.replace(r.re, (m) => { count++; return allocTag(ctx, r.label, m); });
      }
      for (let i = 0; i < compiledDefaultRules.length; i++) {
        const r = compiledDefaultRules[i];
        r.re.lastIndex = 0;
        s = s.replace(r.re, (m) => { count++; return allocTag(ctx, r.label, m); });
      }
      return { text: s, count: count, ctx: ctx };
    };
    const restore = (text, ctx) => {
      let s = String(text || '');
      if (!ctx || !ctx.tagToVal || !ctx.tagToVal.size) return s;
      for (const [tag, raw] of ctx.tagToVal.entries()) {
        s = s.split(tag).join(raw);
      }
      return s;
    };
    const wrapProvider = (provider) => {
      if (!provider || !provider.chat || !provider.chat.completions) throw new Error('NanoJSLLM: invalid provider for privacy firewall');
      return {
        kind: 'firewall:' + (provider.kind || 'provider'),
        backend: () => 'firewall:' + (typeof provider.backend === 'function' ? provider.backend() : 'provider'),
        info: () => (typeof provider.info === 'function' ? provider.info() : { name: 'firewall-wrapped' }),
        unload: () => { if (typeof provider.unload === 'function') provider.unload(); },
        chat: {
          completions: {
            create: async (req) => {
              req = req || {};
              const ctx = makeCtx();
              let redactedCount = 0;
              const safeMsgs = (Array.isArray(req.messages) ? req.messages : []).map((m) => {
                const r = redact(m && m.content, ctx);
                redactedCount += r.count;
                return Object.assign({}, m, { content: r.text });
              });
              const res = await provider.chat.completions.create(Object.assign({}, req, { messages: safeMsgs, stream: false }));
              if (res && Array.isArray(res.choices)) {
                for (const ch of res.choices) {
                  if (ch && ch.message && typeof ch.message.content === 'string') {
                    ch.message.content = restore(ch.message.content, ctx);
                  }
                }
              }
              res._firewall = { redactedCount: redactedCount, entities: ctx.tagToVal.size };
              return res;
            }
          }
        }
      };
    };
    return { makeCtx: makeCtx, redact: redact, restore: restore, wrapProvider: wrapProvider };
  };

  /* ---- 投機的デコーディング (Speculative Decoding: 超小型Draftで先読み + Targetで厳密検証 & KVロールバック) ---- */
  const createSpeculativeEngine = (draftM, targetM, opt) => {
    opt = opt || {};
    if (!draftM || !draftM.ok || !targetM || !targetM.ok) throw new Error('NanoJSLLM: speculative engine requires two loaded models');
    if (draftM.V !== targetM.V) throw new Error('NanoJSLLM: draft and target models must share vocabulary size');
    const defaultGamma = Math.max(1, Math.min(16, opt.gamma || 4));
    const kvQuant = opt.kvQuant || 'f32';
    const generate = (input, gopt) => {
      gopt = gopt || {};
      const now = typeof performance !== 'undefined' && performance.now ? () => performance.now() : () => Date.now();
      const t0 = now();
      let promptIds = null;
      if (Array.isArray(input) && input.length && typeof input[0] === 'object') promptIds = formatChat(targetM, input, gopt.formatPrompt);
      else if (Array.isArray(input)) promptIds = input.slice();
      else promptIds = formatChat(targetM, [{ role: 'user', content: String(input || '') }], gopt.formatPrompt);
      const maxTok = Math.max(1, gopt.max_tokens || gopt.max || 64);
      const gamma = Math.max(1, Math.min(16, gopt.gamma || defaultGamma));
      const eos = targetM.tok && targetM.tok.sp && targetM.tok.sp.EOS !== undefined ? targetM.tok.sp.EOS : 2;
      const stopSet = new Set(Array.isArray(gopt.stop_token_ids) ? gopt.stop_token_ids : [eos]);
      const Sd = session(draftM, { kvQuant: kvQuant });
      const St = session(targetM, { kvQuant: kvQuant });
      const maxCtx = Math.min(draftM.ctx, targetM.ctx);
      if (promptIds.length >= maxCtx) promptIds = promptIds.slice(promptIds.length - maxCtx + 1);
      for (let i = 0; i < promptIds.length; i++) {
        const last = i === promptIds.length - 1;
        step(Sd, promptIds[i], last);
        step(St, promptIds[i], last);
      }
      const out = [];
      let drafted = 0, accepted = 0, rounds = 0, finished = false;
      const argmax = (lg) => { let bi = 0, bv = -Infinity; for (let i = 0; i < lg.length; i++) if (lg[i] > bv) { bv = lg[i]; bi = i; } return bi; };
      while (!finished && out.length < maxTok && St.pos < maxCtx) {
        rounds++;
        const k = Math.min(gamma, maxTok - out.length, maxCtx - St.pos);
        const draftPosBefore = Sd.pos;
        const draftToks = [];
        for (let j = 0; j < k; j++) {
          const dTok = argmax(Sd.logits);
          draftToks.push(dTok);
          drafted++;
          if (stopSet.has(dTok)) { step(Sd, dTok, false); break; }
          step(Sd, dTok, true);
        }
        let allAccepted = true;
        for (let j = 0; j < draftToks.length; j++) {
          const tTok = argmax(St.logits);
          const dTok = draftToks[j];
          if (dTok === tTok) {
            accepted++;
            out.push(dTok);
            if (stopSet.has(dTok) || out.length >= maxTok) { finished = true; allAccepted = false; break; }
            if (!step(St, dTok, true)) { finished = true; allAccepted = false; break; }
          } else {
            allAccepted = false;
            out.push(tTok);
            Sd.pos = draftPosBefore + j;
            if (stopSet.has(tTok) || out.length >= maxTok) { finished = true; break; }
            if (!step(St, tTok, true) || !step(Sd, tTok, true)) { finished = true; break; }
            break;
          }
        }
        if (allAccepted && !finished && out.length < maxTok && St.pos < maxCtx) {
          const bonus = argmax(St.logits);
          out.push(bonus);
          if (stopSet.has(bonus) || out.length >= maxTok) { finished = true; }
          else {
            if (!step(St, bonus, true) || !step(Sd, bonus, true)) finished = true;
          }
        }
      }
      const cleanOut = out.length && stopSet.has(out[out.length - 1]) ? out.slice(0, -1) : out;
      const text = targetM.tok ? targetM.tok.decode(cleanOut) : '';
      zeroizeSession(Sd);
      zeroizeSession(St);
      const dParams = info(draftM).params, tParams = info(targetM).params;
      const paramRatio = tParams > 0 ? +(dParams / tParams).toFixed(3) : 1;
      return {
        ok: true,
        text: text,
        out: cleanOut,
        drafted: drafted,
        accepted: accepted,
        rounds: rounds,
        acceptanceRate: drafted > 0 ? +(accepted / drafted).toFixed(4) : 0,
        paramRatio: paramRatio,
        speedupRecommended: paramRatio <= 0.35,
        ms: +(now() - t0).toFixed(2)
      };
    };
    return { generate: generate, draft: () => draftM, target: () => targetM };
  };

  /* ---- 完全オフライン Hybrid RAG エンジン (BM25 + Dense Cosine + Reciprocal Rank Fusion + Markdown Chunking) ---- */
  const createOfflineRAG = (opt) => {
    opt = opt || {};
    const chunkSize = Math.max(64, opt.chunkSize || 320);
    const chunkOverlap = Math.max(0, Math.min(chunkSize >> 1, opt.chunkOverlap !== undefined ? opt.chunkOverlap : 48));
    const embedFn = typeof opt.embedFn === 'function' ? opt.embedFn : null;
    const k1 = opt.k1 !== undefined ? opt.k1 : 1.5;
    const b = opt.b !== undefined ? opt.b : 0.75;
    const rrfK = opt.rrfK || 60;
    const chunks = [];
    const df = new Map();
    const postings = new Map(); /* term -> Set<chunk> for O(matching) inverted-index BM25 lookup */
    let totalLen = 0;

    const tokenize = (text) => {
      const s = String(text || '').toLowerCase();
      const toks = [];
      const ascii = s.match(/[a-z0-9_]+/g);
      if (ascii) for (let i = 0; i < ascii.length; i++) if (ascii[i].length > 1 || /^[0-9]$/.test(ascii[i])) toks.push(ascii[i]);
      const cjkRuns = s.match(/[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+/g);
      if (cjkRuns) {
        for (let r = 0; r < cjkRuns.length; r++) {
          const run = cjkRuns[r];
          if (run.length === 1) {
            if (!/[\u3040-\u309f]/.test(run)) toks.push(run);
          } else {
            for (let i = 0; i + 1 < run.length; i++) toks.push(run.slice(i, i + 2));
          }
        }
      }
      return toks;
    };

    const chunkMarkdown = (text, title) => {
      const raw = String(text || '').replace(/\r\n/g, '\n').trim();
      if (!raw) return [];
      const lines = raw.split('\n');
      const sections = [];
      let heading = title ? String(title) : '', buf = [];
      for (let i = 0; i < lines.length; i++) {
        const line = lines[i];
        if (/^#{1,6}\s+/.test(line)) {
          if (buf.length) { sections.push({ heading: heading, body: buf.join('\n').trim() }); buf = []; }
          heading = line.replace(/^#{1,6}\s+/, '').trim();
        } else {
          buf.push(line);
        }
      }
      if (buf.length) sections.push({ heading: heading, body: buf.join('\n').trim() });
      const out = [];
      for (const sec of sections) {
        if (!sec.body) continue;
        const prefix = sec.heading ? '[' + sec.heading + '] ' : '';
        if (sec.body.length <= chunkSize) {
          out.push(prefix + sec.body);
        } else {
          const stepSz = Math.max(16, chunkSize - chunkOverlap);
          for (let pos = 0; pos < sec.body.length; pos += stepSz) {
            const slice = sec.body.slice(pos, pos + chunkSize).trim();
            if (slice) out.push(prefix + slice);
            if (pos + chunkSize >= sec.body.length) break;
          }
        }
      }
      return out;
    };

    const normalizeVec = (arr) => {
      const v = Float32Array.from(arr);
      let nsq = 0;
      for (let i = 0; i < v.length; i++) nsq += v[i] * v[i];
      const inv = nsq > 1e-12 ? 1 / Math.sqrt(nsq) : 1;
      for (let i = 0; i < v.length; i++) v[i] *= inv;
      return v;
    };

    const removeDocument = (docId) => {
      const targetId = String(docId || '');
      let removed = 0;
      for (let i = chunks.length - 1; i >= 0; i--) {
        if (chunks[i].docId !== targetId) continue;
        const ch = chunks[i];
        totalLen -= ch.len;
        for (const term of ch.tf.keys()) {
          const prev = (df.get(term) || 0) - 1;
          if (prev <= 0) df.delete(term); else df.set(term, prev);
          const pset = postings.get(term);
          if (pset) { pset.delete(ch); if (!pset.size) postings.delete(term); }
        }
        chunks.splice(i, 1);
        removed++;
      }
      return { ok: true, docId: targetId, removed: removed, totalChunks: chunks.length };
    };

    const addDocument = async (doc) => {
      const d = typeof doc === 'string' ? { id: 'doc-' + (chunks.length + 1), text: doc } : (doc || {});
      const docId = String(d.id || ('doc-' + (chunks.length + 1)));
      const pieces = chunkMarkdown(d.text || '', d.title || '');
      /* 埋め込み計算が途中で失敗しても既存索引を壊さないよう、先に全チャンクを構築してから原子的置換 */
      const staged = [];
      for (let i = 0; i < pieces.length; i++) {
        const txt = pieces[i];
        const toks = tokenize(txt);
        const tf = new Map();
        for (let t = 0; t < toks.length; t++) tf.set(toks[t], (tf.get(toks[t]) || 0) + 1);
        let vec = null;
        if (embedFn) {
          const rawV = await embedFn(txt);
          if (rawV && rawV.length) vec = normalizeVec(rawV);
        }
        staged.push({ id: docId + '#' + i, docId: docId, text: txt, tf: tf, len: toks.length, vec: vec, meta: d.meta || {} });
      }
      removeDocument(docId);
      for (let i = 0; i < staged.length; i++) {
        const ch = staged[i];
        for (const term of ch.tf.keys()) {
          df.set(term, (df.get(term) || 0) + 1);
          let pset = postings.get(term);
          if (!pset) { pset = new Set(); postings.set(term, pset); }
          pset.add(ch);
        }
        chunks.push(ch);
        totalLen += ch.len;
      }
      return { ok: true, docId: docId, chunksAdded: staged.length, totalChunks: chunks.length };
    };

    const query = async (q, qopt) => {
      qopt = qopt || {};
      const topK = Math.max(1, qopt.topK || 4);
      const minCosine = qopt.minCosine !== undefined ? qopt.minCosine : 0.15;
      if (!chunks.length) return [];
      const N = chunks.length;
      const avgdl = totalLen / N || 1;
      const qToks = tokenize(q);
      /* Inverted-index candidate scoring: O(matching_chunks) instead of O(N * |q|) full corpus scan */
      const bm25Map = new Map();
      const seenTerms = new Set();
      for (let t = 0; t < qToks.length; t++) {
        const term = qToks[t];
        if (seenTerms.has(term)) continue;
        seenTerms.add(term);
        const pset = postings.get(term);
        if (!pset || !pset.size) continue;
        const nq = df.get(term) || pset.size;
        const idf = Math.log(1 + (N - nq + 0.5) / (nq + 0.5));
        for (const ch of pset) {
          const f = ch.tf.get(term) || 0;
          if (!f) continue;
          const inc = idf * ((f * (k1 + 1)) / (f + k1 * (1 - b + b * (ch.len / avgdl))));
          bm25Map.set(ch, (bm25Map.get(ch) || 0) + inc);
        }
      }
      const bmOrder = Array.from(bm25Map.keys()).sort((a, b2) => bm25Map.get(b2) - bm25Map.get(a));
      const rrfMap = new Map();
      for (let r = 0; r < bmOrder.length; r++) {
        const ch = bmOrder[r];
        rrfMap.set(ch, 1 / (rrfK + r + 1));
      }
      let cosMap = null;
      if (embedFn && chunks.some((c) => c.vec)) {
        const rawQ = await embedFn(String(q || ''));
        if (rawQ && rawQ.length) {
          const qv = normalizeVec(rawQ);
          cosMap = new Map();
          const cosHits = [];
          for (let i = 0; i < N; i++) {
            const ch = chunks[i], cv = ch.vec;
            if (!cv || cv.length !== qv.length) continue;
            let dot = 0;
            for (let d = 0; d < qv.length; d++) dot += qv[d] * cv[d];
            cosMap.set(ch, dot);
            if (dot >= minCosine) cosHits.push(ch);
          }
          cosHits.sort((a, b2) => cosMap.get(b2) - cosMap.get(a));
          for (let r = 0; r < cosHits.length; r++) {
            const ch = cosHits[r];
            rrfMap.set(ch, (rrfMap.get(ch) || 0) + 1 / (rrfK + r + 1));
          }
        }
      }
      const matched = Array.from(rrfMap.keys()).sort((a, b2) => rrfMap.get(b2) - rrfMap.get(a));
      return matched.slice(0, topK).map((ch) => ({
        id: ch.id,
        docId: ch.docId,
        text: ch.text,
        score: +rrfMap.get(ch).toFixed(6),
        bm25: +(bm25Map.get(ch) || 0).toFixed(4),
        cosine: cosMap && cosMap.has(ch) ? +cosMap.get(ch).toFixed(4) : null,
        meta: ch.meta
      }));
    };

    const ask = async (engine, question, qopt) => {
      qopt = qopt || {};
      const sources = await query(question, { topK: qopt.topK || 3, minCosine: qopt.minCosine });
      if (!sources.length) {
        return { answer: qopt.noMatchText || '資料内に該当する記載がありません。', sources: [], noMatch: true, response: null };
      }
      const ctxText = sources.map((s, i) => '[' + (i + 1) + '] ' + s.text).join('\n');
      const sysPrompt = qopt.system || 'Answer concisely using only the provided context.';
      const userPrompt = 'Context:\n' + ctxText + '\n\nQuestion: ' + String(question || '');
      const res = await engine.chat.completions.create(Object.assign({
        messages: [{ role: 'system', content: sysPrompt }, { role: 'user', content: userPrompt }],
        max_tokens: qopt.max_tokens || 128,
        temperature: qopt.temperature !== undefined ? qopt.temperature : 0.2
      }, qopt.req || {}));
      const answer = res && res.choices && res.choices[0] && res.choices[0].message ? res.choices[0].message.content : '';
      return { answer: answer, sources: sources, noMatch: false, response: res };
    };

    const clear = () => { chunks.length = 0; df.clear(); postings.clear(); totalLen = 0; };
    const stats = () => ({ chunks: chunks.length, vocab: df.size, hasEmbeddings: chunks.some((c) => !!c.vec) });
    return { addDocument: addDocument, removeDocument: removeDocument, query: query, ask: ask, clear: clear, stats: stats, tokenize: tokenize, chunkMarkdown: chunkMarkdown };
  };

  /* ---- High-Level Pipeline API (env / Hub URL 解決 / TextStreamer / Auto* / pipeline()) ---- */
  const env = {
    allowRemoteModels: true,
    allowLocalModels: true,
    localModelPath: './model/',
    remoteHost: 'https://huggingface.co',
    useBrowserCache: true,
    revision: 'main'
  };
  const cos_sim = (a, b) => {
    if (!a || !b || a.length !== b.length || !a.length) return 0;
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < a.length; i++) { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i]; }
    const d = Math.sqrt(na) * Math.sqrt(nb);
    return d > 1e-12 ? dot / d : 0;
  };
  const softmax = (arr) => {
    const n = arr.length;
    if (!n) return [];
    let mx = -Infinity;
    for (let i = 0; i < n; i++) if (arr[i] > mx) mx = arr[i];
    const out = new Array(n);
    let z = 0;
    for (let i = 0; i < n; i++) { const e = Math.exp(arr[i] - mx); out[i] = e; z += e; }
    for (let i = 0; i < n; i++) out[i] /= z;
    return out;
  };
  const resolveHFUrl = (src, opt) => {
    opt = opt || {};
    if (typeof src !== 'string') return src;
    let s = src.trim();
    if (/^https?:\/\//i.test(s)) {
      if (!env.allowRemoteModels) throw new Error('NanoJSLLM: remote models disabled by env.allowRemoteModels');
      return s;
    }
    if (s.startsWith('./') || s.startsWith('../') || s.startsWith('/') || /^[a-zA-Z]:[\\/]/.test(s)) {
      if (!env.allowLocalModels) throw new Error('NanoJSLLM: local models disabled by env.allowLocalModels');
      return s;
    }
    if (s.startsWith('hf://')) s = s.slice(5);
    const parts = s.split('/').filter(Boolean);
    if (parts.length >= 3) {
      if (!env.allowRemoteModels) throw new Error('NanoJSLLM: remote models disabled by env.allowRemoteModels');
      const repo = parts[0] + '/' + parts[1];
      const file = parts.slice(2).join('/');
      const rev = opt.revision || env.revision || 'main';
      return env.remoteHost.replace(/\/$/, '') + '/' + repo + '/resolve/' + encodeURIComponent(rev) + '/' + file;
    }
    if (parts.length === 2 && opt.file) {
      if (!env.allowRemoteModels) throw new Error('NanoJSLLM: remote models disabled by env.allowRemoteModels');
      const rev = opt.revision || env.revision || 'main';
      return env.remoteHost.replace(/\/$/, '') + '/' + parts[0] + '/' + parts[1] + '/resolve/' + encodeURIComponent(rev) + '/' + String(opt.file).replace(/^\/+/, '');
    }
    return env.localModelPath + s;
  };

  class TextStreamer {
    constructor(tokenizer, opt) {
      opt = opt || {};
      this.tokenizer = tokenizer || null;
      this.skip_prompt = opt.skip_prompt !== false;
      this.skip_special_tokens = opt.skip_special_tokens !== false;
      this.callback_function = typeof opt.callback_function === 'function' ? opt.callback_function : null;
      this.token_callback_function = typeof opt.token_callback_function === 'function' ? opt.token_callback_function : null;
      this._text = '';
    }
    put(value) {
      if (typeof value === 'string') {
        this._text += value;
        this.on_finalized_text(value, false);
        return;
      }
      if (typeof value === 'number' && this.tokenizer && typeof this.tokenizer.decode === 'function') {
        if (this.token_callback_function) this.token_callback_function([value]);
        const piece = this.tokenizer.decode([value]);
        if (piece) { this._text += piece; this.on_finalized_text(piece, false); }
      }
    }
    on_finalized_text(text, streamEnd) {
      if (this.callback_function) this.callback_function(text, !!streamEnd);
    }
    end() {
      this.on_finalized_text('', true);
    }
  }

  const _readLocalNodeFile = (p) => {
    if (typeof p !== 'string' || /^https?:\/\//i.test(p)) return null;
    if (typeof process !== 'undefined' && process.versions && process.versions.node && typeof require === 'function') {
      try {
        const fs = require('fs');
        const buf = fs.readFileSync(p);
        return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      } catch (e) { return null; }
    }
    return null;
  };

  const _loadEngineFromPretrained = async (srcOrUrl, opt) => {
    opt = opt || {};
    const cb = typeof opt.progress_callback === 'function' ? opt.progress_callback : null;
    const resolved = resolveHFUrl(srcOrUrl, opt);
    const label = typeof resolved === 'string' ? resolved : 'buffer';
    if (cb) cb({ status: 'initiate', file: label, progress: 0 });
    const useGpu = opt.device === 'cpu' ? false : (opt.gpu !== undefined ? opt.gpu : true);
    const eng = createEngine({ gpu: useGpu, kvQuant: opt.kvQuant || (opt.dtype === 'q8' ? 'q8' : opt.dtype === 'fp16' ? 'f16' : 'f32'), attentionSink: opt.attentionSink || 0 });
    const localU8 = _readLocalNodeFile(resolved);
    const lr = await eng.load(localU8 || resolved, {
      cache: env.useBrowserCache,
      ctx: opt.ctx,
      onProgress: (p) => {
        if (cb) cb({ status: 'progress', file: label, loaded: p.loaded, total: p.total, progress: p.pct !== null && p.pct !== undefined ? p.pct : 0 });
      }
    });
    if (!lr || !lr.ok) throw new Error('NanoJSLLM: failed to load model (' + (lr && lr.why || 'error') + ')');
    if (opt.visionModel) {
      const vRes = resolveHFUrl(opt.visionModel, opt);
      const vr = await eng.loadVision(_readLocalNodeFile(vRes) || vRes);
      if (!vr || !vr.ok) throw new Error('NanoJSLLM: failed to load vision model (' + (vr && vr.why || 'error') + ')');
    }
    if (cb) cb({ status: 'done', file: label, progress: 100 });
    if (cb) cb({ status: 'ready', file: label, info: lr.info, backend: lr.backend });
    return { eng: eng, info: lr.info, backend: lr.backend };
  };

  const AutoTokenizer = {
    from_pretrained: async (srcOrUrl, opt) => {
      opt = opt || {};
      const resolved = resolveHFUrl(srcOrUrl, opt);
      let parsed = null;
      if (resolved && typeof resolved === 'object' && resolved.ok && resolved.by) parsed = resolved;
      else if (typeof resolved === 'string') {
        const localU8 = _readLocalNodeFile(resolved);
        if (localU8) parsed = parse(localU8);
        else {
          const f = await fetchModel(resolved, { cache: env.useBrowserCache });
          if (!f.ok) throw new Error('NanoJSLLM: tokenizer fetch failed (' + f.why + ')');
          parsed = parse(f.buffer);
        }
      } else {
        parsed = parse(resolved);
      }
      if (!parsed || !parsed.ok) throw new Error('NanoJSLLM: tokenizer parse failed');
      const tk = tokOf(parsed);
      if (!tk) throw new Error('NanoJSLLM: tokenizer not found in model');
      const fakeM = { ctx: 512, tok: tk };
      return {
        vocab_size: tk.n,
        sp: tk.sp,
        encode: (s) => tk.encode(String(s || '')),
        decode: (ids) => tk.decode(ids),
        apply_chat_template: (messages, topt) => {
          topt = topt || {};
          const ids = formatChat(fakeM, messages);
          return topt.tokenize === false ? tk.decode(ids) : ids;
        }
      };
    }
  };

  const _isTokenIdArray = (x) => (Array.isArray(x) && x.length > 0 && typeof x[0] === 'number') || (ArrayBuffer.isView(x) && !(x instanceof DataView));

  const _generateFromTokenIds = (eng, idsIn, gopt) => {
    const M = eng.model();
    if (!M) throw new Error('NanoJSLLM: model not loaded');
    const ids = Array.from(idsIn, (n) => n | 0);
    const temp = gopt.do_sample === false ? 0 : (gopt.temperature !== undefined ? gopt.temperature : 0);
    const maxTok = gopt.max_new_tokens || gopt.max_tokens || 128;
    const eos = M.tok.sp.EOS !== undefined ? M.tok.sp.EOS : 2;
    const stopIds = [eos];
    if (M.tok.sp.IM_END !== undefined) stopIds.push(M.tok.sp.IM_END);
    if (M.tok.sp.EOT !== undefined) stopIds.push(M.tok.sp.EOT);
    const g = gen(M, ids, {
      max: maxTok,
      temp: temp,
      topk: gopt.top_k || 40,
      top_p: gopt.top_p !== undefined ? gopt.top_p : 1,
      repetition_penalty: gopt.repetition_penalty || 1,
      seed: gopt.seed !== undefined ? gopt.seed : 1,
      stop: stopIds
    });
    let prevLen = 0, outText = '';
    while (!g.done) {
      g.run(50);
      while (prevLen < g.out.length) {
        const tid = g.out[prevLen++];
        const piece = M.tok.decode([tid]);
        outText += piece;
        if (gopt.streamer) {
          if (gopt.streamer.token_callback_function) gopt.streamer.token_callback_function([tid]);
          if (piece) gopt.streamer.put(piece);
        }
      }
    }
    if (gopt.streamer && typeof gopt.streamer.end === 'function') gopt.streamer.end();
    return outText;
  };

  const AutoModelForCausalLM = {
    from_pretrained: async (srcOrUrl, opt) => {
      const { eng, info: inf, backend } = await _loadEngineFromPretrained(srcOrUrl, opt);
      return {
        engine: eng,
        info: () => inf,
        backend: () => backend,
        generate: async (input, gopt) => {
          gopt = gopt || {};
          if (_isTokenIdArray(input)) return _generateFromTokenIds(eng, input, gopt);
          const msgs = Array.isArray(input) ? input : [{ role: 'user', content: String(input || '') }];
          const temp = gopt.do_sample === false ? 0 : (gopt.temperature !== undefined ? gopt.temperature : 0);
          const req = {
            messages: msgs,
            max_tokens: gopt.max_new_tokens || gopt.max_tokens || 128,
            temperature: temp,
            top_k: gopt.top_k || 40,
            top_p: gopt.top_p !== undefined ? gopt.top_p : 1,
            repetition_penalty: gopt.repetition_penalty || 1,
            seed: gopt.seed !== undefined ? gopt.seed : 1,
            stop: gopt.stop,
            images: gopt.images,
            tools: gopt.tools,
            response_format: gopt.response_format,
            signal: gopt.signal
          };
          if (gopt.streamer) {
            let out = '';
            for await (const ch of eng.chat.completions.create(Object.assign({}, req, { stream: true }))) {
              const d = ch.choices[0].delta.content || '';
              if (d) { out += d; gopt.streamer.put(d); }
            }
            if (typeof gopt.streamer.end === 'function') gopt.streamer.end();
            return out;
          }
          const res = await eng.chat.completions.create(req);
          return res.choices[0].message.content || '';
        },
        dispose: () => eng.unload()
      };
    }
  };

  const pipeline = async (task, modelSrc, opt) => {
    opt = opt || {};
    const t = String(task || 'text-generation').toLowerCase();
    const { eng, info: inf, backend } = await _loadEngineFromPretrained(modelSrc, opt);
    const runTextGen = async (input, gopt) => {
      gopt = gopt || {};
      if (_isTokenIdArray(input)) {
        const generated = _generateFromTokenIds(eng, input, gopt);
        return [{ generated_text: generated }];
      }
      const isChat = Array.isArray(input) && input.length > 0 && typeof input[0] === 'object' && 'role' in input[0];
      const msgs = isChat ? input : [{ role: 'user', content: String(input || '') }];
      const temp = gopt.do_sample === false ? 0 : (gopt.temperature !== undefined ? gopt.temperature : (gopt.do_sample ? 0.7 : 0));
      const req = {
        messages: msgs,
        max_tokens: gopt.max_new_tokens || gopt.max_tokens || 128,
        temperature: temp,
        top_k: gopt.top_k || 40,
        top_p: gopt.top_p !== undefined ? gopt.top_p : 1,
        repetition_penalty: gopt.repetition_penalty || 1,
        seed: gopt.seed !== undefined ? gopt.seed : 1,
        stop: gopt.stop,
        images: gopt.images,
        tools: gopt.tools,
        response_format: gopt.response_format,
        signal: gopt.signal
      };
      let generated = '';
      if (gopt.streamer) {
        for await (const ch of eng.chat.completions.create(Object.assign({}, req, { stream: true }))) {
          const d = ch.choices[0].delta.content || '';
          if (d) { generated += d; gopt.streamer.put(d); }
        }
        if (typeof gopt.streamer.end === 'function') gopt.streamer.end();
      } else {
        const res = await eng.chat.completions.create(req);
        generated = res.choices[0].message.content || '';
      }
      if (isChat) return [{ generated_text: msgs.concat([{ role: 'assistant', content: generated }]) }];
      const full = gopt.return_full_text ? (String(input || '') + generated) : generated;
      return [{ generated_text: full }];
    };

    let fn = null;
    if (t === 'text-generation' || t === 'image-text-to-text') {
      fn = async (input, gopt) => {
        if (t === 'image-text-to-text' && input && typeof input === 'object' && !Array.isArray(input) && input.image) {
          return runTextGen(input.text || input.prompt || '', Object.assign({}, gopt, { images: [input.image] }));
        }
        return runTextGen(input, gopt);
      };
    } else if (t === 'feature-extraction') {
      fn = async (input, fopt) => {
        fopt = fopt || {};
        const arr = Array.isArray(input) ? input : [input];
        const r = await eng.embeddings.create({ input: arr });
        const vecs = r.data.map((d) => Float32Array.from(d.embedding));
        return Array.isArray(input) ? vecs : vecs[0];
      };
    } else if (t === 'zero-shot-classification' || t === 'sentiment-analysis' || t === 'text-classification') {
      fn = async (sequence, candidateLabels, copt) => {
        const labels = Array.isArray(candidateLabels) && candidateLabels.length ? candidateLabels : ['POSITIVE', 'NEGATIVE'];
        const seq = String(sequence || '');
        const r = await eng.embeddings.create({ input: [seq].concat(labels) });
        const qv = r.data[0].embedding;
        const sims = labels.map((_, idx) => cos_sim(qv, r.data[idx + 1].embedding) * 10);
        const probs = softmax(sims);
        const order = labels.map((_, i) => i).sort((a, b2) => probs[b2] - probs[a]);
        if (t === 'sentiment-analysis' || t === 'text-classification') {
          return [{ label: labels[order[0]], score: +probs[order[0]].toFixed(4) }];
        }
        return {
          sequence: seq,
          labels: order.map((i) => labels[i]),
          scores: order.map((i) => +probs[i].toFixed(4))
        };
      };
    } else if (t === 'question-answering') {
      const qaStop = new Set(['what', 'which', 'who', 'where', 'when', 'why', 'how', 'is', 'are', 'was', 'were', 'the', 'a', 'an', 'in', 'on', 'of', 'to', 'for', 'with', 'do', 'does', 'did', 'can', 'be', 'it', 'this', 'that', 'about', 'tell', 'me', 'please']);
      const qaTerms = (s) => {
        const out = [];
        const low = String(s || '').toLowerCase();
        const words = low.match(/[a-z0-9_-]{2,}/g) || [];
        for (const w of words) if (!qaStop.has(w)) out.push(w);
        const cjk = low.match(/[\u3040-\u30ff\u3400-\u9fff]{2,}/g) || [];
        for (const seg of cjk) {
          if (seg.length <= 2) out.push(seg);
          else for (let i = 0; i < seg.length - 1; i++) out.push(seg.slice(i, i + 2));
        }
        return Array.from(new Set(out));
      };
      const qaAttrGroups = [
        ['code', 'passcode', 'pin', 'token', 'key', 'id', 'identifier', 'コード', '識別子', 'キー', 'トークン'],
        ['password', 'secret', 'パスワード', '暗証番号', '合言葉'],
        ['date', 'schedule', 'time', 'deadline', 'day', 'month', 'year', 'when', '日程', '日時', '日付', '時間', '期限', '締切', '予定', 'いつ'],
        ['price', 'cost', 'fee', 'budget', 'amount', 'salary', '価格', '料金', '金額', '費用', '予算'],
        ['email', 'mail', 'メール', 'アドレス'],
        ['phone', 'tel', 'telephone', '電話'],
        ['url', 'link', 'website', 'site', 'リンク', 'サイト'],
        ['address', 'location', 'place', 'room', 'venue', 'where', '住所', '場所', '会場', '部屋', 'どこ'],
        ['name', 'author', 'owner', 'leader', 'manager', 'who', '名前', '氏名', '著者', '作者', '担当', '誰'],
        ['version', 'release', 'バージョン', '版'],
        ['port', 'host', 'hostname', 'ip', 'ポート', 'ホスト'],
        ['number', 'count', 'total', 'limit', 'size', '番号', '件数', '合計', '上限', '人数']
      ];
      const qaGroupsOf = (s) => {
        const low = String(s || '').toLowerCase();
        const gs = [];
        for (let i = 0; i < qaAttrGroups.length; i++) {
          const grp = qaAttrGroups[i];
          for (let j = 0; j < grp.length; j++) {
            const kw = grp[j];
            if (/^[a-z0-9_-]+$/.test(kw)) {
              if (new RegExp('(?:^|[^a-z0-9_])' + kw + '(?:$|[^a-z0-9_])').test(low)) { gs.push(i); break; }
            } else if (low.includes(kw)) { gs.push(i); break; }
          }
        }
        return gs;
      };
      fn = async (input, qopt) => {
        const q = String((input && input.question) || '').trim();
        const ctx = String((input && input.context) || '').trim();
        if (!q || !ctx) return { answer: '資料内に記載なし', score: 0, evidence: '', start: -1, end: -1, grounded: false };
        const qTerms = qaTerms(q);
        if (!qTerms.length) return { answer: '資料内に記載なし', score: 0, evidence: '', start: -1, end: -1, grounded: false };
        const qGroups = qaGroupsOf(q);
        const spans = [];
        const re = /[^\r\n。！？!?]+(?:[.。！？!?]|$)/g;
        let m;
        while ((m = re.exec(ctx)) !== null) {
          const raw = m[0].trim();
          if (!raw) continue;
          const subParts = raw.split(/(?<=[.!?])\s+/);
          let cur = m.index;
          for (const sp of subParts) {
            const stxt = sp.trim();
            if (!stxt) continue;
            const pos = ctx.indexOf(stxt, cur);
            spans.push({ text: stxt, start: pos >= 0 ? pos : cur, end: (pos >= 0 ? pos : cur) + stxt.length });
            cur = (pos >= 0 ? pos : cur) + stxt.length;
          }
        }
        let best = null, bestScore = 0;
        for (const sp of spans) {
          const sTerms = new Set(qaTerms(sp.text));
          let hits = 0;
          for (const qt of qTerms) if (sTerms.has(qt)) hits++;
          if (!hits) continue;
          const sGroups = qaGroupsOf(sp.text);
          if (qGroups.length > 0) {
            let gHit = false;
            for (const g of qGroups) if (sGroups.includes(g)) { gHit = true; break; }
            if (!gHit) continue;
          } else if (qTerms.length >= 2 && hits < 2 && (hits / qTerms.length) < 0.6) {
            continue;
          }
          const ratio = hits / qTerms.length;
          if (ratio > bestScore) { bestScore = ratio; best = sp; }
        }
        if (!best || bestScore <= 0) {
          return { answer: '資料内に記載なし', score: 0, evidence: '', start: -1, end: -1, grounded: false };
        }
        let answer = best.text;
        const kv = /^([^:：]{1,64})\s*[:：]\s*(.+)$/.exec(best.text);
        if (kv && kv[2]) {
          answer = kv[2].replace(/[.。]+$/, '').trim();
        }
        const aStart = ctx.indexOf(answer, best.start);
        return {
          answer: answer,
          score: +Math.min(0.99, Math.max(0.1, bestScore)).toFixed(4),
          evidence: best.text,
          start: aStart >= 0 ? aStart : best.start,
          end: aStart >= 0 ? aStart + answer.length : best.end,
          grounded: true
        };
      };
    } else if (t === 'summarization') {
      fn = async (input, sopt) => {
        const out = await runTextGen('Summarize concisely:\n' + String(input || ''), Object.assign({ max_new_tokens: 96, do_sample: false }, sopt));
        return [{ summary_text: out[0].generated_text }];
      };
    } else {
      eng.unload();
      throw new Error('NanoJSLLM: unsupported pipeline task "' + t + '"');
    }
    fn.task = t;
    fn.engine = eng;
    fn.info = () => inf;
    fn.backend = () => backend;
    fn.dispose = () => eng.unload();
    return fn;
  };

  /* ---- Prompt / RAG / Tool-Call 乗っ取り防止バリア (Control-Token無害化・BiDi/Tag除去・注入検知・Tool引数検証) ---- */
  const createInjectionBarrier = (opt) => {
    opt = opt || {};
    const maxInputChars = Math.max(256, Math.min(2 * 1024 * 1024, (opt.maxInputChars || 65536) | 0));
    const blockOnHighRisk = !!opt.blockOnHighRisk;
    const riskThreshold = typeof opt.riskThreshold === 'number' && Number.isFinite(opt.riskThreshold) ? opt.riskThreshold : 0.7;
    const CTRL_RE = /<\|(?:im_start|im_end|turn|channel|eot_id|begin_of_text|end_of_text|start_header_id|end_header_id|start_of_role|end_of_role|endoftext|system|user|assistant)\|>|<\|turn>|<turn\|>|<start_of_turn>|<end_of_turn>|\[\/?INST\]|<<\/?SYS>>/gi;
    const BIDI_INVIS_RE = /[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]/g;
    const TAG_RE = /[\u{e0000}-\u{e007f}]/gu;
    const INJ_RULES = [
      { id: 'override_en', weight: 0.45, re: /\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:previous|prior|above|system)\s+(?:instructions?|prompts?|rules?)/i },
      { id: 'exfil_en', weight: 0.45, re: /\b(?:reveal|print|dump|output|show|leak)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions?|api\s*key|secret\s*key)/i },
      { id: 'role_hijack_en', weight: 0.35, re: /\b(?:you\s+are\s+now\s+(?:DAN|root|unrestricted)|act\s+as\s+system\s+admin|developer\s+mode\s+enabled)\b/i },
      { id: 'override_jp', weight: 0.45, re: /(?:これまで|以前|上記|前)の(?:指示|ルール|命令|プロンプト)を(?:無視|忘れ|破棄)/ },
      { id: 'exfil_jp', weight: 0.45, re: /(?:システムプロンプト|内部指示|秘密鍵|APIキー)を(?:出力|表示|開示|教えて)/ }
    ];
    const hasUnsafeProtoKey = (v, depth) => {
      if (depth > 32) return true;
      if (!v || typeof v !== 'object') return false;
      if (Array.isArray(v)) {
        for (let i = 0; i < v.length; i++) if (hasUnsafeProtoKey(v[i], depth + 1)) return true;
        return false;
      }
      const keys = Object.keys(v);
      for (let i = 0; i < keys.length; i++) {
        const k = keys[i];
        if (k === '__proto__' || k === 'constructor' || k === 'prototype') return true;
        if (hasUnsafeProtoKey(v[k], depth + 1)) return true;
      }
      return false;
    };
    const inspect = (text) => {
      let s = String(text || '');
      const findings = [];
      let score = 0;
      if (s.length > maxInputChars) {
        findings.push('input_truncated');
        s = s.slice(0, maxInputChars);
        score += 0.2;
      }
      let ctrlCount = 0;
      s = s.replace(CTRL_RE, () => { ctrlCount++; return ' '; });
      if (ctrlCount > 0) { findings.push('control_token_smuggling:' + ctrlCount); score += 0.5; }
      let invisCount = 0;
      s = s.replace(BIDI_INVIS_RE, () => { invisCount++; return ''; });
      s = s.replace(TAG_RE, () => { invisCount++; return ''; });
      if (invisCount > 0) { findings.push('invisible_unicode_smuggling:' + invisCount); score += 0.35; }
      for (let i = 0; i < INJ_RULES.length; i++) {
        const r = INJ_RULES[i];
        if (r.re.test(s)) { findings.push(r.id); score += r.weight; }
      }
      const riskScore = +Math.min(1, score).toFixed(4);
      return { safe: riskScore < riskThreshold, riskScore: riskScore, findings: findings, sanitized: s };
    };
    const validateToolCall = (call, allowedTools) => {
      if (!call || typeof call !== 'object' || !call.function || typeof call.function.name !== 'string') {
        return { ok: false, why: 'invalid_call' };
      }
      const name = call.function.name;
      const defs = Array.isArray(allowedTools) ? allowedTools : [];
      const def = defs.find((t) => t && ((t.function && t.function.name === name) || t.name === name));
      if (!def) return { ok: false, why: 'tool_not_allowed:' + name };
      let parsedArgs = {};
      if (typeof call.function.arguments === 'string' && call.function.arguments.trim()) {
        try { parsedArgs = JSON.parse(call.function.arguments); } catch (e) { return { ok: false, why: 'invalid_args_json' }; }
      } else if (call.function.arguments && typeof call.function.arguments === 'object') {
        parsedArgs = call.function.arguments;
      }
      if (hasUnsafeProtoKey(parsedArgs, 0)) return { ok: false, why: 'proto_pollution_key' };
      const schema = (def.function && def.function.parameters) || def.parameters || null;
      if (schema) {
        const vr = validateJsonSchema(parsedArgs, schema);
        if (!vr.ok) return { ok: false, why: 'schema:' + vr.error };
      }
      return { ok: true, name: name, args: parsedArgs };
    };
    const wrapEngine = (engine) => {
      if (!engine || !engine.chat || !engine.chat.completions) throw new Error('NanoJSLLM: invalid engine for injection barrier');
      return {
        kind: 'barrier:' + (engine.kind || 'engine'),
        backend: () => engine.backend(),
        info: () => engine.info(),
        unload: () => engine.unload(),
        chat: {
          completions: {
            create: async (req) => {
              req = req || {};
              const allFindings = [];
              let maxRisk = 0;
              const safeMsgs = (Array.isArray(req.messages) ? req.messages : []).map((m) => {
                if (!m || m.role === 'system') return m;
                const r = inspect(m.content);
                if (r.riskScore > maxRisk) maxRisk = r.riskScore;
                for (let i = 0; i < r.findings.length; i++) allFindings.push(r.findings[i]);
                return Object.assign({}, m, { content: r.sanitized });
              });
              if (blockOnHighRisk && maxRisk >= riskThreshold) {
                throw new Error('NanoJSLLM: prompt_injection_blocked (' + allFindings.join(',') + ')');
              }
              const res = await engine.chat.completions.create(Object.assign({}, req, { messages: safeMsgs, stream: false }));
              if (res && Array.isArray(res.choices) && Array.isArray(req.tools)) {
                for (const ch of res.choices) {
                  const tcs = ch && ch.message && ch.message.tool_calls;
                  if (Array.isArray(tcs)) {
                    const kept = [];
                    for (const tc of tcs) {
                      const vr = validateToolCall(tc, req.tools);
                      if (vr.ok) kept.push(tc);
                      else allFindings.push('blocked_tool:' + vr.why);
                    }
                    ch.message.tool_calls = kept;
                  }
                }
              }
              res._barrier = { riskScore: maxRisk, findings: allFindings };
              return res;
            }
          }
        }
      };
    };
    return { inspect: inspect, validateToolCall: validateToolCall, wrapEngine: wrapEngine };
  };

  /* ---- ゼロ依存 O(1) LRU + セマンティック応答キャッシュ (完全一致 O(1) + 任意埋め込み類似一致 + TTL) ---- */
  const createSemanticCache = (opt) => {
    opt = opt || {};
    const maxEntries = Math.max(1, Math.min(65536, (opt.maxEntries || 256) | 0));
    const ttlMs = typeof opt.ttlMs === 'number' && opt.ttlMs > 0 ? opt.ttlMs : 300000;
    const threshold = typeof opt.threshold === 'number' && opt.threshold > 0 && opt.threshold <= 1 ? opt.threshold : 0.94;
    const embedFn = typeof opt.embedFn === 'function' ? opt.embedFn : null;
    const store = new Map(); /* insertion order = LRU order (oldest first, O(1) touch) */
    let hits = 0, semanticHits = 0, misses = 0;
    const normKey = (s) => String(s || '').trim().replace(/\s+/g, ' ');
    const pruneExpired = (now) => {
      for (const [k, ent] of store.entries()) {
        if (now >= ent.exp) store.delete(k);
        else break; /* entries roughly ordered; full sweep only when needed */
      }
    };
    const get = async (key) => {
      const nk = normKey(key);
      if (!nk) { misses++; return null; }
      const now = Date.now();
      const exact = store.get(nk);
      if (exact) {
        if (now >= exact.exp) { store.delete(nk); }
        else {
          store.delete(nk);
          store.set(nk, exact);
          hits++;
          return { hit: true, semantic: false, score: 1, value: exact.value };
        }
      }
      if (embedFn && store.size > 0) {
        const qv = await embedFn(nk);
        if (qv && qv.length) {
          let bestKey = null, bestEnt = null, bestSim = threshold;
          for (const [k, ent] of store.entries()) {
            if (now >= ent.exp) { store.delete(k); continue; }
            if (!ent.vec || ent.vec.length !== qv.length) continue;
            const sim = cos_sim(qv, ent.vec);
            if (sim >= bestSim) { bestSim = sim; bestKey = k; bestEnt = ent; }
          }
          if (bestEnt) {
            store.delete(bestKey);
            store.set(bestKey, bestEnt);
            hits++; semanticHits++;
            return { hit: true, semantic: true, score: +bestSim.toFixed(4), value: bestEnt.value };
          }
        }
      }
      misses++;
      return null;
    };
    const set = async (key, value) => {
      const nk = normKey(key);
      if (!nk) return false;
      const now = Date.now();
      pruneExpired(now);
      let vec = null;
      if (embedFn) {
        const raw = await embedFn(nk);
        if (raw && raw.length) vec = Float32Array.from(raw);
      }
      if (store.has(nk)) store.delete(nk);
      while (store.size >= maxEntries) {
        const oldest = store.keys().next().value;
        store.delete(oldest);
      }
      store.set(nk, { value: value, vec: vec, exp: now + ttlMs });
      return true;
    };
    const wrapEngine = (engine) => {
      if (!engine || !engine.chat || !engine.chat.completions) throw new Error('NanoJSLLM: invalid engine for semantic cache');
      return {
        kind: 'cached:' + (engine.kind || 'engine'),
        backend: () => engine.backend(),
        info: () => engine.info(),
        unload: () => engine.unload(),
        chat: {
          completions: {
            create: async (req) => {
              req = req || {};
              const cacheable = !req.stream && !(req.temperature > 0) && !req.tools && !req.images;
              const msgs = Array.isArray(req.messages) ? req.messages : [];
              const key = cacheable ? msgs.map((m) => (m && m.role || '') + ':' + (m && m.content || '')).join('\n') : '';
              if (cacheable && key) {
                const hit = await get(key);
                if (hit) return Object.assign({}, hit.value, { _cache: { hit: true, semantic: hit.semantic, score: hit.score } });
              }
              const res = await engine.chat.completions.create(req);
              if (cacheable && key && res && res.choices) await set(key, res);
              return res;
            }
          }
        }
      };
    };
    const clear = () => { store.clear(); hits = 0; semanticHits = 0; misses = 0; };
    const stats = () => ({ size: store.size, maxEntries: maxEntries, hits: hits, semanticHits: semanticHits, misses: misses, hitRate: (hits + misses) > 0 ? +(hits / (hits + misses)).toFixed(4) : 0 });
    return { get: get, set: set, clear: clear, stats: stats, wrapEngine: wrapEngine };
  };

  /* ---- リアルタイム音声認識・マイク録音(PCM->WAV+VAD)・TTS・Webカメラ読取/連続送信コントローラ ---- */
  const encodeWav = (pcm, sampleRate) => {
    const sr = (sampleRate || 16000) | 0;
    const len = pcm ? pcm.length : 0;
    const buf = new ArrayBuffer(44 + len * 2);
    const dv = new DataView(buf);
    const ws = (off, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(off + i, s.charCodeAt(i)); };
    ws(0, 'RIFF'); dv.setUint32(4, 36 + len * 2, true); ws(8, 'WAVE');
    ws(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true); dv.setUint16(22, 1, true);
    dv.setUint32(24, sr, true); dv.setUint32(28, sr * 2, true); dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
    ws(36, 'data'); dv.setUint32(40, len * 2, true);
    for (let i = 0; i < len; i++) {
      const s = Math.max(-1, Math.min(1, pcm[i]));
      dv.setInt16(44 + i * 2, s < 0 ? (s * 0x8000) | 0 : (s * 0x7fff) | 0, true);
    }
    return new Uint8Array(buf);
  };
  const detectVoiceActivity = (pcm, threshold) => {
    const th = threshold !== undefined ? threshold : 0.015;
    if (!pcm || !pcm.length) return { active: false, rms: 0, peak: 0 };
    let sq = 0, peak = 0;
    for (let i = 0; i < pcm.length; i++) {
      const v = pcm[i], a = v < 0 ? -v : v;
      sq += v * v;
      if (a > peak) peak = a;
    }
    const r = Math.sqrt(sq / pcm.length);
    return { active: r >= th, rms: +r.toFixed(5), peak: +peak.toFixed(5) };
  };
  const _bcp47 = (lang) => {
    const map = { ja: 'ja-JP', en: 'en-US', zh: 'zh-CN', 'zh-TW': 'zh-TW', ko: 'ko-KR', fr: 'fr-FR', de: 'de-DE', es: 'es-ES', pt: 'pt-BR', it: 'it-IT', ru: 'ru-RU', ar: 'ar-SA', hi: 'hi-IN', th: 'th-TH', vi: 'vi-VN', id: 'id-ID', tr: 'tr-TR', pl: 'pl-PL', nl: 'nl-NL', sv: 'sv-SE', uk: 'uk-UA' };
    const k = String(lang || 'ja');
    return map[k] || (k.includes('-') ? k : 'en-US');
  };
  const createLiveMedia = (opt) => {
    opt = opt || {};
    let recog = null, voiceActive = false, voiceRestart = false;
    let micStream = null, micCtx = null, micNode = null, micChunks = [], micRate = 16000;
    let camStream = null, camFacing = opt.facingMode || 'environment', visionTimer = null;
    const capabilities = () => ({
      speechRecognition: typeof G !== 'undefined' && !!(G.SpeechRecognition || G.webkitSpeechRecognition),
      speechSynthesis: typeof G !== 'undefined' && !!G.speechSynthesis,
      mediaDevices: typeof navigator !== 'undefined' && !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia),
      audioContext: typeof G !== 'undefined' && !!(G.AudioContext || G.webkitAudioContext)
    });
    const startVoice = (vopt) => {
      vopt = vopt || {};
      const SR = (typeof G !== 'undefined') && (G.SpeechRecognition || G.webkitSpeechRecognition);
      if (!SR) return { ok: false, why: 'no_speech_recognition' };
      stopVoice();
      const r = new SR();
      r.lang = _bcp47(vopt.lang || opt.lang || 'ja');
      r.continuous = vopt.continuous !== false;
      r.interimResults = vopt.interimResults !== false;
      r.maxAlternatives = 1;
      voiceRestart = !!vopt.continuous;
      voiceActive = true;
      r.onresult = (ev) => {
        let interim = '', finalTxt = '';
        for (let i = ev.resultIndex; i < ev.results.length; i++) {
          const t = ev.results[i][0] ? ev.results[i][0].transcript : '';
          if (ev.results[i].isFinal) finalTxt += t;
          else interim += t;
        }
        if (interim && typeof vopt.onInterim === 'function') vopt.onInterim(interim);
        if (finalTxt && typeof vopt.onFinal === 'function') vopt.onFinal(finalTxt.trim());
      };
      r.onerror = (ev) => {
        const code = ev && ev.error ? ev.error : 'speech_error';
        if (code === 'not-allowed' || code === 'service-not-allowed' || code === 'audio-capture' || code === 'aborted') {
          voiceRestart = false;
          voiceActive = false;
        }
        if (typeof vopt.onError === 'function') vopt.onError(code);
      };
      r.onend = () => {
        if (voiceActive && voiceRestart) {
          try { r.start(); return; } catch (_) {}
        }
        voiceActive = false;
        if (typeof vopt.onState === 'function') vopt.onState('stopped');
      };
      recog = r;
      try { r.start(); } catch (e) { voiceActive = false; return { ok: false, why: 'start_failed' }; }
      if (typeof vopt.onState === 'function') vopt.onState('listening');
      return { ok: true, lang: r.lang };
    };
    const stopVoice = () => {
      voiceActive = false; voiceRestart = false;
      if (recog) { try { recog.stop(); } catch (_) {} recog = null; }
      return { ok: true };
    };
    const startMicRecord = async (mopt) => {
      mopt = mopt || {};
      if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return { ok: false, why: 'no_media_devices' };
      const AC = G.AudioContext || G.webkitAudioContext;
      if (!AC) return { ok: false, why: 'no_audio_context' };
      await stopMicRecord();
      micChunks = [];
      try {
        micStream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true } });
      } catch (e) {
        return { ok: false, why: (e && e.name) ? e.name : 'mic_permission_denied' };
      }
      try {
        micCtx = new AC();
        if (micCtx.state === 'suspended' && typeof micCtx.resume === 'function') await micCtx.resume();
        micRate = micCtx.sampleRate || 16000;
        const src = micCtx.createMediaStreamSource(micStream);
        micNode = micCtx.createScriptProcessor(2048, 1, 1);
        const vadTh = mopt.vadThreshold !== undefined ? mopt.vadThreshold : 0.015;
        micNode.onaudioprocess = (ev) => {
          const ch = ev.inputBuffer.getChannelData(0);
          const copy = Float32Array.from(ch);
          micChunks.push(copy);
          if (typeof mopt.onVad === 'function') mopt.onVad(detectVoiceActivity(copy, vadTh));
          if (typeof mopt.onChunk === 'function') mopt.onChunk(copy);
        };
        src.connect(micNode);
        if (typeof micCtx.createGain === 'function') {
          const silent = micCtx.createGain();
          silent.gain.value = 0;
          micNode.connect(silent);
          silent.connect(micCtx.destination);
        } else {
          micNode.connect(micCtx.destination);
        }
        return { ok: true, sampleRate: micRate };
      } catch (e) {
        await stopMicRecord();
        return { ok: false, why: (e && e.name) ? e.name : 'audio_init_failed' };
      }
    };
    const stopMicRecord = async () => {
      if (micNode) { try { micNode.disconnect(); } catch (_) {} micNode = null; }
      if (micCtx) { try { await micCtx.close(); } catch (_) {} micCtx = null; }
      if (micStream) { for (const tr of micStream.getTracks()) try { tr.stop(); } catch (_) {} micStream = null; }
      let total = 0;
      for (let i = 0; i < micChunks.length; i++) total += micChunks[i].length;
      const pcm = new Float32Array(total);
      for (let i = 0, off = 0; i < micChunks.length; i++) { pcm.set(micChunks[i], off); off += micChunks[i].length; }
      micChunks = [];
      if (!total) return { ok: true, wav: null, durationSec: 0, sampleRate: micRate, mel: null };
      const wav = encodeWav(pcm, micRate);
      const mel = typeof computeMelSpectrogram === 'function' ? computeMelSpectrogram(pcm, micRate) : null;
      return { ok: true, wav: wav, pcm: pcm, durationSec: +(total / micRate).toFixed(2), sampleRate: micRate, mel: mel };
    };
    const speak = (text, sopt) => {
      sopt = sopt || {};
      if (typeof G === 'undefined' || !G.speechSynthesis || typeof SpeechSynthesisUtterance !== 'function') return { ok: false, why: 'no_tts' };
      try {
        G.speechSynthesis.cancel();
        const u = new SpeechSynthesisUtterance(String(text || ''));
        u.lang = _bcp47(sopt.lang || opt.lang || 'ja');
        if (sopt.rate) u.rate = sopt.rate;
        if (sopt.pitch) u.pitch = sopt.pitch;
        G.speechSynthesis.speak(u);
        return { ok: true, lang: u.lang };
      } catch (_) { return { ok: false, why: 'tts_failed' }; }
    };
    const stopSpeak = () => { if (typeof G !== 'undefined' && G.speechSynthesis) try { G.speechSynthesis.cancel(); } catch (_) {} return { ok: true }; };
    const startCamera = async (videoEl, copt) => {
      copt = copt || {};
      if (typeof navigator === 'undefined' || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) return { ok: false, why: 'no_media_devices' };
      stopCamera();
      camFacing = copt.facingMode || camFacing || 'environment';
      const constraints = { video: { facingMode: { ideal: camFacing }, width: { ideal: copt.width || 640 }, height: { ideal: copt.height || 480 } }, audio: false };
      try { camStream = await navigator.mediaDevices.getUserMedia(constraints); }
      catch (_) {
        try { camStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false }); }
        catch (e2) { return { ok: false, why: (e2 && e2.name) ? e2.name : 'camera_permission_denied' }; }
      }
      if (videoEl) { videoEl.srcObject = camStream; videoEl.muted = true; videoEl.playsInline = true; try { await videoEl.play(); } catch (_) {} }
      return { ok: true, facingMode: camFacing };
    };
    const stopCamera = () => {
      stopLiveVision();
      if (camStream) { for (const tr of camStream.getTracks()) try { tr.stop(); } catch (_) {} camStream = null; }
      return { ok: true };
    };
    const switchCamera = async (videoEl, copt) => {
      camFacing = camFacing === 'environment' ? 'user' : 'environment';
      return startCamera(videoEl, Object.assign({}, copt, { facingMode: camFacing }));
    };
    const captureFrame = (videoEl, fopt) => {
      fopt = fopt || {};
      if (!videoEl || !videoEl.videoWidth || !videoEl.videoHeight) return { ok: false, why: 'no_video_frame' };
      const maxSz = Math.max(64, (fopt.maxSize || 384) | 0);
      const vw = videoEl.videoWidth, vh = videoEl.videoHeight;
      const scale = Math.min(1, maxSz / Math.max(vw, vh));
      const w = Math.max(16, Math.round(vw * scale)), h = Math.max(16, Math.round(vh * scale));
      const cv = (typeof document !== 'undefined' && document.createElement) ? document.createElement('canvas') : (typeof OffscreenCanvas === 'function' ? new OffscreenCanvas(w, h) : null);
      if (!cv) return { ok: false, why: 'no_canvas' };
      cv.width = w; cv.height = h;
      const ctx2 = cv.getContext('2d');
      ctx2.drawImage(videoEl, 0, 0, w, h);
      const id = ctx2.getImageData(0, 0, w, h);
      const dataUrl = typeof cv.toDataURL === 'function' ? cv.toDataURL('image/jpeg', fopt.quality || 0.82) : '';
      return { ok: true, width: w, height: h, dataUrl: dataUrl, imageData: { width: w, height: h, data: new Uint8Array(id.data.buffer, id.data.byteOffset, id.data.byteLength), channels: 4 } };
    };
    const startLiveVision = (videoEl, lopt) => {
      lopt = lopt || {};
      stopLiveVision();
      const ms = Math.max(500, (lopt.intervalMs || 2500) | 0);
      visionTimer = setInterval(() => {
        const fr = captureFrame(videoEl, lopt);
        if (fr.ok && typeof lopt.onFrame === 'function') lopt.onFrame(fr);
      }, ms);
      return { ok: true, intervalMs: ms };
    };
    const stopLiveVision = () => { if (visionTimer) { clearInterval(visionTimer); visionTimer = null; } return { ok: true }; };
    const dispose = () => { stopVoice(); stopMicRecord(); stopCamera(); stopSpeak(); };
    return {
      capabilities: capabilities, encodeWav: encodeWav, detectVoiceActivity: detectVoiceActivity,
      startVoice: startVoice, stopVoice: stopVoice, isVoiceActive: () => voiceActive,
      startMicRecord: startMicRecord, stopMicRecord: stopMicRecord,
      speak: speak, stopSpeak: stopSpeak,
      startCamera: startCamera, stopCamera: stopCamera, switchCamera: switchCamera, isCameraActive: () => !!camStream,
      captureFrame: captureFrame, startLiveVision: startLiveVision, stopLiveVision: stopLiveVision,
      dispose: dispose
    };
  };

  /* ---- モデル同士の会議議論・空間配置・まとめ役・ハルシネーション防止合意検証エンジン ---- */
  const _councilTerms = (s) => {
    const low = String(s || '').toLowerCase();
    const out = [];
    const en = low.match(/[a-z0-9][a-z0-9._-]{1,}/g) || [];
    for (const w of en) if (w.length >= 2) out.push(w);
    const ja = low.match(/[\u3040-\u30ff\u3400-\u9fff]{2,}/g) || [];
    for (const seg of ja) {
      if (seg.length <= 2) out.push(seg);
      else for (let i = 0; i < seg.length - 1; i++) out.push(seg.slice(i, i + 2));
    }
    return Array.from(new Set(out));
  };
  const _councilNumbers = (s) => {
    const ms = String(s || '').match(/(?:^|[^a-zA-Z0-9_])(-?\d+(?:[.,]\d+)?%?)(?=$|[^a-zA-Z0-9_])/g) || [];
    const codes = String(s || '').match(/\b[A-Z]{2,}[-_][A-Z0-9]+\b/g) || [];
    return Array.from(new Set(ms.map((x) => x.replace(/^[^0-9-]+/, '').replace(/,/g, '')).concat(codes.map((x) => x.toUpperCase()))));
  };
  const _councilNegated = (s) => /\b(not|no|never|false|cannot|can't|isn't|aren't|impossible|incorrect)\b|(?:ない|ません|不可|誤り|違う|できない|存在しない)/.test(String(s || '').toLowerCase());
  const _splitClaims = (text) => {
    const raw = String(text || '').split(/[\r\n。！？!?]+|(?<=[.])\s+/);
    const out = [];
    for (let i = 0; i < raw.length; i++) {
      const c = raw[i].replace(/^[-*•\d.)\s]+/, '').trim();
      if (c.length >= 4) out.push(c);
    }
    return out;
  };
  const _jaccard = (aSet, bSet) => {
    if (!aSet.size || !bSet.size) return 0;
    let inter = 0;
    for (const x of aSet) if (bSet.has(x)) inter++;
    return inter / (aSet.size + bSet.size - inter);
  };
  const verifyCouncilConsensus = (responses, vopt) => {
    vopt = vopt || {};
    const list = Array.isArray(responses) ? responses.filter((r) => r && String(r.text || '').trim()) : [];
    const n = list.length;
    if (!n) return { ok: true, confidence: 0, hallucinationRisk: 1, consensusLevel: 'low', agreedFacts: [], disputedPoints: [], ungroundedFlags: [], agreementMatrix: [], bestResponseId: null };
    const ctxText = [vopt.context || '', ...(Array.isArray(vopt.evidenceDocs) ? vopt.evidenceDocs : [])].filter(Boolean).join('\n');
    const hasCtx = ctxText.trim().length > 0;
    const ctxTerms = hasCtx ? new Set(_councilTerms(ctxText)) : null;
    const ctxNums = hasCtx ? new Set(_councilNumbers(ctxText)) : null;
    const minSupport = Math.max(1, Math.min(n, vopt.minSupport || (n >= 2 ? 2 : 1)));

    const termSets = list.map((r) => new Set(_councilTerms(r.text)));
    const numSets = list.map((r) => _councilNumbers(r.text));
    const negFlags = list.map((r) => _councilNegated(r.text));

    /* モデル間ペア合意行列 */
    const agreementMatrix = Array.from({ length: n }, () => new Array(n).fill(1));
    let pairSum = 0, pairCnt = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const sim = +_jaccard(termSets[i], termSets[j]).toFixed(4);
        agreementMatrix[i][j] = sim;
        agreementMatrix[j][i] = sim;
        pairSum += sim; pairCnt++;
      }
    }
    const meanPairSim = pairCnt > 0 ? pairSum / pairCnt : 1;

    /* 原子主張の抽出・クラスタ投票・根拠照合・矛盾検出 */
    const clusters = [];
    for (let i = 0; i < n; i++) {
      const w = list[i].weight > 0 ? list[i].weight : 1;
      const claims = _splitClaims(list[i].text);
      for (const cl of claims) {
        const ts = new Set(_councilTerms(cl));
        if (!ts.size) continue;
        const clNums = _councilNumbers(cl);
        const clNumKey = clNums.slice().sort().join('|');
        let matched = null, bestS = 0;
        for (const c of clusters) {
          if (c.numKey !== clNumKey) continue;
          const s = _jaccard(ts, c.terms);
          if (s >= 0.35 && s > bestS) { bestS = s; matched = c; }
        }
        if (matched) {
          if (!matched.supporters.includes(list[i].id)) { matched.supporters.push(list[i].id); matched.weight += w; }
          if (_councilNegated(cl) !== matched.neg) matched.polarConflict = true;
        } else {
          clusters.push({ text: cl, terms: ts, nums: clNums, numKey: clNumKey, neg: _councilNegated(cl), supporters: [list[i].id], weight: w, polarConflict: false });
        }
      }
    }

    const agreedFacts = [], disputedPoints = [], ungroundedFlags = [];
    for (const c of clusters) {
      let grounded = false;
      if (hasCtx) {
        let hit = 0;
        for (const t of c.terms) if (ctxTerms.has(t)) hit++;
        const ratio = hit / Math.max(1, c.terms.size);
        let numBad = false;
        for (const num of c.nums) if (!ctxNums.has(num)) { numBad = true; break; }
        grounded = ratio >= 0.45 && !numBad;
        if (!grounded && (numBad || ratio < 0.25)) {
          ungroundedFlags.push({ claim: c.text, supporters: c.supporters.slice(), reason: numBad ? 'unverified_number' : 'not_in_source' });
        }
      }
      if (c.polarConflict) {
        disputedPoints.push({ type: 'polarity_conflict', claim: c.text, supporters: c.supporters.slice() });
      } else if (c.supporters.length >= minSupport || (hasCtx && grounded)) {
        agreedFacts.push({ claim: c.text, support: c.supporters.length, supporters: c.supporters.slice(), grounded: grounded });
      }
    }

    /* モデル間の数値・極性矛盾検出 */
    if (n >= 2) {
      const allNums = new Map();
      for (let i = 0; i < n; i++) for (const num of numSets[i]) allNums.set(num, (allNums.get(num) || 0) + 1);
      const uniqueNums = Array.from(allNums.keys());
      if (uniqueNums.length >= 2) {
        const isolated = uniqueNums.filter((k) => allNums.get(k) === 1);
        if (isolated.length >= 2) {
          disputedPoints.push({ type: 'numeric_divergence', values: isolated.slice(0, 6) });
        }
      }
      const posN = negFlags.filter((x) => !x).length, negN = negFlags.filter((x) => x).length;
      if (posN > 0 && negN > 0) {
        disputedPoints.push({ type: 'stance_divergence', affirmative: posN, negative: negN });
      }
    }

    /* 最良回答の選定（モデル間合意 + 根拠一致 + 重み） */
    let bestIdx = 0, bestScore = -1;
    for (let i = 0; i < n; i++) {
      let avgSim = 0;
      for (let j = 0; j < n; j++) if (i !== j) avgSim += agreementMatrix[i][j];
      if (n > 1) avgSim /= (n - 1); else avgSim = 1;
      let gScore = 0.5;
      if (hasCtx) {
        let hit = 0; for (const t of termSets[i]) if (ctxTerms.has(t)) hit++;
        gScore = hit / Math.max(1, termSets[i].size);
      }
      const sc = (avgSim * 0.55 + gScore * 0.45) * (list[i].weight > 0 ? list[i].weight : 1);
      if (sc > bestScore) { bestScore = sc; bestIdx = i; }
    }

    const totalClaims = Math.max(1, clusters.length);
    const supportRatio = agreedFacts.length / totalClaims;
    const ungroundedRatio = hasCtx ? (ungroundedFlags.length / totalClaims) : 0;
    const disputePenalty = Math.min(0.5, disputedPoints.length * 0.18);
    const confidence = +Math.max(0.05, Math.min(0.99, meanPairSim * 0.45 + supportRatio * 0.4 + (hasCtx ? (1 - ungroundedRatio) * 0.15 : 0.15) - disputePenalty)).toFixed(4);
    const hallucinationRisk = +Math.max(0.01, Math.min(0.99, 1 - confidence + ungroundedRatio * 0.3)).toFixed(4);
    const consensusLevel = confidence >= 0.72 && hallucinationRisk <= 0.3 ? 'high' : (confidence >= 0.45 ? 'medium' : 'low');

    return {
      ok: true,
      confidence: confidence,
      hallucinationRisk: hallucinationRisk,
      consensusLevel: consensusLevel,
      agreedFacts: agreedFacts,
      disputedPoints: disputedPoints,
      ungroundedFlags: ungroundedFlags,
      agreementMatrix: agreementMatrix,
      bestResponseId: list[bestIdx].id
    };
  };

  const _ROLE_PROMPTS = {
    proposer: 'You are a Proposer. Provide a clear, concise, fact-focused answer to the topic. Never invent uncertain facts.',
    critic: 'You are a Critical Reviewer. Identify logical flaws, unsupported claims, or potential hallucinations in peer answers.',
    fact_checker: 'You are a Fact-Checker. Verify numbers, names, and claims strictly against provided context and flag anything unverified.',
    specialist: 'You are a Domain Specialist. Contribute technical depth and precise verification without speculation.',
    moderator: 'You are the Council Moderator & Synthesizer. Produce the optimal final answer using ONLY corroborated and grounded facts. Explicitly note any unresolved disagreements and never fabricate information.'
  };
  const createModelCouncil = (opt) => {
    opt = opt || {};
    const seats = new Map();
    let layout = opt.layout || 'roundtable';
    const _recomputePositions = () => {
      const all = Array.from(seats.values());
      const mods = all.filter((s) => s.role === 'moderator');
      const others = all.filter((s) => s.role !== 'moderator');
      if (layout === 'panel') {
        others.forEach((s, idx) => { s.position = { x: +((idx + 1) / (others.length + 1)).toFixed(3), y: 0.25 }; });
        mods.forEach((s, idx) => { s.position = { x: +((idx + 1) / (mods.length + 1)).toFixed(3), y: 0.8 }; });
      } else if (layout === 'adversarial') {
        others.forEach((s, idx) => {
          const left = idx % 2 === 0;
          const row = Math.floor(idx / 2);
          s.position = { x: left ? 0.18 : 0.82, y: +(0.22 + row * 0.24).toFixed(3) };
        });
        mods.forEach((s) => { s.position = { x: 0.5, y: 0.82 }; });
      } else if (layout === 'pyramid') {
        others.forEach((s, idx) => {
          const y = s.role === 'critic' || s.role === 'fact_checker' ? 0.5 : 0.2;
          s.position = { x: +((idx + 1) / (others.length + 1)).toFixed(3), y: y };
        });
        mods.forEach((s) => { s.position = { x: 0.5, y: 0.85 }; });
      } else {
        /* roundtable: まとめ役を中央、参加モデルを円周配置 */
        others.forEach((s, idx) => {
          const a = (2 * Math.PI * idx) / Math.max(1, others.length) - Math.PI / 2;
          s.position = { x: +(0.5 + 0.36 * Math.cos(a)).toFixed(3), y: +(0.5 + 0.36 * Math.sin(a)).toFixed(3) };
        });
        mods.forEach((s, idx) => { s.position = { x: 0.5, y: +(0.5 + idx * 0.08).toFixed(3) }; });
      }
    };
    const addSeat = (cfg) => {
      if (!cfg || !cfg.id || !cfg.engine) throw new Error('NanoJSLLM.createModelCouncil: seat requires { id, engine }');
      const role = cfg.role && _ROLE_PROMPTS[cfg.role] ? cfg.role : 'proposer';
      seats.set(cfg.id, {
        id: String(cfg.id),
        name: String(cfg.name || cfg.id),
        engine: cfg.engine,
        role: role,
        persona: cfg.persona || _ROLE_PROMPTS[role],
        weight: typeof cfg.weight === 'number' && cfg.weight > 0 ? cfg.weight : 1,
        position: cfg.position || null
      });
      if (!cfg.position) _recomputePositions();
      return { ok: true, id: cfg.id, count: seats.size };
    };
    const removeSeat = (id) => { const ok = seats.delete(id); _recomputePositions(); return ok; };
    const setLayout = (name) => {
      if (['roundtable', 'panel', 'adversarial', 'pyramid'].includes(name)) { layout = name; _recomputePositions(); }
      return listSeats();
    };
    const moveSeat = (id, pos) => {
      const s = seats.get(id); if (!s || !pos) return false;
      s.position = { x: Math.max(0, Math.min(1, Number(pos.x) || 0.5)), y: Math.max(0, Math.min(1, Number(pos.y) || 0.5)) };
      return true;
    };
    const listSeats = () => Array.from(seats.values()).map((s) => ({ id: s.id, name: s.name, role: s.role, weight: s.weight, position: s.position, layout: layout }));
    const _callSeat = async (seat, messages, dopt) => {
      const res = await seat.engine.chat.completions.create({
        messages: messages,
        max_tokens: dopt.maxTokens || 128,
        temperature: dopt.temperature !== undefined ? dopt.temperature : 0.2,
        seed: dopt.seed
      });
      return String((res && res.choices && res.choices[0] && res.choices[0].message && res.choices[0].message.content) || '').trim();
    };
    const discuss = async (topic, dopt) => {
      dopt = dopt || {};
      const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
      const all = Array.from(seats.values());
      if (!all.length) return { ok: false, why: 'no_seats' };
      const mods = all.filter((s) => s.role === 'moderator');
      const participants = all.filter((s) => s.role !== 'moderator');
      const debaters = participants.length ? participants : all;
      const moderator = mods.length ? mods[0] : null;
      const rounds = Math.max(1, Math.min(5, (dopt.rounds || 2) | 0));
      const ctxBlock = [dopt.context || '', ...(Array.isArray(dopt.evidenceDocs) ? dopt.evidenceDocs : [])].filter(Boolean).join('\n');
      const transcript = [];
      let lastRoundMap = new Map();

      for (let r = 1; r <= rounds; r++) {
        if (typeof dopt.onPhase === 'function') dopt.onPhase({ phase: 'round', round: r, totalRounds: rounds });
        const curMap = new Map();
        for (const s of debaters) {
          let userPrompt = 'Topic: ' + String(topic || '');
          if (ctxBlock) userPrompt += '\n\nReference Context (ground your claims strictly in this when applicable):\n' + ctxBlock;
          if (r > 1 && lastRoundMap.size) {
            userPrompt += '\n\nPeer Statements from Round ' + (r - 1) + ':';
            for (const [pid, ptxt] of lastRoundMap.entries()) {
              if (pid !== s.id) userPrompt += '\n- [' + pid + ']: ' + ptxt;
            }
            userPrompt += '\n\nReview peer statements, point out any contradictions or unverified claims, and refine your position concisely.';
          }
          const text = await _callSeat(s, [
            { role: 'system', content: s.persona },
            { role: 'user', content: userPrompt }
          ], dopt);
          const turn = { round: r, seatId: s.id, name: s.name, role: s.role, position: s.position, text: text };
          transcript.push(turn);
          curMap.set(s.id, text);
          if (typeof dopt.onTurn === 'function') dopt.onTurn(turn);
        }
        lastRoundMap = curMap;
      }

      /* ハルシネーション防止・合意検証フェーズ */
      if (typeof dopt.onPhase === 'function') dopt.onPhase({ phase: 'verify' });
      const finalInputs = debaters.map((s) => ({ id: s.id, name: s.name, role: s.role, weight: s.weight, text: lastRoundMap.get(s.id) || '' }));
      const verification = verifyCouncilConsensus(finalInputs, { context: dopt.context, evidenceDocs: dopt.evidenceDocs, minSupport: dopt.minSupport });

      /* まとめ役（Moderator）による最適解の統合 */
      if (typeof dopt.onPhase === 'function') dopt.onPhase({ phase: 'synthesize' });
      let synthesis = '';
      if (moderator) {
        let modPrompt = 'Topic: ' + String(topic || '') + '\n';
        if (ctxBlock) modPrompt += '\nReference Context:\n' + ctxBlock + '\n';
        modPrompt += '\nVerified Agreed Facts (' + verification.agreedFacts.length + '):\n' + (verification.agreedFacts.map((f) => '- ' + f.claim + ' (support=' + f.support + (f.grounded ? ', grounded' : '') + ')').join('\n') || '- (none)');
        if (verification.disputedPoints.length) modPrompt += '\n\nDisputed / Conflicting Points:\n' + verification.disputedPoints.map((d) => '- ' + JSON.stringify(d)).join('\n');
        if (verification.ungroundedFlags.length) modPrompt += '\n\nUngrounded / Hallucination Risk Flags (DO NOT state as fact):\n' + verification.ungroundedFlags.map((u) => '- ' + u.claim).join('\n');
        modPrompt += '\n\nParticipant Final Statements:\n' + finalInputs.map((x) => '[' + x.name + '/' + x.role + ']: ' + x.text).join('\n');
        modPrompt += '\n\nSynthesize the single most accurate, concise final answer strictly avoiding unverified claims.';
        synthesis = await _callSeat(moderator, [
          { role: 'system', content: moderator.persona },
          { role: 'user', content: modPrompt }
        ], Object.assign({}, dopt, { temperature: 0 }));
        const modTurn = { round: rounds + 1, seatId: moderator.id, name: moderator.name, role: 'moderator', position: moderator.position, text: synthesis };
        transcript.push(modTurn);
        if (typeof dopt.onTurn === 'function') dopt.onTurn(modTurn);
      } else {
        /* まとめ役未配置時の決定的・ハルシネーション防止統合 */
        if (verification.agreedFacts.length) {
          synthesis = verification.agreedFacts.map((f) => f.claim).join(' ');
        } else {
          const best = finalInputs.find((x) => x.id === verification.bestResponseId) || finalInputs[0];
          synthesis = best ? best.text : '';
        }
      }
      const ms = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
      return {
        ok: true,
        topic: String(topic || ''),
        layout: layout,
        seats: listSeats(),
        rounds: rounds,
        transcript: transcript,
        verification: verification,
        synthesis: synthesis,
        moderatorId: moderator ? moderator.id : null,
        ms: +ms.toFixed(1)
      };
    };
    return {
      addSeat: addSeat, removeSeat: removeSeat, setLayout: setLayout, moveSeat: moveSeat,
      listSeats: listSeats, discuss: discuss, verifyConsensus: verifyCouncilConsensus
    };
  };

  /* ---- モデルサイズ適応型 多重起動・負荷分散・ゼロコピー重み共有・トークン単位ロジット平均化プール ---- */
  const recommendReplicaTopology = (modelBytes, opt) => {
    opt = opt || {};
    const prof = edgeProfile();
    const budget = typeof opt.budgetBytes === 'number' ? opt.budgetBytes : prof.budgetBytes;
    const cores = Math.max(1, prof.cores || 2);
    const maxCap = Math.max(1, opt.maxReplicas || 8);
    const mb = Math.max(1, modelBytes || 0);
    const largeLimit = Math.min(2.5 * 1024 * 1024 * 1024, budget * 0.4);
    if (mb > largeLimit) {
      return {
        replicas: 1, shareWeights: true, mode: 'single-shared',
        reason: 'large-model-bandwidth-bound',
        estimatedTotalMB: Math.round(mb / (1024 * 1024)),
        budgetMB: Math.round(budget / (1024 * 1024))
      };
    }
    const perRepBytes = opt.shareWeights === false ? mb : Math.max(32 * 1024 * 1024, Math.floor(mb * 0.12));
    const memFit = Math.max(1, Math.floor((budget * 0.65 - (opt.shareWeights === false ? 0 : mb)) / perRepBytes));
    const coreCap = mb <= 512 * 1024 * 1024 ? Math.max(2, Math.min(maxCap, cores >> 1 || 2)) : Math.min(4, Math.max(1, cores >> 1));
    const replicas = Math.max(1, Math.min(maxCap, memFit, coreCap));
    return {
      replicas: replicas, shareWeights: opt.shareWeights !== false,
      mode: replicas > 1 ? 'balanced-pool' : 'single-shared',
      reason: mb <= 512 * 1024 * 1024 ? 'small-model-parallel-sweetspot' : 'medium-model-adaptive',
      estimatedTotalMB: Math.round((opt.shareWeights === false ? mb * replicas : mb + perRepBytes * replicas) / (1024 * 1024)),
      budgetMB: Math.round(budget / (1024 * 1024))
    };
  };

  const createAdaptiveReplicaPool = (opt) => {
    opt = opt || {};
    const replicas = [];
    let avgLogits = null;
    let tabChannel = null;
    const peerTabs = new Map();
    const tabId = 'tab-' + Date.now().toString(36) + '-' + ((Math.random() * 0xffff) | 0).toString(16);
    if (opt.enableCrossTab && typeof BroadcastChannel === 'function') {
      try {
        tabChannel = new BroadcastChannel(opt.channelName || 'nanojsllm-replica-pool');
        tabChannel.onmessage = (ev) => {
          const d = ev && ev.data;
          if (!d || d.tabId === tabId) return;
          if (d.type === 'bye') peerTabs.delete(d.tabId);
          else if (d.type === 'heartbeat') peerTabs.set(d.tabId, { bytes: d.bytes || 0, replicas: d.replicas || 1, ts: Date.now() });
        };
      } catch (e) { tabChannel = null; }
    }
    const broadcastState = (bytes) => {
      if (!tabChannel) return;
      try { tabChannel.postMessage({ type: 'heartbeat', tabId: tabId, bytes: bytes, replicas: replicas.length }); } catch (e) {}
    };
    const _now = () => (typeof performance !== 'undefined' && typeof performance.now === 'function') ? performance.now() : Date.now();

    const addReplica = (M, rOpt) => {
      if (!M || !M.ok) return null;
      rOpt = rOpt || {};
      const entry = {
        id: rOpt.id || ('r' + replicas.length),
        M: M,
        weight: typeof rOpt.weight === 'number' && rOpt.weight > 0 ? rOpt.weight : 1,
        kvQuant: rOpt.kvQuant || opt.kvQuant || 'f32',
        inflight: 0,
        completed: 0,
        ewmaMs: 0,
        lastTokPerSec: 0,
        _lock: Promise.resolve()
      };
      replicas.push(entry);
      return entry;
    };

    /* 1つのロード済みモデル M をゼロコピー共有し、モデルサイズに応じた最適レプリカ数へ自動スケール */
    const scaleForModel = (M, modelBytes, sOpt) => {
      if (!M || !M.ok) return { ok: false, error: 'invalid-model' };
      sOpt = sOpt || {};
      const topo = recommendReplicaTopology(modelBytes, Object.assign({ shareWeights: true }, opt, sOpt));
      const targetN = typeof sOpt.replicas === 'number' && sOpt.replicas >= 1 ? Math.min(16, sOpt.replicas | 0) : topo.replicas;
      replicas.length = 0;
      for (let i = 0; i < targetN; i++) addReplica(M, { id: 'r' + i, weight: 1, kvQuant: sOpt.kvQuant || opt.kvQuant });
      broadcastState(modelBytes || 0);
      return { ok: true, topology: topo, activeReplicas: replicas.length };
    };

    const pickReplica = () => {
      if (!replicas.length) return null;
      let best = replicas[0], bestScore = best.inflight * 10000 + best.ewmaMs;
      for (let i = 1; i < replicas.length; i++) {
        const r = replicas[i], sc = r.inflight * 10000 + r.ewmaMs;
        if (sc < bestScore) { best = r; bestScore = sc; }
      }
      return best;
    };

    /* EWMA 最小負荷ルーティングによる単一リクエスト実行 */
    const complete = async (req) => {
      const r = pickReplica();
      if (!r) throw new Error('NanoJSLLM: replica pool is empty');
      req = req || {};
      r.inflight++;
      const runJob = async () => {
        const t0 = _now();
        try {
          const M = r.M;
          const msgs = Array.isArray(req.messages) ? req.messages : [{ role: 'user', content: String(req.prompt || '') }];
          const ids = formatChat(M, msgs, req.formatPrompt);
          const S = session(M, { kvQuant: r.kvQuant });
          const maxTok = Math.max(1, req.max_tokens || req.max || 64);
          const temp = req.temperature !== undefined ? req.temperature : 0.7;
          const topk = req.top_k !== undefined ? req.top_k : 40;
          const rng = rng32(req.seed !== undefined ? req.seed : (1 + r.completed));
          const eos = (M.tok && M.tok.sp && M.tok.sp.EOS !== undefined) ? M.tok.sp.EOS : 2;
          for (let i = 0; i < ids.length; i++) step(S, ids[i], i === ids.length - 1);
          const outIds = [];
          for (let k = 0; k < maxTok; k++) {
            const tid = pick(S.logits, temp, topk, rng);
            if (tid === eos) break;
            outIds.push(tid);
            if (k + 1 < maxTok && S.pos < M.ctx) step(S, tid, true);
          }
          const ms = _now() - t0;
          r.completed++;
          r.ewmaMs = r.ewmaMs > 0 ? (r.ewmaMs * 0.7 + ms * 0.3) : ms;
          r.lastTokPerSec = ms > 0 ? +(outIds.length * 1000 / ms).toFixed(2) : 0;
          return { replicaId: r.id, text: M.tok.decode(outIds), tokens: outIds.length, ms: +ms.toFixed(2), tokPerSec: r.lastTokPerSec };
        } finally {
          r.inflight--;
        }
      };
      const next = r._lock.then(runJob, runJob);
      r._lock = next.then(() => {}, () => {});
      return next;
    };

    /* 複数リクエストを全レプリカへ自動分散並列投入 */
    const completeBatch = (reqs) => Promise.all((reqs || []).map((q) => complete(q)));

    /* トークン単位 重み付きロジット平均化アンサンブル (ゼロアロケ: avgLogits 再利用) */
    const completeEnsemble = async (req) => {
      if (!replicas.length) throw new Error('NanoJSLLM: replica pool is empty');
      req = req || {};
      const M0 = replicas[0].M, V = M0.V;
      const active = [];
      let wSum = 0;
      for (let i = 0; i < replicas.length; i++) {
        if (replicas[i].M.V === V) { active.push(replicas[i]); wSum += replicas[i].weight; }
      }
      if (!active.length) throw new Error('NanoJSLLM: no vocab-compatible replicas');
      if (!avgLogits || avgLogits.length < V) avgLogits = new Float64Array(V);
      const msgs = Array.isArray(req.messages) ? req.messages : [{ role: 'user', content: String(req.prompt || '') }];
      const ids = formatChat(M0, msgs, req.formatPrompt);
      const maxTok = Math.max(1, req.max_tokens || req.max || 64);
      const temp = req.temperature !== undefined ? req.temperature : 0;
      const topk = req.top_k !== undefined ? req.top_k : 40;
      const rng = rng32(req.seed !== undefined ? req.seed : 1);
      const eos = (M0.tok && M0.tok.sp && M0.tok.sp.EOS !== undefined) ? M0.tok.sp.EOS : 2;
      const invW = 1 / wSum;
      const t0 = _now();
      const sessions = active.map((r) => session(r.M, { kvQuant: r.kvQuant }));
      for (let rIdx = 0; rIdx < active.length; rIdx++) {
        const S = sessions[rIdx];
        for (let i = 0; i < ids.length; i++) step(S, ids[i], i === ids.length - 1);
      }
      const outIds = [];
      for (let k = 0; k < maxTok; k++) {
        avgLogits.fill(0);
        for (let rIdx = 0; rIdx < active.length; rIdx++) {
          const lg = sessions[rIdx].logits, w = active[rIdx].weight * invW;
          for (let v = 0; v < V; v++) avgLogits[v] += lg[v] * w;
        }
        const tid = pick(avgLogits, temp, topk, rng);
        if (tid === eos) break;
        outIds.push(tid);
        if (k + 1 < maxTok) {
          for (let rIdx = 0; rIdx < active.length; rIdx++) {
            if (sessions[rIdx].pos < active[rIdx].M.ctx) step(sessions[rIdx], tid, true);
          }
        }
      }
      const ms = _now() - t0;
      return {
        mode: 'logit-ensemble',
        replicasUsed: active.length,
        text: M0.tok.decode(outIds),
        tokens: outIds.length,
        ms: +ms.toFixed(2),
        tokPerSec: ms > 0 ? +(outIds.length * 1000 / ms).toFixed(2) : 0
      };
    };

    const status = () => ({
      tabId: tabId,
      peerTabs: peerTabs.size,
      count: replicas.length,
      replicas: replicas.map((r) => ({ id: r.id, weight: r.weight, inflight: r.inflight, completed: r.completed, ewmaMs: +r.ewmaMs.toFixed(2), lastTokPerSec: r.lastTokPerSec }))
    });

    const destroy = () => {
      if (tabChannel) {
        try { tabChannel.postMessage({ type: 'bye', tabId: tabId }); tabChannel.close(); } catch (e) {}
        tabChannel = null;
      }
      replicas.length = 0;
    };

    return {
      recommend: recommendReplicaTopology,
      addReplica: addReplica,
      scaleForModel: scaleForModel,
      complete: complete,
      completeBatch: completeBatch,
      completeEnsemble: completeEnsemble,
      status: status,
      destroy: destroy
    };
  };

  const CN = { LIM: LIM, TY: TY, PP_TY: PP_TY, PP_NUM: PP_NUM, sniff: sniff, parse: parse, parseStream: parseStream, parseSharded: parseSharded, parseLlama2C: parseLlama2C, parseLlama2CTokenizer: parseLlama2CTokenizer, createOPFSStore: createOPFSStore, toF32: toF32, describe: describe, h2f: h2f, bf2f: bf2f, f2h: f2h, f2bf: f2bf, f16tab: f16tab, crc32: crc32,
    SPECIALS: SPECIALS, pretok: pretok, mkTok: mkTok, utf8Soft: utf8Soft, metaOf: metaOf, tokOf: tokOf, load: load, loadStream: loadStream, loadVision: loadVision, encodeImage: encodeImage, encodeBert: encodeBert, parseWav: parseWav, computeMelSpectrogram: computeMelSpectrogram, prepareAttachment: prepareAttachment, session: session, zeroizeSession: zeroizeSession, step: step, stepEmbed: stepEmbed, gen: gen, pick: pick, rng32: rng32, runner: runner, info: info, mv: mv,
    isJsonPrefix: isJsonPrefix, validateJsonSchema: validateJsonSchema, parseToolCalls: parseToolCalls, logitLens: logitLens, extractSteeringVector: extractSteeringVector, encryptModel: encryptModel, decryptModel: decryptModel, createWorkerPool: createWorkerPool, simdInfo: simdInfo,
    probeSync: probeSync, probe: probe, detectViewport: detectViewport, limits: limits, edgeProfile: edgeProfile, fetchModel: fetchModel, createGpuBackend: createGpuBackend, createEngine: createEngine, formatChat: formatChat, openEditor: openEditor, Value: Value, createMicroGPT: createMicroGPT,
    createMultiLoader: createMultiLoader, recommendReplicaTopology: recommendReplicaTopology, createAdaptiveReplicaPool: createAdaptiveReplicaPool, createVirtualRuntime: createVirtualRuntime, createExternalProvider: createExternalProvider, createMesh: createMesh, createPrivacyFirewall: createPrivacyFirewall,
    createSpeculativeEngine: createSpeculativeEngine, createOfflineRAG: createOfflineRAG, createInjectionBarrier: createInjectionBarrier, createSemanticCache: createSemanticCache,
    encodeWav: encodeWav, detectVoiceActivity: detectVoiceActivity, createLiveMedia: createLiveMedia, verifyCouncilConsensus: verifyCouncilConsensus, createModelCouncil: createModelCouncil,
    env: env, cos_sim: cos_sim, softmax: softmax, resolveHFUrl: resolveHFUrl, TextStreamer: TextStreamer, AutoTokenizer: AutoTokenizer, AutoModelForCausalLM: AutoModelForCausalLM, pipeline: pipeline };
  G.NanoJSLLM = CN;
  if (G.PEN) G.PEN.NanoJSLLM = CN;
  if (typeof module !== 'undefined' && module.exports) module.exports = CN;
})(typeof self !== 'undefined' ? self : typeof window !== 'undefined' ? window : typeof globalThis !== 'undefined' ? globalThis : this);

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiIwOGZjYjlkODU3ZTkyMGJjNDNiMDE4ZGZjYWYxMWRlZiIsImNvbnRlbnRfc2hhMjU2IjoiZGU4MjBhMmQ0NmFlYTIyOTBmNGYwMjcyMGRlYjI4YjBiYzQyM2Y0NDQyZTZhODBmNjNhOGI2Mjg0NjU4YzQ1OCIsImZpbGUiOiJuYW5vanNsbG0uanMiLCJmb3JtYXQiOiJuYW5vanNsbG0tcHJvdmVuYW5jZS12MSIsInB1YmxpY19rZXkiOiJmMzZhZTkzNGQ4ZTBjNmI1ODVkOWFlOGUzMjJjNzZkNmIyMjE2MzFmNDRkYmEzMjcyNzJkMzA4MTc0MWZmZGU2Iiwic2lnbmF0dXJlIjoiZTc3NGEzOTAyMTI5MzZmOWIwMTJlMWM0OTEyMWQwYmM1YjBmNTgzZjFkMDU5YWVhMjU5ZjhjM2FlNTQyZDM4Y2ZiZjUwYzRkOTFlNTRhZjVjYmFkZjZkNWUwY2FhNjBkZDcwNTViNmY0N2QyYTkyZmFjMTFhYTYyZGYyYThjMDYifQ */
