// NanoJSLLM Easy Embed Kit — Copyright (c) 2026 kk9287lo (Phoenix_APT) (MPL-2.0)
// 1-line drop-in embed: inline iframe or floating corner widget.
(function (G) {
  'use strict';

  const isSafeUrl = (u) => {
    if (typeof u !== 'string') return false;
    const s = u.trim();
    if (!s || /[\x00-\x1f]/.test(s)) return false;
    if (/^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(s)) return /^https?:/i.test(s);
    return !s.startsWith('//');
  };

  const scriptEl = typeof document !== 'undefined' ? document.currentScript : null;
  const defaultBase = (() => {
    try {
      if (scriptEl && scriptEl.src) return new URL('./embed.html', scriptEl.src).href;
    } catch (e) {}
    return './embed.html';
  })();

  const buildUrl = (opts) => {
    opts = opts || {};
    const base = isSafeUrl(opts.base) ? opts.base : defaultBase;
    const u = new URL(base, typeof location !== 'undefined' ? location.href : 'https://localhost/');
    if (opts.model && isSafeUrl(opts.model)) u.searchParams.set('model', opts.model);
    if (opts.lang && opts.lang !== 'auto') u.searchParams.set('lang', opts.lang);
    if (opts.theme === 'dark') u.searchParams.set('theme', 'dark');
    if (opts.prompt) u.searchParams.set('prompt', String(opts.prompt).slice(0, 500));
    if (opts.max) u.searchParams.set('max', String(Number(opts.max) || 48));
    if (opts.temp !== undefined && opts.temp !== '') u.searchParams.set('temp', String(Number(opts.temp) || 0));
    if (opts.autoload === true || opts.autoload === '1' || opts.autoload === 1) u.searchParams.set('autoload', '1');
    return u.href;
  };

  const makeIframe = (opts) => {
    const ifr = document.createElement('iframe');
    ifr.src = buildUrl(opts);
    ifr.title = opts.title || 'NanoJSLLM';
    ifr.loading = 'lazy';
    ifr.setAttribute('sandbox', 'allow-scripts allow-same-origin allow-popups');
    ifr.style.width = opts.width || '100%';
    ifr.style.height = opts.height || '340px';
    ifr.style.border = opts.theme === 'dark' ? '1px solid #3b3832' : '1px solid #cfc8b8';
    ifr.style.display = 'block';
    ifr.style.background = opts.theme === 'dark' ? '#181715' : '#f3efe6';
    return ifr;
  };

  const mount = (target, opts) => {
    const el = typeof target === 'string' ? document.querySelector(target) : target;
    if (!el) return null;
    const ifr = makeIframe(opts || {});
    el.appendChild(ifr);
    return { iframe: ifr, remove: () => ifr.remove() };
  };

  const floating = (opts) => {
    opts = opts || {};
    const dark = opts.theme === 'dark';
    const wrap = document.createElement('div');
    wrap.style.cssText = 'position:fixed;right:16px;bottom:16px;z-index:2147483000;font-family:system-ui,sans-serif;';

    const panel = document.createElement('div');
    panel.style.cssText = 'display:none;width:360px;max-width:calc(100vw - 32px);margin-bottom:8px;box-shadow:0 4px 18px rgba(0,0,0,0.22);';
    let ifr = null;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.textContent = opts.label || 'NanoJSLLM';
    btn.style.cssText = 'padding:8px 14px;cursor:pointer;font-family:ui-monospace,Consolas,monospace;font-size:13px;font-weight:700;'
      + (dark ? 'background:#21201d;color:#eae5da;border:1px solid #3b3832;' : 'background:#1c1b18;color:#fbf9f4;border:1px solid #1c1b18;');

    let open = false;
    btn.addEventListener('click', () => {
      open = !open;
      if (open && !ifr) {
        ifr = makeIframe(Object.assign({ width: '100%', height: opts.height || '340px' }, opts));
        panel.appendChild(ifr);
      }
      panel.style.display = open ? 'block' : 'none';
      btn.textContent = open ? '×' : (opts.label || 'NanoJSLLM');
    });

    wrap.appendChild(panel);
    wrap.appendChild(btn);
    document.body.appendChild(wrap);
    return { toggle: () => btn.click(), remove: () => wrap.remove() };
  };

  const API = { buildUrl: buildUrl, mount: mount, floating: floating };
  G.NanoJSLLMEmbed = API;
  if (typeof module !== 'undefined' && module.exports) module.exports = API;

  // Auto-mount if loaded via <script src=".../embed-kit.js" data-...>
  if (scriptEl && typeof document !== 'undefined') {
    const ds = scriptEl.dataset || {};
    const mode = ds.mode || (ds.floating === '1' ? 'floating' : 'inline');
    if (mode !== 'manual') {
      const opts = {
        base: ds.base || defaultBase,
        model: ds.model || '',
        lang: ds.lang || 'auto',
        theme: ds.theme || 'light',
        prompt: ds.prompt || '',
        max: ds.max || '',
        temp: ds.temp !== undefined ? ds.temp : '',
        autoload: ds.autoload === '1' || ds.autoload === 'true',
        width: ds.width || '100%',
        height: ds.height || '340px',
        label: ds.label || 'NanoJSLLM'
      };
      const run = () => {
        if (mode === 'floating') floating(opts);
        else if (ds.target) mount(ds.target, opts);
        else if (scriptEl.parentNode && scriptEl.parentNode !== document.head) scriptEl.parentNode.insertBefore(makeIframe(opts), scriptEl.nextSibling);
        else if (document.body) document.body.appendChild(makeIframe(opts));
      };
      if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run);
      else run();
    }
  }
})(typeof self !== 'undefined' ? self : typeof window !== 'undefined' ? window : typeof globalThis !== 'undefined' ? globalThis : this);

/* NJFP1.eyJhdXRob3JzIjpbImtrOTI4N2xvIiwiUGhvZW5peF9BUFQiXSwiYnVpbGRfaWQiOiJlOTdjYjIyYzVlNTk5ZjFjNjZiYWFmZTk4MTBhM2MyNSIsImNvbnRlbnRfc2hhMjU2IjoiYWRiNGVlODdjYTZiMjg3ZTVhOTgyNjNkZDJjNWMwOGRkNWY5ODc4ODUwMTQxNTkxNmZkMWMyNzcxYzIyMTgzYiIsImZpbGUiOiJlbWJlZC1raXQuanMiLCJmb3JtYXQiOiJuYW5vanNsbG0tcHJvdmVuYW5jZS12MSIsInB1YmxpY19rZXkiOiI2MjUzZWI0NDM4MTI5YjFlZWM5Yzc5ZjFjNTFiMmRiMzMyNzg3ZWQ0Zjg5NmE1MWY5YjRkODQ5M2U5ZWRhZmYzIiwic2lnbmF0dXJlIjoiOGNmNGE3ZWM0NDM5ZjZiYmY1NTFiZWVmMDYxMTRhZThiM2VjYWE5MDM5ZmUxYmM5ZGEwNTFiNTljZTQ5NjJkNjI4MDA5NjFiYzM0NTliYjhmOGI0ZjlhYjhhZDFlM2U4NmZmMzliM2FhN2RhMzhkNTYyMTE3NjNiMWEzNDE1MGMifQ */
