# Contributing to NanoJSLLM

## Checks

Run these before opening a pull request:

```bash
npm test
npm run demo
npm run verify:watermark
```

If you modify tracked source or HTML files and need to update provenance signatures for a release build:

```bash
npm run stamp:watermark
```

## Guidelines

- Keep `nanojsllm.js`, `i18n.js`, and `embed-kit.js` zero-dependency and compatible with Browser, WebWorker, Node.js, Deno, Bun, and Edge runtimes.
- Never use `innerHTML` with untrusted model metadata or tensor names.
- Add unit tests in `test/nanojsllm.test.js` for new parser, inference, editor, or runtime features.
