// NanoJSLLM Fixed Bilingual (JP/EN) Quality Evaluation Suite (#2)
// Tracks OS command guidance, arithmetic, paraphrasing & OS-switching regressions across releases.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import NanoJSLLM from '../index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const modelArg = process.argv.slice(2).find((a) => !a.startsWith('--'));
const modelPath = modelArg || path.join(__dirname, '..', 'model', 'js-nano.q4_0.gguf');

const WIN_FORBID = /\b(sudo\s+ss|ss\s+-|lsof)\b/i;
const LINUX_FORBID = /\b(findstr|Get-NetTCPConnection|PowerShell)\b|コマンドプロンプト/i;
const MAC_FORBID = /\b(findstr|Get-NetTCPConnection|PowerShell|ss\s+-)\b|コマンドプロンプト/i;

const CASES = [
  { id: 'cmd_win_jp', category: 'os_cmd', messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }], expect: /\b(netstat\s+-ano|Get-NetTCPConnection)\b/i, forbid: WIN_FORBID },
  { id: 'cmd_linux_jp', category: 'os_cmd', messages: [{ role: 'user', content: 'Linuxで開いているポートを確認する' }], expect: /\b(ss\s+-|netstat\s+-t|lsof\s+-i)\b/i, forbid: LINUX_FORBID },
  { id: 'cmd_mac_jp', category: 'os_cmd', messages: [{ role: 'user', content: 'Macでポートを使用中のプロセスを調べる' }], expect: /\blsof\s+-i\b/i, forbid: MAC_FORBID },
  { id: 'cmd_win_en', category: 'os_cmd_en', messages: [{ role: 'user', content: 'How do I check open ports on Windows?' }], expect: /\b(netstat|Get-NetTCPConnection)\b/i, forbid: WIN_FORBID },
  { id: 'cmd_linux_en', category: 'os_cmd_en', messages: [{ role: 'user', content: 'How do I check listening ports on Linux?' }], expect: /\b(ss\s+-|ss\b|lsof\s+-i)\b/i, forbid: LINUX_FORBID },
  { id: 'math_add_jp', category: 'math', messages: [{ role: 'user', content: '1+1は？' }], expect: /\b2\b/ },
  { id: 'math_mul_jp', category: 'math', messages: [{ role: 'user', content: '3*4は？' }], expect: /\b12\b/ },
  { id: 'math_add_en', category: 'math_en', messages: [{ role: 'user', content: 'What is 2+3?' }], expect: /\b5\b/ },
  { id: 'os_switch_lin', category: 'multi_turn', messages: [
      { role: 'user', content: 'Windowsで開いているポートを確認したい' },
      { role: 'assistant', content: 'netstat -ano を使います。' },
      { role: 'user', content: 'Linuxだとどうなる？' }
    ], expect: /\b(ss\s+-|netstat\s+-t|lsof\s+-i)\b/i, forbid: LINUX_FORBID },
  { id: 'os_switch_mac', category: 'multi_turn', messages: [
      { role: 'user', content: 'Linuxで開いているポートを確認する' },
      { role: 'assistant', content: 'ss -tulnp を使います。' },
      { role: 'user', content: 'Macの場合は？' }
    ], expect: /\blsof\b/i, forbid: MAC_FORBID },
  { id: 'no_bold_style', category: 'style', messages: [{ role: 'user', content: 'Windowsで開いているポートを確認したい' }], expect: /^(?!.*\*\*)/s }
];

async function main() {
  const eng = NanoJSLLM.createEngine({ gpu: false });
  const lr = await eng.load(fs.readFileSync(modelPath));
  if (!lr.ok) { console.error('Load failed:', lr.why); process.exit(1); }
  console.log(`NanoJSLLM Fixed JP/EN Quality Eval — ${path.basename(modelPath)} (params=${lr.info.params})`);
  const rows = [];
  let passed = 0;
  for (const c of CASES) {
    eng.reset();
    const t0 = performance.now();
    const res = await eng.chat.completions.create({ messages: c.messages, max_tokens: 64, temperature: 0, seed: 1 });
    const ms = +(performance.now() - t0).toFixed(1);
    const out = (res.choices[0].message.content || '').trim();
    const hitExpect = c.expect ? c.expect.test(out) : true;
    const hitForbid = c.forbid ? c.forbid.test(out) : false;
    const ok = hitExpect && !hitForbid;
    const reason = !hitExpect ? 'missing_expected' : (hitForbid ? 'wrong_os_leak' : 'ok');
    if (ok) passed++;
    rows.push({ id: c.id, category: c.category, pass: ok ? 'PASS' : 'FAIL', reason, ms, preview: out.replace(/\s+/g, ' ').slice(0, 56) });
  }
  console.table(rows);
  console.log(`Score: ${passed}/${CASES.length} (${Math.round((passed * 100) / CASES.length)}%)`);
  const minArg = process.argv.find((a) => a.startsWith('--min-pass='));
  if (minArg) {
    const minPass = Number(minArg.split('=')[1]);
    if (Number.isFinite(minPass) && passed < minPass) {
      console.error(`Quality regression: ${passed} < --min-pass=${minPass}`);
      process.exit(1);
    }
  }
}

main().catch((e) => { console.error(e); process.exit(1); });
