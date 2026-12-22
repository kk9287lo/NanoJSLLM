import assert from 'node:assert/strict';
import http from 'node:http';
import NanoJSLLM from '../index.mjs';

const customTools = {
  echo_ping: {
    description: 'Echo input text',
    inputSchema: { type: 'object', properties: { msg: { type: 'string' } } },
    handler: async (args) => ({ pong: String(args.msg || '') })
  },
  bigint_tool: {
    description: 'Returns BigInt safely',
    inputSchema: { type: 'object', properties: {} },
    handler: async () => 9007199254740993n
  },
  boom_tool: {
    description: 'Throws intentionally',
    inputSchema: { type: 'object', properties: {} },
    handler: async () => { throw new Error('boom-expected'); }
  }
};
const seenMethods = [];
const handler = NanoJSLLM.createMcpClient().createServerHandler(null, customTools);
const client = NanoJSLLM.createMcpClient({
  transport: async (req) => {
    seenMethods.push(req.method);
    return handler(req);
  }
});

const initRes = await client.initialize();
assert.equal(initRes.result.protocolVersion, '2025-03-26');
assert.equal(initRes.result.serverInfo.name, 'nanojsllm-js');
assert.ok(seenMethods.includes('notifications/initialized'), 'initialize must send notifications/initialized');

const tools = await client.listTools();
assert.ok(tools.some((t) => t.name === 'nano_generate'));
assert.ok(tools.some((t) => t.name === 'echo_ping'));

const callRes = await client.callTool('echo_ping', { msg: 'v2.0.0' });
assert.equal(callRes.result.isError, false);
assert.ok(callRes.result.content[0].text.includes('v2.0.0'));

// Regression: JSON-RPC 2.0 id: null / non-object / prototype pollution / tool throw / missing prompt
const nullIdRes = await handler({ jsonrpc: '2.0', id: null, method: 'ping' });
assert.equal(nullIdRes.error.code, -32600);
const arrRes = await handler([1, 2, 3]);
assert.equal(arrRes.error.code, -32600);
const protoRes = await handler({ jsonrpc: '2.0', id: 7, method: 'tools/call', params: { name: 'constructor', arguments: {} } });
assert.equal(protoRes.id, 7);
assert.equal(protoRes.error.code, -32601);
const throwRes = await handler({ jsonrpc: '2.0', id: 8, method: 'tools/call', params: { name: 'boom_tool', arguments: {} } });
assert.equal(throwRes.id, 8);
assert.equal(throwRes.result.isError, true);
assert.ok(throwRes.result.content[0].text.includes('boom-expected'));
const badPromptRes = await handler({ jsonrpc: '2.0', id: 9, method: 'tools/call', params: { name: 'nano_generate', arguments: {} } });
assert.equal(badPromptRes.id, 9);
assert.equal(badPromptRes.error.code, -32602);
const bigRes = await handler({ jsonrpc: '2.0', id: 10, method: 'tools/call', params: { name: 'bigint_tool', arguments: {} } });
assert.equal(bigRes.result.isError, false);
assert.equal(bigRes.result.content[0].text, '9007199254740993');

// Streamable HTTP MCP 2025-03-26 SSE (`text/event-stream`) + `Mcp-Session-Id` roundtrip check
let echoedSessionIds = [];
const srv = http.createServer((req, res) => {
  const sid = req.headers['mcp-session-id'] || '';
  let body = '';
  req.on('data', (c) => { body += c; });
  req.on('end', async () => {
    const rpc = JSON.parse(body);
    if (rpc.method !== 'initialize') echoedSessionIds.push(sid);
    const out = await handler(rpc);
    if (!out) {
      res.writeHead(202, { 'Mcp-Session-Id': 'sess-2025-xyz' });
      res.end();
      return;
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream', 'Mcp-Session-Id': 'sess-2025-xyz' });
    res.end(`event: message\ndata: ${JSON.stringify(out)}\n\n`);
  });
});
await new Promise((r) => srv.listen(0, '127.0.0.1', r));
try {
  const port = srv.address().port;
  const httpClient = NanoJSLLM.createMcpClient({ endpoint: `http://127.0.0.1:${port}/mcp` });
  const httpTools = await httpClient.listTools();
  assert.ok(httpTools.some((t) => t.name === 'echo_ping'));
  const httpCall = await httpClient.callTool('echo_ping', { msg: 'sse-ok' });
  assert.ok(httpCall.result.content[0].text.includes('sse-ok'));
  assert.ok(echoedSessionIds.every((s) => s === 'sess-2025-xyz'), `Expected Mcp-Session-Id echo, got ${JSON.stringify(echoedSessionIds)}`);
} finally {
  srv.close();
}

console.log('test-mcp: PASS');
