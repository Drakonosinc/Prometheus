'use strict';

const { describe, it, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const http = require('node:http');

const { ChatBridge } = require('../src/chatBridge');

function startTestServer(handler) {
  return new Promise((resolve, reject) => {
    const server = http.createServer(handler);
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      resolve({
        server,
        url: `http://127.0.0.1:${addr.port}`,
      });
    });
  });
}

async function closeServer(server) {
  if (!server) return;
  server.closeAllConnections?.();
  await new Promise((resolve) => server.close(resolve));
}

function readRequestJson(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (c) => chunks.push(c));
    req.on('end', () => {
      try {
        const raw = Buffer.concat(chunks).toString('utf8');
        resolve(raw ? JSON.parse(raw) : null);
      } catch (err) {
        reject(err);
      }
    });
    req.on('error', reject);
  });
}

describe('ChatBridge', () => {
  const servers = [];

  afterEach(async () => {
    while (servers.length > 0) {
      const srv = servers.pop();
      await closeServer(srv);
    }
  });

  it('checkHealth returns ok:true on HTTP 200 and ok:false on HTTP 503 or network error', async () => {
    let mode = 'ok';
    const { server, url } = await startTestServer((req, res) => {
      assert.equal(req.method, 'GET');
      assert.equal(req.url, '/health');
      if (mode === 'ok') {
        res.writeHead(200, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ status: 'ok' }));
      } else {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { code: 503, message: 'Loading model' } }));
      }
    });
    servers.push(server);

    const bridge = new ChatBridge();
    const healthy = await bridge.checkHealth(url);
    assert.equal(healthy.ok, true);
    assert.equal(healthy.status, 'ok');
    assert.equal(healthy.statusCode, 200);

    mode = 'loading';
    const loading = await bridge.checkHealth(`${url}/`);
    assert.equal(loading.ok, false);
    assert.equal(loading.statusCode, 503);
    assert.match(loading.status, /Loading model/i);

    await closeServer(servers.pop());
    const down = await bridge.checkHealth(url);
    assert.equal(down.ok, false);
    assert.equal(down.statusCode, null);
    assert.ok(typeof down.status === 'string' && down.status.length > 0);
  });

  it('fetchProps extracts modelAlias and nCtx on HTTP 200 and degrades gracefully on error', async () => {
    let fail = false;
    const { server, url } = await startTestServer((req, res) => {
      assert.equal(req.method, 'GET');
      assert.equal(req.url, '/props');
      if (fail) {
        res.writeHead(404, { 'Content-Type': 'text/plain' });
        res.end('Not Found');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        model_alias: 'custom-gguf-alias',
        default_generation_settings: { n_ctx: 8192 },
      }));
    });
    servers.push(server);

    const bridge = new ChatBridge();
    const props = await bridge.fetchProps(url);
    assert.equal(props.modelAlias, 'custom-gguf-alias');
    assert.equal(props.nCtx, 8192);
    assert.ok(props.raw && props.raw.model_alias === 'custom-gguf-alias');

    fail = true;
    const fallback = await bridge.fetchProps(url);
    assert.deepEqual(fallback, { modelAlias: null, nCtx: null, raw: null });
  });

  it('streams SSE split mid-JSON and mid-UTF-8 sequences with real timings and reasoning (Review Focus #3)', async () => {
    let capturedBody = null;
    const { server, url } = await startTestServer(async (req, res) => {
      assert.equal(req.method, 'POST');
      assert.equal(req.url, '/v1/chat/completions');
      capturedBody = await readRequestJson(req);

      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache',
      });

      const reasoningFrame1 = 'data: {"choices":[{"delta":{"reasoning_content":"Pensando..."}}]}\r\n\r\n';
      const frame2 = 'data: {"choices":[{"delta":{"content":"Hola cami"}}]}\n\n';
      // Multi-byte UTF-8: "ó" (C3 B3), "◈" (E2 97 88), "🚀" (F0 9F 9A 80)
      const frame3 = 'data: {"choices":[{"delta":{"content":"ón ◈ 🚀"}}]}\r\n\r\n';
      const timingsFrame =
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}],' +
        '"timings":{"predicted_per_second":4.35,"prompt_per_second":18.2,"predicted_n":42,"predicted_ms":9655.17}}\n\n';
      const doneFrame = 'data: [DONE]\n\n';

      const payload = Buffer.concat([
        Buffer.from(reasoningFrame1, 'utf8'),
        Buffer.from(frame2, 'utf8'),
        Buffer.from(frame3, 'utf8'),
        Buffer.from(timingsFrame, 'utf8'),
        Buffer.from(doneFrame, 'utf8'),
      ]);

      // Find exact multi-byte offsets to split right in the middle of "ó" and "◈" and JSON
      const oAcuteIdx = payload.indexOf(Buffer.from('ó', 'utf8'));
      const diamondIdx = payload.indexOf(Buffer.from('◈', 'utf8'));
      const rocketIdx = payload.indexOf(Buffer.from('🚀', 'utf8'));
      const timingsSplitIdx = payload.indexOf(Buffer.from('predicted_per_second', 'utf8')) + 6;

      const cuts = [
        18, // mid-JSON of reasoningFrame1
        oAcuteIdx + 1, // mid-UTF-8 "ó"
        diamondIdx + 1, // mid-UTF-8 "◈" (byte 1 of 3)
        diamondIdx + 2, // mid-UTF-8 "◈" (byte 2 of 3)
        rocketIdx + 2, // mid-UTF-8 "🚀" (byte 2 of 4)
        timingsSplitIdx, // mid-JSON of timingsFrame
        payload.length,
      ];

      let prev = 0;
      for (const cut of cuts) {
        const slice = payload.subarray(prev, cut);
        res.write(slice);
        prev = cut;
        await new Promise((r) => setTimeout(r, 2));
      }
      res.end();
    });
    servers.push(server);

    const deltas = [];
    let donePayload = null;
    const errors = [];

    const bridge = new ChatBridge();
    const result = await bridge.streamCompletion({
      serverUrl: url,
      messages: [
        { role: 'system', content: 'Eres un asistente útil.' },
        { role: 'user', content: 'Di hola' },
      ],
      temperature: 0.2,
      maxTokens: 256,
      onDelta: (d) => deltas.push(d),
      onDone: (d) => { donePayload = d; },
      onError: (e) => errors.push(e),
    });

    // Model-agnostic request body assertions
    assert.equal(capturedBody.stream, true);
    assert.equal(capturedBody.temperature, 0.2);
    assert.equal(capturedBody.max_tokens, 256);
    assert.equal(Object.hasOwn(capturedBody, 'model'), false);
    assert.deepEqual(capturedBody.messages, [
      { role: 'system', content: 'Eres un asistente útil.' },
      { role: 'user', content: 'Di hola' },
    ]);

    assert.equal(errors.length, 0);
    assert.equal(result.aborted, false);
    assert.equal(result.reasoning, 'Pensando...');
    assert.equal(result.content, 'Hola camión ◈ 🚀');
    assert.equal(deltas.length, 3);
    assert.equal(deltas[0].reasoning, 'Pensando...');
    assert.equal(deltas[1].content, 'Hola cami');
    assert.equal(deltas[2].content, 'ón ◈ 🚀');

    assert.equal(result.metrics.tokPerSec, 4.35);
    assert.equal(result.metrics.promptTokPerSec, 18.2);
    assert.equal(result.metrics.predictedTokens, 42);
    assert.ok(result.metrics.ttftMs >= 0);
    assert.ok(result.metrics.elapsedMs >= 0);
    assert.ok(donePayload);
    assert.equal(donePayload.content, 'Hola camión ◈ 🚀');
  });

  it('skips malformed JSON frames safely and flushes trailing buffer on stream EOF', async () => {
    const { server, url } = await startTestServer((req, res) => {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"Uno "}}]}\n\n');
      res.write('data: {broken\n\n');
      res.write(': keepalive comment\n\n');
      // Final line without trailing newline before EOF
      res.end('data: {"choices":[{"delta":{"content":"dos"}}]}');
    });
    servers.push(server);

    const bridge = new ChatBridge();
    const result = await bridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Cuenta' }],
    });

    assert.equal(result.aborted, false);
    assert.equal(result.content, 'Uno dos');
    assert.equal(result.metrics.predictedTokens, 2);
    assert.equal(typeof result.metrics.tokPerSec, 'number');
    assert.ok(result.metrics.tokPerSec > 0);
    assert.equal(result.metrics.promptTokPerSec, null);
  });

  it('returns clean structured error on HTTP 503 without hanging and calls onError', async () => {
    const { server, url } = await startTestServer((req, res) => {
      req.resume();
      req.on('end', () => {
        res.writeHead(503, { 'Content-Type': 'application/json', Connection: 'close' });
        res.end(JSON.stringify({ error: { code: 503, message: 'Loading model' } }));
      });
    });
    servers.push(server);

    const errors = [];
    let doneCalled = false;
    const bridge = new ChatBridge();
    const result = await bridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Hi' }],
      onError: (err) => errors.push(err),
      onDone: () => { doneCalled = true; },
    });

    assert.equal(doneCalled, false);
    assert.equal(result.aborted, false);
    assert.equal(result.content, '');
    assert.equal(result.statusCode, 503);
    assert.equal(result.message, 'Model is still loading on server (HTTP 503)');
    assert.ok(result.error);
    assert.equal(result.error.statusCode, 503);
    assert.equal(result.error.message, 'Model is still loading on server (HTTP 503)');
    assert.equal(errors.length, 1);
    assert.equal(errors[0].statusCode, 503);
    assert.equal(errors[0].message, 'Model is still loading on server (HTTP 503)');
  });

  it('returns clean structured error on network error without fabricating text', async () => {
    const bridge = new ChatBridge({
      fetchFn: async () => {
        const err = new Error('connect ECONNREFUSED 127.0.0.1:9');
        err.code = 'ECONNREFUSED';
        throw err;
      },
    });

    const errors = [];
    const result = await bridge.streamCompletion({
      serverUrl: 'http://127.0.0.1:9',
      messages: [{ role: 'user', content: 'Hi' }],
      onError: (err) => errors.push(err),
    });

    assert.equal(result.aborted, false);
    assert.equal(result.content, '');
    assert.equal(result.statusCode, null);
    assert.ok(result.error);
    assert.match(result.error.message, /ECONNREFUSED/);
    assert.equal(errors.length, 1);
  });

  it('resolves cleanly with aborted:true and partial content on AbortController.abort() mid-stream', async () => {
    let serverRes = null;
    const { server, url } = await startTestServer((req, res) => {
      serverRes = res;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"reasoning_content":"Step 1"}}]}\n\n');
      res.write('data: {"choices":[{"delta":{"content":"Hola "}}]}\n\n');
      setTimeout(() => {
        if (!res.destroyed && !res.writableEnded) {
          res.write('data: {"choices":[{"delta":{"content":"mundo"}}]}\n\n');
        }
      }, 10);
      // Intentionally leave socket open until client aborts or server closes
    });
    servers.push(server);

    const controller = new AbortController();
    const errors = [];
    const bridge = new ChatBridge();

    const result = await bridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Hola' }],
      signal: controller.signal,
      onDelta: (delta) => {
        if (delta.content === 'mundo') {
          controller.abort();
        }
      },
      onError: (err) => errors.push(err),
    });

    if (serverRes && !serverRes.destroyed) {
      serverRes.destroy();
    }

    assert.equal(errors.length, 0);
    assert.equal(result.aborted, true);
    assert.equal(result.reasoning, 'Step 1');
    assert.equal(result.content, 'Hola mundo');
    assert.ok(result.metrics.ttftMs >= 0);
  });

  it('aborts cleanly while reader.read() is blocked awaiting stalled stream and handles pre-aborted signal', async () => {
    const controllerPre = new AbortController();
    controllerPre.abort();
    const bridge = new ChatBridge({
      fetchFn: () => {
        throw new Error('fetch should not be called when already aborted');
      },
    });
    const preAborted = await bridge.streamCompletion({
      serverUrl: 'http://127.0.0.1:1',
      messages: [{ role: 'user', content: 'Hi' }],
      signal: controllerPre.signal,
    });
    assert.equal(preAborted.aborted, true);
    assert.equal(preAborted.content, '');

    let serverRes = null;
    const { server, url } = await startTestServer((req, res) => {
      serverRes = res;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"Parcial"}}]}\n\n');
      // Stall indefinitely
    });
    servers.push(server);

    const controller = new AbortController();
    setTimeout(() => controller.abort(), 30);

    const liveBridge = new ChatBridge();
    const stalledResult = await liveBridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Hi' }],
      signal: controller.signal,
    });

    if (serverRes && !serverRes.destroyed) {
      serverRes.destroy();
    }

    assert.equal(stalledResult.aborted, true);
    assert.equal(stalledResult.content, 'Parcial');
  });

  it('handles HTTP 500 structured error, explicit model passthrough, and resolves immediately on [DONE]', async () => {
    let seenModel = null;
    let mode = '500';
    let openRes = null;

    const { server, url } = await startTestServer(async (req, res) => {
      const body = await readRequestJson(req);
      seenModel = body.model;
      if (mode === '500') {
        res.writeHead(500, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Context overflow' } }));
        return;
      }
      openRes = res;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      res.write('data: {"choices":[{"delta":{"content":"Listo"}}]}\n\n');
      res.write('data: [DONE]\n\n');
      // Intentionally do not call res.end() immediately to verify [DONE] breaks without hanging
    });
    servers.push(server);

    const errors = [];
    const bridge = new ChatBridge();
    const errRes = await bridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Hi' }],
      model: 'caller-specified-model',
      onError: (e) => errors.push(e),
    });

    assert.equal(seenModel, 'caller-specified-model');
    assert.equal(errRes.statusCode, 500);
    assert.match(errRes.message, /HTTP 500.*Context overflow/);
    assert.equal(errors.length, 1);

    mode = 'done_open_socket';
    const okRes = await bridge.streamCompletion({
      serverUrl: url,
      messages: [{ role: 'user', content: 'Hi' }],
    });
    if (openRes && !openRes.destroyed) {
      openRes.destroy();
    }
    assert.equal(okRes.aborted, false);
    assert.equal(okRes.content, 'Listo');
  });
});
