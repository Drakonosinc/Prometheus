'use strict';

const { performance } = require('node:perf_hooks');

function normalizeServerUrl(serverUrl) {
  if (typeof serverUrl !== 'string') {
    return null;
  }
  const trimmed = serverUrl.trim().replace(/\/+$/, '');
  return trimmed.length > 0 ? trimmed : null;
}

function safeJsonParse(text) {
  if (typeof text !== 'string' || !text.trim()) {
    return { ok: false, value: null };
  }
  try {
    return { ok: true, value: JSON.parse(text) };
  } catch {
    return { ok: false, value: null };
  }
}

function isAbortError(err, signal) {
  if (signal && signal.aborted) {
    return true;
  }
  return Boolean(err && (err.name === 'AbortError' || err.code === 'ABORT_ERR'));
}

function round2(value) {
  return Math.round(value * 100) / 100;
}

function buildMetrics({ timings, usage, observedDeltaTokens, ttftMs, elapsedMs }) {
  const safeElapsedMs = Math.max(0, Math.round(elapsedMs));

  let predictedTokens = observedDeltaTokens;
  if (typeof timings?.predicted_n === 'number' && Number.isFinite(timings.predicted_n)) {
    predictedTokens = timings.predicted_n;
  } else if (typeof usage?.completion_tokens === 'number' && Number.isFinite(usage.completion_tokens)) {
    predictedTokens = usage.completion_tokens;
  }

  let tokPerSec = null;
  if (typeof timings?.predicted_per_second === 'number' && Number.isFinite(timings.predicted_per_second)) {
    tokPerSec = timings.predicted_per_second;
  } else if (
    typeof timings?.predicted_n === 'number' &&
    Number.isFinite(timings.predicted_n) &&
    typeof timings?.predicted_ms === 'number' &&
    Number.isFinite(timings.predicted_ms) &&
    timings.predicted_ms > 0
  ) {
    tokPerSec = round2(timings.predicted_n / (timings.predicted_ms / 1000));
  } else if (!timings && predictedTokens > 0 && elapsedMs > 0) {
    tokPerSec = round2(predictedTokens / (elapsedMs / 1000));
  }

  let promptTokPerSec = null;
  if (typeof timings?.prompt_per_second === 'number' && Number.isFinite(timings.prompt_per_second)) {
    promptTokPerSec = timings.prompt_per_second;
  } else if (
    typeof timings?.prompt_n === 'number' &&
    Number.isFinite(timings.prompt_n) &&
    typeof timings?.prompt_ms === 'number' &&
    Number.isFinite(timings.prompt_ms) &&
    timings.prompt_ms > 0
  ) {
    promptTokPerSec = round2(timings.prompt_n / (timings.prompt_ms / 1000));
  }

  return {
    tokPerSec,
    promptTokPerSec,
    ttftMs,
    predictedTokens,
    elapsedMs: safeElapsedMs,
  };
}

function buildHttpError(statusCode, rawBody) {
  const parsed = safeJsonParse(rawBody);
  const detail =
    parsed.ok && parsed.value
      ? parsed.value?.error?.message || parsed.value?.message || null
      : (typeof rawBody === 'string' && rawBody.trim() ? rawBody.trim() : null);

  if (statusCode === 503) {
    return {
      statusCode: 503,
      code: 'model_loading',
      message: 'Model is still loading on server (HTTP 503)',
      detail,
    };
  }

  return {
    statusCode,
    code: 'http_error',
    message: detail
      ? `Server returned HTTP ${statusCode}: ${detail}`
      : `Server returned HTTP ${statusCode}`,
    detail,
  };
}

function toReader(body) {
  if (body && typeof body.getReader === 'function') {
    return body.getReader();
  }
  if (body && typeof body[Symbol.asyncIterator] === 'function') {
    const iterator = body[Symbol.asyncIterator]();
    return {
      async read() {
        return iterator.next();
      },
      async cancel() {
        if (typeof iterator.return === 'function') {
          await iterator.return();
        }
      },
    };
  }
  return null;
}

/**
 * Model-agnostic OpenAI `/v1/chat/completions` SSE client with real telemetry.
 */
class ChatBridge {
  /**
   * @param {object} [options]
   * @param {Function} [options.fetchFn]
   */
  constructor({ fetchFn } = {}) {
    this.fetchFn = typeof fetchFn === 'function' ? fetchFn : globalThis.fetch;
  }

  /**
   * Check inference server health via `GET /health`.
   * @param {string} serverUrl
   * @returns {Promise<{ ok: boolean, status: string, statusCode: number|null }>}
   */
  async checkHealth(serverUrl) {
    const baseUrl = normalizeServerUrl(serverUrl);
    if (!baseUrl) {
      return { ok: false, status: 'invalid_server_url', statusCode: null };
    }

    try {
      const res = await this.fetchFn(`${baseUrl}/health`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      });
      const text = await res.text().catch(() => '');
      const parsed = safeJsonParse(text);
      const data = parsed.ok ? parsed.value : null;
      const status =
        data?.status ||
        data?.error?.message ||
        data?.message ||
        (res.ok ? 'ok' : `http_${res.status}`);

      return {
        ok: Boolean(res.ok),
        status: String(status),
        statusCode: res.status,
      };
    } catch (err) {
      return {
        ok: false,
        status: err?.message || 'network_error',
        statusCode: null,
      };
    }
  }

  /**
   * Fetch model alias and context window metadata from `GET /props` (best-effort).
   * @param {string} serverUrl
   * @returns {Promise<{ modelAlias: string|null, nCtx: number|null, raw: object|null }>}
   */
  async fetchProps(serverUrl) {
    const baseUrl = normalizeServerUrl(serverUrl);
    if (!baseUrl) {
      return { modelAlias: null, nCtx: null, raw: null };
    }

    try {
      const res = await this.fetchFn(`${baseUrl}/props`, {
        method: 'GET',
        headers: { Accept: 'application/json' },
      });
      if (!res.ok) {
        await res.body?.cancel?.().catch(() => {});
        return { modelAlias: null, nCtx: null, raw: null };
      }
      const text = await res.text().catch(() => '');
      const parsed = safeJsonParse(text);
      if (!parsed.ok || !parsed.value || typeof parsed.value !== 'object') {
        return { modelAlias: null, nCtx: null, raw: null };
      }

      const raw = parsed.value;
      const modelAlias =
        raw.model_alias ??
        raw.modelAlias ??
        raw.default_generation_settings?.model ??
        null;
      const nCtx =
        raw.default_generation_settings?.n_ctx ??
        raw.n_ctx ??
        raw.nCtx ??
        null;

      return {
        modelAlias: typeof modelAlias === 'string' && modelAlias ? modelAlias : null,
        nCtx: typeof nCtx === 'number' && Number.isFinite(nCtx) ? nCtx : null,
        raw,
      };
    } catch {
      return { modelAlias: null, nCtx: null, raw: null };
    }
  }

  /**
   * Stream a model-agnostic OpenAI chat completion over SSE.
   * @param {object} params
   * @returns {Promise<{ ok: boolean, content: string, reasoning: string, metrics: object, aborted: boolean, error?: object, statusCode?: number|null, message?: string }>}
   */
  async streamCompletion({
    serverUrl,
    messages,
    model,
    temperature,
    maxTokens,
    signal,
    onDelta,
    onDone,
    onError,
  } = {}) {
    const startedAt = performance.now();
    let content = '';
    let reasoning = '';
    let ttftMs = null;
    let observedDeltaTokens = 0;
    let lastTimings = null;
    let lastUsage = null;

    const currentMetrics = () =>
      buildMetrics({
        timings: lastTimings,
        usage: lastUsage,
        observedDeltaTokens,
        ttftMs,
        elapsedMs: performance.now() - startedAt,
      });

    const failWith = (error) => {
      if (typeof onError === 'function') {
        onError(error);
      }
      return {
        ok: false,
        error,
        statusCode: error.statusCode ?? null,
        message: error.message,
        content,
        reasoning,
        metrics: currentMetrics(),
        aborted: false,
      };
    };

    const abortedResult = () => ({
      ok: false,
      content,
      reasoning,
      metrics: currentMetrics(),
      aborted: true,
    });

    if (signal?.aborted) {
      return abortedResult();
    }

    const baseUrl = normalizeServerUrl(serverUrl);
    if (!baseUrl) {
      return failWith({
        statusCode: null,
        code: 'invalid_request',
        message: 'Server URL is required',
        detail: null,
      });
    }

    if (!Array.isArray(messages) || messages.length === 0) {
      return failWith({
        statusCode: null,
        code: 'invalid_request',
        message: 'Messages array must not be empty',
        detail: null,
      });
    }

    const requestBody = {
      messages,
      stream: true,
    };
    if (temperature !== undefined) {
      requestBody.temperature = temperature;
    }
    if (maxTokens !== undefined) {
      requestBody.max_tokens = maxTokens;
    }
    if (typeof model === 'string' && model.trim()) {
      requestBody.model = model.trim();
    }

    let response;
    try {
      response = await this.fetchFn(`${baseUrl}/v1/chat/completions`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Accept: 'text/event-stream',
        },
        body: JSON.stringify(requestBody),
        signal,
      });
    } catch (err) {
      if (isAbortError(err, signal)) {
        return abortedResult();
      }
      return failWith({
        statusCode: null,
        code: err?.code || 'network_error',
        message: err?.message || 'Network error while contacting inference server',
        detail: err?.cause?.message || null,
      });
    }

    if (!response.ok) {
      const rawErrorBody = await response.text().catch(() => '');
      return failWith(buildHttpError(response.status, rawErrorBody));
    }

    const reader = toReader(response.body);
    if (!reader) {
      return failWith({
        statusCode: response.status,
        code: 'empty_response_body',
        message: 'Server returned an empty response body',
        detail: null,
      });
    }

    const decoder = new TextDecoder('utf-8', { stream: true });
    let buffer = '';
    let sawDone = false;

    const processLine = (rawLine) => {
      if (!rawLine || rawLine.startsWith(':')) {
        return;
      }
      if (!rawLine.startsWith('data:')) {
        return;
      }

      const payloadText = rawLine[5] === ' ' ? rawLine.slice(6) : rawLine.slice(5);
      const trimmed = payloadText.trim();
      if (!trimmed) {
        return;
      }
      if (trimmed === '[DONE]') {
        sawDone = true;
        return;
      }

      const parsed = safeJsonParse(trimmed);
      if (!parsed.ok || !parsed.value || typeof parsed.value !== 'object') {
        return;
      }

      const event = parsed.value;
      if (event.timings && typeof event.timings === 'object') {
        lastTimings = event.timings;
      }
      if (event.usage && typeof event.usage === 'object') {
        lastUsage = event.usage;
      }

      const choice = Array.isArray(event.choices) ? event.choices[0] : null;
      const delta = choice && typeof choice === 'object' ? choice.delta : null;
      if (!delta || typeof delta !== 'object') {
        return;
      }

      const contentDelta = typeof delta.content === 'string' ? delta.content : '';
      const reasoningDelta =
        typeof delta.reasoning_content === 'string'
          ? delta.reasoning_content
          : (typeof delta.reasoning === 'string' ? delta.reasoning : '');

      if (contentDelta.length === 0 && reasoningDelta.length === 0) {
        return;
      }

      if (ttftMs === null) {
        ttftMs = Math.max(0, round2(performance.now() - startedAt));
      }
      observedDeltaTokens += 1;
      content += contentDelta;
      reasoning += reasoningDelta;

      if (typeof onDelta === 'function') {
        onDelta({
          content: contentDelta,
          reasoning: reasoningDelta,
          totalContent: content,
          totalReasoning: reasoning,
        });
      }
    };

    const drainBufferLines = () => {
      let newlineIdx;
      while ((newlineIdx = buffer.indexOf('\n')) !== -1) {
        let line = buffer.slice(0, newlineIdx);
        buffer = buffer.slice(newlineIdx + 1);
        if (line.endsWith('\r')) {
          line = line.slice(0, -1);
        }
        processLine(line);
        if (sawDone || signal?.aborted) {
          return;
        }
      }
    };

    const onAbort = () => {
      reader.cancel().catch(() => {});
    };
    if (signal && typeof signal.addEventListener === 'function') {
      signal.addEventListener('abort', onAbort, { once: true });
    }

    try {
      while (!sawDone) {
        if (signal?.aborted) {
          return abortedResult();
        }

        const { value, done } = await reader.read();
        if (done) {
          buffer += decoder.decode();
          drainBufferLines();
          if (!sawDone && !signal?.aborted && buffer.length > 0) {
            const trailing = buffer.endsWith('\r') ? buffer.slice(0, -1) : buffer;
            buffer = '';
            processLine(trailing);
          }
          break;
        }

        if (value) {
          buffer += decoder.decode(value, { stream: true });
          drainBufferLines();
          if (sawDone) {
            await reader.cancel().catch(() => {});
            break;
          }
          if (signal?.aborted) {
            await reader.cancel().catch(() => {});
            return abortedResult();
          }
        }
      }

      if (signal?.aborted) {
        return abortedResult();
      }

      const finalResult = {
        ok: true,
        content,
        reasoning,
        metrics: currentMetrics(),
        aborted: false,
      };
      if (typeof onDone === 'function') {
        onDone(finalResult);
      }
      return finalResult;
    } catch (err) {
      if (isAbortError(err, signal)) {
        return abortedResult();
      }
      return failWith({
        statusCode: null,
        code: err?.code || 'stream_error',
        message: err?.message || 'Stream interrupted unexpectedly',
        detail: err?.cause?.message || null,
      });
    } finally {
      if (signal && typeof signal.removeEventListener === 'function') {
        signal.removeEventListener('abort', onAbort);
      }
    }
  }
}

module.exports = {
  ChatBridge,
};
