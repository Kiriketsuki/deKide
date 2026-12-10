import { loadConfig, resolveApiKey } from './config.mjs';
import { resolveProvider } from './providers/index.mjs';

const RETRYABLE_STATUSES = new Set([408, 429, 500, 502, 503, 504, 529]);

export class DecisionApiError extends Error {
  constructor(message, { status, provider, code, body } = {}) {
    super(message);
    this.name = 'DecisionApiError';
    this.status = status;
    this.provider = provider;
    this.code = code;
    this.body = body;
  }
}

function defaultSleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseRetryAfterMs(headerVal) {
  if (!headerVal) return null;
  const secs = Number(headerVal);
  if (Number.isFinite(secs) && secs >= 0) return Math.min(secs * 1000, 30000);
  const dateMs = Date.parse(headerVal);
  if (Number.isFinite(dateMs)) return Math.max(0, Math.min(dateMs - Date.now(), 30000));
  return null;
}

/**
 * Run a normalized decision request against any registered provider.
 */
export async function decide(
  {
    input,
    state,
    questions,
    provider: requestedProvider,
    model,
    longContext = false,
    apiKey,
    timeoutMs,
    maxRetries = 2,
    env = process.env,
    cwd = process.cwd(),
    keyDir,
    fetchImpl = globalThis.fetch,
    sleepImpl = defaultSleep,
  } = {},
) {
  const payloadInput = input !== undefined ? input : state;
  const cfg = loadConfig({ cwd, env });
  const chosenProviderName = requestedProvider || cfg.provider || 'auto';
  const adapter = resolveProvider(chosenProviderName, {
    env,
    keyDir: keyDir || cfg.keyDir,
    apiKey,
  });

  const resolvedModel =
    model ||
    (adapter.name === 'gemini'
      ? cfg.geminiModel
      : adapter.name === 'typesafe'
        ? cfg.typesafeModel
        : adapter.defaultModel);

  const auth =
    adapter.requiresAuth === false
      ? { key: null, source: 'none' }
      : resolveApiKey(adapter, { apiKey, env, keyDir: keyDir || cfg.keyDir });

  if (adapter.requiresAuth !== false && !auth.key) {
    const vars = (adapter.envVars || []).join(' or ');
    throw new Error(
      `Missing API key for provider "${adapter.name}". Set ${vars} or create ${keyDir || cfg.keyDir}/${adapter.name}.key.`,
    );
  }

  const effectiveTimeout = timeoutMs ?? cfg.timeoutMs;

  if (typeof adapter.decide === 'function') {
    const started = performance.now();
    const res = await adapter.decide(
      { input: payloadInput, questions, model: resolvedModel, longContext },
      { apiKey: auth.key, timeoutMs: effectiveTimeout, fetchImpl },
    );
    const latencyMs = Math.round(performance.now() - started);
    return {
      provider: adapter.name,
      model: resolvedModel,
      latencyMs,
      ...res,
    };
  }

  if (typeof fetchImpl !== 'function') {
    throw new Error('Fetch API is unavailable. Use Node.js 20 or newer, or pass fetchImpl.');
  }

  const req = adapter.buildRequest({
    input: payloadInput,
    questions,
    model: resolvedModel,
    longContext,
  });

  const headers = {
    ...(req.headers || {}),
    ...(auth.key && typeof req.authHeader === 'function' ? req.authHeader(auth.key) : {}),
  };

  let lastError;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const started = performance.now();
    let response;
    try {
      response = await fetchImpl(req.url, {
        method: req.method || 'POST',
        headers,
        body: JSON.stringify(req.body),
        signal: AbortSignal.timeout(effectiveTimeout),
      });
    } catch (err) {
      lastError = err;
      if (attempt < maxRetries) {
        await sleepImpl(400 * (attempt + 1));
        continue;
      }
      throw new DecisionApiError(
        `Network failure calling ${adapter.name}: ${err?.message || String(err)}`,
        { provider: adapter.name, code: err?.code || err?.name },
      );
    }

    const latencyMs = Math.round(performance.now() - started);
    const rawText = await response.text();
    let parsed = null;
    try {
      parsed = rawText ? JSON.parse(rawText) : null;
    } catch {
      parsed = null;
    }

    if (response.ok) {
      return adapter.normalizeResponse(parsed, { model: req.model, latencyMs });
    }

    const apiCode = parsed?.error?.code || parsed?.code || undefined;
    const apiMessage =
      parsed?.error?.message || parsed?.detail || parsed?.message || rawText.slice(0, 240) || response.statusText;
    lastError = new DecisionApiError(
      `${adapter.name} API error (${response.status}): ${apiMessage}`,
      { status: response.status, provider: adapter.name, code: apiCode, body: parsed },
    );

    if (RETRYABLE_STATUSES.has(response.status) && attempt < maxRetries) {
      const retryAfter = parseRetryAfterMs(response.headers?.get?.('retry-after'));
      await sleepImpl(retryAfter ?? 500 * (attempt + 1));
      continue;
    }
    throw lastError;
  }

  throw lastError;
}
