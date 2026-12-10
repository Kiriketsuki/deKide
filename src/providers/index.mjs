import { resolveApiKey } from '../config.mjs';
import { geminiProvider } from './gemini.mjs';
import { typesafeProvider } from './typesafe.mjs';

const registry = new Map();

export function registerProvider(adapter) {
  if (!adapter || typeof adapter.name !== 'string' || !adapter.name.trim()) {
    throw new Error('Provider adapter must have a non-empty string name.');
  }
  const hasHttpShape =
    typeof adapter.buildRequest === 'function' && typeof adapter.normalizeResponse === 'function';
  const hasCustomDecide = typeof adapter.decide === 'function';
  if (!hasHttpShape && !hasCustomDecide) {
    throw new Error(
      `Provider "${adapter.name}" must implement either decide(req, ctx) or both buildRequest() and normalizeResponse().`,
    );
  }
  registry.set(adapter.name.toLowerCase(), adapter);
  return adapter;
}

export function unregisterProvider(name) {
  return registry.delete(String(name || '').toLowerCase());
}

export function getProvider(name) {
  return registry.get(String(name || '').toLowerCase()) || null;
}

export function listProviders() {
  return Array.from(registry.values());
}

/**
 * Pick a provider by explicit name or 'auto' (prefers first registered provider with a configured key).
 */
export function resolveProvider(requested = 'auto', { env = process.env, keyDir, apiKey } = {}) {
  const name = String(requested || 'auto').trim().toLowerCase();
  if (name !== 'auto') {
    const found = getProvider(name);
    if (!found) {
      const known = listProviders().map((p) => p.name).join(', ');
      throw new Error(`Unknown decision provider "${requested}". Registered providers: ${known}.`);
    }
    return found;
  }

  for (const provider of listProviders()) {
    if (provider.requiresAuth === false) return provider;
    const { key } = resolveApiKey(provider, { apiKey, env, keyDir });
    if (key) return provider;
  }
  throw new Error(
    'No configured decision provider found. Set GEMINI_API_KEY (free tier in Google AI Studio) or TYPESAFE_API_KEY, or place a key file in ~/.config/kidecide/<provider>.key.',
  );
}

// Register built-in providers (order sets 'auto' preference: Gemini free tier first, then TypeSafe).
registerProvider(geminiProvider);
registerProvider(typesafeProvider);

export { geminiProvider, typesafeProvider };
