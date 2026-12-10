import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

/**
 * Parse a simple KEY=VALUE env file without mutating process.env.
 */
export function parseEnvFile(filePath) {
  if (!filePath || !fs.existsSync(filePath)) return {};
  const text = fs.readFileSync(filePath, 'utf8');
  const out = {};
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq <= 0) continue;
    const key = line.slice(0, eq).trim();
    let val = line.slice(eq + 1).trim();
    if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
      val = val.slice(1, -1);
    }
    if (key) out[key] = val;
  }
  return out;
}

export function defaultKeyDir(env = process.env) {
  if (env.KIDECIDE_KEY_DIR) return expandHome(env.KIDECIDE_KEY_DIR);
  const xdg = env.XDG_CONFIG_HOME;
  if (xdg) return path.join(xdg, 'kidecide');
  return path.join(os.homedir(), '.config', 'kidecide');
}

function expandHome(p) {
  if (p.startsWith('~/') || p.startsWith('~\\')) {
    return path.join(os.homedir(), p.slice(2));
  }
  return p;
}

/**
 * Load merged non-secret runtime settings from kidecide.env (if present) and env vars.
 */
export function loadConfig({ cwd = process.cwd(), env = process.env } = {}) {
  const fileVals = parseEnvFile(path.join(cwd, 'kidecide.env'));
  const merged = { ...fileVals, ...env };
  const timeoutRaw = Number(merged.KIDECIDE_TIMEOUT_MS);
  return {
    provider: (merged.KIDECIDE_PROVIDER || 'auto').trim().toLowerCase(),
    geminiModel: (merged.KIDECIDE_GEMINI_MODEL || 'gemini-decision-1').trim(),
    typesafeModel: (merged.KIDECIDE_TYPESAFE_MODEL || 'jev-latest').trim(),
    timeoutMs: Number.isFinite(timeoutRaw) && timeoutRaw > 0 ? timeoutRaw : 15000,
    keyDir: defaultKeyDir(merged),
  };
}

/**
 * Resolve an API key for a provider without ever exposing its value in metadata.
 * Precedence: explicit option -> environment variable(s) -> key file (<keyDir>/<provider>.key).
 */
export function resolveApiKey(provider, { apiKey, env = process.env, keyDir } = {}) {
  if (apiKey && String(apiKey).trim()) {
    return { key: String(apiKey).trim(), source: 'option' };
  }
  for (const envName of provider.envVars || []) {
    const val = env[envName];
    if (val && String(val).trim()) {
      return { key: String(val).trim(), source: `env:${envName}` };
    }
  }
  const dir = keyDir || defaultKeyDir(env);
  const keyFile = path.join(dir, `${provider.name}.key`);
  if (fs.existsSync(keyFile)) {
    const raw = fs.readFileSync(keyFile, 'utf8').trim();
    if (raw) {
      return { key: raw, source: `file:${keyFile}` };
    }
  }
  return { key: null, source: null };
}
