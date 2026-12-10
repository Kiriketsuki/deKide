import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const BIN = path.resolve(HERE, '..', 'bin', 'kidecide.mjs');

function runCli(args, env = {}) {
  return execFileSync(process.execPath, [BIN, ...args], {
    encoding: 'utf8',
    env: { ...process.env, GEMINI_API_KEY: '', GOOGLE_API_KEY: '', TYPESAFE_API_KEY: '', ...env },
  });
}

test('CLI lists built-in providers and never prints secret values', () => {
  const out = runCli(['providers'], { GEMINI_API_KEY: 'super-secret-value-12345' });
  assert.equal(out.includes('super-secret-value-12345'), false);
  const parsed = JSON.parse(out);
  const names = parsed.providers.map((p) => p.name);
  assert.ok(names.includes('gemini'));
  assert.ok(names.includes('typesafe'));
  const gemini = parsed.providers.find((p) => p.name === 'gemini');
  assert.equal(gemini.configured, true);
  assert.equal(gemini.keySource, 'env:GEMINI_API_KEY');
});

test('CLI lists all shipped presets', () => {
  const out = runCli(['presets']);
  const parsed = JSON.parse(out);
  const names = parsed.presets.map((p) => p.name);
  assert.deepEqual(names, ['classify-item', 'gate-review', 'route-skill', 'triage-thread']);
});

test('CLI doctor reports environment status cleanly without live flag', () => {
  const out = runCli(['doctor']);
  const parsed = JSON.parse(out);
  assert.equal(parsed.defaultProvider, 'auto');
  assert.equal(parsed.providers.length, 2);
});
