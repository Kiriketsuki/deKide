import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  decide,
  DecisionApiError,
  registerProvider,
  unregisterProvider,
  resolveApiKey,
  geminiProvider,
  typesafeProvider,
} from '../src/index.mjs';

function makeJsonResponse(body, { status = 200, headers = {} } = {}) {
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: status === 200 ? 'OK' : 'Error',
    headers: new Headers(headers),
    async text() {
      return JSON.stringify(body);
    },
  };
}

test('gemini adapter builds v1beta request and normalizes noul/choice/score response', async () => {
  let seenUrl = '';
  let seenHeaders = null;
  let seenBody = null;

  const mockFetch = async (url, init) => {
    seenUrl = url;
    seenHeaders = init.headers;
    seenBody = JSON.parse(init.body);
    return makeJsonResponse({
      answers: {
        is_bug: { type: 'noul', noul: 0.96, confidence: 0.96 },
        route: {
          type: 'choice',
          choice: 'diagnose',
          probabilities: { diagnose: 0.91, implement: 0.09 },
          confidence: 0.91,
        },
        severity: {
          type: 'score',
          score: 1.85,
          probabilities: { '0': 0.02, '1': 0.11, '2': 0.87 },
          legend: { '0': 'Low', '1': 'Medium', '2': 'High' },
          confidence: 0.87,
        },
      },
      usage: {
        total_input_tokens: 180,
        total_output_tokens: 0,
        input_tokens_by_modality: [{ modality: 'text', tokens: 180 }],
      },
    });
  };

  const res = await decide({
    provider: 'gemini',
    apiKey: 'test-gemini-key',
    input: { title: 'Login 500 error' },
    questions: {
      is_bug: { type: 'noul', instructions: 'Is this a bug?' },
      route: {
        type: 'choice',
        instructions: 'Which role?',
        criteria: { diagnose: 'Debug issues', implement: 'Build features' },
      },
      severity: {
        type: 'score',
        instructions: 'Severity?',
        criteria: ['Low', 'Medium', 'High'],
      },
    },
    fetchImpl: mockFetch,
  });

  assert.equal(seenUrl, 'https://generativelanguage.googleapis.com/v1beta/decisions');
  assert.equal(seenHeaders['x-goog-api-key'], 'test-gemini-key');
  assert.equal(seenBody.model, 'gemini-decision-1');
  assert.equal(seenBody.input, JSON.stringify({ title: 'Login 500 error' }));
  assert.equal(res.provider, 'gemini');
  assert.equal(res.answers.is_bug.noul, 0.96);
  assert.equal(res.answers.route.choice, 'diagnose');
  assert.equal(res.answers.severity.score, 1.85);
  assert.equal(res.usage.inputTokens, 180);
  assert.equal(res.usage.outputTokens, 0);
  assert.equal(res.usage.outputBilled, false);
});

test('gemini adapter rejects box primitive before network call', async () => {
  let called = false;
  await assert.rejects(
    () =>
      decide({
        provider: 'gemini',
        apiKey: 'test-key',
        input: 'image state',
        questions: {
          loc: { type: 'box', instructions: 'Find the button' },
        },
        fetchImpl: async () => {
          called = true;
          throw new Error('should not fetch');
        },
      }),
    /does not support question type "box"/,
  );
  assert.equal(called, false);
});

test('typesafe adapter sends Bearer auth, optional long-context header, and computes noul confidence', async () => {
  let seenHeaders = null;
  let seenBody = null;

  const mockFetch = async (_url, init) => {
    seenHeaders = init.headers;
    seenBody = JSON.parse(init.body);
    return makeJsonResponse({
      model: 'jev-1.14.0',
      answers: {
        is_urgent: { type: 'noul', noul: 0.12 },
      },
      usage: { input_tokens: 420, output_tokens: 18 },
    });
  };

  const res = await decide({
    provider: 'typesafe',
    apiKey: 'jv_test_key',
    longContext: true,
    input: 'Routine dependency update PR.',
    questions: {
      is_urgent: { type: 'noul', instructions: 'Is this urgent?' },
    },
    fetchImpl: mockFetch,
  });

  assert.equal(seenHeaders.Authorization, 'Bearer jv_test_key');
  assert.equal(seenHeaders['TypeSafe-Danger-Zone-Long-Context'], 'true');
  assert.equal(seenBody.state, 'Routine dependency update PR.');
  assert.equal(res.model, 'jev-1.14.0');
  assert.equal(res.answers.is_urgent.noul, 0.12);
  assert.ok(Math.abs(res.answers.is_urgent.confidence - 0.88) < 1e-9);
  assert.equal(res.usage.inputTokens, 420);
  assert.equal(res.usage.outputTokens, 18);
  assert.equal(res.usage.outputBilled, false);
});

test('retries on 429 and succeeds on second attempt, fails fast on 400', async () => {
  let attempts = 0;
  const res = await decide({
    provider: 'gemini',
    apiKey: 'test-key',
    input: 'Retry test',
    questions: { ok: { type: 'noul', instructions: 'Is this a test?' } },
    sleepImpl: async () => {},
    fetchImpl: async () => {
      attempts++;
      if (attempts === 1) {
        return makeJsonResponse({ error: { message: 'rate limited' } }, { status: 429 });
      }
      return makeJsonResponse({
        answers: { ok: { type: 'noul', noul: 0.9, confidence: 0.9 } },
        usage: { total_input_tokens: 10, total_output_tokens: 0 },
      });
    },
  });
  assert.equal(attempts, 2);
  assert.equal(res.answers.ok.noul, 0.9);

  let badAttempts = 0;
  await assert.rejects(
    () =>
      decide({
        provider: 'gemini',
        apiKey: 'test-key',
        input: 'Blocked input',
        questions: { ok: { type: 'noul', instructions: 'Blocked?' } },
        sleepImpl: async () => {},
        fetchImpl: async () => {
          badAttempts++;
          return makeJsonResponse({ error: { code: 'safety', message: 'blocked' } }, { status: 400 });
        },
      }),
    (err) => err instanceof DecisionApiError && err.status === 400 && err.code === 'safety',
  );
  assert.equal(badAttempts, 1);
});

test('custom provider registration works through decide()', async () => {
  registerProvider({
    name: 'mock-custom',
    defaultModel: 'custom-1',
    requiresAuth: false,
    async decide({ questions }) {
      const answers = {};
      for (const key of Object.keys(questions)) {
        answers[key] = { type: 'noul', noul: 0.77, confidence: 0.77 };
      }
      return { answers, usage: { inputTokens: 5, outputTokens: 0, outputBilled: false } };
    },
  });
  try {
    const res = await decide({
      provider: 'mock-custom',
      input: 'hello',
      questions: { check: { type: 'noul', instructions: 'Check?' } },
    });
    assert.equal(res.provider, 'mock-custom');
    assert.equal(res.answers.check.noul, 0.77);
  } finally {
    unregisterProvider('mock-custom');
  }
});

test('resolveApiKey reads key file fallback without requiring env var', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'kidecide-key-'));
  try {
    fs.writeFileSync(path.join(dir, 'gemini.key'), 'file-secret-value\n', 'utf8');
    const resolved = resolveApiKey(geminiProvider, { env: {}, keyDir: dir });
    assert.equal(resolved.key, 'file-secret-value');
    assert.match(resolved.source, /^file:/);
    const missing = resolveApiKey(typesafeProvider, { env: {}, keyDir: dir });
    assert.equal(missing.key, null);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
