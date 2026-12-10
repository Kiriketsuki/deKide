import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { decide, companionChoice } from '../src/index.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const LIVE = process.env.KIDECIDE_LIVE === '1';

test('live smoke test against gemini-decision-1 free tier', { skip: !LIVE }, async () => {
  const spec = JSON.parse(
    fs.readFileSync(path.resolve(HERE, '..', 'presets', 'route-skill.json'), 'utf8'),
  );
  const res = await decide({
    provider: 'gemini',
    input: 'Investigate why the webhook handler drops retries after HTTP 429.',
    questions: spec.questions,
  });
  assert.equal(res.provider, 'gemini');
  assert.equal(res.usage.outputTokens, 0);
  assert.equal(res.usage.outputBilled, false);
  const routed = companionChoice(res.answers.needs_specialist, res.answers.route);
  assert.equal(routed.action, 'act');
  assert.equal(routed.choice, 'diagnose');
});
