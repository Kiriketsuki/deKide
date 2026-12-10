import test from 'node:test';
import assert from 'node:assert/strict';
import { gate, companionChoice, weightedScore, topScoreLevel } from '../src/patterns.mjs';

test('gate acts above threshold and escalates below', () => {
  const high = gate({ type: 'choice', choice: 'billing', confidence: 0.88 }, 0.75);
  assert.equal(high.action, 'act');
  assert.equal(high.value, 'billing');

  const low = gate({ type: 'choice', choice: 'billing', confidence: 0.62 }, 0.75);
  assert.equal(low.action, 'escalate');
  assert.equal(low.value, 'billing');
});

test('companionChoice catches out-of-scope inputs before trusting forced choices', () => {
  const out = companionChoice(
    { type: 'noul', noul: 0.2, confidence: 0.8 },
    { type: 'choice', choice: 'billing', confidence: 0.95 },
    { scopeThreshold: 0.6, choiceThreshold: 0.7, fallback: 'human_review' },
  );
  assert.equal(out.action, 'out_of_scope');
  assert.equal(out.choice, 'human_review');

  const uncertain = companionChoice(
    { type: 'noul', noul: 0.9, confidence: 0.9 },
    { type: 'choice', choice: 'billing', confidence: 0.55 },
    { scopeThreshold: 0.6, choiceThreshold: 0.7, fallback: 'human_review' },
  );
  assert.equal(uncertain.action, 'escalate');
  assert.equal(uncertain.topCandidate, 'billing');

  const ok = companionChoice(
    { type: 'noul', noul: 0.91, confidence: 0.91 },
    { type: 'choice', choice: 'diagnose', confidence: 0.89 },
  );
  assert.equal(ok.action, 'act');
  assert.equal(ok.choice, 'diagnose');
});

test('weightedScore normalizes score and noul answers deterministically', () => {
  const answers = {
    is_urgent: { type: 'noul', noul: 0.8, confidence: 0.8 },
    risk: {
      type: 'score',
      score: 1.5,
      probabilities: { '0': 0, '1': 0.5, '2': 0.5, '3': 0 },
      legend: { '0': 'None', '1': 'Low', '2': 'Med', '3': 'High' },
      confidence: 0.5,
    },
  };
  const combined = weightedScore(answers, { is_urgent: 1, risk: 1 });
  // is_urgent = 0.8, risk = 1.5 / 3 = 0.5 -> average = 0.65
  assert.ok(Math.abs(combined.score - 0.65) < 1e-9);
});

test('topScoreLevel returns highest-probability discrete level and label', () => {
  const top = topScoreLevel({
    type: 'score',
    score: 1.12,
    probabilities: { '0': 0.03, '1': 0.83, '2': 0.14 },
    legend: { '0': 'Cosmetic', '1': 'Workaround', '2': 'Blocked' },
    confidence: 0.83,
  });
  assert.deepEqual(top, { level: 1, probability: 0.83, label: 'Workaround' });
});
