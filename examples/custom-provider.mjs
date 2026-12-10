import { decide, registerProvider } from '../src/index.mjs';

// Example: plug in any custom or local decision backend in ~20 lines.
registerProvider({
  name: 'keyword-local',
  displayName: 'Local Keyword Classifier (Example)',
  defaultModel: 'rules-v1',
  requiresAuth: false,
  primitives: ['noul'],
  modalities: ['text'],
  hasFreeTier: true,
  async decide({ input, questions }) {
    const text = String(input).toLowerCase();
    const answers = {};
    for (const [key, q] of Object.entries(questions)) {
      const hit = text.includes('crash') || text.includes('error') || text.includes('500');
      const p = hit ? 0.92 : 0.12;
      answers[key] = { type: q.type, noul: p, confidence: Math.max(p, 1 - p) };
    }
    return {
      answers,
      usage: { inputTokens: text.length, outputTokens: 0, outputBilled: false },
    };
  },
});

const res = await decide({
  provider: 'keyword-local',
  input: 'Checkout failed with HTTP 500 after applying coupon.',
  questions: {
    is_bug: { type: 'noul', instructions: 'Is this a bug report?' },
  },
});

console.log(JSON.stringify(res, null, 2));
