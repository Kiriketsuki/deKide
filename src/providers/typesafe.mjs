const TYPESAFE_ENDPOINT = 'https://api.typesafe.ai/v1/systemone';

export function validateTypesafeQuestions(questions) {
  const entries = Object.entries(questions || {});
  if (entries.length < 1) {
    throw new Error('TypeSafe System One API requires at least 1 question.');
  }
  const normalized = {};
  for (const [key, q] of entries) {
    if (!q || typeof q !== 'object') {
      throw new Error(`Question "${key}" must be an object.`);
    }
    if (!['noul', 'choice', 'score', 'box'].includes(q.type)) {
      throw new Error(
        `TypeSafe Jev does not support question type "${q.type}" on "${key}". Supported: noul, choice, score, box.`,
      );
    }
    if (!q.instructions || (typeof q.instructions === 'string' && !q.instructions.trim())) {
      throw new Error(`Question "${key}" requires non-empty instructions.`);
    }
    const item = { type: q.type, instructions: q.instructions };
    if (q.type === 'choice') {
      if (!q.criteria || typeof q.criteria !== 'object' || Array.isArray(q.criteria)) {
        throw new Error(`Choice question "${key}" requires a criteria map of option keys to descriptions.`);
      }
      if (Object.keys(q.criteria).length < 2) {
        throw new Error(`Choice question "${key}" requires at least 2 options.`);
      }
      item.criteria = q.criteria;
    } else if (q.type === 'score') {
      if (!Array.isArray(q.criteria) || q.criteria.length < 2) {
        throw new Error(`Score question "${key}" requires an array of at least 2 levels.`);
      }
      item.criteria = q.criteria;
    } else if (q.criteria) {
      item.criteria = q.criteria;
    }
    normalized[key] = item;
  }
  return normalized;
}

export function normalizeTypesafeResponse(raw, { model, latencyMs }) {
  const answers = {};
  for (const [key, ans] of Object.entries(raw?.answers || {})) {
    if (ans.type === 'noul') {
      const p = Number(ans.noul);
      // TypeSafe omits confidence on noul answers; compute symmetric certainty for uniform callers.
      const confidence = ans.confidence !== undefined ? Number(ans.confidence) : Math.max(p, 1 - p);
      answers[key] = { type: 'noul', noul: p, confidence };
    } else if (ans.type === 'choice') {
      answers[key] = {
        type: 'choice',
        choice: ans.choice,
        probabilities: ans.probabilities || {},
        confidence: Number(ans.confidence),
      };
    } else if (ans.type === 'score') {
      answers[key] = {
        type: 'score',
        score: Number(ans.score),
        probabilities: ans.probabilities || {},
        legend: ans.legend || {},
        confidence: Number(ans.confidence),
      };
    } else if (ans.type === 'box') {
      answers[key] = {
        type: 'box',
        box: ans.box,
        confidence: Number(ans.confidence),
      };
    } else {
      answers[key] = ans;
    }
  }
  const usage = raw?.usage || {};
  return {
    provider: 'typesafe',
    model: raw?.model || model,
    latencyMs,
    answers,
    usage: {
      inputTokens: Number(usage.input_tokens ?? 0),
      outputTokens: Number(usage.output_tokens ?? 0),
      outputBilled: false,
    },
    raw,
  };
}

export const typesafeProvider = {
  name: 'typesafe',
  displayName: 'TypeSafe AI Jev',
  defaultModel: 'jev-latest',
  envVars: ['TYPESAFE_API_KEY'],
  primitives: ['noul', 'choice', 'score', 'box'],
  modalities: ['text', 'image'],
  hasFreeTier: false,
  freeTierPrivacyWarning:
    'TypeSafe AI has no ongoing free tier (pay-as-you-go prepaid balance). Customer requests are not used for training.',
  endpoint: TYPESAFE_ENDPOINT,

  buildRequest({ input, questions, model, longContext = false }) {
    if (input === undefined || input === null || (typeof input === 'string' && !input.trim())) {
      throw new Error('TypeSafe System One API requires non-empty input state.');
    }
    const chosenModel = model || this.defaultModel;
    const headers = { 'Content-Type': 'application/json' };
    if (longContext) {
      headers['TypeSafe-Danger-Zone-Long-Context'] = 'true';
    }
    const payload = {
      model: chosenModel,
      state: input,
      questions: validateTypesafeQuestions(questions),
    };
    return {
      url: this.endpoint,
      method: 'POST',
      headers,
      authHeader: (apiKey) => ({ Authorization: `Bearer ${apiKey}` }),
      body: payload,
      model: chosenModel,
    };
  },

  normalizeResponse: normalizeTypesafeResponse,
};
