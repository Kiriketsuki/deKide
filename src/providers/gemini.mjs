const GEMINI_ENDPOINT = 'https://generativelanguage.googleapis.com/v1beta/decisions';
const QUESTION_KEY_RE = /^[A-Za-z0-9_-]{1,64}$/;

export function normalizeGeminiInput(input) {
  if (typeof input === 'string') {
    if (!input.trim()) throw new Error('Gemini Decisions API requires non-empty input.');
    return input;
  }
  if (Array.isArray(input)) {
    if (input.length === 0) throw new Error('Gemini Decisions API requires non-empty input array.');
    return input;
  }
  if (input && typeof input === 'object') {
    // Allow content block object directly, or serialize structured state to JSON text.
    if (typeof input.type === 'string' && ['text', 'image', 'audio', 'video', 'document'].includes(input.type)) {
      return input;
    }
    return JSON.stringify(input);
  }
  throw new Error('Unsupported input type for Gemini Decisions API.');
}

export function validateGeminiQuestions(questions) {
  const entries = Object.entries(questions || {});
  if (entries.length < 1 || entries.length > 1000) {
    throw new Error(`Gemini Decisions API requires 1 to 1,000 questions (got ${entries.length}).`);
  }
  const normalized = {};
  for (const [key, q] of entries) {
    if (!QUESTION_KEY_RE.test(key)) {
      throw new Error(`Invalid Gemini question key "${key}": must match ${QUESTION_KEY_RE}.`);
    }
    if (!q || typeof q !== 'object') {
      throw new Error(`Question "${key}" must be an object.`);
    }
    if (!['noul', 'choice', 'score'].includes(q.type)) {
      throw new Error(
        `Gemini Decision 1 does not support question type "${q.type}" on "${key}". Supported: noul, choice, score.`,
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
      const optCount = Object.keys(q.criteria).length;
      if (optCount < 2 || optCount > 255) {
        throw new Error(`Choice question "${key}" requires 2 to 255 options (got ${optCount}).`);
      }
      item.criteria = q.criteria;
    } else if (q.type === 'score') {
      if (!Array.isArray(q.criteria) || q.criteria.length < 2 || q.criteria.length > 255) {
        throw new Error(`Score question "${key}" requires an array of 2 to 255 non-empty level strings.`);
      }
      item.criteria = q.criteria;
    } else if (q.criteria) {
      item.criteria = q.criteria;
    }
    normalized[key] = item;
  }
  return normalized;
}

export function normalizeGeminiResponse(raw, { model, latencyMs }) {
  const answers = {};
  for (const [key, ans] of Object.entries(raw?.answers || {})) {
    if (ans.type === 'noul') {
      const p = Number(ans.noul);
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
    } else {
      answers[key] = ans;
    }
  }
  const usage = raw?.usage || {};
  return {
    provider: 'gemini',
    model,
    latencyMs,
    answers,
    usage: {
      inputTokens: Number(usage.total_input_tokens ?? 0),
      outputTokens: Number(usage.total_output_tokens ?? 0),
      outputBilled: false,
      byModality: usage.input_tokens_by_modality || [],
    },
    raw,
  };
}

export const geminiProvider = {
  name: 'gemini',
  displayName: 'Google Gemini Decision 1',
  defaultModel: 'gemini-decision-1',
  envVars: ['GEMINI_API_KEY', 'GOOGLE_API_KEY'],
  primitives: ['noul', 'choice', 'score'],
  modalities: ['text', 'image', 'audio', 'video', 'pdf'],
  hasFreeTier: true,
  freeTierPrivacyWarning:
    'Google AI Studio Free Tier data may be used to improve Google products. Use a Paid Tier key for private or confidential data.',
  endpoint: GEMINI_ENDPOINT,

  buildRequest({ input, questions, model }) {
    const chosenModel = model || this.defaultModel;
    const payload = {
      model: chosenModel,
      input: normalizeGeminiInput(input),
      questions: validateGeminiQuestions(questions),
    };
    return {
      url: this.endpoint,
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      authHeader: (apiKey) => ({ 'x-goog-api-key': apiKey }),
      body: payload,
      model: chosenModel,
    };
  },

  normalizeResponse: normalizeGeminiResponse,
};
