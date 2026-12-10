/**
 * Composable System One patterns: keep judgment in the decision model and branching math in code.
 */

/**
 * Confidence gate: act only when answer confidence meets or exceeds the threshold.
 */
export function gate(answer, threshold = 0.75) {
  if (!answer || typeof answer !== 'object') {
    throw new Error('gate() requires a normalized answer object.');
  }
  const conf = Number(answer.confidence);
  if (!Number.isFinite(conf)) {
    throw new Error('gate() requires a numeric confidence field on the answer.');
  }
  const value =
    answer.type === 'choice'
      ? answer.choice
      : answer.type === 'noul'
        ? answer.noul >= 0.5
        : answer.type === 'score'
          ? answer.score
          : answer.box;
  const action = conf >= threshold ? 'act' : 'escalate';
  return {
    action,
    value,
    confidence: conf,
    threshold,
    answer,
  };
}

/**
 * Companion Noul + Choice pattern: catch out-of-scope inputs before trusting a forced choice.
 */
export function companionChoice(
  scopeAnswer,
  choiceAnswer,
  { scopeThreshold = 0.6, choiceThreshold = 0.7, fallback = 'escalate' } = {},
) {
  if (!scopeAnswer || scopeAnswer.type !== 'noul') {
    throw new Error('companionChoice() requires a noul answer for scopeAnswer.');
  }
  if (!choiceAnswer || choiceAnswer.type !== 'choice') {
    throw new Error('companionChoice() requires a choice answer for choiceAnswer.');
  }
  if (scopeAnswer.noul < scopeThreshold) {
    return {
      action: 'out_of_scope',
      choice: fallback,
      scopeProbability: scopeAnswer.noul,
      choiceConfidence: choiceAnswer.confidence,
    };
  }
  if (choiceAnswer.confidence < choiceThreshold) {
    return {
      action: 'escalate',
      choice: fallback,
      topCandidate: choiceAnswer.choice,
      scopeProbability: scopeAnswer.noul,
      choiceConfidence: choiceAnswer.confidence,
    };
  }
  return {
    action: 'act',
    choice: choiceAnswer.choice,
    scopeProbability: scopeAnswer.noul,
    choiceConfidence: choiceAnswer.confidence,
  };
}

/**
 * Composite scoring: combine normalized [0, 1] atomic score/noul answers in deterministic code.
 */
export function weightedScore(answers, weights) {
  let weightSum = 0;
  let total = 0;
  const breakdown = {};

  for (const [key, rawWeight] of Object.entries(weights || {})) {
    const w = Number(rawWeight);
    if (!Number.isFinite(w) || w < 0) {
      throw new Error(`Invalid weight for "${key}": expected non-negative number.`);
    }
    const ans = answers?.[key];
    if (!ans) {
      throw new Error(`Missing answer "${key}" referenced in weights.`);
    }
    let normalized;
    if (ans.type === 'noul') {
      normalized = Number(ans.noul);
    } else if (ans.type === 'score') {
      const levels = Object.keys(ans.legend || ans.probabilities || {}).length;
      const maxIndex = Math.max(1, levels - 1);
      normalized = Number(ans.score) / maxIndex;
    } else {
      throw new Error(`weightedScore() supports noul and score answers (got "${ans.type}" on "${key}").`);
    }
    breakdown[key] = normalized;
    total += normalized * w;
    weightSum += w;
  }

  return {
    score: weightSum > 0 ? total / weightSum : 0,
    breakdown,
  };
}

/**
 * Pick the single highest-probability discrete level from a score answer.
 */
export function topScoreLevel(scoreAnswer) {
  if (!scoreAnswer || scoreAnswer.type !== 'score') {
    throw new Error('topScoreLevel() requires a score answer.');
  }
  const entries = Object.entries(scoreAnswer.probabilities || {});
  if (entries.length === 0) return null;
  entries.sort((a, b) => Number(b[1]) - Number(a[1]));
  const [level, probability] = entries[0];
  return {
    level: Number(level),
    probability: Number(probability),
    label: scoreAnswer.legend?.[level] ?? null,
  };
}
