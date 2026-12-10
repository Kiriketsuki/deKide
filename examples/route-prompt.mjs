import { decide, companionChoice } from '../src/index.mjs';

const prompt = process.argv.slice(2).join(' ') || 'Find why the OAuth callback returns 401 after token refresh.';

const result = await decide({
  input: prompt,
  questions: {
    in_scope: {
      type: 'noul',
      instructions: 'Is this a concrete software engineering task?',
    },
    role: {
      type: 'choice',
      instructions: 'Which specialist role should handle this request first?',
      criteria: {
        explore: 'Search files or explain repository structure.',
        diagnose: 'Investigate a bug, failure, or unexpected error.',
        implement: 'Write new code or modify existing behavior.',
        review: 'Review a diff, pull request, or security risk.',
        other: 'None of the roles above fit.',
      },
    },
  },
});

const routed = companionChoice(result.answers.in_scope, result.answers.role, {
  scopeThreshold: 0.6,
  choiceThreshold: 0.7,
  fallback: 'general_agent',
});

console.log(
  JSON.stringify(
    {
      provider: result.provider,
      model: result.model,
      latencyMs: result.latencyMs,
      usage: result.usage,
      routed,
      answers: result.answers,
    },
    null,
    2,
  ),
);
