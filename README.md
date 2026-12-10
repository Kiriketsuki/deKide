# kidecide

A zero-dependency Node.js CLI and library for calibrated decision models. One normalized request format works across Google Gemini Decision 1, TypeSafe AI Jev, and any custom provider adapter you register.

Decision models evaluate a shared input against typed questions in one pass and return calibrated probabilities rather than generated prose. Your code keeps control of thresholds, branching, arithmetic, and escalation.

## Why this kit exists

- **One contract across providers.** Write `noul`, `choice`, and `score` questions once and run them on `gemini-decision-1` or `jev-latest`.
- **Zero runtime dependencies.** Requires Node.js 20 or newer and uses built-in `fetch`.
- **Pluggable provider registry.** Register a custom cloud or local classifier with `registerProvider()`.
- **Reusable presets and patterns.** Ships ready-to-use presets for skill routing, thread triage, review gating, and item classification, plus `gate()`, `companionChoice()`, and `weightedScore()` helpers.
- **Safe key handling.** Reads API keys from environment variables or `~/.config/kidecide/<provider>.key` (mode `0600`). Never prints or commits keys.

## Providers

| Provider | Model ID | Endpoint | Primitives | Modalities | Pricing (USD) | Free tier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `gemini` | `gemini-decision-1` | `POST generativelanguage.googleapis.com/v1beta/decisions` | `noul`, `choice`, `score` | text, image, audio, video, PDF (262K tokens) | Paid: USD 0.10 / 1M input, 0 output tokens | Yes (Google AI Studio: 200 RPM, 50K TPM, 10K RPD) |
| `typesafe` | `jev-latest` (`jev-1.14.0`) | `POST api.typesafe.ai/v1/systemone` | `noul`, `choice`, `score`, `box` | text, PNG/JPEG images (64K default, 262K opt-in) | Paid: USD 0.042 / 1M input, free output tokens | No ongoing free tier (prepaid balance required) |

### Privacy note

Google may use AI Studio Free Tier data to improve Google products. Use a Paid Tier key or TypeSafe paid API for private, confidential, or employer data.

## Quick start

Clone the repo and run a check with no install step:

```bash
git clone https://github.com/Kiriketsuki/kidecide.git
cd kidecide
```

Export a free-tier Gemini API key from Google AI Studio (or place it in `~/.config/kidecide/gemini.key` with mode `0600`):

```bash
export GEMINI_API_KEY="your-key"
node bin/kidecide.mjs doctor --live
```

Run a built-in preset:

```bash
node bin/kidecide.mjs preset route-skill --input "Find why the OAuth callback returns 401."
node bin/kidecide.mjs preset triage-thread --input "CI failed on the same lint error for the third round."
node bin/kidecide.mjs preset gate-review --input "Refactor session token validation and add refresh rotation."
```

Run a custom question spec file:

```bash
node bin/kidecide.mjs decide --spec presets/classify-item.json --input "Export crashes on empty CSV."
```

Switch providers with `--provider typesafe` once `TYPESAFE_API_KEY` is set.

## Library usage

```js
import { decide, companionChoice } from './src/index.mjs';

const result = await decide({
  input: 'The payment webhook timed out three times.',
  questions: {
    in_scope: { type: 'noul', instructions: 'Is this an engineering issue?' },
    team: {
      type: 'choice',
      instructions: 'Which queue should own this?',
      criteria: {
        billing: 'Charges, refunds, and payment webhooks.',
        auth: 'Login, sessions, and permissions.',
        other: 'Anything outside these queues.',
      },
    },
  },
});

const routed = companionChoice(result.answers.in_scope, result.answers.team, {
  scopeThreshold: 0.6,
  choiceThreshold: 0.75,
  fallback: 'human_review',
});
```

## Extending with a custom provider

Register any HTTP endpoint or local classifier through `registerProvider()`. See [examples/custom-provider.mjs](examples/custom-provider.mjs) for a runnable example.

```js
import { registerProvider, decide } from './src/index.mjs';

registerProvider({
  name: 'my-backend',
  defaultModel: 'v1',
  requiresAuth: false,
  async decide({ input, questions }) {
    return { answers: {}, usage: { inputTokens: 0, outputTokens: 0, outputBilled: false } };
  },
});
```

## Configuration

Copy `kidecide.env.example` to `kidecide.env` to override default provider, model IDs, timeout, or key directory. Git ignores `kidecide.env` and `*.key`.

Key lookup order for each provider:

1. Explicit `apiKey` option in code.
2. Provider environment variable (`GEMINI_API_KEY` or `GOOGLE_API_KEY` for `gemini`, or `TYPESAFE_API_KEY` for `typesafe`).
3. Key file at `~/.config/kidecide/<provider>.key` (or `$KIDECIDE_KEY_DIR/<provider>.key`).

## Tests

```bash
npm test
KIDECIDE_LIVE=1 npm run test:live
```

## License

MIT. See [LICENSE](LICENSE).
