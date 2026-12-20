# deKide

`deKide` is a Rust library, CLI, stdio MCP server, and harness hook binary for typed decisions with hosted and local models. It separates the Policy Decision Point (PDP) from the Policy Enforcement Point (PEP). You send one input and typed questions (`noul`, `choice`, `score`, `box`), and `deKide` returns answers, calibration metadata, selective verdicts (`accept`, `reject`, `abstain`), and token usage.

## Architecture

- **Core engine (`src/client.rs`, `src/providers/`)**: Calls Google `gemini-decision-1`, TypeSafe `jev-latest`, OpenAI-compatible endpoints, Gemini Flash-Lite, or custom Rust providers with bounded retries and automatic secret scrubbing.
- **Declarative policies (`policies/*.dekide.json`)**: Bundles questions, privacy requirements, `weighted_noul` or single-question decision rules, and empirically tuned selective-prediction thresholds.
- **Free-Tier privacy guard (`src/privacy.rs`)**: Fails closed on Gemini Free Tier unless GitHub confirms the repository is public (24-hour cache), `DEKIDE_PUBLIC_REPOS` allowlists it, or you pass an override (`DEKIDE_PAID_TIER=1`, `DEKIDE_ALLOW_PRIVATE=1`, or `--allow-private`).
- **Calibration harness (`src/eval.rs`)**: Measures Brier score, binned ECE, precision/recall, risk-coverage sweeps (`0.50..0.95`), finite-sample split conformal quantiles, and `--perturb` flip rates.
- **Integrations (`src/mcp.rs`, `src/hooks.rs`)**: Exposes a zero-dependency stdio JSON-RPC 2.0 MCP server (`dekide mcp`) and opt-in native hooks (`dekide hook`) with shadow logging and fail-open timeouts.

## Installation and Quick Start

Install from this checkout with Rust 1.88 or later. Run the guided setup wizard to store your default provider, API key, privacy tier, and hook defaults.

```sh
cargo install --locked --path .
dekide setup
dekide config
dekide doctor
```

You can also set keys or individual settings directly from the command line without editing files by hand.

```sh
dekide key set gemini
dekide config set paid-tier true
dekide config set public-repos owner/repo
dekide config show
```

Then run a starter policy, a preset, or a custom JSON spec.

```sh
dekide policy spec-compliance --input @diff.json
dekide policy visual-oracle --image evals/fixtures/visual/header-layout-a.png
dekide preset route-skill --input "Investigate why webhook retries stop after HTTP 429."
dekide decide --spec presets/classify-item.json --input @report.txt
dekide decide --spec presets/classify-item.json --input "Classify the attached issue report." --file report.pdf --provider gemini
```

You can pass input with `--input` (text or `@path`), piped stdin, or the spec `input` field (`state` also works). Attach images with `--image` (PNG or JPEG) or documents with `--file` (PNG, JPEG, or PDF). Add `--raw` to keep the provider payload. Built-in policies and presets work from any directory. Files in `./policies/<name>.dekide.json` or `./presets/<name>.json` override or extend the embedded defaults.

## CLI Reference

| Command | Purpose |
| --- | --- |
| `dekide setup` (`init`) | Guided wizard for default provider, API keys, privacy tier, and optional defaults. Supports `--non-interactive` flags. |
| `dekide config [show\|set\|get\|unset\|path\|reset]` | View or update persistent non-secret settings in `<key_dir>/config.json`. Bare `dekide config` runs `show`. |
| `dekide key [status\|set\|remove]` | Inspect, store (hidden input or `--stdin`), or remove per-provider API key files in `<key_dir>/<provider>.key`. |
| `dekide decide --spec <FILE>` | Run a raw JSON decision spec against the selected provider. |
| `dekide policy <NAME_OR_PATH>` | Evaluate input against a `*.dekide.json` policy bundle with the privacy guard. |
| `dekide policies` | List embedded starter policies and local `./policies/*.dekide.json` files. |
| `dekide preset <NAME>` | Run an embedded or local `./presets/<NAME>.json` preset. |
| `dekide presets` | List embedded and local presets. |
| `dekide eval --policy <P> --dataset <D>` | Compute Brier, ECE, risk-coverage, conformal quantiles, and optional `--perturb` flip rates. |
| `dekide mcp` | Run the stdio JSON-RPC 2.0 MCP server. See [docs/mcp.md](docs/mcp.md). |
| `dekide hook <KIND>` | Run `agent-route`, `skill-suggest`, or `diff-risk-gate` in `shadow` or `active` mode. See [hooks/README.md](hooks/README.md). |
| `dekide doctor [--live]` | Inspect providers, key resolution, and optional live connectivity. |
| `dekide provider [add\|list\|remove]` | Manage named endpoints. The bare command lists providers. |
| `dekide providers` | List registered providers, primitives, modalities, privacy notes, and key status. |

## Providers and Configuration

| Provider | Default model | Primitives | Modalities |
| --- | --- | --- | --- |
| `gemini` | `gemini-decision-1` | `noul`, `choice`, `score` | Text, JSON as text, image, audio, video, PDF |
| `typesafe` | `jev-latest` | `noul`, `choice`, `score`, `box` | Text, JSON state, inline PNG/JPEG |
| `llama_cpp` | `local` | `noul`, `choice`, `score` | Text, JSON, images |
| `openai_compat` | `gpt-4o-mini` | `noul`, `choice`, `score` | Text, JSON, images |
| `gemini-flash-lite` | `gemini-2.5-flash-lite` | `noul`, `choice`, `score` | Text, JSON, images |

Google may use Gemini free-tier requests to improve its products. Use a paid-tier key (`dekide config set paid-tier true` or `DEKIDE_PAID_TIER=1`) or a private provider for private repositories. TypeSafe accepts `--long-context` for extended input. When TypeSafe returns a box with null confidence, `deKide` normalizes confidence to `0.0` and keeps the original null in `raw`.

Settings follow a fixed precedence ladder from highest to lowest:

1. Explicit CLI flags or function options.
2. Process environment variables (`DEKIDE_*`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `TYPESAFE_API_KEY`).
3. Project-local `./dekide.env` (non-secret settings only).
4. Persistent user settings in `<key_dir>/config.json` (managed with `dekide setup` and `dekide config`).
5. Built-in defaults (`provider=auto`, `timeout-ms=15000`, `paid-tier=false`, `allow-private=false`, `hook-mode=shadow`, `hook-timeout-ms=2500`).

Copy `dekide.env.example` to `dekide.env` for project-local overrides, or run `dekide config set <key> <value>` for user-wide defaults. `dekide config set` accepts kebab-case (`paid-tier`), snake_case (`paid_tier`), and `DEKIDE_*` names. API keys are never saved in `config.json` or `dekide.env`.

Key resolution checks an explicit key first, then environment variables (`GEMINI_API_KEY`, `GOOGLE_API_KEY`, or `TYPESAFE_API_KEY`), then `<key_dir>/<provider>.key`. The key directory defaults to `$XDG_CONFIG_HOME/dekide` or `~/.config/dekide`. Run `dekide key set <provider>` to write a `0600` key file on Unix without echoing the secret. In `auto` mode, deKide checks providers with keys first, starting with Gemini and TypeSafe. If no provider has a key, it selects the local `llama_cpp` provider.

### Local models and fallback

The recommended local provider is `llama_cpp`. It talks to `llama-server` from llama.cpp. Start the server with a model from Hugging Face. Then run a local decision.

```sh
llama-server -hf <org>/<repo>:<quant> --port 9931
dekide doctor --live --provider llama_cpp
dekide preset route-skill --provider llama_cpp --input "Review the patch"
```

To serve several GGUF files from one folder, start the server in router mode with `llama-server --models-dir <dir> --port 9931`. Then set `llama-cpp-model` to the model name that the server lists.

The `llama_cpp` provider defaults to `http://127.0.0.1:9931/v1` and model `local`. Port 9931 is the current `llama-server` default. The `--port 9931` flag keeps older builds on the same port. The `127.0.0.1` address avoids a Windows delay when `localhost` resolves to `::1` first. Change the endpoint with `dekide config set llama-cpp-endpoint <url>` or `DEKIDE_LLAMA_CPP_ENDPOINT`. Change the model with `llama-cpp-model` or `DEKIDE_LLAMA_CPP_MODEL`.

The provider needs no key. If you start `llama-server --api-key <key>`, set `DEKIDE_LLAMA_CPP_API_KEY` or `LLAMA_API_KEY`, or run `dekide key set llama_cpp`. deKide then sends the key as a bearer token. `DEKIDE_LLAMA_CPP_API_KEY` takes precedence. Meta's cloud Llama API also uses `LLAMA_API_KEY`, so set the dedicated variable if you export a Meta key.

For any other OpenAI-compatible server, use the generic `openai_compat` provider. It defaults to `http://127.0.0.1:8000/v1`. Set `openai-compat-endpoint` and `openai-compat-model` for your server, for example vLLM, LM Studio or OpenRouter. For a remote endpoint, use `DEKIDE_OPENAI_COMPAT_API_KEY`, `OPENAI_API_KEY` or `dekide key set openai_compat`. Loopback endpoints need no key. A loopback endpoint never reads `OPENAI_API_KEY`, so your cloud key stays off local servers. Image support depends on the model.

To keep several endpoints, give each one a name. Replace `local-model` with the ID your server advertises.

```sh
dekide provider add studio --endpoint http://localhost:1234/v1 --model local-model --no-auth
dekide provider list
dekide config set provider gemini
dekide config set fallback-providers llama_cpp,studio
```

Use `--api-key-env VAR` to name a process variable for an authenticated provider. Keep credentials out of URLs. Use `--free-tier` for a service that needs the repository privacy guard. The default wire format is `openai-compat`. Use `--kind gemini-generative` for Gemini GenerateContent. Remove a definition with `dekide provider remove studio`, which also prunes it from saved `fallback_providers`.

Fallback is off by default. The client tries each configured name once in order. It skips missing keys and switches immediately on connection, quota or server failures. Only the last candidate uses normal HTTP retries. Policies and hooks check privacy before each provider call. The Gemini Free Tier guard also applies to Flash-Lite, even at a loopback address. A blocked request can continue to a local model. Raw decisions, routes and evaluations use the endpoints you select directly.

The response identifies `provider_used` and includes `fallback_reason` after a switch. Check `calibration` before acting on confidence. Set `"require_calibrated": true` in a policy to make it abstain on uncalibrated answers. See [calibration levels](docs/calibration.md#response-calibration).

## Empirical Calibration Summary

Live evaluation on `gemini-decision-1` Free Tier across 42 real labeled cases (`DEKIDE_LIVE=1 cargo test --test live -- --nocapture`, `--perturb` seed `42`):

| Policy pack | Cases | Tuned cutoffs (`accept` / `reject` / `abstain_below`) | Brier | ECE | Verdict acc | Abstention | Flip rate |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `test-value` | 14 | `0.75` / `0.30` / `0.70` | 0.0932 | 0.2141 | 71.4% | 28.6% | 0.0% |
| `spec-compliance` | 10 | `0.85` / `0.15` / `0.80` | 0.0052 | 0.0623 | 100.0% | 0.0% | 20.0% |
| `workflow-gate` | 12 | `0.85` / `0.15` / `0.85` | 0.0018 | 0.0363 | 100.0% | 0.0% | 0.0% |
| `visual-oracle` | 6 | `0.80` / `0.20` / `0.75` | 0.0481 | 0.1698 | 83.3% | 16.7% | 16.7% |
| **Aggregate** | **42** | Empirically calibrated | **0.0397** | **0.1208** | **88.1%** | **11.9%** | **7.1%** |

All 37 decided cases match ground truth (100.0% selective accuracy, mean latency `559.5 ms`, p50 `546 ms`, p95 `775 ms`). See [docs/calibration.md](docs/calibration.md) for mutant-injection methodology, A/B formulation data, threshold sweeps, and conformal quantiles.

## Documentation

- [Calibration and evaluation report](docs/calibration.md)
- [MCP server setup and tool reference](docs/mcp.md)
- [Opt-in native harness hooks](hooks/README.md)
- [Evaluation datasets and schema](evals/datasets/README.md)

## Rust Library

Deserialize a request into `DecisionRequest` and call `DecisionClient::decide`. Use `evaluate_policy` for policy bundles and privacy checks. Use `gate`, `companion_choice`, `weighted_score`, and `top_score_level` to build deterministic control logic around calibrated outputs.

```rust
use dekide::{Config, DecisionClient, DecisionRequest, gate};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let request: DecisionRequest = serde_json::from_str(r#"{
        "input": "Export crashes on empty CSV.",
        "questions": {"bug": {"type": "noul", "instructions": "Is this a bug report?"}}
    }"#)?;
    let response = DecisionClient::new(Config::load()?).decide(&request)?;
    println!("{}", gate(&response.answers["bug"], 0.8).action);
    Ok(())
}
```

Implement `DecisionProvider` and register it with `client.registry.register(...)` to plug in a local classifier or custom backend. The [custom provider example](examples/custom_provider.rs) runs offline.

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run --example custom_provider
```

The default test suite uses local loopback HTTP listeners and runs offline with no API keys. To run the opt-in live Free-Tier evaluation across all 42 labeled cases, set `GEMINI_API_KEY` and run:

```sh
DEKIDE_LIVE=1 cargo test --test live -- --nocapture
```

MIT licensed. See [LICENSE](LICENSE).
