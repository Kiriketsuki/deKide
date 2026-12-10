# deKide

deKide is a Rust library and CLI for calibrated decision models. Send one input and a set of typed questions. The result includes each answer, its confidence, token usage, and the model that answered. Your code controls thresholds, routing, and escalation.

## Quick start

Install from this checkout with Rust 1.88 or later.

```sh
cargo install --locked --path .
dekide providers
dekide presets
dekide doctor
```

Set `GEMINI_API_KEY` or `TYPESAFE_API_KEY` in the environment, then run a preset or your own JSON spec.

```sh
dekide preset route-skill --input "Investigate why webhook retries stop after HTTP 429."
dekide decide --spec presets/classify-item.json --input @report.txt
dekide decide --spec presets/classify-item.json --input "Classify the attached issue report." --file report.pdf --provider gemini
```

Input can also come from stdin or the spec’s `input` field (`state` is accepted). Attach a PNG or JPEG with `--image`, or a PNG, JPEG, or PDF with `--file`. Add `--raw` to include the provider response. The four built-in presets work from any directory. A file in `./presets/<name>.json` adds or overrides a preset.

## Providers

| Provider | Default model | Questions | Input |
| --- | --- | --- | --- |
| `gemini` | `gemini-decision-1` | noul, choice, score | Text, structured JSON as text, images, audio, video, PDF |
| `typesafe` | `jev-latest` | noul, choice, score, box | Text, JSON state, inline PNG/JPEG images |

Gemini free-tier requests may be used to improve Google products. Choose a suitable paid tier for private data. TypeSafe accepts `--long-context` for extended input. A TypeSafe box with unavailable confidence receives normalized confidence zero. The original null is preserved in `raw`.

## Configuration

Copy `dekide.env.example` to `dekide.env` for non-secret settings. Process environment variables take precedence. Set `DEKIDE_PROVIDER`, `DEKIDE_GEMINI_MODEL`, `DEKIDE_TYPESAFE_MODEL`, `DEKIDE_TIMEOUT_MS`, or `DEKIDE_KEY_DIR`. For a compatible endpoint or a local test server, set `DEKIDE_GEMINI_ENDPOINT` or `DEKIDE_TYPESAFE_ENDPOINT`.

The library checks an explicit key first, then the provider environment (`GEMINI_API_KEY`, then `GOOGLE_API_KEY`, or `TYPESAFE_API_KEY`), then `<key_dir>/<provider>.key`. The key directory defaults to `$XDG_CONFIG_HOME/dekide` or `~/.config/dekide`. Restrict key files to your account. In `auto` mode, the registry checks Gemini first, followed by TypeSafe and any registered providers. `dekide doctor --live` makes one decision request through the selected provider.

## Library

Deserialize a spec into `DecisionRequest` and call `DecisionClient::decide`. Use `gate` to enforce minimum confidence, `companion_choice` to apply a scope check before routing, `weighted_score` to combine noul and score answers, and `top_score_level` to find the most probable rubric level.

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

Implement `DecisionProvider` and register it with `client.registry.register(...)` to use a local classifier or another backend. The [custom provider example](examples/custom_provider.rs) runs offline.

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo run --example custom_provider
```

The test suite uses local HTTP listeners. MIT licensed. See [LICENSE](LICENSE).
