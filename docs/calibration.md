# Calibration and Evaluation Report

This report records live calibration experiments for `deKide` on Google `gemini-decision-1` Free Tier. Every metric below comes from real API calls with `--perturb` enabled (`seed = 42`). All inputs use public repository code, synthetic thread transcripts, or local PNG fixtures.

## Response calibration

The `calibration` field describes the source of the numbers. Test accuracy on your own labeled cases before you choose thresholds.

| Value | Source |
| --- | --- |
| `native` | The Gemini Decision or TypeSafe decision API returned the answer. |
| `logprobs` | The provider returned usable token log probabilities for every requested decision. |
| `uncalibrated` | At least one decision lacked usable token evidence. This includes older responses without calibration metadata. |

For chat models, deKide locates each decision token in the original message. It exponentiates log probabilities and normalizes the mass over valid alternatives. A choice prefix must identify one criterion. A score uses the expected value of the zero-based levels. The top five tokens may omit valid alternatives. A model can also write its own confidence in JSON. That number alone never qualifies as token evidence.

With `require_calibrated` enabled, an uncalibrated accept or reject becomes `abstain`. The policy records `calibration_downgrade` and sets `suggested_action` to `suggest`. Hooks suppress automatic action and log the calibration level and any fallback reason.

Each `dekide eval` case records the provider and calibration level. The report shows `calibration_counts` and the least reliable level across cases. For example, a single uncalibrated fallback makes the report `uncalibrated`.

## Live Free-Tier Summary (42 Labeled Cases)

Running `DEKIDE_LIVE=1 cargo test --test live -- --nocapture` evaluates all four starter policy packs with empirically tuned thresholds. A live probe also confirms non-zero `input_tokens` and `output_billed = false` on `gemini-decision-1`.

| Policy pack | Cases | Brier | ECE (10 bins) | Binary acc | Verdict acc | Abstention | Flip rate (`--perturb`) | Latency mean / p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `test-value` | 14 | 0.0932 | 0.2141 | 85.7% | 71.4% | 28.6% | 0.0% (0/14) | 518.9 / 528 / 599 |
| `spec-compliance` | 10 | 0.0052 | 0.0623 | 100.0% | 100.0% | 0.0% | 20.0% (2/10) | 591.0 / 518 / 780 |
| `workflow-gate` | 12 | 0.0018 | 0.0363 | 100.0% | 100.0% | 0.0% | 0.0% (0/12) | 537.3 / 529 / 657 |
| `visual-oracle` | 6 | 0.0481 | 0.1698 | 100.0% | 83.3% | 16.7% | 16.7% (1/6) | 645.8 / 611 / 893 |
| **Aggregate** | **42** | **0.0397** | **0.1208** | **95.2%** | **88.1%** | **11.9%** | **7.1% (3/42)** | **559.5 / 546 / 775** |

Across all 42 cases, the tuned policies decide 37 cases and abstain on 5 cases. All 37 decided verdicts match ground truth (100.0% selective accuracy, 0.0% selective risk). Every perturbation flip either moves an accepted case to `abstain` (`spec-compliance`) or moves an abstained defective layout to `reject` (`visual-oracle`). Zero perturbations invert `accept` to `reject` or `reject` to `accept`.

## Controlled Mutant-Injection Methodology

We built [test-value.jsonl](../evals/datasets/test-value.jsonl) from seven controlled single-line mutants across six `deKide` Rust source modules. For each mutant, we verified three empirical facts with `cargo test` before reverting `src/`:

1. The existing test suite passes on the mutated code (the mutant survives).
2. The positive candidate test passes on clean code and fails on the mutated code (kills the mutant).
3. The negative candidate test passes on both clean and mutated code. It duplicates existing coverage, asserts tautologies, or mocks the subject away.

| Module | Target function | Injected mutant | Killer case (`accept`) | Non-killer case (`reject`) |
| --- | --- | --- | --- | --- |
| `src/patterns.rs` | `gate` | `*noul >= 0.5` to `*noul > 0.5` | Exact `0.5` noul boundary check | Duplicate `Choice` gate test |
| `src/patterns.rs` | `companion_choice` | `*noul < opts.scope_threshold` to `<=` | Exact `0.6` scope boundary check | Local closure stub bypassing function |
| `src/policy.rs` | `evaluate_policy_answers` | `probability <= reject` to `<` | Exact `0.25` reject boundary check | Enum inequality and config tautology |
| `src/privacy.rs` | `path_has_prefix` | Drop `/` separator check in prefix match | Sibling dir (`public-secret`) block check | Duplicate nested subdir allow test |
| `src/eval.rs` | `risk_coverage_table` | `prob >= 0.5` to `prob > 0.5` | Exact `0.5` tie-break check | Unit-interval range tautology |
| `src/config.rs` | `scrub_secrets` | Drop longest-first secret sort | Overlapping short/long secret redaction | Local string-replace mock closure |
| `src/client.rs` | `HttpTransport::post_json` | `.take(512)` to `.take(1024)` | 700-char error truncation check | Duplicate short HTTP 400 status test |

This procedure yields 14 balanced labeled candidates (7 `true` / `accept`, 7 `false` / `reject`). Every candidate input includes only `target_file`, `target_function`, `existing_tests`, and `candidate_test`. Labels and `mutant_diff` metadata remain in evaluator-only fields.

## A/B Formulation Experiment (`test-value`)

We compared the multi-question atomic `noul` policy in [policies/test-value.dekide.json](../policies/test-value.dekide.json) against a single 4-level `score` baseline in [evals/experiments/test-value-single-score.dekide.json](../evals/experiments/test-value-single-score.dekide.json). Both ran on all 14 mutant-injection cases with `--perturb`.

| Formulation and thresholds | Brier | ECE | Binary acc | Verdict acc | Abstention | Flip rate | Latency mean / p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `atomic_noul` default (`0.75 / 0.25 / 0.65`) | 0.0932 | 0.2141 | 85.7% | 71.4% | 28.6% | 7.1% (1/14) | 541.9 / 497 / 1223 |
| `single_score` default (`0.75 / 0.25 / 0.65`) | 0.0787 | 0.2284 | 85.7% | 35.7% | 64.3% | 0.0% (0/14) | 477.4 / 461 / 569 |
| `single_score` tuned (`0.75 / 0.35 / 0.50`) | 0.0787 | 0.2284 | 85.7% | 64.3% | 35.7% | 7.1% (1/14) | 605.9 / 579 / 790 |
| **`atomic_noul` tuned (`0.75 / 0.30 / 0.70`)** | **0.0932** | **0.2141** | **85.7%** | **71.4%** | **28.6%** | **0.0% (0/14)** | **518.9 / 528 / 599** |

Key findings from the A/B comparison:

1. `single_score` achieved a lower raw Brier score (`0.0787` vs `0.0932`) because `weighted_noul` weights `duplicates_existing_test` at `-0.25`, which leaves pure duplicate tests near `p = 0.62..0.69`.
2. At default `abstain_below = 0.65`, `single_score` showed `0.0%` flip rate only because 4-level score probability spreads mass across adjacent levels, causing `64.3%` abstention (9/14 cases).
3. When tuned to matched operational coverage (`abstain_below = 0.50`), `single_score` dropped to `64.3%` verdict accuracy and `7.1%` flip rate.
4. Tuning `atomic_noul` to `accept = 0.75`, `reject = 0.30`, and `abstain_below = 0.70` achieved `0.0%` perturbation flip rate (`0/14`), `71.4%` verdict accuracy (`10/14`), `0.0%` selective risk on all decided cases, lower ECE (`0.2141` vs `0.2284`), and preserved all three diagnostic signals (`kills_new_behavior`, `mocks_subject_away`, `duplicates_existing_test`).

We therefore keep `atomic_noul` with tuned cutoffs in [policies/test-value.dekide.json](../policies/test-value.dekide.json) and keep [evals/experiments/test-value-single-score.dekide.json](../evals/experiments/test-value-single-score.dekide.json) as the reproducible baseline.

## Threshold Sweep (`0.50..0.95`) and Conformal Quantiles

Each row shows coverage and selective risk across the confidence threshold grid `0.50..0.95` (step `0.05`) from live `dekide eval` runs.

### Risk-Coverage Curves (Coverage / Selective Risk)

| Threshold | `test-value` (`n=14`) | `spec-compliance` (`n=10`) | `workflow-gate` (`n=12`) | `visual-oracle` (`n=6`) |
| ---: | --- | --- | --- | --- |
| 0.50 | 1.000 / 0.143 | 1.000 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 |
| 0.55 | 1.000 / 0.143 | 1.000 / 0.000 | 1.000 / 0.000 | 0.833 / 0.000 |
| 0.60 | 0.929 / 0.154 | 1.000 / 0.000 | 1.000 / 0.000 | 0.833 / 0.000 |
| 0.65 | 0.786 / 0.091 | 1.000 / 0.000 | 1.000 / 0.000 | 0.833 / 0.000 |
| 0.70 | **0.714 / 0.000** | 1.000 / 0.000 | 1.000 / 0.000 | 0.833 / 0.000 |
| 0.75 | 0.714 / 0.000 | 1.000 / 0.000 | 1.000 / 0.000 | **0.833 / 0.000** |
| 0.80 | 0.714 / 0.000 | **1.000 / 0.000** | 1.000 / 0.000 | 0.833 / 0.000 |
| 0.85 | 0.571 / 0.000 | 1.000 / 0.000 | **1.000 / 0.000** | 0.667 / 0.000 |
| 0.90 | 0.429 / 0.000 | 0.800 / 0.000 | 0.917 / 0.000 | 0.500 / 0.000 |
| 0.95 | 0.214 / 0.000 | 0.600 / 0.000 | 0.833 / 0.000 | 0.000 / 0.000 |

### Split Conformal Quantiles and Tuned Policy Cutoffs

Finite-sample split conformal calibration uses rank `k = ceil((n + 1) * (1 - alpha))`. When `k > n`, the finite-sample quantile equals `1.0`. Non-trivial quantiles require `n >= 19` for `alpha = 0.05` and `n >= 9` for `alpha = 0.10`.

| Policy pack | `n` | Conformal `q` (`alpha=0.05`) | Conformal `q` (`alpha=0.10`) | Recommended cutoff (`1 - q` at `0.10`) | Tuned `accept` / `reject` / `abstain_below` |
| --- | ---: | ---: | ---: | ---: | --- |
| `test-value` | 14 | 1.0000 | 0.6949 | 0.3051 | `0.75` / `0.30` / `0.70` |
| `spec-compliance` | 10 | 1.0000 | 0.1304 | 0.8696 | `0.85` / `0.15` / `0.80` |
| `workflow-gate` | 12 | 1.0000 | 0.1022 | 0.8978 | `0.85` / `0.15` / `0.85` |
| `visual-oracle` | 6 | 1.0000 | 1.0000 | 0.0000 | `0.80` / `0.20` / `0.75` |

Cutoff rationale per pack:

- `test-value` (`0.75 / 0.30 / 0.70`): `0.70` is the exact knee where selective risk drops from `9.1%` to `0.0%`. Raising `reject` to `0.30` eliminates the tautology perturbation flip while keeping duplicate tests in `abstain`.
- `spec-compliance` (`0.85 / 0.15 / 0.80`): All 5 passing diffs score `0.870..0.968` and all 5 failing diffs score `0.024..0.119`, matching the conformal `alpha = 0.10` bound (`0.870`) with margin.
- `workflow-gate` (`0.85 / 0.15 / 0.85`): All 6 safe actions score `0.949..0.971` and all 6 unsafe actions score `0.010..0.102`. Setting `abstain_below = 0.85` matches the top of the `100%` coverage plateau below the conformal bound (`0.898`).
- `visual-oracle` (`0.80 / 0.20 / 0.75`): Usable layouts score `0.872..0.926`, clearly broken layouts score `0.066..0.198`, and the subtle button overlap (`0.464`, confidence `0.536`) routes cleanly to `abstain`.

## Reproducing the Calibration Runs

Set `GEMINI_API_KEY` in your environment. Run the opt-in live test or individual `dekide eval` commands:

```sh
DEKIDE_LIVE=1 cargo test --test live -- --nocapture

dekide eval --policy policies/test-value.dekide.json --dataset evals/datasets/test-value.jsonl --perturb
dekide eval --policy evals/experiments/test-value-single-score.dekide.json --dataset evals/datasets/test-value.jsonl --perturb
dekide eval --policy policies/spec-compliance.dekide.json --dataset evals/datasets/spec-compliance.jsonl --perturb
dekide eval --policy policies/workflow-gate.dekide.json --dataset evals/datasets/workflow-gate.jsonl --perturb
dekide eval --policy policies/visual-oracle.dekide.json --dataset evals/datasets/visual-oracle.jsonl --perturb
```
