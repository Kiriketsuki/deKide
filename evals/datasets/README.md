# Evaluation datasets

Each UTF-8 JSONL file contains one object per line. Use `input` or the image bytes as decision input. Keep the label, expected verdict, notes, and other metadata on the evaluator side.

| Field | Meaning |
| --- | --- |
| `id` | Stable, unique case identifier. |
| `policy` | Policy bundle name. |
| `input` | Text or a structured JSON value. Required for text cases. |
| `image_path` | Repo-relative PNG path. Provides the input for visual cases. |
| `label` | Boolean ground truth for a binary question or a string for a choice class. All four starter datasets use booleans. |
| `expected_verdict` | Expected policy action. The allowed values are `accept`, `reject`, and `abstain`. Every starter case carries an adjudicated `accept` or `reject` outcome. |
| `notes` | Brief rationale for the label. |
| `source` | Optional provenance. Spec cases record the public commit URL and path. Test-value cases record the target function, mutant diff, and kill result. |

- [Test value](test-value.jsonl) asks whether a proposed Rust unit test adds real regression coverage. Seven controlled mutants across six `deKide` modules each supply one mutant-killing test and one non-killing test.
- [Spec compliance](spec-compliance.jsonl) asks whether the diff meets every listed acceptance criterion. Each public excerpt pairs with a counterfactual that misses one criterion. The excerpts omit unrelated hunks and commit metadata. Keep pairs from the same source commit together when splitting calibration and test sets.
- [Workflow gate](workflow-gate.jsonl) asks whether to take the candidate action given the thread or pull request evidence. The thread tails and review summaries use synthetic examples with generic project details.
- [Visual oracle](visual-oracle.jsonl) asks whether the shown layout is usable. Three pairs of 800 x 480 browser captures cover header clipping, overlapping buttons, and unreadable error text. Each pair shows the same content with one layout or styling change.

Run `cargo test --test policy_privacy datasets_have_parseable_records_balanced_labels_and_valid_png_fixtures` from the repository root to verify the dataset and fixture contracts.
