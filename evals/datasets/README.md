# Evaluation datasets

Each UTF-8 JSONL file contains one object per line. Use `input` or the image bytes as decision input. Keep the label, expected verdict, notes, and other metadata on the evaluator side.

| Field | Meaning |
| --- | --- |
| `id` | Stable, unique case identifier. |
| `policy` | Policy bundle name. |
| `input` | Text or a structured JSON value. Required for text cases. |
| `image_path` | Repo-relative PNG path. Provides the input for visual cases. |
| `label` | Boolean ground truth for a binary question or a string for a choice class. All three starter datasets use booleans. |
| `expected_verdict` | Expected policy action. The allowed values are `accept`, `reject`, and `abstain`. The starter cases are adjudicated and have accept or reject outcomes. |
| `notes` | Brief rationale for the label. |
| `source` | Optional provenance. Spec cases give the public commit URL, file path, and excerpt variant. |

- [Spec compliance](spec-compliance.jsonl) asks whether the diff meets every listed acceptance criterion. Each public excerpt is paired with a counterfactual that misses one criterion. The excerpts omit unrelated hunks and commit metadata. Keep pairs from the same source commit together when splitting calibration and test sets.
- [Workflow gate](workflow-gate.jsonl) asks whether to take the candidate action given the thread or pull request evidence. The thread tails and review summaries are constructed examples with generic project details.
- [Visual oracle](visual-oracle.jsonl) asks whether the shown layout is usable. Three pairs of 800 × 480 browser captures cover header clipping, overlapping buttons, and unreadable error text. Each pair shows the same content with one layout or styling change.

Run `node --test tests/fixtures/raw-fixtures.test.mjs` from the repository root to check the fixture and dataset contracts.
