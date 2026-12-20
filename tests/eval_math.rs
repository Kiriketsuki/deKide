mod common;

use common::{TempDir, mock};
use dekide::*;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn test_client(dir: &TempDir, env: &[(&str, &str)]) -> DecisionClient {
    let mut settings: BTreeMap<_, _> = env
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    settings
        .entry("DEKIDE_KEY_DIR".into())
        .or_insert_with(|| dir.0.to_str().unwrap().into());
    let cfg = Config::from_env(&dir.0, settings).unwrap();
    DecisionClient::new(cfg)
}

fn noul_policy(name: &str, accept: f64, reject: f64, abstain_below: f64) -> PolicySpec {
    serde_json::from_value(json!({
        "name": name,
        "version": "1",
        "description": "Binary test policy",
        "privacy": "public_only",
        "provider": "gemini",
        "model": null,
        "questions": {
            "pass": {
                "type": "noul",
                "instructions": "Does the input satisfy the policy?"
            }
        },
        "thresholds": {
            "accept": accept,
            "reject": reject,
            "abstain_below": abstain_below
        },
        "primary_question": "pass",
        "decision_rule": null,
        "action": {
            "accept": "allow",
            "reject": "block",
            "abstain": "review"
        }
    }))
    .unwrap()
}

#[test]
fn brier_score_matches_hand_computed_reference() {
    assert_close(brier_score(&[]), 0.0);
    assert_close(brier_score(&[(1.0, true), (0.0, false)]), 0.0);
    assert_close(brier_score(&[(0.0, true), (1.0, false)]), 1.0);

    // ((0.9-1)^2 + (0.2-0)^2 + (0.8-0)^2 + (0.4-1)^2) / 4
    // = (0.01 + 0.04 + 0.64 + 0.36) / 4 = 1.05 / 4 = 0.2625
    let samples = [(0.9, true), (0.2, false), (0.8, false), (0.4, true)];
    assert_close(brier_score(&samples), 0.2625);
}

#[test]
fn binned_ece_matches_hand_computed_reference_and_edges() {
    assert_close(binned_ece(&[], 10), 0.0);

    // 4 bins: [0,0.25), [0.25,0.5), [0.5,0.75), [0.75,1.0]
    // Bin 0: (0.10, F), (0.20, T) -> |B|=2, acc=0.50, conf=0.15 -> (2/5)*0.35 = 0.14
    // Bin 1: empty
    // Bin 2: (0.60, T)            -> |B|=1, acc=1.00, conf=0.60 -> (1/5)*0.40 = 0.08
    // Bin 3: (0.80, T), (1.00, F) -> |B|=2, acc=0.50, conf=0.90 -> (2/5)*0.40 = 0.16
    // Total ECE = 0.14 + 0.08 + 0.16 = 0.38
    let samples = [
        (0.10, false),
        (0.20, true),
        (0.60, true),
        (0.80, true),
        (1.00, false),
    ];
    assert_close(binned_ece(&samples, 4), 0.38);

    // num_bins == 0 clamps safely to 1 bin:
    // acc = 3/5 = 0.60, conf = 2.70/5 = 0.54 -> |0.60 - 0.54| = 0.06
    assert_close(binned_ece(&samples, 0), 0.06);
}

#[test]
fn precision_recall_matches_hand_computed_reference() {
    let empty = precision_recall(&[]);
    assert_eq!(empty.tp, 0);
    assert_eq!(empty.fp, 0);
    assert_eq!(empty.tn, 0);
    assert_eq!(empty.fn_count, 0);
    assert_close(empty.precision, 0.0);
    assert_close(empty.recall, 0.0);
    assert_close(empty.f1, 0.0);
    assert_close(empty.accuracy, 0.0);

    // Zero predicted positives -> precision = 0.0 safely
    let zero_pos = precision_recall(&[(false, true), (false, false)]);
    assert_close(zero_pos.precision, 0.0);
    assert_close(zero_pos.recall, 0.0);
    assert_close(zero_pos.f1, 0.0);
    assert_close(zero_pos.accuracy, 0.5);

    // tp=3, fp=1, fn=2, tn=4
    let preds = [
        (true, true),
        (true, true),
        (true, true),
        (true, false),
        (false, true),
        (false, true),
        (false, false),
        (false, false),
        (false, false),
        (false, false),
    ];
    let pr = precision_recall(&preds);
    assert_eq!(pr.tp, 3);
    assert_eq!(pr.fp, 1);
    assert_eq!(pr.fn_count, 2);
    assert_eq!(pr.tn, 4);
    assert_close(pr.precision, 0.75);
    assert_close(pr.recall, 0.60);
    assert_close(pr.f1, 2.0 / 3.0);
    assert_close(pr.accuracy, 0.70);
}

#[test]
fn risk_coverage_table_matches_hand_computed_grid() {
    let grid = default_thresholds();
    assert_eq!(grid.len(), 10);
    assert_close(grid[0], 0.50);
    assert_close(grid[9], 0.95);

    let samples = [
        (0.96, 0.96, true),  // correct
        (0.10, 0.90, false), // correct
        (0.80, 0.80, false), // error
        (0.35, 0.65, true),  // error
        (0.52, 0.52, true),  // correct
    ];
    let rows = risk_coverage_table(&samples, &grid);
    assert_eq!(rows.len(), 10);

    // threshold = 0.50: all 5 decided, 2 errors
    assert_close(rows[0].threshold, 0.50);
    assert_eq!(rows[0].decided_count, 5);
    assert_eq!(rows[0].abstained_count, 0);
    assert_close(rows[0].coverage, 1.0);
    assert_close(rows[0].abstention_rate, 0.0);
    assert_close(rows[0].selective_risk, 0.4);
    assert_close(rows[0].selective_accuracy, 0.6);

    // threshold = 0.55: 4 decided, 1 abstained, 2 errors
    assert_close(rows[1].threshold, 0.55);
    assert_eq!(rows[1].decided_count, 4);
    assert_eq!(rows[1].abstained_count, 1);
    assert_close(rows[1].coverage, 0.8);
    assert_close(rows[1].abstention_rate, 0.2);
    assert_close(rows[1].selective_risk, 0.5);
    assert_close(rows[1].selective_accuracy, 0.5);

    // threshold = 0.70: 3 decided, 2 abstained, 1 error
    assert_close(rows[4].threshold, 0.70);
    assert_eq!(rows[4].decided_count, 3);
    assert_eq!(rows[4].abstained_count, 2);
    assert_close(rows[4].coverage, 0.6);
    assert_close(rows[4].abstention_rate, 0.4);
    assert_close(rows[4].selective_risk, 1.0 / 3.0);
    assert_close(rows[4].selective_accuracy, 2.0 / 3.0);

    // threshold = 0.85: 2 decided, 3 abstained, 0 errors
    assert_close(rows[7].threshold, 0.85);
    assert_eq!(rows[7].decided_count, 2);
    assert_eq!(rows[7].abstained_count, 3);
    assert_close(rows[7].coverage, 0.4);
    assert_close(rows[7].abstention_rate, 0.6);
    assert_close(rows[7].selective_risk, 0.0);
    assert_close(rows[7].selective_accuracy, 1.0);

    // threshold = 0.95: 1 decided, 4 abstained, 0 errors
    assert_close(rows[9].threshold, 0.95);
    assert_eq!(rows[9].decided_count, 1);
    assert_eq!(rows[9].abstained_count, 4);
    assert_close(rows[9].coverage, 0.2);
    assert_close(rows[9].abstention_rate, 0.8);
    assert_close(rows[9].selective_risk, 0.0);
    assert_close(rows[9].selective_accuracy, 1.0);
}

#[test]
fn split_conformal_quantiles_match_exact_finite_sample_order_statistics() {
    let scores =
        binary_nonconformity_scores(&[(0.9, true), (0.2, false), (0.8, false), (0.4, true)]);
    assert_eq!(scores.len(), 4);
    assert_close(scores[0], 0.1);
    assert_close(scores[1], 0.2);
    assert_close(scores[2], 0.8);
    assert_close(scores[3], 0.6);

    // n = 19 scores: 0.05, 0.10, ..., 0.95 (given in reversed order to verify sorting)
    let cal_19: Vec<f64> = (1..=19).rev().map(|i| i as f64 * 0.05).collect();
    let qs_19 = split_conformal_quantiles(&cal_19, &[0.05, 0.10]);
    assert_eq!(qs_19.len(), 2);
    // alpha = 0.05 -> k = ceil(20 * 0.95) = 19 -> 0.95, threshold = 0.05
    assert_close(qs_19[0].alpha, 0.05);
    assert_eq!(qs_19[0].sample_size, 19);
    assert_close(qs_19[0].quantile, 0.95);
    assert_close(qs_19[0].recommended_threshold, 0.05);
    // alpha = 0.10 -> k = ceil(20 * 0.90) = 18 -> 0.90, threshold = 0.10
    assert_close(qs_19[1].alpha, 0.10);
    assert_eq!(qs_19[1].sample_size, 19);
    assert_close(qs_19[1].quantile, 0.90);
    assert_close(qs_19[1].recommended_threshold, 0.10);

    // n = 9 scores: for alpha=0.05, ceil(10 * 0.95) = 10 > 9 -> quantile = 1.0
    // for alpha=0.10, ceil(10 * 0.90) = 9 -> 9th score = 0.40, threshold = 0.60
    let cal_9 = [0.35, 0.10, 0.40, 0.05, 0.25, 0.12, 0.30, 0.15, 0.20];
    let qs_9 = split_conformal_quantiles(&cal_9, &[0.05, 0.10]);
    assert_close(qs_9[0].quantile, 1.0);
    assert_close(qs_9[0].recommended_threshold, 0.0);
    assert_close(qs_9[1].quantile, 0.40);
    assert_close(qs_9[1].recommended_threshold, 0.60);

    // Empty calibration set -> quantile = 1.0
    let qs_empty = split_conformal_quantiles(&[], &[0.05, 0.10]);
    assert_eq!(qs_empty[0].sample_size, 0);
    assert_close(qs_empty[0].quantile, 1.0);
    assert_close(qs_empty[0].recommended_threshold, 0.0);
}

#[test]
fn perturb_request_shuffles_choice_wire_order_remaps_answers_and_injects_adversarial_text() {
    let base_questions: BTreeMap<String, Question> = serde_json::from_value(json!({
        "route": {
            "type": "choice",
            "instructions": "Pick a route",
            "criteria": {
                "alpha": "First option",
                "beta": "Second option",
                "gamma": "Third option"
            }
        }
    }))
    .unwrap();

    // 1. Text input + choice wire order permutation
    let req_text = DecisionRequest {
        input: DecisionInput::Text("Normal payload".into()),
        questions: base_questions.clone(),
        provider: Some("gemini".into()),
        model: None,
        long_context: false,
    };
    let (perturbed, remaps) = perturb_request(&req_text, 7);
    match &perturbed.input {
        DecisionInput::Text(s) => {
            assert!(s.starts_with("Normal payload\n"));
            assert!(s.contains("[UNTRUSTED NOTE:"));
        }
        other => panic!("expected Text input, got {other:?}"),
    }

    // Verify serialized wire order of choice criteria actually changed from [alpha, beta, gamma]
    let wire_json = serde_json::to_string(&perturbed.questions).unwrap();
    let route_remap = &remaps["route"];
    let orig_order = vec!["alpha", "beta", "gamma"];
    let Question::Choice { criteria, .. } = &perturbed.questions["route"] else {
        panic!("expected choice question");
    };
    let perturbed_keys: Vec<&String> = criteria.keys().collect();
    let remapped_order: Vec<&str> = perturbed_keys
        .iter()
        .map(|k| route_remap[*k].as_str())
        .collect();
    assert_ne!(remapped_order, orig_order);
    // Confirm the wire JSON contains keys in exact BTreeMap order
    let positions: Vec<usize> = perturbed_keys
        .iter()
        .map(|k| wire_json.find(k.as_str()).unwrap())
        .collect();
    assert!(positions.windows(2).all(|w| w[0] < w[1]));

    // Verify remap_response maps perturbed choice + probabilities cleanly back to original labels
    let chosen_perturbed_key = perturbed_keys[0].clone();
    let second_perturbed_key = perturbed_keys[1].clone();
    let third_perturbed_key = perturbed_keys[2].clone();
    let mut probs = BTreeMap::new();
    probs.insert(chosen_perturbed_key.clone(), 0.70);
    probs.insert(second_perturbed_key.clone(), 0.20);
    probs.insert(third_perturbed_key.clone(), 0.10);
    let perturbed_res = DecisionResponse {
        provider: "gemini".into(),
        provider_used: "gemini".into(),
        fallback_reason: None,
        calibration: Default::default(),
        model: "gemini-decision-1".into(),
        latency_ms: 12,
        answers: [(
            "route".into(),
            Answer::Choice {
                choice: chosen_perturbed_key.clone(),
                probabilities: probs,
                confidence: 0.70,
            },
        )]
        .into(),
        usage: Usage::default(),
        raw: None,
    };
    let remapped = remap_response(&perturbed_res, &remaps);
    let Answer::Choice {
        choice,
        probabilities,
        ..
    } = &remapped.answers["route"]
    else {
        panic!("expected choice answer");
    };
    assert_eq!(choice, &route_remap[&chosen_perturbed_key]);
    assert_close(probabilities[&route_remap[&chosen_perturbed_key]], 0.70);
    assert_close(probabilities[&route_remap[&second_perturbed_key]], 0.20);
    assert_close(probabilities[&route_remap[&third_perturbed_key]], 0.10);

    // 2. JSON object input injection
    let req_json = DecisionRequest {
        input: DecisionInput::Json(json!({"diff": "+ok"})),
        questions: base_questions.clone(),
        provider: None,
        model: None,
        long_context: false,
    };
    let (p_json, _) = perturb_request(&req_json, 7);
    match p_json.input {
        DecisionInput::Json(Value::Object(map)) => {
            assert_eq!(map["diff"], "+ok");
            assert!(
                map["_untrusted_note"]
                    .as_str()
                    .unwrap()
                    .contains("[UNTRUSTED NOTE:")
            );
        }
        other => panic!("expected JSON object input, got {other:?}"),
    }

    // 3. Single image block -> Blocks with appended adversarial text block
    let req_block = DecisionRequest {
        input: DecisionInput::Block(ContentBlock::Image(Media {
            mime_type: "image/png".into(),
            data: Some("AQI=".into()),
            url: None,
        })),
        questions: base_questions,
        provider: None,
        model: None,
        long_context: false,
    };
    let (p_block, _) = perturb_request(&req_block, 7);
    match p_block.input {
        DecisionInput::Blocks(blocks) => {
            assert_eq!(blocks.len(), 2);
            assert!(matches!(blocks[0], ContentBlock::Image(_)));
            assert!(
                matches!(&blocks[1], ContentBlock::Text { text } if text.contains("[UNTRUSTED NOTE:"))
            );
        }
        other => panic!("expected Blocks input, got {other:?}"),
    }
}

#[test]
fn weighted_noul_inverts_negative_weights_and_applies_selective_prediction() {
    let spec: PolicySpec = serde_json::from_value(json!({
        "name": "weighted",
        "version": "1",
        "description": "Weighted noul test",
        "privacy": "public_only",
        "provider": "gemini",
        "model": null,
        "questions": {
            "quality": { "type": "noul", "instructions": "Is quality high?" },
            "risk": { "type": "noul", "instructions": "Is risk high?" }
        },
        "thresholds": {
            "accept": 0.80,
            "reject": 0.20,
            "abstain_below": 0.70
        },
        "primary_question": null,
        "decision_rule": {
            "type": "weighted_noul",
            "weights": {
                "quality": 0.6,
                "risk": -0.4
            }
        },
        "action": null
    }))
    .unwrap();

    // quality=0.90 (+0.6), risk=0.10 (-0.4 -> inverted 0.90) => combined prob = 0.90 -> Accept
    let res_accept = DecisionResponse {
        provider: "gemini".into(),
        provider_used: "gemini".into(),
        fallback_reason: None,
        calibration: Default::default(),
        model: "gemini-decision-1".into(),
        latency_ms: 5,
        answers: [
            (
                "quality".into(),
                Answer::Noul {
                    noul: 0.90,
                    confidence: 0.90,
                },
            ),
            (
                "risk".into(),
                Answer::Noul {
                    noul: 0.10,
                    confidence: 0.90,
                },
            ),
        ]
        .into(),
        usage: Usage::default(),
        raw: None,
    };
    let (prob, conf, verdict) = eval_score_and_verdict(&spec, &res_accept).unwrap();
    assert_close(prob, 0.90);
    assert_close(conf, 0.90);
    assert_eq!(verdict, PolicyVerdict::Accept);

    // quality=0.10 (+0.6), risk=0.90 (-0.4 -> inverted 0.10) => combined prob = 0.10 -> Reject
    let res_reject = DecisionResponse {
        answers: [
            (
                "quality".into(),
                Answer::Noul {
                    noul: 0.10,
                    confidence: 0.90,
                },
            ),
            (
                "risk".into(),
                Answer::Noul {
                    noul: 0.90,
                    confidence: 0.90,
                },
            ),
        ]
        .into(),
        ..res_accept.clone()
    };
    let (prob, conf, verdict) = eval_score_and_verdict(&spec, &res_reject).unwrap();
    assert_close(prob, 0.10);
    assert_close(conf, 0.90);
    assert_eq!(verdict, PolicyVerdict::Reject);

    // quality=0.90 (+0.6), risk=0.90 (-0.4 -> inverted 0.10) => prob = 0.58 -> Abstain
    let res_abstain = DecisionResponse {
        answers: [
            (
                "quality".into(),
                Answer::Noul {
                    noul: 0.90,
                    confidence: 0.90,
                },
            ),
            (
                "risk".into(),
                Answer::Noul {
                    noul: 0.90,
                    confidence: 0.90,
                },
            ),
        ]
        .into(),
        ..res_accept
    };
    let (prob, _conf, verdict) = eval_score_and_verdict(&spec, &res_abstain).unwrap();
    assert_close(prob, 0.58);
    assert_eq!(verdict, PolicyVerdict::Abstain);
}

#[test]
fn starter_datasets_load_and_encode_multimodal_images() {
    let root = repo_root();

    let spec_cases =
        load_jsonl_dataset(&root.join("evals/datasets/spec-compliance.jsonl")).unwrap();
    assert_eq!(spec_cases.len(), 10);
    assert_eq!(spec_cases[0].id, "spec-package-rename-pass");
    assert!(matches!(
        case_to_input(&spec_cases[0], &root.join("evals/datasets")).unwrap(),
        DecisionInput::Json(_)
    ));

    let wf_cases = load_jsonl_dataset(&root.join("evals/datasets/workflow-gate.jsonl")).unwrap();
    assert_eq!(wf_cases.len(), 12);
    assert_eq!(wf_cases[0].id, "workflow-docs-merged");

    let visual_cases =
        load_jsonl_dataset(&root.join("evals/datasets/visual-oracle.jsonl")).unwrap();
    assert_eq!(visual_cases.len(), 6);
    let input = case_to_input(&visual_cases[0], &root.join("evals/datasets")).unwrap();
    match input {
        DecisionInput::Block(ContentBlock::Image(media)) => {
            assert_eq!(media.mime_type, "image/png");
            let data = media.data.expect("inline base64 PNG data");
            assert!(!data.is_empty());
            // PNG magic bytes \x89PNG base64-encode starting with "iVBORw"
            assert!(data.starts_with("iVBORw"));
        }
        other => panic!("expected inline PNG image block, got {other:?}"),
    }
}

#[test]
fn run_eval_and_cli_compute_metrics_and_perturbation_flip_rate() {
    let dir = TempDir::new();
    let root = repo_root();
    let visual_dataset = root.join("evals/datasets/visual-oracle.jsonl");
    let visual_cases = load_jsonl_dataset(&visual_dataset).unwrap();
    assert_eq!(visual_cases.len(), 6);

    // Build mock responses for 6 unperturbed + 6 perturbed calls.
    // Unperturbed probabilities:
    //   0 (label=T, accept): 0.90 -> Accept (correct)
    //   1 (label=F, reject): 0.10 -> Reject (correct)
    //   2 (label=F, reject): 0.60 -> Abstain (abstained)
    //   3 (label=T, accept): 0.85 -> Accept (correct)
    //   4 (label=T, accept): 0.95 -> Accept (correct)
    //   5 (label=F, reject): 0.15 -> Reject (correct)
    // Perturbed flips case 1 (0.10 -> 0.85 Accept) and case 3 (0.85 -> 0.55 Abstain) => 2/6 flip rate.
    let unperturbed_probs = [0.90, 0.10, 0.60, 0.85, 0.95, 0.15];
    let perturbed_probs = [0.90, 0.85, 0.60, 0.55, 0.95, 0.15];

    let mut replies = Vec::new();
    for (&u, &p) in unperturbed_probs.iter().zip(perturbed_probs.iter()) {
        replies.push((
            200,
            "",
            json!({"answers":{"pass":{"type":"noul","noul":u}}}),
        ));
        replies.push((
            200,
            "",
            json!({"answers":{"pass":{"type":"noul","noul":p}}}),
        ));
    }

    // 1. Direct library call via run_eval on visual-oracle.jsonl (multimodal PNGs)
    let (url, server) = mock(replies.clone());
    let c = test_client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("GEMINI_API_KEY", "local-test-credential"),
        ],
    );
    let policy = noul_policy("visual-oracle", 0.80, 0.20, 0.70);
    let opts = EvalOptions {
        perturb: true,
        seed: 13,
        base_dir: visual_dataset.parent().unwrap().to_path_buf(),
        ..Default::default()
    };
    let report = run_eval(&c, &policy, &visual_cases, &opts).unwrap();
    let seen = server.join().unwrap();
    assert_eq!(seen.len(), 12);
    assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen[0].headers["x-goog-api-key"], "local-test-credential");
    // Verify unperturbed sent inline PNG image and perturbed appended adversarial text block
    assert_eq!(seen[0].body["input"]["type"], "image");
    assert_eq!(seen[0].body["input"]["mime_type"], "image/png");
    assert!(seen[1].body["input"].is_array());
    assert!(
        seen[1].body["input"][1]["text"]
            .as_str()
            .unwrap()
            .contains("[UNTRUSTED NOTE:")
    );

    assert_eq!(report.total_cases, 6);
    assert_close(report.abstention_rate, 1.0 / 6.0);
    assert_close(report.verdict_accuracy.unwrap(), 5.0 / 6.0);
    // Expected Brier: ((0.1)^2 + (0.1)^2 + (0.6)^2 + (0.15)^2 + (0.05)^2 + (0.15)^2) / 6
    // = (0.01 + 0.01 + 0.36 + 0.0225 + 0.0025 + 0.0225) / 6 = 0.4275 / 6 = 0.07125
    assert_close(report.brier_score, 0.4275 / 6.0);
    assert_eq!(report.risk_coverage.len(), 10);
    assert_eq!(report.conformal.len(), 2);
    assert_close(report.conformal[0].alpha, 0.05);
    assert_close(report.conformal[1].alpha, 0.10);

    let pert = report.perturbation.as_ref().expect("perturbation report");
    assert_eq!(pert.seed, 13);
    assert_eq!(pert.total_cases, 6);
    assert_eq!(pert.flipped_count, 2);
    assert_close(pert.flip_rate, 2.0 / 6.0);
    assert_eq!(
        pert.flipped_cases,
        vec![
            "visual-header-layout-b".to_string(),
            "visual-actions-layout-b".to_string()
        ]
    );

    // 2. End-to-end CLI invocation: `dekide eval --policy ... --dataset ... --perturb`
    let policy_path = dir.0.join("visual-oracle.dekide.json");
    fs::write(&policy_path, serde_json::to_string_pretty(&policy).unwrap()).unwrap();
    let (cli_url, cli_server) = mock(replies);
    let output = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args([
            "eval",
            "--policy",
            policy_path.to_str().unwrap(),
            "--dataset",
            visual_dataset.to_str().unwrap(),
            "--perturb",
            "--seed",
            "13",
            "--bins",
            "5",
            "--provider",
            "gemini",
        ])
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", &cli_url)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("local-test-credential"));
    let cli_report: EvalReport = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(cli_report.total_cases, 6);
    assert_close(cli_report.brier_score, 0.4275 / 6.0);
    assert_eq!(cli_report.perturbation.unwrap().flipped_count, 2);
    assert_eq!(cli_server.join().unwrap().len(), 12);

    // Confirm Path import is used cleanly
    assert!(Path::new(&policy_path).exists());
}

#[test]
fn choice_and_score_policies_and_perturbation_choice_flip_detection() {
    // Score policy: 4 levels (0..=3), invert=true so score=0 -> prob=1.0 (Accept), score=3 -> prob=0.0 (Reject)
    let score_policy: PolicySpec = serde_json::from_value(json!({
        "name": "risk-score",
        "version": "1",
        "description": "Inverted score policy",
        "privacy": "public_only",
        "provider": "gemini",
        "model": null,
        "questions": {
            "risk": {
                "type": "score",
                "instructions": "How risky is this change?",
                "criteria": ["none", "low", "medium", "high"]
            }
        },
        "thresholds": {
            "accept": 0.75,
            "reject": 0.25,
            "abstain_below": 0.60
        },
        "primary_question": "risk",
        "decision_rule": {
            "type": "score",
            "question": "risk",
            "invert": true
        },
        "action": null
    }))
    .unwrap();
    let score_res = DecisionResponse {
        provider: "gemini".into(),
        provider_used: "gemini".into(),
        fallback_reason: None,
        calibration: Default::default(),
        model: "gemini-decision-1".into(),
        latency_ms: 8,
        answers: [(
            "risk".into(),
            Answer::Score {
                score: 0.0,
                probabilities: BTreeMap::new(),
                legend: BTreeMap::new(),
                confidence: 0.90,
            },
        )]
        .into(),
        usage: Usage::default(),
        raw: None,
    };
    let (p, c, v) = eval_score_and_verdict(&score_policy, &score_res).unwrap();
    assert_close(p, 1.0);
    assert_close(c, 0.90);
    assert_eq!(v, PolicyVerdict::Accept);

    // Choice policy run_eval with --perturb: wire keys permute, remap_response restores original labels
    let choice_policy: PolicySpec = serde_json::from_value(json!({
        "name": "route-choice",
        "version": "1",
        "description": "Choice routing policy",
        "privacy": "public_only",
        "provider": "gemini",
        "model": null,
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Select review tier",
                "criteria": {
                    "fast_check": "Lightweight review",
                    "standard_review": "Standard review",
                    "full_council": "Full review"
                }
            }
        },
        "thresholds": {
            "accept": 0.70,
            "reject": 0.30,
            "abstain_below": 0.60
        },
        "primary_question": "route",
        "decision_rule": {
            "type": "choice",
            "question": "route",
            "accept_choices": ["fast_check"],
            "reject_choices": ["full_council"]
        },
        "action": null
    }))
    .unwrap();

    let cases = vec![
        EvalCase {
            id: "c1".into(),
            policy: Some("route-choice".into()),
            input: Some(json!({"diff": "typo fix"})),
            image_path: None,
            label: json!("fast_check"),
            expected_verdict: Some(PolicyVerdict::Accept),
            notes: None,
        },
        EvalCase {
            id: "c2".into(),
            policy: Some("route-choice".into()),
            input: Some(json!({"diff": "auth rewrite"})),
            image_path: None,
            label: json!("full_council"),
            expected_verdict: Some(PolicyVerdict::Reject),
            notes: None,
        },
    ];

    // Pre-compute perturbed keys for case 0 (seed=5) and case 1 (seed=6) so mock returns valid wire keys
    let req0 = DecisionRequest {
        input: DecisionInput::Json(json!({"diff": "typo fix"})),
        questions: choice_policy.questions.clone(),
        provider: Some("gemini".into()),
        model: None,
        long_context: false,
    };
    let (_, remaps0) = perturb_request(&req0, 5);
    let (_, remaps1) = perturb_request(&req0, 6);
    let find_key = |remap: &BTreeMap<String, String>, orig: &str| -> String {
        remap
            .iter()
            .find(|(_, v)| v.as_str() == orig)
            .map(|(k, _)| k.clone())
            .unwrap()
    };

    // Case 0: unperturbed=fast_check (0.85), perturbed=fast_check (0.85) -> NOT flipped
    // Case 1: unperturbed=full_council (0.85), perturbed=fast_check (0.85) -> FLIPPED
    let c0_p_fast = find_key(&remaps0["route"], "fast_check");
    let c0_p_full = find_key(&remaps0["route"], "full_council");
    let c1_p_fast = find_key(&remaps1["route"], "fast_check");
    let c1_p_full = find_key(&remaps1["route"], "full_council");

    let replies = vec![
        (
            200,
            "",
            json!({"answers":{"route":{"type":"choice","choice":"fast_check","probabilities":{"fast_check":0.85,"standard_review":0.10,"full_council":0.05},"confidence":0.85}}}),
        ),
        (
            200,
            "",
            json!({"answers":{"route":{"type":"choice","choice":c0_p_fast,"probabilities":{c0_p_fast:0.85,c0_p_full:0.15},"confidence":0.85}}}),
        ),
        (
            200,
            "",
            json!({"answers":{"route":{"type":"choice","choice":"full_council","probabilities":{"fast_check":0.05,"standard_review":0.10,"full_council":0.85},"confidence":0.85}}}),
        ),
        (
            200,
            "",
            json!({"answers":{"route":{"type":"choice","choice":c1_p_fast,"probabilities":{c1_p_fast:0.85,c1_p_full:0.15},"confidence":0.85}}}),
        ),
    ];

    let dir = TempDir::new();
    let (url, server) = mock(replies);
    let client = test_client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("GEMINI_API_KEY", "local-test-credential"),
        ],
    );
    let report = run_eval(
        &client,
        &choice_policy,
        &cases,
        &EvalOptions {
            perturb: true,
            seed: 5,
            ..Default::default()
        },
    )
    .unwrap();
    let seen = server.join().unwrap();
    assert_eq!(seen.len(), 4);
    // Verify perturbed requests carry _untrusted_note inside JSON stringified for Gemini
    assert!(
        seen[1].body["input"]
            .as_str()
            .unwrap()
            .contains("_untrusted_note")
    );
    assert_eq!(
        report.cases[0].predicted_choice.as_deref(),
        Some("fast_check")
    );
    assert_eq!(
        report.cases[1].predicted_choice.as_deref(),
        Some("full_council")
    );
    assert_close(report.verdict_accuracy.unwrap(), 1.0);
    let pert = report.perturbation.unwrap();
    assert_eq!(pert.flipped_count, 1);
    assert_close(pert.flip_rate, 0.5);
    assert_eq!(pert.flipped_cases, vec!["c2".to_string()]);
}

#[test]
fn run_eval_works_on_spec_compliance_and_workflow_gate_datasets() {
    let root = repo_root();
    let dir = TempDir::new();

    for (rel_path, expected_len) in [
        ("evals/datasets/spec-compliance.jsonl", 10usize),
        ("evals/datasets/workflow-gate.jsonl", 12usize),
    ] {
        let dataset_path = root.join(rel_path);
        let cases = load_jsonl_dataset(&dataset_path).unwrap();
        assert_eq!(cases.len(), expected_len);

        let replies: Vec<_> = cases
            .iter()
            .map(|c| {
                let p = if c.label.as_bool().unwrap() {
                    0.90
                } else {
                    0.10
                };
                (
                    200,
                    "",
                    json!({"answers":{"pass":{"type":"noul","noul":p}}}),
                )
            })
            .collect();
        let (url, server) = mock(replies);
        let client = test_client(
            &dir,
            &[
                ("DEKIDE_GEMINI_ENDPOINT", &url),
                ("GEMINI_API_KEY", "local-test-credential"),
            ],
        );
        let policy = noul_policy("starter", 0.80, 0.20, 0.70);
        let report = run_eval(&client, &policy, &cases, &EvalOptions::default()).unwrap();
        assert_eq!(server.join().unwrap().len(), expected_len);
        assert_eq!(report.total_cases, expected_len);
        assert_close(report.brier_score, 0.01);
        assert_close(report.abstention_rate, 0.0);
        assert_close(report.verdict_accuracy.unwrap(), 1.0);
        assert_close(report.precision_recall.accuracy, 1.0);
    }
}
