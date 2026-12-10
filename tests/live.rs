use dekide::*;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn live_gemini_free_tier_calibration_eval_across_starter_packs() {
    if std::env::var("DEKIDE_LIVE").as_deref() != Ok("1") {
        return;
    }

    let root = repo_root();
    let client = DecisionClient::new(Config::load().expect("load dekide config"));

    // Verify Free-Tier Gemini usage metadata (non-zero input tokens, output_billed == false).
    let probe_req = DecisionRequest {
        input: DecisionInput::Text("The export button crashes on an empty CSV.".into()),
        questions: [(
            "is_bug".into(),
            Question::Noul {
                instructions: "Does this report a software defect?".into(),
                criteria: None,
            },
        )]
        .into(),
        provider: Some("gemini".into()),
        model: None,
        long_context: false,
    };
    let probe_res = client.decide(&probe_req).expect("live gemini probe");
    assert_eq!(probe_res.provider, "gemini");
    assert_eq!(probe_res.model, "gemini-decision-1");
    assert!(
        probe_res.usage.input_tokens > 0,
        "expected non-zero input_tokens, got {}",
        probe_res.usage.input_tokens
    );
    assert!(
        !probe_res.usage.output_billed,
        "expected output_billed == false for gemini-decision-1"
    );

    let packs = [
        ("test-value", "evals/datasets/test-value.jsonl"),
        ("spec-compliance", "evals/datasets/spec-compliance.jsonl"),
        ("workflow-gate", "evals/datasets/workflow-gate.jsonl"),
        ("visual-oracle", "evals/datasets/visual-oracle.jsonl"),
    ];

    let mut all_binary_samples: Vec<(f64, bool)> = Vec::new();
    let mut all_latencies: Vec<u64> = Vec::new();
    let mut total_cases = 0usize;
    let mut total_abstained = 0usize;
    let mut total_flipped = 0usize;
    let mut total_verdict_checked = 0usize;
    let mut total_verdict_correct = 0usize;

    println!("\n=== Live gemini-decision-1 Free-Tier Eval (tuned policies, --perturb) ===");
    for (policy_name, dataset_rel) in packs {
        let policy_path = root.join(format!("policies/{policy_name}.dekide.json"));
        let dataset_path = root.join(dataset_rel);
        let spec = load_policy(policy_path.to_str().unwrap()).expect("load starter policy");
        let cases = load_jsonl_dataset(&dataset_path).expect("load dataset");
        assert!(!cases.is_empty(), "empty dataset {dataset_rel}");

        let opts = EvalOptions {
            perturb: true,
            seed: 42,
            base_dir: dataset_path.parent().unwrap().to_path_buf(),
            provider: Some("gemini".into()),
            ..Default::default()
        };
        let report = run_eval(&client, &spec, &cases, &opts).expect("run live eval");
        assert_eq!(report.total_cases, cases.len());
        assert_eq!(report.cases.len(), cases.len());
        assert!(report.brier_score.is_finite() && (0.0..=1.0).contains(&report.brier_score));
        assert!(report.ece.is_finite() && (0.0..=1.0).contains(&report.ece));
        assert!(
            report.abstention_rate.is_finite() && (0.0..=1.0).contains(&report.abstention_rate)
        );
        let pert = report
            .perturbation
            .as_ref()
            .expect("perturbation report enabled");
        assert_eq!(pert.total_cases, cases.len());
        assert!(pert.flip_rate.is_finite() && (0.0..=1.0).contains(&pert.flip_rate));

        println!(
            "{:<16} n={:<2} brier={:.4} ece={:.4} acc={:.1}% verdict_acc={:.1}% abstain={:.1}% flip={:.1}% ({}/{}) latency(mean/p50/p95)={:.1}/{}/{}ms",
            policy_name,
            report.total_cases,
            report.brier_score,
            report.ece,
            report.precision_recall.accuracy * 100.0,
            report.verdict_accuracy.unwrap_or(0.0) * 100.0,
            report.abstention_rate * 100.0,
            pert.flip_rate * 100.0,
            pert.flipped_count,
            pert.total_cases,
            report.latency_ms.mean,
            report.latency_ms.p50,
            report.latency_ms.p95,
        );

        total_cases += report.total_cases;
        total_flipped += pert.flipped_count;
        for case in &report.cases {
            if let Some(actual) = case.label.as_bool() {
                all_binary_samples.push((case.probability, actual));
            }
            all_latencies.push(case.latency_ms);
            if case.verdict == PolicyVerdict::Abstain {
                total_abstained += 1;
            }
            if let Some(ok) = case.verdict_correct {
                total_verdict_checked += 1;
                if ok {
                    total_verdict_correct += 1;
                }
            }
        }
    }

    assert!(
        total_cases >= 20,
        "expected >= 20 real labeled cases, got {total_cases}"
    );
    let agg_brier = brier_score(&all_binary_samples);
    let agg_ece = binned_ece(&all_binary_samples, 10);
    let agg_abstention = total_abstained as f64 / total_cases as f64;
    let agg_flip_rate = total_flipped as f64 / total_cases as f64;
    let agg_verdict_acc = total_verdict_correct as f64 / total_verdict_checked.max(1) as f64;
    let agg_binary_acc = all_binary_samples
        .iter()
        .filter(|&&(p, y)| (p >= 0.5) == y)
        .count() as f64
        / all_binary_samples.len() as f64;

    all_latencies.sort_unstable();
    let mean_lat =
        all_latencies.iter().map(|&v| v as f64).sum::<f64>() / all_latencies.len() as f64;
    let p50_lat =
        all_latencies[((0.50 * all_latencies.len() as f64).ceil() as usize).saturating_sub(1)];
    let p95_lat =
        all_latencies[((0.95 * all_latencies.len() as f64).ceil() as usize).saturating_sub(1)];

    println!(
        "{:<16} n={:<2} brier={:.4} ece={:.4} acc={:.1}% verdict_acc={:.1}% abstain={:.1}% flip={:.1}% ({}/{}) latency(mean/p50/p95)={:.1}/{}/{}ms",
        "AGGREGATE",
        total_cases,
        agg_brier,
        agg_ece,
        agg_binary_acc * 100.0,
        agg_verdict_acc * 100.0,
        agg_abstention * 100.0,
        agg_flip_rate * 100.0,
        total_flipped,
        total_cases,
        mean_lat,
        p50_lat,
        p95_lat,
    );

    assert!(agg_brier < 0.25, "aggregate Brier too high: {agg_brier}");
    assert!(
        agg_binary_acc >= 0.75,
        "aggregate binary accuracy too low: {agg_binary_acc}"
    );
}
