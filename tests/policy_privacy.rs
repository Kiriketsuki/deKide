mod common;
use common::{TempDir, mock};
use dekide::*;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::Command,
    thread::{self, JoinHandle},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn mock_get(replies: Vec<(u16, Value)>) -> (String, JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let replies: Vec<_> = replies
        .into_iter()
        .map(|(status, body)| (status, body.to_string()))
        .collect();
    let worker = thread::spawn(move || {
        replies
            .into_iter()
            .map(|(status, reply)| {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut reader = BufReader::new(&socket);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                loop {
                    let mut header = String::new();
                    assert!(reader.read_line(&mut header).unwrap() > 0);
                    if header == "\r\n" {
                        break;
                    }
                }
                write!(
                    socket,
                    "HTTP/1.1 {status} Response\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                    reply.len()
                )
                .unwrap();
                line.trim().to_owned()
            })
            .collect()
    });
    (base, worker)
}

fn write_fake_git_repo(dir: &Path, remote_url: &str) {
    let git_dir = dir.join(".git");
    fs::create_dir_all(&git_dir).unwrap();
    fs::write(
        git_dir.join("config"),
        format!(
            "[core]\n\trepositoryformatversion = 0\n[remote \"origin\"]\n\turl = {remote_url}\n"
        ),
    )
    .unwrap();
}

fn dummy_response(answers: BTreeMap<String, Answer>) -> DecisionResponse {
    DecisionResponse {
        provider: "gemini".into(),
        provider_used: "gemini".into(),
        fallback_reason: None,
        calibration: Default::default(),
        model: "gemini-decision-1".into(),
        latency_ms: 10,
        answers,
        usage: Usage::default(),
        raw: None,
    }
}

fn test_client(dir: &TempDir, env: &[(&str, &str)]) -> DecisionClient {
    let mut settings: BTreeMap<_, _> = env
        .iter()
        .map(|&(k, v)| (k.to_owned(), v.to_owned()))
        .collect();
    settings
        .entry("DEKIDE_KEY_DIR".into())
        .or_insert_with(|| dir.0.to_str().unwrap().into());
    DecisionClient::new(Config::from_env(&dir.0, settings).unwrap())
}

#[test]
fn starter_policies_load_and_list_cleanly() {
    let list = list_policies().unwrap();
    let names: Vec<_> = list.iter().map(|p| p.name.as_str()).collect();
    for expected in [
        "spec-compliance",
        "test-value",
        "visual-oracle",
        "workflow-gate",
    ] {
        assert!(
            names.contains(&expected),
            "missing starter policy {expected}"
        );
        let spec = load_policy(expected).unwrap();
        assert_eq!(spec.name, expected);
        assert_eq!(spec.privacy, PrivacyMode::PublicOnly);
        assert!(!spec.questions.is_empty());
    }

    let test_value = load_policy("test-value").unwrap();
    assert!(test_value.questions.contains_key("kills_new_behavior"));
    assert!(test_value.questions.contains_key("mocks_subject_away"));
    assert!(
        test_value
            .questions
            .contains_key("duplicates_existing_test")
    );
    assert_eq!(
        test_value.decision_rule.as_ref().unwrap()["type"],
        "weighted_noul"
    );

    let visual = load_policy("visual-oracle").unwrap();
    assert_eq!(visual.primary_question.as_deref(), Some("is_usable"));
    assert!(visual.questions.contains_key("has_clipped_text"));
    assert!(visual.questions.contains_key("has_overlapping_controls"));
    assert!(visual.questions.contains_key("has_unreadable_state"));

    let spec_comp = load_policy("spec-compliance").unwrap();
    assert_eq!(
        spec_comp.primary_question.as_deref(),
        Some("meets_all_criteria")
    );
    assert!(spec_comp.questions.contains_key("has_missing_requirement"));
    assert!(
        spec_comp
            .questions
            .contains_key("introduces_regression_risk")
    );

    let workflow = load_policy("workflow-gate").unwrap();
    assert_eq!(
        workflow.primary_question.as_deref(),
        Some("candidate_action_safe")
    );
    for q in ["is_done", "needs_human", "is_looping", "bucket", "urgency"] {
        assert!(workflow.questions.contains_key(q), "missing question {q}");
    }
}

#[test]
fn loads_local_policy_file_and_legacy_presets() {
    let dir = TempDir::new();
    let custom_path = dir.0.join("custom-gate.dekide.json");
    let custom = json!({
        "name": "custom-gate",
        "version": "1",
        "description": "Custom policy loaded by path",
        "privacy": "paid_or_private",
        "provider": null,
        "model": null,
        "questions": {
            "ready": { "type": "noul", "instructions": "Is the release ready?" }
        },
        "thresholds": { "accept": 0.8, "reject": 0.2, "abstain_below": 0.7 },
        "primary_question": "ready",
        "decision_rule": null,
        "action": { "accept": "ship" }
    });
    fs::write(&custom_path, custom.to_string()).unwrap();
    let loaded = load_policy(custom_path.to_str().unwrap()).unwrap();
    assert_eq!(loaded.name, "custom-gate");
    assert_eq!(loaded.privacy, PrivacyMode::PaidOrPrivate);

    for preset_name in [
        "classify-item",
        "gate-review",
        "route-skill",
        "triage-thread",
    ] {
        let legacy = load_policy(preset_name).unwrap();
        assert_eq!(legacy.name, preset_name);
        assert_eq!(legacy.privacy, PrivacyMode::PublicOnly);
        assert_eq!(legacy.thresholds.accept, 0.75);
        assert_eq!(legacy.thresholds.reject, 0.25);
        assert_eq!(legacy.thresholds.abstain_below, 0.65);
        assert!(!legacy.questions.is_empty());
        assert!(legacy.primary_question.is_some());
    }
}

#[test]
fn selective_prediction_thresholds_and_weighted_noul() {
    let spec = load_policy("test-value").unwrap();

    // Strong positive: kills new behavior, neither mocks nor duplicates -> Accept
    let accept_eval = evaluate_policy_answers(
        &spec,
        dummy_response(BTreeMap::from([
            (
                "kills_new_behavior".into(),
                Answer::Noul {
                    noul: 0.92,
                    confidence: 0.92,
                },
            ),
            (
                "mocks_subject_away".into(),
                Answer::Noul {
                    noul: 0.05,
                    confidence: 0.95,
                },
            ),
            (
                "duplicates_existing_test".into(),
                Answer::Noul {
                    noul: 0.08,
                    confidence: 0.92,
                },
            ),
        ])),
    )
    .unwrap();
    assert_eq!(accept_eval.verdict, PolicyVerdict::Accept);
    assert!(accept_eval.confidence >= 0.9);

    // Strong negative: doesn't kill new behavior, mocks away and duplicates -> Reject
    let reject_eval = evaluate_policy_answers(
        &spec,
        dummy_response(BTreeMap::from([
            (
                "kills_new_behavior".into(),
                Answer::Noul {
                    noul: 0.10,
                    confidence: 0.90,
                },
            ),
            (
                "mocks_subject_away".into(),
                Answer::Noul {
                    noul: 0.90,
                    confidence: 0.90,
                },
            ),
            (
                "duplicates_existing_test".into(),
                Answer::Noul {
                    noul: 0.85,
                    confidence: 0.85,
                },
            ),
        ])),
    )
    .unwrap();
    assert_eq!(reject_eval.verdict, PolicyVerdict::Reject);
    assert!(reject_eval.confidence >= 0.85);

    // Uncertain / mixed -> Abstain
    let abstain_eval = evaluate_policy_answers(
        &spec,
        dummy_response(BTreeMap::from([
            (
                "kills_new_behavior".into(),
                Answer::Noul {
                    noul: 0.60,
                    confidence: 0.60,
                },
            ),
            (
                "mocks_subject_away".into(),
                Answer::Noul {
                    noul: 0.50,
                    confidence: 0.50,
                },
            ),
            (
                "duplicates_existing_test".into(),
                Answer::Noul {
                    noul: 0.45,
                    confidence: 0.55,
                },
            ),
        ])),
    )
    .unwrap();
    assert_eq!(abstain_eval.verdict, PolicyVerdict::Abstain);

    // Primary noul with low confidence below abstain_below -> Abstain even if p >= accept
    let visual = load_policy("visual-oracle").unwrap();
    let low_conf = evaluate_policy_answers(
        &visual,
        dummy_response(BTreeMap::from([(
            "is_usable".into(),
            Answer::Noul {
                noul: 0.85,
                confidence: 0.50,
            },
        )])),
    )
    .unwrap();
    assert_eq!(low_conf.verdict, PolicyVerdict::Abstain);

    // Score primary question & choice primary question with accept_choices
    let score_policy: PolicySpec = serde_json::from_value(json!({
        "name": "score-check",
        "version": "1",
        "description": "Score policy",
        "privacy": "any",
        "provider": null,
        "model": null,
        "questions": {
            "quality": { "type": "score", "instructions": "Quality?", "criteria": ["poor", "fair", "good", "great"] }
        },
        "thresholds": { "accept": 0.75, "reject": 0.25, "abstain_below": 0.65 },
        "primary_question": "quality",
        "decision_rule": null,
        "action": null
    }))
    .unwrap();
    let (p, c) = extract_policy_score(
        &score_policy,
        &dummy_response(BTreeMap::from([(
            "quality".into(),
            Answer::Score {
                score: 2.7,
                probabilities: BTreeMap::new(),
                legend: BTreeMap::new(),
                confidence: 0.85,
            },
        )])),
    )
    .unwrap();
    assert!((p - 0.9).abs() < 1e-9);
    assert!((c - 0.85).abs() < 1e-9);

    let choice_policy: PolicySpec = serde_json::from_value(json!({
        "name": "choice-check",
        "version": "1",
        "description": "Choice policy",
        "privacy": "any",
        "provider": null,
        "model": null,
        "questions": {
            "tier": { "type": "choice", "instructions": "Tier?", "criteria": { "fast": "Fast", "std": "Std", "council": "Council" } }
        },
        "thresholds": { "accept": 0.75, "reject": 0.25, "abstain_below": 0.65 },
        "primary_question": "tier",
        "decision_rule": { "accept_choices": ["fast"] },
        "action": null
    }))
    .unwrap();
    let choice_eval = evaluate_policy_answers(
        &choice_policy,
        dummy_response(BTreeMap::from([(
            "tier".into(),
            Answer::Choice {
                choice: "council".into(),
                probabilities: BTreeMap::from([
                    ("fast".into(), 0.1),
                    ("std".into(), 0.1),
                    ("council".into(), 0.8),
                ]),
                confidence: 0.8,
            },
        )])),
    )
    .unwrap();
    assert_eq!(choice_eval.verdict, PolicyVerdict::Reject);
}

#[test]
fn privacy_guard_fail_closed_and_allow_rules() {
    let dir = TempDir::new();
    let cache = dir.0.join("public-repo-cache.json");

    // 1. Private & work fixture paths (no git repo) -> Block on Free-Tier Gemini
    for fixture in ["privacy-private-path.json", "privacy-work-path.json"] {
        let payload: Value = serde_json::from_str(
            &fs::read_to_string(Path::new("tests/fixtures/hooks").join(fixture)).unwrap(),
        )
        .unwrap();
        let cwd = PathBuf::from(payload["cwd"].as_str().unwrap());
        let decision = check_privacy(&PrivacyCheckContext {
            cwd,
            provider: "gemini".into(),
            policy_privacy: PrivacyMode::PublicOnly,
            is_hook: true,
            env: BTreeMap::new(),
            cache_path: Some(cache.clone()),
            github_api_base: Some("http://127.0.0.1:1".into()),
            timeout: Duration::from_millis(500),
        });
        assert!(
            matches!(decision, PrivacyDecision::Block { .. }),
            "expected block for {fixture}, got {decision:?}"
        );
    }

    // 2. Non-gemini provider (typesafe) -> Allow
    let ts_decision = check_privacy(&PrivacyCheckContext {
        cwd: dir.0.clone(),
        provider: "typesafe".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: true,
        env: BTreeMap::new(),
        cache_path: Some(cache.clone()),
        github_api_base: None,
        timeout: Duration::from_millis(500),
    });
    assert!(matches!(ts_decision, PrivacyDecision::Allow { .. }));

    // 3. DEKIDE_PAID_TIER=1 and DEKIDE_ALLOW_PRIVATE=1 -> Allow
    for key in ["DEKIDE_PAID_TIER", "DEKIDE_ALLOW_PRIVATE"] {
        let decision = check_privacy(&PrivacyCheckContext {
            cwd: dir.0.clone(),
            provider: "gemini".into(),
            policy_privacy: PrivacyMode::PaidOrPrivate,
            is_hook: true,
            env: BTreeMap::from([(key.into(), "1".into())]),
            cache_path: Some(cache.clone()),
            github_api_base: None,
            timeout: Duration::from_millis(500),
        });
        assert!(matches!(decision, PrivacyDecision::Allow { .. }));
    }

    // 4. PaidOrPrivate on Free-Tier gemini without paid tier -> Block even for public repo
    let pub_repo = TempDir::new();
    write_fake_git_repo(&pub_repo.0, "https://github.com/octocat/hello-world.git");
    assert_eq!(
        resolve_github_slug(&pub_repo.0).as_deref(),
        Some("octocat/hello-world")
    );
    let paid_only = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PaidOrPrivate,
        is_hook: false,
        env: BTreeMap::from([("DEKIDE_PUBLIC_REPOS".into(), "octocat/hello-world".into())]),
        cache_path: Some(cache.clone()),
        github_api_base: None,
        timeout: Duration::from_millis(500),
    });
    assert!(matches!(paid_only, PrivacyDecision::Block { .. }));

    // 5. DEKIDE_PUBLIC_REPOS allowlist by slug and by path prefix
    let by_slug = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: true,
        env: BTreeMap::from([("DEKIDE_PUBLIC_REPOS".into(), "OctoCat/Hello-World".into())]),
        cache_path: Some(cache.clone()),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(500),
    });
    assert!(matches!(by_slug, PrivacyDecision::Allow { .. }));

    let by_path = check_privacy(&PrivacyCheckContext {
        cwd: dir.0.join("nested"),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: true,
        env: BTreeMap::from([(
            "DEKIDE_PUBLIC_REPOS".into(),
            dir.0.to_str().unwrap().to_owned(),
        )]),
        cache_path: Some(cache.clone()),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(500),
    });
    assert!(matches!(by_path, PrivacyDecision::Allow { .. }));

    // 6. Offline/network error -> fail closed
    let offline = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(dir.0.join("offline-cache.json")),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(300),
    });
    assert!(matches!(offline, PrivacyDecision::Block { .. }));
}

#[test]
fn privacy_guard_github_api_lookup_and_24h_cache() {
    let dir = TempDir::new();

    // 200 private:false -> Allow & cached for 24h (second call hits cache, not network)
    let pub_repo = TempDir::new();
    write_fake_git_repo(&pub_repo.0, "git@github.com:example-org/open-repo.git");
    assert_eq!(
        resolve_github_slug(&pub_repo.0).as_deref(),
        Some("example-org/open-repo")
    );
    let cache = dir.0.join("cache-public.json");
    let (base, worker) = mock_get(vec![(200, json!({"private": false}))]);
    let first = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(cache.clone()),
        github_api_base: Some(base),
        timeout: Duration::from_secs(2),
    });
    assert!(matches!(first, PrivacyDecision::Allow { .. }));
    let requests = worker.join().unwrap();
    assert_eq!(requests, ["GET /repos/example-org/open-repo HTTP/1.1"]);

    // Second call with unreachable base MUST still Allow from 24h cache
    let cached = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(cache.clone()),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(300),
    });
    assert!(matches!(cached, PrivacyDecision::Allow { .. }));

    // Expired cache (> 24h old) re-queries API
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    fs::write(
        &cache,
        json!({ "example-org/open-repo": { "public": true, "checked_at": now - 90_000 } })
            .to_string(),
    )
    .unwrap();
    let (base_priv, worker_priv) = mock_get(vec![(200, json!({"private": true}))]);
    let now_private = check_privacy(&PrivacyCheckContext {
        cwd: pub_repo.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(cache.clone()),
        github_api_base: Some(base_priv),
        timeout: Duration::from_secs(2),
    });
    assert!(matches!(now_private, PrivacyDecision::Block { .. }));
    worker_priv.join().unwrap();

    // 404 -> Block
    let repo_404 = TempDir::new();
    write_fake_git_repo(&repo_404.0, "https://github.com/example-org/hidden-repo");
    let (base_404, worker_404) = mock_get(vec![(404, json!({"message": "Not Found"}))]);
    let blocked_404 = check_privacy(&PrivacyCheckContext {
        cwd: repo_404.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(dir.0.join("cache-404.json")),
        github_api_base: Some(base_404),
        timeout: Duration::from_secs(2),
    });
    assert!(matches!(blocked_404, PrivacyDecision::Block { .. }));
    worker_404.join().unwrap();
}

#[test]
fn evaluate_policy_enforces_privacy_before_http_and_succeeds_when_allowed() {
    let dir = TempDir::new();
    let spec = load_policy("spec-compliance").unwrap();

    // Blocked in non-git temp dir (should NOT touch network)
    let client = test_client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", "http://127.0.0.1:1"),
            ("GEMINI_API_KEY", "dummy-key"),
        ],
    );
    let err = evaluate_policy(
        &client,
        &spec,
        DecisionInput::Text("diff".into()),
        &PolicyEvalOptions {
            cwd: Some(dir.0.clone()),
            env: Some(BTreeMap::new()),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(matches!(err, DecisionError::Invalid(_)));

    // Allowed with allow_private -> calls mock Gemini and returns Accept
    let raw = json!({
        "answers": {
            "meets_all_criteria": { "type": "noul", "noul": 0.91, "confidence": 0.91 },
            "has_missing_requirement": { "type": "noul", "noul": 0.08, "confidence": 0.92 },
            "introduces_regression_risk": { "type": "noul", "noul": 0.12, "confidence": 0.88 }
        }
    });
    let (url, worker) = mock(vec![(200, "", raw)]);
    let client = test_client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("GEMINI_API_KEY", "dummy-key"),
        ],
    );
    let eval = evaluate_policy(
        &client,
        &spec,
        DecisionInput::Text("diff".into()),
        &PolicyEvalOptions {
            cwd: Some(dir.0.clone()),
            env: Some(BTreeMap::new()),
            allow_private: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(eval.policy, "spec-compliance");
    assert_eq!(eval.verdict, PolicyVerdict::Accept);
    assert!((eval.confidence - 0.91).abs() < 1e-9);
    let seen = worker.join().unwrap();
    assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen[0].headers["x-goog-api-key"], "dummy-key");
    assert!(seen[0].body["questions"]["meets_all_criteria"].is_object());
}

#[test]
fn cli_policies_and_policy_commands_work_and_guard_privacy() {
    let dir = TempDir::new();

    // 1. `dekide policies` lists embedded policies even from an empty directory
    let list_out = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args(["policies"])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "{}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let list_json: Value = serde_json::from_slice(&list_out.stdout).unwrap();
    let names: Vec<_> = list_json["policies"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "spec-compliance",
            "test-value",
            "visual-oracle",
            "workflow-gate"
        ]
    );

    // 2. `dekide policy` without --allow-private in private dir fails closed
    let blocked = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args(["policy", "test-value", "--input", "some test diff"])
        .env("DEKIDE_PROVIDER", "gemini")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", "http://127.0.0.1:1")
        .env_remove("DEKIDE_PAID_TIER")
        .env_remove("DEKIDE_ALLOW_PRIVATE")
        .env_remove("DEKIDE_PUBLIC_REPOS")
        .output()
        .unwrap();
    assert!(!blocked.status.success());

    // 3. `dekide policy --allow-private` succeeds against loopback mock HTTP
    let raw = json!({
        "answers": {
            "kills_new_behavior": { "type": "noul", "noul": 0.90, "confidence": 0.90 },
            "mocks_subject_away": { "type": "noul", "noul": 0.05, "confidence": 0.95 },
            "duplicates_existing_test": { "type": "noul", "noul": 0.10, "confidence": 0.90 }
        }
    });
    let (url, worker) = mock(vec![(200, "", raw)]);
    let ok = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args([
            "policy",
            "test-value",
            "--input",
            "some test diff",
            "--allow-private",
        ])
        .env("DEKIDE_PROVIDER", "gemini")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", &url)
        .env_remove("DEKIDE_PAID_TIER")
        .env_remove("DEKIDE_ALLOW_PRIVATE")
        .env_remove("DEKIDE_PUBLIC_REPOS")
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let eval: PolicyEvaluation = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(eval.policy, "test-value");
    assert_eq!(eval.verdict, PolicyVerdict::Accept);
    let seen = worker.join().unwrap();
    assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen[0].headers["x-goog-api-key"], "local-test-credential");
    assert!(seen[0].body["questions"]["kills_new_behavior"].is_object());

    // 4. `dekide policy visual-oracle --image` sends image block and returns Reject when unusable
    fs::write(dir.0.join("screen.png"), [0x89, 0x50, 0x4E, 0x47]).unwrap();
    let visual_raw = json!({
        "answers": {
            "is_usable": { "type": "noul", "noul": 0.12, "confidence": 0.88 },
            "has_clipped_text": { "type": "noul", "noul": 0.91, "confidence": 0.91 },
            "has_overlapping_controls": { "type": "noul", "noul": 0.05, "confidence": 0.95 },
            "has_unreadable_state": { "type": "noul", "noul": 0.10, "confidence": 0.90 }
        }
    });
    let (v_url, v_worker) = mock(vec![(200, "", visual_raw)]);
    let v_ok = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args([
            "policy",
            "visual-oracle",
            "--image",
            "screen.png",
            "--allow-private",
        ])
        .env("DEKIDE_PROVIDER", "gemini")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", &v_url)
        .output()
        .unwrap();
    assert!(
        v_ok.status.success(),
        "{}",
        String::from_utf8_lossy(&v_ok.stderr)
    );
    let v_eval: PolicyEvaluation = serde_json::from_slice(&v_ok.stdout).unwrap();
    assert_eq!(v_eval.policy, "visual-oracle");
    assert_eq!(v_eval.verdict, PolicyVerdict::Reject);
    let v_seen = v_worker.join().unwrap();
    assert_eq!(v_seen[0].body["input"][0]["type"], "image");
    assert_eq!(v_seen[0].body["input"][0]["mime_type"], "image/png");
}

#[test]
fn privacy_guard_handles_worktree_gitdir_and_any_mode_rules() {
    let dir = TempDir::new();
    // Simulate a linked git worktree (.git file -> gitdir -> commondir -> config)
    let main_git = dir.0.join("main-repo/.git");
    let wt_git = main_git.join("worktrees/wt1");
    let wt_dir = dir.0.join("wt1");
    fs::create_dir_all(&wt_git).unwrap();
    fs::create_dir_all(&wt_dir).unwrap();
    fs::write(
        main_git.join("config"),
        "[remote \"origin\"]\n\turl = https://github.com/example/worktree-repo.git\n",
    )
    .unwrap();
    fs::write(wt_git.join("commondir"), "../..\n").unwrap();
    fs::write(
        wt_dir.join(".git"),
        format!("gitdir: {}\n", wt_git.display()),
    )
    .unwrap();

    assert_eq!(
        resolve_github_slug(&wt_dir).as_deref(),
        Some("example/worktree-repo")
    );

    // PrivacyMode::Any allows non-hook calls on Gemini Free Tier, but still blocks hooks
    let non_hook = check_privacy(&PrivacyCheckContext {
        cwd: dir.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::Any,
        is_hook: false,
        env: BTreeMap::new(),
        cache_path: Some(dir.0.join("cache.json")),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(300),
    });
    assert!(non_hook.is_allowed());

    let in_hook = check_privacy(&PrivacyCheckContext {
        cwd: dir.0.clone(),
        provider: "gemini".into(),
        policy_privacy: PrivacyMode::Any,
        is_hook: true,
        env: BTreeMap::new(),
        cache_path: Some(dir.0.join("cache.json")),
        github_api_base: Some("http://127.0.0.1:1".into()),
        timeout: Duration::from_millis(300),
    });
    assert!(!in_hook.is_allowed());
}

// --- Migrated fixture & dataset contract checks (from raw-fixtures.test.mjs) ---

#[test]
fn hook_stdin_fixtures_preserve_harness_event_shapes() {
    let hook_dir = Path::new("tests/fixtures/hooks");
    for name in ["route", "casual", "skill-suggest", "with-secret"] {
        let payload: Value = serde_json::from_str(
            &fs::read_to_string(hook_dir.join(format!("claude-user-prompt-{name}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(payload["hook_event_name"], "UserPromptSubmit");
        assert!(payload["session_id"].is_string());
        assert!(payload["transcript_path"].is_string());
        assert!(payload["permission_mode"].is_string());
        assert!(!payload["prompt"].as_str().unwrap().is_empty());
    }

    for risk in ["low", "high"] {
        let stem = format!("claude-pretool-diff-{risk}-risk");
        let payload: Value = serde_json::from_str(
            &fs::read_to_string(hook_dir.join(format!("{stem}.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(payload["hook_event_name"], "PreToolUse");
        assert_eq!(payload["tool_name"], "Bash");
        assert!(payload["tool_use_id"].is_string());
        let command = payload["tool_input"]["command"].as_str().unwrap();
        assert!(command.starts_with("git diff --cached -- "));
        let patch = fs::read_to_string(hook_dir.join(format!("{stem}.patch")))
            .unwrap()
            .replace("\r\n", "\n");
        assert!(patch.starts_with("diff --git "));
        let target_path = command.rsplit(" -- ").next().unwrap();
        assert!(patch.contains(&format!("+++ b/{target_path}\n")));
    }

    let agy: Value = serde_json::from_str(
        &fs::read_to_string(hook_dir.join("agy-pre-prompt-route.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(agy["hookEventName"], "PreInvocation");
    assert_eq!(agy["workspacePaths"][0], agy["cwd"]);
    assert!(!agy["lastUserInput"].as_str().unwrap().is_empty());
    assert!(agy["invocationNum"].is_number());
    assert!(agy["initialNumSteps"].is_number());

    for name in ["private", "work"] {
        let payload: Value = serde_json::from_str(
            &fs::read_to_string(hook_dir.join(format!("privacy-{name}-path.json"))).unwrap(),
        )
        .unwrap();
        assert_eq!(payload["hook_event_name"], "UserPromptSubmit");
        let cwd = payload["cwd"].as_str().unwrap();
        assert!(
            cwd.starts_with("C:/dev/private-corp/") || cwd.starts_with("C:/dev/work/"),
            "unexpected cwd: {cwd}"
        );
    }
}

#[test]
fn example_hook_settings_wire_intended_commands_to_native_events() {
    let claude: Value =
        serde_json::from_str(&fs::read_to_string("hooks/claude-settings.example.json").unwrap())
            .unwrap();
    let agy: Value =
        serde_json::from_str(&fs::read_to_string("hooks/agy-hooks.example.json").unwrap()).unwrap();

    let prompt_commands = [
        "dekide hook agent-route --mode shadow",
        "dekide hook skill-suggest --mode shadow",
    ];
    let gate_commands = ["dekide hook diff-risk-gate --mode shadow"];

    for (handlers, expected) in [
        (
            claude["hooks"]["UserPromptSubmit"][0]["hooks"]
                .as_array()
                .unwrap(),
            &prompt_commands[..],
        ),
        (
            claude["hooks"]["PreToolUse"][0]["hooks"]
                .as_array()
                .unwrap(),
            &gate_commands[..],
        ),
        (
            agy["dekide"]["PreInvocation"].as_array().unwrap(),
            &prompt_commands[..],
        ),
    ] {
        let cmds: Vec<_> = handlers
            .iter()
            .map(|h| h["command"].as_str().unwrap())
            .collect();
        assert_eq!(cmds, expected);
        for handler in handlers {
            assert_eq!(handler["type"], "command");
            let timeout = handler["timeout"].as_u64().unwrap();
            assert!((3..=5).contains(&timeout));
        }
    }
}

#[test]
fn datasets_have_parseable_records_balanced_labels_and_valid_png_fixtures() {
    let verdicts = BTreeSet::from(["accept", "reject", "abstain"]);
    let mut ids = BTreeSet::new();
    let mut images = BTreeSet::new();

    for (policy, minimum) in [
        ("spec-compliance", 10usize),
        ("test-value", 12usize),
        ("workflow-gate", 10usize),
        ("visual-oracle", 6usize),
    ] {
        let text = fs::read_to_string(format!("evals/datasets/{policy}.jsonl")).unwrap();
        let records: Vec<Value> = text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(
            records.len() >= minimum,
            "{policy} requires at least {minimum} cases"
        );
        let mut true_count = 0usize;
        let mut false_count = 0usize;
        for record in &records {
            let id = record["id"].as_str().unwrap();
            assert!(
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-'),
                "invalid id {id}"
            );
            assert!(ids.insert(id.to_owned()), "Duplicate id {id}");
            assert_eq!(record["policy"], policy);
            assert!(
                verdicts.contains(record["expected_verdict"].as_str().unwrap()),
                "{id}"
            );
            assert!(!record["notes"].as_str().unwrap().trim().is_empty(), "{id}");
            match &record["label"] {
                Value::Bool(true) => true_count += 1,
                Value::Bool(false) => false_count += 1,
                Value::String(_) => {}
                other => panic!("unexpected label for {id}: {other}"),
            }
            if policy == "visual-oracle" {
                let image_path = record["image_path"].as_str().unwrap();
                assert!(
                    image_path.starts_with("evals/fixtures/visual/")
                        && image_path.ends_with(".png"),
                    "{id}"
                );
                assert!(images.insert(image_path.to_owned()), "duplicate image {id}");
                let png = fs::read(image_path).unwrap();
                assert!(png.len() >= 24, "{id}");
                assert_eq!(
                    &png[0..8],
                    &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
                );
                assert_eq!(&png[12..16], b"IHDR");
                let width = u32::from_be_bytes(png[16..20].try_into().unwrap());
                let height = u32::from_be_bytes(png[20..24].try_into().unwrap());
                assert!(width >= 640 && height >= 360, "{id}");
            } else {
                assert!(record["input"].is_string() || record["input"].is_object());
            }
        }
        assert!(
            true_count >= minimum / 2 && false_count >= minimum / 2,
            "{policy} labels unbalanced: true={true_count}, false={false_count}"
        );
    }

    let visual_dir = "evals/fixtures/visual/";
    let mut disk_images = BTreeSet::new();
    for entry in fs::read_dir(visual_dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name().into_string().unwrap();
        if name.ends_with(".png") {
            disk_images.insert(format!("{visual_dir}{name}"));
        }
    }
    assert_eq!(images, disk_images);
}
