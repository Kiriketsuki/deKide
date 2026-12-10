mod common;
use common::{TempDir, mock};
use serde_json::{Value, json};
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Output, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

fn fixture_path(name: &str) -> PathBuf {
    Path::new("tests/fixtures/hooks").join(name)
}

fn read_fixture(name: &str) -> String {
    fs::read_to_string(fixture_path(name)).unwrap()
}

fn run_hook_bin(dir: &TempDir, args: &[&str], stdin_payload: &str, env: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dekide"));
    cmd.current_dir(&dir.0)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env("DEKIDE_PROVIDER", "gemini")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env_remove("DEKIDE_GEMINI_MODEL")
        .env_remove("DEKIDE_PAID_TIER")
        .env_remove("DEKIDE_ALLOW_PRIVATE")
        .env_remove("DEKIDE_PUBLIC_REPOS")
        .env_remove("DEKIDE_HOOK_LOG")
        .env_remove("TYPESAFE_API_KEY")
        .env_remove("GOOGLE_API_KEY");
    for &(k, v) in env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().unwrap();
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_payload.as_bytes()).unwrap();
    }
    child.wait_with_output().unwrap()
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    let text = fs::read_to_string(path).unwrap_or_else(|e| {
        panic!("expected shadow log at {}: {e}", path.display());
    });
    text.lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str::<Value>(line)
                .unwrap_or_else(|e| panic!("invalid JSONL line '{line}': {e}"))
        })
        .collect()
}

fn route_answers(needs_specialist: f64, route: &str, route_conf: f64) -> Value {
    json!({
        "answers": {
            "needs_specialist": { "type": "noul", "noul": needs_specialist, "confidence": needs_specialist.max(1.0 - needs_specialist) },
            "route": { "type": "choice", "choice": route, "confidence": route_conf },
            "complexity": { "type": "score", "score": 1.5, "confidence": 0.85 }
        }
    })
}

fn skill_suggest_answers(needs_skill: f64, category: &str, conf: f64) -> Value {
    json!({
        "answers": {
            "needs_skill": { "type": "noul", "noul": needs_skill, "confidence": needs_skill.max(1.0 - needs_skill) },
            "skill_category": { "type": "choice", "choice": category, "confidence": conf }
        }
    })
}

fn diff_gate_answers(needs_deep_review: f64, risk_score: f64, tier: &str) -> Value {
    json!({
        "answers": {
            "needs_deep_review": { "type": "noul", "noul": needs_deep_review, "confidence": needs_deep_review.max(1.0 - needs_deep_review) },
            "has_scope_creep": { "type": "noul", "noul": 0.05, "confidence": 0.95 },
            "risk_level": { "type": "score", "score": risk_score, "confidence": 0.9 },
            "review_tier": { "type": "choice", "choice": tier, "confidence": 0.9 }
        }
    })
}

/// Seed a disposable git repository from a unified patch file, commit the pre-patch file,
/// and stage the patch with `git apply --index`.
fn seed_repo_with_staged_patch(patch_name: &str) -> TempDir {
    let repo = TempDir::new();
    let patch_raw = read_fixture(patch_name).replace("\r\n", "\n");
    let mut rel_path: Option<String> = None;
    let mut pre_lines: Vec<String> = Vec::new();
    let mut in_hunk = false;
    for line in patch_raw.lines() {
        if let Some(p) = line.strip_prefix("+++ b/") {
            rel_path = Some(p.trim().to_owned());
        } else if line.starts_with("@@ ") {
            in_hunk = true;
        } else if in_hunk {
            if let Some(rest) = line.strip_prefix(' ') {
                pre_lines.push(rest.to_owned());
            } else if let Some(rest) = line.strip_prefix('-') {
                pre_lines.push(rest.to_owned());
            }
        }
    }
    let rel_path = rel_path.expect("patch must specify +++ b/<path>");
    let target = repo.0.join(&rel_path);
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut pre_content = pre_lines.join("\n");
    pre_content.push('\n');
    fs::write(&target, pre_content).unwrap();

    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&repo.0)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "git {:?} failed: {}",
            args,
            String::from_utf8_lossy(&out.stderr)
        );
    };
    git(&["init"]);
    git(&["config", "user.name", "Test User"]);
    git(&["config", "user.email", "test@example.com"]);
    git(&["config", "core.autocrlf", "false"]);
    git(&["config", "commit.gpgsign", "false"]);
    git(&["add", "."]);
    git(&["commit", "-m", "seed"]);

    let mut apply = Command::new("git")
        .current_dir(&repo.0)
        .args(["apply", "--index", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    apply
        .stdin
        .take()
        .unwrap()
        .write_all(patch_raw.as_bytes())
        .unwrap();
    let apply_out = apply.wait_with_output().unwrap();
    assert!(
        apply_out.status.success(),
        "git apply --index failed: {}",
        String::from_utf8_lossy(&apply_out.stderr)
    );
    repo
}

#[test]
fn privacy_fixtures_block_silently_with_zero_http_calls_and_log_blocked() {
    let dir = TempDir::new();
    let log_path = dir.0.join("privacy.jsonl");
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/decide", listener.local_addr().unwrap());

    for fixture in ["privacy-private-path.json", "privacy-work-path.json"] {
        let payload = read_fixture(fixture);
        let out = run_hook_bin(
            &dir,
            &[
                "hook",
                "agent-route",
                "--mode",
                "shadow",
                "--log",
                log_path.to_str().unwrap(),
            ],
            &payload,
            &[("DEKIDE_GEMINI_ENDPOINT", &endpoint)],
        );
        assert!(out.status.success(), "fixture {fixture} must fail open");
        assert!(out.stdout.is_empty(), "shadow/blocked stdout must be empty");
        assert!(out.stderr.is_empty(), "shadow/blocked stderr must be empty");
    }

    match listener.accept() {
        Err(e) if e.kind() == ErrorKind::WouldBlock => {}
        other => panic!("expected zero provider HTTP connections, got {other:?}"),
    }

    let entries = read_jsonl(&log_path);
    assert_eq!(entries.len(), 2);
    for entry in &entries {
        assert_eq!(entry["hook"], "agent-route");
        assert_eq!(entry["event"], "UserPromptSubmit");
        assert_eq!(entry["mode"], "shadow");
        assert_eq!(entry["status"], "privacy_blocked");
        assert_eq!(entry["privacy"]["decision"], "block");
        assert_eq!(entry["provider"], "gemini");
        assert!(entry["timestamp_ms"].as_u64().is_some());
        assert!(entry["latency_ms"].as_u64().is_some());
    }
}

#[test]
fn prompt_fixtures_replay_through_mock_provider_and_log_silently_in_shadow_mode() {
    let dir = TempDir::new();
    let log_path = dir.0.join("prompts.jsonl");
    let (url, worker) = mock(vec![
        (200, "", route_answers(0.95, "diagnose", 0.91)),
        (200, "", route_answers(0.08, "other", 0.45)),
        (200, "", skill_suggest_answers(0.92, "writing", 0.93)),
        (200, "", route_answers(0.94, "diagnose", 0.89)),
    ]);

    let cases = [
        (
            "claude-user-prompt-route.json",
            "agent-route",
            "UserPromptSubmit",
            "act",
        ),
        (
            "claude-user-prompt-casual.json",
            "agent-route",
            "UserPromptSubmit",
            "abstain",
        ),
        (
            "claude-user-prompt-skill-suggest.json",
            "skill-suggest",
            "UserPromptSubmit",
            "act",
        ),
        (
            "agy-pre-prompt-route.json",
            "agent-route",
            "PreInvocation",
            "act",
        ),
    ];

    for (fixture, hook_name, expected_event, expected_verdict) in cases {
        let payload = read_fixture(fixture);
        let out = run_hook_bin(
            &dir,
            &[
                "hook",
                hook_name,
                "--mode",
                "shadow",
                "--log",
                log_path.to_str().unwrap(),
            ],
            &payload,
            &[
                ("DEKIDE_GEMINI_ENDPOINT", &url),
                ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
            ],
        );
        assert!(out.status.success(), "fixture {fixture} must exit 0");
        assert!(out.stdout.is_empty(), "shadow mode must emit empty stdout");
        assert!(out.stderr.is_empty(), "shadow mode must emit empty stderr");

        let entries = read_jsonl(&log_path);
        let last = entries.last().unwrap();
        assert_eq!(last["hook"], hook_name);
        assert_eq!(last["event"], expected_event);
        assert_eq!(last["mode"], "shadow");
        assert_eq!(last["status"], "ok");
        assert_eq!(last["privacy"]["decision"], "allow");
        assert_eq!(last["provider"], "gemini");
        assert_eq!(last["verdict"], expected_verdict);
        assert!(last["decision"].is_object());
    }

    let requests = worker.join().unwrap();
    assert_eq!(requests.len(), 4);
    assert_eq!(requests[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(
        requests[0].headers["x-goog-api-key"],
        "local-test-credential"
    );
    assert!(
        requests[0].body["input"]
            .as_str()
            .unwrap()
            .contains("project path contains spaces")
    );
    assert!(
        requests[3].body["input"]
            .as_str()
            .unwrap()
            .contains("provider registry tests")
    );
}

#[test]
fn secret_fixture_scrubs_credentials_in_shadow_jsonl_log() {
    let dir = TempDir::new();
    let log_path = dir.0.join("secret.jsonl");
    let (url, worker) = mock(vec![(200, "", route_answers(0.93, "diagnose", 0.90))]);
    let payload = read_fixture("claude-user-prompt-with-secret.json");

    let out = run_hook_bin(
        &dir,
        &[
            "hook",
            "agent-route",
            "--mode",
            "shadow",
            "--log",
            log_path.to_str().unwrap(),
        ],
        &payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
    assert!(out.stderr.is_empty());
    worker.join().unwrap();

    let raw_log = fs::read_to_string(&log_path).unwrap();
    assert!(
        !raw_log.contains("AIzaSyFakeTestTokenForScrubbingOnly00000"),
        "Gemini-style fake token leaked into shadow log: {raw_log}"
    );
    assert!(
        !raw_log.contains("sk-FakeTestTokenForScrubbingOnly00000"),
        "Bearer/sk fake token leaked into shadow log: {raw_log}"
    );
    assert!(
        !raw_log.contains("local-test-credential"),
        "API key leaked into shadow log: {raw_log}"
    );

    let entries = read_jsonl(&log_path);
    assert_eq!(entries.len(), 1);
    let preview = entries[0]["input_preview"].as_str().unwrap();
    assert!(
        preview.contains("[REDACTED]"),
        "expected [REDACTED] in input_preview: {preview}"
    );
    assert_eq!(preview.matches("[REDACTED]").count(), 2);
}

#[test]
fn diff_risk_gate_replays_staged_patches_and_reaches_mock_provider() {
    let dir = TempDir::new();
    let log_path = dir.0.join("diff-gate.jsonl");

    let low_repo = seed_repo_with_staged_patch("claude-pretool-diff-low-risk.patch");
    let high_repo = seed_repo_with_staged_patch("claude-pretool-diff-high-risk.patch");

    let (url, worker) = mock(vec![
        (200, "", diff_gate_answers(0.05, 0.0, "fast_check")),
        (200, "", diff_gate_answers(0.95, 3.0, "full_council")),
    ]);

    let mut low_payload: Value =
        serde_json::from_str(&read_fixture("claude-pretool-diff-low-risk.json")).unwrap();
    low_payload["cwd"] = json!(low_repo.0.to_str().unwrap());

    let mut high_payload: Value =
        serde_json::from_str(&read_fixture("claude-pretool-diff-high-risk.json")).unwrap();
    high_payload["cwd"] = json!(high_repo.0.to_str().unwrap());

    let allowlist = format!("{},{}", low_repo.0.display(), high_repo.0.display());

    for payload in [&low_payload, &high_payload] {
        let out = run_hook_bin(
            &dir,
            &[
                "hook",
                "diff-risk-gate",
                "--mode",
                "shadow",
                "--log",
                log_path.to_str().unwrap(),
            ],
            &payload.to_string(),
            &[
                ("DEKIDE_GEMINI_ENDPOINT", &url),
                ("DEKIDE_PUBLIC_REPOS", &allowlist),
            ],
        );
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
        assert!(out.stderr.is_empty());
    }

    let requests = worker.join().unwrap();
    assert_eq!(requests.len(), 2);
    let low_input = requests[0].body["input"].as_str().unwrap();
    assert!(
        low_input.contains("verfication") && low_input.contains("verification"),
        "expected low-risk staged diff in provider request, got: {low_input}"
    );
    let high_input = requests[1].body["input"].as_str().unwrap();
    assert!(
        high_input.contains("contents: read") && high_input.contains("contents: write"),
        "expected high-risk staged diff in provider request, got: {high_input}"
    );

    let entries = read_jsonl(&log_path);
    assert_eq!(entries.len(), 2);
    assert_eq!(entries[0]["hook"], "diff-risk-gate");
    assert_eq!(entries[0]["event"], "PreToolUse");
    assert_eq!(entries[0]["status"], "ok");
    assert_eq!(entries[0]["decision"]["review_tier"], "fast_check");
    assert_eq!(entries[1]["hook"], "diff-risk-gate");
    assert_eq!(entries[1]["status"], "ok");
    assert_eq!(entries[1]["decision"]["review_tier"], "full_council");
}

#[test]
fn offline_endpoint_and_slow_server_fail_open_within_timeout_budget() {
    let dir = TempDir::new();
    let payload = read_fixture("claude-user-prompt-route.json");

    // 1. Offline / closed loopback port
    let closed_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let closed_port = closed_listener.local_addr().unwrap().port();
    drop(closed_listener);
    let offline_url = format!("http://127.0.0.1:{closed_port}/decide");
    let offline_log = dir.0.join("offline.jsonl");

    let offline_out = run_hook_bin(
        &dir,
        &[
            "hook",
            "agent-route",
            "--mode",
            "shadow",
            "--timeout-ms",
            "500",
            "--log",
            offline_log.to_str().unwrap(),
        ],
        &payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &offline_url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    assert!(offline_out.status.success());
    assert!(offline_out.stdout.is_empty());
    assert!(offline_out.stderr.is_empty());
    let offline_entries = read_jsonl(&offline_log);
    assert_eq!(offline_entries.len(), 1);
    assert!(
        matches!(
            offline_entries[0]["status"].as_str(),
            Some("error" | "timeout")
        ),
        "unexpected offline status: {}",
        offline_entries[0]
    );

    // 2. Slow server exceeding --timeout-ms 250
    let slow_listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let slow_url = format!("http://{}/decide", slow_listener.local_addr().unwrap());
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let server = thread::spawn(move || {
        if let Ok((mut stream, _)) = slow_listener.accept() {
            let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let _ = stop_rx.recv_timeout(Duration::from_secs(3));
        }
    });

    let timeout_log = dir.0.join("timeout.jsonl");
    let start = Instant::now();
    let slow_out = run_hook_bin(
        &dir,
        &[
            "hook",
            "agent-route",
            "--mode",
            "shadow",
            "--timeout-ms",
            "250",
            "--log",
            timeout_log.to_str().unwrap(),
        ],
        &payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &slow_url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    let elapsed = start.elapsed();
    let _ = stop_tx.send(());
    server.join().unwrap();

    assert!(slow_out.status.success());
    assert!(slow_out.stdout.is_empty());
    assert!(slow_out.stderr.is_empty());
    assert!(
        elapsed < Duration::from_millis(1800),
        "hook exceeded timeout budget: {elapsed:?}"
    );
    let timeout_entries = read_jsonl(&timeout_log);
    assert_eq!(timeout_entries.len(), 1);
    assert_eq!(timeout_entries[0]["status"], "timeout");
}

#[test]
fn active_mode_emits_compact_json_only_when_confident_and_non_abstaining() {
    let dir = TempDir::new();
    let (url, worker) = mock(vec![
        (200, "", route_answers(0.95, "diagnose", 0.92)),
        (200, "", route_answers(0.10, "other", 0.40)),
    ]);

    let route_payload = read_fixture("claude-user-prompt-route.json");
    let active_out = run_hook_bin(
        &dir,
        &["hook", "agent-route", "--mode", "active"],
        &route_payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    assert!(active_out.status.success());
    assert!(active_out.stderr.is_empty());
    let stdout_str = String::from_utf8(active_out.stdout).unwrap();
    assert_eq!(
        stdout_str.lines().count(),
        1,
        "active output must be compact JSON"
    );
    let advisory: Value = serde_json::from_str(stdout_str.trim()).unwrap();
    assert_eq!(advisory["hook"], "agent-route");
    assert_eq!(advisory["verdict"], "act");
    assert_eq!(advisory["decision"]["route"], "diagnose");

    let casual_payload = read_fixture("claude-user-prompt-casual.json");
    let abstain_out = run_hook_bin(
        &dir,
        &["hook", "agent-route", "--mode", "active"],
        &casual_payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    assert!(abstain_out.status.success());
    assert!(
        abstain_out.stdout.is_empty(),
        "abstaining active decision must stay silent"
    );
    assert!(abstain_out.stderr.is_empty());

    worker.join().unwrap();
}

#[test]
fn invalid_stdin_empty_diff_and_default_shadow_log_path_behave_safely() {
    let dir = TempDir::new();

    // 1. Empty and malformed stdin fail open silently
    for bad_input in ["", "   \n", "{not valid json"] {
        let out = run_hook_bin(&dir, &["hook", "agent-route"], bad_input, &[]);
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
        assert!(out.stderr.is_empty());
    }

    // 2. Empty staged diff in a clean git repo fails open silently with 0 provider HTTP calls
    let clean_repo = TempDir::new();
    let git = |args: &[&str]| {
        let out = Command::new("git")
            .current_dir(&clean_repo.0)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success());
    };
    git(&["init"]);
    git(&["config", "user.name", "Test User"]);
    git(&["config", "user.email", "test@example.com"]);
    git(&["config", "commit.gpgsign", "false"]);
    fs::write(clean_repo.0.join("README.md"), "hello\n").unwrap();
    git(&["add", "."]);
    git(&["commit", "-m", "init"]);

    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/decide", listener.local_addr().unwrap());

    let empty_diff_payload = json!({
        "session_id": "empty-diff-test",
        "cwd": clean_repo.0.to_str().unwrap(),
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": { "command": "git diff --cached -- README.md" }
    });
    let out = run_hook_bin(
        &dir,
        &["hook", "diff-risk-gate", "--mode", "shadow"],
        &empty_diff_payload.to_string(),
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &endpoint),
            ("DEKIDE_PUBLIC_REPOS", clean_repo.0.to_str().unwrap()),
        ],
    );
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
    assert!(out.stderr.is_empty());
    assert!(matches!(
        listener.accept(),
        Err(e) if e.kind() == ErrorKind::WouldBlock
    ));

    // 3. Default shadow log path writes to <key_dir>/hook-decisions.jsonl
    let (url, worker) = mock(vec![(200, "", route_answers(0.91, "explore", 0.88))]);
    let default_log_dir = TempDir::new();
    let payload = read_fixture("claude-user-prompt-route.json");
    let out = run_hook_bin(
        &default_log_dir,
        &["hook", "agent-route", "--mode", "shadow"],
        &payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
        ],
    );
    assert!(out.status.success());
    assert!(out.stdout.is_empty());
    assert!(out.stderr.is_empty());
    worker.join().unwrap();

    let default_log = default_log_dir.0.join("hook-decisions.jsonl");
    let entries = read_jsonl(&default_log);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0]["status"], "ok");

    // 4. DEKIDE_HOOK_LOG overrides shadow log path even in active mode
    let env_log_path = dir.0.join("env-hook.jsonl");
    let (env_url, env_worker) = mock(vec![(
        200,
        "",
        skill_suggest_answers(0.95, "writing", 0.91),
    )]);
    let skill_payload = read_fixture("claude-user-prompt-skill-suggest.json");
    let env_out = run_hook_bin(
        &dir,
        &["hook", "skill-suggest", "--mode", "active"],
        &skill_payload,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &env_url),
            ("DEKIDE_PUBLIC_REPOS", "C:/dev/public/deKide"),
            ("DEKIDE_HOOK_LOG", env_log_path.to_str().unwrap()),
        ],
    );
    assert!(env_out.status.success());
    assert!(env_out.stderr.is_empty());
    let advisory: Value = serde_json::from_slice(&env_out.stdout).unwrap();
    assert_eq!(advisory["hook"], "skill-suggest");
    assert_eq!(advisory["verdict"], "act");
    assert_eq!(advisory["decision"]["skill_category"], "writing");
    env_worker.join().unwrap();

    let env_entries = read_jsonl(&env_log_path);
    assert_eq!(env_entries.len(), 1);
    assert_eq!(env_entries[0]["mode"], "active");
    assert_eq!(env_entries[0]["status"], "ok");
}
