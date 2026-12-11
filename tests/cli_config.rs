mod common;

use common::{TempDir, mock};
use dekide::{
    Config, SavedConfig, config_entries_report, load_user_config, remove_api_key, save_api_key,
    save_user_config,
    setup::{SetupPromptOptions, run_setup_wizard},
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Cursor, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Output, Stdio},
};

fn base_cmd(dir: &TempDir) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dekide"));
    cmd.current_dir(&dir.0)
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env_remove("DEKIDE_PROVIDER")
        .env_remove("DEKIDE_GEMINI_MODEL")
        .env_remove("DEKIDE_TYPESAFE_MODEL")
        .env_remove("DEKIDE_GEMINI_ENDPOINT")
        .env_remove("DEKIDE_TYPESAFE_ENDPOINT")
        .env_remove("DEKIDE_TIMEOUT_MS")
        .env_remove("DEKIDE_PAID_TIER")
        .env_remove("DEKIDE_ALLOW_PRIVATE")
        .env_remove("DEKIDE_PUBLIC_REPOS")
        .env_remove("DEKIDE_GITHUB_API_BASE")
        .env_remove("DEKIDE_HOOK_LOG")
        .env_remove("DEKIDE_HOOK_MODE")
        .env_remove("DEKIDE_HOOK_TIMEOUT_MS")
        .env_remove("GEMINI_API_KEY")
        .env_remove("GOOGLE_API_KEY")
        .env_remove("TYPESAFE_API_KEY");
    cmd
}

fn run_cli(dir: &TempDir, args: &[&str], extra_env: &[(&str, &str)]) -> Output {
    let mut cmd = base_cmd(dir);
    cmd.args(args);
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    cmd.output().expect("run dekide cli")
}

fn run_cli_stdin(
    dir: &TempDir,
    args: &[&str],
    stdin_data: &str,
    extra_env: &[(&str, &str)],
) -> Output {
    let mut cmd = base_cmd(dir);
    cmd.args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for &(k, v) in extra_env {
        cmd.env(k, v);
    }
    let mut child = cmd.spawn().expect("spawn dekide cli");
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_data.as_bytes()).expect("write stdin");
    }
    child.wait_with_output().expect("wait dekide cli")
}

#[test]
fn precedence_ladder_cli_over_env_over_dekide_env_over_config_json_over_default() {
    let dir = TempDir::new();
    let base_env = BTreeMap::from([(
        "DEKIDE_KEY_DIR".to_owned(),
        dir.0.to_string_lossy().into_owned(),
    )]);

    // 1. Built-in defaults
    let default_cfg = Config::from_env(&dir.0, base_env.clone()).unwrap();
    assert_eq!(default_cfg.provider, "auto");
    assert_eq!(default_cfg.timeout_ms, 15000);
    assert!(!default_cfg.paid_tier);
    assert!(!default_cfg.allow_private);
    assert!(default_cfg.public_repos.is_empty());
    assert_eq!(default_cfg.hook_mode, "shadow");
    assert_eq!(default_cfg.hook_timeout_ms, 2500);

    // 2. Saved config.json overrides defaults
    let saved = SavedConfig {
        provider: Some("gemini".into()),
        gemini_model: Some("from-config-json".into()),
        typesafe_model: Some("ts-config-json".into()),
        timeout_ms: Some(9000),
        paid_tier: Some(true),
        allow_private: Some(false),
        public_repos: Some(vec!["owner/a".into(), "owner/b".into()]),
        hook_mode: Some("active".into()),
        hook_timeout_ms: Some(1800),
        ..Default::default()
    };
    save_user_config(&dir.0, &saved).unwrap();

    let from_json = Config::from_env(&dir.0, base_env.clone()).unwrap();
    assert_eq!(from_json.provider, "gemini");
    assert_eq!(from_json.gemini_model.as_deref(), Some("from-config-json"));
    assert_eq!(from_json.timeout_ms, 9000);
    assert!(from_json.paid_tier);
    assert_eq!(from_json.public_repos, vec!["owner/a", "owner/b"]);
    assert_eq!(from_json.hook_mode, "active");
    assert_eq!(from_json.hook_timeout_ms, 1800);
    let json_entries = config_entries_report(&from_json);
    let provider_entry = json_entries.iter().find(|e| e.key == "provider").unwrap();
    assert!(
        provider_entry.source.starts_with("config:"),
        "expected config source, got {}",
        provider_entry.source
    );

    // 3. Project ./dekide.env overrides config.json (and NEVER supplies API keys)
    fs::write(
        dir.0.join("dekide.env"),
        "DEKIDE_GEMINI_MODEL=from-dekide-env\nDEKIDE_TIMEOUT_MS=7000\nGEMINI_API_KEY=forbidden-in-env-file\n",
    )
    .unwrap();
    let from_file = Config::from_env(&dir.0, base_env.clone()).unwrap();
    assert_eq!(from_file.provider, "gemini");
    assert_eq!(from_file.gemini_model.as_deref(), Some("from-dekide-env"));
    assert_eq!(from_file.timeout_ms, 7000);
    assert!(from_file.paid_tier);
    let file_entries = config_entries_report(&from_file);
    assert_eq!(
        file_entries
            .iter()
            .find(|e| e.key == "gemini-model")
            .unwrap()
            .source,
        "dekide.env"
    );
    let client = dekide::DecisionClient::new(from_file);
    let gemini = client.registry.get("gemini").unwrap();
    assert!(
        client
            .config
            .resolve_api_key(gemini, None)
            .unwrap()
            .is_none(),
        "dekide.env must never supply API keys"
    );

    // 4. Process env overrides ./dekide.env and config.json (including false overriding true)
    let mut proc_env = base_env.clone();
    proc_env.insert("DEKIDE_GEMINI_MODEL".into(), "from-process-env".into());
    proc_env.insert("DEKIDE_PAID_TIER".into(), "false".into());
    proc_env.insert(
        "GEMINI_API_KEY".into(),
        "AIzaFakeSecretShouldNeverAppear123456".into(),
    );
    let from_proc = Config::from_env(&dir.0, proc_env).unwrap();
    assert_eq!(from_proc.gemini_model.as_deref(), Some("from-process-env"));
    assert!(!from_proc.paid_tier);
    assert_eq!(from_proc.timeout_ms, 7000);
    let proc_entries = config_entries_report(&from_proc);
    assert_eq!(
        proc_entries
            .iter()
            .find(|e| e.key == "gemini-model")
            .unwrap()
            .source,
        "env:DEKIDE_GEMINI_MODEL"
    );
    let serialized = serde_json::to_string(&proc_entries).unwrap();
    assert!(!serialized.contains("AIzaFakeSecretShouldNeverAppear123456"));

    // 5. Explicit CLI flag (--model) overrides process env
    let (url, worker) = mock(vec![(
        200,
        "",
        json!({"answers": {"ok": {"type": "noul", "noul": 0.9}}}),
    )]);
    fs::write(
        dir.0.join("spec.json"),
        json!({"questions": {"ok": {"type": "noul", "instructions": "Ready?"}}}).to_string(),
    )
    .unwrap();
    let out = run_cli(
        &dir,
        &[
            "decide",
            "--spec",
            "spec.json",
            "--input",
            "hello",
            "--model",
            "from-cli-flag",
        ],
        &[
            ("DEKIDE_GEMINI_MODEL", "from-process-env"),
            ("DEKIDE_GEMINI_ENDPOINT", &url),
            ("GEMINI_API_KEY", "local-test-credential"),
        ],
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let body: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(body["model"], "from-cli-flag");
    let seen = worker.join().unwrap();
    assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen[0].body["model"], "from-cli-flag");
}

#[test]
fn config_subcommands_aliases_validation_and_secret_rejection() {
    let dir = TempDir::new();
    let secret = "AIzaSecretValueMustNeverLeakInConfigShow9999";

    // Set via kebab-case, snake_case, and DEKIDE_* env names
    for (k, v) in [
        ("paid-tier", "yes"),
        ("timeout_ms", "12000"),
        ("DEKIDE_PUBLIC_REPOS", "org/one, org/two"),
        ("DEKIDE_HOOK_MODE", "active"),
        ("hook_timeout_ms", "1400"),
        ("gemini-model", "gemini-decision-1"),
    ] {
        let out = run_cli(&dir, &["config", "set", k, v], &[]);
        assert!(
            out.status.success(),
            "set {k}={v} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // Verify get works with all naming styles
    let get_paid = run_cli(&dir, &["config", "get", "DEKIDE_PAID_TIER"], &[]);
    assert!(get_paid.status.success());
    assert_eq!(String::from_utf8_lossy(&get_paid.stdout).trim(), "true");

    let get_repos = run_cli(&dir, &["config", "get", "public_repos"], &[]);
    assert!(get_repos.status.success());
    assert_eq!(
        String::from_utf8_lossy(&get_repos.stdout).trim(),
        "org/one,org/two"
    );

    // Unknown key exits non-zero
    let bad_get = run_cli(&dir, &["config", "get", "does-not-exist"], &[]);
    assert!(!bad_get.status.success());

    // Bare `dekide config` == `dekide config show` and never leaks secrets
    let show_plain = run_cli(&dir, &["config"], &[("GEMINI_API_KEY", secret)]);
    assert!(show_plain.status.success());
    let plain_text = String::from_utf8_lossy(&show_plain.stdout);
    assert!(plain_text.contains("paid-tier"));
    assert!(plain_text.contains("Provider Keys"));
    assert!(!plain_text.contains(secret));

    // `dekide config show --json`
    let show_json = run_cli(
        &dir,
        &["config", "show", "--json"],
        &[("GEMINI_API_KEY", secret)],
    );
    assert!(show_json.status.success());
    let json_text = String::from_utf8_lossy(&show_json.stdout);
    assert!(!json_text.contains(secret));
    let parsed: Value = serde_json::from_str(&json_text).unwrap();
    assert!(parsed["settings"].is_array());
    assert!(parsed["keys"].is_array());
    assert!(parsed["configPath"].is_string());

    // `dekide config path`
    let path_out = run_cli(&dir, &["config", "path"], &[]);
    assert!(path_out.status.success());
    let path_text = String::from_utf8_lossy(&path_out.stdout);
    assert!(path_text.contains("config.json"));

    // Validation failures
    for (k, v) in [
        ("paid-tier", "maybe"),
        ("timeout-ms", "0"),
        ("hook-mode", "turbo"),
        ("gemini-endpoint", "not-a-url"),
    ] {
        let bad = run_cli(&dir, &["config", "set", k, v], &[]);
        assert!(!bad.status.success(), "expected {k}={v} to fail validation");
    }

    // Secret key names must be rejected with clear guidance
    for secret_key in [
        "api-key",
        "gemini-api-key",
        "GEMINI_API_KEY",
        "typesafe-api-key",
        "TYPESAFE_API_KEY",
    ] {
        let rejected = run_cli(&dir, &["config", "set", secret_key, "fake-val"], &[]);
        assert!(
            !rejected.status.success(),
            "expected secret key {secret_key} to be rejected"
        );
        let stderr = String::from_utf8_lossy(&rejected.stderr);
        assert!(
            stderr.contains("API keys are stored separately from config.json. Run: dekide key set"),
            "unexpected stderr for {secret_key}: {stderr}"
        );
    }

    // Unset removes override
    let unset = run_cli(&dir, &["config", "rm", "paid-tier"], &[]);
    assert!(unset.status.success());
    let after_unset = run_cli(&dir, &["config", "get", "paid-tier"], &[]);
    assert_eq!(String::from_utf8_lossy(&after_unset.stdout).trim(), "false");

    // Reset without --yes in non-interactive mode fails safely
    let reset_no_yes = run_cli(&dir, &["config", "reset"], &[]);
    assert!(!reset_no_yes.status.success());

    // Reset --yes clears config.json while keeping key files untouched
    save_api_key(&dir.0, "gemini", "keep-me-key").unwrap();
    let reset = run_cli(&dir, &["config", "reset", "--yes"], &[]);
    assert!(reset.status.success());
    assert!(!dir.0.join("config.json").exists());
    assert!(
        dir.0.join("gemini.key").exists(),
        "config reset must not remove key files"
    );
}

#[test]
fn key_subcommands_storage_redaction_traversal_guard_and_unix_mode() {
    let dir = TempDir::new();
    let secret = "AIzaVerySecretKeyForCliKeyTest0123456789";

    // Set key via --stdin; warn when shadowed by env var
    let set_out = run_cli_stdin(
        &dir,
        &["key", "set", "gemini", "--stdin"],
        &format!("{secret}\n"),
        &[("GEMINI_API_KEY", "env-shadow-secret")],
    );
    assert!(
        set_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&set_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&set_out.stdout);
    let stderr = String::from_utf8_lossy(&set_out.stderr);
    assert!(!stdout.contains(secret));
    assert!(!stderr.contains(secret));
    assert!(!stdout.contains("env-shadow-secret"));
    assert!(stdout.contains(&secret.len().to_string()));
    assert!(
        stdout.to_ascii_lowercase().contains("shadow")
            || stderr.to_ascii_lowercase().contains("shadow"),
        "expected env shadowing warning, stdout={stdout:?} stderr={stderr:?}"
    );

    // Custom key file also appears in status
    save_api_key(&dir.0, "custom_local", "custom-secret-val").unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(dir.0.join("gemini.key"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600, "key file must be 0600 on unix");
    }

    // `dekide key status --json` and bare `dekide key`
    let status_json = run_cli(&dir, &["key", "status", "--json"], &[]);
    assert!(status_json.status.success());
    let status_text = String::from_utf8_lossy(&status_json.stdout);
    assert!(!status_text.contains(secret));
    assert!(!status_text.contains("custom-secret-val"));
    let parsed: Value = serde_json::from_str(&status_text).unwrap();
    let providers = parsed["providers"].as_array().unwrap();
    let gemini = providers
        .iter()
        .find(|p| p["provider"] == "gemini")
        .unwrap();
    assert_eq!(gemini["configured"], true);
    assert!(gemini["source"].as_str().unwrap().starts_with("file:"));
    assert!(
        providers.iter().any(|p| p["provider"] == "custom_local"),
        "custom .key file should be listed"
    );

    let bare = run_cli(&dir, &["key"], &[]);
    assert!(bare.status.success());
    assert!(!String::from_utf8_lossy(&bare.stdout).contains(secret));

    // Path traversal and invalid provider names rejected
    for bad_provider in ["../evil", "a/b", "a\\b", "..", "auto", "bad.name"] {
        assert!(save_api_key(&dir.0, bad_provider, "secret").is_err());
        assert!(remove_api_key(&dir.0, bad_provider).is_err());
        let bad_cli = run_cli_stdin(
            &dir,
            &["key", "set", bad_provider, "--stdin"],
            "secret\n",
            &[],
        );
        assert!(
            !bad_cli.status.success(),
            "expected invalid provider {bad_provider} to fail"
        );
    }

    // Remove key
    let rm_out = run_cli(&dir, &["key", "remove", "gemini"], &[]);
    assert!(rm_out.status.success());
    assert!(!dir.0.join("gemini.key").exists());

    let after_rm = run_cli(&dir, &["key", "status", "--json"], &[]);
    let after_json: Value = serde_json::from_slice(&after_rm.stdout).unwrap();
    let gemini_after = after_json["providers"]
        .as_array()
        .unwrap()
        .iter()
        .find(|p| p["provider"] == "gemini")
        .unwrap();
    assert_eq!(gemini_after["configured"], false);
    assert_eq!(gemini_after["source"], "missing");
}

#[test]
fn setup_non_interactive_and_interactive_wizard_streams() {
    let dir = TempDir::new();

    // 1. Non-interactive setup with flags
    let out = run_cli(
        &dir,
        &[
            "setup",
            "--non-interactive",
            "--provider",
            "gemini",
            "--paid-tier",
            "true",
            "--public-repos",
            "org/repo-a,org/repo-b",
            "--gemini-model",
            "gemini-custom",
            "--timeout-ms",
            "8500",
            "--hook-mode",
            "active",
            "--hook-timeout-ms",
            "1500",
            "--skip-live-check",
        ],
        &[],
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let saved = load_user_config(&dir.0).unwrap();
    assert_eq!(saved.provider.as_deref(), Some("gemini"));
    assert_eq!(saved.paid_tier, Some(true));
    assert_eq!(
        saved.public_repos.as_deref(),
        Some(&["org/repo-a".to_owned(), "org/repo-b".to_owned()][..])
    );
    assert_eq!(saved.gemini_model.as_deref(), Some("gemini-custom"));
    assert_eq!(saved.timeout_ms, Some(8500));
    assert_eq!(saved.hook_mode.as_deref(), Some("active"));
    assert_eq!(saved.hook_timeout_ms, Some(1500));

    // Visible alias `init --yes`
    let init_out = run_cli(
        &dir,
        &[
            "init",
            "--yes",
            "--provider",
            "typesafe",
            "--skip-live-check",
        ],
        &[],
    );
    assert!(
        init_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    assert_eq!(
        load_user_config(&dir.0).unwrap().provider.as_deref(),
        Some("typesafe")
    );

    // 2. Interactive wizard with injectable BufRead + Write + secret reader
    let wizard_dir = TempDir::new();
    let env = BTreeMap::from([(
        "DEKIDE_KEY_DIR".to_owned(),
        wizard_dir.0.to_string_lossy().into_owned(),
    )]);
    let cfg = Config::from_env(&wizard_dir.0, env.clone()).unwrap();

    // Run 1: choose gemini, enable paid tier, set public repos, open optional defaults & set model + hook mode
    let inputs_1 = "gemini\ny\nowner/pub\ny\ngemini-wizard\n\n9500\nactive\n1200\n\n";
    let mut output_1 = Vec::new();
    let secret_key = "AIzaWizardSecretKeyNeverEchoed1234567890";
    let mut secrets_1 = vec![secret_key.to_owned()].into_iter();
    let summary_1 = run_setup_wizard(
        &cfg,
        &mut Cursor::new(inputs_1.as_bytes()),
        &mut output_1,
        &mut |_prompt| Ok(secrets_1.next().unwrap_or_default()),
        &SetupPromptOptions {
            skip_live_check: true,
        },
    )
    .unwrap();
    let out_text_1 = String::from_utf8(output_1).unwrap();
    assert!(!out_text_1.contains(secret_key));
    assert_eq!(summary_1.saved_keys, vec!["gemini"]);

    let saved_1 = load_user_config(&wizard_dir.0).unwrap();
    assert_eq!(saved_1.provider.as_deref(), Some("gemini"));
    assert_eq!(saved_1.paid_tier, Some(true));
    assert_eq!(saved_1.public_repos, Some(vec!["owner/pub".to_owned()]));
    assert_eq!(saved_1.gemini_model.as_deref(), Some("gemini-wizard"));
    assert_eq!(saved_1.timeout_ms, Some(9500));
    assert_eq!(saved_1.hook_mode.as_deref(), Some("active"));
    assert_eq!(saved_1.hook_timeout_ms, Some(1200));
    assert!(wizard_dir.0.join("gemini.key").exists());
    let config_raw = fs::read_to_string(wizard_dir.0.join("config.json")).unwrap();
    assert!(!config_raw.contains(secret_key));

    // Run 2: press Enter on every prompt -> preserves every existing setting and key
    let cfg_2 = Config::from_env(&wizard_dir.0, env).unwrap();
    let inputs_2 = "\n\n\n\n";
    let mut output_2 = Vec::new();
    let summary_2 = run_setup_wizard(
        &cfg_2,
        &mut Cursor::new(inputs_2.as_bytes()),
        &mut output_2,
        &mut |_prompt| Ok(String::new()),
        &SetupPromptOptions {
            skip_live_check: true,
        },
    )
    .unwrap();
    assert!(summary_2.saved_keys.is_empty());
    let saved_2 = load_user_config(&wizard_dir.0).unwrap();
    assert_eq!(saved_2, saved_1);
    assert_eq!(
        fs::read_to_string(wizard_dir.0.join("gemini.key"))
            .unwrap()
            .trim(),
        secret_key
    );

    // 3. Interactive wizard invoked through the CLI binary over piped stdin
    let cli_wiz_dir = TempDir::new();
    let piped_secret = "AIzaPipedCliSetupSecret0123456789abcdef";
    let piped_inputs = format!("gemini\n{piped_secret}\ny\nowner/cli-pub\nn\n");
    let piped_out = run_cli_stdin(
        &cli_wiz_dir,
        &["setup", "--skip-live-check"],
        &piped_inputs,
        &[],
    );
    assert!(
        piped_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&piped_out.stderr)
    );
    let piped_stdout = String::from_utf8_lossy(&piped_out.stdout);
    assert!(!piped_stdout.contains(piped_secret));
    let piped_saved = load_user_config(&cli_wiz_dir.0).unwrap();
    assert_eq!(piped_saved.provider.as_deref(), Some("gemini"));
    assert_eq!(piped_saved.paid_tier, Some(true));
    assert_eq!(
        piped_saved.public_repos,
        Some(vec!["owner/cli-pub".to_owned()])
    );
    assert_eq!(
        fs::read_to_string(cli_wiz_dir.0.join("gemini.key"))
            .unwrap()
            .trim(),
        piped_secret
    );
}

#[test]
fn saved_public_repos_allowlist_flows_through_policy_and_hook() {
    let dir = TempDir::new();
    let (url, worker) = mock(vec![
        (
            200,
            "",
            json!({"answers": {
                "meets_all_criteria": {"type": "noul", "noul": 0.95},
                "has_missing_requirement": {"type": "noul", "noul": 0.05},
                "introduces_regression_risk": {"type": "noul", "noul": 0.05}
            }}),
        ),
        (
            200,
            "",
            json!({"answers": {
                "needs_specialist": {"type": "noul", "noul": 0.94, "confidence": 0.94},
                "route": {"type": "choice", "choice": "diagnose", "confidence": 0.90},
                "complexity": {"type": "score", "score": 2.0, "confidence": 0.85}
            }}),
        ),
    ]);

    save_api_key(&dir.0, "gemini", "saved-public-repo-key").unwrap();
    save_user_config(
        &dir.0,
        &SavedConfig {
            provider: Some("gemini".into()),
            gemini_endpoint: Some(url),
            paid_tier: Some(false),
            public_repos: Some(vec![dir.0.to_string_lossy().into_owned()]),
            ..Default::default()
        },
    )
    .unwrap();

    let pol = run_cli(
        &dir,
        &[
            "policy",
            "spec-compliance",
            "--input",
            "Meets all criteria.",
        ],
        &[],
    );
    assert!(
        pol.status.success(),
        "policy blocked despite saved public_repos: {}",
        String::from_utf8_lossy(&pol.stderr)
    );

    let payload = json!({
        "session_id": "s-pub",
        "cwd": dir.0.to_string_lossy(),
        "hook_event_name": "UserPromptSubmit",
        "prompt": "Diagnose retry bug."
    })
    .to_string();
    let hook = run_cli_stdin(
        &dir,
        &["hook", "agent-route", "--mode", "active"],
        &payload,
        &[],
    );
    assert!(hook.status.success());
    let advisory: Value = serde_json::from_str(String::from_utf8_lossy(&hook.stdout).trim())
        .expect("hook should allow and emit advisory for saved public_repos path");
    assert_eq!(advisory["verdict"], "act");

    let seen = worker.join().unwrap();
    assert_eq!(seen.len(), 2);
}

#[test]
fn saved_config_flows_through_policy_and_hook_privacy_and_defaults() {
    let dir = TempDir::new();
    let hook_log = dir.0.join("saved-hook.jsonl");

    // Configure paid_tier=true, hook_mode=active, hook_timeout_ms=2000, hook_log via config.json
    let (url, worker) = mock(vec![
        // 1. dekide policy spec-compliance
        (
            200,
            "",
            json!({"answers": {
                "meets_all_criteria": {"type": "noul", "noul": 0.95},
                "has_missing_requirement": {"type": "noul", "noul": 0.05},
                "introduces_regression_risk": {"type": "noul", "noul": 0.05}
            }}),
        ),
        // 2. dekide hook agent-route (inherits active mode + log from config.json)
        (
            200,
            "",
            json!({"answers": {
                "needs_specialist": {"type": "noul", "noul": 0.95, "confidence": 0.95},
                "route": {"type": "choice", "choice": "diagnose", "confidence": 0.92},
                "complexity": {"type": "score", "score": 2.0, "confidence": 0.85}
            }}),
        ),
        // 3. dekide hook agent-route --mode shadow (CLI flag overrides saved active mode)
        (
            200,
            "",
            json!({"answers": {
                "needs_specialist": {"type": "noul", "noul": 0.95, "confidence": 0.95},
                "route": {"type": "choice", "choice": "diagnose", "confidence": 0.92},
                "complexity": {"type": "score", "score": 2.0, "confidence": 0.85}
            }}),
        ),
    ]);

    save_api_key(&dir.0, "gemini", "saved-file-key").unwrap();
    save_user_config(
        &dir.0,
        &SavedConfig {
            provider: Some("gemini".into()),
            gemini_endpoint: Some(url),
            paid_tier: Some(true),
            hook_mode: Some("active".into()),
            hook_timeout_ms: Some(2000),
            hook_log: Some(hook_log.to_string_lossy().into_owned()),
            ..Default::default()
        },
    )
    .unwrap();

    // Policy runs on non-git dir without --allow-private because config.json has paid_tier=true
    let pol = run_cli(
        &dir,
        &[
            "policy",
            "spec-compliance",
            "--input",
            "Meets all criteria.",
        ],
        &[],
    );
    assert!(
        pol.status.success(),
        "policy failed: {}",
        String::from_utf8_lossy(&pol.stderr)
    );
    let pol_val: Value = serde_json::from_slice(&pol.stdout).unwrap();
    assert_eq!(pol_val["verdict"], "accept");

    // Hook without --mode inherits hook_mode=active and hook_log from config.json
    let payload = json!({
        "session_id": "s1",
        "cwd": dir.0.to_string_lossy(),
        "hook_event_name": "UserPromptSubmit",
        "prompt": "Diagnose why webhook retries fail."
    })
    .to_string();
    let hook_active = run_cli_stdin(&dir, &["hook", "agent-route"], &payload, &[]);
    assert!(hook_active.status.success());
    let active_stdout = String::from_utf8_lossy(&hook_active.stdout);
    let advisory: Value = serde_json::from_str(active_stdout.trim()).unwrap_or_else(|e| {
        panic!("expected active advisory JSON from saved hook_mode=active ({e}): {active_stdout:?}")
    });
    assert_eq!(advisory["mode"], "active");
    assert_eq!(advisory["verdict"], "act");

    // Explicit --mode shadow overrides saved hook_mode=active
    let hook_shadow = run_cli_stdin(
        &dir,
        &["hook", "agent-route", "--mode", "shadow"],
        &payload,
        &[],
    );
    assert!(hook_shadow.status.success());
    assert!(
        hook_shadow.stdout.is_empty(),
        "explicit --mode shadow must suppress stdout"
    );

    let log_text = fs::read_to_string(&hook_log).expect("expected saved hook_log file");
    assert_eq!(log_text.lines().count(), 2);

    worker.join().unwrap();
}

struct LiveMcpChild {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl LiveMcpChild {
    fn spawn(dir: &TempDir) -> Self {
        let mut cmd = base_cmd(dir);
        cmd.arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = cmd.spawn().expect("spawn dekide mcp");
        let stdin = child.stdin.take().expect("stdin");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        Self {
            child,
            stdin: Some(stdin),
            stdout,
        }
    }

    fn call(&mut self, msg: &Value) -> Value {
        let mut line = serde_json::to_string(msg).unwrap();
        line.push('\n');
        let stdin = self.stdin.as_mut().unwrap();
        stdin.write_all(line.as_bytes()).unwrap();
        stdin.flush().unwrap();
        let mut resp = String::new();
        let n = self.stdout.read_line(&mut resp).unwrap();
        assert!(n > 0, "unexpected EOF from dekide mcp");
        serde_json::from_str(&resp).unwrap()
    }

    fn finish(mut self) -> (i32, String) {
        drop(self.stdin.take());
        let output = self.child.wait_with_output().unwrap();
        (
            output.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&output.stderr).into_owned(),
        )
    }
}

#[test]
fn mcp_live_reloads_keys_and_config_without_restart() {
    let dir = TempDir::new();
    let (url, worker) = mock(vec![(
        200,
        "",
        json!({"answers": {
            "meets_all_criteria": {"type": "noul", "noul": 0.95},
            "has_missing_requirement": {"type": "noul", "noul": 0.05},
            "introduces_regression_risk": {"type": "noul", "noul": 0.05}
        }}),
    )]);

    // Start dekide mcp with no keys and no config.json
    let mut mcp = LiveMcpChild::spawn(&dir);

    let before_resp = mcp.call(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": { "name": "dekide_providers", "arguments": {} }
    }));
    let before_text = before_resp["result"]["content"][0]["text"]
        .as_str()
        .unwrap();
    let before: Value = serde_json::from_str(before_text).unwrap();
    assert_eq!(before["defaultProvider"], "auto");
    assert_eq!(before["providers"][0]["name"], "gemini");
    assert_eq!(before["providers"][0]["configured"], false);
    assert_eq!(before["providers"][0]["keySource"], "missing");

    // While dekide mcp stays running, write gemini.key and config.json
    let secret = "AIzaLiveReloadSecretKey98765432100000000";
    save_api_key(&dir.0, "gemini", secret).unwrap();
    save_user_config(
        &dir.0,
        &SavedConfig {
            provider: Some("gemini".into()),
            gemini_endpoint: Some(url),
            paid_tier: Some(true),
            ..Default::default()
        },
    )
    .unwrap();

    // Next dekide_providers call immediately sees the new key and default provider!
    let after_resp = mcp.call(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": { "name": "dekide_providers", "arguments": {} }
    }));
    let after_text = after_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!after_text.contains(secret));
    let after: Value = serde_json::from_str(after_text).unwrap();
    assert_eq!(after["defaultProvider"], "gemini");
    assert_eq!(after["providers"][0]["name"], "gemini");
    assert_eq!(after["providers"][0]["configured"], true);
    assert!(
        after["providers"][0]["keySource"]
            .as_str()
            .unwrap()
            .starts_with("file:")
    );

    // And dekide_policy immediately picks up gemini_endpoint, key, and paid_tier=true!
    let pol_resp = mcp.call(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "dekide_policy",
            "arguments": {
                "policy": "spec-compliance",
                "input": "All criteria met.",
                "cwd": dir.0.to_string_lossy()
            }
        }
    }));
    assert_eq!(pol_resp["result"]["isError"], false, "resp: {pol_resp}");
    let pol_text = pol_resp["result"]["content"][0]["text"].as_str().unwrap();
    assert!(!pol_text.contains(secret));
    let pol_val: Value = serde_json::from_str(pol_text).unwrap();
    assert_eq!(pol_val["verdict"], "accept");

    let (code, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(!stderr.contains(secret));

    let seen = worker.join().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].headers["x-goog-api-key"], secret);
}
