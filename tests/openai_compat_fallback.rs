mod common;
use common::{TempDir, mock};
use dekide::*;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Write},
    net::TcpListener,
    process::{Command, Stdio},
    time::Duration,
};

fn client(dir: &TempDir, vars: &[(&str, &str)]) -> DecisionClient {
    let mut env = BTreeMap::from([("DEKIDE_KEY_DIR".into(), dir.0.display().to_string())]);
    env.extend(vars.iter().map(|(k, v)| (k.to_string(), v.to_string())));
    DecisionClient::new(Config::from_env(&dir.0, env).unwrap())
}

fn cli(dir: &TempDir) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dekide"));
    cmd.current_dir(&dir.0)
        .env_clear()
        .env("DEKIDE_KEY_DIR", &dir.0);
    if let Some(root) = std::env::var_os("SystemRoot") {
        cmd.env("SystemRoot", root);
    }
    cmd
}

fn request(name: &str) -> DecisionRequest {
    serde_json::from_value(json!({"provider":name,"input":[{"type":"image","mime_type":"image/png","data":"YQ=="},{"type":"image","mime_type":"image/png","url":"https://example.org/a.png"}],"questions":{
        "ok":{"type":"noul","instructions":"Pass?"},
        "team":{"type":"choice","instructions":"Who?","criteria":{"blue":"Blue","red":"Red"}},
        "risk":{"type":"score","instructions":"Risk?","criteria":["low","mid","high"]}
    }})).unwrap()
}
fn policy() -> PolicySpec {
    serde_json::from_value(json!({"name":"test","version":"1","description":"test","privacy":"public_only","questions":{"ok":{"type":"noul","instructions":"Pass?"}},"primary_question":"ok","thresholds":{"accept":0.75,"reject":0.25,"abstain_below":0.6},"require_calibrated":true})).unwrap()
}

fn chat(content: &str) -> Value {
    json!({"choices":[{"message":{"content":content}}]})
}
fn simple() -> Value {
    chat(r#"{"ok":{"answer":true,"confidence":0.99,"probability":0.99}}"#)
}

#[test]
fn chat_schema_downgrade_and_flexible_answers() {
    let dir = TempDir::new();
    let reply = chat(
        "Here is {bad} the answer:\n```json\n{\"ok\":{\"value\":\"Yes\",\"confidence\":0.98},\"team\":\"RED\",\"risk\":\"HIGH\",\"note\":\"}\"}\n``` Done.",
    );
    let (url, worker) = mock(vec![
        (400, "", json!({})),
        (422, "", json!({})),
        (400, "", json!({})),
        (200, "", reply),
    ]);
    let c = client(&dir, &[("DEKIDE_LLAMA_CPP_ENDPOINT", &url)]);
    let res = c.decide(&request("llama_cpp")).unwrap();
    assert_eq!(res.calibration, Calibration::Uncalibrated);
    assert!(matches!(res.answers["ok"], Answer::Noul { noul: 1.0, .. }));
    assert!(matches!(&res.answers["team"],Answer::Choice{choice,..} if choice=="red"));
    assert!(
        matches!(&res.answers["risk"],Answer::Score{score:2.0,legend,..} if legend["1"]=="mid")
    );
    let seen = worker.join().unwrap();
    let first = &seen[0];
    assert!(first.line.starts_with("POST /decide/chat/completions "));
    assert!(!first.headers.contains_key("authorization"));
    assert_eq!(first.body["model"], "local");
    assert_eq!(
        first.body["messages"][1]["content"][0]["image_url"]["url"],
        "data:image/png;base64,YQ=="
    );
    assert_eq!(
        first.body["messages"][1]["content"][1]["image_url"]["url"],
        "https://example.org/a.png"
    );
    assert_eq!(first.body["response_format"]["json_schema"]["strict"], true);
    assert_eq!(first.body["top_logprobs"], 5);
    assert_eq!(first.body["stream"], false);
    // Stage 1 downgrades only the schema and keeps the logprobs request.
    assert_eq!(seen[1].body["response_format"]["type"], "json_object");
    assert_eq!(seen[1].body["logprobs"], true);
    assert_eq!(seen[1].body["top_logprobs"], 5);
    // Stage 2 strips the logprobs and keeps json_object.
    assert_eq!(seen[2].body["response_format"]["type"], "json_object");
    assert!(seen[2].body.get("logprobs").is_none());
    assert!(seen[2].body.get("top_logprobs").is_none());
    // Stage 3 removes response_format.
    assert!(seen[3].body.get("response_format").is_none());
    assert!(seen.iter().all(|r| r.body["stream"] == false));
}

#[test]
fn schema_rejection_keeps_logprobs_calibration() {
    let dir = TempDir::new();
    let (url, worker) = mock(vec![(400, "", json!({})), (200, "", measured(false))]);
    let c = client(&dir, &[("DEKIDE_LLAMA_CPP_ENDPOINT", &url)]);
    let res = c.decide(&request("llama_cpp")).unwrap();
    assert_eq!(res.calibration, Calibration::Logprobs);
    let seen = worker.join().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[1].body["response_format"]["type"], "json_object");
    assert_eq!(seen[1].body["logprobs"], true);
}

#[test]
fn loopback_openai_compat_never_sends_the_cloud_openai_key() {
    let dir = TempDir::new();
    let mut req = request("openai_compat");
    req.questions = policy().questions;
    let (url, worker) = mock(vec![(200, "", simple())]);
    let c = client(
        &dir,
        &[
            ("DEKIDE_OPENAI_COMPAT_ENDPOINT", &url),
            ("OPENAI_API_KEY", "sk-cloud"),
        ],
    );
    c.decide(&req).unwrap();
    assert!(
        !worker.join().unwrap()[0]
            .headers
            .contains_key("authorization")
    );

    // auto must not pick the loopback endpoint because of the cloud key.
    let c = client(&dir, &[("OPENAI_API_KEY", "sk-cloud")]);
    let picked = c.registry.resolve("auto", &c.config, None).unwrap();
    assert_eq!(picked.name(), "llama_cpp");

    // The dedicated variable still reaches the loopback endpoint.
    let (url, worker) = mock(vec![(200, "", simple())]);
    let c = client(
        &dir,
        &[
            ("DEKIDE_OPENAI_COMPAT_ENDPOINT", &url),
            ("OPENAI_API_KEY", "sk-cloud"),
            ("DEKIDE_OPENAI_COMPAT_API_KEY", "compat-secret"),
        ],
    );
    c.decide(&req).unwrap();
    assert_eq!(
        worker.join().unwrap()[0]
            .headers
            .get("authorization")
            .map(String::as_str),
        Some("Bearer compat-secret")
    );
}

#[test]
fn override_key_stays_with_primary_and_key_file_reaches_no_auth_fallback() {
    let dir = TempDir::new();
    let (fail_url, fail_worker) = mock(vec![(429, "", json!({"error":{"message":"quota"}}))]);
    let (ok_url, ok_worker) = mock(vec![(200, "", simple()), (200, "", simple())]);
    let mut req = request("gemini");
    req.questions = policy().questions;

    // Without a llama_cpp key, the fallback request carries no Authorization header.
    let c = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &fail_url),
            ("DEKIDE_LLAMA_CPP_ENDPOINT", &ok_url),
            ("DEKIDE_FALLBACK_PROVIDERS", "llama_cpp"),
        ],
    );
    let res = c.decide_with_key(&req, Some("primary-override")).unwrap();
    assert_eq!(res.provider_used, "llama_cpp");
    let primary = &fail_worker.join().unwrap()[0];
    assert_eq!(
        primary.headers.get("x-goog-api-key").map(String::as_str),
        Some("primary-override")
    );

    // With a llama_cpp.key file, the no-auth primary sends that key.
    fs::write(dir.0.join("llama_cpp.key"), "file-secret\n").unwrap();
    let c = client(&dir, &[("DEKIDE_LLAMA_CPP_ENDPOINT", &ok_url)]);
    let mut local = req.clone();
    local.provider = Some("llama_cpp".into());
    c.decide(&local).unwrap();
    let seen = ok_worker.join().unwrap();
    assert!(!seen[0].headers.contains_key("authorization"));
    assert_eq!(
        seen[1].headers.get("authorization").map(String::as_str),
        Some("Bearer file-secret")
    );
}

#[test]
fn llama_cpp_defaults_and_optional_key_reach_no_auth_loopback() {
    let dir = TempDir::new();
    let c = client(&dir, &[]);
    let p = c.registry.get("llama_cpp").unwrap();
    assert_eq!(p.display_name(), "llama.cpp");
    assert_eq!(p.endpoint(), "http://127.0.0.1:9931/v1");
    assert_eq!(p.default_model(), "local");
    assert!(!p.requires_auth());
    assert!(c.registry.get("ollama").is_none());

    // No key configured: the request goes out without an Authorization header.
    let (url, worker) = mock(vec![(200, "", simple())]);
    let c = client(&dir, &[("DEKIDE_LLAMA_CPP_ENDPOINT", &url)]);
    let mut req = request("llama_cpp");
    req.questions = policy().questions;
    c.decide(&req).unwrap();
    assert!(
        !worker.join().unwrap()[0]
            .headers
            .contains_key("authorization")
    );

    // Each optional key source reaches llama-server started with --api-key.
    for var in ["DEKIDE_LLAMA_CPP_API_KEY", "LLAMA_API_KEY"] {
        let (url, worker) = mock(vec![(200, "", simple())]);
        let c = client(
            &dir,
            &[("DEKIDE_LLAMA_CPP_ENDPOINT", &url), (var, "local-secret")],
        );
        let res = c.decide(&req).unwrap();
        assert_eq!(res.provider_used, "llama_cpp");
        let seen = worker.join().unwrap();
        assert_eq!(
            seen[0].headers.get("authorization").map(String::as_str),
            Some("Bearer local-secret"),
            "{var}"
        );
    }
}

fn measured(gemini: bool) -> Value {
    let pieces = [
        (
            "note \u{00e9}\n{\"answers\":{\"ok\":{\"confidence\":0.99,\"answer\":",
            "",
        ),
        ("true", "false"),
        ("},\"team\":{\"choice\":\"", ""),
        ("bl", "red"),
        ("ue\"},\"risk\":{\"level\":", ""),
        ("2", "0"),
        ("}}}", ""),
    ];
    let mut text = String::new();
    let mut chosen = vec![];
    let mut top = vec![];
    for (token, other) in pieces {
        text.push_str(token);
        let key = if gemini { "logProbability" } else { "logprob" };
        let alternatives = if other.is_empty() {
            json!([])
        } else {
            json!([{"token":token,(key):0.8_f64.ln()},{"token":other,(key):0.2_f64.ln()},{"token":"irrelevant",(key):-4.0}])
        };
        chosen.push(if gemini {
            json!({"token":token})
        } else {
            json!({"token":token,"top_logprobs":alternatives})
        });
        top.push(json!({"candidates":alternatives}));
    }
    if gemini {
        json!({"candidates":[{"content":{"parts":[{"text":text}]},"logprobsResult":{"chosenCandidates":chosen,"topCandidates":top}}]})
    } else {
        json!({"choices":[{"message":{"content":text},"logprobs":{"content":chosen}}]})
    }
}

#[test]
fn both_wires_extract_only_complete_real_token_distributions() {
    let dir = TempDir::new();
    for gemini in [false, true] {
        let reply = measured(gemini);
        let mut partial = reply.clone();
        if gemini {
            partial["candidates"][0]["logprobsResult"]["topCandidates"][5]["candidates"] = json!([])
        } else {
            partial["choices"][0]["logprobs"]["content"][5]["top_logprobs"] = json!([])
        }
        let (url, worker) = mock(vec![(200, "", reply), (200, "", partial)]);
        let c = client(
            &dir,
            &[
                ("DEKIDE_OPENAI_COMPAT_ENDPOINT", &url),
                ("DEKIDE_GEMINI_FLASH_LITE_ENDPOINT", &url),
                ("GOOGLE_API_KEY", "google-credential"),
            ],
        );
        let req = request(if gemini {
            "gemini-flash-lite"
        } else {
            "openai_compat"
        });
        let res = c.decide(&req).unwrap();
        assert_eq!(res.calibration, Calibration::Logprobs);
        assert!((res.answers["ok"].confidence() - 0.8).abs() < 1e-8);
        assert!((res.answers["team"].confidence() - 0.8).abs() < 1e-8);
        assert!(matches!(res.answers["risk"],Answer::Score{score,..} if (score-1.6).abs()<1e-8));
        assert_eq!(
            evaluate_policy_answers(&policy(), res).unwrap().verdict,
            PolicyVerdict::Accept
        );
        let partial = c.decide(&req).unwrap();
        assert_eq!(partial.calibration, Calibration::Uncalibrated);
        let downgraded = evaluate_policy_answers(&policy(), partial).unwrap();
        assert_eq!(downgraded.verdict, PolicyVerdict::Abstain);
        assert_eq!(downgraded.suggested_action.as_deref(), Some("suggest"));
        assert!(downgraded.calibration_downgrade.is_some());
        let seen = worker.join().unwrap();
        if gemini {
            assert_eq!(seen[0].headers["x-goog-api-key"], "google-credential");
            assert!(
                seen[0]
                    .line
                    .contains("/gemini-2.5-flash-lite:generateContent ")
            );
            assert_eq!(seen[0].body["generationConfig"]["responseLogprobs"], true);
            assert_eq!(
                seen[0].body["generationConfig"]["responseMimeType"],
                "application/json"
            );
            assert_eq!(
                seen[0].body["contents"][0]["parts"][0]["inlineData"]["data"],
                "YQ=="
            );
        }
    }
}

#[test]
fn strict_loopback_authority() {
    for host in [
        "127.0.0.1",
        "127.90.1.2:8080",
        "localhost",
        "LOCALHOST:42",
        "::1",
        "[::1]",
        "[::1]:80",
    ] {
        assert!(is_loopback_url(&format!("http://{host}/v1")), "{host}");
    }
    for bad in [
        "localhost",
        "ftp://localhost",
        "http://localhost.evil.com",
        "http://127.0.0.1@evil.com",
        "https://example.org",
        "http://localhost:bad",
        "http://[127.0.0.1]",
        "http://localhost:99999",
        "http://[::1].evil.org",
        "http://localhost\\@evil.com",
        "http://evil.com@localhost",
    ] {
        assert!(!is_loopback_url(bad), "{bad}");
    }
}

#[test]
fn free_tier_never_uses_loopback_bypass() {
    let dir = TempDir::new();
    let blocked = TcpListener::bind("127.0.0.1:0").unwrap();
    blocked.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}", blocked.local_addr().unwrap());
    for name in ["gemini", "gemini-flash-lite"] {
        let (url, worker) = mock(vec![(200, "", simple())]);
        let mut c = client(
            &dir,
            &[
                ("DEKIDE_GEMINI_ENDPOINT", &endpoint),
                ("DEKIDE_GEMINI_FLASH_LITE_ENDPOINT", &endpoint),
                ("GEMINI_API_KEY", "never-send"),
                ("DEKIDE_LLAMA_CPP_ENDPOINT", &url),
            ],
        );
        let opts = PolicyEvalOptions {
            cwd: Some(dir.0.clone()),
            provider: Some(name.into()),
            ..Default::default()
        };
        let run = |c: &DecisionClient| {
            evaluate_policy(c, &policy(), DecisionInput::Text("private".into()), &opts)
        };
        assert!(
            run(&c)
                .unwrap_err()
                .to_string()
                .contains("Privacy guard blocked")
        );
        c.config.fallback_providers = vec![name.into(), "llama_cpp".into()];
        let result = run(&c).unwrap();
        assert_eq!(result.response.provider_used, "llama_cpp");
        assert!(
            result
                .response
                .fallback_reason
                .unwrap()
                .contains("privacy_blocked")
        );
        assert_eq!(result.verdict, PolicyVerdict::Abstain);
        assert_eq!(worker.join().unwrap().len(), 1);
    }
    assert_eq!(
        blocked.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

fn closed_endpoint() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    format!("http://{}", listener.local_addr().unwrap())
}

#[test]
fn failover_is_ordered_and_scrubs_secrets() {
    let dir = TempDir::new();
    let secret = "opaque-google-credential";
    let (first, primary) = mock(vec![(429, "", json!({"error":{"message":secret}}))]);
    let mut reply = simple();
    reply["echo"] = json!(secret);
    let (last, backup) = mock(vec![(200, "", reply)]);
    let mut c = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &first),
            ("DEKIDE_LLAMA_CPP_ENDPOINT", &closed_endpoint()),
            ("DEKIDE_OPENAI_COMPAT_ENDPOINT", &last),
            (
                "DEKIDE_FALLBACK_PROVIDERS",
                "gemini,typesafe,llama_cpp,llama_cpp,openai_compat",
            ),
            ("DEKIDE_TIMEOUT_MS", "500"),
        ],
    );
    c.http = c.http.with_sleep(|_| panic!("unexpected retry"));
    let mut req = request("gemini");
    req.questions = policy().questions;
    req.model = Some("only-primary".into());
    let res = c.decide_with_key(&req, Some(secret)).unwrap();
    assert!(!serde_json::to_string(&res).unwrap().contains(secret));
    let reason = res.fallback_reason.unwrap();
    assert!(
        reason.contains("429")
            && reason.contains("typesafe: missing_api_key")
            && reason.contains("llama_cpp: HTTP"),
        "{reason}"
    );
    assert_eq!(res.provider_used, "openai_compat");
    assert_eq!(primary.join().unwrap().len(), 1);
    let seen = backup.join().unwrap();
    assert_eq!(seen[0].body["model"], "gpt-4o-mini");
    assert!(!seen[0].headers.contains_key("authorization"));
}

#[test]
fn provider_cli_persists_only_definitions_and_uses_custom_credentials() {
    let dir = TempDir::new();
    let (url, server) = mock(vec![(200, "", simple())]);
    let secret = "opaque-custom-credential";
    let run = |args: &[&str]| {
        let out = cli(&dir)
            .env("CUSTOM_TOKEN", secret)
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        let text = String::from_utf8(out.stdout).unwrap();
        assert!(!text.contains(secret));
        text
    };
    run(&[
        "provider",
        "add",
        "lab",
        "--endpoint",
        &url,
        "--model",
        "lab-model",
        "--api-key-env",
        "CUSTOM_TOKEN",
    ]);
    run(&[
        "config",
        "set",
        "fallback-providers",
        "gemini,llama_cpp,typesafe",
    ]);
    assert_eq!(run(&["provider"]), run(&["provider", "list"]));
    assert!(run(&["provider"]).contains("CUSTOM_TOKEN"));
    let saved = fs::read_to_string(dir.0.join("config.json")).unwrap();
    assert!(!saved.contains(secret));
    let c = client(&dir, &[("CUSTOM_TOKEN", secret)]);
    assert_eq!(
        c.config.fallback_providers,
        ["gemini", "llama_cpp", "typesafe"]
    );
    let mut req = request("auto");
    req.questions = policy().questions;
    assert_eq!(c.decide(&req).unwrap().provider_used, "lab");
    let seen = server.join().unwrap();
    assert_eq!(seen[0].headers["authorization"], format!("Bearer {secret}"));
    assert_eq!(seen[0].body["model"], "lab-model");
    run(&["provider", "rm", "lab"]);
    assert!(!run(&["provider"]).contains("lab-model"));
    for bad in [
        "https://account:secret@host/v1",
        "https://example.org/v1?key=secret",
    ] {
        let out = cli(&dir)
            .args([
                "provider",
                "add",
                "other",
                "--endpoint",
                bad,
                "--model",
                "test",
            ])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(!String::from_utf8_lossy(&out.stderr).contains(bad));
    }
}

#[test]
fn eval_reports_conservative_tier_and_native_rejection() {
    let dir = TempDir::new();
    fs::write(dir.0.join("policy.json"), json!(policy()).to_string()).unwrap();
    fs::write(dir.0.join("data.jsonl"),"{\"id\":\"1\",\"input\":\"test\",\"label\":true}\n{\"id\":\"2\",\"input\":\"test\",\"label\":false}\n").unwrap();
    let native = json!({"answers":{"ok":{"type":"noul","noul":0.05}}});
    let (url, server) = mock(vec![(200, "", native), (429, "", json!({}))]);
    let (backup, worker) = mock(vec![(200, "", simple())]);
    let out = cli(&dir)
        .args([
            "eval",
            "--policy",
            "policy.json",
            "--dataset",
            "data.jsonl",
            "--provider",
            "gemini",
        ])
        .env("GEMINI_API_KEY", "test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", url)
        .env("DEKIDE_FALLBACK_PROVIDERS", "llama_cpp")
        .env("DEKIDE_LLAMA_CPP_ENDPOINT", backup)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(
        report["calibration_counts"],
        json!({"native":1,"uncalibrated":1})
    );
    assert_eq!(report["calibration"], "uncalibrated");
    assert_eq!(report["cases"][0]["verdict"], "reject");
    assert_eq!(report["cases"][1]["verdict"], "abstain");
    assert_eq!(report["cases"][1]["provider_used"], "llama_cpp");
    assert_eq!(server.join().unwrap().len(), 2);
    assert_eq!(worker.join().unwrap().len(), 1);
}

fn route() -> Value {
    chat(
        r#"{"needs_specialist":true,"route":{"choice":"review","confidence":0.99},"complexity":1}"#,
    )
}

#[test]
fn mcp_reload_preserves_breaker_until_probe_and_reports_route() {
    let dir = TempDir::new();
    let (backup, worker) = mock(vec![(200, "", route()); 3]);
    let mut child = cli(&dir)
        .arg("mcp")
        .env("DEKIDE_PROVIDER", "llama_cpp")
        .env("DEKIDE_LLAMA_CPP_ENDPOINT", closed_endpoint())
        .env("DEKIDE_TIMEOUT_MS", "500")
        .env("DEKIDE_CIRCUIT_BREAKER_COOLDOWN_MS", "900")
        .env("DEKIDE_OPENAI_COMPAT_ENDPOINT", backup)
        .env("DEKIDE_FALLBACK_PROVIDERS", "openai_compat")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |id: u32, name: &str, args: Value| {
        let msg = json!({"jsonrpc":"2.0","id":id,"method":"tools/call","params":{"name":name,"arguments":args}});
        writeln!(child.stdin.as_mut().unwrap(), "{msg}").unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let res: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(res["result"]["isError"], true, "{res}");
        serde_json::from_str::<Value>(res["result"]["content"][0]["text"].as_str().unwrap())
            .unwrap()
    };
    for i in 1..=3 {
        if i == 3 {
            std::thread::sleep(Duration::from_millis(950));
        }
        let r = rpc(
            i,
            "dekide_route",
            json!({"input":"review it","require_calibrated":true}),
        );
        assert_eq!(r["calibration"], "uncalibrated");
        assert_eq!(r["action"], "suggest");
        assert_eq!(r["top_candidate"], "review");
        assert_eq!(r["provider_used"], "openai_compat");
        let reason = r["fallback_reason"].as_str().unwrap();
        assert_eq!(reason.contains("circuit_open"), i == 2, "{reason}");
        if i != 2 {
            assert!(reason.contains("HTTP"))
        }
    }
    fs::write(dir.0.join("config.json"),r#"{"providers":{"new_lab":{"endpoint":"http://localhost:9000/v1","model":"test","no_auth":true}}}"#).unwrap();
    let rows = rpc(4, "dekide_providers", json!({}));
    let custom = rows["providers"].as_array().unwrap().last().unwrap();
    assert_eq!(custom["name"], "new_lab");
    assert_eq!(custom["isLocal"], true);
    assert_eq!(custom["requiresAuth"], false);
    assert_eq!(worker.join().unwrap().len(), 3);
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
}

#[test]
fn hook_logs_privacy_fallback_and_suppresses_uncalibrated_action() {
    let dir = TempDir::new();
    let (backup, worker) = mock(vec![(200, "", route())]);
    let mut spec = load_policy("route-skill").unwrap();
    spec.require_calibrated = true;
    fs::create_dir(dir.0.join("policies")).unwrap();
    fs::write(
        dir.0.join("policies/route-skill.dekide.json"),
        json!(spec).to_string(),
    )
    .unwrap();
    let log = dir.0.join("hook.jsonl");
    let mut child = cli(&dir)
        .args([
            "hook",
            "agent-route",
            "--provider",
            "gemini",
            "--mode",
            "active",
            "--log",
        ])
        .arg(&log)
        .env("DEKIDE_FALLBACK_PROVIDERS", "llama_cpp")
        .env("DEKIDE_LLAMA_CPP_ENDPOINT", backup)
        .env("GEMINI_API_KEY", "private-token")
        .env("DEKIDE_GEMINI_ENDPOINT", closed_endpoint())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let payload =
        json!({"hook_event_name":"UserPromptSubmit","cwd":dir.0,"prompt":"review private-token"});
    writeln!(child.stdin.take().unwrap(), "{payload}").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success() && out.stdout.is_empty());
    let text = fs::read_to_string(log).unwrap();
    assert!(!text.contains("private-token"));
    let entry: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(entry["provider"], "llama_cpp", "{entry}");
    assert_eq!(entry["verdict"], "abstain");
    assert_eq!(entry["calibration"], "uncalibrated");
    assert!(
        entry["fallback_reason"]
            .as_str()
            .unwrap()
            .contains("privacy_blocked")
    );
    assert_eq!(worker.join().unwrap().len(), 1);
}

#[test]
fn quota_errors_fail_over_but_access_denials_stop() {
    let dir = TempDir::new();
    let secret = "test-private-credential";
    let (endpoint, worker) = mock(vec![
        (403, "", json!({"error":{"message":"permission denied"}})),
        (
            403,
            "",
            json!({"error":{"code":"RATE_LIMIT_EXCEEDED","message":secret}}),
        ),
    ]);
    let (local, backup) = mock(vec![(200, "", simple())]);
    let c = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &endpoint),
            ("DEKIDE_LLAMA_CPP_ENDPOINT", &local),
            ("GEMINI_API_KEY", secret),
            ("DEKIDE_FALLBACK_PROVIDERS", "llama_cpp"),
        ],
    );
    let mut req = request("gemini");
    req.questions = policy().questions;
    assert!(matches!(
        c.decide(&req),
        Err(DecisionError::Api { status: 403, .. })
    ));
    let result = c.decide(&req).unwrap();
    let reason = result.fallback_reason.unwrap();
    assert!(reason.contains("RATE_LIMIT_EXCEEDED"));
    assert!(!reason.contains(secret));
    assert_eq!(worker.join().unwrap().len(), 2);
    assert_eq!(backup.join().unwrap().len(), 1);
}

#[test]
fn reject_box_and_ignore_unrelated_logprobs() {
    let dir = TempDir::new();
    let mut response = simple();
    response["choices"][0]["logprobs"] = json!({"content":[{"token":"true","top_logprobs":[{"token":"true","logprob":-0.1},{"token":"false","logprob":-2.0}]}]});
    let (endpoint, worker) = mock(vec![(200, "", response)]);
    let url = format!("{endpoint}/chat/completions");
    let c = client(&dir, &[("DEKIDE_OPENAI_COMPAT_ENDPOINT", &url)]);
    let mut req = request("openai_compat");
    req.questions.insert(
        "bounds".into(),
        Question::Box {
            instructions: "locate".into(),
            criteria: None,
        },
    );
    assert!(matches!(c.decide(&req), Err(DecisionError::Invalid(_))));
    req.questions = policy().questions;
    req.input = DecisionInput::Json(json!({"description":"test"}));
    let res = c.decide(&req).unwrap();
    assert_eq!(res.calibration, Calibration::Uncalibrated);
    let seen = worker.join().unwrap();
    assert!(seen[0].line.starts_with("POST /decide/chat/completions "));
    assert_eq!(
        seen[0].body["messages"][1]["content"],
        r#"{"description":"test"}"#
    );
}

#[test]
fn identical_tokens_use_each_questions_own_offsets() {
    let dir = TempDir::new();
    let mut raw = chat(r#"{"second":{"answer":true},"first":{"answer":true}}"#);
    let token = |p: f64| {
        json!({"token":"true","top_logprobs":[
            {"token":"true","logprob":p.ln()},
            {"token":"false","logprob":(1.0-p).ln()}
        ]})
    };
    raw["choices"][0]["logprobs"]["content"] = json!([
        {"token":"{\"second\":{\"answer\":"},token(0.7),
        {"token":"},\"first\":{\"answer\":"},token(0.9),{"token":"}}"}
    ]);
    let (url, worker) = mock(vec![(200, "", raw)]);
    let c = client(&dir, &[("DEKIDE_LLAMA_CPP_ENDPOINT", &url)]);
    let mut req = request("llama_cpp");
    let q = policy().questions["ok"].clone();
    req.questions = BTreeMap::from([("first".into(), q.clone()), ("second".into(), q)]);
    let res = c.decide(&req).unwrap();
    assert_eq!(res.calibration, Calibration::Logprobs);
    assert!((res.answers["first"].confidence() - 0.9).abs() < 1e-8);
    assert!((res.answers["second"].confidence() - 0.7).abs() < 1e-8);
    assert_eq!(worker.join().unwrap().len(), 1);
}

#[test]
fn unknown_fallback_name_does_not_block_primary_and_provider_remove_prunes_fallbacks() {
    let dir = TempDir::new();
    let (ok_url, ok_worker) = mock(vec![(200, "", simple()), (200, "", simple())]);
    let (fail_url, fail_worker) = mock(vec![(429, "", json!({"error":{"message":"rate limit"}}))]);

    // 1. Healthy primary succeeds cleanly despite an unknown fallback name.
    let c1 = client(
        &dir,
        &[
            ("DEKIDE_LLAMA_CPP_ENDPOINT", &ok_url),
            ("DEKIDE_FALLBACK_PROVIDERS", "olama"),
        ],
    );
    let mut req1 = request("llama_cpp");
    req1.questions = policy().questions;
    let res1 = c1.decide(&req1).unwrap();
    assert_eq!(res1.provider_used, "llama_cpp");
    assert!(res1.fallback_reason.is_none());

    // 2. Failing primary skips unknown fallback name, records unknown_provider, and reaches llama_cpp.
    let c2 = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", &fail_url),
            ("GEMINI_API_KEY", "test-key"),
            ("DEKIDE_LLAMA_CPP_ENDPOINT", &ok_url),
            ("DEKIDE_FALLBACK_PROVIDERS", "olama,llama_cpp"),
        ],
    );
    let mut req2 = request("gemini");
    req2.questions = policy().questions;
    let res2 = c2.decide(&req2).unwrap();
    assert_eq!(res2.provider_used, "llama_cpp");
    let reason = res2.fallback_reason.unwrap();
    assert!(
        reason.contains("429") && reason.contains("olama: unknown_provider"),
        "{reason}"
    );
    assert_eq!(fail_worker.join().unwrap().len(), 1);
    assert_eq!(ok_worker.join().unwrap().len(), 2);

    // 3. `dekide provider remove` prunes the removed provider from saved fallback_providers.
    let add = cli(&dir)
        .args([
            "provider",
            "add",
            "lab",
            "--endpoint",
            "http://127.0.0.1:8000/v1",
            "--model",
            "local",
            "--no-auth",
        ])
        .output()
        .unwrap();
    assert!(add.status.success());
    let set_fb = cli(&dir)
        .args(["config", "set", "fallback-providers", "lab,llama_cpp"])
        .output()
        .unwrap();
    assert!(set_fb.status.success());
    let rm = cli(&dir).args(["provider", "rm", "lab"]).output().unwrap();
    assert!(rm.status.success());
    let saved = load_user_config(&dir.0).unwrap();
    assert_eq!(saved.fallback_providers, Some(vec!["llama_cpp".into()]));

    // 4. `auto` is rejected in fallback-providers.
    let bad_fb = cli(&dir)
        .args(["config", "set", "fallback-providers", "auto"])
        .output()
        .unwrap();
    assert!(!bad_fb.status.success());
}

#[test]
fn single_provider_mcp_never_locks_out_and_endpoint_change_clears_breaker() {
    // 1. Single provider with no fallbacks: transient 503 on call 1 does NOT trip circuit_open on call 2.
    let dir = TempDir::new();
    let (url, worker) = mock(vec![
        (503, "", json!({"error":{"message":"overloaded"}})),
        (503, "", json!({"error":{"message":"overloaded"}})),
        (503, "", json!({"error":{"message":"overloaded"}})),
        (200, "", route()),
    ]);
    let mut child = cli(&dir)
        .arg("mcp")
        .env("DEKIDE_PROVIDER", "llama_cpp")
        .env("DEKIDE_LLAMA_CPP_ENDPOINT", &url)
        .env("DEKIDE_CIRCUIT_BREAKER_COOLDOWN_MS", "30000")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut call_raw = |id: u32| -> Value {
        let msg = json!({
            "jsonrpc":"2.0",
            "id":id,
            "method":"tools/call",
            "params":{"name":"dekide_route","arguments":{"input":"review it"}}
        });
        writeln!(child.stdin.as_mut().unwrap(), "{msg}").unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    };
    let first = call_raw(1);
    assert_eq!(first["result"]["isError"], true);
    let err_text = first["result"]["content"][0]["text"].as_str().unwrap();
    assert!(err_text.contains("503"), "{err_text}");
    let second = call_raw(2);
    assert_ne!(
        second["result"]["isError"], true,
        "single provider must not lock out with circuit_open: {second}"
    );
    drop(child.stdin.take());
    assert!(child.wait().unwrap().success());
    assert_eq!(worker.join().unwrap().len(), 4);

    // 2. Endpoint change via config.json reload clears stale breaker cooldown immediately.
    let dir2 = TempDir::new();
    let (backup_url, backup_worker) = mock(vec![(200, "", route())]);
    let (new_primary_url, new_primary_worker) = mock(vec![(200, "", route())]);
    save_user_config(
        &dir2.0,
        &SavedConfig {
            provider: Some("llama_cpp".into()),
            llama_cpp_endpoint: Some(closed_endpoint()),
            openai_compat_endpoint: Some(backup_url),
            fallback_providers: Some(vec!["openai_compat".into()]),
            timeout_ms: Some(500),
            circuit_breaker_cooldown_ms: Some(30_000),
            ..Default::default()
        },
    )
    .unwrap();
    let mut child2 = cli(&dir2)
        .arg("mcp")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader2 = BufReader::new(child2.stdout.take().unwrap());
    let mut call2 = |id: u32| -> Value {
        let msg = json!({
            "jsonrpc":"2.0",
            "id":id,
            "method":"tools/call",
            "params":{"name":"dekide_route","arguments":{"input":"review it"}}
        });
        writeln!(child2.stdin.as_mut().unwrap(), "{msg}").unwrap();
        let mut line = String::new();
        reader2.read_line(&mut line).unwrap();
        let res: Value = serde_json::from_str(&line).unwrap();
        assert_ne!(res["result"]["isError"], true, "{res}");
        serde_json::from_str(res["result"]["content"][0]["text"].as_str().unwrap()).unwrap()
    };
    let r1 = call2(1);
    assert_eq!(r1["provider_used"], "openai_compat");
    let mut updated = load_user_config(&dir2.0).unwrap();
    updated.llama_cpp_endpoint = Some(new_primary_url);
    save_user_config(&dir2.0, &updated).unwrap();
    let r2 = call2(2);
    assert_eq!(r2["provider_used"], "llama_cpp");
    assert!(r2.get("fallback_reason").is_none());
    drop(child2.stdin.take());
    assert!(child2.wait().unwrap().success());
    assert_eq!(backup_worker.join().unwrap().len(), 1);
    assert_eq!(new_primary_worker.join().unwrap().len(), 1);
}

#[test]
fn gemini_flash_lite_retries_without_logprobs_on_400() {
    let dir = TempDir::new();
    let reply = json!({"candidates":[{"content":{"parts":[{"text":r#"{"answers":{"ok":{"answer":true}}}"#}]}}]});
    let (url, worker) = mock(vec![
        (400, "", json!({"error":{"message":"logprobs unsupported"}})),
        (200, "", reply),
    ]);
    let c = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_FLASH_LITE_ENDPOINT", &url),
            ("GEMINI_API_KEY", "test-credential"),
        ],
    );
    let mut req = request("gemini-flash-lite");
    req.questions = policy().questions;
    let res = c.decide(&req).unwrap();
    assert_eq!(res.calibration, Calibration::Uncalibrated);
    assert!(matches!(res.answers["ok"], Answer::Noul { noul: 1.0, .. }));
    let seen = worker.join().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].body["generationConfig"]["responseLogprobs"], true);
    assert!(
        seen[1].body["generationConfig"]
            .get("responseLogprobs")
            .is_none()
    );
    assert!(seen[1].body["generationConfig"].get("logprobs").is_none());
}
