mod common;
use common::{TempDir, mock};
use serde_json::{Value, json};
use std::{fs, process::Command};

fn cli(dir: &TempDir, args: &[&str], endpoint: Option<&str>) -> Value {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_dekide"));
    cmd.current_dir(&dir.0)
        .args(args)
        .env("DEKIDE_PROVIDER", "auto")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env_remove("DEKIDE_GEMINI_MODEL")
        .env_remove("TYPESAFE_API_KEY")
        .env_remove("GOOGLE_API_KEY");
    if let Some(url) = endpoint {
        cmd.env("DEKIDE_GEMINI_ENDPOINT", url);
    }
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(!String::from_utf8_lossy(&result.stdout).contains("local-test-credential"));
    serde_json::from_slice(&result.stdout).unwrap()
}
#[test]
fn offline_commands_work_from_empty_directory() {
    let dir = TempDir::new();
    let providers = cli(&dir, &["providers"], None);
    assert_eq!(providers["providers"][0]["name"], "gemini");
    assert_eq!(providers["providers"][0]["keySource"], "env:GEMINI_API_KEY");
    assert_eq!(providers["providers"][1]["name"], "typesafe");
    let presets = cli(&dir, &["presets"], None);
    let names: Vec<_> = presets["presets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        names,
        [
            "classify-item",
            "gate-review",
            "route-skill",
            "triage-thread"
        ]
    );
    assert_eq!(cli(&dir, &["doctor"], None)["defaultProvider"], "auto");
}
#[test]
fn decide_sends_inline_files_and_local_presets() {
    let dir = TempDir::new();
    let spec = json!({"questions":{"ok":{"type":"noul","instructions":"Is it ready?"}}});
    fs::write(dir.0.join("spec.json"), spec.to_string()).unwrap();
    fs::create_dir(dir.0.join("presets")).unwrap();
    fs::write(dir.0.join("presets/custom.json"), spec.to_string()).unwrap();
    fs::write(dir.0.join("description.txt"), "check it").unwrap();
    for (flag, file, kind, mime) in [
        ("--image", "photo.PNG", "image", "image/png"),
        ("--file", "sample.pdf", "document", "application/pdf"),
        ("--file", "photo.jpg", "image", "image/jpeg"),
    ] {
        fs::write(dir.0.join(file), [1, 2]).unwrap();
        let raw = json!({"answers":{"ok":{"type":"noul","noul":0.8}}});
        let (url, worker) = mock(vec![(200, "", raw.clone()), (200, "", raw.clone())]);
        let res = cli(
            &dir,
            &[
                "decide",
                "--spec",
                "spec.json",
                "--input",
                "@description.txt",
                flag,
                file,
                "--raw",
            ],
            Some(&url),
        );
        assert_eq!(res["raw"], raw);
        let preset = cli(&dir, &["preset", "custom", "--input", "text"], Some(&url));
        assert!(preset.get("raw").is_none());
        let seen = worker.join().unwrap();
        assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
        assert_eq!(seen[0].headers["x-goog-api-key"], "local-test-credential");
        assert_eq!(
            seen[0].body["input"],
            json!([{"type":"text","text":"check it"},{"type":kind,"mime_type":mime,"data":"AQI="}])
        );
    }
}

#[test]
fn raw_response_and_debug_diagnostics_redact_echoed_key() {
    let dir = TempDir::new();
    fs::write(
        dir.0.join("spec.json"),
        json!({"state":"hello","questions":{"ok":{"type":"noul","instructions":"OK?"}}})
            .to_string(),
    )
    .unwrap();
    let (url, worker) = mock(vec![(
        200,
        "",
        json!({"answers":{"ok":{"type":"noul","noul":0.5}},"echo":"local-test-credential"}),
    )]);
    let out = cli(
        &dir,
        &["decide", "--spec", "spec.json", "--raw"],
        Some(&url),
    );
    assert_eq!(out["raw"]["echo"], "[REDACTED]");
    worker.join().unwrap();
}

#[test]
fn live_doctor_and_embedded_preset_use_configured_model() {
    let dir = TempDir::new();
    fs::write(dir.0.join("dekide.env"), "DEKIDE_GEMINI_MODEL=from-file").unwrap();
    let questions = &serde_json::from_str::<Value>(include_str!("../presets/gate-review.json"))
        .unwrap()["questions"];
    let mut answers = serde_json::Map::new();
    for (name, q) in questions.as_object().unwrap() {
        let answer = match q["type"].as_str().unwrap() {
            "choice" => {
                json!({"type":"choice","choice":q["criteria"].as_object().unwrap().keys().next().unwrap(),"confidence":0.8})
            }
            "score" => json!({"type":"score","score":0.0,"confidence":0.8}),
            _ => json!({"type":"noul","noul":0.8}),
        };
        answers.insert(name.clone(), answer);
    }
    let (url, server) = mock(vec![
        (
            200,
            "",
            json!({"answers":{"is_bug":{"type":"noul","noul":0.8}}}),
        ),
        (200, "", json!({"answers":answers})),
    ]);
    let report = cli(
        &dir,
        &["doctor", "--live", "--provider", "gemini"],
        Some(&url),
    );
    assert_eq!(report["liveCheck"]["model"], "from-file");
    let result = cli(
        &dir,
        &[
            "preset",
            "gate-review",
            "--input",
            "review",
            "--model",
            "override",
        ],
        Some(&url),
    );
    assert_eq!(result["model"], "override");
    assert_eq!(server.join().unwrap()[1].body["questions"], *questions);
}
