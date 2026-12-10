mod common;
use common::{TempDir, mock};
use dekide::*;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    sync::{Arc, Mutex},
    time::Duration,
};

fn client(dir: &TempDir, env: &[(&str, &str)]) -> DecisionClient {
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
fn request(provider: &str, input: Value, questions: Value) -> DecisionRequest {
    serde_json::from_value(json!({"provider":provider,"input":input,"questions":questions}))
        .unwrap()
}
fn question() -> Value {
    json!({"ok":{"type":"noul","instructions":"Is it ready?"}})
}
fn success() -> Value {
    json!({"answers":{"ok":{"type":"noul","noul":0.75,"confidence":0.75}}})
}

#[test]
fn gemini_posts_multimodal_and_normalizes_usage() {
    let dir = TempDir::new();
    let raw = json!({"answers":{"ok":{"type":"noul","noul":0.8,"confidence":0.8},"level":{"type":"score","score":0.9,"confidence":0.9,"probabilities":{"0":0.1,"1":0.9},"legend":{"0":"a","1":"b"}},"route":{"type":"choice","choice":"a","confidence":0.8,"probabilities":{"a":0.8,"b":0.2}}},"usage":{"total_input_tokens":10,"total_output_tokens":0,"input_tokens_by_modality":[{"modality":"image","tokens":10}]}});
    let (url, worker) = mock(vec![(200, "", raw.clone())]);
    let c = client(&dir, &[("DEKIDE_GEMINI_ENDPOINT", &url)]);
    let input = json!([{"type":"text","text":"Inspect"},{"type":"image","mime_type":"image/png","data":"AQI="},{"type":"document","mime_type":"application/pdf","url":"https://example.org/doc"},{"type":"video","mime_type":"video/mp4","data":"YQ=="},{"type":"audio","mime_type":"audio/wav","data":"YQ=="}]);
    let req = request(
        "gemini",
        input.clone(),
        json!({"ok":question()["ok"],"level":{"type":"score","instructions":"Level?","criteria":["a","b"]},"route":{"type":"choice","instructions":"Route?","criteria":{"a":"First","b":"Second"}}}),
    );
    let res = c.decide_with_key(&req, Some("dummy")).unwrap();
    let seen = worker.join().unwrap().remove(0);
    assert_eq!(seen.line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen.headers["x-goog-api-key"], "dummy");
    let mut wire_input = input;
    let url = wire_input[2]
        .as_object_mut()
        .unwrap()
        .remove("url")
        .unwrap();
    wire_input[2]["uri"] = url;
    assert_eq!(
        seen.body,
        json!({"model":"gemini-decision-1","input":wire_input,"questions":req.questions})
    );
    assert_eq!(res.usage.input_tokens, 10);
    assert_eq!(res.usage.output_tokens, 0);
    assert!(!res.usage.output_billed);
    assert_eq!(
        res.usage.by_modality,
        raw["usage"]["input_tokens_by_modality"]
            .as_array()
            .unwrap()
            .clone()
    );
    assert_eq!(serde_json::to_value(res.answers).unwrap(), raw["answers"]);
}

#[test]
fn typesafe_posts_state_and_normalizes_box_and_noul() {
    let dir = TempDir::new();
    let (url, worker) = mock(vec![(
        200,
        "",
        json!({"model":"jev-resolved","answers":{"ok":{"type":"noul","noul":0.12},"area":{"type":"box","box":[0,1,2,3],"confidence":0.7}},"usage":{"input_tokens":4,"output_tokens":17}}),
    )]);
    let c = client(
        &dir,
        &[
            ("DEKIDE_TYPESAFE_ENDPOINT", &url),
            ("TYPESAFE_API_KEY", "dummy"),
        ],
    );
    let mut req = request(
        "auto",
        json!({"message":"ready"}),
        json!({"ok":question()["ok"],"area":{"type":"box","instructions":"Locate item"}}),
    );
    req.long_context = true;
    let res = c.decide(&req).unwrap();
    let seen = worker.join().unwrap().remove(0);
    assert_eq!(seen.headers["authorization"], "Bearer dummy");
    assert_eq!(seen.headers["typesafe-danger-zone-long-context"], "true");
    assert_eq!(seen.body["state"], json!({"message":"ready"}));
    assert_eq!(seen.body["model"], "jev-latest");
    assert_eq!(res.model, "jev-resolved");
    assert_eq!(res.answers["ok"].confidence(), 0.88);
    assert_eq!(
        serde_json::to_value(&res.answers["area"]).unwrap()["box"],
        json!([0, 1, 2, 3])
    );
    assert_eq!(res.usage.output_tokens, 17);
    assert!(!res.usage.output_billed);
}

#[test]
fn transient_statuses_retry_with_bounded_delays() {
    let dir = TempDir::new();
    for (status, header, expected) in [
        (408, "", 500),
        (429, "Retry-After: 3\r\n", 3000),
        (500, "", 500),
        (502, "", 500),
        (503, "Retry-After: Thu, 31 Dec 2099 23:59:59 GMT\r\n", 30000),
        (504, "", 500),
        (529, "Retry-After: 90\r\n", 30000),
    ] {
        let (url, server) = mock(vec![(status, header, json!({})), (200, "", success())]);
        let mut c = client(&dir, &[("DEKIDE_GEMINI_ENDPOINT", &url)]);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let log = calls.clone();
        c.http = c.http.with_sleep(move |d| log.lock().unwrap().push(d));
        c.decide_with_key(
            &request("gemini", json!({"x":1}), question()),
            Some("dummy"),
        )
        .unwrap();
        assert_eq!(*calls.lock().unwrap(), [Duration::from_millis(expected)]);
        let seen = server.join().unwrap();
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].body["input"], r#"{"x":1}"#);
    }
}

#[test]
fn terminal_errors_scrub_body_and_keep_safety_code() {
    let dir = TempDir::new();
    for (status, code) in [
        (400, "safety"),
        (400, "prohibited_content"),
        (401, "auth"),
        (403, "forbidden"),
        (422, "invalid"),
    ] {
        let key = "sample-credential";
        let (url, worker) = mock(vec![(
            status,
            "",
            json!({"error":{"code":code,"message":format!("echo: {key}")}}),
        )]);
        let mut c = client(&dir, &[("DEKIDE_GEMINI_ENDPOINT", &url)]);
        c.http = c.http.with_sleep(|_| panic!("unexpected retry"));
        let err = c
            .decide_with_key(&request("gemini", json!("hello"), question()), Some(key))
            .unwrap_err();
        assert!(!format!("{err} {err:?}").contains(key));
        assert!(
            matches!(err,DecisionError::Api {status:s,code:Some(ref value),..} if s==status && value==code)
        );
        assert_eq!(worker.join().unwrap().len(), 1);
    }
}

#[test]
fn rejects_invalid_questions_before_http() {
    let dir = TempDir::new();
    let c = client(
        &dir,
        &[
            ("DEKIDE_GEMINI_ENDPOINT", "http://127.0.0.1:1"),
            ("DEKIDE_TYPESAFE_ENDPOINT", "http://127.0.0.1:1"),
        ],
    );
    let large: BTreeMap<_, _> = (0..1001)
        .map(|i| (i.to_string(), question()["ok"].clone()))
        .collect();
    for (p, qs) in [
        ("gemini", json!({})),
        ("gemini", json!(large)),
        ("gemini", json!({"bad.key":question()["ok"]})),
        ("gemini", json!({"b":{"type":"box","instructions":"find"}})),
        (
            "gemini",
            json!({"s":{"type":"score","criteria":["x"," "],"instructions":"score"}}),
        ),
        (
            "gemini",
            json!({"s":{"type":"score","criteria":vec!["x";256],"instructions":"score"}}),
        ),
        (
            "typesafe",
            json!({"c":{"type":"choice","criteria":{"a":"a"},"instructions":"pick"}}),
        ),
        ("typesafe", json!({"ok":{"type":"noul","instructions":" "}})),
    ] {
        assert!(matches!(
            c.decide_with_key(&request(p, json!("text"), qs), Some("dummy")),
            Err(DecisionError::Invalid(_))
        ));
    }
}

#[test]
fn configuration_precedence_and_secret_hygiene() {
    let dir = TempDir::new();
    fs::write(
        dir.0.join("dekide.env"),
        "DEKIDE_TIMEOUT_MS=123\nDEKIDE_PROVIDER='typesafe'\nDEKIDE_GEMINI_MODEL=file-model\n",
    )
    .unwrap();
    fs::write(dir.0.join("gemini.key"), "file-value\n").unwrap();
    let path = dir.0.to_str().unwrap();
    let c = client(
        &dir,
        &[
            ("DEKIDE_KEY_DIR", path),
            ("DEKIDE_PROVIDER", "gemini"),
            ("GEMINI_API_KEY", "env-value"),
            ("GOOGLE_API_KEY", "fallback-value"),
        ],
    );
    assert_eq!(c.config.provider, "gemini");
    assert_eq!(c.config.timeout_ms, 123);
    let p = c.registry.get("gemini").unwrap();
    for (opt, expected) in [
        (Some("explicit-value"), "explicit-value"),
        (None, "env-value"),
    ] {
        let key = c.config.resolve_api_key(p, opt).unwrap().unwrap();
        assert_eq!(key.expose(), expected);
        assert!(!format!("{key:?} {:?}", c.config).contains(expected));
    }
    let c = client(&dir, &[("DEKIDE_KEY_DIR", path)]);
    assert_eq!(
        c.config.resolve_api_key(p, None).unwrap().unwrap().expose(),
        "file-value"
    );
    let secrets = [
        "known",
        "AIza01234567890123456789",
        "sk-1234567890123456",
        "ghp_12345678901234567890",
        "opaque_token",
    ];
    let clean = scrub_secrets(
        &format!("{} Bearer opaque_token", secrets[..4].join(" ")),
        &["known"],
    );
    assert!(secrets.iter().all(|s| !clean.contains(s)));
}

#[test]
fn decision_patterns_use_probability_confidence_and_level() {
    let scope = Answer::Noul {
        noul: 0.2,
        confidence: 0.8,
    };
    let choice: Answer =
        serde_json::from_value(json!({"type":"choice","choice":"a","confidence":0.72})).unwrap();
    assert_eq!(gate(&choice, 0.72).action, "act");
    assert_eq!(gate(&choice, 0.75).action, "escalate");
    assert_eq!(
        companion_choice(&scope, &choice, &Default::default())
            .unwrap()
            .action,
        "out_of_scope"
    );
    let score:Answer=serde_json::from_value(json!({"type":"score","score":1.5,"confidence":0.8,"probabilities":{"0":0.1,"1":0.1,"2":0.8},"legend":{"2":"high","1":"mid","0":"low"}})).unwrap();
    assert_eq!(
        top_score_level(&score).unwrap().label.as_deref(),
        Some("high")
    );
    let mix = weighted_score(
        &[("s".into(), scope), ("r".into(), score)].into(),
        &[("r".into(), 1.0), ("s".into(), 1.0)].into(),
    )
    .unwrap();
    assert_eq!(mix.score, (0.2 + 0.75) / 2.0);
}

#[test]
fn typesafe_image_placeholder_and_unavailable_box_confidence() {
    let dir = TempDir::new();
    let raw = json!({"answers":{"area":{"type":"box","box":{"left":0.2,"right":0.8,"top":0.1,"bottom":0.5},"confidence":null}}});
    let (url, server) = mock(vec![(200, "", raw)]);
    let c = client(&dir, &[("DEKIDE_TYPESAFE_ENDPOINT", &url)]);
    let req = request(
        "typesafe",
        json!([{"type":"text","text":"__dekide_image_0__"},{"type":"image","media_type":"image/png","data":"AQI="}]),
        json!({"area":{"type":"box","instructions":"Locate item"}}),
    );
    let res = c.decide_with_key(&req, Some("dummy")).unwrap();
    assert_eq!(res.answers["area"].confidence(), 0.0);
    let seen = server.join().unwrap().remove(0);
    assert_eq!(seen.headers["typesafe-danger-zone-images"], "true");
    assert!(
        !seen
            .headers
            .contains_key("typesafe-danger-zone-long-context")
    );
    let token = seen.body["state"][1].as_str().unwrap();
    assert_ne!(token, "__dekide_image_0__");
    assert_eq!(
        seen.body["assets"][token],
        json!({"type":"image","format":"png","data_base64":"AQI="})
    );
}

#[test]
fn incomplete_or_invalid_success_responses_are_errors() {
    for raw in [
        json!({}),
        json!({"answers":{}}),
        json!({"answers":{"ok":{"type":"noul","noul":1.5}}}),
        json!({"answers":{"ok":{"type":"choice","choice":"a","confidence":0.5}}}),
    ] {
        let dir = TempDir::new();
        let (url, worker) = mock(vec![(200, "", raw)]);
        let c = client(&dir, &[("DEKIDE_GEMINI_ENDPOINT", &url)]);
        assert!(matches!(
            c.decide_with_key(&request("gemini", json!("text"), question()), Some("dummy")),
            Err(DecisionError::Invalid(_))
        ));
        worker.join().unwrap();
    }
}

#[test]
fn configured_custom_provider_dispatches_and_scrubs_errors() {
    struct Custom;
    impl DecisionProvider for Custom {
        fn name(&self) -> &str {
            "custom"
        }
        fn default_model(&self) -> &str {
            "demo"
        }
        fn env_vars(&self) -> &[&str] {
            &["CUSTOM_KEY"]
        }
        fn decide(
            &self,
            call: &ProviderCall<'_>,
            _: &HttpTransport,
        ) -> Result<DecisionResponse, DecisionError> {
            assert_eq!(call.model, "demo");
            Err(DecisionError::Transport(format!(
                "custom test failure {}",
                call.key()
            )))
        }
    }
    let dir = TempDir::new();
    let mut c = client(&dir, &[("CUSTOM_KEY", "dummy-custom-credential")]);
    c.registry.register(Arc::new(Custom)).unwrap();
    let err = c
        .decide(&request("auto", json!("text"), question()))
        .unwrap_err();
    assert!(err.to_string().contains("custom test failure"));
    assert!(!format!("{err:?}").contains("dummy-custom-credential"));
}
