mod common;

use common::{TempDir, mock};
use serde_json::{Value, json};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

struct McpChild {
    child: Child,
    stdin: Option<ChildStdin>,
    stdout: BufReader<ChildStdout>,
}

impl McpChild {
    fn spawn(dir: &TempDir, env: &[(&str, &str)]) -> Self {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_dekide"));
        cmd.current_dir(&dir.0)
            .arg("mcp")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("DEKIDE_PROVIDER", "auto")
            .env("DEKIDE_KEY_DIR", &dir.0)
            .env_remove("DEKIDE_GEMINI_MODEL")
            .env_remove("DEKIDE_GEMINI_ENDPOINT")
            .env_remove("DEKIDE_TYPESAFE_MODEL")
            .env_remove("DEKIDE_TYPESAFE_ENDPOINT")
            .env_remove("GEMINI_API_KEY")
            .env_remove("GOOGLE_API_KEY")
            .env_remove("TYPESAFE_API_KEY")
            .env_remove("DEKIDE_PAID_TIER")
            .env_remove("DEKIDE_ALLOW_PRIVATE")
            .env_remove("DEKIDE_PUBLIC_REPOS");
        for &(k, v) in env {
            cmd.env(k, v);
        }
        let mut child = cmd.spawn().expect("spawn dekide mcp");
        let stdin = child.stdin.take().expect("stdin pipe");
        let stdout = BufReader::new(child.stdout.take().expect("stdout pipe"));
        Self {
            child,
            stdin: Some(stdin),
            stdout,
        }
    }

    fn send_raw(&mut self, raw: &str) {
        let stdin = self.stdin.as_mut().expect("stdin open");
        stdin.write_all(raw.as_bytes()).expect("write stdin");
        stdin.flush().expect("flush stdin");
    }

    fn send_json(&mut self, msg: &Value) {
        let mut line = serde_json::to_string(msg).expect("serialize request");
        line.push('\n');
        self.send_raw(&line);
    }

    fn send_framed(&mut self, msg: &Value) {
        let body = serde_json::to_string(msg).expect("serialize framed request");
        let frame = format!("Content-Length: {}\r\n\r\n{body}", body.len());
        self.send_raw(&frame);
    }

    fn read_response(&mut self) -> Value {
        let mut line = String::new();
        let n = self.stdout.read_line(&mut line).expect("read stdout line");
        assert!(n > 0, "unexpected EOF waiting for JSON-RPC response");
        serde_json::from_str(&line).unwrap_or_else(|e| {
            panic!("stdout line was not valid JSON-RPC 2.0 ({e}): {line:?}");
        })
    }

    fn finish(mut self) -> (i32, String, String) {
        drop(self.stdin.take());
        let mut trailing_stdout = String::new();
        let _ = std::io::Read::read_to_string(&mut self.stdout, &mut trailing_stdout);
        let output = self.child.wait_with_output().expect("wait dekide mcp");
        let code = output.status.code().unwrap_or(-1);
        let stderr = String::from_utf8_lossy(&output.stderr).into_owned();
        (code, trailing_stdout, stderr)
    }
}

fn parse_tool_payload(resp: &Value) -> (Value, bool) {
    assert_eq!(resp["jsonrpc"], "2.0");
    assert!(resp.get("error").is_none(), "unexpected RPC error: {resp}");
    let result = &resp["result"];
    let is_error = result["isError"].as_bool().unwrap_or(false);
    let content = result["content"].as_array().expect("content array");
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["type"], "text");
    let text = content[0]["text"].as_str().expect("text content");
    let parsed = serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.to_owned()));
    (parsed, is_error)
}

#[test]
fn handshake_notifications_ping_and_tools_list() {
    let dir = TempDir::new();
    let mut mcp = McpChild::spawn(&dir, &[("GEMINI_API_KEY", "local-test-credential")]);

    // 1. initialize
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "test-client", "version": "0.1.0"}
        }
    }));
    let init = mcp.read_response();
    assert_eq!(init["jsonrpc"], "2.0");
    assert_eq!(init["id"], 1);
    assert!(init["result"]["protocolVersion"].is_string());
    assert!(init["result"]["capabilities"]["tools"].is_object());
    assert_eq!(init["result"]["serverInfo"]["name"], "dekide");
    assert_eq!(
        init["result"]["serverInfo"]["version"],
        env!("CARGO_PKG_VERSION")
    );

    // 2. notifications/initialized (must produce zero output)
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }));
    // Any other notification without id must also stay silent
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/cancelled",
        "params": {"requestId": 999}
    }));

    // 3. ping (next response on stdout must be id 2, proving notifications were silent)
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "ping"
    }));
    let pong = mcp.read_response();
    assert_eq!(pong["id"], 2);
    assert_eq!(pong["result"], json!({}));

    // 4. tools/list
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": "list-1",
        "method": "tools/list"
    }));
    let listed = mcp.read_response();
    assert_eq!(listed["id"], "list-1");
    let tools = listed["result"]["tools"].as_array().expect("tools array");
    let names: Vec<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        names,
        [
            "dekide_decide",
            "dekide_policy",
            "dekide_route",
            "dekide_eval",
            "dekide_providers",
        ]
    );
    for tool in tools {
        assert!(
            !tool["description"].as_str().unwrap_or_default().is_empty(),
            "tool {} missing description",
            tool["name"]
        );
        let schema = &tool["inputSchema"];
        assert_eq!(
            schema["type"], "object",
            "tool {} schema type",
            tool["name"]
        );
        assert!(
            schema["properties"].is_object(),
            "tool {} schema properties",
            tool["name"]
        );
    }

    let (code, trailing, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(
        trailing.is_empty(),
        "unexpected trailing stdout: {trailing:?}"
    );
    assert!(stderr.is_empty(), "unexpected stderr: {stderr:?}");
}

#[test]
fn accepts_content_length_framed_messages() {
    let dir = TempDir::new();
    let mut mcp = McpChild::spawn(&dir, &[]);

    mcp.send_framed(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "ping"
    }));
    let resp = mcp.read_response();
    assert_eq!(resp["id"], 10);
    assert_eq!(resp["result"], json!({}));

    let (code, trailing, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(trailing.is_empty());
}

#[test]
fn tools_call_providers_decide_policy_route_and_eval() {
    let dir = TempDir::new();
    let img_path = dir.0.join("screen.png");
    fs::write(&img_path, [137u8, 80, 78, 71, 13, 10, 26, 10]).unwrap();

    let dataset_path = dir.0.join("cases.jsonl");
    fs::write(
        &dataset_path,
        format!(
            "{}\n{}\n",
            json!({"id":"d1","input":"Implements all acceptance criteria with tests.","label":true,"expected_verdict":"accept"}),
            json!({"id":"d2","input":"Skips required auth check.","label":false,"expected_verdict":"reject"})
        ),
    )
    .unwrap();

    let replies = vec![
        // 1. dekide_decide
        (
            200,
            "",
            json!({"answers":{"is_bug":{"type":"noul","noul":0.92}}}),
        ),
        // 2. dekide_policy (spec-compliance with allow_private)
        (
            200,
            "",
            json!({"answers":{
                "meets_all_criteria":{"type":"noul","noul":0.95},
                "has_missing_requirement":{"type":"noul","noul":0.05},
                "introduces_regression_risk":{"type":"noul","noul":0.05}
            }}),
        ),
        // 3. dekide_policy (visual-oracle with image_path)
        (
            200,
            "",
            json!({"answers":{
                "is_usable":{"type":"noul","noul":0.90},
                "has_clipped_text":{"type":"noul","noul":0.10},
                "has_overlapping_controls":{"type":"noul","noul":0.05},
                "has_unreadable_state":{"type":"noul","noul":0.05}
            }}),
        ),
        // 4. dekide_route -> act
        (
            200,
            "",
            json!({"answers":{
                "needs_specialist":{"type":"noul","noul":0.92},
                "route":{"type":"choice","choice":"diagnose","probabilities":{"diagnose":0.88,"implement":0.12},"confidence":0.88},
                "complexity":{"type":"score","score":2.0,"confidence":0.80}
            }}),
        ),
        // 5. dekide_route -> escalate (low choice confidence)
        (
            200,
            "",
            json!({"answers":{
                "needs_specialist":{"type":"noul","noul":0.85},
                "route":{"type":"choice","choice":"implement","probabilities":{"implement":0.55,"plan":0.45},"confidence":0.55},
                "complexity":{"type":"score","score":1.0,"confidence":0.70}
            }}),
        ),
        // 6. dekide_route -> out_of_scope (low needs_specialist)
        (
            200,
            "",
            json!({"answers":{
                "needs_specialist":{"type":"noul","noul":0.15},
                "route":{"type":"choice","choice":"other","probabilities":{"other":0.90},"confidence":0.90},
                "complexity":{"type":"score","score":0.0,"confidence":0.90}
            }}),
        ),
        // 7 & 8. dekide_eval (inline cases with perturb=true -> 1 case * 2 calls)
        (
            200,
            "",
            json!({"answers":{
                "meets_all_criteria":{"type":"noul","noul":0.92},
                "has_missing_requirement":{"type":"noul","noul":0.08},
                "introduces_regression_risk":{"type":"noul","noul":0.05}
            }}),
        ),
        (
            200,
            "",
            json!({"answers":{
                "meets_all_criteria":{"type":"noul","noul":0.91},
                "has_missing_requirement":{"type":"noul","noul":0.09},
                "introduces_regression_risk":{"type":"noul","noul":0.05}
            }}),
        ),
        // 9 & 10. dekide_eval (dataset path -> 2 cases)
        (
            200,
            "",
            json!({"answers":{
                "meets_all_criteria":{"type":"noul","noul":0.95},
                "has_missing_requirement":{"type":"noul","noul":0.05},
                "introduces_regression_risk":{"type":"noul","noul":0.05}
            }}),
        ),
        (
            200,
            "",
            json!({"answers":{
                "meets_all_criteria":{"type":"noul","noul":0.10},
                "has_missing_requirement":{"type":"noul","noul":0.90},
                "introduces_regression_risk":{"type":"noul","noul":0.85}
            }}),
        ),
    ];

    let (url, worker) = mock(replies);
    let mut mcp = McpChild::spawn(
        &dir,
        &[
            ("GEMINI_API_KEY", "local-test-credential"),
            ("DEKIDE_GEMINI_ENDPOINT", &url),
        ],
    );

    // A. dekide_providers
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "dekide_providers",
            "arguments": {}
        }
    }));
    let (providers, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err);
    assert_eq!(providers["defaultProvider"], "auto");
    let list = providers["providers"].as_array().unwrap();
    assert_eq!(list[0]["name"], "gemini");
    assert_eq!(list[0]["configured"], true);
    assert_eq!(list[0]["keySource"], "env:GEMINI_API_KEY");
    assert_eq!(list[0]["hasFreeTier"], true);
    assert!(!list[0]["privacyNote"].as_str().unwrap().is_empty());
    assert!(list[0]["primitives"].is_array());
    assert!(list[0]["modalities"].is_array());
    assert!(!providers.to_string().contains("local-test-credential"));

    // B. dekide_decide
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "dekide_decide",
            "arguments": {
                "input": "Login returns 500 on valid credentials.",
                "questions": {
                    "is_bug": {"type": "noul", "instructions": "Is this a bug report?"}
                },
                "provider": "gemini",
                "raw": false
            }
        }
    }));
    let (decide_res, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "decide failed: {decide_res}");
    assert_eq!(decide_res["provider"], "gemini");
    assert_eq!(decide_res["answers"]["is_bug"]["noul"], 0.92);
    assert!(decide_res.get("raw").is_none());

    // C1. dekide_policy blocked by privacy guard when allow_private is false on non-git dir
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "dekide_policy",
            "arguments": {
                "policy": "spec-compliance",
                "input": "PR diff text",
                "cwd": dir.0.to_string_lossy()
            }
        }
    }));
    let (blocked_res, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(is_err, "expected privacy guard block, got: {blocked_res}");
    assert!(
        blocked_res
            .as_str()
            .unwrap_or_default()
            .contains("Privacy guard blocked"),
        "unexpected error: {blocked_res}"
    );

    // C2. dekide_policy with allow_private: true
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "dekide_policy",
            "arguments": {
                "policy": "spec-compliance",
                "input": "PR implements all items cleanly.",
                "allow_private": true
            }
        }
    }));
    let (pol_res, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "policy failed: {pol_res}");
    assert_eq!(pol_res["policy"], "spec-compliance");
    assert_eq!(pol_res["verdict"], "accept");

    // C3. dekide_policy with image_path only
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "dekide_policy",
            "arguments": {
                "policy": "visual-oracle",
                "image_path": "screen.png",
                "cwd": dir.0.to_string_lossy(),
                "allow_private": true
            }
        }
    }));
    let (img_pol_res, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "image policy failed: {img_pol_res}");
    assert_eq!(img_pol_res["verdict"], "accept");

    // D1. dekide_route -> act
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "dekide_route",
            "arguments": {
                "input": "Trace why webhook retries stop after HTTP 429."
            }
        }
    }));
    let (route_act, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "route act failed: {route_act}");
    assert_eq!(route_act["action"], "act");
    assert_eq!(route_act["choice"], "diagnose");
    assert!(route_act["top_candidate"].is_null());

    // D2. dekide_route -> escalate
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "dekide_route",
            "arguments": {
                "input": "Maybe refactor or plan something.",
                "choice_threshold": 0.75,
                "fallback": "manual_triage"
            }
        }
    }));
    let (route_esc, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "route escalate failed: {route_esc}");
    assert_eq!(route_esc["action"], "escalate");
    assert_eq!(route_esc["choice"], "manual_triage");
    assert_eq!(route_esc["top_candidate"], "implement");

    // D3. dekide_route -> out_of_scope
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 8,
        "method": "tools/call",
        "params": {
            "name": "dekide_route",
            "arguments": {
                "input": "Good morning, how is the weather?",
                "scope_threshold": 0.6,
                "fallback": "chat"
            }
        }
    }));
    let (route_oos, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "route out_of_scope failed: {route_oos}");
    assert_eq!(route_oos["action"], "out_of_scope");
    assert_eq!(route_oos["choice"], "chat");
    assert!(route_oos["top_candidate"].is_null());

    // E1. dekide_eval with inline cases and perturb=true
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {
            "name": "dekide_eval",
            "arguments": {
                "policy": "spec-compliance",
                "cases": [
                    {
                        "id": "inline-1",
                        "input": "Clean patch covering every requirement.",
                        "label": true,
                        "expected_verdict": "accept"
                    }
                ],
                "perturb": true,
                "seed": 7,
                "bins": 5
            }
        }
    }));
    let (eval_inline, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "eval inline failed: {eval_inline}");
    assert_eq!(eval_inline["policy"], "spec-compliance");
    assert_eq!(eval_inline["total_cases"], 1);
    assert_eq!(eval_inline["perturbation"]["seed"], 7);
    assert_eq!(eval_inline["perturbation"]["flipped_count"], 0);

    // E2. dekide_eval with dataset path
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 10,
        "method": "tools/call",
        "params": {
            "name": "dekide_eval",
            "arguments": {
                "policy": "spec-compliance",
                "dataset": dataset_path.to_string_lossy()
            }
        }
    }));
    let (eval_ds, is_err) = parse_tool_payload(&mcp.read_response());
    assert!(!is_err, "eval dataset failed: {eval_ds}");
    assert_eq!(eval_ds["total_cases"], 2);
    assert_eq!(eval_ds["verdict_accuracy"], 1.0);

    let (code, trailing, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(trailing.is_empty());
    assert!(stderr.is_empty());

    let seen = worker.join().unwrap();
    assert_eq!(seen.len(), 10);
    assert_eq!(seen[0].line.trim(), "POST /decide HTTP/1.1");
    assert_eq!(seen[0].headers["x-goog-api-key"], "local-test-credential");
    // Request index 2 was visual-oracle with screen.png -> verify inline image block sent
    assert_eq!(seen[2].body["input"]["type"], "image");
    assert_eq!(seen[2].body["input"]["mime_type"], "image/png");
}

#[test]
fn json_rpc_error_codes_for_malformed_requests_and_invalid_params() {
    let dir = TempDir::new();
    let mut mcp = McpChild::spawn(&dir, &[]);

    // -32700 Parse error
    mcp.send_raw("{not valid json\n");
    let parse_err = mcp.read_response();
    assert_eq!(parse_err["jsonrpc"], "2.0");
    assert!(parse_err["id"].is_null());
    assert_eq!(parse_err["error"]["code"], -32700);

    // -32600 Invalid Request (non-object)
    mcp.send_raw("[1, 2, 3]\n");
    let inv_req = mcp.read_response();
    assert_eq!(inv_req["error"]["code"], -32600);

    // -32600 Invalid Request (wrong jsonrpc version)
    mcp.send_json(&json!({"jsonrpc": "1.0", "id": 1, "method": "ping"}));
    let bad_ver = mcp.read_response();
    assert_eq!(bad_ver["id"], 1);
    assert_eq!(bad_ver["error"]["code"], -32600);

    // -32601 Method not found
    mcp.send_json(&json!({"jsonrpc": "2.0", "id": 2, "method": "unknown/method"}));
    let no_method = mcp.read_response();
    assert_eq!(no_method["id"], 2);
    assert_eq!(no_method["error"]["code"], -32601);

    // -32602 Invalid params: unknown tool name
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "dekide_nonexistent", "arguments": {}}
    }));
    let unknown_tool = mcp.read_response();
    assert_eq!(unknown_tool["id"], 3);
    assert_eq!(unknown_tool["error"]["code"], -32602);

    // -32602 Invalid params: missing required arguments for dekide_decide
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {"name": "dekide_decide", "arguments": {"input": "only input"}}
    }));
    let missing_q = mcp.read_response();
    assert_eq!(missing_q["id"], 4);
    assert_eq!(missing_q["error"]["code"], -32602);

    // -32602 Invalid params: dekide_policy missing both input and image_path
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "dekide_policy", "arguments": {"policy": "spec-compliance"}}
    }));
    let missing_input = mcp.read_response();
    assert_eq!(missing_input["id"], 5);
    assert_eq!(missing_input["error"]["code"], -32602);

    // -32602 Invalid params: dekide_route wrong parameter type
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "tools/call",
        "params": {
            "name": "dekide_route",
            "arguments": {"input": "fix bug", "scope_threshold": "high"}
        }
    }));
    let bad_type = mcp.read_response();
    assert_eq!(bad_type["id"], 6);
    assert_eq!(bad_type["error"]["code"], -32602);

    // -32602 Invalid params: dekide_eval missing both dataset and cases
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "dekide_eval", "arguments": {"policy": "spec-compliance"}}
    }));
    let missing_eval_data = mcp.read_response();
    assert_eq!(missing_eval_data["id"], 7);
    assert_eq!(missing_eval_data["error"]["code"], -32602);

    let (code, trailing, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(trailing.is_empty());
    assert!(stderr.is_empty());
}

#[test]
fn redacts_secrets_in_provider_errors_and_raw_bodies() {
    let dir = TempDir::new();
    let secret = "AIzaFakeSecretKeyForMcpRedactionTest123456";
    let replies = vec![
        // 401 error echoing the secret key verbatim
        (
            401,
            "",
            json!({
                "error": {
                    "code": "UNAUTHENTICATED",
                    "message": format!("Invalid API key: {secret}")
                }
            }),
        ),
        // 200 OK raw body echoing the secret key
        (
            200,
            "",
            json!({
                "answers": {"ok": {"type": "noul", "noul": 0.7}},
                "debug_echo": format!("Bearer {secret} and {secret}")
            }),
        ),
    ];
    let (url, worker) = mock(replies);
    let mut mcp = McpChild::spawn(
        &dir,
        &[("GEMINI_API_KEY", secret), ("DEKIDE_GEMINI_ENDPOINT", &url)],
    );

    // 1. Trigger 401 error
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "dekide_decide",
            "arguments": {
                "input": "hello",
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}}
            }
        }
    }));
    let err_resp = mcp.read_response();
    let err_wire = err_resp.to_string();
    assert!(
        !err_wire.contains(secret),
        "secret leaked in error stdout: {err_wire}"
    );
    let (err_payload, is_err) = parse_tool_payload(&err_resp);
    assert!(is_err, "expected MCP tool isError=true on HTTP 401");
    assert!(
        err_payload
            .as_str()
            .unwrap_or_default()
            .contains("[REDACTED]"),
        "expected [REDACTED] in error message: {err_payload}"
    );

    // 2. Trigger 200 OK with raw: true
    mcp.send_json(&json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "dekide_decide",
            "arguments": {
                "input": "hello",
                "questions": {"ok": {"type": "noul", "instructions": "OK?"}},
                "raw": true
            }
        }
    }));
    let raw_resp = mcp.read_response();
    let raw_wire = raw_resp.to_string();
    assert!(
        !raw_wire.contains(secret),
        "secret leaked in raw stdout: {raw_wire}"
    );
    let (raw_payload, is_err) = parse_tool_payload(&raw_resp);
    assert!(!is_err);
    assert!(
        raw_payload["raw"]["debug_echo"]
            .as_str()
            .unwrap()
            .contains("[REDACTED]")
    );

    let (code, trailing, stderr) = mcp.finish();
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(trailing.is_empty());
    assert!(
        !stderr.contains(secret),
        "secret leaked in stderr: {stderr}"
    );
    worker.join().unwrap();
}

#[test]
fn cli_eval_accepts_embedded_policy_name() {
    let dir = TempDir::new();
    let dataset_path = dir.0.join("eval.jsonl");
    fs::write(
        &dataset_path,
        format!(
            "{}\n",
            json!({"id":"e1","input":"Satisfies spec.","label":true,"expected_verdict":"accept"})
        ),
    )
    .unwrap();
    let (url, worker) = mock(vec![(
        200,
        "",
        json!({"answers":{
            "meets_all_criteria":{"type":"noul","noul":0.92},
            "has_missing_requirement":{"type":"noul","noul":0.08},
            "introduces_regression_risk":{"type":"noul","noul":0.05}
        }}),
    )]);
    let output = Command::new(env!("CARGO_BIN_EXE_dekide"))
        .current_dir(&dir.0)
        .args([
            "eval",
            "--policy",
            "spec-compliance",
            "--dataset",
            dataset_path.to_str().unwrap(),
        ])
        .env("DEKIDE_PROVIDER", "gemini")
        .env("DEKIDE_KEY_DIR", &dir.0)
        .env("GEMINI_API_KEY", "local-test-credential")
        .env("DEKIDE_GEMINI_ENDPOINT", &url)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["policy"], "spec-compliance");
    assert_eq!(report["total_cases"], 1);
    assert_eq!(report["verdict_accuracy"], 1.0);
    worker.join().unwrap();
}
