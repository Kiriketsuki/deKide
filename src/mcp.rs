use crate::{
    CompanionChoiceOptions, Config, ContentBlock, DecisionClient, DecisionError, DecisionInput,
    DecisionRequest, EvalCase, EvalOptions, HttpTransport, Media, PolicyEvalOptions, Question,
    companion_choice, evaluate_policy, load_jsonl_dataset, load_policy, load_policy_in, run_eval,
    scrub_secrets,
};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Map, Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
    time::Duration,
};

pub const JSONRPC_VERSION: &str = "2.0";
pub const DEFAULT_PROTOCOL_VERSION: &str = "2024-11-05";
const SUPPORTED_PROTOCOL_VERSIONS: [&str; 2] = ["2025-03-26", "2024-11-05"];
const MAX_CONTENT_LENGTH: usize = 16 * 1024 * 1024;

pub const ERR_PARSE: i64 = -32700;
pub const ERR_INVALID_REQUEST: i64 = -32600;
pub const ERR_METHOD_NOT_FOUND: i64 = -32601;
pub const ERR_INVALID_PARAMS: i64 = -32602;
pub const ERR_INTERNAL: i64 = -32603;

enum ToolError {
    InvalidParams(String),
    Execution(String),
}

impl From<DecisionError> for ToolError {
    fn from(err: DecisionError) -> Self {
        Self::Execution(err.to_string())
    }
}

/// Run the stdio JSON-RPC 2.0 MCP server until stdin reaches EOF.
///
/// Reloads fresh configuration and API keys from disk on each tool call while preserving
/// any custom providers registered on `client.registry`.
pub fn run_stdio(client: &DecisionClient) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve_stdio_with_reloader(stdin.lock(), stdout.lock(), client, || {
        Config::load().map(Some)
    })
}

/// Serve JSON-RPC 2.0 MCP messages from `reader` and write one compact response per line to `writer`.
///
/// Accepts newline-delimited JSON-RPC 2.0 messages and gracefully accepts `Content-Length:` framed
/// headers. Emits zero non-protocol bytes on `writer`.
pub fn serve_stdio<R: BufRead, W: Write>(
    reader: R,
    writer: W,
    client: &DecisionClient,
) -> io::Result<()> {
    serve_stdio_with_reloader(reader, writer, client, || Ok(None))
}

/// Serve JSON-RPC 2.0 MCP messages with an optional per-tool-call `Config` reloader.
pub fn serve_stdio_with_reloader<R, W, F>(
    mut reader: R,
    mut writer: W,
    client: &DecisionClient,
    mut reload_config: F,
) -> io::Result<()>
where
    R: BufRead,
    W: Write,
    F: FnMut() -> Result<Option<Config>, DecisionError>,
{
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let response = if is_frame_header(trimmed) {
            match read_framed_payload(&mut reader, trimmed)? {
                FramedRead::Eof => break,
                FramedRead::Payload(payload) => {
                    handle_message_with_reloader(client, &payload, &mut reload_config)
                }
                FramedRead::Error(msg) => {
                    let secrets = collect_known_secrets(client);
                    Some(rpc_error(Value::Null, ERR_PARSE, &msg, &secrets))
                }
            }
        } else {
            handle_message_with_reloader(client, trimmed, &mut reload_config)
        };

        if let Some(resp) = response {
            serde_json::to_writer(&mut writer, &resp)
                .map_err(|e| io::Error::other(e.to_string()))?;
            writer.write_all(b"\n")?;
            writer.flush()?;
        }
    }
    Ok(())
}

enum FramedRead {
    Eof,
    Payload(String),
    Error(String),
}

fn is_frame_header(line: &str) -> bool {
    strip_prefix_ignore_ascii_case(line, "content-length:").is_some()
        || strip_prefix_ignore_ascii_case(line, "content-type:").is_some()
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| &s[prefix.len()..])
}

fn read_framed_payload<R: BufRead>(reader: &mut R, first_header: &str) -> io::Result<FramedRead> {
    let mut content_length: Option<usize> = parse_content_length(first_header);
    let mut invalid_length = strip_prefix_ignore_ascii_case(first_header, "content-length:")
        .is_some()
        && content_length.is_none();

    let mut header = String::new();
    loop {
        header.clear();
        let n = reader.read_line(&mut header)?;
        if n == 0 {
            return Ok(FramedRead::Eof);
        }
        let trimmed = header.trim();
        if trimmed.is_empty() {
            break;
        }
        if strip_prefix_ignore_ascii_case(trimmed, "content-length:").is_some() {
            match parse_content_length(trimmed) {
                Some(len) => {
                    content_length = Some(len);
                    invalid_length = false;
                }
                None => invalid_length = true,
            }
        }
    }

    if invalid_length {
        return Ok(FramedRead::Error("Invalid Content-Length header".into()));
    }
    let Some(len) = content_length else {
        return Ok(FramedRead::Error("Missing Content-Length header".into()));
    };
    if len > MAX_CONTENT_LENGTH {
        return Ok(FramedRead::Error(format!(
            "Content-Length {len} exceeds maximum allowed size"
        )));
    }

    let mut buf = vec![0u8; len];
    match reader.read_exact(&mut buf) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            return Ok(FramedRead::Error(
                "Unexpected EOF reading framed JSON-RPC message".into(),
            ));
        }
        Err(e) => return Err(e),
    }

    match String::from_utf8(buf) {
        Ok(payload) => Ok(FramedRead::Payload(payload)),
        Err(_) => Ok(FramedRead::Error(
            "Framed JSON-RPC payload is not valid UTF-8".into(),
        )),
    }
}

fn parse_content_length(line: &str) -> Option<usize> {
    strip_prefix_ignore_ascii_case(line, "content-length:")?
        .trim()
        .parse::<usize>()
        .ok()
}

/// Handle a single raw JSON-RPC 2.0 message string, returning `None` for notifications.
pub fn handle_message(client: &DecisionClient, raw: &str) -> Option<Value> {
    handle_message_with_reloader(client, raw, &mut || Ok(None))
}

fn handle_message_with_reloader<F>(
    client: &DecisionClient,
    raw: &str,
    reload_config: &mut F,
) -> Option<Value>
where
    F: FnMut() -> Result<Option<Config>, DecisionError>,
{
    let secrets = collect_known_secrets(client);
    let parsed: Value = match serde_json::from_str(raw) {
        Ok(v) => v,
        Err(e) => {
            return Some(rpc_error(
                Value::Null,
                ERR_PARSE,
                &format!("Parse error: {e}"),
                &secrets,
            ));
        }
    };

    let Some(obj) = parsed.as_object() else {
        return Some(rpc_error(
            Value::Null,
            ERR_INVALID_REQUEST,
            "Invalid Request: expected a JSON object",
            &secrets,
        ));
    };

    let raw_id = obj.get("id");
    let response_id = match raw_id {
        None => None,
        Some(id @ (Value::String(_) | Value::Number(_) | Value::Null)) => Some(id.clone()),
        Some(_) => {
            return Some(rpc_error(
                Value::Null,
                ERR_INVALID_REQUEST,
                "Invalid Request: 'id' must be a string, number, or null",
                &secrets,
            ));
        }
    };

    if obj.get("jsonrpc").and_then(Value::as_str) != Some(JSONRPC_VERSION) {
        return Some(rpc_error(
            response_id.unwrap_or(Value::Null),
            ERR_INVALID_REQUEST,
            "Invalid Request: 'jsonrpc' must be \"2.0\"",
            &secrets,
        ));
    }

    let Some(method) = obj
        .get("method")
        .and_then(Value::as_str)
        .filter(|m| !m.is_empty())
    else {
        return Some(rpc_error(
            response_id.unwrap_or(Value::Null),
            ERR_INVALID_REQUEST,
            "Invalid Request: 'method' must be a non-empty string",
            &secrets,
        ));
    };

    // Notifications omit "id" and must never produce a JSON-RPC response.
    let id = response_id?;

    let params = obj.get("params");

    match method {
        "initialize" => Some(rpc_ok(id, handle_initialize(params))),
        "ping" => Some(rpc_ok(id, json!({}))),
        "tools/list" => Some(rpc_ok(id, json!({ "tools": tool_definitions() }))),
        "tools/call" => {
            let reloaded = match reload_config() {
                Ok(Some(fresh_cfg)) => {
                    let registry = client.registry.clone_with_endpoints(
                        fresh_cfg.gemini_endpoint.as_deref(),
                        fresh_cfg.typesafe_endpoint.as_deref(),
                    );
                    let http = HttpTransport::new(Duration::from_millis(fresh_cfg.timeout_ms));
                    Some(DecisionClient {
                        config: fresh_cfg,
                        registry,
                        http,
                    })
                }
                Ok(None) => None,
                Err(err) => {
                    let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
                    let scrubbed = scrub_secrets(&err.to_string(), &secret_refs);
                    return Some(rpc_ok(
                        id,
                        json!({
                            "content": [{ "type": "text", "text": scrubbed }],
                            "isError": true
                        }),
                    ));
                }
            };
            let active_client = reloaded.as_ref().unwrap_or(client);
            let active_secrets = if reloaded.is_some() {
                collect_known_secrets(active_client)
            } else {
                secrets
            };
            Some(handle_tools_call(
                active_client,
                id,
                params,
                &active_secrets,
            ))
        }
        other => Some(rpc_error(
            id,
            ERR_METHOD_NOT_FOUND,
            &format!("Method not found: {other}"),
            &secrets,
        )),
    }
}

fn handle_initialize(params: Option<&Value>) -> Value {
    let requested = params
        .and_then(|p| p.get("protocolVersion"))
        .and_then(Value::as_str);
    let version = requested
        .filter(|v| SUPPORTED_PROTOCOL_VERSIONS.contains(v))
        .unwrap_or(DEFAULT_PROTOCOL_VERSION);

    json!({
        "protocolVersion": version,
        "capabilities": {
            "tools": {}
        },
        "serverInfo": {
            "name": "dekide",
            "version": env!("CARGO_PKG_VERSION")
        }
    })
}

fn handle_tools_call(
    client: &DecisionClient,
    id: Value,
    params: Option<&Value>,
    secrets: &[String],
) -> Value {
    let Some(params_obj) = params.and_then(Value::as_object) else {
        return rpc_error(
            id,
            ERR_INVALID_PARAMS,
            "Invalid params: expected an object with 'name' and optional 'arguments'",
            secrets,
        );
    };

    let Some(tool_name) = params_obj
        .get("name")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    else {
        return rpc_error(
            id,
            ERR_INVALID_PARAMS,
            "Invalid params: missing or invalid 'name'",
            secrets,
        );
    };

    let empty_args = Map::new();
    let args = match params_obj.get("arguments") {
        None | Some(Value::Null) => &empty_args,
        Some(Value::Object(map)) => map,
        Some(_) => {
            return rpc_error(
                id,
                ERR_INVALID_PARAMS,
                "Invalid params: 'arguments' must be an object",
                secrets,
            );
        }
    };

    let outcome = match tool_name {
        "dekide_decide" => call_decide(client, args),
        "dekide_policy" => call_policy(client, args),
        "dekide_route" => call_route(client, args),
        "dekide_eval" => call_eval(client, args),
        "dekide_providers" => call_providers(client, args),
        other => Err(ToolError::InvalidParams(format!("Unknown tool: {other}"))),
    };

    let secret_refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    match outcome {
        Ok(value) => match serde_json::to_string_pretty(&value) {
            Ok(pretty) => {
                let scrubbed = scrub_secrets(&pretty, &secret_refs);
                rpc_ok(
                    id,
                    json!({
                        "content": [{ "type": "text", "text": scrubbed }],
                        "isError": false
                    }),
                )
            }
            Err(e) => rpc_error(
                id,
                ERR_INTERNAL,
                &format!("Failed to serialize tool output: {e}"),
                secrets,
            ),
        },
        Err(ToolError::InvalidParams(msg)) => rpc_error(id, ERR_INVALID_PARAMS, &msg, secrets),
        Err(ToolError::Execution(msg)) => {
            let scrubbed = scrub_secrets(&msg, &secret_refs);
            rpc_ok(
                id,
                json!({
                    "content": [{ "type": "text", "text": scrubbed }],
                    "isError": true
                }),
            )
        }
    }
}

/// Return MCP JSON Schema definitions for all 5 deKide tools.
pub fn tool_definitions() -> Value {
    let input_schema = json!({
        "description": "Text string, content block, array of content blocks, or structured JSON object/array.",
        "anyOf": [
            { "type": "string" },
            { "type": "object" },
            { "type": "array" }
        ]
    });

    json!([
        {
            "name": "dekide_decide",
            "description": "Evaluate typed questions (noul, choice, score, box) against a calibrated decision model.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": input_schema,
                    "questions": {
                        "type": "object",
                        "description": "Map of question names to typed question definitions.",
                        "additionalProperties": { "type": "object" }
                    },
                    "provider": {
                        "type": "string",
                        "description": "Provider name (gemini, typesafe, custom) or auto."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override."
                    },
                    "long_context": {
                        "type": "boolean",
                        "description": "Enable extended context mode where supported."
                    },
                    "raw": {
                        "type": "boolean",
                        "description": "Include the raw provider response payload."
                    }
                },
                "required": ["input", "questions"]
            }
        },
        {
            "name": "dekide_policy",
            "description": "Evaluate text, JSON, or an image against a declarative deKide policy bundle with Free-Tier privacy guard.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "policy": {
                        "type": "string",
                        "description": "Policy name, legacy preset name, or path to a policy JSON file."
                    },
                    "input": input_schema,
                    "image_path": {
                        "type": "string",
                        "description": "Path to a local PNG or JPEG image to attach (input is optional when image_path is provided)."
                    },
                    "provider": {
                        "type": "string",
                        "description": "Optional provider override."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override."
                    },
                    "cwd": {
                        "type": "string",
                        "description": "Working directory for relative paths and repository privacy checks."
                    },
                    "allow_private": {
                        "type": "boolean",
                        "description": "Allow evaluating private or unverified repositories on Gemini Free Tier."
                    },
                    "raw": {
                        "type": "boolean",
                        "description": "Include the raw provider response payload."
                    }
                },
                "required": ["policy"]
            }
        },
        {
            "name": "dekide_route",
            "description": "Route a developer prompt with the route-skill spec and companion_choice scope and confidence gating.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "input": input_schema,
                    "scope_threshold": {
                        "type": "number",
                        "description": "Minimum needs_specialist probability to stay in scope (default 0.6)."
                    },
                    "choice_threshold": {
                        "type": "number",
                        "description": "Minimum route choice confidence to act rather than escalate (default 0.7)."
                    },
                    "fallback": {
                        "type": "string",
                        "description": "Fallback choice returned when out of scope or escalating (default 'escalate')."
                    },
                    "provider": {
                        "type": "string",
                        "description": "Optional provider override."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override."
                    }
                },
                "required": ["input"]
            }
        },
        {
            "name": "dekide_eval",
            "description": "Evaluate a policy against a labeled JSONL dataset or inline cases, returning calibration and optional flip-rate metrics.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "policy": {
                        "type": "string",
                        "description": "Policy name or path to a policy JSON file."
                    },
                    "dataset": {
                        "type": "string",
                        "description": "Path to a labeled JSONL dataset file (provide either dataset or cases)."
                    },
                    "cases": {
                        "type": "array",
                        "description": "Inline array of labeled evaluation case objects (provide either dataset or cases).",
                        "items": { "type": "object" }
                    },
                    "perturb": {
                        "type": "boolean",
                        "description": "Shuffle choice order and inject adversarial text to measure flip rate (default false)."
                    },
                    "seed": {
                        "type": "integer",
                        "description": "Deterministic seed for perturbation testing (default 42)."
                    },
                    "bins": {
                        "type": "integer",
                        "description": "Number of equal-width bins for binned ECE (default 10)."
                    },
                    "provider": {
                        "type": "string",
                        "description": "Optional provider override."
                    },
                    "model": {
                        "type": "string",
                        "description": "Optional model override."
                    }
                },
                "required": ["policy"]
            }
        },
        {
            "name": "dekide_providers",
            "description": "List registered decision providers, capabilities, privacy notes, and key configuration status without exposing key values.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }
    ])
}

fn call_decide(client: &DecisionClient, args: &Map<String, Value>) -> Result<Value, ToolError> {
    let input_val = args
        .get("input")
        .ok_or_else(|| ToolError::InvalidParams("Missing required argument 'input'".into()))?;
    let input = parse_decision_input(input_val)?;

    let questions_val = args
        .get("questions")
        .ok_or_else(|| ToolError::InvalidParams("Missing required argument 'questions'".into()))?;
    if !questions_val.is_object() {
        return Err(ToolError::InvalidParams(
            "Argument 'questions' must be a JSON object".into(),
        ));
    }
    let questions: BTreeMap<String, Question> = serde_json::from_value(questions_val.clone())
        .map_err(|e| ToolError::InvalidParams(format!("Invalid 'questions' object: {e}")))?;
    if questions.is_empty() {
        return Err(ToolError::InvalidParams(
            "Argument 'questions' must contain at least one question".into(),
        ));
    }

    let provider = opt_str(args, "provider")?;
    let model = opt_str(args, "model")?;
    let long_context = opt_bool(args, "long_context", false)?;
    let raw = opt_bool(args, "raw", false)?;

    let req = DecisionRequest {
        input,
        questions,
        provider,
        model,
        long_context,
    };
    let mut res = client.decide(&req)?;
    if !raw {
        res.raw = None;
    }
    serde_json::to_value(res).map_err(|e| ToolError::Execution(e.to_string()))
}

fn call_policy(client: &DecisionClient, args: &Map<String, Value>) -> Result<Value, ToolError> {
    let policy_name = req_str(args, "policy")?;
    let provider = opt_str(args, "provider")?;
    let model = opt_str(args, "model")?;
    let cwd_str = opt_str(args, "cwd")?;
    let allow_private = opt_bool(args, "allow_private", false)?;
    let raw = opt_bool(args, "raw", false)?;
    let image_path = opt_str(args, "image_path")?;

    let parsed_input = match args.get("input") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_decision_input(v)?),
    };

    if parsed_input.is_none() && image_path.is_none() {
        return Err(ToolError::InvalidParams(
            "dekide_policy requires at least one of 'input' or 'image_path'".into(),
        ));
    }

    let base_dir = cwd_str
        .as_deref()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    let spec = load_policy_in(&base_dir, &policy_name)?;

    let input = if let Some(raw_img) = image_path.as_deref() {
        let resolved = resolve_image_path(raw_img, &base_dir)?;
        let image_block = read_image_block(&resolved)?;
        match parsed_input {
            None => DecisionInput::Block(image_block),
            Some(DecisionInput::Block(b)) => DecisionInput::Blocks(vec![b, image_block]),
            Some(DecisionInput::Blocks(mut bs)) => {
                bs.push(image_block);
                DecisionInput::Blocks(bs)
            }
            Some(DecisionInput::Text(text)) => {
                DecisionInput::Blocks(vec![ContentBlock::Text { text }, image_block])
            }
            Some(DecisionInput::Json(val)) => DecisionInput::Blocks(vec![
                ContentBlock::Text {
                    text: val.to_string(),
                },
                image_block,
            ]),
        }
    } else {
        parsed_input.expect("checked above")
    };

    let eval = evaluate_policy(
        client,
        &spec,
        input,
        &PolicyEvalOptions {
            provider,
            model,
            raw,
            allow_private,
            check_privacy: true,
            cwd: cwd_str.map(PathBuf::from),
            ..Default::default()
        },
    )?;

    serde_json::to_value(eval).map_err(|e| ToolError::Execution(e.to_string()))
}

fn call_route(client: &DecisionClient, args: &Map<String, Value>) -> Result<Value, ToolError> {
    let input_val = args
        .get("input")
        .ok_or_else(|| ToolError::InvalidParams("Missing required argument 'input'".into()))?;
    let input = parse_decision_input(input_val)?;

    let scope_threshold = opt_prob(args, "scope_threshold", 0.6)?;
    let choice_threshold = opt_prob(args, "choice_threshold", 0.7)?;
    let fallback = opt_str(args, "fallback")?.unwrap_or_else(|| "escalate".into());
    let provider = opt_str(args, "provider")?;
    let model = opt_str(args, "model")?;

    let spec = load_policy("route-skill")?;
    let req = DecisionRequest {
        input,
        questions: spec.questions,
        provider,
        model,
        long_context: false,
    };
    let res = client.decide(&req)?;

    let scope_answer = res.answers.get("needs_specialist").ok_or_else(|| {
        ToolError::Execution("route-skill response is missing 'needs_specialist' answer".into())
    })?;
    let route_answer = res.answers.get("route").ok_or_else(|| {
        ToolError::Execution("route-skill response is missing 'route' answer".into())
    })?;

    let opts = CompanionChoiceOptions {
        scope_threshold,
        choice_threshold,
        fallback,
    };
    let decision = companion_choice(scope_answer, route_answer, &opts)?;

    Ok(json!({
        "action": decision.action,
        "choice": decision.choice,
        "top_candidate": decision.top_candidate,
        "scope_probability": decision.scope_probability,
        "choice_confidence": decision.choice_confidence,
        "provider": res.provider,
        "model": res.model,
        "latency_ms": res.latency_ms,
        "usage": res.usage,
        "answers": res.answers
    }))
}

fn call_eval(client: &DecisionClient, args: &Map<String, Value>) -> Result<Value, ToolError> {
    let policy_name = req_str(args, "policy")?;
    let dataset = opt_str(args, "dataset")?;
    let inline_cases = match args.get("cases") {
        None | Some(Value::Null) => None,
        Some(v) if v.is_array() => {
            let parsed: Vec<EvalCase> = serde_json::from_value(v.clone())
                .map_err(|e| ToolError::InvalidParams(format!("Invalid 'cases' array: {e}")))?;
            Some(parsed)
        }
        Some(_) => {
            return Err(ToolError::InvalidParams(
                "Argument 'cases' must be an array of evaluation case objects".into(),
            ));
        }
    };

    if dataset.is_none() && inline_cases.is_none() {
        return Err(ToolError::InvalidParams(
            "dekide_eval requires either 'dataset' or 'cases'".into(),
        ));
    }
    if dataset.is_some() && inline_cases.is_some() {
        return Err(ToolError::InvalidParams(
            "dekide_eval accepts either 'dataset' or 'cases', not both".into(),
        ));
    }

    let perturb = opt_bool(args, "perturb", false)?;
    let seed = opt_u64(args, "seed", 42)?;
    let bins = opt_usize(args, "bins", 10)?;
    if bins == 0 {
        return Err(ToolError::InvalidParams(
            "Argument 'bins' must be at least 1".into(),
        ));
    }
    let provider = opt_str(args, "provider")?;
    let model = opt_str(args, "model")?;

    let spec = load_policy(&policy_name)?;
    let (cases, base_dir) = if let Some(ds_path) = dataset {
        let path = Path::new(&ds_path);
        let loaded = load_jsonl_dataset(path)?;
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        (loaded, dir)
    } else {
        (inline_cases.expect("checked above"), PathBuf::from("."))
    };

    let opts = EvalOptions {
        num_bins: bins,
        perturb,
        seed,
        base_dir,
        provider,
        model,
        ..Default::default()
    };
    let report = run_eval(client, &spec, &cases, &opts)?;
    serde_json::to_value(report).map_err(|e| ToolError::Execution(e.to_string()))
}

fn call_providers(client: &DecisionClient, _args: &Map<String, Value>) -> Result<Value, ToolError> {
    let mut rows = Vec::new();
    for p in client.registry.list() {
        let key = client.config.resolve_api_key(p, None)?;
        rows.push(json!({
            "name": p.name(),
            "displayName": p.display_name(),
            "defaultModel": p.default_model(),
            "primitives": p.primitives(),
            "modalities": p.modalities(),
            "hasFreeTier": p.has_free_tier(),
            "privacyNote": p.free_tier_privacy_warning(),
            "configured": key.is_some() || !p.requires_auth(),
            "keySource": key.map(|k| k.source).unwrap_or_else(|| "missing".into())
        }));
    }
    Ok(json!({
        "defaultProvider": client.config.provider,
        "providers": rows
    }))
}

fn parse_decision_input(value: &Value) -> Result<DecisionInput, ToolError> {
    match value {
        Value::String(_) | Value::Object(_) | Value::Array(_) => {
            serde_json::from_value::<DecisionInput>(value.clone())
                .map_err(|e| ToolError::InvalidParams(format!("Invalid 'input': {e}")))
        }
        _ => Err(ToolError::InvalidParams(
            "Argument 'input' must be a string, object, or array".into(),
        )),
    }
}

fn req_str(args: &Map<String, Value>, key: &str) -> Result<String, ToolError> {
    let val = args
        .get(key)
        .ok_or_else(|| ToolError::InvalidParams(format!("Missing required argument '{key}'")))?;
    let s = val
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ToolError::InvalidParams(format!("Argument '{key}' must be a non-empty string"))
        })?;
    Ok(s.to_owned())
}

fn opt_str(args: &Map<String, Value>, key: &str) -> Result<Option<String>, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            let trimmed = s.trim();
            Ok((!trimmed.is_empty()).then(|| trimmed.to_owned()))
        }
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Argument '{key}' must be a string"
        ))),
    }
}

fn opt_bool(args: &Map<String, Value>, key: &str, default: bool) -> Result<bool, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(ToolError::InvalidParams(format!(
            "Argument '{key}' must be a boolean"
        ))),
    }
}

fn opt_prob(args: &Map<String, Value>, key: &str, default: f64) -> Result<f64, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => {
            let n = v.as_f64().ok_or_else(|| {
                ToolError::InvalidParams(format!("Argument '{key}' must be a number"))
            })?;
            if !n.is_finite() || !(0.0..=1.0).contains(&n) {
                return Err(ToolError::InvalidParams(format!(
                    "Argument '{key}' must be finite and within [0.0, 1.0]"
                )));
            }
            Ok(n)
        }
    }
}

fn opt_u64(args: &Map<String, Value>, key: &str, default: u64) -> Result<u64, ToolError> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v.as_u64().ok_or_else(|| {
            ToolError::InvalidParams(format!("Argument '{key}' must be a non-negative integer"))
        }),
    }
}

fn opt_usize(args: &Map<String, Value>, key: &str, default: usize) -> Result<usize, ToolError> {
    let raw = opt_u64(args, key, default as u64)?;
    usize::try_from(raw)
        .map_err(|_| ToolError::InvalidParams(format!("Argument '{key}' is out of range")))
}

fn resolve_image_path(raw: &str, base_dir: &Path) -> Result<PathBuf, ToolError> {
    let path = Path::new(raw);
    if path.is_absolute() {
        if path.is_file() {
            return Ok(path.to_path_buf());
        }
        return Err(ToolError::Execution(format!(
            "Image file not found: {}",
            path.display()
        )));
    }
    let joined = base_dir.join(path);
    if joined.is_file() {
        return Ok(joined);
    }
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    Err(ToolError::Execution(format!("Image file not found: {raw}")))
}

fn read_image_block(path: &Path) -> Result<ContentBlock, ToolError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mime_type = match ext.as_str() {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        _ => {
            return Err(ToolError::Execution(format!(
                "Unsupported image extension for {}: expected PNG or JPEG",
                path.display()
            )));
        }
    };
    let bytes = fs::read(path).map_err(|e| {
        ToolError::Execution(format!(
            "Could not read image '{}' ({})",
            path.display(),
            e.kind()
        ))
    })?;
    Ok(ContentBlock::Image(Media {
        mime_type: mime_type.into(),
        data: Some(STANDARD.encode(bytes)),
        url: None,
    }))
}

fn collect_known_secrets(client: &DecisionClient) -> Vec<String> {
    let mut secrets = Vec::new();
    for p in client.registry.list() {
        if let Ok(Some(key)) = client.config.resolve_api_key(p, None) {
            let val = key.expose();
            if !val.is_empty() {
                secrets.push(val.to_owned());
            }
        }
    }
    secrets
}

fn rpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "result": result
    })
}

fn rpc_error(id: Value, code: i64, message: &str, secrets: &[String]) -> Value {
    let refs: Vec<&str> = secrets.iter().map(String::as_str).collect();
    json!({
        "jsonrpc": JSONRPC_VERSION,
        "id": id,
        "error": {
            "code": code,
            "message": scrub_secrets(message, &refs)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Config;
    use std::io::Cursor;

    fn offline_client() -> DecisionClient {
        let mut env = BTreeMap::new();
        env.insert(
            "DEKIDE_KEY_DIR".into(),
            std::env::temp_dir().to_string_lossy().into_owned(),
        );
        DecisionClient::new(Config::from_env(Path::new("."), env).unwrap())
    }

    #[test]
    fn serve_stdio_handles_mixed_newline_and_content_length_frames() {
        let client = offline_client();
        let req2 = r#"{"jsonrpc":"2.0","id":2,"method":"ping"}"#;
        let input = format!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{\"protocolVersion\":\"2025-03-26\"}}}}\n\
             {{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}\n\
             Content-Type: application/vscode-jsonrpc; charset=utf-8\r\n\
             Content-Length: {}\r\n\r\n{req2}",
            req2.len()
        );
        let mut out = Vec::new();
        serve_stdio(Cursor::new(input.as_bytes()), &mut out, &client).unwrap();
        let text = String::from_utf8(out).unwrap();
        let lines: Vec<Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0]["id"], 1);
        assert_eq!(lines[0]["result"]["protocolVersion"], "2025-03-26");
        assert_eq!(lines[1]["id"], 2);
        assert_eq!(lines[1]["result"], json!({}));
    }

    #[test]
    fn rejects_invalid_content_length_with_parse_error() {
        let client = offline_client();
        let input = "Content-Length: nope\r\n\r\n";
        let mut out = Vec::new();
        serve_stdio(Cursor::new(input.as_bytes()), &mut out, &client).unwrap();
        let resp: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(resp["error"]["code"], ERR_PARSE);
    }
}
