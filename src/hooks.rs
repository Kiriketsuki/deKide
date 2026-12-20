use crate::{
    Answer, CompanionChoiceOptions, Config, DecisionClient, DecisionError, DecisionInput,
    DecisionRequest, DecisionResponse, HttpTransport, NoulCriteria, PolicySpec, PolicyVerdict,
    PrivacyCheckContext, PrivacyDecision, PrivacyMode, Question, check_privacy_for_provider,
    companion_choice, evaluate_policy_answers, load_policy, load_policy_in, scrub_secrets,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    str::FromStr,
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub const DEFAULT_HOOK_TIMEOUT_MS: u64 = 2500;
const MAX_PRIVACY_TIMEOUT_MS: u64 = 1000;
const MAX_DIFF_BYTES: usize = 32 * 1024;
const INPUT_PREVIEW_MAX_CHARS: usize = 240;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum HookKind {
    AgentRoute,
    SkillSuggest,
    DiffRiskGate,
}

impl HookKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AgentRoute => "agent-route",
            Self::SkillSuggest => "skill-suggest",
            Self::DiffRiskGate => "diff-risk-gate",
        }
    }
}

impl fmt::Display for HookKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HookKind {
    type Err = DecisionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "agent-route" => Ok(Self::AgentRoute),
            "skill-suggest" => Ok(Self::SkillSuggest),
            "diff-risk-gate" => Ok(Self::DiffRiskGate),
            other => Err(DecisionError::Invalid(format!(
                "Unknown hook '{other}'. Expected agent-route, skill-suggest, or diff-risk-gate."
            ))),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum HookMode {
    #[default]
    Shadow,
    Active,
}

impl HookMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shadow => "shadow",
            Self::Active => "active",
        }
    }
}

impl fmt::Display for HookMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for HookMode {
    type Err = DecisionError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "shadow" => Ok(Self::Shadow),
            "active" => Ok(Self::Active),
            other => Err(DecisionError::Invalid(format!(
                "Unknown hook mode '{other}'. Expected shadow or active."
            ))),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HookOptions {
    pub kind: HookKind,
    pub mode: HookMode,
    pub log_path: Option<PathBuf>,
    pub timeout_ms: u64,
    pub provider: Option<String>,
    pub model: Option<String>,
}

impl HookOptions {
    pub fn new(kind: HookKind) -> Self {
        Self {
            kind,
            mode: HookMode::Shadow,
            log_path: None,
            timeout_ms: DEFAULT_HOOK_TIMEOUT_MS,
            provider: None,
            model: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HookEvent {
    pub event_name: String,
    pub cwd: PathBuf,
    pub session_id: Option<String>,
    pub prompt: Option<String>,
    pub tool_name: Option<String>,
    pub tool_command: Option<String>,
    pub tool_description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HookLogEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration: Option<crate::Calibration>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    pub timestamp_ms: u64,
    pub hook: String,
    pub event: String,
    pub mode: String,
    pub status: String,
    pub privacy: Value,
    pub input_preview: String,
    pub provider: Option<String>,
    pub verdict: Option<String>,
    pub decision: Option<Value>,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Default)]
pub struct HookOutcome {
    pub stdout: Option<String>,
    pub log_entry: Option<HookLogEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct GitDiffInvocation {
    git_cwd: Option<PathBuf>,
    paths: Vec<String>,
}

enum DiffCapture {
    Diff(String),
    Empty,
    Timeout,
}

struct EvaluatedHook {
    verdict: String,
    confidence: f64,
    decision: Value,
}

/// Parse Claude Code (`UserPromptSubmit`, `PreToolUse`) or Antigravity (`PreInvocation`)
/// hook JSON from stdin. Returns `None` on empty or malformed payloads (fail-open).
pub fn parse_hook_payload(raw_stdin: &str) -> Option<HookEvent> {
    if raw_stdin.trim().is_empty() {
        return None;
    }
    let root: Value = serde_json::from_str(raw_stdin).ok()?;
    let obj = root.as_object()?;

    let non_empty_str = |key: &str| -> Option<String> {
        obj.get(key)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
    };

    let event_name = non_empty_str("hook_event_name")
        .or_else(|| non_empty_str("hookEventName"))
        .unwrap_or_else(|| "unknown".into());

    let session_id = non_empty_str("session_id").or_else(|| non_empty_str("conversationId"));

    let cwd = non_empty_str("cwd")
        .or_else(|| {
            obj.get("workspacePaths")
                .and_then(Value::as_array)
                .and_then(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::trim)
                        .find(|s| !s.is_empty())
                        .map(str::to_owned)
                })
        })
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));

    let prompt = obj
        .get("prompt")
        .or_else(|| obj.get("lastUserInput"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let tool_name = non_empty_str("tool_name").or_else(|| non_empty_str("toolName"));

    let tool_input = obj
        .get("tool_input")
        .or_else(|| obj.get("toolInput"))
        .and_then(Value::as_object);

    let tool_command = tool_input
        .and_then(|m| m.get("command"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    let tool_description = tool_input
        .and_then(|m| m.get("description"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    Some(HookEvent {
        event_name,
        cwd,
        session_id,
        prompt,
        tool_name,
        tool_command,
        tool_description,
    })
}

/// Read stdin safely and execute the hook. Always fails open with no stdout/stderr on error.
pub fn run_hook_from_stdin(opts: &HookOptions) -> HookOutcome {
    let mut buf = String::new();
    if io::stdin().read_to_string(&mut buf).is_err() {
        return HookOutcome::default();
    }
    run_hook(&buf, opts)
}

/// Execute a native hook payload with Free-Tier privacy guard, bounded timeout, and
/// optional secret-scrubbed shadow JSONL logging. Never returns an error (fail-open).
pub fn run_hook(raw_stdin: &str, opts: &HookOptions) -> HookOutcome {
    let started = Instant::now();
    let budget = Duration::from_millis(opts.timeout_ms.max(1));

    let Some(event) = parse_hook_payload(raw_stdin) else {
        return HookOutcome::default();
    };

    // Quick input relevance check before loading config or touching the network.
    let diff_invocation = match opts.kind {
        HookKind::AgentRoute | HookKind::SkillSuggest => {
            if event.prompt.as_deref().is_none_or(|p| p.trim().is_empty()) {
                return HookOutcome::default();
            }
            None
        }
        HookKind::DiffRiskGate => {
            if let Some(ref cmd) = event.tool_command {
                let Some(inv) = parse_git_diff_command(cmd) else {
                    return HookOutcome::default();
                };
                Some(inv)
            } else {
                Some(GitDiffInvocation {
                    git_cwd: None,
                    paths: Vec::new(),
                })
            }
        }
    };

    let env: BTreeMap<String, String> = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect();

    let mut config = match Config::from_env(Path::new("."), env.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            let log_path = resolve_log_path(opts, &env, None);
            let preview_src = initial_preview_source(&event, opts.kind);
            let entry = build_log_entry(
                opts,
                &event,
                "error",
                Value::Null,
                &preview_src,
                None,
                None,
                Some(json!({ "error": err.to_string() })),
                started,
                &[],
            );
            append_log_entry(log_path.as_deref(), &entry, &[]);
            return HookOutcome {
                stdout: None,
                log_entry: Some(entry),
            };
        }
    };
    config.timeout_ms = opts.timeout_ms.max(1);

    let effective_env = config.effective_env();
    let log_path = resolve_log_path(opts, &effective_env, Some(&config.key_dir));
    let mut client = DecisionClient::new(config);
    let requested_provider = opts
        .provider
        .as_deref()
        .unwrap_or(&client.config.provider)
        .to_owned();

    let primary = match client
        .registry
        .resolve(&requested_provider, &client.config, None)
    {
        Ok(provider) => provider,
        Err(err) => {
            let preview_src = initial_preview_source(&event, opts.kind);
            let entry = build_log_entry(
                opts,
                &event,
                "error",
                Value::Null,
                &preview_src,
                None,
                None,
                Some(json!({ "error": err.to_string() })),
                started,
                &[],
            );
            append_log_entry(log_path.as_deref(), &entry, &[]);
            return HookOutcome {
                stdout: None,
                log_entry: Some(entry),
            };
        }
    };

    let provider_name = primary.name().to_owned();
    let secrets = client.known_secrets();
    let known_secrets: Vec<&str> = secrets.iter().map(String::as_str).collect();

    // Resolve effective target directory (respecting `git -C <dir>` for diff-risk-gate)
    // so privacy checks always guard the repository whose content will be evaluated.
    let target_cwd = match diff_invocation
        .as_ref()
        .and_then(|inv| inv.git_cwd.as_ref())
    {
        Some(sub) if sub.is_absolute() => sub.clone(),
        Some(sub) => event.cwd.join(sub),
        None => event.cwd.clone(),
    };

    // Fail-closed Free-Tier privacy check BEFORE any provider HTTP call (and before diff capture).
    let privacy_remaining = budget.saturating_sub(started.elapsed());
    if privacy_remaining.is_zero() {
        let preview_src = initial_preview_source(&event, opts.kind);
        let entry = build_log_entry(
            opts,
            &event,
            "timeout",
            Value::Null,
            &preview_src,
            Some(provider_name),
            None,
            Some(json!({ "error": "timeout budget exhausted before privacy check" })),
            started,
            &known_secrets,
        );
        append_log_entry(log_path.as_deref(), &entry, &known_secrets);
        return HookOutcome {
            stdout: None,
            log_entry: Some(entry),
        };
    }

    let mut privacy_ctx = PrivacyCheckContext {
        cwd: target_cwd.clone(),
        provider: provider_name.clone(),
        policy_privacy: PrivacyMode::PublicOnly,
        is_hook: true,
        env: effective_env,
        cache_path: Some(client.config.key_dir.join("public-repo-cache.json")),
        github_api_base: None,
        timeout: privacy_remaining.min(Duration::from_millis(MAX_PRIVACY_TIMEOUT_MS)),
    };
    let privacy_decision = check_privacy_for_provider(&privacy_ctx, primary);
    let mut privacy_json = serde_json::to_value(&privacy_decision).unwrap_or(Value::Null);

    if matches!(privacy_decision, PrivacyDecision::Block { .. })
        && client.config.fallback_providers.is_empty()
    {
        let preview_src = initial_preview_source(&event, opts.kind);
        let entry = build_log_entry(
            opts,
            &event,
            "privacy_blocked",
            privacy_json,
            &preview_src,
            Some(provider_name),
            None,
            None,
            started,
            &known_secrets,
        );
        append_log_entry(log_path.as_deref(), &entry, &known_secrets);
        return HookOutcome {
            stdout: None,
            log_entry: Some(entry),
        };
    }

    // Prepare evaluation input and spec for the requested hook subcommand.
    let (eval_input, preview_source, spec) = match opts.kind {
        HookKind::AgentRoute => {
            let prompt = event.prompt.clone().unwrap_or_default();
            let spec = load_hook_policy(&event.cwd, "route-skill");
            match spec {
                Ok(spec) => (prompt.clone(), prompt, spec),
                Err(err) => {
                    let entry = build_log_entry(
                        opts,
                        &event,
                        "error",
                        privacy_json,
                        &prompt,
                        Some(provider_name),
                        None,
                        Some(json!({ "error": err.to_string() })),
                        started,
                        &known_secrets,
                    );
                    append_log_entry(log_path.as_deref(), &entry, &known_secrets);
                    return HookOutcome {
                        stdout: None,
                        log_entry: Some(entry),
                    };
                }
            }
        }
        HookKind::SkillSuggest => {
            let prompt = event.prompt.clone().unwrap_or_default();
            let spec = skill_suggest_spec();
            (prompt.clone(), prompt, spec)
        }
        HookKind::DiffRiskGate => {
            let inv = diff_invocation.unwrap_or(GitDiffInvocation {
                git_cwd: None,
                paths: Vec::new(),
            });
            let deadline = started + budget;
            let diff_text = match capture_staged_diff(&target_cwd, &inv.paths, deadline) {
                DiffCapture::Diff(diff) => diff,
                DiffCapture::Empty => return HookOutcome::default(),
                DiffCapture::Timeout => {
                    let preview_src = initial_preview_source(&event, opts.kind);
                    let entry = build_log_entry(
                        opts,
                        &event,
                        "timeout",
                        privacy_json,
                        &preview_src,
                        Some(provider_name),
                        None,
                        Some(json!({ "error": "git diff --cached exceeded hook timeout budget" })),
                        started,
                        &known_secrets,
                    );
                    append_log_entry(log_path.as_deref(), &entry, &known_secrets);
                    return HookOutcome {
                        stdout: None,
                        log_entry: Some(entry),
                    };
                }
            };
            let spec = match load_hook_policy(&event.cwd, "gate-review") {
                Ok(spec) => spec,
                Err(err) => {
                    let entry = build_log_entry(
                        opts,
                        &event,
                        "error",
                        privacy_json,
                        &diff_text,
                        Some(provider_name),
                        None,
                        Some(json!({ "error": err.to_string() })),
                        started,
                        &known_secrets,
                    );
                    append_log_entry(log_path.as_deref(), &entry, &known_secrets);
                    return HookOutcome {
                        stdout: None,
                        log_entry: Some(entry),
                    };
                }
            };
            let formatted = format_diff_input(&event, &diff_text);
            (formatted, diff_text, spec)
        }
    };

    // Enforce remaining timeout budget and disable retries so timeouts/offline errors stay bounded.
    let remaining = budget.saturating_sub(started.elapsed());
    if remaining.is_zero() {
        let entry = build_log_entry(
            opts,
            &event,
            "timeout",
            privacy_json,
            &preview_source,
            Some(provider_name),
            None,
            Some(json!({ "error": "hook timeout budget exhausted before provider call" })),
            started,
            &known_secrets,
        );
        append_log_entry(log_path.as_deref(), &entry, &known_secrets);
        return HookOutcome {
            stdout: None,
            log_entry: Some(entry),
        };
    }

    let mut http = HttpTransport::new(remaining);
    http.max_retries = 0;
    http.deadline = Some(started + budget);
    client.http = http;

    let req = DecisionRequest {
        input: DecisionInput::Text(eval_input),
        questions: spec.questions.clone(),
        provider: Some(provider_name.clone()),
        model: opts.model.clone().or_else(|| spec.model.clone()),
        long_context: false,
    };

    let response = match client.decide_guarded(&req, None, |p| {
        privacy_ctx.timeout = privacy_ctx
            .timeout
            .min(budget.saturating_sub(started.elapsed()));
        privacy_ctx.provider = p.name().to_owned();
        let decision = if p.name() == provider_name {
            privacy_decision.clone()
        } else {
            check_privacy_for_provider(&privacy_ctx, p)
        };
        privacy_json = json!(decision);
        Some(decision)
    }) {
        Ok(res) => res,
        Err(err) => {
            let err_text = err.to_string();
            let err_lower = err_text.to_ascii_lowercase();
            let status = if err_lower.contains("privacy guard blocked") {
                "privacy_blocked"
            } else if err_lower.contains("timeout")
                || err_lower.contains("timed out")
                || started.elapsed() >= budget
            {
                "timeout"
            } else {
                "error"
            };
            let entry = build_log_entry(
                opts,
                &event,
                status,
                privacy_json,
                &preview_source,
                Some(provider_name),
                None,
                Some(json!({ "error": err_text })),
                started,
                &known_secrets,
            );
            append_log_entry(log_path.as_deref(), &entry, &known_secrets);
            return HookOutcome {
                stdout: None,
                log_entry: Some(entry),
            };
        }
    };

    let provider_name = response.provider_used.clone();
    let calibration = response.calibration;
    let fallback_reason = response.fallback_reason.clone();
    let mut evaluated = match evaluate_hook_response(opts.kind, &spec, response) {
        Ok(eval) => eval,
        Err(err) => {
            let entry = build_log_entry(
                opts,
                &event,
                "error",
                privacy_json,
                &preview_source,
                Some(provider_name),
                None,
                Some(json!({ "error": err.to_string() })),
                started,
                &known_secrets,
            );
            append_log_entry(log_path.as_deref(), &entry, &known_secrets);
            return HookOutcome {
                stdout: None,
                log_entry: Some(entry),
            };
        }
    };

    if spec.require_calibrated && !calibration.is_calibrated() {
        evaluated.verdict = "abstain".into();
        evaluated.decision["action"] = json!("suggest");
    }
    let mut entry = build_log_entry(
        opts,
        &event,
        "ok",
        privacy_json,
        &preview_source,
        Some(provider_name.clone()),
        Some(evaluated.verdict.clone()),
        Some(evaluated.decision.clone()),
        started,
        &known_secrets,
    );
    entry.calibration = Some(calibration);
    entry.fallback_reason = fallback_reason;
    append_log_entry(log_path.as_deref(), &entry, &known_secrets);

    let stdout = if opts.mode == HookMode::Active && evaluated.verdict != "abstain" {
        let mut advisory = json!({
            "hook": opts.kind.as_str(),
            "mode": opts.mode.as_str(),
            "verdict": evaluated.verdict,
            "confidence": evaluated.confidence,
            "decision": evaluated.decision,
            "provider": provider_name,
        });
        crate::config::scrub_json(&mut advisory, &known_secrets);
        serde_json::to_string(&advisory).ok()
    } else {
        None
    };

    HookOutcome {
        stdout,
        log_entry: Some(entry),
    }
}

fn load_hook_policy(cwd: &Path, name: &str) -> Result<PolicySpec, DecisionError> {
    if cwd.is_dir() {
        load_policy_in(cwd, name)
    } else {
        load_policy(name)
    }
}

fn skill_suggest_spec() -> PolicySpec {
    let mut criteria = BTreeMap::new();
    criteria.insert(
        "writing".into(),
        "Prose rewriting, style linting, documentation editing, or visual explanation pages."
            .into(),
    );
    criteria.insert(
        "brainstorm_spec".into(),
        "Design exploration, feature specification, or trade-off analysis before coding.".into(),
    );
    criteria.insert(
        "debug_diagnose".into(),
        "Bug investigation, failure reproduction, log triage, or root-cause analysis.".into(),
    );
    criteria.insert(
        "code_review".into(),
        "PR review, adversarial critique, security audit, or spec compliance verification.".into(),
    );
    criteria.insert(
        "testing_eval".into(),
        "Writing tests, empirical evaluation, benchmark calibration, or regression verification."
            .into(),
    );
    criteria.insert(
        "ui_design".into(),
        "Frontend layout, visual polish, custom icons, animations, or UX critique.".into(),
    );
    criteria.insert(
        "ops_workflow".into(),
        "Git hooks, CI workflows, deployment automation, sandboxes, or workspace hygiene.".into(),
    );
    criteria.insert(
        "none".into(),
        "No specialized workflow or skill category applies.".into(),
    );

    let mut questions = BTreeMap::new();
    questions.insert(
        "needs_skill".into(),
        Question::Noul {
            instructions: "Does this prompt clearly call for a specialized workflow or skill category rather than casual chat or an ordinary direct answer?".into(),
            criteria: Some(NoulCriteria::Descriptions {
                true_description: "The prompt asks for structured prose editing, planning, debugging, code review, testing/evaluation, UI design, or ops automation.".into(),
                false_description: "The prompt is casual conversation, ambiguous, or needs no specialized workflow.".into(),
            }),
        },
    );
    questions.insert(
        "skill_category".into(),
        Question::Choice {
            instructions: "Which workflow or skill category best fits this user prompt?".into(),
            criteria,
        },
    );

    PolicySpec {
        require_calibrated: false,
        name: "skill-suggest".into(),
        version: "1".into(),
        description: "Suggest a matching workflow or skill category from a developer prompt."
            .into(),
        privacy: PrivacyMode::PublicOnly,
        provider: None,
        model: None,
        questions,
        thresholds: crate::PolicyThresholds {
            accept: 0.75,
            reject: 0.25,
            abstain_below: 0.65,
        },
        primary_question: Some("needs_skill".into()),
        decision_rule: None,
        action: None,
    }
}

fn evaluate_hook_response(
    kind: HookKind,
    spec: &PolicySpec,
    response: DecisionResponse,
) -> Result<EvaluatedHook, DecisionError> {
    match kind {
        HookKind::AgentRoute => {
            let scope = response.answers.get("needs_specialist").ok_or_else(|| {
                DecisionError::Invalid("Missing 'needs_specialist' answer for agent-route".into())
            })?;
            let route = response.answers.get("route").ok_or_else(|| {
                DecisionError::Invalid("Missing 'route' answer for agent-route".into())
            })?;
            let cc = companion_choice(scope, route, &CompanionChoiceOptions::default())?;
            let confident = cc.action == "act" && cc.choice != "other";
            let verdict = if confident { "act" } else { "abstain" }.to_owned();
            let complexity = match response.answers.get("complexity") {
                Some(Answer::Score { score, .. }) => Some(*score),
                _ => None,
            };
            let mut decision = json!({
                "action": cc.action,
                "route": cc.choice,
                "scope_probability": cc.scope_probability,
                "choice_confidence": cc.choice_confidence,
            });
            if let Some(top) = cc.top_candidate {
                decision["top_candidate"] = json!(top);
            }
            if let Some(c) = complexity {
                decision["complexity"] = json!(c);
            }
            Ok(EvaluatedHook {
                verdict,
                confidence: cc.choice_confidence,
                decision,
            })
        }
        HookKind::SkillSuggest => {
            let scope = response.answers.get("needs_skill").ok_or_else(|| {
                DecisionError::Invalid("Missing 'needs_skill' answer for skill-suggest".into())
            })?;
            let category = response.answers.get("skill_category").ok_or_else(|| {
                DecisionError::Invalid("Missing 'skill_category' answer for skill-suggest".into())
            })?;
            let cc = companion_choice(scope, category, &CompanionChoiceOptions::default())?;
            let confident = cc.action == "act" && cc.choice != "none";
            let verdict = if confident { "act" } else { "abstain" }.to_owned();
            let mut decision = json!({
                "action": cc.action,
                "skill_category": cc.choice,
                "scope_probability": cc.scope_probability,
                "choice_confidence": cc.choice_confidence,
            });
            if let Some(top) = cc.top_candidate {
                decision["top_candidate"] = json!(top);
            }
            Ok(EvaluatedHook {
                verdict,
                confidence: cc.choice_confidence,
                decision,
            })
        }
        HookKind::DiffRiskGate => {
            let eval = evaluate_policy_answers(spec, response)?;
            let verdict = match eval.verdict {
                PolicyVerdict::Accept => "warn",
                PolicyVerdict::Reject => "allow",
                PolicyVerdict::Abstain => "abstain",
            }
            .to_owned();

            let mut decision = json!({
                "policy_verdict": eval.verdict,
                "confidence": eval.confidence,
            });
            if let Some(Answer::Noul { noul, .. }) = eval.response.answers.get("needs_deep_review")
            {
                decision["needs_deep_review"] = json!(noul);
            }
            if let Some(Answer::Noul { noul, .. }) = eval.response.answers.get("has_scope_creep") {
                decision["has_scope_creep"] = json!(noul);
            }
            if let Some(Answer::Score { score, .. }) = eval.response.answers.get("risk_level") {
                decision["risk_level"] = json!(score);
            }
            if let Some(Answer::Choice { choice, .. }) = eval.response.answers.get("review_tier") {
                decision["review_tier"] = json!(choice);
            }
            Ok(EvaluatedHook {
                verdict,
                confidence: eval.confidence,
                decision,
            })
        }
    }
}

fn initial_preview_source(event: &HookEvent, kind: HookKind) -> String {
    match kind {
        HookKind::DiffRiskGate => event
            .tool_command
            .clone()
            .or_else(|| event.tool_description.clone())
            .or_else(|| event.prompt.clone())
            .unwrap_or_default(),
        HookKind::AgentRoute | HookKind::SkillSuggest => event.prompt.clone().unwrap_or_default(),
    }
}

fn format_diff_input(event: &HookEvent, diff: &str) -> String {
    let mut out = String::new();
    if let Some(ref cmd) = event.tool_command {
        out.push_str("Command: ");
        out.push_str(cmd);
        out.push('\n');
    }
    if let Some(ref desc) = event.tool_description {
        out.push_str("Description: ");
        out.push_str(desc);
        out.push('\n');
    }
    if !out.is_empty() {
        out.push('\n');
    }
    out.push_str(truncate_utf8_bytes(diff, MAX_DIFF_BYTES));
    out
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn make_input_preview(raw: &str, known_secrets: &[&str]) -> String {
    // Scrub BEFORE truncating so partial tokens can never escape the regex.
    let scrubbed = scrub_secrets(raw, known_secrets);
    let collapsed = scrubbed.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut chars = collapsed.chars();
    let preview: String = chars.by_ref().take(INPUT_PREVIEW_MAX_CHARS).collect();
    let preview = if chars.next().is_some() {
        format!("{preview}...")
    } else {
        preview
    };
    scrub_secrets(&preview, known_secrets)
}

#[allow(clippy::too_many_arguments)]
fn build_log_entry(
    opts: &HookOptions,
    event: &HookEvent,
    status: &str,
    mut privacy: Value,
    preview_source: &str,
    provider: Option<String>,
    verdict: Option<String>,
    mut decision: Option<Value>,
    started: Instant,
    known_secrets: &[&str],
) -> HookLogEntry {
    crate::config::scrub_json(&mut privacy, known_secrets);
    if let Some(ref mut dec) = decision {
        crate::config::scrub_json(dec, known_secrets);
    }
    HookLogEntry {
        calibration: None,
        fallback_reason: None,
        timestamp_ms: unix_now_ms(),
        hook: opts.kind.as_str().to_owned(),
        event: scrub_secrets(&event.event_name, known_secrets),
        mode: opts.mode.as_str().to_owned(),
        status: status.to_owned(),
        privacy,
        input_preview: make_input_preview(preview_source, known_secrets),
        provider: provider.map(|p| scrub_secrets(&p, known_secrets)),
        verdict,
        decision,
        latency_ms: started.elapsed().as_millis() as u64,
    }
}

fn append_log_entry(path: Option<&Path>, entry: &HookLogEntry, known_secrets: &[&str]) {
    let Some(path) = path else {
        return;
    };
    let Ok(mut val) = serde_json::to_value(entry) else {
        return;
    };
    crate::config::scrub_json(&mut val, known_secrets);
    let Ok(line) = serde_json::to_string(&val) else {
        return;
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(file, "{line}");
    }
}

fn resolve_log_path(
    opts: &HookOptions,
    env: &BTreeMap<String, String>,
    key_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(ref explicit) = opts.log_path {
        return Some(explicit.clone());
    }
    if let Some(env_path) = env
        .get("DEKIDE_HOOK_LOG")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
    {
        if let Some(suffix) = env_path
            .strip_prefix("~/")
            .or_else(|| env_path.strip_prefix("~\\"))
        {
            let home = env
                .get("HOME")
                .or_else(|| env.get("USERPROFILE"))
                .map(PathBuf::from)
                .or_else(std::env::home_dir);
            if let Some(h) = home {
                return Some(h.join(suffix));
            }
        }
        return Some(PathBuf::from(env_path));
    }
    if opts.mode == HookMode::Shadow {
        return key_dir.map(|dir| dir.join("hook-decisions.jsonl"));
    }
    None
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn parse_git_diff_command(command: &str) -> Option<GitDiffInvocation> {
    let tokens = tokenize_command(command);
    if tokens.is_empty() {
        return None;
    }

    let first_name = Path::new(&tokens[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&tokens[0]);
    if !first_name.eq_ignore_ascii_case("git") && !first_name.eq_ignore_ascii_case("git.exe") {
        return None;
    }

    let mut idx = 1;
    let mut git_cwd: Option<PathBuf> = None;

    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if tok == "-C" {
            let dir = tokens.get(idx + 1)?;
            git_cwd = Some(PathBuf::from(dir));
            idx += 2;
        } else if let Some(dir) = tok.strip_prefix("-C") {
            if !dir.is_empty() {
                git_cwd = Some(PathBuf::from(dir));
            }
            idx += 1;
        } else if matches!(
            tok,
            "-c" | "--git-dir" | "--work-tree" | "--namespace" | "--config-env"
        ) {
            idx += 2;
        } else if tok.starts_with('-') {
            idx += 1;
        } else {
            break;
        }
    }

    if tokens.get(idx).map(String::as_str) != Some("diff") {
        return None;
    }
    idx += 1;

    let mut paths = Vec::new();
    let mut after_sep = false;
    while idx < tokens.len() {
        let tok = tokens[idx].as_str();
        if after_sep {
            paths.push(tok.to_owned());
        } else if tok == "--" {
            after_sep = true;
        }
        idx += 1;
    }

    Some(GitDiffInvocation { git_cwd, paths })
}

fn tokenize_command(command: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut chars = command.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_single {
            if ch == '\'' {
                in_single = false;
            } else {
                current.push(ch);
            }
            continue;
        }
        if in_double {
            match ch {
                '"' => in_double = false,
                '\\' if matches!(chars.peek(), Some('"' | '\\')) => {
                    if let Some(escaped) = chars.next() {
                        current.push(escaped);
                    }
                }
                other => current.push(other),
            }
            continue;
        }

        match ch {
            '\'' => in_single = true,
            '"' => in_double = true,
            c if c.is_whitespace() => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
            }
            '|' | ';' | '&' | '>' | '<' => {
                if !current.is_empty() {
                    tokens.push(std::mem::take(&mut current));
                }
                break;
            }
            other => current.push(other),
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn capture_staged_diff(cwd: &Path, paths: &[String], deadline: Instant) -> DiffCapture {
    if Instant::now() >= deadline {
        return DiffCapture::Timeout;
    }
    if !cwd.exists() {
        return DiffCapture::Empty;
    }

    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(cwd)
        .args(["diff", "--cached"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    if !paths.is_empty() {
        cmd.arg("--");
        for path in paths {
            cmd.arg(path);
        }
    }

    let Ok(mut child) = cmd.spawn() else {
        return DiffCapture::Empty;
    };

    let stdout_pipe = child.stdout.take();
    let reader = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(pipe) = stdout_pipe {
            let _ = pipe
                .take((MAX_DIFF_BYTES + 1024) as u64)
                .read_to_end(&mut buf);
        }
        buf
    });

    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let bytes = reader.join().unwrap_or_default();
                if !status.success() {
                    return DiffCapture::Empty;
                }
                let text = String::from_utf8_lossy(&bytes).into_owned();
                if text.trim().is_empty() {
                    return DiffCapture::Empty;
                }
                return DiffCapture::Diff(text);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return DiffCapture::Timeout;
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return DiffCapture::Empty;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_native_claude_and_antigravity_payloads() {
        let claude = parse_hook_payload(
            r#"{"session_id":"s1","cwd":"C:/repo","hook_event_name":"UserPromptSubmit","prompt":"Fix bug"}"#,
        )
        .unwrap();
        assert_eq!(claude.event_name, "UserPromptSubmit");
        assert_eq!(claude.cwd, PathBuf::from("C:/repo"));
        assert_eq!(claude.prompt.as_deref(), Some("Fix bug"));

        let pretool = parse_hook_payload(
            r#"{"session_id":"s2","cwd":"C:/repo","hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"git diff --cached -- README.md"}}"#,
        )
        .unwrap();
        assert_eq!(pretool.event_name, "PreToolUse");
        assert_eq!(pretool.tool_name.as_deref(), Some("Bash"));
        assert_eq!(
            pretool.tool_command.as_deref(),
            Some("git diff --cached -- README.md")
        );

        let agy = parse_hook_payload(
            r#"{"conversationId":"c1","workspacePaths":["C:/ws"],"hookEventName":"PreInvocation","lastUserInput":"Check tests"}"#,
        )
        .unwrap();
        assert_eq!(agy.event_name, "PreInvocation");
        assert_eq!(agy.cwd, PathBuf::from("C:/ws"));
        assert_eq!(agy.prompt.as_deref(), Some("Check tests"));

        assert!(parse_hook_payload("").is_none());
        assert!(parse_hook_payload("{invalid").is_none());
    }

    #[test]
    fn parses_git_diff_commands_and_rejects_unrelated_commands() {
        let inv = parse_git_diff_command("git diff --cached -- README.md src/lib.rs").unwrap();
        assert_eq!(inv.git_cwd, None);
        assert_eq!(inv.paths, vec!["README.md", "src/lib.rs"]);

        let inv_quoted = parse_git_diff_command(
            r#"git -C "sub dir" diff --staged -- "docs/my file.md" && echo ok"#,
        )
        .unwrap();
        assert_eq!(inv_quoted.git_cwd, Some(PathBuf::from("sub dir")));
        assert_eq!(inv_quoted.paths, vec!["docs/my file.md"]);

        assert!(parse_git_diff_command("cargo test").is_none());
        assert!(parse_git_diff_command("git status").is_none());
    }

    #[test]
    fn input_preview_scrubs_before_truncating() {
        let long_prefix = "a".repeat(235);
        let raw = format!("{long_prefix} AIzaSyFakeTestTokenForScrubbingOnly00000 tail");
        let preview = make_input_preview(&raw, &[]);
        assert!(!preview.contains("AIzaSy"));
        assert!(preview.ends_with("..."));
    }
}
