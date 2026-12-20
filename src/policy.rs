use crate::{
    Answer, DecisionClient, DecisionError, DecisionInput, DecisionRequest, DecisionResponse,
    PolicyEvaluation, PolicySpec, PolicyThresholds, PolicyVerdict, PrivacyCheckContext,
    PrivacyMode, Question, check_privacy_for_provider,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

const EMBEDDED_POLICIES: [(&str, &str); 4] = [
    (
        "spec-compliance",
        include_str!("../policies/spec-compliance.dekide.json"),
    ),
    (
        "test-value",
        include_str!("../policies/test-value.dekide.json"),
    ),
    (
        "visual-oracle",
        include_str!("../policies/visual-oracle.dekide.json"),
    ),
    (
        "workflow-gate",
        include_str!("../policies/workflow-gate.dekide.json"),
    ),
];

const EMBEDDED_LEGACY_PRESETS: [(&str, &str); 4] = [
    (
        "classify-item",
        include_str!("../presets/classify-item.json"),
    ),
    ("gate-review", include_str!("../presets/gate-review.json")),
    ("route-skill", include_str!("../presets/route-skill.json")),
    (
        "triage-thread",
        include_str!("../presets/triage-thread.json"),
    ),
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolicySummary {
    pub name: String,
    pub version: String,
    pub description: String,
    pub privacy: PrivacyMode,
    pub questions: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct PolicyEvalOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub long_context: bool,
    pub api_key: Option<String>,
    pub raw: bool,
    pub check_privacy: bool,
    pub allow_private: bool,
    pub is_hook: bool,
    pub cwd: Option<PathBuf>,
    pub env: Option<BTreeMap<String, String>>,
    pub cache_path: Option<PathBuf>,
    pub github_api_base: Option<String>,
    pub privacy_timeout: Option<Duration>,
}

impl Default for PolicyEvalOptions {
    fn default() -> Self {
        Self {
            provider: None,
            model: None,
            long_context: false,
            api_key: None,
            raw: false,
            check_privacy: true,
            allow_private: false,
            is_hook: false,
            cwd: None,
            env: None,
            cache_path: None,
            github_api_base: None,
            privacy_timeout: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct LegacyPreset {
    #[serde(default)]
    require_calibrated: bool,
    #[serde(default)]
    description: String,
    #[serde(default)]
    provider: Option<String>,
    #[serde(default)]
    model: Option<String>,
    questions: BTreeMap<String, Question>,
}

fn default_thresholds() -> PolicyThresholds {
    PolicyThresholds {
        accept: 0.75,
        reject: 0.25,
        abstain_below: 0.65,
    }
}

fn validate_policy(spec: &PolicySpec) -> Result<(), DecisionError> {
    if spec.name.trim().is_empty() {
        return Err(DecisionError::Invalid(
            "Policy name must be non-empty".into(),
        ));
    }
    if spec.questions.is_empty() {
        return Err(DecisionError::Invalid(
            "Policy must define at least one question".into(),
        ));
    }
    let t = &spec.thresholds;
    for (label, value) in [
        ("accept", t.accept),
        ("reject", t.reject),
        ("abstain_below", t.abstain_below),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(DecisionError::Invalid(format!(
                "Policy threshold '{label}' must be finite and within [0.0, 1.0]"
            )));
        }
    }
    if t.reject > t.accept {
        return Err(DecisionError::Invalid(
            "Policy reject threshold must not exceed accept threshold".into(),
        ));
    }
    if let Some(ref primary) = spec.primary_question
        && !spec.questions.contains_key(primary)
    {
        return Err(DecisionError::Invalid(format!(
            "Policy primary_question '{primary}' is not defined in questions"
        )));
    }
    Ok(())
}

fn parse_policy_json(text: &str, fallback_name: Option<&str>) -> Result<PolicySpec, DecisionError> {
    let raw: Value = serde_json::from_str(text).map_err(|e| {
        DecisionError::Invalid(format!(
            "Invalid policy JSON at line {}, column {}",
            e.line(),
            e.column()
        ))
    })?;

    if raw.get("thresholds").is_some() && raw.get("privacy").is_some() {
        let spec: PolicySpec = serde_json::from_value(raw)
            .map_err(|e| DecisionError::Invalid(format!("Invalid policy spec: {e}")))?;
        validate_policy(&spec)?;
        return Ok(spec);
    }

    if let Some(name) = fallback_name {
        let legacy: LegacyPreset = serde_json::from_value(raw)
            .map_err(|e| DecisionError::Invalid(format!("Invalid legacy preset spec: {e}")))?;
        return wrap_legacy_preset(name, legacy);
    }

    Err(DecisionError::Invalid(
        "Invalid policy spec: missing required policy fields (name, version, privacy, thresholds)"
            .into(),
    ))
}

fn wrap_legacy_preset(name: &str, preset: LegacyPreset) -> Result<PolicySpec, DecisionError> {
    let primary = preset
        .questions
        .iter()
        .find_map(|(k, q)| matches!(q, Question::Noul { .. }).then(|| k.clone()))
        .or_else(|| preset.questions.keys().next().cloned());

    let spec = PolicySpec {
        require_calibrated: preset.require_calibrated,
        name: name.to_owned(),
        version: "1".into(),
        description: preset.description,
        privacy: PrivacyMode::PublicOnly,
        provider: preset.provider,
        model: preset.model,
        questions: preset.questions,
        thresholds: default_thresholds(),
        primary_question: primary,
        decision_rule: None,
        action: None,
    };
    validate_policy(&spec)?;
    Ok(spec)
}

fn is_explicit_path(input: &str) -> bool {
    input.contains(['/', '\\', ':']) || input.ends_with(".json")
}

/// Load a policy by embedded name, local `policies/<name>.dekide.json`, explicit file path,
/// or legacy preset compatibility (`presets/<name>.json` or embedded preset).
pub fn load_policy(name_or_path: &str) -> Result<PolicySpec, DecisionError> {
    load_policy_in(Path::new("."), name_or_path)
}

pub fn load_policy_in(cwd: &Path, name_or_path: &str) -> Result<PolicySpec, DecisionError> {
    let trimmed = name_or_path.trim();
    if trimmed.is_empty() {
        return Err(DecisionError::Invalid(
            "Policy name or path is empty".into(),
        ));
    }

    let candidate_path = {
        let p = Path::new(trimmed);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            cwd.join(p)
        }
    };

    if is_explicit_path(trimmed) || candidate_path.is_file() {
        let text = fs::read_to_string(&candidate_path).map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not read policy file '{}' ({})",
                candidate_path.display(),
                e.kind()
            ))
        })?;
        let stem = candidate_path
            .file_name()
            .and_then(|s| s.to_str())
            .map(|s| {
                s.strip_suffix(".dekide.json")
                    .or_else(|| s.strip_suffix(".json"))
                    .unwrap_or(s)
            });
        return parse_policy_json(&text, stem);
    }

    if Path::new(trimmed).file_name().and_then(|s| s.to_str()) != Some(trimmed) {
        return Err(DecisionError::Invalid(
            "Expected a valid policy name or path".into(),
        ));
    }

    // 1. Local policies/<name>.dekide.json
    let local_policy = cwd.join("policies").join(format!("{trimmed}.dekide.json"));
    match fs::read_to_string(&local_policy) {
        Ok(text) => return parse_policy_json(&text, None),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(DecisionError::Invalid(format!(
                "Could not read local policy '{}' ({})",
                local_policy.display(),
                e.kind()
            )));
        }
    }

    // 2. Embedded starter policies
    if let Some((_, text)) = EMBEDDED_POLICIES.iter().find(|(n, _)| *n == trimmed) {
        return parse_policy_json(text, None);
    }

    // 3. Local legacy preset presets/<name>.json
    let local_preset = cwd.join("presets").join(format!("{trimmed}.json"));
    match fs::read_to_string(&local_preset) {
        Ok(text) => return parse_policy_json(&text, Some(trimmed)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(DecisionError::Invalid(format!(
                "Could not read legacy preset '{}' ({})",
                local_preset.display(),
                e.kind()
            )));
        }
    }

    // 4. Embedded legacy preset compatibility
    if let Some((_, text)) = EMBEDDED_LEGACY_PRESETS.iter().find(|(n, _)| *n == trimmed) {
        return parse_policy_json(text, Some(trimmed));
    }

    Err(DecisionError::Invalid(format!(
        "Unknown policy '{trimmed}'. Run dekide policies."
    )))
}

/// List embedded starter policies plus any local `policies/*.dekide.json` overrides/additions.
pub fn list_policies() -> Result<Vec<PolicySummary>, DecisionError> {
    list_policies_in(Path::new("."))
}

pub fn list_policies_in(cwd: &Path) -> Result<Vec<PolicySummary>, DecisionError> {
    let mut specs = BTreeMap::new();
    for &(name, text) in &EMBEDDED_POLICIES {
        let spec = parse_policy_json(text, None)?;
        specs.insert(name.to_owned(), spec);
    }

    let policies_dir = cwd.join("policies");
    match fs::read_dir(&policies_dir) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|e| {
                    DecisionError::Invalid(format!("Could not read policies directory: {e}"))
                })?;
                let path = entry.path();
                let is_file = entry.file_type().map(|ft| ft.is_file()).unwrap_or(false);
                if is_file
                    && let Some(file_name) = path.file_name().and_then(|s| s.to_str())
                    && file_name.ends_with(".dekide.json")
                {
                    let text = fs::read_to_string(&path).map_err(|e| {
                        DecisionError::Invalid(format!(
                            "Could not read policy file '{}' ({})",
                            path.display(),
                            e.kind()
                        ))
                    })?;
                    let spec = parse_policy_json(&text, None)?;
                    specs.insert(spec.name.clone(), spec);
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => {
            return Err(DecisionError::Invalid(format!(
                "Could not list policies directory: {e}"
            )));
        }
    }

    Ok(specs
        .into_values()
        .map(|spec| PolicySummary {
            name: spec.name,
            version: spec.version,
            description: spec.description,
            privacy: spec.privacy,
            questions: spec.questions.keys().cloned().collect(),
        })
        .collect())
}

/// Extract `(probability, confidence)` in `[0.0, 1.0]` from a `DecisionResponse` according to `spec`.
pub fn extract_policy_score(
    spec: &PolicySpec,
    res: &DecisionResponse,
) -> Result<(f64, f64), DecisionError> {
    if let Some(ref rule) = spec.decision_rule {
        let rule_obj = rule.as_object().ok_or_else(|| {
            DecisionError::Invalid("Policy decision_rule must be a JSON object".into())
        })?;
        match rule_obj.get("type").and_then(Value::as_str) {
            Some("weighted_noul") => return score_weighted_noul(rule_obj, res),
            Some("choice") => {
                let key = rule_obj
                    .get("question")
                    .and_then(Value::as_str)
                    .map(Ok)
                    .unwrap_or_else(|| primary_question_key(spec))?;
                return score_choice_answer(key, res, rule_obj.get("accept_choices"));
            }
            None if rule_obj.contains_key("accept_choices") => {
                let key = rule_obj
                    .get("question")
                    .and_then(Value::as_str)
                    .map(Ok)
                    .unwrap_or_else(|| primary_question_key(spec))?;
                return score_choice_answer(key, res, rule_obj.get("accept_choices"));
            }
            Some(other) => {
                return Err(DecisionError::Invalid(format!(
                    "Unsupported policy decision_rule type '{other}'"
                )));
            }
            None => {
                return Err(DecisionError::Invalid(
                    "Policy decision_rule must specify a supported 'type' or 'accept_choices'"
                        .into(),
                ));
            }
        }
    }

    let key = primary_question_key(spec)?;
    let answer = res.answers.get(key).ok_or_else(|| {
        DecisionError::Invalid(format!(
            "Decision response is missing primary policy question '{key}'"
        ))
    })?;

    match answer {
        Answer::Noul { noul, confidence } => Ok((noul.clamp(0.0, 1.0), confidence.clamp(0.0, 1.0))),
        Answer::Score {
            score,
            probabilities,
            legend,
            confidence,
        } => {
            let levels = match spec.questions.get(key) {
                Some(Question::Score { criteria, .. }) => criteria.len(),
                _ if !legend.is_empty() => legend.len(),
                _ => probabilities.len(),
            };
            let max_index = levels.saturating_sub(1).max(1) as f64;
            Ok((
                (score / max_index).clamp(0.0, 1.0),
                confidence.clamp(0.0, 1.0),
            ))
        }
        Answer::Choice { confidence, .. } => {
            let c = confidence.clamp(0.0, 1.0);
            Ok((c, c))
        }
        Answer::Box { .. } => Err(DecisionError::Invalid(
            "Box answers cannot be scored directly as a policy verdict".into(),
        )),
    }
}

fn primary_question_key(spec: &PolicySpec) -> Result<&str, DecisionError> {
    if let Some(ref key) = spec.primary_question {
        return Ok(key.as_str());
    }
    if spec.questions.len() == 1
        && let Some(key) = spec.questions.keys().next()
    {
        return Ok(key.as_str());
    }
    Err(DecisionError::Invalid(
        "Policy must define primary_question or decision_rule when it has multiple questions"
            .into(),
    ))
}

fn score_weighted_noul(
    rule: &serde_json::Map<String, Value>,
    res: &DecisionResponse,
) -> Result<(f64, f64), DecisionError> {
    let weights = rule
        .get("weights")
        .and_then(Value::as_object)
        .filter(|m| !m.is_empty())
        .ok_or_else(|| {
            DecisionError::Invalid(
                "weighted_noul decision_rule requires a non-empty 'weights' object".into(),
            )
        })?;

    let mut weighted_sum = 0.0;
    let mut abs_weight_sum = 0.0;

    for (key, weight_val) in weights {
        let weight = weight_val.as_f64().ok_or_else(|| {
            DecisionError::Invalid(format!("Non-numeric weight for question '{key}'"))
        })?;
        if !weight.is_finite() {
            return Err(DecisionError::Invalid(format!(
                "Non-finite weight for question '{key}'"
            )));
        }
        let Some(Answer::Noul { noul, .. }) = res.answers.get(key) else {
            return Err(DecisionError::Invalid(format!(
                "weighted_noul requires a noul answer for question '{key}'"
            )));
        };
        let term = if weight >= 0.0 { *noul } else { 1.0 - *noul };
        let abs_w = weight.abs();
        weighted_sum += abs_w * term;
        abs_weight_sum += abs_w;
    }

    if abs_weight_sum <= 0.0 {
        return Err(DecisionError::Invalid(
            "weighted_noul weights must have a positive total magnitude".into(),
        ));
    }

    let p = (weighted_sum / abs_weight_sum).clamp(0.0, 1.0);
    let c = p.max(1.0 - p).clamp(0.0, 1.0);
    Ok((p, c))
}

fn score_choice_answer(
    key: &str,
    res: &DecisionResponse,
    accept_choices: Option<&Value>,
) -> Result<(f64, f64), DecisionError> {
    let Some(Answer::Choice {
        choice,
        probabilities,
        confidence,
    }) = res.answers.get(key)
    else {
        return Err(DecisionError::Invalid(format!(
            "Choice decision_rule requires a choice answer for question '{key}'"
        )));
    };

    let c = confidence.clamp(0.0, 1.0);
    let Some(accept_val) = accept_choices else {
        return Ok((c, c));
    };
    let list = accept_val.as_array().ok_or_else(|| {
        DecisionError::Invalid("decision_rule.accept_choices must be an array of strings".into())
    })?;
    let mut accepted = Vec::with_capacity(list.len());
    for item in list {
        let s = item.as_str().ok_or_else(|| {
            DecisionError::Invalid("decision_rule.accept_choices entries must be strings".into())
        })?;
        accepted.push(s);
    }

    let p = if !probabilities.is_empty() {
        accepted
            .iter()
            .filter_map(|name| probabilities.get(*name))
            .sum::<f64>()
            .clamp(0.0, 1.0)
    } else if accepted.contains(&choice.as_str()) {
        1.0
    } else {
        0.0
    };

    Ok((p, c))
}

/// Apply selective-prediction thresholds to a `DecisionResponse` under `spec`.
pub fn evaluate_policy_answers(
    spec: &PolicySpec,
    res: DecisionResponse,
) -> Result<PolicyEvaluation, DecisionError> {
    validate_policy(spec)?;
    let (probability, confidence) = extract_policy_score(spec, &res)?;
    let verdict = if confidence < spec.thresholds.abstain_below {
        PolicyVerdict::Abstain
    } else if probability >= spec.thresholds.accept {
        PolicyVerdict::Accept
    } else if probability <= spec.thresholds.reject {
        PolicyVerdict::Reject
    } else {
        PolicyVerdict::Abstain
    };

    let downgrade = spec.require_calibrated
        && !res.calibration.is_calibrated()
        && verdict != PolicyVerdict::Abstain;
    Ok(PolicyEvaluation {
        calibration: res.calibration,
        calibration_downgrade: downgrade.then(|| {
            "Policy requires calibrated answers. The provider returned uncalibrated output.".into()
        }),
        suggested_action: downgrade.then(|| "suggest".into()),
        policy: spec.name.clone(),
        verdict: if downgrade {
            PolicyVerdict::Abstain
        } else {
            verdict
        },
        confidence,
        response: res,
    })
}

/// Evaluate an input against a `PolicySpec`, enforcing the Free-Tier privacy guard before calling
/// the provider when enabled.
pub fn evaluate_policy(
    client: &DecisionClient,
    spec: &PolicySpec,
    input: DecisionInput,
    opts: &PolicyEvalOptions,
) -> Result<PolicyEvaluation, DecisionError> {
    validate_policy(spec)?;

    let requested_provider = opts
        .provider
        .as_deref()
        .or(spec.provider.as_deref())
        .unwrap_or(&client.config.provider);
    let mut privacy = if opts.check_privacy && !opts.allow_private {
        let cwd = opts
            .cwd
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let env = opts
            .env
            .clone()
            .unwrap_or_else(|| client.config.effective_env());
        let ctx = PrivacyCheckContext {
            cwd,
            provider: String::new(),
            policy_privacy: spec.privacy,
            is_hook: opts.is_hook,
            env,
            cache_path: opts
                .cache_path
                .clone()
                .or_else(|| Some(client.config.key_dir.join("public-repo-cache.json"))),
            github_api_base: opts.github_api_base.clone(),
            timeout: opts
                .privacy_timeout
                .unwrap_or_else(|| Duration::from_millis(client.config.timeout_ms.min(5_000))),
        };
        Some(ctx)
    } else {
        None
    };

    let req = DecisionRequest {
        input,
        questions: spec.questions.clone(),
        provider: Some(requested_provider.to_owned()),
        model: opts.model.clone().or_else(|| spec.model.clone()),
        long_context: opts.long_context,
    };

    let mut res = client.decide_guarded(&req, opts.api_key.as_deref(), |provider| {
        privacy.as_mut().map(|ctx| {
            ctx.provider = provider.name().into();
            check_privacy_for_provider(ctx, provider)
        })
    })?;
    if !opts.raw {
        res.raw = None;
    }
    evaluate_policy_answers(spec, res)
}
