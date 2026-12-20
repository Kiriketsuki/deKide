use crate::{
    Config, DecisionProvider, DecisionRequest, DecisionResponse, ProviderCall, ProviderRegistry,
    scrub_secrets,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime},
};

#[derive(Debug)]
pub enum DecisionError {
    Invalid(String),
    Transport(String),
    Api {
        provider: String,
        status: u16,
        code: Option<String>,
        message: String,
    },
}
impl fmt::Display for DecisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(msg) | Self::Transport(msg) => f.write_str(msg),
            Self::Api {
                provider,
                status,
                code,
                message,
            } => {
                write!(f, "{provider} API error ({status})")?;
                if let Some(code) = code {
                    write!(f, " [{code}]")?;
                }
                write!(f, ": {message}")
            }
        }
    }
}
impl std::error::Error for DecisionError {}

impl DecisionError {
    fn scrub(self, keys: &[&str]) -> Self {
        let clean = |s: String| scrub_secrets(&s, keys);
        match self {
            Self::Invalid(s) => Self::Invalid(clean(s)),
            Self::Transport(s) => Self::Transport(clean(s)),
            Self::Api {
                provider,
                status,
                code,
                message,
            } => Self::Api {
                provider: clean(provider),
                status,
                code: code.map(clean),
                message: clean(message),
            },
        }
    }
}

#[derive(Clone)]
pub struct HttpTransport {
    pub(crate) deadline: Option<Instant>,
    agent: ureq::Agent,
    pub max_retries: u32,
    sleep: Arc<dyn Fn(Duration) + Send + Sync>,
}
impl HttpTransport {
    pub fn new(timeout: Duration) -> Self {
        let agent = ureq::Agent::config_builder()
            .timeout_global(Some(timeout))
            .http_status_as_error(false)
            .max_redirects(0)
            .build()
            .new_agent();
        Self {
            agent,
            deadline: None,
            max_retries: 2,
            sleep: Arc::new(std::thread::sleep),
        }
    }
    pub fn with_sleep(mut self, sleep: impl Fn(Duration) + Send + Sync + 'static) -> Self {
        self.sleep = Arc::new(sleep);
        self
    }
    /// POST one JSON payload. Reuse the same authenticated request for bounded retries.
    pub fn post_json(
        &self,
        provider: &str,
        url: &str,
        headers: &[(&str, &str)],
        payload: &Value,
        known_secrets: &[&str],
    ) -> Result<Value, DecisionError> {
        let body = payload.to_string();
        for attempt in 0..=self.max_retries {
            let mut request = self
                .agent
                .post(url)
                .header("Content-Type", "application/json");
            for &(key, value) in headers {
                request = request.header(key, value);
            }
            if let Some(deadline) = self.deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(DecisionError::Transport("Hook timeout".into()));
                }
                request = request.config().timeout_global(Some(remaining)).build();
            }
            let mut response = match request.send(body.as_bytes()) {
                Ok(r) => r,
                Err(e) => {
                    if attempt < self.max_retries
                        && matches!(
                            e,
                            ureq::Error::Io(_)
                                | ureq::Error::Timeout(_)
                                | ureq::Error::ConnectionFailed
                        )
                    {
                        (self.sleep)(Duration::from_millis(400 * (u64::from(attempt) + 1)));
                        continue;
                    }
                    return Err(DecisionError::Transport(format!(
                        "HTTP request to {provider} failed: {}",
                        scrub_secrets(&e.to_string(), known_secrets)
                    )));
                }
            };
            let status = response.status().as_u16();
            if attempt < self.max_retries
                && matches!(status, 408 | 429 | 500 | 502 | 503 | 504 | 529)
            {
                let delay = response
                    .headers()
                    .get("retry-after")
                    .and_then(|h| h.to_str().ok())
                    .and_then(retry_after)
                    .unwrap_or_else(|| Duration::from_millis(500 * (u64::from(attempt) + 1)));
                drop(response);
                (self.sleep)(delay);
                continue;
            }
            if (200..300).contains(&status) {
                let bytes = response.body_mut().read_to_vec().map_err(|_| {
                    DecisionError::Transport("Could not read decision response body".into())
                })?;
                let mut value = serde_json::from_slice(&bytes)
                    .map_err(|_| DecisionError::Invalid("Provider returned invalid JSON".into()))?;
                crate::config::scrub_json(&mut value, known_secrets);
                return Ok(value);
            }
            let text = response.body_mut().read_to_string().unwrap_or_default();
            let raw: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
            let code = raw
                .pointer("/error/code")
                .or(raw.get("code"))
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                });
            let msg = raw
                .pointer("/error/message")
                .or(raw.get("detail"))
                .or(raw.get("message"))
                .and_then(Value::as_str)
                .unwrap_or(&text);
            return Err(DecisionError::Api {
                provider: provider.into(),
                status,
                code: code.map(|s| scrub_secrets(&s, known_secrets)),
                message: scrub_secrets(msg, known_secrets)
                    .chars()
                    .take(512)
                    .collect(),
            });
        }
        unreachable!("the final attempt always returns")
    }
}

fn retry_after(value: &str) -> Option<Duration> {
    let delay = if let Ok(seconds) = value.trim().parse::<u64>() {
        Duration::from_secs(seconds)
    } else {
        httpdate::parse_http_date(value)
            .ok()?
            .duration_since(SystemTime::now())
            .unwrap_or_default()
    };
    Some(delay.min(Duration::from_secs(30)))
}

#[derive(Default)]
pub struct CircuitBreaker {
    failures: Mutex<BTreeMap<String, (Instant, u32)>>,
}

impl CircuitBreaker {
    fn key(name: &str, endpoint: &str) -> String {
        format!("{name}\0{endpoint}")
    }
    fn is_open(&self, key: &str) -> bool {
        self.failures
            .lock()
            .unwrap()
            .get(key)
            .is_some_and(|(until, _)| Instant::now() < *until)
    }
    fn failure(&self, key: &str, base_ms: u64) {
        let mut failures = self.failures.lock().unwrap();
        let multiplier = failures.get(key).map_or(1, |(_, prior)| (prior * 2).min(4));
        let delay = Duration::from_millis(base_ms.saturating_mul(multiplier.into()).min(300_000));
        failures.insert(key.into(), (Instant::now() + delay, multiplier));
    }
    fn success(&self, key: &str) {
        self.failures.lock().unwrap().remove(key);
    }
}

impl DecisionError {
    fn transient(&self) -> bool {
        match self {
            Self::Transport(_)
            | Self::Api {
                status: 402 | 408 | 429 | 500..=599,
                ..
            } => true,
            Self::Api {
                status: 403,
                code,
                message,
                ..
            } => {
                let msg = format!("{} {message}", code.as_deref().unwrap_or_default())
                    .to_ascii_lowercase()
                    .replace(['_', '-'], " ");
                ["quota", "rate limit", "ratelimit", "resource exhausted"]
                    .iter()
                    .any(|s| msg.contains(s))
            }
            _ => false,
        }
    }
}

pub struct DecisionClient {
    pub circuit_breaker: Arc<CircuitBreaker>,
    pub config: Config,
    pub registry: ProviderRegistry,
    pub http: HttpTransport,
}
impl DecisionClient {
    pub fn new(config: Config) -> Self {
        let http = HttpTransport::new(Duration::from_millis(config.timeout_ms));
        let registry = ProviderRegistry::from_config(&config);
        Self {
            circuit_breaker: Arc::default(),
            config,
            registry,
            http,
        }
    }
    pub fn decide(&self, req: &DecisionRequest) -> Result<DecisionResponse, DecisionError> {
        self.decide_with_key(req, None)
    }
    pub fn decide_with_key(
        &self,
        req: &DecisionRequest,
        api_key: Option<&str>,
    ) -> Result<DecisionResponse, DecisionError> {
        self.decide_guarded(req, api_key, |_| None)
    }

    pub fn provider_report(&self) -> Result<Value, DecisionError> {
        let mut rows = Vec::new();
        for p in self.registry.list() {
            let key = self.config.resolve_api_key(p, None)?;
            rows.push(json!({
                "name": p.name(),
                "displayName": p.display_name(),
                "defaultModel": p.default_model(),
                "primitives": p.primitives(),
                "modalities": p.modalities(),
                "hasFreeTier": p.has_free_tier(),
                "privacyNote": p.free_tier_privacy_warning(),
                "envVars": p.env_var_names(),
                "endpoint":p.endpoint(),
                "requiresAuth":p.requires_auth(),
                "isLocal":crate::is_loopback_url(p.endpoint()),
                "configured": key.is_some() || !p.requires_auth(),
                "keySource": key.map(|k| k.source).unwrap_or_else(|| "missing".into())
            }));
        }
        let mut report = json!({"defaultProvider":self.config.provider,"providers":rows});
        let secrets = self.known_secrets();
        crate::config::scrub_json(
            &mut report,
            &secrets.iter().map(String::as_str).collect::<Vec<_>>(),
        );
        Ok(report)
    }

    pub(crate) fn known_secrets(&self) -> Vec<String> {
        self.registry
            .list()
            .filter_map(|p| {
                self.config
                    .resolve_api_key(p, None)
                    .ok()
                    .flatten()
                    .map(|k| k.expose().to_owned())
            })
            .collect()
    }

    pub(crate) fn decide_guarded(
        &self,
        req: &DecisionRequest,
        api_key: Option<&str>,
        mut guard: impl FnMut(&dyn DecisionProvider) -> Option<crate::PrivacyDecision>,
    ) -> Result<DecisionResponse, DecisionError> {
        enum Candidate<'a> {
            Provider(&'a dyn DecisionProvider),
            Unknown(String),
        }

        let primary = self.registry.resolve(
            req.provider.as_deref().unwrap_or(&self.config.provider),
            &self.config,
            api_key,
        )?;
        let mut candidates = vec![Candidate::Provider(primary)];
        let mut seen_resolved = vec![primary.name().to_owned()];
        let mut seen_unknown: Vec<String> = Vec::new();
        for name in &self.config.fallback_providers {
            let trimmed = name.trim();
            if trimmed.is_empty() {
                continue;
            }
            match self.registry.resolve(trimmed, &self.config, None) {
                Ok(p) => {
                    if !seen_resolved
                        .iter()
                        .any(|other| other.eq_ignore_ascii_case(p.name()))
                    {
                        seen_resolved.push(p.name().to_owned());
                        candidates.push(Candidate::Provider(p));
                    }
                }
                Err(_) => {
                    let lower = trimmed.to_ascii_lowercase();
                    if !seen_unknown.iter().any(|u| u == &lower) {
                        seen_unknown.push(lower);
                        candidates.push(Candidate::Unknown(trimmed.to_owned()));
                    }
                }
            }
        }
        let secrets = self.known_secrets();
        let keys: Vec<_> = secrets.iter().map(String::as_str).chain(api_key).collect();
        let mut reasons = Vec::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let provider = match candidate {
                Candidate::Provider(p) => *p,
                Candidate::Unknown(name) => {
                    reasons.push(format!("{name}: unknown_provider"));
                    continue;
                }
            };
            let name = provider.name();
            let breaker_key = CircuitBreaker::key(name, provider.endpoint());
            let has_remaining_provider = candidates[i + 1..]
                .iter()
                .any(|c| matches!(c, Candidate::Provider(_)));
            let last = !has_remaining_provider;
            if !last && self.circuit_breaker.is_open(&breaker_key) {
                reasons.push(format!("{name}: circuit_open"));
                continue;
            }
            if let Some(crate::PrivacyDecision::Block { reason }) = guard(provider) {
                reasons.push(format!("{name}: privacy_blocked ({reason})"));
                if last {
                    return Err(DecisionError::Invalid(scrub_secrets(
                        &format!("Privacy guard blocked {}", reasons.join("; ")),
                        &keys,
                    )));
                }
                continue;
            }
            // A request override belongs only to the primary. Never forward its key to a fallback.
            let explicit = if i == 0 { api_key } else { None };
            // A provider without required auth can still take an optional key, for example
            // llama-server started with --api-key. Resolve the key for every provider.
            let key = self.config.resolve_api_key(provider, explicit)?;
            if provider.requires_auth() && key.is_none() {
                if last {
                    return Err(DecisionError::Invalid(format!(
                        "Missing API key for {name}. Set {} or supply a key file.",
                        provider.env_var_names().join(" or ")
                    )));
                }
                reasons.push(format!("{name}: missing_api_key"));
                continue;
            }
            let model = req
                .model
                .as_deref()
                .filter(|_| i == 0)
                .or_else(|| self.configured_model(provider))
                .unwrap_or(provider.default_model());
            let call = ProviderCall {
                request: req,
                model,
                api_key: key.as_ref(),
            };
            let mut http = self.http.clone();
            if !last {
                http.max_retries = 0;
            }
            match provider.decide(&call, &http) {
                Ok(mut res) => {
                    self.circuit_breaker.success(&breaker_key);
                    res.provider_used = name.into();
                    if let Some(raw) = &mut res.raw {
                        crate::config::scrub_json(raw, &keys);
                    }
                    res.fallback_reason =
                        (!reasons.is_empty()).then(|| scrub_secrets(&reasons.join("; "), &keys));
                    return Ok(res);
                }
                Err(err) => {
                    if !err.transient() {
                        return Err(err.scrub(&keys));
                    }
                    if !last {
                        self.circuit_breaker
                            .failure(&breaker_key, self.config.circuit_breaker_cooldown_ms);
                    }
                    let err = err.scrub(&keys);
                    if last {
                        return Err(err);
                    }
                    reasons.push(format!("{name}: {err}"));
                }
            }
        }
        Err(DecisionError::Transport(scrub_secrets(
            &reasons.join("; "),
            &keys,
        )))
    }
    fn configured_model(&self, p: &dyn DecisionProvider) -> Option<&str> {
        match p.name() {
            "gemini" => self.config.gemini_model.as_deref(),
            "typesafe" => self.config.typesafe_model.as_deref(),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn breaker_backoff_is_bounded_and_resets_on_success() {
        let breaker = CircuitBreaker::default();
        let check = |base, seconds| {
            let start = Instant::now();
            breaker.failure("lab", base);
            let until = breaker.failures.lock().unwrap()["lab"].0;
            let delay = Duration::from_secs(seconds);
            assert!(until >= start + delay && until <= Instant::now() + delay);
        };
        for seconds in [30, 60, 120, 120] {
            check(30_000, seconds);
        }
        assert!(breaker.is_open("lab"));
        assert!(!breaker.is_open("other"));
        breaker.success("lab");
        assert!(!breaker.is_open("lab"));
        check(30_000, 30);
        check(u64::MAX, 300);
    }

    #[test]
    fn past_retry_dates_are_immediate_and_invalid_headers_use_backoff() {
        assert_eq!(
            retry_after("Fri, 01 Jan 1999 00:00:00 GMT"),
            Some(Duration::ZERO)
        );
        assert_eq!(retry_after("-1"), None);
        assert_eq!(retry_after("not a date"), None);
        assert_eq!(retry_after("0"), Some(Duration::ZERO));
    }
}
