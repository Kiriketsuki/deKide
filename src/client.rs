use crate::{
    Config, DecisionProvider, DecisionRequest, DecisionResponse, ProviderCall, ProviderRegistry,
    scrub_secrets,
};
use serde_json::Value;
use std::{
    fmt,
    sync::Arc,
    time::{Duration, SystemTime},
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

pub struct HttpTransport {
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

pub struct DecisionClient {
    pub config: Config,
    pub registry: ProviderRegistry,
    pub http: HttpTransport,
}
impl DecisionClient {
    pub fn new(config: Config) -> Self {
        let http = HttpTransport::new(Duration::from_millis(config.timeout_ms));
        let registry = ProviderRegistry::with_endpoints(
            config.gemini_endpoint.as_deref(),
            config.typesafe_endpoint.as_deref(),
        );
        Self {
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
        let provider = self.registry.resolve(
            req.provider.as_deref().unwrap_or(&self.config.provider),
            &self.config,
            api_key,
        )?;
        let key = if provider.requires_auth() {
            Some(
                self.config
                    .resolve_api_key(provider, api_key)?
                    .ok_or_else(|| {
                        DecisionError::Invalid(format!(
                            "Missing API key for {}. Set {} or supply a key file.",
                            provider.name(),
                            provider.env_vars().join(" or ")
                        ))
                    })?,
            )
        } else {
            None
        };
        let model = req
            .model
            .as_deref()
            .or_else(|| self.configured_model(provider))
            .unwrap_or(provider.default_model());
        let call = ProviderCall {
            request: req,
            model,
            api_key: key.as_ref(),
        };
        provider
            .decide(&call, &self.http)
            .map_err(|e| e.scrub(&[call.key()]))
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
