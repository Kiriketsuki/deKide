pub mod gemini;
pub mod openai_compat;
pub mod typesafe;

use crate::{
    Answer, ApiKey, Config, ContentBlock, DecisionError, DecisionInput, DecisionRequest,
    DecisionResponse, HttpTransport, Question, Usage,
};
pub use gemini::Gemini;
pub use openai_compat::{CompatKind, OpenAiCompatProvider};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc, time::Instant};
pub use typesafe::TypeSafe;

pub struct ProviderCall<'a> {
    pub request: &'a DecisionRequest,
    pub model: &'a str,
    pub api_key: Option<&'a ApiKey>,
}
impl ProviderCall<'_> {
    pub fn key(&self) -> &str {
        self.api_key.map(ApiKey::expose).unwrap_or_default()
    }
}

pub trait DecisionProvider: Send + Sync {
    fn name(&self) -> &str;
    fn display_name(&self) -> &str {
        self.name()
    }
    fn default_model(&self) -> &str;
    fn env_vars(&self) -> &[&str] {
        &[]
    }
    fn env_var_names(&self) -> Vec<String> {
        self.env_vars().iter().map(|s| s.to_string()).collect()
    }
    fn primitives(&self) -> &[&str] {
        &[]
    }
    fn modalities(&self) -> &[&str] {
        &["text"]
    }
    fn has_free_tier(&self) -> bool {
        false
    }
    fn free_tier_privacy_warning(&self) -> &str {
        ""
    }
    fn requires_auth(&self) -> bool {
        true
    }
    fn endpoint(&self) -> &str {
        ""
    }
    fn decide(
        &self,
        req: &ProviderCall<'_>,
        http: &HttpTransport,
    ) -> Result<DecisionResponse, DecisionError>;
}

pub struct ProviderRegistry {
    providers: Vec<Arc<dyn DecisionProvider>>,
}
impl Default for ProviderRegistry {
    fn default() -> Self {
        Self::with_endpoints(None, None)
    }
}
impl ProviderRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub(crate) fn with_endpoints(gemini: Option<&str>, typesafe: Option<&str>) -> Self {
        Self::build(gemini, typesafe, None)
    }
    fn build(gemini: Option<&str>, typesafe: Option<&str>, config: Option<&Config>) -> Self {
        // The order of native providers is part of the CLI and MCP interface.
        let mut registry = Self {
            providers: vec![
                Arc::new(Gemini::new(gemini.unwrap_or(gemini::ENDPOINT))),
                Arc::new(TypeSafe::new(typesafe.unwrap_or(typesafe::ENDPOINT))),
            ],
        };
        for provider in OpenAiCompatProvider::builtins(config) {
            registry.providers.push(Arc::new(provider));
        }
        if let Some(cfg) = config {
            for (name, def) in &cfg.providers {
                if registry.get(name).is_none() {
                    let _ =
                        registry.register(Arc::new(OpenAiCompatProvider::new(name, def.clone())));
                }
            }
        }
        registry
    }
    pub(crate) fn from_config(cfg: &Config) -> Self {
        Self::build(
            cfg.gemini_endpoint.as_deref(),
            cfg.typesafe_endpoint.as_deref(),
            Some(cfg),
        )
    }
    pub(crate) fn reload(&self, old: &Config, fresh: &Config) -> Self {
        let mut reg = Self::from_config(fresh);
        for p in &self.providers {
            if !old.providers.contains_key(p.name()) && reg.get(p.name()).is_none() {
                let _ = reg.register(Arc::clone(p));
            }
        }
        reg
    }
    /// Clone this registry with updated built-in endpoints while preserving custom providers.
    pub fn clone_with_endpoints(&self, gemini: Option<&str>, typesafe: Option<&str>) -> Self {
        let mut reg = Self::with_endpoints(gemini, typesafe);
        for p in &self.providers {
            if !matches!(p.name(), "gemini" | "typesafe") {
                let _ = reg.register(Arc::clone(p));
            }
        }
        reg
    }
    pub fn register(&mut self, p: Arc<dyn DecisionProvider>) -> Result<(), DecisionError> {
        if p.name().is_empty()
            || !p
                .name()
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            || p.name().eq_ignore_ascii_case("auto")
        {
            return Err(DecisionError::Invalid(
                "Invalid or reserved provider name".into(),
            ));
        }
        if let Some(slot) = self
            .providers
            .iter_mut()
            .find(|old| old.name().eq_ignore_ascii_case(p.name()))
        {
            *slot = p;
        } else {
            self.providers.push(p);
        }
        Ok(())
    }
    pub fn list(&self) -> impl Iterator<Item = &dyn DecisionProvider> {
        self.providers.iter().map(Arc::as_ref)
    }
    pub fn get(&self, name: &str) -> Option<&dyn DecisionProvider> {
        self.list()
            .find(|p| p.name().eq_ignore_ascii_case(name.trim()))
    }
    pub fn resolve(
        &self,
        name: &str,
        config: &Config,
        api_key: Option<&str>,
    ) -> Result<&dyn DecisionProvider, DecisionError> {
        if !name.trim().eq_ignore_ascii_case("auto") {
            return self.get(name).ok_or_else(|| {
                DecisionError::Invalid("Unknown decision provider. Run dekide providers.".into())
            });
        }
        for p in self.list() {
            if config.resolve_api_key(p, api_key)?.is_some() {
                return Ok(p);
            }
        }
        if let Some(p) = self.list().find(|p| !p.requires_auth()) {
            return Ok(p);
        }
        Err(DecisionError::Invalid(
            "No configured decision provider. Run dekide doctor to check keys.".into(),
        ))
    }
}

fn invalid(msg: &str) -> DecisionError {
    DecisionError::Invalid(msg.into())
}
fn validate(call: &ProviderCall<'_>, gemini: bool) -> Result<(), DecisionError> {
    let qs = &call.request.questions;
    if qs.is_empty() || (gemini && qs.len() > 1000) {
        return Err(invalid("Invalid question count for provider"));
    }
    for (key, q) in qs {
        if gemini
            && (!(1..=64).contains(&key.len())
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_')))
        {
            return Err(invalid(
                "Invalid Gemini question key. Use 1–64 ASCII letters, digits, underscores or hyphens.",
            ));
        }
        let limit = if gemini { 255 } else { usize::MAX };
        let instructions = match q {
            Question::Noul { instructions, .. } => instructions,
            Question::Choice {
                instructions,
                criteria,
            } => {
                if !(2..=limit).contains(&criteria.len()) {
                    return Err(invalid("Invalid number of choice options"));
                }
                instructions
            }
            Question::Score {
                instructions,
                criteria,
            } => {
                if !(2..=limit).contains(&criteria.len())
                    || criteria.iter().any(|s| s.trim().is_empty())
                {
                    return Err(invalid("Invalid score levels"));
                }
                instructions
            }
            Question::Box { instructions, .. } => {
                if gemini {
                    return Err(invalid("Gemini does not support box questions"));
                }
                instructions
            }
        };
        if instructions.trim().is_empty() {
            return Err(invalid("Question instructions must be non-empty"));
        }
    }
    match &call.request.input {
        DecisionInput::Text(s) if s.trim().is_empty() => Err(invalid("Empty text input")),
        DecisionInput::Json(Value::Null) => Err(invalid("Missing input")),
        DecisionInput::Blocks(blocks) if blocks.is_empty() => {
            Err(invalid("Empty content block list"))
        }
        DecisionInput::Blocks(blocks) => blocks.iter().try_for_each(validate_block),
        DecisionInput::Block(block) => validate_block(block),
        _ => Ok(()),
    }
}

fn validate_block(block: &ContentBlock) -> Result<(), DecisionError> {
    match block {
        ContentBlock::Text { text } if text.trim().is_empty() => Err(invalid("Empty text block")),
        ContentBlock::Text { .. } => Ok(()),
        ContentBlock::Image(m)
        | ContentBlock::Audio(m)
        | ContentBlock::Video(m)
        | ContentBlock::Document(m) => {
            if m.mime_type.trim().is_empty()
                || m.url.is_some() == m.data.is_some()
                || m.url
                    .as_ref()
                    .or(m.data.as_ref())
                    .is_none_or(|s| s.trim().is_empty())
            {
                Err(invalid(
                    "Media requires a MIME type and exactly one non-empty data or URL field",
                ))
            } else {
                Ok(())
            }
        }
    }
}

fn normalize(
    provider: &str,
    call: &ProviderCall<'_>,
    raw: Value,
    usage: Usage,
    start: Instant,
) -> Result<DecisionResponse, DecisionError> {
    let wire = raw["answers"]
        .as_object()
        .ok_or_else(|| invalid("Provider response is missing answers"))?;
    if wire.len() != call.request.questions.len() {
        return Err(invalid("Unexpected answer count in provider response"));
    }
    let mut answers = BTreeMap::new();
    for (name, question) in &call.request.questions {
        let mut value = wire
            .get(name)
            .ok_or_else(|| invalid("Missing answer for requested question"))?
            .clone();
        if value["type"] == "noul"
            && value.get("confidence").is_none()
            && let Some(p) = value["noul"].as_f64()
        {
            value["confidence"] = json!(p.max(1.0 - p));
        }
        // TypeSafe can explicitly report unavailable box confidence. Keep gates conservative.
        if value["type"] == "box" && value.get("confidence") == Some(&Value::Null) {
            value["confidence"] = json!(0.0);
        }
        let answer: Answer =
            serde_json::from_value(value).map_err(|_| invalid("Malformed provider answer"))?;
        let valid = match (&answer, question) {
            (Answer::Noul { noul, .. }, Question::Noul { .. }) => (0.0..=1.0).contains(noul),
            (Answer::Choice { choice, .. }, Question::Choice { criteria, .. }) => {
                criteria.contains_key(choice)
            }
            (Answer::Score { score, .. }, Question::Score { criteria, .. }) => {
                (0.0..=(criteria.len() - 1) as f64).contains(score)
            }
            (Answer::Box { .. }, Question::Box { .. }) => true,
            _ => false,
        };
        if !valid || !(0.0..=1.0).contains(&answer.confidence()) {
            return Err(invalid("Answer does not match requested question"));
        }
        answers.insert(name.clone(), answer);
    }
    Ok(DecisionResponse {
        provider: provider.into(),
        provider_used: provider.into(),
        fallback_reason: None,
        calibration: crate::Calibration::Native,
        model: raw["model"].as_str().unwrap_or(call.model).into(),
        latency_ms: start.elapsed().as_millis() as u64,
        usage,
        answers,
        raw: Some(raw),
    })
}
