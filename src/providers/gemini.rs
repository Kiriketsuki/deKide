use super::{DecisionProvider, ProviderCall, normalize, validate};
use crate::{ContentBlock, DecisionError, DecisionInput, DecisionResponse, HttpTransport, Usage};
use serde_json::{Value, json};
use std::time::Instant;

pub const ENDPOINT: &str = "https://generativelanguage.googleapis.com/v1beta/decisions";
pub struct Gemini {
    endpoint: String,
}
impl Gemini {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
        }
    }
}
impl Default for Gemini {
    fn default() -> Self {
        Self::new(ENDPOINT)
    }
}

fn wire_block(block: &ContentBlock) -> Value {
    let mut value = json!(block);
    if let Some(obj) = value.as_object_mut()
        && let Some(url) = obj.remove("url")
    {
        obj.insert("uri".into(), url);
    }
    value
}
impl DecisionProvider for Gemini {
    fn name(&self) -> &str {
        "gemini"
    }
    fn display_name(&self) -> &str {
        "Google Gemini Decision 1"
    }
    fn default_model(&self) -> &str {
        "gemini-decision-1"
    }
    fn env_vars(&self) -> &[&str] {
        &["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    }
    fn primitives(&self) -> &[&str] {
        &["noul", "choice", "score"]
    }
    fn modalities(&self) -> &[&str] {
        &["text", "image", "audio", "video", "pdf"]
    }
    fn has_free_tier(&self) -> bool {
        true
    }
    fn free_tier_privacy_warning(&self) -> &str {
        "Google may use free-tier requests to improve its products. Use a paid-tier key for private data."
    }
    fn endpoint(&self) -> &str {
        &self.endpoint
    }
    fn decide(
        &self,
        call: &ProviderCall<'_>,
        http: &HttpTransport,
    ) -> Result<DecisionResponse, DecisionError> {
        validate(call, true)?;
        let input = match &call.request.input {
            DecisionInput::Json(v) => Value::String(v.to_string()),
            DecisionInput::Text(s) => Value::String(s.clone()),
            DecisionInput::Block(b) => wire_block(b),
            DecisionInput::Blocks(bs) => Value::Array(bs.iter().map(wire_block).collect()),
        };
        let payload = json!({"model":call.model,"input":input,"questions":call.request.questions});
        let start = Instant::now();
        let raw = http.post_json(
            self.name(),
            self.endpoint(),
            &[("x-goog-api-key", call.key())],
            &payload,
            &[call.key()],
        )?;
        let wire = &raw["usage"];
        let usage = Usage {
            input_tokens: wire["total_input_tokens"].as_u64().unwrap_or_default(),
            output_tokens: wire["total_output_tokens"].as_u64().unwrap_or_default(),
            by_modality: wire["input_tokens_by_modality"]
                .as_array()
                .cloned()
                .unwrap_or_default(),
            output_billed: false,
        };
        normalize(self.name(), call, raw, usage, start)
    }
}
