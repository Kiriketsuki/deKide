use super::{DecisionProvider, ProviderCall, invalid, normalize, validate};
use crate::{ContentBlock, DecisionError, DecisionInput, DecisionResponse, HttpTransport, Usage};
use serde_json::{Map, Value, json};
use std::time::Instant;

pub const ENDPOINT: &str = "https://api.typesafe.ai/v1/systemone";
pub struct TypeSafe {
    endpoint: String,
}
impl TypeSafe {
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
        }
    }
}
impl Default for TypeSafe {
    fn default() -> Self {
        Self::new(ENDPOINT)
    }
}

fn state(call: &ProviderCall<'_>, assets: &mut Map<String, Value>) -> Result<Value, DecisionError> {
    let blocks = match &call.request.input {
        DecisionInput::Text(s) => return Ok(json!(s)),
        DecisionInput::Json(v) => return Ok(v.clone()),
        DecisionInput::Block(b) => std::slice::from_ref(b),
        DecisionInput::Blocks(bs) => bs,
    };
    // The service substitutes each asset name wherever it occurs in the request.
    let questions = json!(call.request.questions).to_string();
    let mut index = 0;
    let mut values = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text } => values.push(json!(text)),
            ContentBlock::Image(m) => {
                let format = match m.mime_type.as_str() {
                    "image/png" => "png",
                    "image/jpeg" => "jpeg",
                    _ => return Err(invalid("TypeSafe images must be PNG or JPEG")),
                };
                let data = m
                    .data
                    .as_ref()
                    .ok_or_else(|| invalid("TypeSafe images require inline base64 data"))?;
                let token = loop {
                    let token = format!("__dekide_image_{index}__");
                    index += 1;
                    if !questions.contains(&token)
                        && !blocks
                            .iter()
                            .any(|b| matches!(b,ContentBlock::Text{text} if text.contains(&token)))
                    {
                        break token;
                    }
                };
                assets.insert(
                    token.clone(),
                    json!({"type":"image","format":format,"data_base64":data}),
                );
                values.push(json!(token));
            }
            _ => return Err(invalid("TypeSafe supports text and inline images")),
        }
    }
    if values.len() == 1 {
        Ok(values.remove(0))
    } else {
        Ok(Value::Array(values))
    }
}
impl DecisionProvider for TypeSafe {
    fn name(&self) -> &str {
        "typesafe"
    }
    fn display_name(&self) -> &str {
        "TypeSafe AI Jev"
    }
    fn default_model(&self) -> &str {
        "jev-latest"
    }
    fn env_vars(&self) -> &[&str] {
        &["TYPESAFE_API_KEY"]
    }
    fn primitives(&self) -> &[&str] {
        &["noul", "choice", "score", "box"]
    }
    fn modalities(&self) -> &[&str] {
        &["text", "image"]
    }
    fn free_tier_privacy_warning(&self) -> &str {
        "TypeSafe requires a paid balance."
    }
    fn endpoint(&self) -> &str {
        &self.endpoint
    }
    fn decide(
        &self,
        call: &ProviderCall<'_>,
        http: &HttpTransport,
    ) -> Result<DecisionResponse, DecisionError> {
        validate(call, false)?;
        let bearer = format!("Bearer {}", call.key());
        let mut headers = vec![("Authorization", bearer.as_str())];
        if call.request.long_context {
            headers.push(("TypeSafe-Danger-Zone-Long-Context", "true"));
        }
        let mut assets = Map::new();
        let mut payload = json!({"model":call.model,"questions":call.request.questions,"state":state(call,&mut assets)?});
        if !assets.is_empty() {
            payload["assets"] = Value::Object(assets);
            headers.push(("TypeSafe-Danger-Zone-Images", "true"));
        }
        let start = Instant::now();
        let raw = http.post_json(
            self.name(),
            self.endpoint(),
            &headers,
            &payload,
            &[call.key()],
        )?;
        let usage = Usage {
            input_tokens: raw["usage"]["input_tokens"].as_u64().unwrap_or_default(),
            output_tokens: raw["usage"]["output_tokens"].as_u64().unwrap_or_default(),
            ..Default::default()
        };
        normalize(self.name(), call, raw, usage, start)
    }
}
