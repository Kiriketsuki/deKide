use dekide::*;
use std::sync::Arc;

struct Local;
impl DecisionProvider for Local {
    fn name(&self) -> &str {
        "local"
    }
    fn default_model(&self) -> &str {
        "prefix-check"
    }
    fn requires_auth(&self) -> bool {
        false
    }
    fn primitives(&self) -> &[&str] {
        &["noul"]
    }
    fn decide(
        &self,
        call: &ProviderCall<'_>,
        _: &HttpTransport,
    ) -> Result<DecisionResponse, DecisionError> {
        let DecisionInput::Text(input) = &call.request.input else {
            return Err(DecisionError::Invalid("Expected text".into()));
        };
        let mut answers = std::collections::BTreeMap::new();
        for (key, q) in &call.request.questions {
            if !matches!(q, Question::Noul { .. }) {
                return Err(DecisionError::Invalid("Expected a noul question".into()));
            }
            answers.insert(
                key.clone(),
                Answer::Noul {
                    noul: if input.starts_with("TODO") { 1.0 } else { 0.0 },
                    confidence: 1.0,
                },
            );
        }
        Ok(DecisionResponse {
            provider: self.name().into(),
            provider_used: self.name().into(),
            fallback_reason: None,
            calibration: Default::default(),
            model: call.model.into(),
            latency_ms: 0,
            answers,
            usage: Usage::default(),
            raw: None,
        })
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut client = DecisionClient::new(Config::load()?);
    client.registry.register(Arc::new(Local))?;
    let req = DecisionRequest {
        provider: Some("local".into()),
        model: None,
        long_context: false,
        input: DecisionInput::Text("TODO update the example".into()),
        questions: [(
            "task".into(),
            Question::Noul {
                instructions: "Does this line start with TODO?".into(),
                criteria: None,
            },
        )]
        .into(),
    };
    let result = client.decide(&req)?;
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}
