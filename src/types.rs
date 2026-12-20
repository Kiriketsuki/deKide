use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, try_from = "Value")]
pub enum DecisionInput {
    Text(String),
    Block(ContentBlock),
    Blocks(Vec<ContentBlock>),
    Json(Value),
}

impl TryFrom<Value> for DecisionInput {
    type Error = serde_json::Error;
    fn try_from(value: Value) -> Result<Self, Self::Error> {
        let is_block = |v: &Value| {
            matches!(
                v.get("type").and_then(Value::as_str),
                Some("text" | "image" | "audio" | "video" | "document")
            )
        };
        match value {
            Value::String(text) => Ok(Self::Text(text)),
            Value::Array(items) if items.iter().all(is_block) => items
                .into_iter()
                .map(serde_json::from_value)
                .collect::<Result<Vec<_>, _>>()
                .map(Self::Blocks),
            obj if is_block(&obj) => serde_json::from_value(obj).map(Self::Block),
            json => Ok(Self::Json(json)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum ContentBlock {
    Text { text: String },
    Image(Media),
    Audio(Media),
    Video(Media),
    Document(Media),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Media {
    #[serde(alias = "media_type")]
    pub mime_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data: Option<String>,
    #[serde(alias = "uri", skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum NoulCriteria {
    Descriptions {
        true_description: String,
        false_description: String,
    },
    Other(Value),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Question {
    Noul {
        instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        criteria: Option<NoulCriteria>,
    },
    Choice {
        instructions: String,
        criteria: BTreeMap<String, String>,
    },
    Score {
        instructions: String,
        criteria: Vec<String>,
    },
    Box {
        instructions: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        criteria: Option<Value>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f64,
        confidence: f64,
    },
    Choice {
        choice: String,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
        confidence: f64,
    },
    Score {
        score: f64,
        #[serde(default)]
        probabilities: BTreeMap<String, f64>,
        #[serde(default)]
        legend: BTreeMap<String, String>,
        confidence: f64,
    },
    Box {
        #[serde(rename = "box")]
        r#box: Value,
        confidence: f64,
    },
}
impl Answer {
    pub fn confidence(&self) -> f64 {
        match self {
            Self::Noul { confidence, .. }
            | Self::Choice { confidence, .. }
            | Self::Score { confidence, .. }
            | Self::Box { confidence, .. } => *confidence,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRequest {
    #[serde(alias = "state")]
    pub input: DecisionInput,
    pub questions: BTreeMap<String, Question>,
    pub provider: Option<String>,
    pub model: Option<String>,
    #[serde(default, alias = "longContext")]
    pub long_context: bool,
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub output_billed: bool,
    pub by_modality: Vec<Value>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Calibration {
    Native,
    Logprobs,
    #[default]
    Uncalibrated,
}
impl Calibration {
    pub fn is_calibrated(self) -> bool {
        self != Self::Uncalibrated
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Logprobs => "logprobs",
            Self::Uncalibrated => "uncalibrated",
        }
    }
}
fn is_false(value: &bool) -> bool {
    !value
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionResponse {
    #[serde(default)]
    pub provider_used: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
    #[serde(default)]
    pub calibration: Calibration,
    pub provider: String,
    pub model: String,
    pub latency_ms: u64,
    pub answers: BTreeMap<String, Answer>,
    pub usage: Usage,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub raw: Option<Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrivacyMode {
    PublicOnly,
    PaidOrPrivate,
    Any,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyThresholds {
    pub accept: f64,
    pub reject: f64,
    pub abstain_below: f64,
}

/// Action metadata is interpreted by the policy consumer.
pub type PolicyAction = BTreeMap<String, Value>;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicySpec {
    #[serde(default, skip_serializing_if = "is_false")]
    pub require_calibrated: bool,
    pub name: String,
    pub version: String,
    pub description: String,
    pub privacy: PrivacyMode,
    pub provider: Option<String>,
    pub model: Option<String>,
    pub questions: BTreeMap<String, Question>,
    pub thresholds: PolicyThresholds,
    pub primary_question: Option<String>,
    pub decision_rule: Option<Value>,
    pub action: Option<PolicyAction>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PolicyVerdict {
    Accept,
    Reject,
    Abstain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PolicyEvaluation {
    #[serde(default)]
    pub calibration: Calibration,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub calibration_downgrade: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suggested_action: Option<String>,
    pub policy: String,
    pub verdict: PolicyVerdict,
    pub confidence: f64,
    pub response: DecisionResponse,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn policy_and_custom_noul_criteria_round_trip() {
        let wire = json!({
            "name":"triage","version":"1","description":"Classify a public report",
            "privacy":"public_only","provider":null,"model":null,
            "questions":{"ok":{"type":"noul","instructions":"Ready?","criteria":{"true_description":"yes","false_description":"no","context":{"score":2}}}},
            "thresholds":{"accept":0.8,"reject":0.2,"abstain_below":0.7},
            "primary_question":"ok","decision_rule":null,"action":{"accept":"continue"}
        });
        let policy: PolicySpec = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(serde_json::to_value(policy).unwrap(), wire);
        assert_eq!(
            serde_json::to_value(PolicyVerdict::Abstain).unwrap(),
            "abstain"
        );
    }

    #[test]
    fn recognized_media_requires_its_fields() {
        let bad = json!({"type":"image","data":"AQI="});
        assert!(serde_json::from_value::<DecisionInput>(bad.clone()).is_err());
        assert!(serde_json::from_value::<DecisionInput>(json!([bad])).is_err());
        assert!(matches!(
            serde_json::from_value::<DecisionInput>(json!({"type":"issue","id":1})).unwrap(),
            DecisionInput::Json(_)
        ));
    }
}
