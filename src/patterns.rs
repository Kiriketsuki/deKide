use crate::{Answer, DecisionError};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Serialize)]
pub struct GateResult<'a> {
    pub action: &'static str,
    pub value: Value,
    pub confidence: f64,
    pub threshold: f64,
    pub answer: &'a Answer,
}
pub fn gate(answer: &Answer, threshold: f64) -> GateResult<'_> {
    let confidence = answer.confidence();
    let value = match answer {
        Answer::Choice { choice, .. } => json!(choice),
        Answer::Noul { noul, .. } => json!(*noul >= 0.5),
        Answer::Score { score, .. } => json!(score),
        Answer::Box { r#box, .. } => r#box.clone(),
    };
    GateResult {
        action: if confidence >= threshold {
            "act"
        } else {
            "escalate"
        },
        value,
        confidence,
        threshold,
        answer,
    }
}

pub struct CompanionChoiceOptions {
    pub scope_threshold: f64,
    pub choice_threshold: f64,
    pub fallback: String,
}
impl Default for CompanionChoiceOptions {
    fn default() -> Self {
        Self {
            scope_threshold: 0.6,
            choice_threshold: 0.7,
            fallback: "escalate".into(),
        }
    }
}
#[derive(Debug, Serialize)]
pub struct CompanionChoiceResult {
    pub action: &'static str,
    pub choice: String,
    pub top_candidate: Option<String>,
    pub scope_probability: f64,
    pub choice_confidence: f64,
}
pub fn companion_choice(
    scope_answer: &Answer,
    choice_answer: &Answer,
    opts: &CompanionChoiceOptions,
) -> Result<CompanionChoiceResult, DecisionError> {
    let (
        Answer::Noul { noul, .. },
        Answer::Choice {
            choice, confidence, ..
        },
    ) = (scope_answer, choice_answer)
    else {
        return Err(DecisionError::Invalid(
            "companion_choice requires a noul and a choice answer".into(),
        ));
    };
    let (action, selected, top_candidate) = if *noul < opts.scope_threshold {
        ("out_of_scope", &opts.fallback, None)
    } else if *confidence < opts.choice_threshold {
        ("escalate", &opts.fallback, Some(choice.clone()))
    } else {
        ("act", choice, None)
    };
    Ok(CompanionChoiceResult {
        action,
        choice: selected.clone(),
        top_candidate,
        scope_probability: *noul,
        choice_confidence: *confidence,
    })
}

#[derive(Debug, Serialize)]
pub struct WeightedScoreResult {
    pub score: f64,
    pub breakdown: BTreeMap<String, f64>,
}
pub fn weighted_score(
    answers: &BTreeMap<String, Answer>,
    weights: &BTreeMap<String, f64>,
) -> Result<WeightedScoreResult, DecisionError> {
    let mut breakdown = BTreeMap::new();
    let (mut total, mut weight_sum) = (0.0, 0.0);
    for (key, &weight) in weights {
        if !weight.is_finite() || weight < 0.0 {
            return Err(DecisionError::Invalid(
                "Weights must be finite and non-negative".into(),
            ));
        }
        let normalized = match answers.get(key) {
            Some(Answer::Noul { noul, .. }) => *noul,
            Some(Answer::Score {
                score,
                legend,
                probabilities,
                ..
            }) => {
                let levels = if legend.is_empty() {
                    probabilities.len()
                } else {
                    legend.len()
                };
                score / levels.saturating_sub(1).max(1) as f64
            }
            _ => {
                return Err(DecisionError::Invalid(
                    "Each weight requires a matching noul or score answer".into(),
                ));
            }
        };
        breakdown.insert(key.clone(), normalized);
        total += weight * normalized;
        weight_sum += weight;
    }
    Ok(WeightedScoreResult {
        score: if weight_sum > 0.0 {
            total / weight_sum
        } else {
            0.0
        },
        breakdown,
    })
}
#[derive(Debug, Serialize)]
pub struct TopScoreLevel {
    pub level: u64,
    pub probability: f64,
    pub label: Option<String>,
}
pub fn top_score_level(answer: &Answer) -> Option<TopScoreLevel> {
    let Answer::Score {
        probabilities,
        legend,
        ..
    } = answer
    else {
        return None;
    };
    probabilities
        .iter()
        .filter_map(|(key, &probability)| {
            Some(TopScoreLevel {
                level: key.parse().ok()?,
                probability,
                label: legend.get(key).cloned(),
            })
        })
        .max_by(|a, b| {
            a.probability
                .total_cmp(&b.probability)
                .then_with(|| b.level.cmp(&a.level))
        })
}
