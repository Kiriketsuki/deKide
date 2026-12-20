use super::{DecisionProvider, ProviderCall, invalid, validate};
use crate::{
    Answer, Calibration, Config, ContentBlock, CustomProviderConfig, DecisionError, DecisionInput,
    DecisionResponse, HttpTransport, Question, Usage, is_loopback_url,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json, value::RawValue};
use std::{collections::BTreeMap, time::Instant};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
pub enum CompatKind {
    #[default]
    #[serde(
        rename = "openai-compat",
        alias = "openai_compat",
        alias = "openai_chat"
    )]
    #[value(name = "openai-compat")]
    OpenAiChat,
    #[serde(rename = "gemini-generative", alias = "gemini_generative")]
    GeminiGenerative,
}

pub struct OpenAiCompatProvider {
    name: String,
    def: CustomProviderConfig,
    env: &'static [&'static str],
}

impl OpenAiCompatProvider {
    pub fn new(name: &str, def: CustomProviderConfig) -> Self {
        Self {
            name: name.into(),
            def,
            env: &[],
        }
    }

    pub(super) fn builtins(cfg: Option<&Config>) -> [Self; 3] {
        // llama-server listens on port 9931 by default. The 127.0.0.1 literal avoids the
        // Windows delay where localhost resolves to ::1 first.
        let llama = "http://127.0.0.1:9931/v1";
        // The generic endpoint stays a separate loopback default, so a vLLM, LM Studio or
        // other server never shares its settings with the llama.cpp provider.
        let compat = cfg
            .and_then(|c| c.openai_compat_endpoint.as_deref())
            .unwrap_or("http://127.0.0.1:8000/v1");
        // The general OpenAI cloud key must never go to a local server. A loopback endpoint
        // reads only its own variable and key file.
        let compat_env: &'static [&'static str] = if is_loopback_url(compat) {
            &["DEKIDE_OPENAI_COMPAT_API_KEY"]
        } else {
            &["DEKIDE_OPENAI_COMPAT_API_KEY", "OPENAI_API_KEY"]
        };
        let builtin =
            |name: &str, label: &str, endpoint: &str, model: &str, env, no_auth, kind| Self {
                name: name.into(),
                env,
                def: CustomProviderConfig {
                    endpoint: endpoint.into(),
                    model: model.into(),
                    display_name: Some(label.into()),
                    api_key_env: None,
                    no_auth,
                    free_tier: kind == CompatKind::GeminiGenerative,
                    kind,
                },
            };
        [
            builtin(
                "llama_cpp",
                "llama.cpp",
                cfg.and_then(|c| c.llama_cpp_endpoint.as_deref())
                    .unwrap_or(llama),
                cfg.and_then(|c| c.llama_cpp_model.as_deref())
                    .unwrap_or("local"),
                &["DEKIDE_LLAMA_CPP_API_KEY", "LLAMA_API_KEY"],
                true,
                CompatKind::OpenAiChat,
            ),
            builtin(
                "openai_compat",
                "OpenAI compatible",
                compat,
                cfg.and_then(|c| c.openai_compat_model.as_deref())
                    .unwrap_or("gpt-4o-mini"),
                compat_env,
                is_loopback_url(compat),
                CompatKind::OpenAiChat,
            ),
            builtin(
                "gemini-flash-lite",
                "Gemini Flash-Lite",
                cfg.and_then(|c| c.gemini_flash_lite_endpoint.as_deref())
                    .unwrap_or("https://generativelanguage.googleapis.com/v1beta/models"),
                cfg.and_then(|c| c.gemini_flash_lite_model.as_deref())
                    .unwrap_or("gemini-2.5-flash-lite"),
                &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                false,
                CompatKind::GeminiGenerative,
            ),
        ]
    }

    fn send(&self, call: &ProviderCall<'_>, http: &HttpTransport) -> Result<Value, DecisionError> {
        let gemini = self.def.kind == CompatKind::GeminiGenerative;
        let schema = response_schema(call, gemini)?;
        let instructions = format!(
            "Return only a JSON object with an answers object keyed by question. For noul use {{\"answer\":true}} or {{\"answer\":false}}. For choice use {{\"choice\":\"key\"}}. For score use {{\"level\":0}} with a zero-based criterion index. Questions: {}",
            json!(call.request.questions)
        );
        let parts = input_parts(&call.request.input, gemini)?;
        let base = self.endpoint().trim_end_matches('/');
        let key = call.key();
        if gemini {
            let url = if base.contains(":generateContent") {
                base.to_owned()
            } else {
                format!("{base}/{}:generateContent", call.model)
            };
            let mut payload = json!({
                "systemInstruction":{"parts":[{"text":instructions}]},
                "contents":[{"role":"user","parts":parts}],
                "generationConfig":{"temperature":0.0,"responseMimeType":"application/json","responseSchema":schema,"responseLogprobs":true,"logprobs":5}
            });
            let headers = if key.is_empty() {
                vec![]
            } else {
                vec![("x-goog-api-key", key)]
            };
            return match http.post_json(self.name(), &url, &headers, &payload, &[key]) {
                Err(DecisionError::Api {
                    status: 400 | 422, ..
                }) => {
                    if let Some(cfg) = payload["generationConfig"].as_object_mut() {
                        cfg.remove("responseLogprobs");
                        cfg.remove("logprobs");
                    }
                    http.post_json(self.name(), &url, &headers, &payload, &[key])
                }
                result => result,
            };
        }
        let url = if base.ends_with("/chat/completions") {
            base.to_owned()
        } else {
            format!("{base}/chat/completions")
        };
        let auth = format!("Bearer {key}");
        let headers = if key.is_empty() {
            vec![]
        } else {
            vec![("Authorization", auth.as_str())]
        };
        let content = if parts.len() == 1 && parts[0]["type"] == "text" {
            parts[0]["text"].clone()
        } else {
            Value::Array(parts)
        };
        let mut payload = json!({
            "model":call.model,"temperature":0.0,"stream":false,"logprobs":true,"top_logprobs":5,
            "messages":[{"role":"system","content":instructions},{"role":"user","content":content}],
            "response_format":{"type":"json_schema","json_schema":{"name":"decisions","strict":true,"schema":schema}}
        });
        // Each 400 or 422 removes one feature. The schema goes first and the logprobs go
        // second, so a server that only rejects strict schemas still returns calibration data.
        for stage in 0..3 {
            match http.post_json(self.name(), &url, &headers, &payload, &[key]) {
                Err(DecisionError::Api {
                    status: 400 | 422, ..
                }) => {
                    let Some(obj) = payload.as_object_mut() else {
                        return Err(invalid("Chat payload is not an object"));
                    };
                    match stage {
                        0 => {
                            obj.insert("response_format".into(), json!({"type":"json_object"}));
                        }
                        1 => {
                            obj.remove("logprobs");
                            obj.remove("top_logprobs");
                        }
                        _ => {
                            obj.remove("response_format");
                        }
                    }
                }
                result => return result,
            }
        }
        http.post_json(self.name(), &url, &headers, &payload, &[key])
    }
}

impl DecisionProvider for OpenAiCompatProvider {
    fn name(&self) -> &str {
        &self.name
    }
    fn display_name(&self) -> &str {
        self.def.display_name.as_deref().unwrap_or(&self.name)
    }
    fn default_model(&self) -> &str {
        &self.def.model
    }
    fn endpoint(&self) -> &str {
        &self.def.endpoint
    }
    fn env_vars(&self) -> &[&str] {
        self.env
    }
    fn env_var_names(&self) -> Vec<String> {
        self.env
            .iter()
            .map(|s| s.to_string())
            .chain(self.def.api_key_env.clone())
            .collect()
    }
    fn requires_auth(&self) -> bool {
        !self.def.no_auth
    }
    fn has_free_tier(&self) -> bool {
        self.def.free_tier || self.def.kind == CompatKind::GeminiGenerative
    }
    fn free_tier_privacy_warning(&self) -> &str {
        if self.has_free_tier() {
            "Use a paid tier for private data."
        } else {
            ""
        }
    }
    fn primitives(&self) -> &[&str] {
        &["noul", "choice", "score"]
    }
    fn modalities(&self) -> &[&str] {
        &["text", "image"]
    }
    fn decide(
        &self,
        call: &ProviderCall<'_>,
        http: &HttpTransport,
    ) -> Result<DecisionResponse, DecisionError> {
        validate(call, false)?;
        let start = Instant::now();
        let raw = self.send(call, http)?;
        let gemini = self.def.kind == CompatKind::GeminiGenerative;
        let (content, usage) = if gemini {
            let parts = raw["candidates"][0]["content"]["parts"]
                .as_array()
                .ok_or_else(|| invalid("Missing Gemini content"))?;
            (
                parts
                    .iter()
                    .filter(|p| p["thought"] != true)
                    .filter_map(|p| p["text"].as_str())
                    .collect::<String>(),
                Usage {
                    input_tokens: raw["usageMetadata"]["promptTokenCount"]
                        .as_u64()
                        .unwrap_or_default(),
                    output_tokens: raw["usageMetadata"]["candidatesTokenCount"]
                        .as_u64()
                        .unwrap_or_default(),
                    ..Default::default()
                },
            )
        } else {
            (
                raw["choices"][0]["message"]["content"]
                    .as_str()
                    .ok_or_else(|| invalid("Missing chat content"))?
                    .to_owned(),
                Usage {
                    input_tokens: raw["usage"]["prompt_tokens"].as_u64().unwrap_or_default(),
                    output_tokens: raw["usage"]["completion_tokens"]
                        .as_u64()
                        .unwrap_or_default(),
                    ..Default::default()
                },
            )
        };
        let tokens = decision_tokens(&raw, &content, gemini);
        let fields = answer_fields(&content, call)?;
        let mut answers = BTreeMap::new();
        let mut calibration = Calibration::Logprobs;
        for (name, q) in &call.request.questions {
            let field = fields
                .get(name)
                .ok_or_else(|| invalid("Missing requested answer"))?;
            let (answer, measured) = parse_answer(q, field, &content, &tokens)?;
            if !measured {
                calibration = Calibration::Uncalibrated;
            }
            answers.insert(name.clone(), answer);
        }
        Ok(DecisionResponse {
            provider: self.name.clone(),
            provider_used: self.name.clone(),
            fallback_reason: None,
            calibration,
            model: raw[if gemini { "modelVersion" } else { "model" }]
                .as_str()
                .unwrap_or(call.model)
                .into(),
            latency_ms: start.elapsed().as_millis() as u64,
            answers,
            usage,
            raw: Some(raw),
        })
    }
}

fn input_parts(input: &DecisionInput, gemini: bool) -> Result<Vec<Value>, DecisionError> {
    let text = |s: &str| {
        if gemini {
            json!({"text":s})
        } else {
            json!({"type":"text","text":s})
        }
    };
    let blocks = match input {
        DecisionInput::Text(s) => return Ok(vec![text(s)]),
        DecisionInput::Json(v) => return Ok(vec![text(&v.to_string())]),
        DecisionInput::Block(b) => std::slice::from_ref(b),
        DecisionInput::Blocks(bs) => bs.as_slice(),
    };
    blocks
        .iter()
        .map(|b| {
            Ok(match b {
                ContentBlock::Text { text: s } => text(s),
                ContentBlock::Image(m) if gemini => match &m.data {
                    Some(data) => json!({"inlineData":{"mimeType":m.mime_type,"data":data}}),
                    None => json!({"fileData":{"mimeType":m.mime_type,"fileUri":m.url}}),
                },
                ContentBlock::Image(m) => {
                    let url = m.url.clone().unwrap_or_else(|| {
                        format!(
                            "data:{};base64,{}",
                            m.mime_type,
                            m.data.as_deref().unwrap_or_default()
                        )
                    });
                    json!({"type":"image_url","image_url":{"url":url}})
                }
                _ => return Err(invalid("Only text, JSON and images are supported")),
            })
        })
        .collect()
}

fn response_schema(call: &ProviderCall<'_>, gemini: bool) -> Result<Value, DecisionError> {
    let object = |props: Value| {
        let required = props.as_object().unwrap().keys().collect::<Vec<_>>();
        let mut schema = json!({"type":"object","properties":props,"required":required});
        if !gemini {
            schema["additionalProperties"] = json!(false);
        }
        schema
    };
    let mut questions = json!({});
    for (name, q) in &call.request.questions {
        questions[name] = object(match q {
            Question::Noul { .. } => json!({"answer":{"type":"boolean"}}),
            Question::Choice { criteria, .. } => {
                json!({"choice":{"type":"string","enum":criteria.keys().collect::<Vec<_>>()}})
            }
            Question::Score { criteria, .. } => {
                json!({"level":{"type":"integer","minimum":0,"maximum":criteria.len()-1}})
            }
            Question::Box { .. } => {
                return Err(invalid("Chat providers do not support box questions"));
            }
        });
    }
    Ok(object(json!({"answers":object(questions)})))
}

type Fields<'a> = BTreeMap<String, &'a RawValue>;

// Borrow the exact JSON slices so offsets include fences, escapes and repeated values.
fn answer_fields<'a>(
    content: &'a str,
    call: &ProviderCall<'_>,
) -> Result<Fields<'a>, DecisionError> {
    for (offset, _) in content.match_indices('{') {
        let mut stream =
            serde_json::Deserializer::from_str(&content[offset..]).into_iter::<Fields>();
        let Some(Ok(mut fields)) = stream.next() else {
            continue;
        };
        if let Some(inner) = fields.get("answers")
            && let Ok(nested) = serde_json::from_str::<Fields>(inner.get())
            && call
                .request
                .questions
                .keys()
                .all(|k| nested.contains_key(k))
        {
            fields = nested;
        }
        if call
            .request
            .questions
            .keys()
            .all(|k| fields.contains_key(k))
        {
            return Ok(fields);
        }
    }
    Err(invalid("Missing or invalid JSON answers"))
}

struct Token<'a> {
    start: usize,
    end: usize,
    top: &'a Value,
}

fn decision_tokens<'a>(raw: &'a Value, content: &str, gemini: bool) -> Vec<Token<'a>> {
    let result = &raw["candidates"][0]["logprobsResult"];
    let chosen = if gemini {
        &result["chosenCandidates"]
    } else {
        &raw["choices"][0]["logprobs"]["content"]
    };
    let mut offset = 0;
    let mut tokens = Vec::new();
    for (i, t) in chosen.as_array().into_iter().flatten().enumerate() {
        let Some(token) = t["token"].as_str() else {
            break;
        };
        if !content[offset..].starts_with(token) {
            break;
        }
        let end = offset + token.len();
        let top = if gemini {
            &result["topCandidates"][i]["candidates"]
        } else {
            &t["top_logprobs"]
        };
        if top.is_array() {
            tokens.push(Token {
                start: offset,
                end,
                top,
            });
        }
        offset = end;
    }
    tokens
}

type Distribution = BTreeMap<String, f64>;

fn outcome(q: &Question, s: &str) -> Option<String> {
    let s = s.trim().trim_matches(['"', ',', '}', ']']).trim();
    if s.is_empty() {
        return None;
    }
    match q {
        Question::Noul { .. } => match s.to_ascii_lowercase().as_str() {
            "true" | "yes" => Some("true".into()),
            "false" | "no" => Some("false".into()),
            _ => None,
        },
        Question::Choice { criteria, .. } => {
            if criteria.contains_key(s) {
                return Some(s.into());
            }
            let mut matches = criteria.keys().filter(|k| {
                k.get(..s.len())
                    .is_some_and(|prefix| prefix.eq_ignore_ascii_case(s))
            });
            let key = matches.next()?;
            matches.next().is_none().then(|| key.clone())
        }
        Question::Score { criteria, .. } => s
            .parse::<usize>()
            .ok()
            .filter(|i| *i < criteria.len())
            .map(|i| i.to_string()),
        Question::Box { .. } => None,
    }
}

fn distribution(
    q: &Question,
    raw: &str,
    content: &str,
    tokens: &[Token],
    selected: &str,
) -> Option<Distribution> {
    let offset =
        raw.as_ptr() as usize - content.as_ptr() as usize + usize::from(raw.starts_with('"'));
    let t = tokens
        .iter()
        .find(|t| t.start <= offset && offset < t.end)?;
    let prefix = &content[t.start..offset];
    if outcome(q, &content[offset..t.end])? != selected {
        return None;
    }
    let mut masses = Distribution::new();
    for alt in t.top.as_array()? {
        let Some(token) = alt["token"].as_str() else {
            continue;
        };
        let token = token.strip_prefix(prefix).unwrap_or(token);
        let Some(k) = outcome(q, token) else { continue };
        let Some(lp) = alt["logprob"]
            .as_f64()
            .or_else(|| alt["logProbability"].as_f64())
        else {
            continue;
        };
        if lp > 0.0 || lp.exp() == 0.0 {
            continue;
        }
        *masses.entry(k).or_default() += lp.exp();
    }
    // A single observed alternative cannot establish certainty.
    if masses.len() < 2 || !masses.contains_key(selected) {
        return None;
    }
    let sum = masses.values().sum::<f64>();
    for prob in masses.values_mut() {
        *prob /= sum;
    }
    Some(masses)
}

fn parse_answer(
    q: &Question,
    field: &RawValue,
    content: &str,
    tokens: &[Token],
) -> Result<(Answer, bool), DecisionError> {
    let keys: &[&str] = match q {
        Question::Noul { .. } => &["answer", "value", "noul", "probability"],
        Question::Choice { .. } => &["choice", "answer", "value"],
        Question::Score { .. } => &["level", "score", "answer", "value"],
        Question::Box { .. } => return Err(invalid("Unsupported box question")),
    };
    let fields = serde_json::from_str::<Fields>(field.get()).unwrap_or_default();
    let raw = keys
        .iter()
        .find_map(|k| fields.get(*k))
        .copied()
        .unwrap_or(field)
        .get();
    let value: Value = serde_json::from_str(raw).map_err(|_| invalid("Invalid answer"))?;
    let text = value.as_str().unwrap_or(raw).trim();
    let confidence = fields
        .get("confidence")
        .and_then(|c| c.get().parse::<f64>().ok())
        .filter(|v| (0.0..=1.0).contains(v));
    let probs = |selected: &str| distribution(q, raw, content, tokens, selected);
    match q {
        Question::Noul { .. } => {
            let p = match text.to_ascii_lowercase().as_str() {
                "yes" | "true" => 1.0,
                "no" | "false" => 0.0,
                _ => text
                    .parse::<f64>()
                    .ok()
                    .filter(|v| (0.0..=1.0).contains(v))
                    .ok_or_else(|| invalid("Invalid noul answer"))?,
            };
            let dist = probs(if p >= 0.5 { "true" } else { "false" });
            let noul = dist.as_ref().map_or(p, |d| d["true"]);
            let certainty = noul.max(1.0 - noul);
            Ok((
                Answer::Noul {
                    noul,
                    confidence: if dist.is_some() {
                        certainty
                    } else {
                        confidence.unwrap_or(certainty)
                    },
                },
                dist.is_some(),
            ))
        }
        Question::Choice { criteria, .. } => {
            let choice = criteria
                .get_key_value(text)
                .map(|(k, _)| k)
                .or_else(|| criteria.keys().find(|k| k.eq_ignore_ascii_case(text)))
                .ok_or_else(|| invalid("Unknown choice"))?
                .clone();
            let probabilities = probs(&choice).unwrap_or_default();
            let measured = !probabilities.is_empty();
            let confidence = probabilities
                .get(&choice)
                .copied()
                .or(confidence)
                .unwrap_or(1.0);
            Ok((
                Answer::Choice {
                    choice,
                    probabilities,
                    confidence,
                },
                measured,
            ))
        }
        Question::Score { criteria, .. } => {
            let level = text
                .parse::<f64>()
                .ok()
                .or_else(|| {
                    criteria
                        .iter()
                        .position(|s| s.eq_ignore_ascii_case(text))
                        .map(|i| i as f64)
                })
                .filter(|v| (0.0..=(criteria.len() - 1) as f64).contains(v))
                .ok_or_else(|| invalid("Invalid score level"))?;
            let probabilities = probs(&level.to_string()).unwrap_or_default();
            let measured = !probabilities.is_empty();
            let legend = criteria
                .iter()
                .enumerate()
                .map(|(i, s)| (i.to_string(), s.clone()))
                .collect();
            let score = if measured {
                probabilities
                    .iter()
                    .map(|(k, p)| k.parse::<f64>().unwrap() * p)
                    .sum()
            } else {
                level
            };
            let confidence = probabilities
                .get(&level.to_string())
                .copied()
                .or(confidence)
                .unwrap_or(1.0);
            Ok((
                Answer::Score {
                    score,
                    probabilities,
                    legend,
                    confidence,
                },
                measured,
            ))
        }
        Question::Box { .. } => unreachable!(),
    }
}
