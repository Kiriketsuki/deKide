use crate::{DecisionError, DecisionProvider};
use regex_lite::Regex;
use std::{
    collections::BTreeMap,
    env, fmt, fs,
    io::ErrorKind,
    path::{Path, PathBuf},
    sync::LazyLock,
};

pub struct ApiKey {
    value: String,
    pub source: String,
}
impl ApiKey {
    pub fn expose(&self) -> &str {
        &self.value
    }
}
impl fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ApiKey([REDACTED])")
    }
}

pub struct Config {
    pub provider: String,
    pub gemini_model: Option<String>,
    pub typesafe_model: Option<String>,
    pub gemini_endpoint: Option<String>,
    pub typesafe_endpoint: Option<String>,
    pub timeout_ms: u64,
    pub key_dir: PathBuf,
    env: BTreeMap<String, String>,
}
impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("timeout_ms", &self.timeout_ms)
            .finish_non_exhaustive()
    }
}

impl Config {
    pub fn load() -> Result<Self, DecisionError> {
        let env = env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect();
        Self::from_env(Path::new("."), env)
    }

    /// Process settings override dekide.env. Only the process environment supplies credentials.
    pub fn from_env(cwd: &Path, env: BTreeMap<String, String>) -> Result<Self, DecisionError> {
        let mut settings = BTreeMap::new();
        if let Some(file) = read_optional(&cwd.join("dekide.env"))? {
            for line in file
                .lines()
                .map(str::trim)
                .filter(|line| !line.starts_with('#'))
            {
                if let Some((key, value)) = line.split_once('=') {
                    let value = value.trim();
                    let unquoted = ['\'', '"']
                        .into_iter()
                        .find_map(|q| value.strip_prefix(q)?.strip_suffix(q))
                        .unwrap_or(value);
                    settings.insert(key.trim().to_owned(), unquoted.to_owned());
                }
            }
        }
        let get = |k: &str| {
            env.get(k)
                .or_else(|| settings.get(k))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let home = get("HOME")
            .or_else(|| get("USERPROFILE"))
            .map(PathBuf::from)
            .or_else(std::env::home_dir);
        let key_dir = match get("DEKIDE_KEY_DIR") {
            Some(dir) => match dir.strip_prefix("~/").or_else(|| dir.strip_prefix("~\\")) {
                Some(suffix) => home
                    .as_ref()
                    .ok_or_else(|| DecisionError::Invalid("Missing home directory".into()))?
                    .join(suffix),
                None => cwd.join(dir),
            },
            None => get("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|| home.map(|h| h.join(".config")))
                .ok_or_else(|| {
                    DecisionError::Invalid("Set DEKIDE_KEY_DIR or XDG_CONFIG_HOME".into())
                })?
                .join("dekide"),
        };
        Ok(Self {
            provider: get("DEKIDE_PROVIDER")
                .unwrap_or_else(|| "auto".into())
                .to_ascii_lowercase(),
            gemini_model: get("DEKIDE_GEMINI_MODEL"),
            typesafe_model: get("DEKIDE_TYPESAFE_MODEL"),
            gemini_endpoint: get("DEKIDE_GEMINI_ENDPOINT"),
            typesafe_endpoint: get("DEKIDE_TYPESAFE_ENDPOINT"),
            timeout_ms: get("DEKIDE_TIMEOUT_MS")
                .and_then(|s| s.parse().ok())
                .filter(|n| *n > 0)
                .unwrap_or(15000),
            key_dir,
            env,
        })
    }
    pub fn resolve_api_key(
        &self,
        provider: &dyn DecisionProvider,
        explicit: Option<&str>,
    ) -> Result<Option<ApiKey>, DecisionError> {
        let key = |value: &str, source: String| ApiKey {
            value: value.trim().into(),
            source,
        };
        if let Some(v) = explicit.map(str::trim).filter(|v| !v.is_empty()) {
            return Ok(Some(key(v, "option".into())));
        }
        for &name in provider.env_vars() {
            if let Some(v) = self.env.get(name).filter(|v| !v.trim().is_empty()) {
                return Ok(Some(key(v, format!("env:{name}"))));
            }
        }
        let file = self.key_dir.join(format!("{}.key", provider.name()));
        Ok(read_optional(&file)?
            .filter(|v| !v.trim().is_empty())
            .map(|v| key(&v, format!("file:{}", file.display()))))
    }
}
fn read_optional(path: &Path) -> Result<Option<String>, DecisionError> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(None),
        Err(e) => Err(DecisionError::Invalid(format!(
            "Could not read {} ({})",
            path.display(),
            e.kind()
        ))),
    }
}

pub fn scrub_secrets(text: &str, known_secrets: &[&str]) -> String {
    static COMMON: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{20,}|(?i:Bearer)[ \t]+[A-Za-z0-9._~+/=-]+").unwrap()
    });
    let mut keys: Vec<_> = known_secrets
        .iter()
        .copied()
        .filter(|s| !s.is_empty())
        .collect();
    keys.sort_unstable_by_key(|s| std::cmp::Reverse(s.len()));
    let mut clean = text.to_owned();
    for key in keys {
        clean = clean.replace(key, "[REDACTED]");
    }
    COMMON.replace_all(&clean, "[REDACTED]").into_owned()
}

pub(crate) fn scrub_json(value: &mut serde_json::Value, known: &[&str]) {
    use serde_json::Value;
    match value {
        Value::String(s) => *s = scrub_secrets(s, known),
        Value::Array(items) => items.iter_mut().for_each(|item| scrub_json(item, known)),
        Value::Object(object) => {
            for (key, mut item) in std::mem::take(object) {
                scrub_json(&mut item, known);
                object.insert(scrub_secrets(&key, known), item);
            }
        }
        _ => {}
    }
}
