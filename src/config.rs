use crate::{DecisionError, DecisionProvider};
use regex_lite::Regex;
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    env, fmt,
    fs::{self, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    sync::{
        LazyLock,
        atomic::{AtomicU64, Ordering},
    },
};

pub const DEFAULT_PROVIDER: &str = "auto";
pub const DEFAULT_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_HOOK_MODE: &str = "shadow";
pub const DEFAULT_HOOK_TIMEOUT_SETTING_MS: u64 = 2_500;

static ATOMIC_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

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

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CustomProviderConfig {
    pub endpoint: String,
    pub model: String,
    #[serde(default)]
    pub display_name: Option<String>,
    #[serde(default)]
    pub kind: crate::CompatKind,
    #[serde(default)]
    pub api_key_env: Option<String>,
    #[serde(default)]
    pub no_auth: bool,
    #[serde(default)]
    pub free_tier: bool,
}

impl CustomProviderConfig {
    pub fn validate(&self, name: &str) -> Result<(), DecisionError> {
        if validate_provider_name(name)? != name
            || matches!(
                name,
                "gemini"
                    | "typesafe"
                    | "llama_cpp"
                    | "llama-cpp"
                    | "openai_compat"
                    | "gemini-flash-lite"
                    | "gemini_flash_lite"
            )
        {
            return Err(DecisionError::Invalid("Reserved provider name".into()));
        }
        for value in [
            Some(name),
            Some(self.model.as_str()),
            self.api_key_env.as_deref(),
            self.display_name.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            if scrub_secrets(value, &[]) != value {
                return Err(DecisionError::Invalid(
                    "Use a key file or an environment variable for credentials".into(),
                ));
            }
        }
        validate_http_url("endpoint", &self.endpoint)?;
        validate_non_empty("model", &self.model)?;
        if let Some(var) = &self.api_key_env
            && (var.is_empty()
                || var.as_bytes()[0].is_ascii_digit()
                || !var.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_'))
        {
            return Err(DecisionError::Invalid(
                "Expected an environment variable name".into(),
            ));
        }
        Ok(())
    }
}

fn parse_fallbacks(raw: &str) -> Result<Vec<String>, DecisionError> {
    raw.split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_provider_name(&s.to_ascii_lowercase()))
        .collect()
}

/// Non-secret persistent user settings stored in `<key_dir>/config.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SavedConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_cpp_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llama_cpp_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openai_compat_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openai_compat_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_flash_lite_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_flash_lite_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_providers: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_breaker_cooldown_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub providers: BTreeMap<String, CustomProviderConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typesafe_model: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gemini_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typesafe_endpoint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paid_tier: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_private: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public_repos: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub github_api_base: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_log: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hook_timeout_ms: Option<u64>,
}

/// Effective value and provenance for one non-secret configuration setting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConfigEntry {
    pub key: String,
    pub env_var: String,
    pub value: Option<String>,
    pub source: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConfigKey {
    Provider,
    GeminiModel,
    TypesafeModel,
    GeminiEndpoint,
    TypesafeEndpoint,
    TimeoutMs,
    PaidTier,
    AllowPrivate,
    PublicRepos,
    GithubApiBase,
    HookLog,
    HookMode,
    LlamaCppModel,
    LlamaCppEndpoint,
    OpenAiCompatModel,
    OpenAiCompatEndpoint,
    GeminiFlashLiteModel,
    GeminiFlashLiteEndpoint,
    FallbackProviders,
    CircuitBreakerCooldownMs,
    Providers,
    HookTimeoutMs,
}

impl ConfigKey {
    pub const ALL: [Self; 22] = [
        Self::Provider,
        Self::GeminiModel,
        Self::TypesafeModel,
        Self::GeminiEndpoint,
        Self::TypesafeEndpoint,
        Self::TimeoutMs,
        Self::PaidTier,
        Self::AllowPrivate,
        Self::PublicRepos,
        Self::GithubApiBase,
        Self::HookLog,
        Self::HookMode,
        Self::LlamaCppModel,
        Self::LlamaCppEndpoint,
        Self::OpenAiCompatModel,
        Self::OpenAiCompatEndpoint,
        Self::GeminiFlashLiteModel,
        Self::GeminiFlashLiteEndpoint,
        Self::FallbackProviders,
        Self::CircuitBreakerCooldownMs,
        Self::Providers,
        Self::HookTimeoutMs,
    ];

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Provider => "provider",
            Self::GeminiModel => "gemini-model",
            Self::TypesafeModel => "typesafe-model",
            Self::GeminiEndpoint => "gemini-endpoint",
            Self::TypesafeEndpoint => "typesafe-endpoint",
            Self::TimeoutMs => "timeout-ms",
            Self::PaidTier => "paid-tier",
            Self::AllowPrivate => "allow-private",
            Self::PublicRepos => "public-repos",
            Self::GithubApiBase => "github-api-base",
            Self::HookLog => "hook-log",
            Self::HookMode => "hook-mode",
            Self::LlamaCppModel => "llama-cpp-model",
            Self::LlamaCppEndpoint => "llama-cpp-endpoint",
            Self::OpenAiCompatModel => "openai-compat-model",
            Self::OpenAiCompatEndpoint => "openai-compat-endpoint",
            Self::GeminiFlashLiteModel => "gemini-flash-lite-model",
            Self::GeminiFlashLiteEndpoint => "gemini-flash-lite-endpoint",
            Self::FallbackProviders => "fallback-providers",
            Self::CircuitBreakerCooldownMs => "circuit-breaker-cooldown-ms",
            Self::Providers => "providers",
            Self::HookTimeoutMs => "hook-timeout-ms",
        }
    }

    pub fn env_var(self) -> &'static str {
        match self {
            Self::Provider => "DEKIDE_PROVIDER",
            Self::GeminiModel => "DEKIDE_GEMINI_MODEL",
            Self::TypesafeModel => "DEKIDE_TYPESAFE_MODEL",
            Self::GeminiEndpoint => "DEKIDE_GEMINI_ENDPOINT",
            Self::TypesafeEndpoint => "DEKIDE_TYPESAFE_ENDPOINT",
            Self::TimeoutMs => "DEKIDE_TIMEOUT_MS",
            Self::PaidTier => "DEKIDE_PAID_TIER",
            Self::AllowPrivate => "DEKIDE_ALLOW_PRIVATE",
            Self::PublicRepos => "DEKIDE_PUBLIC_REPOS",
            Self::GithubApiBase => "DEKIDE_GITHUB_API_BASE",
            Self::HookLog => "DEKIDE_HOOK_LOG",
            Self::HookMode => "DEKIDE_HOOK_MODE",
            Self::LlamaCppModel => "DEKIDE_LLAMA_CPP_MODEL",
            Self::LlamaCppEndpoint => "DEKIDE_LLAMA_CPP_ENDPOINT",
            Self::OpenAiCompatModel => "DEKIDE_OPENAI_COMPAT_MODEL",
            Self::OpenAiCompatEndpoint => "DEKIDE_OPENAI_COMPAT_ENDPOINT",
            Self::GeminiFlashLiteModel => "DEKIDE_GEMINI_FLASH_LITE_MODEL",
            Self::GeminiFlashLiteEndpoint => "DEKIDE_GEMINI_FLASH_LITE_ENDPOINT",
            Self::FallbackProviders => "DEKIDE_FALLBACK_PROVIDERS",
            Self::CircuitBreakerCooldownMs => "DEKIDE_CIRCUIT_BREAKER_COOLDOWN_MS",
            Self::Providers => "DEKIDE_PROVIDERS",
            Self::HookTimeoutMs => "DEKIDE_HOOK_TIMEOUT_MS",
        }
    }

    /// Parse a setting name in kebab-case, snake_case, or `DEKIDE_*` env var form.
    /// Rejects secret key names with guidance pointing to `dekide key set`.
    pub fn parse(raw: &str) -> Result<Self, DecisionError> {
        let trimmed = raw.trim();
        let normalized = trimmed.to_ascii_lowercase().replace('_', "-");
        if let Some(hint) = secret_key_hint(&normalized) {
            return Err(DecisionError::Invalid(format!(
                "API keys are stored separately from config.json. Run: dekide key set {hint}"
            )));
        }
        let stripped = normalized.strip_prefix("dekide-").unwrap_or(&normalized);
        match stripped {
            "provider" => Ok(Self::Provider),
            "gemini-model" => Ok(Self::GeminiModel),
            "typesafe-model" => Ok(Self::TypesafeModel),
            "gemini-endpoint" => Ok(Self::GeminiEndpoint),
            "typesafe-endpoint" => Ok(Self::TypesafeEndpoint),
            "timeout-ms" => Ok(Self::TimeoutMs),
            "paid-tier" => Ok(Self::PaidTier),
            "allow-private" => Ok(Self::AllowPrivate),
            "public-repos" => Ok(Self::PublicRepos),
            "github-api-base" => Ok(Self::GithubApiBase),
            "hook-log" => Ok(Self::HookLog),
            "hook-mode" => Ok(Self::HookMode),
            "llama-cpp-model" => Ok(Self::LlamaCppModel),
            "llama-cpp-endpoint" => Ok(Self::LlamaCppEndpoint),
            "openai-compat-model" => Ok(Self::OpenAiCompatModel),
            "openai-compat-endpoint" => Ok(Self::OpenAiCompatEndpoint),
            "gemini-flash-lite-model" => Ok(Self::GeminiFlashLiteModel),
            "gemini-flash-lite-endpoint" => Ok(Self::GeminiFlashLiteEndpoint),
            "fallback-providers" => Ok(Self::FallbackProviders),
            "circuit-breaker-cooldown-ms" => Ok(Self::CircuitBreakerCooldownMs),
            "providers" => Ok(Self::Providers),
            "hook-timeout-ms" => Ok(Self::HookTimeoutMs),
            "key-dir" => Err(DecisionError::Invalid(
                "key-dir is controlled by DEKIDE_KEY_DIR or dekide.env, not config.json. Run `dekide config path` to inspect it."
                    .into(),
            )),
            _ => {
                let valid: Vec<_> = Self::ALL.iter().map(|k| k.canonical_name()).collect();
                Err(DecisionError::Invalid(format!(
                    "Unknown config key '{trimmed}'. Supported keys: {}",
                    valid.join(", ")
                )))
            }
        }
    }
}

fn secret_key_hint(normalized_kebab: &str) -> Option<&'static str> {
    match normalized_kebab {
        "gemini-api-key" | "google-api-key" | "dekide-gemini-api-key" | "gemini-key" => {
            Some("gemini")
        }
        "typesafe-api-key" | "dekide-typesafe-api-key" | "typesafe-key" => Some("typesafe"),
        "api-key" | "apikey" | "dekide-api-key" => Some("<provider>"),
        other if other.ends_with("-api-key") || other.ends_with("-secret") => Some("<provider>"),
        _ => None,
    }
}

impl SavedConfig {
    pub fn set_field(&mut self, key: ConfigKey, raw_value: &str) -> Result<String, DecisionError> {
        match key {
            ConfigKey::Provider => {
                let v = validate_provider_setting(raw_value)?;
                self.provider = Some(v.clone());
                Ok(v)
            }
            ConfigKey::GeminiModel => {
                let v = validate_non_empty("gemini-model", raw_value)?;
                self.gemini_model = Some(v.clone());
                Ok(v)
            }
            ConfigKey::TypesafeModel => {
                let v = validate_non_empty("typesafe-model", raw_value)?;
                self.typesafe_model = Some(v.clone());
                Ok(v)
            }
            ConfigKey::GeminiEndpoint => {
                let v = validate_http_url("gemini-endpoint", raw_value)?;
                self.gemini_endpoint = Some(v.clone());
                Ok(v)
            }
            ConfigKey::TypesafeEndpoint => {
                let v = validate_http_url("typesafe-endpoint", raw_value)?;
                self.typesafe_endpoint = Some(v.clone());
                Ok(v)
            }
            ConfigKey::TimeoutMs => {
                let v = parse_positive_u64("timeout-ms", raw_value)?;
                self.timeout_ms = Some(v);
                Ok(v.to_string())
            }
            ConfigKey::PaidTier => {
                let v = parse_bool_setting("paid-tier", raw_value)?;
                self.paid_tier = Some(v);
                Ok(v.to_string())
            }
            ConfigKey::AllowPrivate => {
                let v = parse_bool_setting("allow-private", raw_value)?;
                self.allow_private = Some(v);
                Ok(v.to_string())
            }
            ConfigKey::PublicRepos => {
                let list = parse_public_repos_list(raw_value);
                let display = list.join(",");
                self.public_repos = Some(list);
                Ok(display)
            }
            ConfigKey::GithubApiBase => {
                let v = validate_http_url("github-api-base", raw_value)?;
                self.github_api_base = Some(v.clone());
                Ok(v)
            }
            ConfigKey::HookLog => {
                let v = validate_non_empty("hook-log", raw_value)?;
                self.hook_log = Some(v.clone());
                Ok(v)
            }
            ConfigKey::HookMode => {
                let v = parse_hook_mode_setting(raw_value)?;
                self.hook_mode = Some(v.clone());
                Ok(v)
            }
            ConfigKey::LlamaCppModel => {
                let v = validate_non_empty("llama-cpp-model", raw_value)?;
                self.llama_cpp_model = Some(v.clone());
                Ok(v)
            }
            ConfigKey::LlamaCppEndpoint => {
                let v = validate_http_url("llama-cpp-endpoint", raw_value)?;
                self.llama_cpp_endpoint = Some(v.clone());
                Ok(v)
            }
            ConfigKey::OpenAiCompatModel => {
                let v = validate_non_empty("openai-compat-model", raw_value)?;
                self.openai_compat_model = Some(v.clone());
                Ok(v)
            }
            ConfigKey::OpenAiCompatEndpoint => {
                let v = validate_http_url("openai-compat-endpoint", raw_value)?;
                self.openai_compat_endpoint = Some(v.clone());
                Ok(v)
            }
            ConfigKey::GeminiFlashLiteModel => {
                let v = validate_non_empty("gemini-flash-lite-model", raw_value)?;
                self.gemini_flash_lite_model = Some(v.clone());
                Ok(v)
            }
            ConfigKey::GeminiFlashLiteEndpoint => {
                let v = validate_http_url("gemini-flash-lite-endpoint", raw_value)?;
                self.gemini_flash_lite_endpoint = Some(v.clone());
                Ok(v)
            }
            ConfigKey::FallbackProviders => {
                let v = parse_fallbacks(raw_value)?;
                let display = v.join(",");
                self.fallback_providers = Some(v);
                Ok(display)
            }
            ConfigKey::CircuitBreakerCooldownMs => {
                let v = parse_positive_u64("circuit-breaker-cooldown-ms", raw_value)?;
                self.circuit_breaker_cooldown_ms = Some(v);
                Ok(v.to_string())
            }
            ConfigKey::Providers => Err(DecisionError::Invalid(
                "Use dekide provider add or remove".into(),
            )),
            ConfigKey::HookTimeoutMs => {
                let v = parse_positive_u64("hook-timeout-ms", raw_value)?;
                self.hook_timeout_ms = Some(v);
                Ok(v.to_string())
            }
        }
    }

    pub fn unset_field(&mut self, key: ConfigKey) -> bool {
        match key {
            ConfigKey::Provider => self.provider.take().is_some(),
            ConfigKey::GeminiModel => self.gemini_model.take().is_some(),
            ConfigKey::TypesafeModel => self.typesafe_model.take().is_some(),
            ConfigKey::GeminiEndpoint => self.gemini_endpoint.take().is_some(),
            ConfigKey::TypesafeEndpoint => self.typesafe_endpoint.take().is_some(),
            ConfigKey::TimeoutMs => self.timeout_ms.take().is_some(),
            ConfigKey::PaidTier => self.paid_tier.take().is_some(),
            ConfigKey::AllowPrivate => self.allow_private.take().is_some(),
            ConfigKey::PublicRepos => self.public_repos.take().is_some(),
            ConfigKey::GithubApiBase => self.github_api_base.take().is_some(),
            ConfigKey::HookLog => self.hook_log.take().is_some(),
            ConfigKey::HookMode => self.hook_mode.take().is_some(),
            ConfigKey::LlamaCppModel => self.llama_cpp_model.take().is_some(),
            ConfigKey::LlamaCppEndpoint => self.llama_cpp_endpoint.take().is_some(),
            ConfigKey::OpenAiCompatModel => self.openai_compat_model.take().is_some(),
            ConfigKey::OpenAiCompatEndpoint => self.openai_compat_endpoint.take().is_some(),
            ConfigKey::GeminiFlashLiteModel => self.gemini_flash_lite_model.take().is_some(),
            ConfigKey::GeminiFlashLiteEndpoint => self.gemini_flash_lite_endpoint.take().is_some(),
            ConfigKey::FallbackProviders => self.fallback_providers.take().is_some(),
            ConfigKey::CircuitBreakerCooldownMs => {
                self.circuit_breaker_cooldown_ms.take().is_some()
            }
            ConfigKey::Providers => {
                let had = !self.providers.is_empty();
                self.providers.clear();
                had
            }
            ConfigKey::HookTimeoutMs => self.hook_timeout_ms.take().is_some(),
        }
    }
}

pub struct Config {
    pub llama_cpp_model: Option<String>,
    pub llama_cpp_endpoint: Option<String>,
    pub openai_compat_model: Option<String>,
    pub openai_compat_endpoint: Option<String>,
    pub gemini_flash_lite_model: Option<String>,
    pub gemini_flash_lite_endpoint: Option<String>,
    pub fallback_providers: Vec<String>,
    pub circuit_breaker_cooldown_ms: u64,
    pub providers: BTreeMap<String, CustomProviderConfig>,
    pub provider: String,
    pub gemini_model: Option<String>,
    pub typesafe_model: Option<String>,
    pub gemini_endpoint: Option<String>,
    pub typesafe_endpoint: Option<String>,
    pub timeout_ms: u64,
    pub paid_tier: bool,
    pub allow_private: bool,
    pub public_repos: Vec<String>,
    pub github_api_base: Option<String>,
    pub hook_log: Option<String>,
    pub hook_mode: String,
    pub hook_timeout_ms: u64,
    pub key_dir: PathBuf,
    pub config_path: PathBuf,
    env: BTreeMap<String, String>,
    effective_env: BTreeMap<String, String>,
    sources: BTreeMap<String, String>,
}
impl fmt::Debug for Config {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Config")
            .field("provider", &self.provider)
            .field("timeout_ms", &self.timeout_ms)
            .field("paid_tier", &self.paid_tier)
            .field("allow_private", &self.allow_private)
            .field("hook_mode", &self.hook_mode)
            .field("hook_timeout_ms", &self.hook_timeout_ms)
            .finish_non_exhaustive()
    }
}

impl Config {
    pub fn load() -> Result<Self, DecisionError> {
        Self::load_in(Path::new("."))
    }

    pub fn load_in(cwd: &Path) -> Result<Self, DecisionError> {
        let env = env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect();
        Self::from_env(cwd, env)
    }

    /// Precedence ladder (lowest to highest):
    /// built-in defaults < `<key_dir>/config.json` < `./dekide.env` < process env.
    /// Only the process environment and `<key_dir>/<provider>.key` supply credentials.
    pub fn from_env(cwd: &Path, env: BTreeMap<String, String>) -> Result<Self, DecisionError> {
        let mut file_settings = BTreeMap::new();
        if let Some(file) = read_optional(&cwd.join("dekide.env"))? {
            for line in file
                .lines()
                .map(str::trim)
                .filter(|line| !line.starts_with('#'))
            {
                if let Some((key, value)) = line.split_once('=') {
                    let key = key.trim();
                    if is_disallowed_env_file_secret(key) {
                        continue;
                    }
                    let value = value.trim();
                    let unquoted = ['\'', '"']
                        .into_iter()
                        .find_map(|q| value.strip_prefix(q)?.strip_suffix(q))
                        .unwrap_or(value);
                    file_settings.insert(key.to_owned(), unquoted.to_owned());
                }
            }
        }

        let get_boot = |k: &str| {
            env.get(k)
                .or_else(|| file_settings.get(k))
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
        };
        let home = get_boot("HOME")
            .or_else(|| get_boot("USERPROFILE"))
            .map(PathBuf::from)
            .or_else(std::env::home_dir);
        let key_dir = match get_boot("DEKIDE_KEY_DIR") {
            Some(dir) => match dir.strip_prefix("~/").or_else(|| dir.strip_prefix("~\\")) {
                Some(suffix) => home
                    .as_ref()
                    .ok_or_else(|| DecisionError::Invalid("Missing home directory".into()))?
                    .join(suffix),
                None => cwd.join(dir),
            },
            None => get_boot("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|| home.map(|h| h.join(".config")))
                .ok_or_else(|| {
                    DecisionError::Invalid("Set DEKIDE_KEY_DIR or XDG_CONFIG_HOME".into())
                })?
                .join("dekide"),
        };

        let config_path = user_config_path(&key_dir);
        let saved = load_user_config(&key_dir)?;
        let config_source = format!("config:{}", config_path.display());

        let mut sources = BTreeMap::new();
        let mut effective_env = env.clone();
        if let Some(kd) = file_settings
            .get("DEKIDE_KEY_DIR")
            .filter(|s| !s.trim().is_empty())
            && !effective_env.contains_key("DEKIDE_KEY_DIR")
        {
            effective_env.insert("DEKIDE_KEY_DIR".into(), kd.clone());
        }

        let resolve_str = |key: ConfigKey,
                           saved_val: Option<&str>,
                           sources: &mut BTreeMap<String, String>,
                           eff: &mut BTreeMap<String, String>|
         -> Option<String> {
            let env_name = key.env_var();
            let (val, src) = if let Some(v) = env.get(env_name) {
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    (None, "default".to_owned())
                } else {
                    (Some(trimmed.to_owned()), format!("env:{env_name}"))
                }
            } else if let Some(v) = file_settings.get(env_name) {
                let trimmed = v.trim();
                if trimmed.is_empty() {
                    (None, "default".to_owned())
                } else {
                    (Some(trimmed.to_owned()), "dekide.env".to_owned())
                }
            } else if let Some(v) = saved_val.map(str::trim).filter(|s| !s.is_empty()) {
                (Some(v.to_owned()), config_source.clone())
            } else {
                (None, "default".to_owned())
            };
            sources.insert(key.canonical_name().to_owned(), src);
            if let Some(ref resolved) = val {
                eff.insert(env_name.to_owned(), resolved.clone());
            }
            val
        };

        let resolve_bool = |key: ConfigKey,
                            saved_val: Option<bool>,
                            default_val: bool,
                            sources: &mut BTreeMap<String, String>,
                            eff: &mut BTreeMap<String, String>|
         -> bool {
            let env_name = key.env_var();
            let (val, src, from_override) = if let Some(v) = env.get(env_name) {
                if let Some(b) = parse_bool_loose(v) {
                    (b, format!("env:{env_name}"), true)
                } else {
                    (default_val, "default".to_owned(), false)
                }
            } else if let Some(v) = file_settings.get(env_name) {
                if let Some(b) = parse_bool_loose(v) {
                    (b, "dekide.env".to_owned(), true)
                } else {
                    (default_val, "default".to_owned(), false)
                }
            } else if let Some(b) = saved_val {
                (b, config_source.clone(), true)
            } else {
                (default_val, "default".to_owned(), false)
            };
            sources.insert(key.canonical_name().to_owned(), src);
            if from_override {
                eff.insert(env_name.to_owned(), val.to_string());
            }
            val
        };

        let resolve_u64 = |key: ConfigKey,
                           saved_val: Option<u64>,
                           default_val: u64,
                           sources: &mut BTreeMap<String, String>,
                           eff: &mut BTreeMap<String, String>|
         -> u64 {
            let env_name = key.env_var();
            let (val, src, from_override) = if let Some(v) = env.get(env_name) {
                if let Some(n) = v.trim().parse::<u64>().ok().filter(|n| *n > 0) {
                    (n, format!("env:{env_name}"), true)
                } else {
                    (default_val, "default".to_owned(), false)
                }
            } else if let Some(v) = file_settings.get(env_name) {
                if let Some(n) = v.trim().parse::<u64>().ok().filter(|n| *n > 0) {
                    (n, "dekide.env".to_owned(), true)
                } else {
                    (default_val, "default".to_owned(), false)
                }
            } else if let Some(n) = saved_val.filter(|n| *n > 0) {
                (n, config_source.clone(), true)
            } else {
                (default_val, "default".to_owned(), false)
            };
            sources.insert(key.canonical_name().to_owned(), src);
            if from_override {
                eff.insert(env_name.to_owned(), val.to_string());
            }
            val
        };

        let provider = resolve_str(
            ConfigKey::Provider,
            saved.provider.as_deref(),
            &mut sources,
            &mut effective_env,
        )
        .unwrap_or_else(|| DEFAULT_PROVIDER.into())
        .to_ascii_lowercase();

        let gemini_model = resolve_str(
            ConfigKey::GeminiModel,
            saved.gemini_model.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let typesafe_model = resolve_str(
            ConfigKey::TypesafeModel,
            saved.typesafe_model.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let gemini_endpoint = resolve_str(
            ConfigKey::GeminiEndpoint,
            saved.gemini_endpoint.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let typesafe_endpoint = resolve_str(
            ConfigKey::TypesafeEndpoint,
            saved.typesafe_endpoint.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let timeout_ms = resolve_u64(
            ConfigKey::TimeoutMs,
            saved.timeout_ms,
            DEFAULT_TIMEOUT_MS,
            &mut sources,
            &mut effective_env,
        );
        let paid_tier = resolve_bool(
            ConfigKey::PaidTier,
            saved.paid_tier,
            false,
            &mut sources,
            &mut effective_env,
        );
        let allow_private = resolve_bool(
            ConfigKey::AllowPrivate,
            saved.allow_private,
            false,
            &mut sources,
            &mut effective_env,
        );

        let public_repos = {
            let env_name = ConfigKey::PublicRepos.env_var();
            let (list, src, from_override) = if let Some(v) = env.get(env_name) {
                let parsed = parse_public_repos_list(v);
                if v.trim().is_empty() {
                    (Vec::new(), "default".to_owned(), false)
                } else {
                    (parsed, format!("env:{env_name}"), true)
                }
            } else if let Some(v) = file_settings.get(env_name) {
                let parsed = parse_public_repos_list(v);
                if v.trim().is_empty() {
                    (Vec::new(), "default".to_owned(), false)
                } else {
                    (parsed, "dekide.env".to_owned(), true)
                }
            } else if let Some(ref repos) = saved.public_repos {
                let cleaned: Vec<String> = repos
                    .iter()
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned)
                    .collect();
                (cleaned, config_source.clone(), true)
            } else {
                (Vec::new(), "default".to_owned(), false)
            };
            sources.insert(ConfigKey::PublicRepos.canonical_name().to_owned(), src);
            if from_override && !list.is_empty() {
                effective_env.insert(env_name.to_owned(), list.join(","));
            }
            list
        };

        let github_api_base = resolve_str(
            ConfigKey::GithubApiBase,
            saved.github_api_base.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let hook_log = resolve_str(
            ConfigKey::HookLog,
            saved.hook_log.as_deref(),
            &mut sources,
            &mut effective_env,
        );

        let hook_mode = {
            let env_name = ConfigKey::HookMode.env_var();
            let (mode, src, from_override) = if let Some(v) = env.get(env_name) {
                match parse_hook_mode_setting(v) {
                    Ok(m) => (m, format!("env:{env_name}"), true),
                    Err(_) => (DEFAULT_HOOK_MODE.to_owned(), "default".to_owned(), false),
                }
            } else if let Some(v) = file_settings.get(env_name) {
                match parse_hook_mode_setting(v) {
                    Ok(m) => (m, "dekide.env".to_owned(), true),
                    Err(_) => (DEFAULT_HOOK_MODE.to_owned(), "default".to_owned(), false),
                }
            } else if let Some(ref v) = saved.hook_mode {
                match parse_hook_mode_setting(v) {
                    Ok(m) => (m, config_source.clone(), true),
                    Err(_) => (DEFAULT_HOOK_MODE.to_owned(), "default".to_owned(), false),
                }
            } else {
                (DEFAULT_HOOK_MODE.to_owned(), "default".to_owned(), false)
            };
            sources.insert(ConfigKey::HookMode.canonical_name().to_owned(), src);
            if from_override {
                effective_env.insert(env_name.to_owned(), mode.clone());
            }
            mode
        };

        let llama_cpp_model = resolve_str(
            ConfigKey::LlamaCppModel,
            saved.llama_cpp_model.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let llama_cpp_endpoint = resolve_str(
            ConfigKey::LlamaCppEndpoint,
            saved.llama_cpp_endpoint.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let openai_compat_model = resolve_str(
            ConfigKey::OpenAiCompatModel,
            saved.openai_compat_model.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let openai_compat_endpoint = resolve_str(
            ConfigKey::OpenAiCompatEndpoint,
            saved.openai_compat_endpoint.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let gemini_flash_lite_model = resolve_str(
            ConfigKey::GeminiFlashLiteModel,
            saved.gemini_flash_lite_model.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let gemini_flash_lite_endpoint = resolve_str(
            ConfigKey::GeminiFlashLiteEndpoint,
            saved.gemini_flash_lite_endpoint.as_deref(),
            &mut sources,
            &mut effective_env,
        );
        let fallback_providers = parse_fallbacks(
            &resolve_str(
                ConfigKey::FallbackProviders,
                saved.fallback_providers.map(|l| l.join(",")).as_deref(),
                &mut sources,
                &mut effective_env,
            )
            .unwrap_or_default(),
        )?;
        let circuit_breaker_cooldown_ms = resolve_u64(
            ConfigKey::CircuitBreakerCooldownMs,
            saved.circuit_breaker_cooldown_ms,
            30_000,
            &mut sources,
            &mut effective_env,
        );
        for endpoint in [
            &llama_cpp_endpoint,
            &gemini_endpoint,
            &typesafe_endpoint,
            &gemini_flash_lite_endpoint,
            &openai_compat_endpoint,
        ]
        .into_iter()
        .flatten()
        {
            validate_http_url("provider endpoint", endpoint)?;
        }
        let providers = saved.providers;
        for (name, def) in &providers {
            def.validate(name)?;
        }
        if !providers.is_empty() {
            sources.insert("providers".into(), config_source.clone());
        }
        let hook_timeout_ms = resolve_u64(
            ConfigKey::HookTimeoutMs,
            saved.hook_timeout_ms,
            DEFAULT_HOOK_TIMEOUT_SETTING_MS,
            &mut sources,
            &mut effective_env,
        );

        Ok(Self {
            provider,
            gemini_model,
            typesafe_model,
            gemini_endpoint,
            typesafe_endpoint,
            timeout_ms,
            paid_tier,
            allow_private,
            public_repos,
            github_api_base,
            hook_log,
            hook_mode,
            llama_cpp_model,
            llama_cpp_endpoint,
            openai_compat_model,
            openai_compat_endpoint,
            gemini_flash_lite_model,
            gemini_flash_lite_endpoint,
            fallback_providers,
            circuit_breaker_cooldown_ms,
            providers,
            hook_timeout_ms,
            key_dir,
            config_path,
            env,
            effective_env,
            sources,
        })
    }

    /// Merged non-secret settings view where process env overrides `dekide.env` overrides `config.json`.
    pub fn effective_env(&self) -> BTreeMap<String, String> {
        self.effective_env.clone()
    }

    /// Return the process environment variable name currently supplying a key for `provider`, if any.
    pub fn shadowing_env_var(&self, provider: &dyn DecisionProvider) -> Option<String> {
        provider
            .env_var_names()
            .into_iter()
            .find(|name| self.env.get(name).is_some_and(|v| !v.trim().is_empty()))
    }

    /// Effective value string for one setting key (empty/None for unset optional overrides).
    pub fn get_setting(&self, key: ConfigKey) -> Option<String> {
        match key {
            ConfigKey::Provider => Some(self.provider.clone()),
            ConfigKey::GeminiModel => self.gemini_model.clone(),
            ConfigKey::TypesafeModel => self.typesafe_model.clone(),
            ConfigKey::GeminiEndpoint => self.gemini_endpoint.clone(),
            ConfigKey::TypesafeEndpoint => self.typesafe_endpoint.clone(),
            ConfigKey::TimeoutMs => Some(self.timeout_ms.to_string()),
            ConfigKey::PaidTier => Some(self.paid_tier.to_string()),
            ConfigKey::AllowPrivate => Some(self.allow_private.to_string()),
            ConfigKey::PublicRepos => {
                (!self.public_repos.is_empty()).then(|| self.public_repos.join(","))
            }
            ConfigKey::GithubApiBase => self.github_api_base.clone(),
            ConfigKey::HookLog => self.hook_log.clone(),
            ConfigKey::HookMode => Some(self.hook_mode.clone()),
            ConfigKey::LlamaCppModel => self.llama_cpp_model.clone(),
            ConfigKey::LlamaCppEndpoint => self.llama_cpp_endpoint.clone(),
            ConfigKey::OpenAiCompatModel => self.openai_compat_model.clone(),
            ConfigKey::OpenAiCompatEndpoint => self.openai_compat_endpoint.clone(),
            ConfigKey::GeminiFlashLiteModel => self.gemini_flash_lite_model.clone(),
            ConfigKey::GeminiFlashLiteEndpoint => self.gemini_flash_lite_endpoint.clone(),
            ConfigKey::FallbackProviders => {
                (!self.fallback_providers.is_empty()).then(|| self.fallback_providers.join(","))
            }
            ConfigKey::CircuitBreakerCooldownMs => {
                Some(self.circuit_breaker_cooldown_ms.to_string())
            }
            ConfigKey::Providers => (!self.providers.is_empty())
                .then(|| self.providers.keys().cloned().collect::<Vec<_>>().join(",")),
            ConfigKey::HookTimeoutMs => Some(self.hook_timeout_ms.to_string()),
        }
    }

    pub fn setting_source(&self, key: ConfigKey) -> &str {
        self.sources
            .get(key.canonical_name())
            .map(String::as_str)
            .unwrap_or("default")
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
        for name in provider.env_var_names() {
            if let Some(v) = self.env.get(&name).filter(|v| !v.trim().is_empty()) {
                return Ok(Some(key(v, format!("env:{name}"))));
            }
        }
        let file = self.key_dir.join(format!("{}.key", provider.name()));
        Ok(read_optional(&file)?
            .filter(|v| !v.trim().is_empty())
            .map(|v| key(&v, format!("file:{}", file.display()))))
    }
}

/// Build a secret-free report of every supported setting, its effective value, and its source.
pub fn config_entries_report(config: &Config) -> Vec<ConfigEntry> {
    ConfigKey::ALL
        .iter()
        .map(|&key| ConfigEntry {
            key: key.canonical_name().to_owned(),
            env_var: key.env_var().to_owned(),
            value: config.get_setting(key),
            source: config.setting_source(key).to_owned(),
        })
        .collect()
}

pub fn user_config_path(key_dir: &Path) -> PathBuf {
    key_dir.join("config.json")
}

pub fn load_user_config(key_dir: &Path) -> Result<SavedConfig, DecisionError> {
    let path = user_config_path(key_dir);
    let Some(text) = read_optional(&path)? else {
        return Ok(SavedConfig::default());
    };
    if text.trim().is_empty() {
        return Ok(SavedConfig::default());
    }
    serde_json::from_str(&text).map_err(|e| {
        DecisionError::Invalid(format!(
            "Invalid config JSON in {} at line {}, column {}",
            path.display(),
            e.line(),
            e.column()
        ))
    })
}

/// Write `<key_dir>/config.json` atomically (temp file in same directory + rename).
pub fn save_user_config(key_dir: &Path, cfg: &SavedConfig) -> Result<PathBuf, DecisionError> {
    for (name, provider) in &cfg.providers {
        provider.validate(name)?;
    }
    ensure_key_dir(key_dir)?;
    let mut json = serde_json::to_string_pretty(cfg)
        .map_err(|e| DecisionError::Invalid(format!("Could not serialize config: {e}")))?;
    if scrub_secrets(&json, &[]) != json {
        return Err(DecisionError::Invalid(
            "Do not save API keys in config.json".into(),
        ));
    }
    json.push('\n');
    write_file_atomic(key_dir, "config.json", json.as_bytes(), false)
}

/// Remove `<key_dir>/config.json` without touching any API key files.
pub fn reset_user_config(key_dir: &Path) -> Result<bool, DecisionError> {
    let path = user_config_path(key_dir);
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(DecisionError::Invalid(format!(
            "Could not remove {} ({})",
            path.display(),
            e.kind()
        ))),
    }
}

/// Validate a provider name (`^[a-z0-9_-]+$`, excluding `auto` and any path traversal).
pub fn validate_provider_name(provider: &str) -> Result<String, DecisionError> {
    let trimmed = provider.trim();
    if trimmed.is_empty()
        || trimmed == "auto"
        || !trimmed
            .bytes()
            .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'_' | b'-'))
    {
        return Err(DecisionError::Invalid(format!(
            "Invalid provider name '{trimmed}'. Use lowercase letters, digits, hyphens, or underscores (^[a-z0-9_-]+$), not 'auto'."
        )));
    }
    Ok(trimmed.to_owned())
}

pub fn validate_provider_setting(provider: &str) -> Result<String, DecisionError> {
    let lower = provider.trim().to_ascii_lowercase();
    if lower == "auto" {
        return Ok(lower);
    }
    validate_provider_name(&lower)
}

/// Save a provider API key atomically to `<key_dir>/<provider>.key` with `0600` mode on Unix.
/// Never returns or logs the key value.
pub fn save_api_key(key_dir: &Path, provider: &str, key: &str) -> Result<PathBuf, DecisionError> {
    let provider = validate_provider_name(provider)?;
    let trimmed = key.trim();
    if trimmed.is_empty() {
        return Err(DecisionError::Invalid("API key must not be empty".into()));
    }
    ensure_key_dir(key_dir)?;
    let file_name = format!("{provider}.key");
    let content = format!("{trimmed}\n");
    write_file_atomic(key_dir, &file_name, content.as_bytes(), true)
}

/// Remove `<key_dir>/<provider>.key`. Returns `Ok(true)` if removed, `Ok(false)` if absent.
pub fn remove_api_key(key_dir: &Path, provider: &str) -> Result<bool, DecisionError> {
    let provider = validate_provider_name(provider)?;
    let path = key_dir.join(format!("{provider}.key"));
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(DecisionError::Invalid(format!(
            "Could not remove {} ({})",
            path.display(),
            e.kind()
        ))),
    }
}

/// List provider names that have a non-empty `<provider>.key` file inside `key_dir`.
pub fn list_key_files(key_dir: &Path) -> Result<Vec<String>, DecisionError> {
    let mut names = Vec::new();
    match fs::read_dir(key_dir) {
        Ok(entries) => {
            for entry in entries {
                let entry = entry.map_err(|e| {
                    DecisionError::Invalid(format!(
                        "Could not read key directory {} ({})",
                        key_dir.display(),
                        e.kind()
                    ))
                })?;
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "key")
                    && entry.file_type().map(|ft| ft.is_file()).unwrap_or(false)
                    && let Some(stem) = path.file_stem().and_then(|s| s.to_str())
                    && validate_provider_name(stem).is_ok()
                {
                    names.push(stem.to_owned());
                }
            }
        }
        Err(e) if e.kind() == ErrorKind::NotFound => {}
        Err(e) => {
            return Err(DecisionError::Invalid(format!(
                "Could not list key directory {} ({})",
                key_dir.display(),
                e.kind()
            )));
        }
    }
    names.sort();
    names.dedup();
    Ok(names)
}

pub fn parse_bool_setting(key: &str, raw: &str) -> Result<bool, DecisionError> {
    parse_bool_loose(raw).ok_or_else(|| {
        DecisionError::Invalid(format!(
            "Invalid boolean for {key}: '{raw}'. Expected true, false, 1, 0, yes, or no."
        ))
    })
}

fn parse_bool_loose(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

pub fn parse_positive_u64(key: &str, raw: &str) -> Result<u64, DecisionError> {
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|n| *n > 0)
        .ok_or_else(|| {
            DecisionError::Invalid(format!(
                "Invalid integer for {key}: '{raw}'. Expected a positive integer."
            ))
        })
}

pub fn parse_hook_mode_setting(raw: &str) -> Result<String, DecisionError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "shadow" => Ok("shadow".into()),
        "active" => Ok("active".into()),
        other => Err(DecisionError::Invalid(format!(
            "Invalid hook-mode '{other}'. Expected shadow or active."
        ))),
    }
}

pub fn validate_http_url(key: &str, raw: &str) -> Result<String, DecisionError> {
    let trimmed = raw.trim();
    if trimmed.contains(['?', '#', '@']) || scrub_secrets(trimmed, &[]) != trimmed {
        return Err(DecisionError::Invalid(
            "Use an endpoint without credentials, query or fragment".into(),
        ));
    }
    let rest = trimmed
        .strip_prefix("https://")
        .or_else(|| trimmed.strip_prefix("http://"))
        .ok_or_else(|| {
            DecisionError::Invalid(format!(
                "Invalid URL for {key}: '{trimmed}'. Expected an http:// or https:// URL."
            ))
        })?;
    let host = rest.split('/').next().unwrap_or_default();
    if host.is_empty() || trimmed.chars().any(char::is_whitespace) {
        return Err(DecisionError::Invalid(format!(
            "Invalid URL for {key}: '{trimmed}'. Expected an http:// or https:// URL with a host."
        )));
    }
    Ok(trimmed.to_owned())
}

fn validate_non_empty(key: &str, raw: &str) -> Result<String, DecisionError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(DecisionError::Invalid(format!(
            "Value for {key} must not be empty. Run `dekide config unset {key}` to clear it."
        )));
    }
    Ok(trimmed.to_owned())
}

pub fn parse_public_repos_list(raw: &str) -> Vec<String> {
    raw.split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn is_disallowed_env_file_secret(key: &str) -> bool {
    let upper = key.trim().to_ascii_uppercase();
    matches!(
        upper.as_str(),
        "GEMINI_API_KEY" | "GOOGLE_API_KEY" | "TYPESAFE_API_KEY"
    ) || upper.ends_with("_API_KEY")
}

fn ensure_key_dir(key_dir: &Path) -> Result<(), DecisionError> {
    fs::create_dir_all(key_dir).map_err(|e| {
        DecisionError::Invalid(format!(
            "Could not create directory {} ({})",
            key_dir.display(),
            e.kind()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(key_dir, fs::Permissions::from_mode(0o700)).map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not set permissions on {} ({})",
                key_dir.display(),
                e.kind()
            ))
        })?;
    }
    Ok(())
}

fn write_file_atomic(
    dir: &Path,
    file_name: &str,
    content: &[u8],
    secret_mode: bool,
) -> Result<PathBuf, DecisionError> {
    let target = dir.join(file_name);
    let seq = ATOMIC_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp_path = dir.join(tmp_name);

    let mut open_opts = OpenOptions::new();
    open_opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if secret_mode {
            open_opts.mode(0o600);
        }
    }
    #[cfg(not(unix))]
    let _ = secret_mode;

    let write_result = (|| -> Result<(), DecisionError> {
        let mut file = open_opts.open(&tmp_path).map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not create temporary file {} ({})",
                tmp_path.display(),
                e.kind()
            ))
        })?;
        file.write_all(content).map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not write {} ({})",
                target.display(),
                e.kind()
            ))
        })?;
        file.sync_all().map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not flush {} ({})",
                target.display(),
                e.kind()
            ))
        })?;
        drop(file);
        #[cfg(unix)]
        if secret_mode {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&tmp_path, fs::Permissions::from_mode(0o600)).map_err(|e| {
                DecisionError::Invalid(format!(
                    "Could not set permissions on {} ({})",
                    target.display(),
                    e.kind()
                ))
            })?;
        }
        fs::rename(&tmp_path, &target).map_err(|e| {
            DecisionError::Invalid(format!(
                "Could not save {} ({})",
                target.display(),
                e.kind()
            ))
        })?;
        #[cfg(unix)]
        if secret_mode {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&target, fs::Permissions::from_mode(0o600)).map_err(|e| {
                DecisionError::Invalid(format!(
                    "Could not set permissions on {} ({})",
                    target.display(),
                    e.kind()
                ))
            })?;
        }
        Ok(())
    })();

    if write_result.is_err() {
        let _ = fs::remove_file(&tmp_path);
    }
    write_result.map(|()| target)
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
