use crate::PrivacyMode;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

const CACHE_TTL_SECS: u64 = 24 * 60 * 60;
const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum PrivacyDecision {
    Allow { reason: String },
    Block { reason: String },
}

impl PrivacyDecision {
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow { .. })
    }

    pub fn reason(&self) -> &str {
        match self {
            Self::Allow { reason } | Self::Block { reason } => reason,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PrivacyCheckContext {
    pub cwd: PathBuf,
    pub provider: String,
    pub policy_privacy: PrivacyMode,
    pub is_hook: bool,
    pub env: BTreeMap<String, String>,
    pub cache_path: Option<PathBuf>,
    pub github_api_base: Option<String>,
    pub timeout: Duration,
}

impl PrivacyCheckContext {
    pub fn from_process(
        cwd: PathBuf,
        provider: impl Into<String>,
        policy_privacy: PrivacyMode,
        is_hook: bool,
    ) -> Self {
        let env = crate::Config::load_in(&cwd)
            .map(|cfg| cfg.effective_env())
            .unwrap_or_else(|_| {
                std::env::vars_os()
                    .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
                    .collect()
            });
        Self {
            cwd,
            provider: provider.into(),
            policy_privacy,
            is_hook,
            env,
            cache_path: None,
            github_api_base: None,
            timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct RepoVisibilityCacheEntry {
    public: bool,
    checked_at: u64,
}

/// Only a literal loopback host qualifies. Never infer locality from a DNS lookup.
pub fn is_loopback_url(url: &str) -> bool {
    let Some((scheme, rest)) = url.split_once("://") else {
        return false;
    };
    if !matches!(scheme.to_ascii_lowercase().as_str(), "http" | "https")
        || url.contains('\\')
        || url.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return false;
    }
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    if authority == "::1" {
        return true;
    }
    if authority.contains('@') {
        return false;
    }
    let Ok(a) = authority.parse::<ureq::http::uri::Authority>() else {
        return false;
    };
    let host = a.host();
    let suffix = &authority[host.len()..];
    if !suffix.is_empty() && (a.port_u16().is_none() || !suffix.starts_with(':')) {
        return false;
    }
    if let Some(ip) = host.strip_prefix('[').and_then(|h| h.strip_suffix(']')) {
        return ip
            .parse::<std::net::Ipv6Addr>()
            .is_ok_and(|ip| ip.is_loopback());
    }
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

pub fn check_privacy_for_provider(
    ctx: &PrivacyCheckContext,
    provider: &dyn crate::DecisionProvider,
) -> PrivacyDecision {
    if provider.has_free_tier() || guarded(provider.name()) || guarded(&ctx.provider) {
        // Apply the same fail-closed rules to custom free-tier providers.
        return check_guarded(ctx);
    }
    if is_loopback_url(provider.endpoint()) {
        return PrivacyDecision::Allow {
            reason: "Local loopback endpoint".into(),
        };
    }
    check_privacy(ctx)
}

fn guarded(name: &str) -> bool {
    matches!(
        name.trim().to_ascii_lowercase().as_str(),
        "gemini" | "gemini-flash-lite" | "gemini_flash_lite"
    )
}

/// Fail-closed Free-Tier privacy guard.
pub fn check_privacy(ctx: &PrivacyCheckContext) -> PrivacyDecision {
    let provider = ctx.provider.trim().to_ascii_lowercase();
    if !guarded(&provider) {
        return PrivacyDecision::Allow {
            reason: format!("provider '{provider}' is not subject to Gemini Free-Tier guard"),
        };
    }

    check_guarded(ctx)
}
fn check_guarded(ctx: &PrivacyCheckContext) -> PrivacyDecision {
    if env_truthy(&ctx.env, "DEKIDE_PAID_TIER") {
        return PrivacyDecision::Allow {
            reason: "DEKIDE_PAID_TIER is enabled".into(),
        };
    }

    if env_truthy(&ctx.env, "DEKIDE_ALLOW_PRIVATE") {
        return PrivacyDecision::Allow {
            reason: "DEKIDE_ALLOW_PRIVATE override is enabled".into(),
        };
    }

    if !ctx.is_hook && ctx.policy_privacy == PrivacyMode::Any {
        return PrivacyDecision::Allow {
            reason: "policy privacy mode is 'any' outside hooks".into(),
        };
    }

    if ctx.policy_privacy == PrivacyMode::PaidOrPrivate {
        return PrivacyDecision::Block {
            reason: "policy requires paid tier or private provider on Gemini; set DEKIDE_PAID_TIER=1, use another provider, or pass --allow-private / DEKIDE_ALLOW_PRIVATE=1".into(),
        };
    }

    let slug = resolve_github_slug(&ctx.cwd);

    if let Some(list) = ctx.env.get("DEKIDE_PUBLIC_REPOS")
        && let Some(matched) = match_public_repos_allowlist(list, slug.as_deref(), &ctx.cwd)
    {
        return PrivacyDecision::Allow { reason: matched };
    }

    let Some(slug) = slug else {
        return PrivacyDecision::Block {
            reason: "working directory has no verified GitHub origin remote (fail-closed on Gemini Free Tier)".into(),
        };
    };

    let cache_path = ctx
        .cache_path
        .clone()
        .or_else(|| default_cache_path(&ctx.cwd, &ctx.env));
    let cache_key = slug.to_ascii_lowercase();
    let now = unix_now();

    if let Some(ref path) = cache_path
        && let Some(entry) = read_cache_entry(path, &cache_key)
        && now.saturating_sub(entry.checked_at) < CACHE_TTL_SECS
    {
        return if entry.public {
            PrivacyDecision::Allow {
                reason: format!("verified public GitHub repo '{slug}' (cached)"),
            }
        } else {
            PrivacyDecision::Block {
                reason: format!("GitHub repo '{slug}' is cached as non-public"),
            }
        };
    }

    let base = ctx
        .github_api_base
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            ctx.env
                .get("DEKIDE_GITHUB_API_BASE")
                .map(String::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
        })
        .unwrap_or(DEFAULT_GITHUB_API_BASE);

    match query_github_repo_public(base, &slug, ctx.timeout) {
        Ok(Some(true)) => {
            if let Some(ref path) = cache_path {
                write_cache_entry(path, &cache_key, true, now);
            }
            PrivacyDecision::Allow {
                reason: format!("verified public GitHub repo '{slug}' via GitHub API"),
            }
        }
        Ok(Some(false)) => {
            if let Some(ref path) = cache_path {
                write_cache_entry(path, &cache_key, false, now);
            }
            PrivacyDecision::Block {
                reason: format!("GitHub repo '{slug}' is private or not publicly accessible"),
            }
        }
        Ok(None) => PrivacyDecision::Block {
            reason: format!(
                "could not verify public status for GitHub repo '{slug}' (fail-closed)"
            ),
        },
        Err(reason) => PrivacyDecision::Block { reason },
    }
}

/// Resolve the GitHub `<owner>/<repo>` slug for the `origin` remote of `cwd`, if any.
pub fn resolve_github_slug(cwd: &Path) -> Option<String> {
    if let Some(url) = read_origin_url_from_git_dir(cwd)
        && let Some(slug) = parse_github_slug(&url)
    {
        return Some(slug);
    }

    if cwd.exists()
        && let Ok(output) = Command::new("git")
            .arg("-C")
            .arg(cwd)
            .args(["remote", "get-url", "origin"])
            .output()
        && output.status.success()
    {
        let url = String::from_utf8_lossy(&output.stdout);
        return parse_github_slug(url.trim());
    }

    None
}

fn read_origin_url_from_git_dir(start: &Path) -> Option<String> {
    let resolved;
    let base = if let Ok(canon) = fs::canonicalize(start) {
        resolved = canon;
        resolved.as_path()
    } else if start.is_absolute() {
        start
    } else {
        return None;
    };

    for dir in base.ancestors() {
        if dir.as_os_str().is_empty() {
            break;
        }
        let dot_git = dir.join(".git");
        if dot_git.is_dir() {
            if let Ok(config) = fs::read_to_string(dot_git.join("config"))
                && let Some(url) = parse_git_config_origin_url(&config)
            {
                return Some(url);
            }
            return None;
        }
        if dot_git.is_file() {
            let content = fs::read_to_string(&dot_git).ok()?;
            let gitdir_raw = content
                .lines()
                .find_map(|line| line.trim().strip_prefix("gitdir:"))?
                .trim();
            let gitdir = {
                let p = PathBuf::from(gitdir_raw);
                if p.is_absolute() { p } else { dir.join(p) }
            };
            if let Ok(config) = fs::read_to_string(gitdir.join("config"))
                && let Some(url) = parse_git_config_origin_url(&config)
            {
                return Some(url);
            }
            if let Ok(commondir_raw) = fs::read_to_string(gitdir.join("commondir")) {
                let common = {
                    let p = PathBuf::from(commondir_raw.trim());
                    if p.is_absolute() { p } else { gitdir.join(p) }
                };
                if let Ok(config) = fs::read_to_string(common.join("config"))
                    && let Some(url) = parse_git_config_origin_url(&config)
                {
                    return Some(url);
                }
            }
            return None;
        }
    }
    None
}

fn parse_git_config_origin_url(config: &str) -> Option<String> {
    let mut in_origin = false;
    for raw_line in config.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = &line[1..line.len() - 1].trim();
            in_origin = is_origin_remote_section(header);
            continue;
        }
        if in_origin
            && let Some((key, value)) = line.split_once('=')
            && key.trim().eq_ignore_ascii_case("url")
        {
            let value = strip_inline_comment(value.trim());
            let unquoted = value
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(value)
                .trim();
            if !unquoted.is_empty() {
                return Some(unquoted.to_owned());
            }
        }
    }
    None
}

fn is_origin_remote_section(header: &str) -> bool {
    let Some((section, rest)) = header.split_once(char::is_whitespace) else {
        return false;
    };
    if !section.eq_ignore_ascii_case("remote") {
        return false;
    }
    let subsection = rest.trim();
    subsection
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .is_some_and(|name| name == "origin")
}

fn strip_inline_comment(value: &str) -> &str {
    let mut in_quotes = false;
    for (idx, ch) in value.char_indices() {
        match ch {
            '"' => in_quotes = !in_quotes,
            '#' | ';' if !in_quotes => return value[..idx].trim_end(),
            _ => {}
        }
    }
    value
}

fn parse_github_slug(raw_url: &str) -> Option<String> {
    let url = raw_url.trim();
    if url.is_empty() {
        return None;
    }

    let path = if let Some(rest) = strip_scheme(url) {
        let (authority, path) = rest.split_once('/')?;
        let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
        let host = host_port.split_once(':').map_or(host_port, |(h, _)| h);
        if !host.eq_ignore_ascii_case("github.com") {
            return None;
        }
        path
    } else if let Some((left, path)) = url.split_once(':') {
        let host = left.rsplit_once('@').map_or(left, |(_, h)| h);
        if !host.eq_ignore_ascii_case("github.com") {
            return None;
        }
        path
    } else {
        return None;
    };

    let cleaned = path.trim_start_matches('/').trim_end_matches('/');
    let cleaned = cleaned.strip_suffix(".git").unwrap_or(cleaned);
    let mut segments = cleaned.split('/');
    let owner = segments.next()?;
    let repo = segments.next()?;
    if segments.next().is_some() {
        return None;
    }
    if !is_valid_slug_part(owner) || !is_valid_slug_part(repo) {
        return None;
    }
    Some(format!("{owner}/{repo}"))
}

fn strip_scheme(url: &str) -> Option<&str> {
    let (scheme, rest) = url.split_once("://")?;
    if matches!(
        scheme.to_ascii_lowercase().as_str(),
        "https" | "http" | "ssh" | "git"
    ) {
        Some(rest)
    } else {
        None
    }
}

fn is_valid_slug_part(part: &str) -> bool {
    !part.is_empty()
        && part != "."
        && part != ".."
        && part
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

fn env_truthy(env: &BTreeMap<String, String>, key: &str) -> bool {
    env.get(key)
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| matches!(v.as_str(), "1" | "true" | "yes"))
}

fn match_public_repos_allowlist(list: &str, slug: Option<&str>, cwd: &Path) -> Option<String> {
    let cwd_norm = normalize_path_for_prefix(cwd);
    let cwd_canon = fs::canonicalize(cwd)
        .ok()
        .map(|p| normalize_path_for_prefix(&p));

    for entry in list
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Some(s) = slug
            && entry.eq_ignore_ascii_case(s)
        {
            return Some(format!(
                "repo '{s}' is explicitly listed in DEKIDE_PUBLIC_REPOS"
            ));
        }

        if looks_like_path_prefix(entry) {
            let entry_path = Path::new(entry);
            let entry_norm = normalize_path_for_prefix(entry_path);
            if path_has_prefix(&cwd_norm, &entry_norm) {
                return Some(format!(
                    "working directory matches DEKIDE_PUBLIC_REPOS prefix '{entry}'"
                ));
            }
            if let (Some(c_cwd), Ok(c_entry)) = (&cwd_canon, fs::canonicalize(entry_path)) {
                let entry_canon = normalize_path_for_prefix(&c_entry);
                if path_has_prefix(c_cwd, &entry_canon) {
                    return Some(format!(
                        "working directory matches DEKIDE_PUBLIC_REPOS prefix '{entry}'"
                    ));
                }
            }
        }
    }
    None
}

fn looks_like_path_prefix(entry: &str) -> bool {
    if entry.starts_with('/') || entry.starts_with('\\') {
        return true;
    }
    let bytes = entry.as_bytes();
    bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && matches!(bytes[2], b'/' | b'\\')
}

fn normalize_path_for_prefix(path: &Path) -> String {
    let raw = path.to_string_lossy().replace('\\', "/");
    let stripped = raw.strip_prefix("//?/").unwrap_or(&raw);
    let bytes = stripped.as_bytes();
    let has_drive = bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':';
    let trimmed = stripped.trim_end_matches('/');
    if cfg!(windows) || has_drive {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_owned()
    }
}

fn path_has_prefix(path: &str, prefix: &str) -> bool {
    if prefix.is_empty() {
        return false;
    }
    if path == prefix {
        return true;
    }
    path.strip_prefix(prefix)
        .is_some_and(|rest| rest.starts_with('/'))
}

fn default_cache_path(cwd: &Path, env: &BTreeMap<String, String>) -> Option<PathBuf> {
    let get = |k: &str| {
        env.get(k)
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
            Some(suffix) => home?.join(suffix),
            None => cwd.join(dir),
        },
        None => get("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .or_else(|| home.map(|h| h.join(".config")))?
            .join("dekide"),
    };
    Some(key_dir.join("public-repo-cache.json"))
}

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn read_cache_entry(path: &Path, key: &str) -> Option<RepoVisibilityCacheEntry> {
    let text = fs::read_to_string(path).ok()?;
    let map: BTreeMap<String, RepoVisibilityCacheEntry> = serde_json::from_str(&text).ok()?;
    map.get(key).cloned()
}

fn write_cache_entry(path: &Path, key: &str, public: bool, checked_at: u64) {
    let mut map: BTreeMap<String, RepoVisibilityCacheEntry> = fs::read_to_string(path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    map.insert(
        key.to_owned(),
        RepoVisibilityCacheEntry { public, checked_at },
    );
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    if let Ok(json) = serde_json::to_string_pretty(&map) {
        let _ = fs::write(path, json);
    }
}

fn query_github_repo_public(
    api_base: &str,
    slug: &str,
    timeout: Duration,
) -> Result<Option<bool>, String> {
    let url = format!("{}/repos/{slug}", api_base.trim_end_matches('/'));
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .max_redirects(0)
        .build()
        .new_agent();

    let mut response = agent
        .get(&url)
        .header("Accept", "application/vnd.github+json")
        .header("User-Agent", "dekide")
        .call()
        .map_err(|e| format!("GitHub visibility check failed for '{slug}' (fail-closed): {e}"))?;

    let status = response.status().as_u16();
    match status {
        200 => {
            let body = response.body_mut().read_to_string().map_err(|_| {
                format!("could not read GitHub response for '{slug}' (fail-closed)")
            })?;
            let parsed: Value = serde_json::from_str(&body)
                .map_err(|_| format!("invalid JSON from GitHub API for '{slug}' (fail-closed)"))?;
            match parsed.get("private").and_then(Value::as_bool) {
                Some(false) => Ok(Some(true)),
                Some(true) => Ok(Some(false)),
                None => Ok(None),
            }
        }
        404 => Ok(Some(false)),
        other => Err(format!(
            "GitHub visibility check for '{slug}' returned HTTP {other} (fail-closed)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_github_remote_urls_and_rejects_non_github() {
        for (url, expected) in [
            ("https://github.com/Owner/Repo.git", Some("Owner/Repo")),
            ("https://github.com/Owner/Repo/", Some("Owner/Repo")),
            ("http://github.com/owner/repo", Some("owner/repo")),
            ("git@github.com:owner/repo.git", Some("owner/repo")),
            ("ssh://git@github.com/owner/repo.git", Some("owner/repo")),
            ("git://github.com/owner/repo.git", Some("owner/repo")),
            ("https://gitlab.com/owner/repo.git", None),
            ("https://github.com.evil.com/owner/repo.git", None),
            ("git@bitbucket.org:owner/repo.git", None),
            ("https://github.com/owner/repo/extra", None),
            ("https://github.com/../repo", None),
        ] {
            assert_eq!(parse_github_slug(url).as_deref(), expected, "url={url}");
        }
    }
}
