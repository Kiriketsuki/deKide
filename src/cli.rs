use base64::{Engine, engine::general_purpose::STANDARD};
use clap::{Args, Parser, Subcommand, ValueEnum};
use dekide::*;
use serde_json::{Value, json};
use std::{
    cell::RefCell,
    collections::BTreeSet,
    fs,
    io::{self, BufRead, IsTerminal, Read, Write},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    version,
    about = "Evaluate typed questions with calibrated decision models"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Guided setup wizard for provider, API keys, privacy defaults, and hook settings
    #[command(visible_alias = "init")]
    Setup(SetupArgs),
    /// View or modify persistent user settings in config.json
    Config {
        #[command(subcommand)]
        action: Option<ConfigCommand>,
    },
    /// Manage provider API keys stored in <key_dir>/<provider>.key
    Key {
        #[command(subcommand)]
        action: Option<KeyCommand>,
    },
    /// Evaluate questions from a JSON spec
    Decide {
        #[arg(long, value_name = "FILE")]
        spec: PathBuf,
        #[command(flatten)]
        options: Options,
    },
    /// Run an embedded or local preset
    Preset {
        name: String,
        #[command(flatten)]
        options: Options,
    },
    /// List embedded and local presets
    Presets,
    /// Evaluate input against a declarative policy bundle
    Policy {
        /// Policy name, path to a *.dekide.json file, or legacy preset name
        name: String,
        #[command(flatten)]
        options: Options,
        /// Allow evaluating private or unverified repositories on Gemini Free Tier
        #[arg(long)]
        allow_private: bool,
    },
    /// List embedded and local policy bundles
    Policies,
    /// Manage saved OpenAI-compatible and Gemini Generative endpoints
    Provider {
        #[command(subcommand)]
        action: Option<ProviderCommand>,
    },
    /// Show available providers and key sources
    Providers,
    /// Inspect configuration and optionally run a live decision
    Doctor {
        #[arg(long)]
        live: bool,
        #[arg(long)]
        provider: Option<String>,
    },
    /// Evaluate a policy against a labeled JSONL dataset
    Eval {
        #[arg(long, value_name = "POLICY")]
        policy: String,
        #[arg(long, value_name = "FILE")]
        dataset: PathBuf,
        /// Shuffle choice order and inject adversarial text to measure flip rate
        #[arg(long)]
        perturb: bool,
        /// Deterministic seed for perturbation testing
        #[arg(long, default_value_t = 42)]
        seed: u64,
        /// Number of equal-width bins for binned ECE
        #[arg(long, default_value_t = 10)]
        bins: usize,
        /// Provider name or auto
        #[arg(long)]
        provider: Option<String>,
        #[arg(long)]
        model: Option<String>,
        /// Enable TypeSafe long context
        #[arg(long)]
        long_context: bool,
    },
    /// Run the stdio JSON-RPC 2.0 MCP server
    Mcp,
    /// Run a native harness hook (reads JSON from stdin, fails open on error or privacy block)
    Hook {
        /// Hook to run
        #[arg(value_enum)]
        kind: CliHookKind,
        /// Execution mode: shadow (log only, silent stdout) or active (compact JSON advisory)
        #[arg(long, value_enum)]
        mode: Option<CliHookMode>,
        /// Path to append secret-scrubbed shadow JSONL entries
        #[arg(long, value_name = "PATH")]
        log: Option<PathBuf>,
        /// Total execution timeout budget in milliseconds
        #[arg(long)]
        timeout_ms: Option<u64>,
        /// Provider name or auto
        #[arg(long)]
        provider: Option<String>,
        /// Model ID override
        #[arg(long)]
        model: Option<String>,
    },
}

#[derive(Subcommand)]
enum ProviderCommand {
    List,
    Add {
        name: String,
        #[arg(long)]
        endpoint: String,
        #[arg(long)]
        model: String,
        #[arg(long)]
        display_name: Option<String>,
        #[arg(long, value_enum, default_value = "openai-compat")]
        kind: CompatKind,
        #[arg(long)]
        api_key_env: Option<String>,
        #[arg(long)]
        no_auth: bool,
        #[arg(long)]
        free_tier: bool,
    },
    #[command(visible_aliases=["rm","delete"])]
    Remove {
        name: String,
    },
}

fn manage_provider(action: ProviderCommand) -> Result<Value> {
    let config = Config::load()?;
    let mut saved = load_user_config(&config.key_dir)?;
    match action {
        ProviderCommand::List => return Ok(DecisionClient::new(config).provider_report()?),
        ProviderCommand::Add {
            name,
            endpoint,
            model,
            display_name,
            kind,
            api_key_env,
            no_auth,
            free_tier,
        } => {
            let definition = CustomProviderConfig {
                endpoint,
                model,
                display_name,
                kind,
                api_key_env,
                no_auth,
                free_tier,
            };
            definition.validate(&name)?;
            saved.providers.insert(name, definition);
        }
        ProviderCommand::Remove { name } => {
            if saved.providers.remove(&name).is_none() {
                return Err("Unknown custom provider".into());
            }
            if let Some(ref mut fallbacks) = saved.fallback_providers {
                fallbacks.retain(|entry| !entry.eq_ignore_ascii_case(&name));
                if fallbacks.is_empty() {
                    saved.fallback_providers = None;
                }
            }
        }
    }
    save_user_config(&config.key_dir, &saved)?;
    Ok(DecisionClient::new(Config::load()?).provider_report()?)
}

#[derive(Args, Default)]
struct SetupArgs {
    /// Apply provided flags without interactive prompts
    #[arg(long, visible_alias = "yes")]
    non_interactive: bool,
    /// Default provider (auto, gemini, typesafe, or custom)
    #[arg(long)]
    provider: Option<String>,
    /// Enable or disable Gemini Paid Tier (true/false)
    #[arg(long, value_parser = parse_cli_bool)]
    paid_tier: Option<bool>,
    /// Allow private or unverified repos on Gemini Free Tier (true/false)
    #[arg(long, value_parser = parse_cli_bool)]
    allow_private: Option<bool>,
    /// Comma-separated list of public repo slugs (owner/repo) or folder paths
    #[arg(long)]
    public_repos: Option<String>,
    /// Default Gemini model override
    #[arg(long)]
    gemini_model: Option<String>,
    /// Default TypeSafe model override
    #[arg(long)]
    typesafe_model: Option<String>,
    /// Custom Gemini API endpoint URL
    #[arg(long)]
    gemini_endpoint: Option<String>,
    /// Custom TypeSafe API endpoint URL
    #[arg(long)]
    typesafe_endpoint: Option<String>,
    /// Request timeout in milliseconds
    #[arg(long)]
    timeout_ms: Option<u64>,
    /// Default hook execution mode (shadow or active)
    #[arg(long)]
    hook_mode: Option<String>,
    /// Default hook timeout budget in milliseconds
    #[arg(long)]
    hook_timeout_ms: Option<u64>,
    /// Default hook shadow log file path
    #[arg(long)]
    hook_log: Option<String>,
    /// Skip the optional live connectivity check
    #[arg(long)]
    skip_live_check: bool,
}

#[derive(Subcommand)]
enum ConfigCommand {
    /// Show effective settings, their provenance, and provider key status
    Show {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Save a non-secret setting into config.json
    Set {
        /// Setting name (kebab-case, snake_case, or DEKIDE_* env name)
        key: String,
        /// Setting value
        value: String,
    },
    /// Print the effective value of one setting
    Get {
        /// Setting name (kebab-case, snake_case, or DEKIDE_* env name)
        key: String,
    },
    /// Remove a saved setting from config.json
    #[command(visible_aliases = ["rm", "remove", "delete"])]
    Unset {
        /// Setting name (kebab-case, snake_case, or DEKIDE_* env name)
        key: String,
    },
    /// Print the config.json and key directory paths
    Path,
    /// Clear all saved settings in config.json (leaves key files untouched)
    Reset {
        /// Skip confirmation prompt
        #[arg(long, short = 'y')]
        yes: bool,
    },
}

#[derive(Subcommand)]
enum KeyCommand {
    /// Show configured status and key source for every provider (never values)
    #[command(visible_alias = "list")]
    Status {
        /// Output as JSON
        #[arg(long)]
        json: bool,
    },
    /// Store a provider API key in <key_dir>/<provider>.key
    Set {
        /// Provider name (for example: gemini, typesafe)
        provider: String,
        /// Read the API key from standard input instead of prompting
        #[arg(long)]
        stdin: bool,
    },
    /// Remove a stored provider key file
    #[command(visible_aliases = ["rm", "delete", "clear"])]
    Remove {
        /// Provider name (for example: gemini, typesafe)
        provider: String,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliHookKind {
    #[value(name = "agent-route")]
    AgentRoute,
    #[value(name = "skill-suggest")]
    SkillSuggest,
    #[value(name = "diff-risk-gate")]
    DiffRiskGate,
}

impl From<CliHookKind> for HookKind {
    fn from(value: CliHookKind) -> Self {
        match value {
            CliHookKind::AgentRoute => Self::AgentRoute,
            CliHookKind::SkillSuggest => Self::SkillSuggest,
            CliHookKind::DiffRiskGate => Self::DiffRiskGate,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliHookMode {
    Shadow,
    Active,
}

impl From<CliHookMode> for HookMode {
    fn from(value: CliHookMode) -> Self {
        match value {
            CliHookMode::Shadow => Self::Shadow,
            CliHookMode::Active => Self::Active,
        }
    }
}

#[derive(Args, Default)]
struct Options {
    /// Text or @path to a UTF-8 file (defaults to piped stdin or spec input)
    #[arg(long)]
    input: Option<String>,
    /// Attach a local PNG or JPEG image
    #[arg(long, value_name = "PATH")]
    image: Vec<PathBuf>,
    /// Attach a local PDF, PNG or JPEG file
    #[arg(long, value_name = "PATH")]
    file: Vec<PathBuf>,
    /// Provider name or auto
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    model: Option<String>,
    /// Enable TypeSafe long context
    #[arg(long)]
    long_context: bool,
    /// Include the original provider response
    #[arg(long)]
    raw: bool,
}

fn parse_cli_bool(raw: &str) -> std::result::Result<bool, String> {
    parse_bool_setting("boolean flag", raw).map_err(|e| e.to_string())
}

const PRESETS: [(&str, &str); 4] = [
    (
        "classify-item",
        include_str!("../presets/classify-item.json"),
    ),
    ("gate-review", include_str!("../presets/gate-review.json")),
    ("route-skill", include_str!("../presets/route-skill.json")),
    (
        "triage-thread",
        include_str!("../presets/triage-thread.json"),
    ),
];

fn parse_spec(text: &str) -> Result<Value> {
    serde_json::from_str(text).map_err(|e| {
        format!(
            "Invalid JSON spec at line {}, column {}",
            e.line(),
            e.column()
        )
        .into()
    })
}

fn preset(name: &str) -> Result<Value> {
    if Path::new(name).file_name().and_then(|s| s.to_str()) != Some(name)
        || name.contains(['/', '\\', ':'])
    {
        return Err("Expected a preset name".into());
    }
    let path = Path::new("presets").join(format!("{name}.json"));
    match fs::read_to_string(path) {
        Ok(text) => parse_spec(&text),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let (_, text) = PRESETS
                .iter()
                .find(|(n, _)| *n == name)
                .ok_or("Unknown preset. Run dekide presets.")?;
            parse_spec(text)
        }
        Err(e) => Err(e.into()),
    }
}

fn list_presets() -> Result<Value> {
    let mut names: BTreeSet<_> = PRESETS.iter().map(|(name, _)| name.to_string()).collect();
    match fs::read_dir("presets") {
        Ok(entries) => {
            for entry in entries {
                let entry = entry?;
                let path = entry.path();
                if path.extension().is_some_and(|e| e == "json")
                    && entry.file_type()?.is_file()
                    && let Some(name) = path.file_stem().and_then(|n| n.to_str())
                {
                    names.insert(name.into());
                }
            }
        }
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e.into()),
    }
    let mut rows = Vec::new();
    for name in names {
        let spec = preset(&name)?;
        let questions: Vec<_> = spec["questions"]
            .as_object()
            .ok_or("Expected preset questions")?
            .keys()
            .collect();
        rows.push(json!({
            "name": name,
            "description": spec["description"].as_str().unwrap_or_default(),
            "questions": questions
        }));
    }
    Ok(json!({"presets":rows}))
}

struct KeyStatusRow {
    provider: String,
    configured: bool,
    source: String,
}

fn collect_key_status(client: &DecisionClient) -> Result<Vec<KeyStatusRow>> {
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for p in client.registry.list() {
        let key = client.config.resolve_api_key(p, None)?;
        seen.insert(p.name().to_owned());
        rows.push(KeyStatusRow {
            provider: p.name().to_owned(),
            configured: key.is_some() || !p.requires_auth(),
            source: key.map(|k| k.source).unwrap_or_else(|| "missing".into()),
        });
    }
    for name in list_key_files(&client.config.key_dir)? {
        if seen.insert(name.clone()) {
            let path = client.config.key_dir.join(format!("{name}.key"));
            let non_empty = fs::read_to_string(&path)
                .map(|s| !s.trim().is_empty())
                .unwrap_or(false);
            rows.push(KeyStatusRow {
                provider: name,
                configured: non_empty,
                source: if non_empty {
                    format!("file:{}", path.display())
                } else {
                    "missing".into()
                },
            });
        }
    }
    Ok(rows)
}

fn print_aligned_table(headers: &[&str], rows: &[Vec<String>]) {
    let mut widths: Vec<usize> = headers.iter().map(|h| h.len()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if let Some(w) = widths.get_mut(i) {
                *w = (*w).max(cell.len());
            }
        }
    }
    let format_row = |cells: &[String]| -> String {
        cells
            .iter()
            .enumerate()
            .map(|(i, c)| {
                if i + 1 == cells.len() {
                    c.clone()
                } else {
                    format!("{c:<width$}", width = widths[i])
                }
            })
            .collect::<Vec<_>>()
            .join("  ")
    };
    let header_cells: Vec<String> = headers.iter().map(|h| (*h).to_owned()).collect();
    println!("{}", format_row(&header_cells));
    let sep_cells: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    println!("{}", format_row(&sep_cells));
    for row in rows {
        println!("{}", format_row(row));
    }
}

fn handle_config_command(action: ConfigCommand) -> Result<()> {
    match action {
        ConfigCommand::Show { json: as_json } => {
            let client = DecisionClient::new(Config::load()?);
            let entries = config_entries_report(&client.config);
            let keys = collect_key_status(&client)?;
            if as_json {
                let key_json: Vec<Value> = keys
                    .iter()
                    .map(|k| {
                        json!({
                            "provider": k.provider,
                            "configured": k.configured,
                            "source": k.source,
                        })
                    })
                    .collect();
                let payload = json!({
                    "configPath": client.config.config_path,
                    "keyDir": client.config.key_dir,
                    "settings": entries,
                    "keys": key_json,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!("Config file: {}", client.config.config_path.display());
                println!("Key dir:     {}", client.config.key_dir.display());
                println!();
                let setting_rows: Vec<Vec<String>> = entries
                    .iter()
                    .map(|e| {
                        vec![
                            e.key.clone(),
                            e.value.clone().unwrap_or_else(|| "(default)".into()),
                            e.source.clone(),
                        ]
                    })
                    .collect();
                print_aligned_table(&["Setting", "Value", "Source"], &setting_rows);
                println!();
                println!("Provider Keys");
                let key_rows: Vec<Vec<String>> = keys
                    .iter()
                    .map(|k| {
                        vec![
                            k.provider.clone(),
                            if k.configured {
                                "configured".into()
                            } else {
                                "not configured".into()
                            },
                            k.source.clone(),
                        ]
                    })
                    .collect();
                print_aligned_table(&["Provider", "Status", "Source"], &key_rows);
            }
            Ok(())
        }
        ConfigCommand::Set { key, value } => {
            let parsed_key = ConfigKey::parse(&key)?;
            let cfg = Config::load()?;
            let mut saved = load_user_config(&cfg.key_dir)?;
            let normalized_val = saved.set_field(parsed_key, &value)?;
            let path = save_user_config(&cfg.key_dir, &saved)?;
            let display_val = if normalized_val.is_empty() {
                "(empty)".to_owned()
            } else {
                normalized_val
            };
            println!(
                "Set {} = {} in {}.",
                parsed_key.canonical_name(),
                display_val,
                path.display()
            );
            let reloaded = Config::load()?;
            let src = reloaded.setting_source(parsed_key);
            if src.starts_with("env:") || src == "dekide.env" {
                println!(
                    "Note: {} is currently overridden by {}.",
                    parsed_key.canonical_name(),
                    src
                );
            }
            Ok(())
        }
        ConfigCommand::Get { key } => {
            let parsed_key = ConfigKey::parse(&key)?;
            let cfg = Config::load()?;
            if let Some(val) = cfg.get_setting(parsed_key) {
                println!("{val}");
            }
            Ok(())
        }
        ConfigCommand::Unset { key } => {
            let parsed_key = ConfigKey::parse(&key)?;
            let cfg = Config::load()?;
            let mut saved = load_user_config(&cfg.key_dir)?;
            let existed = saved.unset_field(parsed_key);
            let path = save_user_config(&cfg.key_dir, &saved)?;
            if existed {
                println!(
                    "Removed {} from {}.",
                    parsed_key.canonical_name(),
                    path.display()
                );
            } else {
                println!(
                    "{} was not set in {}.",
                    parsed_key.canonical_name(),
                    path.display()
                );
            }
            Ok(())
        }
        ConfigCommand::Path => {
            let cfg = Config::load()?;
            println!("Config file: {}", cfg.config_path.display());
            println!("Key dir:     {}", cfg.key_dir.display());
            Ok(())
        }
        ConfigCommand::Reset { yes } => {
            let cfg = Config::load()?;
            if !yes {
                if !io::stdin().is_terminal() {
                    return Err("Pass --yes to reset config.json in non-interactive mode.".into());
                }
                print!(
                    "Reset saved settings in {}? Key files will not be removed. [y/N]: ",
                    cfg.config_path.display()
                );
                io::stdout().flush()?;
                let mut answer = String::new();
                io::stdin().read_line(&mut answer)?;
                if !matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes") {
                    println!("Cancelled.");
                    return Ok(());
                }
            }
            let removed = reset_user_config(&cfg.key_dir)?;
            if removed {
                println!(
                    "Cleared {}. API key files were left untouched.",
                    cfg.config_path.display()
                );
            } else {
                println!(
                    "No config file found at {}. Nothing to reset.",
                    cfg.config_path.display()
                );
            }
            Ok(())
        }
    }
}

fn handle_key_command(action: KeyCommand) -> Result<()> {
    match action {
        KeyCommand::Status { json: as_json } => {
            let client = DecisionClient::new(Config::load()?);
            let rows = collect_key_status(&client)?;
            if as_json {
                let items: Vec<Value> = rows
                    .iter()
                    .map(|r| {
                        json!({
                            "provider": r.provider,
                            "configured": r.configured,
                            "source": r.source,
                        })
                    })
                    .collect();
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "keyDir": client.config.key_dir,
                        "providers": items,
                    }))?
                );
            } else {
                println!("Key dir: {}", client.config.key_dir.display());
                println!();
                let table: Vec<Vec<String>> = rows
                    .iter()
                    .map(|r| {
                        vec![
                            r.provider.clone(),
                            if r.configured {
                                "configured".into()
                            } else {
                                "not configured".into()
                            },
                            r.source.clone(),
                        ]
                    })
                    .collect();
                print_aligned_table(&["Provider", "Status", "Source"], &table);
            }
            Ok(())
        }
        KeyCommand::Set {
            provider,
            stdin: read_from_stdin,
        } => {
            let provider = validate_provider_name(&provider)?;
            let cfg = Config::load()?;
            let raw_key = if read_from_stdin || !io::stdin().is_terminal() {
                let mut buf = String::new();
                io::stdin().read_to_string(&mut buf)?;
                buf
            } else {
                rpassword::prompt_password(format!(
                    "Enter API key for {provider} (input hidden): "
                ))?
            };
            let trimmed = raw_key.trim();
            if trimmed.is_empty() {
                return Err("API key must not be empty.".into());
            }
            let path = save_api_key(&cfg.key_dir, &provider, trimmed)?;
            println!(
                "Saved API key for {provider} ({} chars) to {}.",
                trimmed.len(),
                path.display()
            );
            let registry = ProviderRegistry::default();
            if let Some(p) = registry.get(&provider)
                && let Some(env_var) = cfg.shadowing_env_var(p)
            {
                println!(
                    "Warning: {env_var} is set in your environment and currently shadows {}.",
                    path.display()
                );
            }
            Ok(())
        }
        KeyCommand::Remove { provider } => {
            let provider = validate_provider_name(&provider)?;
            let cfg = Config::load()?;
            let removed = remove_api_key(&cfg.key_dir, &provider)?;
            if removed {
                println!(
                    "Removed API key file for {provider} from {}.",
                    cfg.key_dir.display()
                );
            } else {
                println!(
                    "No API key file found for {provider} in {}.",
                    cfg.key_dir.display()
                );
            }
            Ok(())
        }
    }
}

struct SharedStdinReader<'a, 'b>(&'a RefCell<io::StdinLock<'b>>);

impl Read for SharedStdinReader<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.borrow_mut().read(buf)
    }
}

impl BufRead for SharedStdinReader<'_, '_> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        Err(io::Error::other(
            "direct fill_buf unsupported; use read_line",
        ))
    }

    fn consume(&mut self, amt: usize) {
        self.0.borrow_mut().consume(amt);
    }

    fn read_line(&mut self, buf: &mut String) -> io::Result<usize> {
        self.0.borrow_mut().read_line(buf)
    }
}

fn handle_setup_command(args: SetupArgs) -> Result<()> {
    let cfg = Config::load()?;
    if args.non_interactive {
        let mut saved = load_user_config(&cfg.key_dir)?;
        if let Some(ref v) = args.provider {
            saved.set_field(ConfigKey::Provider, v)?;
        }
        if let Some(v) = args.paid_tier {
            saved.paid_tier = Some(v);
        }
        if let Some(v) = args.allow_private {
            saved.allow_private = Some(v);
        }
        if let Some(ref v) = args.public_repos {
            saved.set_field(ConfigKey::PublicRepos, v)?;
        }
        if let Some(ref v) = args.gemini_model {
            saved.set_field(ConfigKey::GeminiModel, v)?;
        }
        if let Some(ref v) = args.typesafe_model {
            saved.set_field(ConfigKey::TypesafeModel, v)?;
        }
        if let Some(ref v) = args.gemini_endpoint {
            saved.set_field(ConfigKey::GeminiEndpoint, v)?;
        }
        if let Some(ref v) = args.typesafe_endpoint {
            saved.set_field(ConfigKey::TypesafeEndpoint, v)?;
        }
        if let Some(v) = args.timeout_ms {
            saved.set_field(ConfigKey::TimeoutMs, &v.to_string())?;
        }
        if let Some(ref v) = args.hook_mode {
            saved.set_field(ConfigKey::HookMode, v)?;
        }
        if let Some(v) = args.hook_timeout_ms {
            saved.set_field(ConfigKey::HookTimeoutMs, &v.to_string())?;
        }
        if let Some(ref v) = args.hook_log {
            saved.set_field(ConfigKey::HookLog, v)?;
        }
        let path = save_user_config(&cfg.key_dir, &saved)?;
        let effective_provider = saved
            .provider
            .as_deref()
            .unwrap_or(&cfg.provider)
            .to_owned();
        println!("Setup complete.");
        println!("  Config file: {}", path.display());
        println!("  Key dir:     {}", cfg.key_dir.display());
        println!("  Provider:    {effective_provider}");
        return Ok(());
    }

    let opts = SetupPromptOptions {
        skip_live_check: args.skip_live_check,
    };
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut writer = stdout.lock();
    if stdin.is_terminal() {
        let mut reader = stdin.lock();
        let mut read_secret = |prompt: &str| {
            rpassword::prompt_password(prompt)
                .map_err(|e| DecisionError::Invalid(format!("Could not read hidden input: {e}")))
        };
        run_setup_wizard(&cfg, &mut reader, &mut writer, &mut read_secret, &opts)?;
    } else {
        let shared = RefCell::new(stdin.lock());
        let mut reader = SharedStdinReader(&shared);
        let mut read_secret = |_prompt: &str| {
            let mut line = String::new();
            shared
                .borrow_mut()
                .read_line(&mut line)
                .map_err(|e| DecisionError::Invalid(format!("Could not read input: {e}")))?;
            Ok(line.trim().to_owned())
        };
        run_setup_wizard(&cfg, &mut reader, &mut writer, &mut read_secret, &opts)?;
    }
    Ok(())
}

fn read_media(path: &Path, image_only: bool) -> Result<ContentBlock> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mime = match ext.as_str() {
        "png" => "image/png",
        "jpeg" | "jpg" => "image/jpeg",
        "pdf" if !image_only => "application/pdf",
        _ => return Err("Expected a PNG or JPEG image, or a PDF with --file".into()),
    };
    let media = Media {
        mime_type: mime.into(),
        data: Some(STANDARD.encode(fs::read(path)?)),
        url: None,
    };
    Ok(if mime == "application/pdf" {
        ContentBlock::Document(media)
    } else {
        ContentBlock::Image(media)
    })
}

fn read_input(opt: &Options, spec_input: Option<Value>) -> Result<DecisionInput> {
    let text = match opt.input.as_deref() {
        Some(s) => Some(match s.strip_prefix('@') {
            Some(path) => fs::read_to_string(path)?,
            None => s.into(),
        }),
        None if !io::stdin().is_terminal() => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            (!buf.trim().is_empty()).then_some(buf)
        }
        None => None,
    };
    let input = match text {
        Some(s) => Some(DecisionInput::Text(s)),
        None => spec_input
            .map(serde_json::from_value)
            .transpose()
            .map_err(|_| "Invalid spec input")?,
    };
    if opt.image.is_empty() && opt.file.is_empty() {
        return input
            .ok_or_else(|| "Missing input. Supply text, a file, stdin, or spec input.".into());
    }
    let mut blocks = match input {
        None => Vec::new(),
        Some(DecisionInput::Block(b)) => vec![b],
        Some(DecisionInput::Blocks(bs)) => bs,
        Some(DecisionInput::Text(text)) => vec![ContentBlock::Text { text }],
        Some(DecisionInput::Json(v)) => vec![ContentBlock::Text {
            text: v.to_string(),
        }],
    };
    for path in &opt.image {
        blocks.push(read_media(path, true)?);
    }
    for path in &opt.file {
        blocks.push(read_media(path, false)?);
    }
    Ok(DecisionInput::Blocks(blocks))
}

fn decide(client: &DecisionClient, mut spec: Value, opt: Options) -> Result<Value> {
    let obj = spec
        .as_object_mut()
        .ok_or("Expected a JSON object in the decision spec")?;
    let state = obj.remove("state");
    let spec_input = obj.insert("input".into(), Value::Null).or(state);
    let mut req: DecisionRequest = serde_json::from_value(spec).map_err(
        |_| "Invalid decision spec. Check the questions, input, model and provider fields.",
    )?;
    req.input = read_input(&opt, spec_input)?;
    req.provider = opt.provider.or(req.provider);
    req.model = opt.model.or(req.model);
    req.long_context |= opt.long_context;
    let mut res = client.decide(&req)?;
    if !opt.raw {
        res.raw = None;
    }
    Ok(serde_json::to_value(res)?)
}

pub fn run() -> Result<()> {
    let args = Cli::parse();
    let client = || Config::load().map(DecisionClient::new);
    let report = match args.command {
        Command::Setup(setup_args) => {
            handle_setup_command(setup_args)?;
            return Ok(());
        }
        Command::Config { action } => {
            handle_config_command(action.unwrap_or(ConfigCommand::Show { json: false }))?;
            return Ok(());
        }
        Command::Key { action } => {
            handle_key_command(action.unwrap_or(KeyCommand::Status { json: false }))?;
            return Ok(());
        }
        Command::Presets => list_presets()?,
        Command::Policies => json!({ "policies": list_policies()? }),
        Command::Policy {
            name,
            options,
            allow_private,
        } => {
            let spec = load_policy(&name)?;
            let input = read_input(&options, None)?;
            let eval = evaluate_policy(
                &client()?,
                &spec,
                input,
                &PolicyEvalOptions {
                    provider: options.provider,
                    model: options.model,
                    long_context: options.long_context,
                    raw: options.raw,
                    allow_private,
                    check_privacy: true,
                    ..Default::default()
                },
            )?;
            serde_json::to_value(eval)?
        }
        Command::Provider { action } => manage_provider(action.unwrap_or(ProviderCommand::List))?,
        Command::Providers => client()?.provider_report()?,
        Command::Doctor { live, provider } => {
            let client = client()?;
            let mut report = client.provider_report()?;
            report["version"] = json!(env!("CARGO_PKG_VERSION"));
            report["keyDir"] = json!(client.config.key_dir);
            report["configPath"] = json!(client.config.config_path);
            if live {
                let req = DecisionRequest {
                    provider,
                    model: None,
                    long_context: false,
                    input: DecisionInput::Text("The login button returns HTTP 500.".into()),
                    questions: [(
                        "is_bug".into(),
                        Question::Noul {
                            instructions: "Does this report a software bug?".into(),
                            criteria: None,
                        },
                    )]
                    .into(),
                };
                let res = client.decide(&req)?;
                report["liveCheck"] = json!({
                    "ok": true,
                    "provider": res.provider,
                    "model": res.model,
                    "latencyMs": res.latency_ms,
                    "usage": res.usage,
                    "answer": res.answers["is_bug"]
                });
            }
            report
        }
        Command::Decide { spec, options } => {
            decide(&client()?, parse_spec(&fs::read_to_string(spec)?)?, options)?
        }
        Command::Preset { name, options } => decide(&client()?, preset(&name)?, options)?,
        Command::Eval {
            policy,
            dataset,
            perturb,
            seed,
            bins,
            provider,
            model,
            long_context,
        } => {
            let spec = load_policy(&policy)?;
            let cases = load_jsonl_dataset(&dataset)?;
            let base_dir = dataset
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .to_path_buf();
            let opts = EvalOptions {
                num_bins: bins,
                perturb,
                seed,
                base_dir,
                provider,
                model,
                long_context,
                ..Default::default()
            };
            let report = run_eval(&client()?, &spec, &cases, &opts)?;
            serde_json::to_value(report)?
        }
        Command::Mcp => {
            run_stdio(&client()?)?;
            return Ok(());
        }
        Command::Hook {
            kind,
            mode,
            log,
            timeout_ms,
            provider,
            model,
        } => {
            let loaded_cfg = if mode.is_none() || timeout_ms.is_none() {
                Config::load().ok()
            } else {
                None
            };
            let effective_mode = mode
                .map(HookMode::from)
                .or_else(|| {
                    loaded_cfg
                        .as_ref()
                        .and_then(|c| c.hook_mode.parse::<HookMode>().ok())
                })
                .unwrap_or(HookMode::Shadow);
            let effective_timeout_ms = timeout_ms
                .or_else(|| loaded_cfg.as_ref().map(|c| c.hook_timeout_ms))
                .unwrap_or(DEFAULT_HOOK_TIMEOUT_MS);
            let outcome = run_hook_from_stdin(&HookOptions {
                kind: kind.into(),
                mode: effective_mode,
                log_path: log,
                timeout_ms: effective_timeout_ms,
                provider,
                model,
            });
            if let Some(stdout) = outcome.stdout {
                println!("{stdout}");
            }
            return Ok(());
        }
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
