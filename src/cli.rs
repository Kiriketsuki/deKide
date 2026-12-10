use base64::{Engine, engine::general_purpose::STANDARD};
use clap::{Args, Parser, Subcommand, ValueEnum};
use dekide::*;
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs,
    io::{self, IsTerminal, Read},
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
        #[arg(long, value_enum, default_value_t = CliHookMode::Shadow)]
        mode: CliHookMode,
        /// Path to append secret-scrubbed shadow JSONL entries
        #[arg(long, value_name = "PATH")]
        log: Option<PathBuf>,
        /// Total execution timeout budget in milliseconds
        #[arg(long, default_value_t = DEFAULT_HOOK_TIMEOUT_MS)]
        timeout_ms: u64,
        /// Provider name or auto
        #[arg(long)]
        provider: Option<String>,
        /// Model ID override
        #[arg(long)]
        model: Option<String>,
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
fn provider_report(client: &DecisionClient) -> Result<Value> {
    let mut rows = Vec::new();
    for p in client.registry.list() {
        let key = client.config.resolve_api_key(p, None)?;
        rows.push(json!({
            "name": p.name(),
            "displayName": p.display_name(),
            "defaultModel": p.default_model(),
            "primitives": p.primitives(),
            "modalities": p.modalities(),
            "hasFreeTier": p.has_free_tier(),
            "privacyNote": p.free_tier_privacy_warning(),
            "envVars": p.env_vars(),
            "configured": key.is_some() || !p.requires_auth(),
            "keySource": key.map(|k| k.source).unwrap_or_else(|| "missing".into())
        }));
    }
    Ok(json!({"defaultProvider":client.config.provider,"providers":rows}))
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
        Command::Providers => provider_report(&client()?)?,
        Command::Doctor { live, provider } => {
            let client = client()?;
            let mut report = provider_report(&client)?;
            report["version"] = json!(env!("CARGO_PKG_VERSION"));
            report["keyDir"] = json!(client.config.key_dir);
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
            let outcome = run_hook_from_stdin(&HookOptions {
                kind: kind.into(),
                mode: mode.into(),
                log_path: log,
                timeout_ms,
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
