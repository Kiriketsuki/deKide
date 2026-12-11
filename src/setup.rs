use crate::{
    Config, DecisionClient, DecisionError, DecisionInput, DecisionRequest, ProviderRegistry,
    Question, SavedConfig, load_user_config, parse_hook_mode_setting, parse_positive_u64,
    parse_public_repos_list, save_api_key, save_user_config, scrub_secrets,
    validate_provider_setting,
};
use std::{
    io::{BufRead, Write},
    path::PathBuf,
};

#[derive(Debug, Clone, Default)]
pub struct SetupPromptOptions {
    pub skip_live_check: bool,
}

#[derive(Debug, Clone)]
pub struct SetupSummary {
    pub config_path: PathBuf,
    pub key_dir: PathBuf,
    pub provider: String,
    pub saved_keys: Vec<String>,
    pub live_check_ok: Option<bool>,
}

/// Interactive guided wizard for configuring default provider, API keys, privacy tier,
/// public repo allowlist, optional defaults, and an optional live connectivity check.
pub fn run_setup_wizard<R, W, S>(
    config: &Config,
    reader: &mut R,
    writer: &mut W,
    read_secret: &mut S,
    opts: &SetupPromptOptions,
) -> Result<SetupSummary, DecisionError>
where
    R: BufRead,
    W: Write,
    S: FnMut(&str) -> Result<String, DecisionError>,
{
    let mut saved: SavedConfig = load_user_config(&config.key_dir)?;
    let mut saved_keys = Vec::new();
    let registry = ProviderRegistry::default();

    write_line(writer, "deKide setup")?;
    write_line(
        writer,
        &format!("Config file: {}", config.config_path.display()),
    )?;
    write_line(
        writer,
        &format!("Key dir:     {}", config.key_dir.display()),
    )?;
    write_line(
        writer,
        "Press Enter at any prompt to keep the current value.",
    )?;
    write_line(writer, "")?;

    // 1. Default provider
    let current_provider = saved
        .provider
        .as_deref()
        .unwrap_or(&config.provider)
        .to_owned();
    let provider_input = prompt_line(
        reader,
        writer,
        &format!("Default provider (auto, gemini, typesafe) [{current_provider}]: "),
    )?;
    let effective_provider = if provider_input.is_empty() {
        current_provider
    } else {
        let validated = validate_provider_setting(&provider_input)?;
        saved.provider = Some(validated.clone());
        validated
    };

    // 2. Provider API key(s)
    let key_targets: Vec<&str> = match effective_provider.as_str() {
        "auto" => vec!["gemini", "typesafe"],
        "gemini" => vec!["gemini"],
        "typesafe" => vec!["typesafe"],
        other => vec![other],
    };

    for provider_name in key_targets {
        let label = match provider_name {
            "gemini" => "Gemini",
            "typesafe" => "TypeSafe",
            other => other,
        };
        let (status, shadow_env) = if let Some(p) = registry.get(provider_name) {
            let status = match config.resolve_api_key(p, None)? {
                Some(k) => format!("configured via {}", k.source),
                None => "not set".to_owned(),
            };
            (status, config.shadowing_env_var(p))
        } else {
            let path = config.key_dir.join(format!("{provider_name}.key"));
            let status = if path.is_file() {
                format!("configured via file:{}", path.display())
            } else {
                "not set".to_owned()
            };
            (status, None)
        };

        let action_hint = if status == "not set" {
            "press Enter to skip"
        } else {
            "press Enter to keep"
        };
        let prompt = format!("{label} API key [{status}] ({action_hint}): ");
        let raw_secret = read_secret(&prompt)?;
        let secret = raw_secret.trim();
        if !secret.is_empty() {
            let saved_path = save_api_key(&config.key_dir, provider_name, secret)?;
            saved_keys.push(provider_name.to_owned());
            write_line(
                writer,
                &format!(
                    "Saved API key for {provider_name} ({} chars) to {}.",
                    secret.len(),
                    saved_path.display()
                ),
            )?;
            if let Some(env_var) = shadow_env {
                write_line(
                    writer,
                    &format!(
                        "Note: {env_var} is set in this shell and currently shadows the saved key file."
                    ),
                )?;
            }
        }
    }

    // 3. Paid-tier Gemini billing (when gemini or auto is selected)
    if matches!(effective_provider.as_str(), "auto" | "gemini") {
        write_line(writer, "")?;
        write_line(
            writer,
            "Gemini Paid Tier allows private repos without training; Free Tier restricts auto-hooks and policies to verified public repos.",
        )?;
        let current_paid = saved.paid_tier.unwrap_or(config.paid_tier);
        let hint = if current_paid { "Y/n" } else { "y/N" };
        let paid_input = prompt_line(reader, writer, &format!("Use Gemini Paid Tier? [{hint}]: "))?;
        if !paid_input.is_empty() {
            saved.paid_tier = Some(parse_yes_no("paid-tier", &paid_input)?);
        }
    }

    // 4. Public repo allowlist
    let current_repos: Vec<String> = saved
        .public_repos
        .clone()
        .unwrap_or_else(|| config.public_repos.clone());
    let repos_display = if current_repos.is_empty() {
        "none".to_owned()
    } else {
        current_repos.join(", ")
    };
    let repos_input = prompt_line(
        reader,
        writer,
        &format!(
            "Public repo allowlist (comma-separated owner/repo or paths, '-' to clear) [{repos_display}]: "
        ),
    )?;
    if !repos_input.is_empty() {
        if repos_input == "-" || repos_input.eq_ignore_ascii_case("none") {
            saved.public_repos = None;
        } else {
            saved.public_repos = Some(parse_public_repos_list(&repos_input));
        }
    }

    // 5. Optional defaults (quick and skippable with Enter)
    let opt_input = prompt_line(
        reader,
        writer,
        "Configure optional defaults (models, timeouts, hooks)? [y/N]: ",
    )?;
    if !opt_input.is_empty() && parse_yes_no("optional defaults", &opt_input)? {
        let gm_cur = saved
            .gemini_model
            .as_deref()
            .or(config.gemini_model.as_deref())
            .unwrap_or("default");
        let gm = prompt_line(
            reader,
            writer,
            &format!("Gemini model ('-' to clear) [{gm_cur}]: "),
        )?;
        if gm == "-" {
            saved.gemini_model = None;
        } else if !gm.is_empty() {
            saved.gemini_model = Some(gm);
        }

        let tm_cur = saved
            .typesafe_model
            .as_deref()
            .or(config.typesafe_model.as_deref())
            .unwrap_or("default");
        let tm = prompt_line(
            reader,
            writer,
            &format!("TypeSafe model ('-' to clear) [{tm_cur}]: "),
        )?;
        if tm == "-" {
            saved.typesafe_model = None;
        } else if !tm.is_empty() {
            saved.typesafe_model = Some(tm);
        }

        let to_cur = saved.timeout_ms.unwrap_or(config.timeout_ms);
        let to = prompt_line(
            reader,
            writer,
            &format!("Request timeout in ms [{to_cur}]: "),
        )?;
        if !to.is_empty() {
            saved.timeout_ms = Some(parse_positive_u64("timeout-ms", &to)?);
        }

        let hm_cur = saved
            .hook_mode
            .as_deref()
            .unwrap_or(&config.hook_mode)
            .to_owned();
        let hm = prompt_line(
            reader,
            writer,
            &format!("Default hook mode (shadow, active) [{hm_cur}]: "),
        )?;
        if !hm.is_empty() {
            saved.hook_mode = Some(parse_hook_mode_setting(&hm)?);
        }

        let ht_cur = saved.hook_timeout_ms.unwrap_or(config.hook_timeout_ms);
        let ht = prompt_line(
            reader,
            writer,
            &format!("Default hook timeout in ms [{ht_cur}]: "),
        )?;
        if !ht.is_empty() {
            saved.hook_timeout_ms = Some(parse_positive_u64("hook-timeout-ms", &ht)?);
        }

        let hl_cur = saved
            .hook_log
            .as_deref()
            .or(config.hook_log.as_deref())
            .unwrap_or("default");
        let hl = prompt_line(
            reader,
            writer,
            &format!("Default hook log path ('-' to clear) [{hl_cur}]: "),
        )?;
        if hl == "-" {
            saved.hook_log = None;
        } else if !hl.is_empty() {
            saved.hook_log = Some(hl);
        }
    }

    let config_path = save_user_config(&config.key_dir, &saved)?;

    // 6. Optional live check
    let mut live_check_ok = None;
    if !opts.skip_live_check {
        let live_input = prompt_line(reader, writer, "Run live check now? [Y/n]: ")?;
        let run_live = if live_input.is_empty() {
            true
        } else {
            parse_yes_no("live check", &live_input)?
        };
        if run_live {
            match run_live_doctor_check() {
                Ok(msg) => {
                    write_line(writer, &msg)?;
                    live_check_ok = Some(true);
                }
                Err(err) => {
                    write_line(
                        writer,
                        &format!(
                            "Live check failed: {}",
                            scrub_secrets(&err.to_string(), &[])
                        ),
                    )?;
                    live_check_ok = Some(false);
                }
            }
        }
    }

    // 7. Crisp summary (never prints API keys)
    write_line(writer, "")?;
    write_line(writer, "Setup complete.")?;
    write_line(writer, &format!("  Config file: {}", config_path.display()))?;
    write_line(
        writer,
        &format!("  Key dir:     {}", config.key_dir.display()),
    )?;
    write_line(writer, &format!("  Provider:    {effective_provider}"))?;
    if !saved_keys.is_empty() {
        write_line(writer, &format!("  Keys saved:  {}", saved_keys.join(", ")))?;
    }

    Ok(SetupSummary {
        config_path,
        key_dir: config.key_dir.clone(),
        provider: effective_provider,
        saved_keys,
        live_check_ok,
    })
}

fn run_live_doctor_check() -> Result<String, DecisionError> {
    let client = DecisionClient::new(Config::load()?);
    let req = DecisionRequest {
        provider: None,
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
    Ok(format!(
        "Live check passed ({} / {}, {} ms).",
        res.provider, res.model, res.latency_ms
    ))
}

fn prompt_line<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    prompt: &str,
) -> Result<String, DecisionError> {
    writer
        .write_all(prompt.as_bytes())
        .and_then(|()| writer.flush())
        .map_err(|e| DecisionError::Invalid(format!("Could not write prompt: {e}")))?;
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .map_err(|e| DecisionError::Invalid(format!("Could not read input: {e}")))?;
    Ok(line.trim().to_owned())
}

fn write_line<W: Write>(writer: &mut W, text: &str) -> Result<(), DecisionError> {
    writeln!(writer, "{text}")
        .map_err(|e| DecisionError::Invalid(format!("Could not write output: {e}")))
}

fn parse_yes_no(field: &str, raw: &str) -> Result<bool, DecisionError> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "y" | "yes" | "true" | "1" => Ok(true),
        "n" | "no" | "false" | "0" => Ok(false),
        _ => Err(DecisionError::Invalid(format!(
            "Invalid answer for {field}: '{raw}'. Expected y or n."
        ))),
    }
}
