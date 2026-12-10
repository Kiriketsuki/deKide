#!/usr/bin/env node
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { decide } from '../src/client.mjs';
import { loadConfig, resolveApiKey } from '../src/config.mjs';
import { listProviders } from '../src/providers/index.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const PRESETS_DIR = path.resolve(HERE, '..', 'presets');

function usage() {
  console.log(`kidecide — CLI for calibrated decision models (Gemini Decision 1, TypeSafe Jev, custom providers)

Usage:
  kidecide decide --spec <spec.json> [--input <text|@file>] [--provider <auto|gemini|typesafe>] [--model <id>] [--long-context] [--raw]
  kidecide preset <name> [--input <text|@file>] [--provider <auto|gemini|typesafe>] [--model <id>] [--raw]
  kidecide providers
  kidecide presets
  kidecide doctor [--live] [--provider <auto|gemini|typesafe>]

Notes:
  - Omit --input to pipe input from stdin.
  - Keys come from GEMINI_API_KEY / GOOGLE_API_KEY, TYPESAFE_API_KEY, or ~/.config/kidecide/<provider>.key.
  - Never commit API keys.`);
}

function parseFlags(argv) {
  const flags = {};
  const positional = [];
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const key = arg.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) {
        flags[key] = true;
      } else {
        flags[key] = next;
        i++;
      }
    } else {
      positional.push(arg);
    }
  }
  return { flags, positional };
}

async function readStdin() {
  if (process.stdin.isTTY) return '';
  const chunks = [];
  for await (const chunk of process.stdin) {
    chunks.push(chunk);
  }
  return Buffer.concat(chunks).toString('utf8');
}

async function readInput(flagValue) {
  if (flagValue !== undefined && flagValue !== true) {
    if (String(flagValue).startsWith('@')) {
      return fs.readFileSync(String(flagValue).slice(1), 'utf8');
    }
    return String(flagValue);
  }
  return (await readStdin()).trim();
}

function listPresetNames() {
  if (!fs.existsSync(PRESETS_DIR)) return [];
  return fs
    .readdirSync(PRESETS_DIR)
    .filter((f) => f.endsWith('.json'))
    .map((f) => f.replace(/\.json$/, ''))
    .sort();
}

async function cmdProviders() {
  const cfg = loadConfig();
  const rows = listProviders().map((p) => {
    const { key, source } = resolveApiKey(p, { keyDir: cfg.keyDir });
    return {
      name: p.name,
      displayName: p.displayName,
      defaultModel: p.defaultModel,
      primitives: p.primitives,
      modalities: p.modalities,
      hasFreeTier: p.hasFreeTier,
      envVars: p.envVars,
      configured: Boolean(key),
      keySource: source || 'missing',
    };
  });
  console.log(JSON.stringify({ defaultProvider: cfg.provider, providers: rows }, null, 2));
}

async function cmdPresets() {
  const names = listPresetNames();
  const items = names.map((name) => {
    const data = JSON.parse(fs.readFileSync(path.join(PRESETS_DIR, `${name}.json`), 'utf8'));
    return {
      name,
      description: data.description || '',
      questions: Object.keys(data.questions || {}),
    };
  });
  console.log(JSON.stringify({ presets: items }, null, 2));
}

async function cmdDoctor(flags) {
  const cfg = loadConfig();
  const providers = listProviders().map((p) => {
    const { key, source } = resolveApiKey(p, { keyDir: cfg.keyDir });
    return {
      provider: p.name,
      configured: Boolean(key),
      keySource: source || 'missing',
      hasFreeTier: p.hasFreeTier,
      privacyNote: p.freeTierPrivacyWarning,
    };
  });
  const report = {
    node: process.version,
    defaultProvider: cfg.provider,
    keyDir: cfg.keyDir,
    providers,
  };
  if (flags.live) {
    const res = await decide({
      provider: flags.provider || cfg.provider,
      input: 'Doctor check: the login button crashes with HTTP 500 on Safari.',
      questions: {
        is_bug: {
          type: 'noul',
          instructions: 'Does this message report a software bug?',
        },
      },
    });
    report.liveCheck = {
      ok: true,
      provider: res.provider,
      model: res.model,
      latencyMs: res.latencyMs,
      answer: res.answers.is_bug,
      usage: res.usage,
    };
  }
  console.log(JSON.stringify(report, null, 2));
}

async function cmdDecide(specPath, flags) {
  if (!specPath) {
    throw new Error('Missing --spec <file.json>.');
  }
  const spec = JSON.parse(fs.readFileSync(specPath, 'utf8'));
  const input = (await readInput(flags.input)) || spec.input || spec.state;
  if (!input) {
    throw new Error('Missing input. Pass --input <text|@file>, pipe stdin, or include input in the spec.');
  }
  const res = await decide({
    provider: flags.provider || spec.provider,
    model: flags.model || spec.model,
    longContext: Boolean(flags['long-context'] || spec.longContext),
    input,
    questions: spec.questions,
  });
  if (flags.raw) {
    console.log(JSON.stringify(res, null, 2));
  } else {
    const { raw, ...clean } = res;
    console.log(JSON.stringify(clean, null, 2));
  }
}

async function main() {
  const [cmd, ...rest] = process.argv.slice(2);
  if (!cmd || cmd === '--help' || cmd === '-h' || cmd === 'help') {
    usage();
    return;
  }
  const { flags, positional } = parseFlags(rest);
  if (cmd === 'providers') return cmdProviders();
  if (cmd === 'presets') return cmdPresets();
  if (cmd === 'doctor') return cmdDoctor(flags);
  if (cmd === 'decide') return cmdDecide(flags.spec || positional[0], flags);
  if (cmd === 'preset') {
    const name = positional[0];
    if (!name) throw new Error(`Missing preset name. Available: ${listPresetNames().join(', ')}`);
    const specPath = path.join(PRESETS_DIR, `${name}.json`);
    if (!fs.existsSync(specPath)) {
      throw new Error(`Unknown preset "${name}". Available: ${listPresetNames().join(', ')}`);
    }
    return cmdDecide(specPath, flags);
  }
  throw new Error(`Unknown command "${cmd}". Run "kidecide --help" for usage.`);
}

main().catch((err) => {
  console.error(err?.message || String(err));
  process.exitCode = 1;
});
