# deKide MCP Server

`dekide mcp` runs a stdio JSON-RPC 2.0 MCP server with no extra runtime dependencies. Clients connect over standard input and standard output, and deKide emits one JSON-RPC response per line.

## Exposed Tools

| Tool | Purpose |
| --- | --- |
| `dekide_decide` | Evaluate typed questions (`noul`, `choice`, `score`, `box`) against text, JSON, or content blocks. |
| `dekide_policy` | Evaluate text, JSON, or a local PNG/JPEG image against a policy bundle with the Free-Tier privacy guard. |
| `dekide_route` | Route a prompt with `route-skill` and `companion_choice` scope and confidence gating. |
| `dekide_eval` | Score a policy against a JSONL dataset file or inline cases, with optional perturbation flip-rate testing. |
| `dekide_providers` | List registered providers, supported primitives, modalities, privacy notes, and key status (never key values). |

## Prerequisites

Install `dekide` so it is on your `PATH`, or use the full path to the binary.

```sh
cargo install --locked --path .
dekide setup
dekide doctor
```

Configure API keys and persistent defaults with `dekide setup`, `dekide key set <provider>`, or `dekide config set <key> <value>`, or export `GEMINI_API_KEY` / `TYPESAFE_API_KEY` in your environment. Do not commit API keys into repository MCP config files.

`dekide mcp` reloads `<key_dir>/config.json` and `<key_dir>/<provider>.key` on every tool call. Changes made with `dekide setup`, `dekide config set`, or `dekide key set` take effect right away without restarting your MCP client.

## Client Configurations

### T3 Code

Register `dekide` as a stdio MCP server in T3 Code (via MCP server settings or `t3_mcp_server_update`):

```json
{
  "name": "dekide",
  "transport": "stdio",
  "command": "dekide",
  "args": ["mcp"]
}
```

### Claude Code

Add with the CLI:

```sh
claude mcp add --transport stdio dekide -- dekide mcp
```

Or add to `.mcp.json` in your project root:

```json
{
  "mcpServers": {
    "dekide": {
      "command": "dekide",
      "args": ["mcp"]
    }
  }
}
```

### Codex

Add a server entry to `~/.codex/config.toml`:

```toml
[mcp_servers.dekide]
command = "dekide"
args = ["mcp"]
```

### Antigravity

Add an entry to `mcp_config.json`:

```json
{
  "mcpServers": {
    "dekide": {
      "command": "dekide",
      "args": ["mcp"]
    }
  }
}
```

## Privacy and Secret Safety

- `dekide_policy` runs the fail-closed Gemini Free-Tier privacy guard by default. Set `allow_private: true`, run `dekide config set paid-tier true` (or set `DEKIDE_PAID_TIER=1`), or select a non-free-tier provider when evaluating private repositories.
- `dekide_providers` reports `configured` and `keySource` only. It never returns API key values.
- All MCP tool outputs and JSON-RPC error messages scrub configured API keys and common token patterns before writing to stdout.
