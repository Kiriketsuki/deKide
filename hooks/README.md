# Opt-in deKide hooks

These examples target the deKide build that provides `dekide hook <name> --mode shadow`. Confirm that command is supported and that `dekide` is on the harness's PATH before opting in.

- **Claude Code** runs routing and skill suggestions on `UserPromptSubmit`. The diff gate runs before Bash `git diff` calls. Merge the entries from [claude-settings.example.json](claude-settings.example.json) into the `hooks` object in your project-local `.claude/settings.local.json`. [Claude Code hooks reference](https://code.claude.com/docs/en/hooks)
- **Antigravity** runs routing and skill suggestions on `PreInvocation`. Merge the `dekide` group from [agy-hooks.example.json](agy-hooks.example.json) into the workspace's `.agents/hooks.json`. [Antigravity hooks reference](https://antigravity.google/docs/hooks/)

Start in shadow mode to record secret-scrubbed decisions in a local JSONL log without injecting suggestions or blocking tool calls. Each example gives the hook process four seconds, leaving room for deKide's shorter decision deadline. Remove the entries you added to disable the hooks.

For Gemini Free Tier, deKide checks the working repository before sending hook input. It skips the provider call if the repository is private or its public status cannot be established. The harness continues normally after a privacy skip, timeout, or provider error. A dedicated paid provider is an option for permitted private workloads.

## Replay inputs

The [stdin fixtures](../tests/fixtures/hooks/) use native harness fields with synthetic working directories and session IDs. The casual prompt exercises abstention, the credential prompt uses two fake tokens to exercise log scrubbing, and the private and work paths exercise the Free Tier guard.

Claude Code's `PreToolUse` event contains the command and working directory. For diff replay, seed the target file in a disposable Git worktree using the context and removed lines in the matching `.patch` file. Commit the seed, stage the change with `git apply --index`, and set the replay payload's `cwd` to that worktree. The low-risk patch corrects a spelling error. The high-risk patch grants CI write access.
