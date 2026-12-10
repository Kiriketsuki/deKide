import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';

const root = new URL('../../', import.meta.url);
const read = (path) => readFileSync(new URL(path, root), 'utf8');
const readJson = (path) => JSON.parse(read(path));
const hookDir = 'tests/fixtures/hooks/';
const datasetDir = 'evals/datasets/';
const verdicts = new Set(['accept', 'reject', 'abstain']);

test('hook stdin fixtures preserve the harness event shapes', () => {
  for (const name of ['route', 'casual', 'skill-suggest', 'with-secret']) {
    const payload = readJson(`${hookDir}claude-user-prompt-${name}.json`);
    assert.equal(payload.hook_event_name, 'UserPromptSubmit');
    assert.equal(typeof payload.session_id, 'string');
    assert.equal(typeof payload.transcript_path, 'string');
    assert.equal(typeof payload.permission_mode, 'string');
    assert.ok(payload.prompt.length > 0);
  }

  for (const risk of ['low', 'high']) {
    const stem = `${hookDir}claude-pretool-diff-${risk}-risk`;
    const payload = readJson(`${stem}.json`);
    assert.equal(payload.hook_event_name, 'PreToolUse');
    assert.equal(payload.tool_name, 'Bash');
    assert.equal(typeof payload.tool_use_id, 'string');
    assert.match(payload.tool_input.command, /^git diff --cached -- /);
    const patch = read(`${stem}.patch`).replaceAll('\r\n', '\n');
    assert.match(patch, /^diff --git /);
    const path = payload.tool_input.command.split(' -- ').at(-1);
    assert.ok(patch.includes(`+++ b/${path}\n`));
  }

  const agy = readJson(`${hookDir}agy-pre-prompt-route.json`);
  assert.equal(agy.hookEventName, 'PreInvocation');
  assert.equal(agy.workspacePaths[0], agy.cwd);
  assert.ok(agy.lastUserInput.length > 0);
  assert.equal(typeof agy.invocationNum, 'number');
  assert.equal(typeof agy.initialNumSteps, 'number');
  for (const name of ['private', 'work']) {
    const payload = readJson(`${hookDir}privacy-${name}-path.json`);
    assert.equal(payload.hook_event_name, 'UserPromptSubmit');
    assert.match(payload.cwd, /^C:\/dev\/(private-corp|work)\//);
  }
});

test('example settings wire the intended commands to native events', () => {
  const claude = readJson('hooks/claude-settings.example.json').hooks;
  const agy = readJson('hooks/agy-hooks.example.json').dekide;
  const promptCommands = ['dekide hook agent-route --mode shadow',
    'dekide hook skill-suggest --mode shadow'];
  const gateCommands = ['dekide hook diff-risk-gate --mode shadow'];
  for (const [handlers, commands] of [
    [claude.UserPromptSubmit[0].hooks, promptCommands],
    [claude.PreToolUse[0].hooks, gateCommands],
    [agy.PreInvocation, promptCommands],
  ]) {
    assert.deepEqual(handlers.map(({ command }) => command), commands);
    for (const handler of handlers) {
      assert.equal(handler.type, 'command');
      assert.ok(handler.timeout >= 3 && handler.timeout <= 5);
    }
  }
});

test('datasets have parseable records, balanced labels, and usable visual paths', () => {
  const ids = new Set();
  const images = new Set();
  for (const [policy, minimum] of [
    ['spec-compliance', 10],
    ['workflow-gate', 10],
    ['visual-oracle', 6],
  ]) {
    const records = read(`${datasetDir}${policy}.jsonl`)
      .trimEnd()
      .split(/\r?\n/)
      .map((line) => JSON.parse(line));
    assert.ok(records.length >= minimum, `${policy} requires at least ${minimum} cases`);
    const labels = new Map();
    for (const record of records) {
      assert.match(record.id, /^[a-z0-9-]+$/);
      assert.ok(!ids.has(record.id), `Duplicate id ${record.id}`);
      ids.add(record.id);
      assert.equal(record.policy, policy);
      assert.ok(verdicts.has(record.expected_verdict), record.id);
      assert.ok(record.notes.trim(), record.id);
      assert.ok(typeof record.label === 'boolean' || typeof record.label === 'string', record.id);
      labels.set(record.label, (labels.get(record.label) ?? 0) + 1);
      if (policy === 'visual-oracle') {
        assert.match(record.image_path, /^evals\/fixtures\/visual\/[a-z0-9-]+\.png$/);
        assert.ok(!images.has(record.image_path), record.id);
        images.add(record.image_path);
        const png = readFileSync(new URL(record.image_path, root));
        assert.equal(png.subarray(0, 8).toString('hex'), '89504e470d0a1a0a');
        assert.equal(png.subarray(12, 16).toString('ascii'), 'IHDR');
        assert.ok(png.readUInt32BE(16) >= 640 && png.readUInt32BE(20) >= 360, record.id);
      } else {
        assert.ok(typeof record.input === 'string' || (record.input && typeof record.input === 'object'));
      }
    }
    assert.ok(labels.get(true) >= minimum / 2 && labels.get(false) >= minimum / 2, policy);
  }
  const visualDir = 'evals/fixtures/visual/';
  const filenames = readdirSync(new URL(visualDir, root)).filter((name) => name.endsWith('.png'));
  assert.deepEqual([...images].sort(), filenames.map((name) => visualDir + name).sort());
});
