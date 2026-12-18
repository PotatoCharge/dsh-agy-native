import assert from 'node:assert/strict';
import { randomUUID } from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { AgyAcpAdapter, resolveAgyAcpConfig, resolveAgyBinary } from '../dist/core.js';

// Opt-in: three real prompts on ONE login. Only the status label is simulated.
// No credential files, logout/login operations or changes to the installed CLI.
test('live: single Google OAuth login, real ACP with A → alias B → A', {
  skip: process.env.DSH_AGY_ACCOUNT_LIVE !== '1' || process.platform === 'win32',
  timeout: 180_000,
}, async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-account-live-'));
  const cli = resolveAgyBinary();
  const launcher = path.join(dir, 'agy');
  const alias = path.join(dir, 'alias');
  const quoted = `'${cli.replaceAll("'", "'\\''")}'`;
  fs.writeFileSync(launcher, `#!/bin/sh
set -eu
if [ "$1" = login ] && [ "$2" = --status ] && [ -f alias ]; then
  ${quoted} login --status >/dev/null 2>&1
  echo 'Signed in as alias@example.test (Google OAuth).'
  exit 0
fi
if [ "$1" = acp ] && [ "$2" = --stdio ]; then echo $$ >> pids; fi
exec ${quoted} "$@"
`, { mode: 0o700 });
  const cfg = resolveAgyAcpConfig({
    agyPath: launcher, workingDirectory: dir, cacheDir: dir, followCliAccount: true, requestTimeoutMs: 40_000,
  });
  const adapter = new AgyAcpAdapter({ getConfig: () => cfg });
  t.after(async () => {
    await adapter.dispose();
    fs.rmSync(dir, { recursive: true, force: true });
  });
  const provider = 'agy-acp';
  const model = process.env.DSH_AGY_TEST_MODEL || 'gemini-4-neon';
  const keys = [], sessions = new Set();
  for (const marker of ['FIRST', 'SECOND', 'THIRD']) {
    if (marker === 'SECOND') fs.writeFileSync(alias, 'B');
    if (marker === 'THIRD') fs.unlinkSync(alias);
    const models = await adapter.listModels(provider);
    assert.ok(models.some(m => m.id === model), `Expected ${model} on ${marker}`);
    const chunks = [];
    for await (const c of adapter.stream({
      provider, model, sessionId: randomUUID(), reasoningEffort: 'medium', tools: [],
      messages: [{ id: randomUUID(), role: 'user', source: { kind: 'user' },
        content: [{ type: 'text', text: `Reply only ${marker}_OK. No tools.` }] }],
    })) chunks.push(c);
    const text = chunks.filter(c => c.type === 'block-end' && c.block.type === 'text').map(c => c.block.text).join('');
    assert.equal(text.trim(), `${marker}_OK`);
    const meta = chunks.find(c => c.type === 'finish').replayState.response;
    assert.ok(meta.accountKey && meta.acpSessionId);
    sessions.add(meta.acpSessionId);
    keys.push(meta.accountKey);
    t.diagnostic(`${marker}: ${models.length} models, ${marker}_OK`);
  }
  assert.ok(keys[0] !== keys[1] && keys[0] === keys[2]);
  assert.equal(sessions.size, 3);
  assert.equal(new Set(fs.readFileSync(path.join(dir, 'pids'), 'utf8').trim().split('\n')).size, 3);
});
