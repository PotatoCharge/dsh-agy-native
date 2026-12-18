import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inspect } from 'node:util';
import { Context } from '@deepseek-ai/cordis';
import LlmRuntime from '@deepseek-ai/dsh-llm';
import plugin from '../dist/index.js';

import { AgyAcpAdapter, resolveAgyAcpConfig } from '../dist/core.js';

const agyPath = fileURLToPath(new URL('./fixtures/fake-agy.mjs', import.meta.url));
const provider = 'agy-acp';
const model = 'gemini-4-carbon'; // Shared, so an unavailable model cannot mask an account mismatch.
const email = /@example\.test/i;
const user = id => ({ id, role: 'user', content: [{ type: 'text', text: id }] });

function fixture(t, followCliAccount = true) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'agy-account-'));
  const previous = process.env.AGY_STATE_DIR;
  process.env.AGY_STATE_DIR = tmp;
  const cfg = resolveAgyAcpConfig({ followCliAccount, agyPath, workingDirectory: tmp, cacheDir: tmp });
  const errors = [];
  const createAdapter = () => new AgyAcpAdapter({ getConfig: () => cfg, onCatalogError: error => errors.push(error) });
  let adapter = createAdapter();
  async function restart() {
    await adapter.dispose();
    adapter = createAdapter();
  }
  t.after(async () => {
    await adapter.dispose();
    if (previous === undefined) delete process.env.AGY_STATE_DIR;
    else process.env.AGY_STATE_DIR = previous;
    fs.rmSync(tmp, { recursive: true, force: true });
  });

  function login(identity, tier = 'Ultra', delay = 0) {
    fs.writeFileSync(path.join(tmp, 'fake-account.json'), JSON.stringify({
      identity, delay,
      tier: { id: `${tier}-tier`, name: `Google AI ${tier}` },
      models: [{ modelId: model, name: 'Carbon' }, { modelId: `only-${identity}`, name: `For ${identity}` }],
    }));
  }
  function calls(method) {
    return fs.readFileSync(path.join(tmp, 'account-trace.jsonl'), 'utf8').trim().split('\n')
      .map(line => JSON.parse(line)).filter(call => call.method === method);
  }
  async function turn(sessionId, messages) {
    const chunks = [];
    for await (const chunk of adapter.stream({ provider, model, sessionId, messages })) chunks.push(chunk);
    const finish = chunks.find(chunk => chunk.type === 'finish');
    assert.equal(finish?.reason.kind, 'stop');
    assert.doesNotMatch(JSON.stringify(finish.replayState), email);
    return {
      id: `reply-${messages.at(-1).id}`, role: 'assistant',
      content: chunks.filter(chunk => chunk.type === 'block-end').map(chunk => chunk.block),
      source: { provider, model, replayState: finish.replayState },
    };
  }
  login('alpha');
  return { adapter, login, calls, turn, errors, restart, cfg };
}

function safeError(err) {
  if (err instanceof assert.AssertionError) throw err;
  assert.doesNotMatch(inspect(err), email);
  return true;
}

test('Cordis exposes stable local account labels without a prompt, including same-tier switches', async t => {
  const { cfg, login, calls } = fixture(t);
  const ctx = new Context();
  try {
    await ctx.plugin(LlmRuntime).inertia;
    await ctx.plugin(plugin, { agyPath, workingDirectory: cfg.workingDirectory, followCliAccount: true }).inertia;
    for (const [identity, number] of [['alpha', 1], ['beta', 2], ['alpha', 1]]) {
      login(identity);
      assert.ok((await ctx.llm.listModels(provider)).some(m => m.id === `only-${identity}`));
      const label = `Antigravity (Google AI Ultra) · CLI #${number}`;
      assert.equal(ctx.llm.listProviders()[0].name, label);
      assert.equal(ctx.llm.listConfigurableProviders()[0].displayName, label);
    }
    assert.equal(calls('session/prompt').length, 0);
  } finally {
    await ctx.fiber.dispose();
  }
});

test('disabled account following never invokes login --status', async t => {
  const { adapter, calls, turn } = fixture(t, false);
  await adapter.listModels(provider);
  await adapter.resolveModel(provider, model);
  await turn('one', [user('hello')]);
  assert.deepEqual(calls('login --status'), []);
});

test('same-tier A → B → A refreshes models and ACP processes but unchanged A stays warm', async t => {
  const { adapter, login, calls, turn } = fixture(t);
  const ids = async () => (await adapter.listModels(provider)).map(m => m.id);
  assert.deepEqual(await ids(), [model, 'only-alpha']);
  const start = user('start');
  const first = await turn('one', [start]);
  assert.deepEqual(await ids(), [model, 'only-alpha']);
  await turn('one', [start, first, user('continue')]);
  login('beta');
  assert.deepEqual(await ids(), [model, 'only-beta']);
  await turn('two', [user('on-beta')]);
  login('alpha');
  assert.deepEqual(await ids(), [model, 'only-alpha']);
  await turn('three', [user('back-on-alpha')]);

  const probes = calls('login --status').map(call => call.identity);
  assert.deepEqual(probes.filter((id, i) => id !== probes[i - 1]), ['alpha', 'beta', 'alpha']);
  const prompts = calls('session/prompt');
  assert.deepEqual(prompts.map(p => p.identity), ['alpha', 'alpha', 'beta', 'alpha']);
  assert.equal(prompts[0].pid, prompts[1].pid);
  assert.equal(prompts[0].sessionId, prompts[1].sessionId);
  assert.equal(new Set(prompts.map(p => p.pid)).size, 3);
});

test('resolveModel notices a changed login and tier even with a populated catalog', async t => {
  const { adapter, login } = fixture(t);
  await adapter.listModels(provider);
  assert.match(adapter.providerInfo(provider).name, /Ultra/);
  login('beta', 'Pro');
  const resolved = await adapter.resolveModel(provider, 'only-beta');
  assert.equal(resolved.name, 'For beta');
  assert.match(adapter.providerInfo(provider).name, /Pro/);
});

test('a direct stream refuses account A replay on B before session/load or session/prompt', async t => {
  const { restart, login, calls, turn } = fixture(t);
  const start = user('private-on-A');
  const reply = await turn('one', [start]);
  const history = JSON.parse(JSON.stringify([start, reply, user('continue')]));
  const loads = calls('session/load');
  login('beta');
  const mismatch = err => {
    assert.match(err.message, /different .*account/i);
    return safeError(err);
  };
  await assert.rejects(turn('one', history), mismatch);
  assert.deepEqual(calls('session/prompt').map(p => p.identity), ['alpha']);
  await turn('two', [user('fresh-on-B')]);
  // The serialized replay must still protect A once B is established and the warm slots are gone.
  await restart();
  await assert.rejects(turn('one', history), mismatch);
  assert.deepEqual(calls('session/load'), loads);
  assert.deepEqual(calls('session/prompt').map(p => p.identity), ['alpha', 'beta']);
});

test('cancellation without finish metadata cannot leak an interrupted reply', async t => {
  const { turn, login, calls } = fixture(t);
  login('beta');
  const partial = { id: 'a1', role: 'assistant', source: { provider, model },
    content: [{ type: 'text', text: 'interrupted first reply' }] };
  await assert.rejects(turn('old', [user('private'), partial, user('continue')]), /unverified/);
  assert.equal(calls('session/prompt').length, 0);
});

test('credential failure requires a fresh worker, without automatic replay', async t => {
  const { turn, calls } = fixture(t);
  await assert.rejects(turn('bad', [user('EXPIRED_LOGIN')]), /UNAUTHENTICATED/);
  await turn('good', [user('next')]);
  const prompts = calls('session/prompt');
  assert.equal(prompts.length, 2);
  assert.notEqual(prompts[0].pid, prompts[1].pid);
});

test('no hidden empty-output retry in follow mode', async t => {
  const { adapter, calls } = fixture(t);
  for await (const _ of adapter.stream({ provider, model, messages: [user('ALWAYS_WHITESPACE_FINAL')] })) {}
  assert.equal(calls('session/prompt').length, 1);
});

test('a request arriving during a slow status check does not inherit that login', async t => {
  const { adapter, login, calls } = fixture(t);
  await adapter.listModels(provider);
  login('alpha', 'Ultra', 200);
  const slow = adapter.listModels(provider);
  for (let i = 0; calls('login --status').length < 2; i++) {
    assert.ok(i < 500, 'second status probe did not start');
    await new Promise(r => setTimeout(r, 10));
  }
  login('beta');
  const second = adapter.listModels(provider);
  await slow;
  assert.ok((await second).some(m => m.id === 'only-beta'));
});

test('revalidates a queued turn after a switch before sending to the old worker', async t => {
  const { adapter, calls, login, turn } = fixture(t);
  const active = adapter.stream({ provider, model, sessionId: 'same', messages: [user('one')] });
  await active.next();
  const queued = turn('same', [user('two')]);
  for (let i = 0; calls('login --status').length < 2; i++) {
    assert.ok(i < 500, 'second status probe did not start');
    await new Promise(r => setTimeout(r, 10));
  }
  login('beta');
  await active.return();
  await assert.rejects(queued, /login changed|no longer verified/);
  assert.equal(calls('session/prompt').length, 1);
  await turn('fresh', [user('new')]);
  assert.equal(calls('session/prompt').at(-1).identity, 'beta');
});

for (const failure of ['logout', 'network']) {
  test(`${failure} blocks stale sends and catalog fallback; the next valid login recovers`, async t => {
    const { adapter, login, calls, turn, errors } = fixture(t);
    const start = user('first');
    const reply = await turn('one', [start]);
    login(failure);
    await assert.rejects(turn('one', [start, reply, user('blocked')]), safeError);
    assert.equal(calls('login --status').at(-1)?.identity, failure);
    assert.equal(calls('session/prompt').length, 1);
    assert.deepEqual(await adapter.listModels(provider), []);
    assert.ok(errors.at(-1));
    assert.doesNotMatch(JSON.stringify(errors), email);

    const recovered = failure === 'network' ? 'alpha' : 'beta';
    login(recovered);
    assert.deepEqual((await adapter.listModels(provider)).map(m => m.id), [model, `only-${recovered}`]);
    assert.equal(errors.at(-1), undefined);
    if (recovered === 'alpha') await turn('one', [start, reply, user('retry')]);
    else await turn('two', [user('recovered')]);
    const prompts = calls('session/prompt');
    assert.deepEqual(prompts.map(p => p.identity), ['alpha', recovered]);
    if (recovered === 'beta') assert.notEqual(prompts[0].pid, prompts[1].pid);
  });
}
