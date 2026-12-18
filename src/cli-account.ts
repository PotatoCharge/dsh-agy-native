import { execFile } from 'node:child_process';
import { createHash } from 'node:crypto';
import { promisify } from 'node:util';
import { createSanitizedAgyEnv, resolveAgyBinary } from './binary.js';
import type { ResolvedAgyAcpConfig } from './types.js';

const run = promisify(execFile);

/** Only the CLI handles credentials. Never forward its raw status output to DSH. */
export async function probeCliAccount(cfg: ResolvedAgyAcpConfig): Promise<string> {
  const path = resolveAgyBinary(cfg.agyPath);
  let output: string;
  try {
    const { stdout, stderr } = await run(path, ['login', '--status'], {
      env: createSanitizedAgyEnv(), cwd: cfg.workingDirectory,
      timeout: Math.min(cfg.startupTimeoutMs, 10_000), maxBuffer: 64 * 1024,
      windowsHide: true,
    });
    output = `${stdout}\n${stderr}`;
  } catch (err) {
    const e = err as { stdout?: string; stderr?: string };
    if (/\bnot signed in\b/i.test(`${e.stdout}\n${e.stderr}`)) {
      throw new Error('Antigravity CLI is not signed in. Run agy login, then retry.');
    }
    throw new Error('Cannot verify Antigravity CLI account. Check network/proxy and agy login --status, then retry.');
  }
  const matches = [...output.matchAll(/^\s*Signed in as ([^\s@]+@[^\s@]+) \(Google OAuth\)\.?\s*$/gim)];
  if (matches.length !== 1) {
    throw new Error('Unrecognized agy login --status output. Account following requires Google OAuth (tested with agy 1.6.0).');
  }
  return createHash('sha256').update('agy-account-v1\0').update(matches[0]![1]!.toLowerCase()).digest('hex');
}
