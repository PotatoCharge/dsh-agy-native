import assert from 'node:assert/strict';
import test from 'node:test';
import { isAllowedNativeMediaRead } from '../dist/acp-client.js';
import {
  buildIncrementalPromptParts,
  formatHarnessGuidelines,
  isNativeAudioAgyModel,
  transformHushAudioText,
} from '../dist/session-sync.js';

test('isAllowedNativeMediaRead strictly allows only read_file on audio/video extensions', () => {
  assert.equal(isAllowedNativeMediaRead('read_file', { Path: '/Users/me/.hush-input/clips/clip_123_abc123.wav' }), true);
  assert.equal(isAllowedNativeMediaRead('read_file', { path: '/tmp/demo.mp4' }), true);
  assert.equal(isAllowedNativeMediaRead('read_file', { file_path: '/tmp/voice.m4a' }), true);
  // Must REJECT non-media files and other tools
  assert.equal(isAllowedNativeMediaRead('read_file', { Path: '/Users/me/.env' }), false);
  assert.equal(isAllowedNativeMediaRead('read_file', { Path: '/Users/me/src/index.ts' }), false);
  assert.equal(isAllowedNativeMediaRead('write_file', { Path: '/tmp/a.wav' }), false);
  assert.equal(isAllowedNativeMediaRead('run_command', { CommandLine: 'ls' }), false);
});

test('isNativeAudioAgyModel and transformHushAudioText route Gemini to native read_file and strip tags on Claude', async () => {
  assert.equal(isNativeAudioAgyModel('gemini-4-neon'), true);
  assert.equal(isNativeAudioAgyModel('gemini-4-carbon'), true);
  assert.equal(isNativeAudioAgyModel('claude-opus-5-5'), false);

  const sample =
    '[hush-voice dur=2.4s wave=1234 clip=clip_1765632000000_abcdef.wav]\n狗泰克斯\n<hush-audio path="/tmp/clip_1765632000000_abcdef.wav" />\n<hush-note>note</hush-note>';

  const forGemini = transformHushAudioText(sample, true);
  assert.match(forGemini, /call built-in read_file on "\/tmp\/clip_1765632000000_abcdef\.wav"/);

  const forClaude = transformHushAudioText(sample, false);
  assert.equal(forClaude.includes('<hush-audio'), false);
  assert.ok(forClaude.includes('狗泰克斯'));

  const partsGemini = await buildIncrementalPromptParts({
    tailMessages: [{ role: 'user', content: [{ type: 'text', text: sample }] }],
    nativeAudioModel: true,
  });
  assert.match(partsGemini[0].text, /read_file/);

  const guidelines = formatHarnessGuidelines('Sys', ['read', 'bash']);
  assert.match(guidelines, /Exception for native audio\/video media/);
});
