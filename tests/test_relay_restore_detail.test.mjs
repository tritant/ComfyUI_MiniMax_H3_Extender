import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';

const sourceRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

test('restart sends both Relay enabled and Detail to backend for matching', () => {
  const js = fs.readFileSync(path.join(sourceRoot, 'web/live_preview.js'), 'utf8');
  const py = fs.readFileSync(path.join(sourceRoot, 'motion_context_disk.py'), 'utf8');
  assert.ok(js.includes('params.set("relay_enabled", relayEnabled ? "true" : "false")'));
  assert.ok(js.includes('params.set("relay_detail", String(Number(getWidget(node, "relayvsr_detail")?.value ?? 50)))'));
  assert.ok(py.includes('request.query.get("relay_detail", "50")'));
  assert.ok(py.includes('expected_detail=relay_detail'));
});
