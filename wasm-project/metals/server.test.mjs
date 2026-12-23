import assert from 'node:assert/strict';
import {once} from 'node:events';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';
import {assetFunctions} from '../shared/engine.mjs';
import {metalsApp} from './server.mjs';

const material = {
  baseColor: [0.48, 0.53, 0.58], scratchColor: [0.25, 0.28, 0.31],
  scratchScale: 30, scratchWidth: 0.06, specularStrength: 0.75, shininess: 32, normalStrength: 0.001,
};

test('only valid material POSTs replace the file and GET returns exact bytes', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'metals-server-'));
  const server = metalsApp(dir).listen(0, '127.0.0.1');
  t.after(async () => {
    server.close();
    await rm(dir, {recursive: true, force: true});
  });
  await once(server, 'listening');
  const base = 'http://127.0.0.1:' + server.address().port;
  const url = base + '/material.json';
  const post = (body, type = 'application/json', path = url) =>
    fetch(path, {method: 'POST', headers: {'Content-Type': type}, body});
  assert.equal((await fetch(url)).status, 204);
  const text = JSON.stringify(material, null, 2) + '\n';
  assert.equal((await post(text)).status, 204);
  assert.equal((await post('{')).status, 400);
  assert.equal((await post('{}')).status, 422);
  assert.equal((await post(JSON.stringify({...material, scratchScale: 99}))).status, 422);
  assert.equal((await post(text, 'text/plain')).status, 415);
  assert.equal((await post(' '.repeat(16385))).status, 413);
  assert.equal((await post(text, 'application/json', base + '/other.json')).status, 404);
  const response = await fetch(url);
  assert.equal(response.headers.get('cache-control'), 'no-store');
  assert.equal(await response.text(), text);
  const next = JSON.stringify({...material, shininess: 64});
  assert.equal((await post(next)).status, 204);
  assert.equal(await readFile(join(dir, 'material.json'), 'utf8'), next);
});

test('asset host snapshots bytes, respects page directory and returns boolean slots', async t => {
  const heap = new Uint8Array(512);
  const view = (Type, ptr, len) => new Type(heap.buffer, Number(ptr), len);
  const host = assetFunctions({base: 'http://localhost/demo/'}, view, Number);
  function send(path, json = '{}') {
    const name = Buffer.from(path);
    const body = Buffer.from(json);
    heap.set(name);
    heap.set(body, 256);
    return host.jai_asset_post_json([0n, BigInt(name.length), 256n, BigInt(body.length)]);
  }
  const fetch = t.mock.method(globalThis, 'fetch', async () => ({ok: true}));
  for (const path of ['../x', '%2e%2e/x', '/x', '//example.com/x', 'a\\b', 'https://example.com/x']) {
    assert.equal(await send(path), 0);
  }
  assert.equal(fetch.mock.callCount(), 0);
  const body = '{"test":"café"}';
  const pending = send('material.json', body);
  heap.fill(0);
  assert.equal(await pending, 1);
  const [url, init] = fetch.mock.calls[0].arguments;
  assert.equal(url.href, 'http://localhost/demo/material.json');
  assert.equal(init.method, 'POST');
  assert.deepEqual(init.headers, {'Content-Type': 'application/json'});
  assert.equal(init.mode, 'same-origin');
  assert.equal(init.credentials, 'same-origin');
  assert.equal(Buffer.from(init.body).toString(), body);
  fetch.mock.mockImplementationOnce(async () => ({ok: false}));
  assert.equal(await send('material.json'), 0);
  fetch.mock.mockImplementationOnce(async () => { throw new Error('offline'); });
  assert.equal(await send('material.json'), 0);
});
