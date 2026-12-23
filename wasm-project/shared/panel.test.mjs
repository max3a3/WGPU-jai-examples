// Run after both builds. Exercise the real Metals server with isolated storage.
import assert from 'node:assert/strict';
import {mkdtemp, readFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {once} from 'node:events';
import {metalsApp} from '../metals/server.mjs';
import {fileURLToPath} from 'node:url';
import {chromium} from 'playwright-core';

const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN,
  args: ['--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
    '--use-vulkan=swiftshader', '--disable-vulkan-surface'],
});

const storage = await mkdtemp(join(tmpdir(), 'metals-panel-'));
const server = metalsApp(storage).listen(0, '127.0.0.1');
try {
  await once(server, 'listening');
  const origin = 'http://127.0.0.1:' + server.address().port;
  const page = await browser.newPage({viewport: {width: 850, height: 520}});
  const errors = [];
  let posts = 0;
  page.on('request', req => {
    assert.doesNotMatch(req.url(), /microui|\.ttf$/i);
    if (req.method() === 'POST') posts++;
  });
  page.on('pageerror', e => errors.push(e.message));
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()); });
  await page.route('http://localhost/**', route => {
    const path = new URL(route.request().url()).pathname.slice(1);
    return route.fulfill({path: fileURLToPath(new URL('../' + path, import.meta.url))});
  });

  // Capture a pixel synchronously after submission, before the browser
  // presents and invalidates the WebGPU canvas texture.
  await page.addInitScript(() => {
    const submit = GPUQueue.prototype.submit;
    const ctx = document.createElement('canvas').getContext('2d');
    window.framesDrawn = 0;
    window.sample = true;
    GPUQueue.prototype.submit = function (...args) {
      submit.apply(this, args);
      window.framesDrawn++;
      if (window.sample) {
        ctx.drawImage(document.getElementById('screen'), 0, 0, 100, 100);
        window.pixel = [...ctx.getImageData(50, 50, 1, 1).data];
        window.sample = false;
      }
    };
  });
  const colors = page.locator('.mui-rgb, .mui-rgba');
  const numbers = page.locator('.mui-number input');
  const color = index => colors.nth(index).locator('input').first();
  async function advance() {
    const target = await page.evaluate(() => {
      window.sample = true;
      return window.framesDrawn + 2;
    });
    await page.waitForFunction(n => window.framesDrawn >= n, target);
  }
  async function edit(field, value) {
    await field.fill(String(value));
    await field.press('Enter');
    await advance();
  }

  for (const name of ['ui-example', 'metals']) {
    const dir = name + '/target/out/web/debug/';
    const wasm = await readFile(new URL('../' + dir + name + '.wasm', import.meta.url));
    for (const marker of ['NotoSans-Regular', 'assets/microui/', 'Microui_WGPU glyph atlas']) {
      assert(!wasm.includes(marker), marker);
    }
    await page.goto(name === 'metals' ? origin : 'http://localhost/' + dir + 'index.html');
    await colors.first().waitFor();
    await advance();
    if (name === 'ui-example') {
      const green = page.getByText('Green', {exact: true});
      const red = page.getByText('Red', {exact: true});
      assert.equal((await green.boundingBox()).y, (await red.boundingBox()).y);
      await green.click();
      await advance();
      assert.equal(await color(0).inputValue(), '#00ff00ff');
      assert.deepEqual(await page.evaluate(() => window.pixel), [0, 255, 0, 255]);
      assert.equal(await colors.count(), 1);
      await colors.first().locator('button').first().click();
      await colors.first().locator('input').nth(1).waitFor();
      await colors.first().locator('canvas').click({position: {x: 15, y: 15}});
      await advance();
      assert.notEqual(await color(0).inputValue(), '#00ff00ff');
      assert.notDeepEqual(await page.evaluate(() => window.pixel), [0, 255, 0, 255]);
      await edit(color(0), '#00ff0078');
      assert.equal(await color(0).inputValue(), '#00ff0078');
      await page.locator('#screen').focus();
      await page.keyboard.press('r');
      await advance();
      assert.equal(await color(0).inputValue(), '#ff0000ff');
      // Both clicks happen in the same task, in reverse declaration order.
      await page.evaluate(() => {
        const buttons = [...document.querySelectorAll('button')];
        for (const title of ['Green', 'Red']) buttons.find(b => b.textContent === title).click();
      });
      await advance();
      assert.equal(await color(0).inputValue(), '#ff0000ff');
    } else {
      assert.equal(await colors.count(), 2);
      assert.equal(await numbers.count(), 5);
      assert.equal(await color(0).inputValue(), '#7a8794');
      const scratches = await color(1).inputValue();
      await edit(numbers.nth(1), 0.075);
      await edit(color(0), '#4d8794');
      const header = page.getByText('Steel material', {exact: true});
      await header.click();
      await colors.first().waitFor({state: 'detached'});
      await header.click();
      await colors.first().waitFor();
      assert.equal(await color(0).inputValue(), '#4d8794');
      assert.equal(await color(1).inputValue(), scratches);
      assert.equal(Number(await numbers.nth(1).inputValue()), 0.075);
      assert.equal(posts, 0);
      await page.getByText('Save', {exact: true}).click();
      await page.locator('.mui-label input').waitFor();
      assert.equal(await page.locator('.mui-label input').inputValue(), 'Saved');
      const saved = JSON.parse(await readFile(join(storage, 'material.json'), 'utf8'));
      assert.equal(Math.fround(saved.baseColor[0]), Math.fround(77 / 255));
      assert.equal(Math.fround(saved.baseColor[1]), Math.fround(0.53));
      // Tweakpane snaps to multiples of the Jai float32 step.
      assert.equal(Math.fround(saved.scratchWidth), Math.fround(15 * Math.fround(0.005)));
      assert.equal(posts, 1);
    }

    await page.locator('.mui-close').click();
    await page.locator('.mui-panel').waitFor({state: 'hidden'});
    await page.keyboard.press('w');
    await page.locator('.mui-panel').waitFor();
    await page.setViewportSize({width: 720, height: name === 'metals' ? 380 : 415});
    await advance();
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => window.jacket.state !== 'running');
    const state = await page.evaluate(() => window.jacket);
    assert.equal(state.exitCode, 0, state.error);
    assert.equal(await page.locator('.mui-panel').count(), 0);
    if (name === 'metals') assert.match(state.output.join(' '), /steel writes 2\/.*overlay passes 0/);
    assert.deepEqual(errors, []);
    if (name === 'metals') {
      await page.reload();
      await colors.first().waitFor();
      await advance();
      assert.equal(await color(0).inputValue(), '#4d8794');
      assert.equal(Number(await numbers.nth(1).inputValue()), 0.075);
      assert.equal(posts, 1);
      await edit(numbers.nth(0), 41);
      await page.route(origin + '/material.json', route => route.fulfill({status: 503}));
      await page.getByText('Save', {exact: true}).click();
      await page.locator('.mui-label input').waitFor();
      assert.equal(await page.locator('.mui-label input').inputValue(), 'Save failed');
      await edit(numbers.nth(0), 42);
      await page.locator('.mui-label').waitFor({state: 'detached'});
      assert.equal(posts, 2);
      assert.equal(JSON.parse(await readFile(join(storage, 'material.json'), 'utf8')).scratchScale, 30);
      assert.equal(await page.evaluate(() => window.jacket.state), 'running');
    }
    console.log(name, 'passed');
  }
} finally {
  await browser.close();
  server.close();
  await rm(storage, {recursive: true, force: true});
}
