// Run after the scene smoke: node tools/compare_ogpu_scenegraph.mjs [fixture.bin]
import assert from 'node:assert/strict';
import { readFileSync, existsSync } from 'node:fs';
import { createRequire, registerHooks } from 'node:module';
import { dirname, resolve, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const repo = dirname(dirname(fileURLToPath(import.meta.url)));
const source = join(repo, 'ts-reference/ogpu/src');
// shortcut: use the sibling reference's installed wgpu-matrix 3.4.2; relocate if that checkout moves.
const reference = createRequire(join(repo, '../typegpu-samples/package.json'));
assert.equal(reference('wgpu-matrix/package.json').version, '3.4.2');
const matrixPath = reference.resolve('wgpu-matrix');
// Resolve the vendored bundler aliases and extensionless JS, without installing packages.
registerHooks({ resolve(specifier, context, next) {
  let path;
  if (specifier === 'wgpu-matrix') path = matrixPath;
  else if (specifier.startsWith('@math')) path = join(source, 'math', specifier.slice(5));
  else if (specifier.startsWith('@utils/')) path = join(source, 'utils', specifier.slice(7));
  else if (specifier.startsWith('.') && context.parentURL?.startsWith('file:'))
    path = resolve(dirname(fileURLToPath(context.parentURL)), specifier);
  if (path) {
    const found = [path, `${path}.js`, join(path, 'index.js')]
      .find(candidate => existsSync(candidate) && /\.js$/.test(candidate));
    if (found) return next(pathToFileURL(found).href, context);
  }
  return next(specifier, context);
} });

const { Camera } = await import(pathToFileURL(join(source, 'core/Camera.js')));
const { Transform } = await import(pathToFileURL(join(source, 'core/Transform.js')));
const { Orbit } = await import(pathToFileURL(join(source, 'modules/Orbit.js')));
const bytes = readFileSync(process.argv[2] ?? join(repo, '.build/ogpu_scenegraph_fixture.bin'));
assert.equal(bytes.length, 51 * 92);
const records = Array.from({ length: 51 }, (_, index) => {
  const offset = index * 92;
  return { cube: bytes.readUInt32LE(offset), parent: bytes.readInt32LE(offset + 4),
    values: Array.from({ length: 21 }, (_, field) => bytes.readFloatLE(offset + 8 + field * 4)) };
});
const draws = records.slice(1).flatMap((record, index) => [record.cube ? 0.75 : 0.25,
  (record.values[3] - 0.7) / 0.3, ...record.values.slice(0, 3).map(value => value / 3 + 0.5),
  record.values[4] / 0.7 + 0.5, (record.parent + 0.25) / (index + 1)]);
let draw = 0;
const element = { width: 320, height: 240, clientHeight: 240, addEventListener() {}, removeEventListener() {} };
class Renderer {
  gpu = { canvas: element, renderer: { add() {} } };
  canvas = element;
  ready = Promise.resolve();
  setClearColor() {}
  add() {}
  render({ scene, camera }) { camera.updateMatrixWorld(); scene.updateMatrixWorld(); }
}
class Mesh extends Transform { constructor(options) { super(); Object.assign(this, options); } }
class Shader {}
class Box {}
class Sphere {}
const client = readFileSync(join(repo, 'ts-reference/ogpu/examples/scenegraph/SceneGraph.js'), 'utf8')
  .replace(/^import .*;\r?\n/gm, '').replace('export class SceneGraph', 'class SceneGraph');
const SceneGraph = new Function('Camera', 'Renderer', 'Orbit', 'Shader', 'Mesh', 'Transform', 'Box', 'Sphere',
  'Math', 'document', 'addEventListener', 'setTimeout', 'sceneGraphShader', `${client}\nreturn SceneGraph;`)(
    Camera, Renderer, Orbit, Shader, Mesh, Transform, Box, Sphere,
    Object.assign(Object.create(Math), { random: () => draws[draw++] }),
    { getElementById: () => element }, () => {}, () => {},
    readFileSync(join(repo, 'examples/assets/ogpu/scenegraph.wgsl'), 'utf8'));
const scene = new SceneGraph();
await new Promise(resolve => setImmediate(resolve));
assert.equal(draw, 350);
scene.handleResize();
for (let update = 0; update < 13; update++) scene.update();
let maxError = 0;
scene.shapes.forEach((shape, index) => {
  assert.equal(shape.geometry instanceof Box, !!records[index].cube);
  assert.equal(shape.parent, index ? scene.shapes[records[index].parent] : scene.scene);
  shape.worldMatrix.forEach((value, component) => {
    maxError = Math.max(maxError, Math.abs(value - records[index].values[5 + component]));
  });
});
assert(maxError < 0.00002, `world matrix error ${maxError}`);

// Exercise the actual Orbit event handlers and update order for the CPU test's numeric anchors.
const handlers = new Map();
const nativeElement = { clientHeight: 240, addEventListener: (name, fn) => handlers.set(name, fn), removeEventListener() {} };
globalThis.window = { addEventListener: (name, fn) => handlers.set(name, fn), removeEventListener() {} };
globalThis.document = {};
const camera = new Camera({ fov: 35 });
camera.position.set(0, 1, 7);
camera.lookAt([0, 0, 0]);
camera.updateMatrixWorld();
const orbit = new Orbit(camera, { element: nativeElement });
handlers.get('mousedown')({ button: 0, clientX: 10, clientY: 20 });
handlers.get('mousemove')({ clientX: 70, clientY: 50 });
handlers.get('mouseup')();
handlers.get('wheel')({ deltaY: -1, stopPropagation() {}, preventDefault() {} });
orbit.update();
camera.updateMatrixWorld();
handlers.get('mousedown')({ button: 2, clientX: 20, clientY: 20 });
handlers.get('mousemove')({ clientX: 60, clientY: 0 });
handlers.get('mouseup')();
for (let update = 0; update < 4; update++) { orbit.update(); camera.updateMatrixWorld(); }
console.log(JSON.stringify({ shapes: 51, updates: 13, maxWorldError: maxError,
  orbitPosition: [...camera.position], orbitTarget: [...orbit.target] }, null, 2));
