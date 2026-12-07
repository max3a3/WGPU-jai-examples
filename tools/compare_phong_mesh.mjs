// Reproduces the Plan 22 mesh comparison with the reference project's loaders.gl dependency.
// shortcut: expects the sibling typegpu-samples checkout, adjust referenceRoot for another layout.
// Run from any directory: node tools/compare_phong_mesh.mjs
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const repo = dirname(dirname(fileURLToPath(import.meta.url)));
const referenceRoot = join(repo, '..', 'typegpu-samples');
const require = createRequire(join(referenceRoot, 'package.json'));
const core = await import(pathToFileURL(require.resolve('@loaders.gl/core')).href);
const obj = await import(pathToFileURL(require.resolve('@loaders.gl/obj')).href);
const load = core.load ?? core.default.load;
const OBJLoader = obj.OBJLoader ?? obj.default.OBJLoader;
const objVersion = JSON.parse(readFileSync(join(dirname(require.resolve('@loaders.gl/obj')), '..', 'package.json'))).version;
const asset = 'examples/assets/phong/teapot.obj';
const assetBytes = readFileSync(join(repo, asset));
const mesh = await load(assetBytes, OBJLoader);
const positions = mesh.attributes.POSITION.value;
const normals = mesh.attributes.NORMAL.value;
const vertexCount = positions.length / 3;
const jaiBinary = join(repo, '.build', 'phong-jai-mesh.bin');
const jaiExecutable = join(repo, '.build', 'phong_mesh_dump.exe');

mkdirSync(join(repo, '.build'), { recursive: true });
execFileSync('jaic', ['-import_dir', 'modules', 'tools/phong_mesh_dump.jai', '-exe', jaiExecutable], { cwd: repo, stdio: 'inherit' });
execFileSync(jaiExecutable, [jaiBinary, asset], { cwd: repo, stdio: 'inherit' });

const jai = readFileSync(jaiBinary);
const stride = 6 * Float32Array.BYTES_PER_ELEMENT;
if (normals.length !== positions.length || jai.length !== vertexCount * stride) {
  throw new Error(`stream size mismatch: Jai ${jai.length} bytes, reference ${vertexCount * stride} bytes`);
}

let componentMismatches = 0;
let orderedTriangleMismatches = 0;
let windingOnlyMismatches = 0;
let maxAbsoluteError = 0;

function checkComponent(vertex, kind, componentIndex) {
  const sourceIndex = (vertexCount - 1 - vertex) * 3 + componentIndex;
  const expected = kind === 0 ? positions[sourceIndex] : normals[sourceIndex];
  const actual = jai.readFloatLE((vertex * 6 + kind * 3 + componentIndex) * Float32Array.BYTES_PER_ELEMENT);
  const error = Math.abs(expected - actual);
  maxAbsoluteError = Math.max(maxAbsoluteError, error);
  if (error > 1e-6) componentMismatches += 1;
}

function sameVertex(actualVertex, expectedVertex) {
  const sourceIndex = (vertexCount - 1 - expectedVertex) * 3;
  for (let kind = 0; kind < 2; kind += 1) {
    for (let component = 0; component < 3; component += 1) {
      const expected = kind === 0 ? positions[sourceIndex + component] : normals[sourceIndex + component];
      const actual = jai.readFloatLE((actualVertex * 6 + kind * 3 + component) * Float32Array.BYTES_PER_ELEMENT);
      if (actual !== expected) return false;
    }
  }
  return true;
}

for (let vertex = 0; vertex < vertexCount; vertex += 1) {
  for (let kind = 0; kind < 2; kind += 1) {
    for (let component = 0; component < 3; component += 1) checkComponent(vertex, kind, component);
  }
}

for (let triangle = 0; triangle < vertexCount / 3; triangle += 1) {
  const a = triangle * 3;
  const b = a + 1;
  const c = a + 2;
  if (sameVertex(a, a) && sameVertex(b, b) && sameVertex(c, c)) continue;
  orderedTriangleMismatches += 1;
  const sameCorners =
    (sameVertex(a, b) && sameVertex(b, c) && sameVertex(c, a)) ||
    (sameVertex(a, c) && sameVertex(c, b) && sameVertex(b, a));
  if (sameCorners) windingOnlyMismatches += 1;
}

const result = {
  loadersGlVersion: objVersion,
  assetSha256: createHash('sha256').update(assetBytes).digest('hex'),
  expandedVertices: vertexCount,
  triangles: vertexCount / 3,
  componentMismatches,
  orderedTriangleMismatches,
  windingOnlyMismatches,
  diagonalOrCornerMismatches: orderedTriangleMismatches - windingOnlyMismatches,
  maxAbsoluteError,
};
console.log(JSON.stringify(result, null, 2));
if (componentMismatches || orderedTriangleMismatches) process.exitCode = 1;
