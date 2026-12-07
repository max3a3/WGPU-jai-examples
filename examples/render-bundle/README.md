# Render Bundles

Native port of the local TypeGPU [render-bundles example](../../ts-reference/render-bundles/). A grid
of cubes is displaced into terrain, lit with one directional light, and drawn with **one draw call
per cube**. The draw sequence is recorded once into a render bundle and replayed each frame;
`--direct` records the same loop into the pass every frame for the A/B comparison.

The GPU still executes every draw. A bundle only removes per-frame CPU command recording and
validation.

## Build and run

```powershell
jaic -import_dir modules examples/render-bundle/main.jai -exe .build/render_bundle.exe
jaic -import_dir modules examples/render-bundle/smoke.jai -exe .build/render_bundle_smoke.exe
./.build/render_bundle.exe --frames 30
./.build/render_bundle.exe --cubes 65536 --direct --frames 10
./.build/render_bundle_smoke.exe
```

- `--cubes N` accepts `1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288`.
- `--direct` records `N` draws every frame instead of replaying one bundle.
- `--frames N` ends after `N` drawn frames. Escape or window close exits.

## Source mapping

| Upstream | Jai |
| --- | --- |
| `index.ts` entry, frame loop | `main.jai` (`main`, `run_window`) |
| `index.ts` scene setup, `generate_cubes`, `record_draws`, `build_bundle`, `set_cube_count`, resize | `scene.jai` (the same procedures, split out so `smoke.jai` can reuse them) |
| `geometry.ts` | `geometry.jai` (`create_cube_geometry`, 36 non-indexed vertices) |
| `schemas.ts` | `schemas.jai` (`Vertex`, `Camera`, `Cube`, `Terrain_Params`, records and bindings) |
| `shaders.ts` | `shaders.jai` (`NOISE_WGSL`, `CUBE_VERTEX_WGSL`, `CUBE_FRAGMENT_WGSL`) |
| Orbit camera and pointer handling | `Example_Support.Orbit_Camera` and `input.jai` |

`VertexInput` and the camera/cube/terrain declarations are generated from the reflected vertex
buffer and the three shared bind group layouts, so the WGSL text and native layouts cannot drift.

## Noise and visual parity

The split reference samples `perlin2d` from `@typegpu/noise` through a static 16×16 gradient cache.
That package is not available locally. This port uses the hashed value-noise stand-in from
[`render-bundles.ts`](../../ts-reference/render-bundles.ts) with the same four octaves, weights and
`[-1, 1]` range, but its `sin`-based hash amplifies f32 rounding differences between the CPU and
GPU. The lattice hash here is an integer mix instead, so the smoke can compare GPU output, CPU output
and reference samples exactly. **The height field differs from the browser capture**; the rest of the
shader (ramp colours, smoothstep thresholds, light, ambient 0.55, exponent-32 specular) is the
upstream equation.

## Camera, bundle and resize behaviour

- Orbit starts at `(0, 10, 30)` targeting the origin, with a 5–100 radius range, 45° FOV, near 0.1
  and far 1000. Primary drag orbits, Shift + primary or middle pan, wheel dollies. Client pointer
  and drag deltas use the client extent; projection follows the drawable.
- The camera uniform is uploaded only when the orbit pose or drawable aspect changes (the first
  drawn frame always uploads). Buffer contents are visible to a replayed bundle, so camera motion
  never rebuilds it.
- A size-only resize stages a new depth texture before releasing the old one, then updates
  projection; the bundle and its buffers stay.
- Changing the cube count builds new storage, a new group and a new bundle against the existing
  pipeline/layout (the storage binding has a one-record minimum), then swaps them in. The old bundle
  is released before its group and storage. A rejected count leaves the previous scene usable; the
  model array is reserved once per build.
- A surface-format change builds the new pipeline, state and bundle first, then swaps them in; a
  failed rebuild leaves the running pipeline and bundle usable.

## Verification

`smoke.jai` shares the production scene and recorder and checks:

- the 36-vertex cube stream order, per-face normals and first/last positions; the Camera (80-byte,
  `vec4f` + `mat4x4f`), TerrainParams (8-byte) and Cube (64-byte `mat4x4f`) layouts, including the
  direct-upload Mat4 ABI and the 32 MiB maximum payload;
- grid centres and scale at square (1024) and non-square (8192) counts;
- the shader's noise on the GPU and a CPU implementation against eight reference samples,
  including negative coordinates;
- one bundle and one direct frame at the same pose and size are pixel-identical; the direct frame
  reports exactly `N` recorded draws, each bundle frame reports one execute call, and a repeated
  unchanged frame uploads neither the camera nor a new bundle;
- an indexed bundle and direct draw over the shared vertex stream are pixel-identical; a
  non-indexed state rejects an indexed draw, and an out-of-range index count is rejected;
- a recorder accepts one prepared state per recording, rejects a state from another root or a
  pipeline with a different colour signature, and can still finish an empty recording;
- writing the camera uniform changes the image without changing the bundle record or build count; a
  size-only resize keeps them too;
- a count change performs exactly one replacement with the right draw count and a stable live
  ledger count, an unchanged count does nothing, and a rejected count leaves the old bundle working;
- a format change rebuilds the pipeline and bundle exactly once, while a failed format rebuild and
  a failed depth-texture creation both leave the previous resources live and drawing;
- press, release, hover and a fresh press keep the drag state correct when the batch is consumed on
  a skipped frame;
- incompatible colour/depth/sample signatures, a released group and a released bundle are all
  rejected before execution;
- the WebGPU validation scope reports nothing and the leak report is zero.

`executeRenderBundle` compares the caller's pass metadata with the encoder's declaration; it cannot
inspect the actual attachments. On this wgpu-native build a deliberately mislabelled pass aborts at
submit instead of reporting a recoverable validation error, so that negative case is documented
rather than exercised.

## Measured recording cost

Windows/Vulkan, 1280×720, debug build, 30 frames at 1,024 cubes and 12 at 65,536, first 5 frames
excluded from the averages:

| Count | Mode | Bundle build | Record/finish | Queue submit |
| --- | --- | --- | --- | --- |
| 1,024 | bundle | 0.17 ms | 0.11 ms | 0.09 ms |
| 1,024 | direct | — | 0.16 ms | 0.09 ms |
| 65,536 | bundle | 7.4 ms | 2.04 ms | 0.09 ms |
| 65,536 | direct | — | 6.02 ms | 0.14 ms |

The record interval covers encoder creation through `commandEncoderFinish`; submission is timed
separately. This separates command recording from queue submission, but it is still not a GPU-time
measurement or a present-paced speedup claim. At small counts the two modes are indistinguishable;
the gap appears when the per-frame command count grows.

## Differences from the browser example

- The browser controls panel and the second fluent `.with` recording path are outside this port;
  `--direct` is the native comparison switch.
- The depth attachment is `.Depth24Plus` with writes and `.Less`, matching the reference. The bundle
  encoder declares the same colour format, depth format and sample count as the pass.
- No shader assets are staged: the WGSL lives in Jai strings, as in `shaders.ts`.
