# Point light with omnidirectional shadows

The port of `ts-reference/point-light.ts` from `plan/23-point-light-example.md`. A fixed point
light at `(4.5, 1, 4)` renders the scene into the six faces of a `depth24plus` cube, one 90°
camera per face, storing the radial distance to the light. The main pass samples that cube with a
comparison sampler and runs 32 PCF taps over a golden-angle disk, so the slab, floor and ten
orbiting cubes cast soft shadows in every direction. The frame is 4× multisampled and resolved
into the canvas; a small yellow cube marks the light.

The windowed entry point uses [Example_Support](../../modules/Example_Support/module.jai)
for native window and device setup. The frame loop and scene updates are in the example.

## Layout

| File | Contents |
| --- | --- |
| `geometry.jai` | CPU-only box geometry (24 vertices, 36 `u16` indices), scene boxes, animation, model matrices, shadow-face matrices and the PCF disk |
| `camera.jai` | Orbit camera and camera uniform record, with the reference eye, field of view, drag deltas and wheel limits |
| `input.jai` | One-pointer drag state, Windows mouse/touch/pen message handling and capture lifecycle, plus the sampled fallback |
| `shaders.jai` | The shadow, scene and marker WGSL bodies |
| `point_light.jai` | Records, scene resources (cube, face views, cube view, sampler), shared layouts and the seven groups |
| `pipelines.jai` | The depth-only shadow pipeline, the 4× colour pipelines and the prepared states |
| `frame.jai` | Per-size MSAA colour and depth targets, instance/camera writes and the eight-pass frame |
| `main.jai` | Window, surface, animation clock, frame loop, resize and format-change recovery |
| `smoke.jai` | CPU checks, validation scope, lit frame, marker, animation, depth occlusion, lifetime and rejection checks |
| `smoke_support.jai` | Offscreen targets, readback, pixel helpers and the per-face arm fixture |
| `smoke_checks.jai` | CPU geometry, matrix, pose and disk checks |
| `smoke_fixture.jai` | The six shadow-face arms, their unoccluded controls and the PCF penumbra |
| `smoke_rejections.jai` | The BGRA8Unorm pipeline-rebuild reuse check and the validation rejection fixtures, including pipeline constants |
| `smoke_constants.jai` | The default and 200 / 16 pipeline-constant variants, rendering and restoring |

`main.jai` and `smoke.jai` each load `point_light.jai` (which loads `geometry.jai`, `camera.jai` and
`shaders.jai`), build as separate executables, and load `pipelines.jai` and `frame.jai` themselves.
`main.jai` also loads `input.jai`.

## Build and run

```sh
jaic -check      -import_dir modules examples/point-light/main.jai
jaic -check      -import_dir modules examples/point-light/smoke.jai
jaic -check -no_dce -import_dir modules examples/point-light/main.jai
jaic -check -no_dce -import_dir modules examples/point-light/smoke.jai

jaic -import_dir modules examples/point-light/main.jai  -exe .build/point_light.exe
jaic -import_dir modules examples/point-light/smoke.jai -exe .build/point_light_smoke.exe

./.build/point_light.exe                 # left drag orbits, Shift + left or middle drag pans, wheel zooms
./.build/point_light.exe --frames 120    # draw 120 frames and exit
./.build/point_light.exe --frames 120 --trace  # debug build: print the root disposal trace
./.build/point_light_smoke.exe
./.build/point_light_smoke.exe --png .build/point-light.png
./.build/point_light_smoke.exe --shadow 1024 --png .build/point-light-1024.png
```

Controls:

- Left drag: orbit. Yaw changes by `-dx * 0.005`, pitch by `dy * 0.005`, clamped to
  `±(π/2 - 0.1)`. The press coordinates initialize the drag; release, cancellation, capture loss
  and focus loss end it.
- Shift + left drag or middle drag: translate the camera target in the camera's screen plane.
- Windows touch and pen pointer messages use the same one-pointer orbit state.
- Wheel: the native delta is sign-flipped to the browser's `deltaY` convention, scaled by `0.01`,
  and the radius is clamped to 1–60.
- Escape or closing the window quits.

## Scene and shadow passes

The window uses a 1024 × 1024 cube; the smoke uses 256 × 256 unless `--shadow SIZE` overrides it. The cube is a six-layer
`depth24plus` texture with `.RenderAttachment | .TextureBinding`, one single-sample 2D depth view
per layer and one cube view over all six. A root-owned comparison sampler uses `.LessEqual`,
linear filters, clamp-to-edge addressing and one mip level.

Each frame is one `drawMany` of eight passes on one encoder and one submit:

1. Six indexed depth-only passes, one per face, 36 indices and 12 instances each. The shadow
   fragment writes `length(world_position - light.position) / SHADOW_FAR` to
   `@builtin(frag_depth)`; `SHADOW_FAR` is a required pipeline override (100 by default).
   Depth clears to 1 and stores.
2. The scene pass: 4× MSAA colour, `depth24plus` depth (clear 1), 36 indices and 12 instances,
   resolving into the canvas (or the smoke's readable view).
3. The marker pass: loads the same colour and depth, 36 indices and one instance, and resolves
   again. The marker vertex is `position * 0.15 + light.position` and its fragment writes
   `(1, 1, 0.5, 1)`.

The depth-only prefix is validated as a sequence: no colour or resolve attachment on a depth-only
target, at least one depth attachment, and no colour pass before it. The cube is never bound for
sampling in a pass that attaches one of its faces; sampling starts with the scene pass after all
six write passes end.

The shadow and scene fragments take `SHADOW_FAR` (and the scene stage additionally
`PCF_SAMPLES`) as required WGSL overrides. `POINT_LIGHT_SHADOW_FAR` and `POINT_LIGHT_PCF_SAMPLES`
stay the single Jai source: the scene creation takes them as inputs and uses the same values for
the face projection, the CPU sample disk, the uniform array and both pipeline constant sets. The
sample uniform is sized for the bound `POINT_LIGHT_PCF_SAMPLES`; a smaller tap count fills the
first entries and leaves the rest zero, so a variant count must be positive and within the bound.

Records:

| Record | Host layout | WGSL |
| --- | --- | --- |
| `Point_Light_Vertex` | two `vec3f` at 0 and 12, 24 bytes | reflected `VertexInput` |
| `Point_Light_Instance` | four `vec4f` at 0/16/32/48, 64 bytes | four model columns |
| `Point_Light_Camera_Data` | one `mat4x4f`, 64 bytes | `Camera` |
| `Point_Light_Light` | one aligned `vec3f`, 16 bytes | `LightPosition` |
| `Point_Light_Shadow_Params` | three `f32` + padding, 16 bytes | `ShadowParams` |
| `Point_Light_Samples` | 32 × `vec4f`, 512 bytes | `PcfSamples` |

The camera/light layout has two uniforms and serves the six face groups and the marker. The scene
layout has six bindings: camera, `texture_depth_cube`, `sampler_comparison`, light position,
shadow parameters and the PCF array.

## Verification

`point_light_smoke.exe` runs 79 checks (80 with `--png`; 75 in the release profile, which omits
the four ledger count checks) and exits 0 or 1:

- CPU: box counts and index range, per-face normals, the reference winding (the +Y and -Y faces
  wind inward and culling stays off), eight corners, the 64-byte instance columns, the animated
  poses at times 0 and 1, six distinct face matrices looking along their axes with upward up
  vectors, and the 32 golden-angle samples.
- Scene creation, both colour pipelines and the shadow pipeline are created inside a WebGPU
  validation scope. The shadow pipeline is depth-only at one sample; the colour pipelines and
  targets are 4×; the cube has six 2D face views and one cube view.
- The 320 × 200 frame has a black corner, over 2,000 covered pixels, warm lit pixels and the
  yellow marker at the projected light position. Animation at time 2.5 changes the frame and
  restoring time 0 reproduces it exactly.
- A box between the eye and the light hides the marker, proving the main depth pass.
- Six shadow arms: for each cube face, a blocker sits between the light and a receiver slab and
  the camera sits between them, off-axis. The receiver's centre is shadowed only if that face's
  radial depth was written with the right orientation. Each arm is compared with an unoccluded
  control, and a widened PCF disk (0.05, restored to 0.01) produces intermediate visibility
  pixels.
- Rejection checks: a 2D face view is not accepted as the cube, a depth-only pipeline rejects a
  colour attachment, a colour pipeline rejects a depth-only target, a colour pass before a
  depth-only pass fails, a group whose sampled view was released fails its draw, and the scene
  stage rejects a duplicate constant name (before device work), a missing required override and an
  unknown constant name (both as WebGPU validation errors).
- The scene's three pipelines are rebuilt at 200 / 16 with matching face matrices and a 16-entry
  disk: they are created, the frame changes, and restoring 100 / 32 reproduces the default frame
  exactly.
- Rendering, resizing (targets recreated at 240 × 150) and target recreation keep the live ledger
  count stable. A BGRA8Unorm rebuild recreates only the two colour pipelines, reuses the shadow
  pipeline, cube, views, sampler, geometry, layouts and groups, rebinds the states, and returns to
  the offscreen format. The leak report is zero in debug and release.

`tools/run_tests.ps1` includes both entry checks and the smoke; `-Windowed` runs the window for 30
frames.

## Conventions and deviations

- Matrices are column-major `WGPU_Matrix.Mat4`; vectors are Math `Vector3`. Model matrices compose
  `translation · rotationZ · rotationY · rotationX · scaling`.
- The six face matrices use the reference order `-X, +X, +Y, -Y, +Z, -Z` with up vectors
  `+Y, +Y, -Z, +Z, +Y, +Y`. The main shader flips the sample direction's X component to match.
- The light position is the only light source. The base colour is `(1, 0.5, 0.31)`, the ambient
  term is the scene fragment's `AMBIENT_STRENGTH` (0.1), and the normal bias is
  `0.027 + 0.335 * (1 - ndotl)` in world space.
- Resize recreates only the window-size MSAA colour and depth targets and rewrites the projection.
  Surface-format recovery rebuilds the two colour pipelines and their states, calls
  `contextRebuildComplete`, and reuses the shadow pipeline, cube, views, sampler and geometry.
- Actual lost-surface recovery cannot be triggered automatically; the pipeline/draw-state rebuild
  path is exercised through creation. Window and smoke share all scene, pipeline and frame code.
