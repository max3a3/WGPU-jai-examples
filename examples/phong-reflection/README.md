# Phong reflection on a loaded teapot

The port of `ts-reference/phong-reflection.ts` from `plan/21-phong-reflection.md`, with the parity
follow-ups in `plan/22-phong-reflection-parity.md`. A teapot OBJ is loaded, uploaded once, and lit
with the ambient, diffuse and specular terms of the Phong model. A perspective orbit camera,
ordered pointer input, wheel zoom and a `depth24plus` depth buffer resolve the model's
self-occlusion.

The windowed entry point uses [Example_Support](../../modules/Example_Support/module.jai)
for native window and device setup. The frame loop and scene updates are in the example.

## Layout

| File | Contents |
| --- | --- |
| `model.jai` | CPU OBJ reading and parsing: per-corner indices, triangle fan, whole-sequence reverse and error paths. No GPU use. |
| `camera.jai` | Orbit camera and camera uniform record: cached projection, `lookAt`, `projection * view`, drag deltas and wheel limits |
| `input.jai` | One-pointer drag state, Windows mouse/touch/pen message handling and capture lifecycle, plus the sampled fallback |
| `phong.jai` | Lighting schema, scene resources, shader bodies, shared-layout pipeline preparation, depth target and one draw |
| `main.jai` | Window, surface, frame loop, resize and format-change recovery |
| `smoke.jai` | Offscreen validation, both poses, typed lighting rewrite, ambient comparison, depth fixture and pipeline rebuild |
| `smoke_support.jai` | Offscreen targets, readback, pixel helpers and the overlapping-triangle depth fixture |
| `smoke_checks.jai` | CPU loader checks, lighting/layout checks, PNG output, pipeline rebuild and frame statistics |

`main.jai` and `smoke.jai` each load `phong.jai` (which loads `model.jai` and `camera.jai`) and build
as separate executables. `main.jai` also loads `input.jai`.

## Asset staging and mesh comparison

The model is `examples/assets/phong/teapot.obj`, staged as `assets/phong/teapot.obj` beside the
executable. `load_asset` tries the working directory first and then the executable directory. From
the repository root:

```sh
mkdir -p .build/assets/phong
cp examples/assets/phong/teapot.obj .build/assets/phong/teapot.obj
```

A missing, empty or malformed OBJ fails startup with a diagnostic; there is no placeholder mesh.
The OBJ's material library is ignored, but its positions, normals and face-corner indices are used.

The complete expanded stream is compared with the reference project's installed loaders.gl 4.5.5:

```sh
node tools/compare_phong_mesh.mjs
```

This builds `tools/phong_mesh_dump.jai`, runs the actual Jai parser, loads the same asset through
`@loaders.gl/core` and `@loaders.gl/obj` from `../typegpu-samples`, and compares every position and
normal after reversal. It also separates ordered-triangle, winding-only and diagonal/corner
mismatches. The checked-in asset has SHA-256
`3f020490deaddd415b6aa1b46f1ef26dc2180f05e57a2cc25c0a3e90d9692061`; both loaders produce 18,960
vertices / 6,320 triangles with zero component, triangle-order, winding or diagonal mismatches and
zero maximum error. The Node dependency is deliberately outside the normal Jai test runner.

## Build and run

```sh
jaic -check      -import_dir modules examples/phong-reflection/main.jai
jaic -check      -import_dir modules examples/phong-reflection/smoke.jai
jaic -check -no_dce -import_dir modules examples/phong-reflection/main.jai
jaic -check -no_dce -import_dir modules examples/phong-reflection/smoke.jai

jaic -import_dir modules examples/phong-reflection/main.jai  -exe .build/phong.exe
jaic -import_dir modules examples/phong-reflection/smoke.jai -exe .build/phong_smoke.exe

./.build/phong.exe                  # left drag orbits, Shift + left or middle drag pans, wheel zooms
./.build/phong.exe --frames 120     # draw 120 frames and exit
./.build/phong.exe --frames 120 --trace  # debug build: print the root disposal trace
./.build/phong_smoke.exe
./.build/phong_smoke.exe --png .build/phong-initial.png --png-orbit .build/phong-orbit.png
```

Run the smoke from the repository root to exercise executable-relative asset lookup.

Controls:

- Left drag: orbit. Yaw changes by `-dx * 0.005`, pitch by `dy * 0.005`, clamped to
  `±(π/2 - 0.01)`. The press coordinates initialize the drag; release, cancellation, capture loss
  and focus loss end it.
- Shift + left drag or middle drag: translate the camera target in the camera's screen plane.
- Windows touch and pen pointer messages use the same one-pointer orbit state. Mouse input remains
  the left-button orbit control.
- Wheel: the native delta (`+120` per notch on Windows) is sign-flipped to the browser's `deltaY`
  convention, clamped to `±60`, scaled by `0.05`, and the radius is clamped to 8–40.
- Escape or closing the window quits.

Jacket's Windows backend does not publish ordered mouse coordinates or capture notifications. The
example-local pump therefore decodes legacy mouse messages before dispatching them to Jacket, calls
`SetCapture`/`ReleaseCapture`, and consumes touch/pen pointer messages. On sampled backends, a fresh
button-start transition is required: a held button on refocus cannot start a phantom drag, but a
press/move/release entirely between frames and touch lifecycle cannot be observed.

## Lighting and pipeline

`Light_Data` now matches the reference's five named fields:

| Field | Type | Offset |
| --- | --- | --- |
| `light_color` | `vec3f` | 0 |
| `light_direction` | `vec3f` | 16 |
| `ambient_color` | `vec3f` | 32 |
| `ambient_strength` | `f32` | 44 |
| `specular_exponent` | `f32` | 48 |

The first vec3's 16-byte member alignment also aligns the host struct; the tail rounds the record to
64 bytes. The scalar at offset 44 shares the third vec3's fourth word. The fragment and
ambient-only stages read these names directly.

One `Vertex_Input_Layout` value is used both for pipeline construction and mesh binding. Phong passes
`shared_layout` to `createRenderPipeline`; pipeline preparation validates the borrowed layout,
includes its native handle, and prepends only the declarations visible to each stage. Binding
numbers retain their original layout indices after filtering. The existing explicit bind group is
still bound at group 0. Raw-layout and generated-capture callers remain supported.

The Phong context requests `.Premultiplied`. `Context_Options.alpha_mode` preserves the old
automatic choice when omitted, falls back when the preference is unsupported, and retains the
preference for capability re-query during surface recovery. The startup log reports the selected
mode; on this Vulkan surface it reports `Premultiplied`.

## Verification

`phong_smoke.exe` runs 56 checks (58 with both PNG outputs; 54 in the release profile, which omits
the two ledger-count checks) and exits 0 or 1:

- The loader, vertex layout, distinct-normal quad order, negative-relative indices and malformed
  input checks pass. The full loaders.gl stream comparison is exact.
- The named 64-byte lighting record, all five offsets, generated WGSL and reference defaults are
  checked. A typed rewrite of `ambient_strength` to 0.25 renders `(64, 45, 0)` at the centre before
  the defaults are restored.
- Scene, targets, full and ambient pipelines and fixture pipelines are created inside a WebGPU
  validation scope. The pipeline has one sample, `depth24plus`, `.Less` comparison and depth writes.
- The initial camera is `(-10, 4, -8)` with radius about 13.15. The 320 × 200 initial and orbited
  PNGs use clear colour `(28, 28, 28, 1)`; the second pose applies orbit delta `(40, 15)`.
- The full frame covers the target, has the clear-colour corner and a wide brightness range.
  Restoring the camera reproduces the initial frame byte for byte.
- Ambient-only renders `(128, 89, 0)` over the same silhouette, with a visible directional-light
  contribution in the full frame.
- The overlapping-triangle fixture proves the depth comparison is active.
- Depth recreation keeps the ledger stable. A BGRA8Unorm pipeline rebuild reuses the mesh,
  uniforms, layout and group, rebinds the draw state, and returns to one fewer live record after the
  replacement pipeline is released. The leak report is always zero.

`tools/run_tests.ps1` passes in normal, `-Windowed` and `-Release` modes. Jacket's full suite
passes, including synthetic alpha selection, exact stage-filtered shared-layout declarations, native
shared layout plus capture pipelines, rejection/ownership checks, and ordered pointer state/message
tests. The bounded Phong window run draws 30 frames and logs `alpha mode Premultiplied`. Window
captures confirm the moved highlight after a drag, the larger teapot after wheel-up, and correct
proportions at 900 × 600.

### TypeScript image comparison

The reference page was rendered with hemuli/Chrome WebGPU at 320 × 200, matching the Jai offscreen
target, `rgba8unorm` colour format and initial camera. (The sample source was temporarily overridden
to RGBA for the comparison and restored afterward.) At the initial pose, 3,920 covered pixels and the silhouette match exactly, with one pixel differing by one
channel value and zero pixels differing by more than one. After the same `(40, 15)` orbit delta, the
images are byte-identical (3,852 covered pixels, zero differing pixels). Neither run reported page,
WebGPU or HTTP errors.

## Conventions and deviations

- Matrices are column-major `WGPU_Matrix.Mat4`; vectors are Math `Vector3`. The camera record is
  `position: vec4f` at 0 and `view_projection: mat4x4f` at 16, totaling 80 bytes.
- The vertex stage passes world position and normal unchanged. The fragment stage normalizes light
  colour and direction, uses the interpolated normal, and sums ambient + diffuse + specular with
  alpha 1.
- The reference uses a single-sample pipeline and `depth24plus` buffer. Colour clears to
  `(28/255, 28/255, 28/255, 1)`; depth clears to 1 and stores.
- Resize explicitly recreates the depth target and rewrites the projection. Surface-format recovery
  replaces only the pipeline and draw state, then calls `contextRebuildComplete`; mesh and uniforms
  remain live.
- Actual lost-surface/outdated recovery cannot be triggered by the automated smoke. The factory,
  resource reuse and draw-state portion is exercised with a BGRA8Unorm rebuild. Real outside-window
  capture and digitizer touch require manual hardware verification; posted-message tests cover the
  native ordering and cancellation paths.
- The help overlay and context-menu handler are not ported.
