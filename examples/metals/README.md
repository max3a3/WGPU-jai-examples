# Metals — file-reflected scratched steel

A native port of [`ts-reference/metals/main.ts`](../../ts-reference/metals/main.ts): one indexed
radius-0.8 sphere, procedural scratched steel, a fixed camera, keyboard material controls and the
upstream **Steel material** pane rendered as a MicroUI overlay. The window and headless smoke load
the same scene, reflected pipeline, uniform writes and indexed draw; both drive the same pane code
in `gui.jai`.

## Layout

| File | Contents |
| --- | --- |
| `geometry.jai` | CPU-only 49 × 25 UV sphere and `u16` indices, shared with the Jacket geometry tests. |
| `camera.jai` | Fixed view, size-cached projection/view-projection and per-frame model values. |
| `materials.jai` | Material defaults/ranges, native controls and the packed steel host record. |
| `persistence.jai` | Typed JSON save and startup load of the eleven material values. |
| `gui.jai` | Steel material pane state/widgets, ordered pointer adapter, combined sphere+overlay frame and staged format rebuild. |
| `metals.jai` | Owned WGSL snapshot, typed resources, reflected pipeline/groups, depth and indexed draw. |
| `main.jai` | Native/browser window, keyboard + pane pointer input, frame clock, resize/suspend and surface-format recovery. |
| `smoke.jai` | Headless validation, deterministic frames, material variants, resize and rebuild checks. |
| `smoke_support.jai` | Offscreen colour/depth targets, readback and pixel helpers. |
| `smoke_checks.jai` | CPU defaults/ranges/control checks, silhouette statistics, pipeline-rebuild and pane checks. |

`main.jai` and `smoke.jai` each load `metals.jai`, which loads `geometry.jai`, `camera.jai` and
`materials.jai`. The root is destroyed before the native window owner. Persistent GPU resources are
root-owned; the sphere's temporary CPU arrays are released after upload. One owned reflection snapshot
is loaded at scene creation, reused for every surface-format variant and released at scene teardown.
Editing WGSL therefore requires a deliberate scene reload, not a format rebuild.

## Canonical shaders and staging

The editable shaders remain in
[`examples/assets/metals/vertex.wgsl`](../../examples/assets/metals/vertex.wgsl) and
[`examples/assets/metals/steel.wgsl`](../../examples/assets/metals/steel.wgsl), in that order. Do not edit the
staged copies. `tools/run_tests.ps1` stages them automatically; to build manually from the repository
root in PowerShell:

```powershell
New-Item -ItemType Directory -Force .build/assets/metals | Out-Null
Copy-Item examples/assets/metals/vertex.wgsl .build/assets/metals/vertex.wgsl -Force
Copy-Item examples/assets/metals/steel.wgsl  .build/assets/metals/steel.wgsl  -Force
# The pane renderer loads the shared MicroUI shader (staged with all assets by
# tools/run_tests.ps1; copy the whole tree for a manual build):
Copy-Item -Recurse examples/assets/microui .build/assets/microui -Force

jaic -check      -import_dir modules examples/metals/main.jai
jaic -check      -import_dir modules examples/metals/smoke.jai
jaic -check -no_dce -import_dir modules examples/metals/main.jai
jaic -check -no_dce -import_dir modules examples/metals/smoke.jai

jaic -import_dir modules examples/metals/main.jai  -exe .build/metals.exe
jaic -import_dir modules examples/metals/smoke.jai -exe .build/metals_smoke.exe

./.build/metals.exe --frames 120
./.build/metals_smoke.exe
./.build/metals_smoke.exe --png .build/metals.png

jaic -o -import_dir modules examples/metals/smoke.jai -exe .build/metals_smoke_release.exe
./.build/metals_smoke_release.exe
```

Asset lookup is executable-relative, so the smoke also works from another directory:

```powershell
Push-Location .build/tmp
& ../metals_smoke.exe
Pop-Location
```

A missing or empty staged WGSL file fails with its asset path. `specular.wgsl` is intentionally not
loaded: upstream `main.ts` does not use it.

### Browser WebAssembly build

The browser uses the same Jai material controls and sphere renderer as the
native example. [Microui_WGPU](../../modules/Microui_WGPU) routes panel
declarations to Tweakpane. The build stages the vertex and steel shaders
and bundles the [shared browser host](../../wasm-project/shared/README.md).
It requires Jacket 0.47.0, LLD, Node.js and npm.

```sh
./wasm-project/metals/build.sh
npm --prefix wasm-project/metals start
```

Open `http://127.0.0.1:8083` in a browser supporting WebGPU and WebAssembly
JSPI. Click either swatch to open its RGB picker or enter `#RRGGBB` directly.
The five material sliders remain numeric. Click the pane
title to collapse it. With canvas focus, use Up/Down to select a control,
Left/Right to adjust it, W to reopen the panel, and Escape to exit.

## Saving a material

Click **Save** in the Steel material panel to write both colors and all five
numbers. Look for **Saved** or **Save failed** below the button. The next
launch or page reload reads `material.json` before the first frame. Missing
or invalid presets leave the built-in defaults intact. Edits stay in memory
until you click Save.

The build script installs the Express dependencies. The local server serves
the site and handles GET and POST at `/material.json`. It keeps the file in
`wasm-project/metals/`, outside the build output. Use `PORT` to change the
listening port. This is a single shared preset for local development. A
plain static server cannot save changes.

Native runs write `material.json` in the working directory. To share the
browser preset, launch the native executable from `wasm-project/metals/`
with its shader assets staged beside the executable. Jacket's asset loader
also checks beside the executable if the working directory has no preset.

Run `npm --prefix wasm-project/metals test` for endpoint and transport
checks. The [browser smoke test](../../wasm-project/shared/README.md)
uses temporary storage and verifies save and reload without touching your preset.

## Controls

The **Steel material** pane sits expanded in the top-right corner (it re-anchors on resize and
scrolls when the window is short). Each color row has three RGB byte sliders and an opaque swatch.
Five numeric sliders and their number boxes cover the other material parameters. Pointer drags
land in the same frame's uniform. **Up/Down** select a control.
**Left/Right** decrement/increment it by one step. **Escape** or closing the window quits. Key
auto-repeat is ignored, so each adjustment is one tap. Selection wraps and values clamp at these
limits: the pane sliders use the same ranges and steps (colors normalize byte/255 at the material
boundary, so a startup or idle frame keeps the exact defaults below and writes no Steel uniform):

| Selection | Default | Range | Step |
| --- | ---: | ---: | ---: |
| Base R / G / B | 0.48 / 0.53 / 0.58 | 0–1 | 0.01 |
| Scratch R / G / B | 0.25 / 0.28 / 0.31 | 0–1 | 0.01 |
| Scratch scale | 30 | 5–80 | 1 |
| Scratch width | 0.06 | 0–0.15 | 0.005 |
| Specular | 0.75 | 0–2 | 0.05 |
| Shininess | 32 | 2–128 | 1 |
| Relief | 0.001 | 0–0.01 | 0.0005 |

Both colour alphas stay at 1. Scratch width and relief are independent: width zero removes the
scratch height/colour pattern; relief zero keeps scratch colour but removes its normal perturbation.

## Scene and rendering

- Sphere: 1,225 vertices, 6,912 `u16` indices, one interleaved position/normal stream.
- Camera: `(0, 0, 3.8)` looking at the origin, Y up; 60° vertical perspective, near/far 0.1/100.
  The view is computed once; projection and view-projection refresh only when drawable dimensions change.
- Model: identity rotated about X by `time * 0.15`, then about Y by `time * 0.5`.
- Matrices: column-major `WGPU_Matrix.Mat4`, uploaded without transposition.
- Uploads: one 144-byte scene write per drawable frame. Steel adds one 80-byte write only when the
  material value changes; its cached value is marked current only after a successful upload.
- Groups: one typed resource record binds `uni` and `steel`; `withBindGroups` validates and publishes
  the complete sparse collection while retaining the prepared vertex/index state.
- Pipeline: triangle list, back-face culled, `Depth24Plus`, depth writes, `.Less`, one sample.
- Clear: RGBA `(0.06, 0.06, 0.08, 1)`; depth clear 1. One indexed draw and one submit/present per
  frame, with the pane encoded as a second load/store pass in the same submission (`drawMany` over
  a two-entry batch; an empty overlay keeps the one-pass scene frame). Resize recreates depth,
  zero-size frames suspend, and surface-format recovery stages the reflected scene bundle and the
  MicroUI pipeline together, validates both, then publishes them while reusing the shader
  snapshot, mesh and uniform handles.
- Diagnostics: setup, resize, rebuild and smoke draws use validation scopes. Interactive draws rely on
  `Example_Support.request_device`'s uncaptured-error logger and device-loss callback, then drain
  WebGPU events once per frame.

The smoke fixes size, camera, time and material, reads back RGBA pixels, checks clear corners, a
centred silhouette and lit/dark variation, then checks a second pose/material and independent
width-zero/relief-zero frames. It also renders at 256 × 256 after depth recreation, rebuilds for
BGRA8Unorm and back to RGBA8Unorm, forces a failed rebuild to verify stale handles are cleared,
recovers with a valid pipeline, checks stable debug ledger counts and exits nonzero on any memory
debugger leak. The schema-mismatch and invalid-colour-format diagnostics printed by the forced failure
cases are expected. Comparisons are tolerant pixel-region checks rather than a cross-driver hash.

The pane checks render at 800 × 480 with a fixed pose: all seven labels lit inside the top-right
pane, pixels outside the pane identical to the scene-only frame, and zero Steel writes at startup
and idle. Ordered pointer drags on both color rows (held across rendered frames, move+release in
one batch, capture loss and a fresh drag) and on all five numeric sliders verify
byte/slot values, the matching material fields and visible sphere changes outside the pane; the
width-zero/relief-zero independence is rechecked through the pane sliders. A small-window frame
checks pane clamping and wheel scrolling, a zero-extent frame suspends without writing, and a
combined scene+UI format rebuild round trip (with a failed candidate that keeps the previous
pipelines drawing) checks stable ledger counts.

## Measured call counts

On the 1280 × 720 Vulkan window, 30 unchanged frames reported:

```text
shader files 2, parses 1
scene writes 30 / 4320 bytes; steel writes 0 / 0 bytes
validation scopes 3 (scene setup, pane creation and initial depth)
draws 30, submissions 30, presents 30, overlay passes 30
```

The headless smoke (110 checks) reported one parse, 47 scene writes (6768 bytes), 36 steel writes
(2880 bytes), 39 pane overlay passes, 47 offscreen draws/draw-submissions and no presents (readback
copy submissions are not included), and 22 validation scopes. Its checks assert one scene write and
no steel write for an unchanged frame, plus one 80-byte steel write for a material edit. Format
rebuilds leave the two-file/one-parse counters unchanged.
