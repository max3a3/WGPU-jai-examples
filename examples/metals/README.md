# Metals — file-reflected scratched steel

A native port of [`ts-reference/metals/main.ts`](../../ts-reference/metals/main.ts): one indexed
radius-0.8 sphere, procedural scratched steel, a fixed camera and keyboard material controls. The
window and headless smoke load the same scene, reflected pipeline, uniform writes and indexed draw.

## Layout

| File | Contents |
| --- | --- |
| `geometry.jai` | CPU-only 49 × 25 UV sphere and `u16` indices, shared with the Jacket geometry tests. |
| `camera.jai` | Fixed view, size-cached projection/view-projection and per-frame model values. |
| `materials.jai` | Material defaults/ranges, native controls and the packed steel host record. |
| `metals.jai` | Owned WGSL snapshot, typed resources, reflected pipeline/groups, depth and indexed draw. |
| `main.jai` | Native window, keyboard input, frame clock, resize/suspend and surface-format recovery. |
| `smoke.jai` | Headless validation, deterministic frames, material variants, resize and rebuild checks. |
| `smoke_support.jai` | Offscreen colour/depth targets, readback and pixel helpers. |
| `smoke_checks.jai` | CPU defaults/ranges/control checks, silhouette statistics and pipeline-rebuild checks. |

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

## Controls

**Up/Down** select a control; **Left/Right** decrement/increment it by one step. **Escape** or closing
the window quits. Key auto-repeat is ignored, so each adjustment is one tap. Selection wraps and
values clamp at these limits:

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
  frame. Resize recreates depth, zero-size frames suspend, and surface-format recovery atomically
  publishes a replacement pipeline/groups/draw state while reusing the shader snapshot, mesh and
  uniform handles.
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

## Measured call counts

On the 1280 × 720 Vulkan window, 30 unchanged frames reported:

```text
shader files 2, parses 1
scene writes 30 / 4320 bytes; steel writes 0 / 0 bytes
validation scopes 2 (scene setup and initial depth)
draws 30, submissions 30, presents 30
```

The headless smoke reported one parse, seven scene writes (1008 bytes), five steel writes (400
bytes), seven offscreen draws/draw-submissions and no presents (readback copy submissions are not
included), and 16 validation scopes. Its checks assert one scene write and no
steel write for an unchanged frame, plus one 80-byte steel write for a material edit. Format rebuilds
leave the two-file/one-parse counters unchanged.
