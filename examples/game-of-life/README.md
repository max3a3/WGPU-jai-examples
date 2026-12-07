# Bitpacked Game of Life

A native Jai/WebGPU port of [`ts-reference/game-of-life.ts`](../../ts-reference/game-of-life.ts).
The default 1024 × 1024 world stores 32 horizontal cells in each `r32uint` texel, so one
generation updates 32,768 packed words on the GPU. Two textures ping-pong; the fragment stage
reads the displayed texture directly with integer `textureLoad` calls.

## Run

```powershell
jaic -import_dir modules examples/game-of-life/main.jai -exe .build/game_of_life.exe
.build/game_of_life.exe --frames 30
```

- Left drag paints a random stroke.
- Wheel up zooms in and wheel down zooms out in 0.3 steps, clamped to 1–32.
- Right-click toggles pointer-follow lock; returning to 1× unlocks it.
- One-finger touch draws at 1× and pans while zoomed.
- Escape or closing the window quits.

The current native pointer pump exposes one active pointer. Two-finger pinch and zoomed
two-finger midpoint painting from the browser reference are therefore not implemented; the input
state and CPU tests cover the supported one-finger behavior instead.

## File map

| File | Responsibility |
| --- | --- |
| `game_of_life.jai` | Constants, inferred uniform record and resource records, persistent resources, inline layout descriptors, capture-inferred pipelines, immediate dispatches, paint/step/draw operations |
| `shaders.jai` | Static hash, brush/display helpers, init/step/paint kernels and display fragment, composed at compile time |
| `input.jai` | DPI-aware centered-square mapping, zoom/lock state, absolute strokes and one-finger touch |
| `oracle.jai` | Independent unpacked toroidal B3/S23 oracle, wrapping hash, packing and brush fixtures |
| `main.jai` | Native owner/context, one event poll per frame, resize/format recovery, frame order and teardown |
| `smoke.jai` | Headless orchestration and memory-leak report |
| `smoke_support.jai` | Fixture uploads, stroke records, packed-row readback and offscreen presentation |
| `smoke_checks.jai` | Exact parity, painting/seed order, display pixels, buffer identity and ledger checks |
| `smoke_rejections.jai` | Capture-set diagnostics, record-group, format/access/usage/sampler/alias/foreign/released-resource rejection checks |

## TypeGPU API mapping

| TypeScript | Jai |
| --- | --- |
| `root.createUniform(d.u32, value)` | `createUniform(root, u32, value)` and `write(uniform, value)` |
| `ZoomParams` / `BrushStroke` records | `createUniform(root, T, value, name)` infers the 16 / 24-byte record; no hand-written offsets |
| `root.createSampler({...})` | `createSampler(root, Sampler_Options)` with the nearest defaults and repeat U/V |
| `tgpu.bindGroupLayout` / `root.createBindGroup` | `bindGroupLayout` / `createBindGroup(root, layout, record)` from `GOL_Compute_Resources` and `GOL_Display_Resources` |
| `createTexture(...).$usage('storage', 'sampled')` | Two persistent 32 × 1024 `R32Uint` textures with `.StorageBinding | .TextureBinding` |
| Three compute callbacks | Static `randomInit`, `bitpackedStep` and `paintStroke` entries with shared group 0 and inferred uniforms in generated group 1 |
| `common.fullScreenTriangle` | `tgpu.fullScreenTriangle()` |
| Canvas colour attachment and `.draw(3)` | `withPipelineGroup`, centered viewport, `withColorAttachment` and `draw(target, 3)` |

Each stage borrows the same `GOL_Uniforms` record; the module scans the composed source and
captures only the members it names: init `game_size, seed`, step `game_size`, paint
`game_size, seed, stroke`, display `game_size, zoom`.

The external sampler entry key remains `sampler`. Its generated WGSL identifier is `tgpu_sampler`,
because `sampler` is also a WGSL type name and would otherwise declare itself recursively.

## Frame order and parity

Startup writes the monotonic-millisecond seed and dispatches init with compute group 0. `even`
stays zero, so display group 1 shows texture B.

Each frame performs exactly this order:

1. Write zoom.
2. If a stroke endpoint exists, write the previous-to-current segment and submit paint with the
   tentative flipped parity.
3. Write the new step seed.
4. Submit one step with the tentative flipped parity.
5. Draw display group `1 - even` and present once.

Parity is published only after a successful submission. Paint is submitted before the step seed
write, so random paint sees the preceding seed. A resize/redraw or surface-format rebuild never
advances the simulation or flips parity.

## Native presentation and capability notes

The browser keeps a square drawing buffer and uses CSS `object-fit: contain`. The native window
keeps its full surface, requests opaque composition, clears the letterbox to opaque black and fits the square viewport to the shorter window edge.
Pointer/client coordinates are scaled into framebuffer pixels before applying the same centered
square mapping, covering Win32, X11 and Cocoa DPI differences.

The installed wgpu-native runtime successfully compiled and drew a fragment shader loading
`texture_storage_2d<r32uint, read>` with no optional feature request. Its direct
`wgpuInstanceHasWGSLLanguageFeature` query aborts as unimplemented, so the module and smoke use
validation-scoped shader/pipeline/draw checks as the capability proof rather than calling that
query. The observed adapter was an NVIDIA GeForce RTX 3060 using Vulkan.

Interactive setup performs no texture uploads, staging allocations, vertex-buffer creation or
per-frame pipeline/group creation. Fixture-only textures add `.CopySrc | .CopyDst`; readback strips
the 256-byte staging-row padding.

## Verify

```powershell
jaic -check -import_dir modules examples/game-of-life/main.jai
jaic -check -no_dce -import_dir modules examples/game-of-life/main.jai
jaic -check -import_dir modules examples/game-of-life/smoke.jai
jaic -check -no_dce -import_dir modules examples/game-of-life/smoke.jai
jaic -import_dir modules examples/game-of-life/smoke.jai -exe .build/game_of_life_smoke.exe
.build/game_of_life_smoke.exe
jaic -o -import_dir modules examples/game-of-life/smoke.jai -exe .build/game_of_life_smoke_release.exe
.build/game_of_life_smoke_release.exe
jacket test --no-doc -- -import_dir modules
powershell -NoProfile -File tools/run_tests.ps1 -Windowed -Release
```

The 96-cell smoke covers fixed-seed initialization, several exact generations, empty/block/
bit-boundary/seam/wrap fixtures, partial workgroups, add/delete/random paint, stationary and
segment strokes, old-seed paint ordering, parity, RGBA8/BGRA8 display, zoom/minimap, opaque
bars, aliases, release/foreign-root failures, the exact per-stage capture sets, record-group and
handle-write rejections, uniform/texture identity across the format rebuild, flat debug ledgers and
zero leaked allocations. A separate default-width init compares all 32,768 words and exercises
128-byte packed-row readback. `-Windowed` runs debug windows; `-Release` builds release smokes. A
release-window run is a separate manual gate.
