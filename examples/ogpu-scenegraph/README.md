# OGPU SceneGraph

The native port of [SceneGraph.js](../../ts-reference/ogpu/examples/scenegraph/SceneGraph.js): a
radius-0.15 Sphere and size-0.3 Box shared by 51 parented meshes, one shader, a 35-degree camera at
(0, 1, 7), per-update Euler animation, and damped Orbit controls. The scene uses the upstream default
Back culling with CCW front faces. Debug primitive creation checks outward winding and separates the
sphere's 48 degenerate pole triangles from its 528 nondegenerate triangles; Box has 12 outward triangles.

## Build and run

Run these PowerShell commands from the repository root:

```powershell
New-Item -ItemType Directory -Force .build/assets/ogpu | Out-Null
Copy-Item examples/assets/ogpu/engine.wgsl .build/assets/ogpu/engine.wgsl
Copy-Item examples/assets/ogpu/scenegraph.wgsl .build/assets/ogpu/scenegraph.wgsl
jaic -import_dir modules examples/ogpu-scenegraph/main.jai -exe .build/ogpu_scenegraph.exe
jaic -import_dir modules examples/ogpu-scenegraph/smoke.jai -exe .build/ogpu_scenegraph_smoke.exe
./.build/ogpu_scenegraph.exe --frames 30
./.build/ogpu_scenegraph_smoke.exe
```

Omit `--frames` for an interactive run; Escape or window close exits. The shaders load from the
working directory or beside the executable through `Extensions/Assets`. The standalone
`scenegraph.wgsl` is byte-for-byte upstream, including its validator comment; its matrix association,
lighting and fog equations are unchanged. Its validator comment still describes the upstream tree.
The runner stages both shaders from `examples/assets/ogpu`.

```powershell
jaic -o -import_dir modules examples/ogpu-scenegraph/smoke.jai -exe .build/ogpu_scenegraph_smoke_release.exe
./.build/ogpu_scenegraph_smoke_release.exe
powershell -NoProfile -File tools/run_tests.ps1 -Release -Windowed
```

## Client mapping and ownership

`main.jai` owns native window/device/queue lifetime, polls once per loop, consumes the batch, refreshes
the physical drawable size, supplies monotonic engine time, drains callbacks even on skipped frames,
and counts successful frames. `scenegraph.jai` keeps the upstream procedure order:

| Upstream | Jai operation order |
| --- | --- |
| `init()` | Renderer and white clear; camera/look-at/Orbit; root; Sphere then Box; external shader; root sphere then 50 random shapes; initial `handle_resize` |
| `update()` | Direct Y, X, Z Euler increments in creation order, then one scene render and `update_orbit` |
| `handleResize()` | Current physical width/height; aspect and projection; matching depth attachment |

`Scene_Graph` must remain at a stable address: camera/Orbit, mesh/geometry/shader and engine-slot links
borrow its members. Main and smoke call the same `init`, `update`, and `handle_resize`; the optional
offscreen target only selects the final render call. An unusable extent preserves projection and
consumes no animation or Orbit step. A skipped surface acquisition restores local rotations, so only
successful updates advance the fixture. Input deltas wait until the next successful update.
OGPU synchronizes the quaternion when it updates each transform matrix.

`renderer_refresh` is the checked surface boundary before projection preparation; `renderer_frame`
rechecks without another native poll. A changed format returns `REBUILD_REQUIRED`; main acknowledges
`renderer_surface_rebuild_complete` before retrying. Resize keeps topology, geometry buffers, shader,
random state and warm pipeline/group/buffer versions. Offscreen updates have one pass/submit and zero
presents; surface updates have one pass/submit/present.

Every exit uses partial-safe `deinit`: reverse mesh destruction, root/camera detachment, cached pipeline
release, shader and geometry release, renderer release, then native queue/device/window owners. Mesh
labels are copied by OGPU. The queue returned by `wgpuDeviceGetQueue` owns a reference, following the
installed WebGPU headless/window fixtures; main and smoke release it explicitly. Basic's leak report
covers host allocations; scoped WebGPU validation and frame/resource counters cover GPU behavior,
without claiming a native handle leak report.

## Controls and native differences

- Left drag: orbit; middle drag: dolly; right drag: pan; wheel up/down: dolly in/out.
- Defaults match Orbit.js: ease 0.25, inertia 0.85, rotation speed 0.1, zoom speed 1, pan speed 0.1.
- Ordered Windows pointer coordinates, wheel events, capture, release and focus loss come from
  `Example_Support`. Wheel input during a pan/dolly drag is ignored as upstream specifies.
- One touch/pen contact rotates. Multi-contact pinch/pan is not implemented; shared native input
  tracks one active contact. Non-Windows pointer backends retain their existing sampled-input limits.
- Browser DOM listeners, the delayed 150 ms resize timer and renderer callbacks become an explicit
  native loop and immediate initial resize. Native `init` is synchronous and returns a checked result.
- Random calls keep the upstream distribution/order, but use a local seeded generator for smoke;
  interactive runs seed from the monotonic clock. There is no cross-language Math.random seed contract.
- OGPU Orbit currently covers perspective dolly controls used here; automatic rotation, orthographic
  zoom and browser event registration are outside this slice.

## Verification and reference comparison

The scene smoke checks 51 meshes plus a root, two geometry identities, one shader, copied labels,
earlier-parent links, independent world products after 13 steps, shader locations/normal demand,
engine block sizes, opaque background, lit/fogged silhouettes and motion. A fixed nested fixture uses
both geometries with Back culling, near/far overlap, calculated lighting/fog pixels, and a scaled
normal matrix checked against an inverse transpose. Wide/tall/restored targets exercise first-frame
projection/depth, stable resources, suspension and resumption. Leaf removal renders siblings; missing
shader and debug-only partial mesh failure use the same cleanup. The original 23 clear/depth/recovery
checks live in `smoke_renderer.jai`. Both profiles report zero host leaks.

The smoke writes `ogpu_scenegraph_smoke.png` and `ogpu_scenegraph_fixture.bin` beside its executable.
The latter injects identical records into the actual upstream SceneGraph client with native-free GPU
stubs; its Camera, Transform, Orbit and math remain the vendored implementations:

```powershell
node tools/compare_ogpu_scenegraph.mjs
```

This optional comparison uses Node 24's `registerHooks` and the sibling `typegpu-samples` checkout's
already-installed wgpu-matrix 3.4.2. It adds no package dependency. All 51 world matrices agree within
4.77e-7 after 13 steps; the script also prints actual upstream Orbit anchors used by Jacket's CPU test.
Native input fixtures cover middle drag, release, capture/focus loss, and phantom-drag prevention.

See [the delivery handoff](../../sessions/session-ogpu-scenegraph.md) for gate results and native
inspection. Wider OGPU features remain deferred: transparent/UI draws, other primitives, instancing,
multiple colour targets/MSAA, user textures/storage, hot reload, bundles and device-loss scene rebuild.
