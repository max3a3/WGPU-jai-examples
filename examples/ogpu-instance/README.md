# OGPU Instancing Picking

The native port of [InstancingPicking.js](../../ts-reference/ogpu/examples/instancingpicking/InstancingPicking.js):
20 animated size-0.2 cubes drawn as one indexed instanced draw. Each frame a compute pass casts the
cursor ray against every instance and writes a 0/1 hit flag; the render vertex shader reads the same
buffer and mixes the cyan base colour with the normals palette for hits.

`instances.wgsl` and `picking.wgsl` are byte-for-byte upstream. OGPU appends its staged engine block
to the render shader only; the compute source compiles as-is.

## Build and run

Run these PowerShell commands from the repository root:

```powershell
New-Item -ItemType Directory -Force .build/assets/ogpu/instancingpicking | Out-Null
Copy-Item examples/assets/ogpu/engine.wgsl .build/assets/ogpu/engine.wgsl
Copy-Item examples/assets/ogpu/instancingpicking/instances.wgsl .build/assets/ogpu/instancingpicking/instances.wgsl
Copy-Item examples/assets/ogpu/instancingpicking/picking.wgsl .build/assets/ogpu/instancingpicking/picking.wgsl
jaic -import_dir modules examples/ogpu-instance/main.jai -exe .build/ogpu_instance.exe
jaic -import_dir modules examples/ogpu-instance/smoke.jai -exe .build/ogpu_instance_smoke.exe
./.build/ogpu_instance.exe --frames 30
./.build/ogpu_instance_smoke.exe
```

Omit `--frames` for an interactive run; Escape or window close exits. Assets resolve from the
working directory or beside the executable through `Extensions/Assets`. The runner stages the whole
`examples/assets` tree.

## Client mapping and ownership

`main.jai` owns the native window/device/queue lifetime, polls once per loop, consumes the input
batch, refreshes the physical drawable size, supplies monotonic engine time and counts successful
frames. `instancing-picking.jai` keeps the upstream procedure order:

| Upstream | Jai operation order |
| --- | --- |
| `init()` | Renderer and opaque white clear; 15-degree camera at `(0, 0, 15)`; Orbit; root; 20 offset/random records; Box with `.Instance` streams at locations 3/4; storage views; compute kernel; mesh and `hits` group; initial `handle_resize` |
| `handleMove()` | Client-local cursor pixels; NDC is recomputed from the current client extent inside the frame callback |
| `update()` | One frame call: the renderer prepares the camera, the pre-render callback recasts, uploads the 32-byte pick uniform and dispatches one compute pass, then the scene pass draws and `orbit.update()` runs after a successful frame |
| `handleResize()` | Current physical width/height; aspect and projection only when the extent changes; matching depth attachment |

`Instancing_Picking` must stay at a stable address: camera/Orbit, mesh/geometry/shader, the borrowed
instance-stream views and the compute kernel all point at its members.

`ogpu.Renderer` stays the frame owner. `renderer_render_scene`/`renderer_frame` accept a
`Pre_Render_Callback` that runs on the frame encoder after scene preparation and before the render
pass. The example opens a compute pass there, dispatches the kernel and ends it, so the renderer
submits compute, the 20-instance draw and its uniform uploads together. A callback failure discards
the encoder without submit or present. The renderer increments `passes`/`submits`/`presents`; the
kernel counts its own `dispatches` and the client counts its `pick_uploads`. A skipped acquire
never reaches the callback, so it costs no upload or dispatch.

Cursor and extent share units. `main.jai` measures the client rect (`get_dimensions(window, false)`)
and passes it to `handle_client_size`; pointer events, `cursor_ndc` and Orbit use that client
extent, while projection aspect and render/depth attachments use the physical drawable. An offscreen
`update(client, target)` uses the target extent, so the cursor is in target pixels.

Geometry owns the five attribute buffers and the index buffer. The two immutable instance streams
are created with `.Vertex | .Storage | .CopyDst` and borrowed as `Storage_Buffer` views for the pick
kernel; `destroy_storage_buffer` releases only the caller-owned 80-byte `hits` buffer. Teardown
destroys the mesh and its bind group first, then the compute kernel/groups, cached pipelines,
shader, geometry (which releases the borrowed streams), the hits/uniform buffers, the scene/camera
and finally the renderer. The native window owner closes last.

## Controls and native differences

- Primary drag orbits; Shift + primary or middle drag pans; wheel dollies. A touch or pen contact
  rotates. Focus/capture loss clears the drag. Hover picking runs without a button held and is
  recast every frame, so a stationary cursor follows an easing camera. The gesture belongs to the
  button that started it: pressing or releasing the unused right button does not end a primary drag.
- Ordered Windows pointer events, capture, release and focus loss come from `Example_Support`.
  Multi-contact pinch/pan is not implemented.
- The upstream `Math.random` ordering is preserved per instance (offset xyz, then random xyz, both
  with a zero w lane) but uses a local seeded generator; interactive runs seed from the monotonic
  clock.
- Picking ignores the animated per-instance rotation and tests an axis-aligned box of half-extent
  0.1 at the instance offset with the `0.9 + random.y * 0.2` scale, exactly as upstream.

## Verification

The smoke builds the same client with fixed instance records and checks:

- the Box has 24 vertices, 36 `u16` indices, five streams (0–2 vertex, 3–4 instance), instance
  count 20, and a layout key distinct from an ordinary box; mismatched instance counts are rejected,
  and so is a fixture pair that is neither empty nor exactly 20 records;
- an off-screen ordinary box is culled, while a box with a one-instance stream at the same place is
  not: the bypass follows the presence of an instance stream, not the draw count;
- the staged render shader reflects locations 0–4 and binds `hits` as vertex read-only storage in
  group 0 only; the compute kernel's group holds one uniform plus two read-only and one read-write
  compute-visible storage binding, and the borrowed inputs are the geometry's own allocations;
- a live kernel refuses a second `init` without losing its handles and can be re-initialized after
  `destroy`; a two-writer compute fixture with both names on one buffer is rejected;
- a GPU readback of the 80-byte `hits` buffer agrees with an independent CPU slab test for fixed
  rays: misses, two overlapping hits, scaled hits/misses, an origin inside a box, and parallel rays
  inside and outside the slab;
- `cursor_ndc` maps the client centre to `(0, 0)` and its corner to `(-1, 1)` at both 1× and 2×
  extents, and reports an invalid extent;
- a hit frame paints the centre with the normals palette while a subsequent miss frame returns the
  cyan base colour and clears the earlier flags; moving the camera with a stationary cursor recasts
  and clears the flags without a move event;
- a primary drag survives an unrelated right press/release and a detached move after focus loss does
  not orbit;
- a null offscreen target and an injected callback failure both return `FAILED` without submit or
  present;
- each successful frame adds exactly one pass, submit, dispatch and pick upload and no present;
  suspended frames add nothing; resizing replaces the depth attachment and keeps the instance
  streams, hit buffer, mesh group and kernel pipeline.

An exact parallel boundary ray (`x = +half * scale`) is probed separately. The upstream
inverse-direction arithmetic can produce `0 * infinity`, so the GPU and the CPU oracle may disagree
there; the smoke records the pair and requires a valid 0/1 flag rather than parity.

The windowed run prints `drew N frames, N passes, N picks, N submits, N presents`. A finite 30-frame
run is part of `tools/run_tests.ps1 -Windowed`.

## Resource and API differences

- The JS client allocates duplicate offset/random storage buffers; the native path borrows the two
  geometry streams instead.
- `ComputeShader` becomes `OGPU.Compute_Kernel`: one named entry, group 0 only, direct dispatch into
  a caller-open pass. The kernel owns its module, pipeline and configured group and borrows the
  bound resources and the layout cache. Hot reload, timestamps, indirect dispatch and generic
  textures are out of scope.
- TypeGPU reflection gains an opt-in storage interface (`selectWGSLInterfaces(..., allow_storage)`
  and `selectWGSLComputeInterfaces`) for runtime `array<f32>`/`array<vec4f>`; the default remains
  uniform-only.
- Geometry may step attributes per instance. The layout key and bind group key now distinguish step
  mode, stream order and native buffer type. Any geometry with an instance stream bypasses the
  base-geometry sphere in the render queue, matching upstream even for a single instance.

See [the delivery session](../../sessions/session-ogpu-instance.md) for the gate results.
