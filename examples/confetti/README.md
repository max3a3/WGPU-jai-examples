# Confetti

GPU confetti in the style of the TypeGPU reference (`ts-reference/confetti.ts`), built on the
module in `modules/T_WGPU/`.

Each of the 200 particles has static geometry (colour, tilt, angle) fetched as one instanced vertex
stream, and live data (position, velocity, seed) in a mutable storage allocation. A compute pass
advances the positions in that allocation; the render pipeline fetches the same allocation as a
second instance stream, using the encoded storage stride (24 bytes) rather than the 20-byte host
record layout.

The example is split into a shared `confetti.jai`, a windowed `main.jai` and an offscreen
`smoke.jai`. Both entry files `#load "confetti.jai"`, and each has its own `main`.

The windowed entry point uses [Example_Support](../../modules/Example_Support/module.jai)
for native window and device setup. The frame loop and scene updates are in the example.

## Build and run

From the repository root:

```sh
jaic -check -import_dir modules examples/confetti/main.jai
jaic -check -import_dir modules examples/confetti/smoke.jai
jaic -check -no_dce -import_dir modules examples/confetti/main.jai
jaic -check -no_dce -import_dir modules examples/confetti/smoke.jai

jaic -import_dir modules examples/confetti/main.jai  -exe .build/confetti.exe
jaic -import_dir modules examples/confetti/smoke.jai -exe .build/confetti_smoke.exe

./.build/confetti.exe                 # window until Escape or close; Space or a left click drops a fresh batch
./.build/confetti.exe --frames 600
./.build/confetti_smoke.exe           # offscreen checks
./.build/confetti_smoke.exe --png .build/confetti.png
```

`--frames N` draws and presents exactly N frames. Particles start above the view and fall in, so
the first second is mostly empty.

`confetti_smoke.exe` runs 35 checks (36 with `--png`) and exits 0 or 1. It also reports Jai heap
leaks and fails if any allocation survives shutdown.

## Call shape

```jai
confetti, ok := create_confetti(*root, format, seed);

// Per frame: write uniforms and update the storage array, then draw.
if !randomize_positions(*confetti, *root) return false; // Space or a left click
if !update_confetti(*confetti, *root, delta_ms, elapsed_ms) return false; // writes time/delta, dispatches
outcome := draw_confetti(*confetti, *canvas, *root, width, height);      // 4 vertices, 200 instances
```

Inside `create_confetti`:

```jai
particles, ok := tgpu.createMutable(*root, ParticleData, PARTICLE_AMOUNT, extra_usage = .Vertex);
ok = tgpu.write(*root, particles, values); // packs 20-byte records into a 24-byte storage stride

// The update function is plain WGSL; the module generates the entry point and its guard.
// COMPUTE_WGSL: fn update(index: u32) { ... uses particles, time and delta_time ... }
compute_pipeline, ok := tgpu.createGuardedComputePipeline(*root, COMPUTE_WGSL, "update", confetti);

geometry := tgpu.vertexLayout(ParticleGeometry, .Instance);
data := tgpu.storageVertexLayout(ParticleData, .Instance);

pipeline, ok := tgpu.createRenderPipeline(*root, .{
    // color, tilt and angle at locations 0-2; position as `center` at location 3.
    inputs = .[tgpu.attribs(geometry), tgpu.attrib(data, "position", as_name = "center")],
    vertex = tgpu.vertexFn(RENDER_VERTEX_WGSL,
                           uniforms = .[tgpu.capture("aspect", aspect)]),
    fragment = tgpu.fragmentFn(RENDER_FRAGMENT_WGSL),
    targets = .{ format = format },
});

// Each concrete allocation is supplied once; bindings match streams by layout, in any order.
draw_state, ok := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
    .{ layout = geometry, buffer = confetti.geometry_buffer },
    .{ layout = data, buffer = confetti.particles.buffer },
]);
```

The vertex shader declares `fn main(input: VertexInput, @builtin(vertex_index) index: u32)`
and reads `input.color`, `input.tilt`, `input.angle` and `input.center`; the pipeline generates the
struct from the two selections.

## What is exercised

- `createMutable` allocation with vertex usage, typed packed writes and resets.
- Reflected compute captures: the source's free names select `particles`, `time` and `delta_time`
  from the confetti struct (the unused `aspect` is ignored), and the module emits their
  `struct ParticleData` / `var<storage, read_write>` / uniform declarations.
- A guarded compute pipeline that wraps `update(index: u32)` in a 64-wide entry point with a
  private count uniform; `dispatchThreads(pipeline, 200)` launches four workgroups and only
  indices 0-199 run the update.
- One storage allocation used both as a compute binding and as a 200-instance vertex stream.
- Triangle-strip topology: each particle is four strip vertices instead of a six-vertex triangle
  list, selected through the pipeline's `topology` option (which defaults to `.TriangleList`).
- Vertex input selections: one host layout supplies all geometry fields, the storage layout
  supplies only `position` renamed to `center`. Slots, shader locations and the generated
  `VertexInput` struct all come from that one selection list; each allocation is bound once with
  `bindVertexBuffers`.
- Windowed presentation, resize handling and Space-to-reset; the smoke checks the same compute and
  render path offscreen by reading back particles and pixels.

## Smoke checks

- Zero initialization is covered by the Jacket storage tests; the smoke focuses on mutation and
  rendering.
- A deterministic 20 x 10 grid draws about 3000 pixels, mostly filling the frame; the corner stays
  transparent black and every drawn pixel is an opaque palette colour.
- After a compute dispatch with zero velocity and zero time, the first, second and last particle
  positions advance by exactly the sway term (`0.002` in y), while velocity and seed are unchanged.
- A reset writes new falling particles above the view; after 90 simulated frames they have fallen
  into frame and still render as palette colours.
- No WebGPU validation errors, no Jai heap leaks.

## Module limits

- Writable storage is compute-only. The vertex stage reads the same allocation through a vertex
  stream instead.
- Storage captures support fixed-length arrays of structs with `f32`, fixed `f32` arrays and Math
  vectors. Slices, dynamic arrays and other field types are rejected with a field-specific
  message.
- `createGuardedComputePipeline` takes a constant source and entry name and a pointer to a struct
  of typed bindings. It scans WGSL identifiers at compile time, so computed shader text,
  shader-declared globals and aliases still need the explicit `capture` API.
- Deleting or renaming a resource field now changes the capture list automatically; a WGSL reference
  to a non-binding member fails specialization with the member's name.
