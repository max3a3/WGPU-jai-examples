# Triangle — TypeGPU milestones 1–4

The application from `plan/1-render-triangle.md`, `plan/2-programmatic-uniforms.md`,
`plan/3-canvas-context.md` and `plan/4-separate-smoke-test.md`, built on the module in
`modules/T_WGPU/`.

The example is split into a shared `triangle.jai`, a windowed `main.jai` and an offscreen
`smoke.jai`. Both entry files `#load "triangle.jai"`, and each has its own `main`, so they build as
separate executables.

Setup creates a window, surface, compatible adapter, device and root. `configureContext` owns the
surface configuration and exposes the actual format. The triangle pipeline captures its aspect
`f32` in the vertex stage and its tint `vec4f` in the fragment stage; both live in one generated
bind group at index 0, and a prepared draw state binds only the vertex buffer. The vertex buffer comes from `createVertexBuffer`, so the pipeline
derives the stride, native fetch descriptors and a generated WGSL `VertexInput` struct from the
`Vertex` declaration; the vertex shader only reads `input.position` and `input.color`. Each frame
refreshes the framebuffer size, writes the aspect if it changed, and makes one standalone draw call
that acquires the surface texture, clears, draws, submits and presents.

The windowed entry point uses [Example_Support](../../modules/Example_Support/module.jai)
for native window and device setup. The frame loop and scene updates are in the example.

## Build and run

The smoke executable enables Basic's memory debugger and checks for Jai heap leaks after all
run cleanup. It prints the leaked allocation and byte counts and exits 1 on leaks. Invalid
arguments exit 2 after the same leak check. Native WebGPU ownership is checked by the root
ledger tests. Debug disposal traces survive root destruction for inspection, so callers enabling
tracing free `root.trace` after its last use. The debug build accepts `--trace` and runs the
ledger assertions in smoke. See the [ledger test commands](../../tests/README.md).

From the repository root:

```sh
jaic -check -import_dir modules examples/triangle/main.jai
jaic -check -import_dir modules examples/triangle/smoke.jai
jaic -check -no_dce -import_dir modules examples/triangle/main.jai
jaic -check -no_dce -import_dir modules examples/triangle/smoke.jai

jaic -import_dir modules examples/triangle/main.jai  -exe .build/triangle.exe
jaic -import_dir modules examples/triangle/smoke.jai -exe .build/triangle_smoke.exe

./.build/triangle.exe                  # window until Escape or close
./.build/triangle.exe --frames 180     # draw 180 presented frames and exit
./.build/triangle.exe --frames 180 --trace  # print the root disposal trace on shutdown
./.build/triangle_smoke.exe            # offscreen checks, no window
./.build/triangle_smoke.exe --png .build/triangle.png
```

`triangle_smoke.exe` runs 61 checks (62 with `--png`) and exits 0 or 1:

- Resolver and bound-pipeline output: aspect is binding 0 with vertex visibility and the exact
  `@group(0) @binding(0) var<uniform> aspect: f32;` declaration; tint is binding 1 with fragment
  visibility and `@group(0) @binding(1) var<uniform> tint: vec4f;`; the generated group is at index
  0; and a shared vertex+fragment capture merges into one entry.
- Scalar uniform creation, initial upload and a second write under a WebGPU validation scope.
- Acquisition status mapping for optimal, suboptimal, occluded, timeout, outdated, lost, error and
  a success status without a texture.
- A capture backed by a second real device is rejected before pipeline creation. That rejection is
  expected and prints one TypeGPU error line.
- A plain `createRenderPipeline` without captures still builds.
- A standalone draw with only an offscreen view clears to transparent black: the corner is four
  bytes equal to `(0, 0, 0, 0)`.
- An explicit clear of `(1, 0, 1, 0.5)` gives a corner of about `(255, 0, 255, 128)`; the next
  draw without an override is transparent black again.
- Offscreen 320 × 200 and 200 × 320 both give 7200 non-background pixels and 120 × 119 bounds.
- White-tint centre about `(128, 64, 64)`; the white-to-red tint change gives about
  `(128, 0, 0)`.
- The explicit `drawToPass` entry point renders through a caller-managed pass under validation.
- Root lifetimes: empty and repeated destroy, reverse disposal order for a buffer/layout/group
  (group, then layout, then buffer), early release through a copied handle, failure atomicity for
  buffer/group/pipeline factories (including rollback of a partially built bound pipeline),
  independent roots on one device, and a constant live-record count across repeated draws.

The PNG is the last 320 × 200 red frame, with a transparent background.

## Call shape

```jai
canvas, ok := tgpu.configureContext(*root, .{
    window = app.window, surface = app.surface, adapter = app.adapter,
});

vertex_buffer, ok := tgpu.createVertexBuffer(*root, vertices);
aspect, ok := tgpu.createUniform(*root, float32, 1.0);
tint, ok := tgpu.createUniform(*root, [4] float32, float32.[1.0, 1.0, 1.0, 1.0]);

pipeline, ok := tgpu.createRenderPipeline(*root, .{
    vertex_buffer = vertex_buffer,
    vertex = tgpu.vertexFn(VERTEX_WGSL,
                           uniforms = .[tgpu.capture("aspect", aspect)]),
    fragment = tgpu.fragmentFn(FRAGMENT_WGSL,
                               uniforms = .[tgpu.capture("tint", tint)]),
    targets = .{ format = format },
});

draw_state := tgpu.withVertexBuffer(pipeline, 0, vertex_buffer);

width, height, size_status := tgpu.contextRefreshSize(*canvas, *root);
if size_status == .READY {
    if !ensure_aspect(*root, *triangle, width, height) return false;
    target := tgpu.withColorAttachment(draw_state, .{
        context = *canvas,
        clear_value = .{ 0.02, 0.02, 0.03, 1.0 },
    });
    outcome := tgpu.draw(target, 3); // .Drawn, .Skipped or .Failed
}
```

An offscreen draw uses `. { view = view }` instead of the context and leaves presentation to its
owner. The attachment defaults are `loadOp = .Clear`, `storeOp = .Store` and transparent black.

## What is exercised

- Root, buffer, explicit uniform, bind group, typed uniforms (`f32` and `vec4f`) and `write`.
- Reflection-derived vertex input: the `Vertex` struct decides the stride, offsets, native formats
  and the WGSL `VertexInput` members; both vertex shaders only name the fields they read, and a
  draw-state binding rejects a buffer of a different element type.
- Capture resolution, generated WGSL declarations, bound pipeline and `setPipeline`.
- Canvas configuration: capability query, format preference, FIFO present mode, alpha mode,
  resize reconfiguration and initially undrawable windows.
- Acquisition mapping, suboptimal reconfiguration, lost-surface format recheck, presentation, and
  frame-local resource cleanup.
- Prepared draw state with a vertex buffer and the generated capture group, plus one-call and
  caller-managed pass paths.
- Surface capability selection and presentation on resize, minimize and restore.

## Module limits for these milestones

- The root owns one reference each to the device and queue plus a creation-ordered ledger of
  buffers, bind groups, render pipelines and canvas configurations. One deferred
  `tgpu.destroy(*root)` releases all of them in reverse acquisition order, then the queue and its
  retained device reference. The application keeps its own device reference and releases it after
  the root.
- The context borrows the window, surface, adapter and device. Its record is released by root
  destruction; `release(*canvas)` is only for early disposal. An older context for the same
  surface is marked non-owning, so it cannot unconfigure a newer one.
- `Schema.stride` describes one host element, and a slice passed to `createBuffer` supplies the
  element count. Explicit uniform schemas must be 16-byte aligned with a size that is a multiple
  of 16; typed uniforms map `float32` to `f32`, `u32` to `u32` and `[4] float32` to `vec4f`.
- `createVertexBuffer` reflects its element type: `float32`, fixed `[2]`/`[3]`/`[4]` float32 arrays
  and the Math module's `Vector2`/`Vector3`/`Vector4` map to vertex formats. Other field types,
  unions, overlapping fields and non-struct vertex types are rejected with a diagnostic naming the
  type and field. A reflected pipeline prepends a generated `VertexInput` struct, and its vertex
  bindings must use a buffer of the same element type.
- Captures name read-only uniforms. One binding is assigned per distinct buffer, vertex captures
  are visited before fragment captures, and a shared capture keeps the same name and type.
- A draw state supports up to 8 explicit bind groups and 8 vertex buffers. The generated capture
  group's index is reserved by the pipeline.
- A raw offscreen texture view has no format/device wrapper, so compatibility is validated only
  where the pipeline and context provide it.
- Wrapper native fields, draw states and attachments are borrowed handles. Wrappers also store
  their root and ledger records, so a release through any copy is observed by every copy. Use
  `release` only for early disposal; root destruction is the normal cleanup path.
- `createRenderPipeline` returns a root-owned wrapper carrying the native pipeline and, when the
  stages have captures, the generated bind group. Callers needing independent native ownership must
  acquire their own reference.
