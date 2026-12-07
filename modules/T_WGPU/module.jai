// A small TypeGPU-shaped layer over the WebGPU bindings in `Extensions/WebGPU`.
//
// It covers the first three milestones: a root over an application-owned device, buffers and
// uniforms created from explicit schemas, and bind groups whose native layout can be reused by a
// pipeline; typed uniforms that shader stages capture by name, with the resolver generating
// the WGSL declarations and the bind group for them; and a configured canvas context with a
// prepared draw state and a one-call draw that acquires, clears, draws, submits and presents.
//
// Vertex inputs can be derived from one Jai struct instead of a hand-written schema and attribute
// list: `createVertexBuffer` records the element type, and a pipeline built with
// `vertex_buffer = ...` derives the native descriptors and a WGSL `VertexInput` struct from it.
// The high-level path instead declares layout selections with `vertexLayout`/`attribs`/`attrib`;
// lowering assigns stream slots and shader locations from those, and `bindVertexBuffers` supplies
// the concrete allocations once.
//
// Mutable storage buffers add a typed read/write binding: `createMutable` allocates an element
// array, `write` packs host records into the WGSL storage layout, and naming the view in a shader
// capture emits the element struct plus a `var<storage, read_write>` array for a compute stage. The
// same allocation can also be a vertex stream through its encoded offsets and stride.
//
// Fixed `s32`/`u32` scalar arrays use `createScalarStorage`, named storage-buffer bindings and the
// blocking typed `read` wrapper. Their four-byte elements bypass reflected struct packing, and
// readback staging stays outside the persistent ledger.
//
// Guarded compute pipelines specialize a constant WGSL source against a resource struct at compile
// time: `createGuardedComputePipeline(root, SOURCE, "update", resources)` captures exactly the typed
// bindings the source names, generates the guarded 64-wide entry point and owns the pipeline, and
// `dispatchThreads(pipeline, 200)` launches any logical thread count.
//
// Explicit compute pipelines keep a static `main` entry and a shared layout. Prepared X/Y/Z
// dispatches are validated as a batch, recorded in separate passes on one encoder and submitted once;
// `dispatchWorkgroups` submits one immediate dispatch through the same validation.
//
// A struct uniform can infer its record (`createUniform(root, T, value)`), and a group can be built
// from one typed resource record whose member names are the layout keys. A pipeline stage may name
// the same record instead of a capture list: the composed source is scanned for the members it
// references and only those become the generated group.
//
// Ordered external WGSL files can be reflected without a device. `createReflectedRenderPipeline`
// compiles that exact combined source once, preserves declared group/binding slots and creates
// uniforms by shader-variable name with cached host-to-WGSL packing. This raw path is separate from
// decorated pipelines, which still generate declarations and capture groups.
//
// Textures carry a default view and can spawn more; both are root records. `writeTexture` uploads
// tightly packed RGBA8 rows, and shared layouts can bind sampled colour textures, write-only storage
// textures and filtering samplers. Render pipelines may
// declare a depth format and a multisample count, and a draw may name a depth attachment and a
// resolve target (an offscreen view or the canvas), which is how a multisampled pass is resolved.
// A stage may also require WGSL `override`s: `vertexFn`/`fragmentFn` take typed `constants`, which
// are checked and lowered to native pipeline constants at creation.
//
// Render bundles record a prepared draw state and a repeated draw sequence once, then replay it
// inside a compatible pass. The recorder shares the pass binding path, and a finished bundle is a
// root-owned resource that revalidates its pipeline, groups and vertex buffers before replay.
//
// Index buffers are typed by element: `createIndexBuffer` records the WebGPU index format
// (`.Uint16` for `u16`, `.Uint32` for `u32`), `withIndexBuffer` selects one on a draw state, and
// `frameDrawIndexed`/`drawIndexed` record indexed passes that draw the same vertices more cheaply.
//
// Every persistent resource created through the root is released by that root's single
// `destroy`. `release` remains available for early disposal and consumes the same ledger record.
// Everything is created eagerly, so the caller can use the native handles in the same frame.
//
// ```jai,no_run
// tgpu :: #import "T_WGPU";
//
// root, ok := tgpu.initFromDevice(device);
// defer tgpu.destroy(*root);
//
// buffer, ok := tgpu.createBuffer(root, schema, vertices, .Vertex | .CopyDst);
//
// aspect, ok := tgpu.createUniform(root, float32, 1.0);
//
// pipeline, ok := tgpu.createRenderPipeline(root, .{
//     attribs = .{ schema = schema, attributes = attributes },
//     vertex = tgpu.vertexFn(VERTEX_WGSL, "vertex_main",
//                            uniforms = .[tgpu.capture("aspect", aspect)]),
//     fragment = tgpu.fragmentFn(FRAGMENT_WGSL, "fragment_main"),
//     targets = .{ format = format },
//     bind_group_layouts = explicit_layouts,
// });
// // Or pass `shared_layout = *layout` instead of `bind_group_layouts`; pipeline preparation
// // validates that typed layout and emits its stage-visible WGSL declarations.
//
// canvas, ok := tgpu.configureContext(root, .{
//     window = window, surface = surface, adapter = adapter,
//     alpha_mode = .Premultiplied, // optional; Auto preserves automatic selection
// });
//
// draw_state := tgpu.withBindGroup(
//     tgpu.withVertexBuffer(pipeline, 0, buffer), 0, explicit_group);
//
// width, height, size_status := tgpu.contextRefreshSize(*canvas, root);
// if size_status == .READY {
//     target := tgpu.withColorAttachment(draw_state, .{ context = *canvas });
//     outcome := tgpu.draw(target, 3);
// }
// ```
//
// The root owns one reference each to the device and its queue, plus a creation-ordered ledger of
// every persistent native resource. A `Buffer`, `Uniform`, `BindGroup`, `Bound_Render_Pipeline`
// and `Canvas_Context` store the root identity and record indices; their native fields are
// borrowed handles valid while the record is live. Copying a wrapper copies its identity, so a
// release through any copy is observed by all of them. `createRenderPipeline` returns the same
// root-owned wrapper for pipelines with or without stage captures.
//
// An `Entry` only borrows a buffer for the duration of `createBindGroup`. A `Draw_State`,
// `Color_Attachment` and `Draw_Target` borrow their resources. The application keeps its window,
// surface, adapter and device reference alive through root destruction.

#import "Basic";
#import "Compiler";
#import "Window_Type";
#import "Extensions/WebGPU";

#load "root.jai";
#load "vertex_layout.jai";
#load "storage_layout.jai";
#load "uniform_layout.jai";
#load "uniform_host.jai";
#load "uniform_infer.jai";
#load "buffer_types.jai";
#load "uniform_handles.jai";
#load "buffers.jai";
#load "index_buffers.jai";
#load "storage_buffers.jai";
#load "scalar_storage.jai";
#load "buffer_readback.jai";
#load "textures.jai";
#load "texture_upload.jai";
#load "samplers.jai";
#load "bind_groups.jai";
#load "bind_group_bindings.jai";
#load "bind_group_layout.jai";
#load "bind_group_entries.jai";
#load "bind_group_resources.jai";
#load "bind_group_declarations.jai";
#load "wgsl_tokens.jai";
#load "wgsl_reflect_types.jai";
#load "wgsl_reflect_uses.jai";
#load "wgsl_reflect_parse.jai";
#load "wgsl_reflect_select.jai";
#load "wgsl_reflect.jai";
#load "compute_scan.jai";
#load "captures.jai";
#load "capture_resources.jai";
#load "capture_declarations.jai";
#load "pipeline_inputs.jai";
#load "pipeline_source.jai";
#load "full_screen_triangle.jai";
#load "reflected_types.jai";
#load "pipeline_native.jai";
#load "pipeline.jai";
#load "reflected_pipeline.jai";
#load "reflected_bind_groups.jai";
#load "reflected_uniforms.jai";
#load "compute_source.jai";
#load "compute_pipeline.jai";
#load "compute.jai";
#load "compute_dispatch.jai";
#load "canvas_surface.jai";
#load "canvas.jai";
#load "draw_state_types.jai";
#load "draw_state.jai";
#load "render_commands.jai";
#load "render_bundle.jai";
#load "draw_stencil.jai";
#load "draw_groups.jai";
#load "draw_index.jai";
#load "draw_binding.jai";
#load "draw_pass.jai";
#load "draw.jai";

