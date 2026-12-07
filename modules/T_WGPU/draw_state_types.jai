// Prepared draw, attachment and viewport descriptions. Validation and constructors live in
// `draw_state.jai`; pass encoding consumes these borrowed records.

MAX_DRAW_BIND_GROUPS :: 8;

MAX_DRAW_VERTEX_BUFFERS :: 8;

Draw_Bind_Group :: struct {
    index: u32;
    group: BindGroup;
}

Draw_Vertex_Buffer :: struct {
    slot: u32;
    buffer: Buffer;
    offset: u64;
    size: u64;
}

// The index buffer a draw state uses for indexed draws. `format` is `.Uint16` or `.Uint32`;
// `offset` and `size` are a byte range of whole indices.
Draw_Index_Buffer :: struct {
    buffer: Buffer;
    format: WGPUIndexFormat;
    offset: u64;
    size: u64;
}

// An optional native viewport rectangle. Omitting it from a draw state keeps the render pass's
// full-target default. Depth defaults to the full [0, 1] range.
Draw_Viewport :: struct {
    x: float32;
    y: float32;
    width: float32;
    height: float32;
    min_depth: float32 = 0.0;
    max_depth: float32 = 1.0;
}

// A pipeline plus the explicit resources a draw needs. It borrows everything and owns nothing, so
// it can be built once and reused while the pipeline, buffers and groups stay alive.
//
// `stencil_reference` is applied to every stencil pipeline draw, including the default zero, so a
// later draw cannot inherit an earlier draw's reference within one pass.
Draw_State :: struct {
    pipeline: Bound_Render_Pipeline;
    bind_groups: [MAX_DRAW_BIND_GROUPS] Draw_Bind_Group;
    bind_group_count: s32;
    vertex_buffers: [MAX_DRAW_VERTEX_BUFFERS] Draw_Vertex_Buffer;
    vertex_buffer_count: s32;
    index_buffer: Draw_Index_Buffer;
    has_index_buffer := false;
    viewport: Draw_Viewport;
    has_viewport := false;
    stencil_reference: u32;
    has_stencil_reference := false;
}

// Where a draw writes. Exactly one of `view` (a borrowed offscreen view) or `context` (a
// presentation context) is used. Clear colour belongs to this attachment, so separate draws can
// choose different colours. `load_op = .Clear`, `store_op = .Store` and transparent black are the
// defaults; an explicit clear value is copied verbatim and ignored for `.Load`.
//
// `resolve_view` or `resolve_context` names where a multisampled `view` is resolved: an offscreen
// view that can be read back, or the presentation surface. A resolve target requires `view`.
// `format` is the colour format of `view` when the caller knows it; a defined value is checked
// against the pipeline, while `.Undefined` leaves the check to WebGPU.
Color_Attachment :: struct {
    view: WGPUTextureView;
    context: *Canvas_Context;
    resolve_view: WGPUTextureView;
    resolve_context: *Canvas_Context;
    format: WGPUTextureFormat = .Undefined;
    load_op: WGPULoadOp = .Clear;
    store_op: WGPUStoreOp = .Store;
    clear_value: WGPUColor = .{ 0, 0, 0, 0 };
}

// The depth part of a pass. `load_op = .Load` ignores `clear_value`. The view must have the sample
// count the pipeline was built for.
Depth_Attachment :: struct {
    view: WGPUTextureView;
    clear_value: float32 = 1.0;
    load_op: WGPULoadOp = .Clear;
    store_op: WGPUStoreOp = .Store;
}

// The stencil part of a pass, borrowed from a live `.Stencil8` texture. The texture is kept so the
// attachment can be revalidated when the frame is submitted. `load_op = .Load` ignores
// `clear_value`, which must fit the 8-bit stencil range.
Stencil_Attachment :: struct {
    texture: Texture;
    clear_value: u32 = 0;
    load_op: WGPULoadOp = .Clear;
    store_op: WGPUStoreOp = .Store;
}

Draw_Target :: struct {
    state: Draw_State;
    attachment: Color_Attachment;
    depth: Depth_Attachment;
    stencil: Stencil_Attachment;
}
