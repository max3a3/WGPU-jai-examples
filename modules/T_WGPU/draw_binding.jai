// Binding concrete buffers for pipelines that declare vertex `inputs`.
//
// `bindVertexBuffers` matches each supplied buffer to a pipeline stream by its layout key, checks the
// allocation's element type and physical representation, and returns a complete prepared draw
// state. The explicit slot-based `withVertexBuffer` helpers bind a buffer to a numbered slot instead.
// Viewport helpers and direct pass draws complete the same prepared draw state.

#import "Math";

// One concrete buffer for a vertex input layout declared through `RenderPipelineOptions.inputs`.
// `offset` and `size` follow `withVertexBuffer`; `size` defaults to the rest of the buffer.
Vertex_Binding :: struct {
    layout: Vertex_Input_Layout;
    buffer: Buffer;
    offset: u64 = 0;
    size: u64 = WGPU_WHOLE_SIZE;
}

// Binds the concrete buffers for a pipeline built with `inputs`. Bindings are matched to the
// pipeline's streams by layout key (type identity, representation and step mode), so their order
// does not matter. Every declared stream needs exactly one binding. Each buffer must belong to the
// pipeline's root, still be live, have vertex usage and be an allocation of the stream's element
// type and representation: `createVertexBuffer` for a host layout, `createMutable` for a storage
// layout. Returns a complete draw state, or an empty one with a diagnostic.
bindVertexBuffers :: (pipeline: Bound_Render_Pipeline, bindings: [] Vertex_Binding) -> state: Draw_State, success: bool {
    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: bindVertexBuffers needs a live pipeline");
        return .{}, false;
    }

    if pipeline.input_stream_count <= 0 {
        log_error("TypeGPU: the pipeline declares no vertex inputs; use withVertexBuffer");
        return .{}, false;
    }

    root := pipeline.root;
    state.pipeline = pipeline;

    used: [MAX_VERTEX_INPUT_STREAMS] bool;

    for binding: bindings {
        slot: s64 = -1;

        for index: 0..pipeline.input_stream_count - 1 {
            if same_vertex_input_layout(pipeline.input_streams[index].layout, binding.layout) {
                slot = index;
                break;
            }
        }

        if slot < 0 {
            log_error("TypeGPU: a vertex binding does not match any pipeline input layout");
            return .{}, false;
        }

        if used[slot] {
            log_error("TypeGPU: vertex input % was bound twice", slot);
            return .{}, false;
        }

        used[slot] = true;

        if !validate_vertex_input_binding(root, pipeline.input_streams[slot], binding) return .{}, false;

        if !draw_state_add_vertex_buffer(*state, cast(u32) slot, binding.buffer, binding.offset, binding.size) return .{}, false;
    }

    for index: 0..pipeline.input_stream_count - 1 {
        if !used[index] {
            log_error("TypeGPU: vertex input % ('%') has no buffer", index,
                      input_element_name(pipeline.input_streams[index].layout));
            return .{}, false;
        }
    }

    return state, true;
}

// Starts a draw state from a pipeline with one vertex buffer.
withVertexBuffer :: (pipeline: Bound_Render_Pipeline, slot: u32, buffer: Buffer, offset: u64 = 0, size: u64 = WGPU_WHOLE_SIZE) -> Draw_State {
    state: Draw_State;
    state.pipeline = pipeline;

    if !draw_state_add_vertex_buffer(*state, slot, buffer, offset, size) return .{};

    return state;
}

// Adds or replaces one vertex buffer on an existing draw state.
withVertexBuffer :: (state: Draw_State, slot: u32, buffer: Buffer, offset: u64 = 0, size: u64 = WGPU_WHOLE_SIZE) -> Draw_State {
    result := state;

    if !draw_state_add_vertex_buffer(*result, slot, buffer, offset, size) return .{};

    return result;
}

// Selects an explicit viewport for every draw recorded from this state. An omitted viewport keeps
// the render pass's full-target default and does not emit a native viewport call.
withViewport :: (state: Draw_State, viewport: Draw_Viewport) -> Draw_State {
    if !draw_state_viewport_valid(viewport) return .{};

    result := state;
    result.viewport = viewport;
    result.has_viewport = true;

    return result;
}

// Centers a viewport inside a target of the supplied pixel size. The viewport must fit the target;
// depth defaults to the full [0, 1] range.
withCenteredViewport :: (state: Draw_State, target_width, target_height, width, height: float32,
                         min_depth: float32 = 0.0, max_depth: float32 = 1.0) -> Draw_State {
    if !is_finite(target_width) || target_width <= 0.0 ||
       !is_finite(target_height) || target_height <= 0.0 ||
       width > target_width || height > target_height {
        log_error("TypeGPU: a centered viewport needs positive finite target dimensions and a viewport that fits");
        return .{};
    }

    return withViewport(state, .{
        x = (target_width - width) * 0.5,
        y = (target_height - height) * 0.5,
        width = width,
        height = height,
        min_depth = min_depth,
        max_depth = max_depth,
    });
}

// Records a draw into an existing pass. This is the explicit entry point for callers managing a
// larger pass; it sets the pipeline, optional viewport, generated capture group, explicit groups and
// vertex buffers, then draws.
drawToPass :: (pass: WGPURenderPassEncoder, state: Draw_State, vertex_count: u32, instance_count: u32 = 1, first_vertex: u32 = 0, first_instance: u32 = 0) -> bool {
    if !pass || !draw_state_live(state) {
        log_error("TypeGPU: drawToPass needs a live pass, pipeline and resources");
        return false;
    }

    if !draw_state_set_pass_state(pass, state) return false;

    wgpuRenderPassEncoderDraw(pass, vertex_count, instance_count, first_vertex, first_instance);

    return true;
}

#scope_module

// Adds or replaces one vertex stream in a prepared state, validating the pipeline, root, liveness,
// vertex usage and byte range. `bindVertexBuffers` uses it to place matched input layouts.
draw_state_add_vertex_buffer :: (state: *Draw_State, slot: u32, buffer: Buffer, offset: u64, size: u64) -> bool {
    pipeline := state.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: a draw state needs a live pipeline");
        return false;
    }

    if buffer.root != pipeline.root {
        log_error("TypeGPU: vertex buffer belongs to a different root");
        return false;
    }

    if !root_record(pipeline.root, buffer.record, .BUFFER) {
        log_error("TypeGPU: vertex buffer has been released");
        return false;
    }

    if !(buffer.usage & .Vertex) {
        log_error("TypeGPU: vertex buffer % was not created with vertex usage", slot);
        return false;
    }

    // A reflected pipeline only accepts a buffer of the element type it was built from. The
    // compiler's type-info pointer is the identity, so no layout has to be derived at draw time.
    if pipeline.vertex_type {
        if !buffer.vertex_type {
            log_error("TypeGPU: vertex buffer % was not created by createVertexBuffer", slot);
            return false;
        }

        if buffer.vertex_type != pipeline.vertex_type {
            log_error("TypeGPU: vertex buffer % has a different vertex type than the pipeline", slot);
            return false;
        }
    }

    if offset > buffer.byte_size {
        log_error("TypeGPU: vertex buffer offset % starts past its % byte buffer", offset, buffer.byte_size);
        return false;
    }

    if size == WGPU_WHOLE_SIZE size = buffer.byte_size - offset;

    if size > buffer.byte_size - offset {
        log_error("TypeGPU: vertex buffer range % + % exceeds its % byte buffer", offset, size, buffer.byte_size);
        return false;
    }

    for index: 0..state.vertex_buffer_count - 1 {
        existing := *state.vertex_buffers[index];

        if existing.slot == slot {
            existing.buffer = buffer;
            existing.offset = offset;
            existing.size = size;
            return true;
        }
    }

    if state.vertex_buffer_count >= MAX_DRAW_VERTEX_BUFFERS {
        log_error("TypeGPU: at most % vertex buffers are supported", MAX_DRAW_VERTEX_BUFFERS);
        return false;
    }

    state.vertex_buffers[state.vertex_buffer_count] = .{ slot = slot, buffer = buffer, offset = offset, size = size };
    state.vertex_buffer_count += 1;

    return true;
}

#scope_file

// Checks that a buffer's allocation matches the stream's element type and physical representation.
// Root, liveness, vertex usage and the range are checked when the buffer is inserted.
validate_vertex_input_binding :: (root: *Root, stream: Vertex_Input_Stream, binding: Vertex_Binding) -> bool {
    buffer := binding.buffer;
    element_name := input_element_name(stream.layout);

    if stream.layout.representation == .HOST {
        if buffer.vertex_type != stream.layout.element {
            log_error("TypeGPU: vertex input '%' needs a createVertexBuffer allocation of '%'", element_name, element_name);
            return false;
        }
    } else {
        if buffer.storage_type != stream.layout.element {
            log_error("TypeGPU: vertex input '%' needs a createMutable allocation of '%'", element_name, element_name);
            return false;
        }
    }

    return true;
}
