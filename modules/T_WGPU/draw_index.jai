// Index buffers in a prepared draw.
//
// `withIndexBuffer` attaches a typed index allocation to a `Draw_State`, and `drawIndexedToPass`
// records an indexed draw into a pass. The state's index range is checked before anything is bound,
// so an out-of-range draw fails without touching the pass.

// Selects the index buffer indexed draws use. `format` defaults to the one recorded by
// `createIndexBuffer` (or `createBuffer` with index usage); pass it explicitly for an index buffer
// whose format the allocation does not carry. The buffer must have index usage. `offset` and `size`
// are a byte range of whole indices, and `size` defaults to the rest of the buffer.
withIndexBuffer :: (state: Draw_State, buffer: Buffer, format := WGPUIndexFormat.Undefined, offset: u64 = 0, size: u64 = WGPU_WHOLE_SIZE) -> Draw_State {
    result := state;
    pipeline := result.pipeline;

    if !pipeline.root || !root_record(pipeline.root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: withIndexBuffer needs a live pipeline");
        return .{};
    }

    if format == .Undefined format = buffer.index_format;

    index_size := index_format_size(format);

    if index_size == 0 {
        log_error("TypeGPU: an index buffer needs a .Uint16 or .Uint32 format");
        return .{};
    }

    if buffer.root != pipeline.root {
        log_error("TypeGPU: index buffer belongs to a different root");
        return .{};
    }

    if !root_record(pipeline.root, buffer.record, .BUFFER) {
        log_error("TypeGPU: index buffer has been released");
        return .{};
    }

    if !(buffer.usage & .Index) {
        log_error("TypeGPU: index buffer was not created with index usage");
        return .{};
    }

    if offset % cast(u64) index_size != 0 {
        log_error("TypeGPU: index buffer offset % is not a whole index", offset);
        return .{};
    }

    if offset > buffer.byte_size {
        log_error("TypeGPU: index buffer offset % starts past its % byte buffer", offset, buffer.byte_size);
        return .{};
    }

    if size == WGPU_WHOLE_SIZE size = buffer.byte_size - offset;

    if size % cast(u64) index_size != 0 {
        log_error("TypeGPU: index buffer range size % is not a whole index", size);
        return .{};
    }

    if size > buffer.byte_size - offset {
        log_error("TypeGPU: index buffer range % + % exceeds its % byte buffer", offset, size, buffer.byte_size);
        return .{};
    }

    result.index_buffer = .{ buffer = buffer, format = format, offset = offset, size = size };
    result.has_index_buffer = true;

    return result;
}

// Records an indexed draw into an existing pass. The state must name an index buffer; the count and
// first index are in indices, and the range must fit the buffer's bound byte range.
drawIndexedToPass :: (pass: WGPURenderPassEncoder, state: Draw_State, index_count: u32, instance_count: u32 = 1, first_index: u32 = 0, base_vertex: s32 = 0, first_instance: u32 = 0) -> bool {
    if !pass || !draw_state_live(state) {
        log_error("TypeGPU: drawIndexedToPass needs a live pass, pipeline and resources");
        return false;
    }

    if !draw_state_index_range(state, index_count, first_index) return false;

    if !draw_state_set_pass_state(pass, state) return false;

    index := state.index_buffer;
    record := root_record(state.pipeline.root, index.buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: the index buffer has been released");
        return false;
    }

    wgpuRenderPassEncoderSetIndexBuffer(pass, cast(WGPUBuffer) record.payload, index.format,
                                        index.offset, index.size);
    wgpuRenderPassEncoderDrawIndexed(pass, index_count, instance_count, first_index, base_vertex,
                                     first_instance);

    return true;
}

#scope_module

// Checks that an indexed draw's count and first index lie inside the bound index range. Shared with
// `draw.jai`, which rejects a frame before it acquires a surface or begins a pass.
draw_state_index_range :: (state: Draw_State, index_count: u32, first_index: u32) -> bool {
    if !state.has_index_buffer {
        log_error("TypeGPU: an indexed draw needs an index buffer; call withIndexBuffer");
        return false;
    }

    index := state.index_buffer;
    index_size := index_format_size(index.format);

    if index_size == 0 {
        log_error("TypeGPU: the index buffer has no index format");
        return false;
    }

    last := (cast(s64) first_index + cast(s64) index_count) * index_size;

    if last > cast(s64) index.size {
        log_error("TypeGPU: indices % + % exceed the bound % byte range", first_index, index_count, index.size);
        return false;
    }

    return true;
}
