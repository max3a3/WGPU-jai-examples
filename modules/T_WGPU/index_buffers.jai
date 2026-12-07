// Typed index allocations.
//
// An index buffer's element type fixes the WebGPU index format (`u16` is `.Uint16`, `u32` is
// `.Uint32`), so the allocation records both the format and the host element count for the draw
// layer. WebGPU wants 4-byte-aligned writes and buffer sizes, so an index array whose byte size is
// not a multiple of 4 is uploaded from a zero-padded temporary.

// Creates an index buffer for `indices`. The buffer gets `.Index | .CopyDst` usage, and
// `Buffer.index_format` / `Buffer.index_count` record what `withIndexBuffer` and the draw layer
// need. An odd `u16` count is padded to a 4-byte buffer size.
createIndexBuffer :: (root: *Root, indices: [] $T) -> buffer: Buffer, success: bool {
    if !root_open(root) return .{}, false;

    return index_buffer_create(root, indices, .Index | .CopyDst);
}

#scope_module

// The byte size of one element of an index format: 2 for `.Uint16`, 4 for `.Uint32` and 0 for
// `.Undefined`. The draw layer uses it to check index ranges.
index_format_size :: (format: WGPUIndexFormat) -> s64 {
    if format == .Uint16 return 2;
    if format == .Uint32 return 4;
    return 0;
}

// The WebGPU index format an index buffer element type selects. Empty for any other type.
index_format_for :: ($T: Type) -> WGPUIndexFormat {
    #if T == u16 return .Uint16;
    #if T == u32 return .Uint32;
    return .Undefined;
}

// The shared index allocation path, also used by `createBuffer` when index usage is requested. The
// stored `byte_size` is the padded allocation size; `index_count` keeps the real element count.
index_buffer_create :: (root: *Root, indices: [] $T, usage: WGPUBufferUsage) -> buffer: Buffer, success: bool {
    if !(usage & .Index) {
        log_error("TypeGPU: an index buffer needs index usage");
        return .{}, false;
    }

    if !(usage & .CopyDst) {
        log_error("TypeGPU: uploading index data needs copy-destination usage");
        return .{}, false;
    }

    if indices.count <= 0 {
        log_error("TypeGPU: createIndexBuffer needs at least one index");
        return .{}, false;
    }

    format := index_format_for(T);

    if format == .Undefined {
        log_error("TypeGPU: index buffers need u16 or u32 elements, not %", T);
        return .{}, false;
    }

    byte_size := cast(u64) (indices.count * size_of(T));
    padded_size := (byte_size + 3) & ~cast(u64) 3;

    buffer, success = buffer_allocate(root, padded_size, usage);

    if !success return .{}, false;

    if padded_size == byte_size {
        wgpuQueueWriteBuffer(root.queue, buffer.native_buffer, 0, indices.data, byte_size);
    } else {
        padded: [..] u8;
        defer array_free(padded);

        array_resize(*padded, cast(s64) padded_size);
        memcpy(padded.data, indices.data, cast(s64) byte_size);

        wgpuQueueWriteBuffer(root.queue, buffer.native_buffer, 0, padded.data, padded_size);
    }

    buffer.index_format = format;
    buffer.index_count = indices.count;

    return buffer, true;
}
