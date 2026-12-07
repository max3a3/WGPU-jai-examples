// Native allocation and growth of the engine uniform buffer.

#scope_module

per_draw_create_buffer :: (per_draw: *Per_Draw_Buffer, size: u64) -> WGPUBuffer {
    desc: WGPUBufferDescriptor;
    desc.label = to_string_view(per_draw.label);
    desc.size = size;
    desc.usage = .Uniform | .CopyDst;

    buffer := wgpuDeviceCreateBuffer(per_draw.gpu.device, *desc);

    if !buffer log_error("OGPU: could not create the per-draw uniform buffer");

    return buffer;
}

// Doubles the slot capacity. Pending writes go to the old buffer first, live slots are copied and
// marked, the old buffer is retired until the next reset, and `buffer_version` moves.
per_draw_grow :: (per_draw: *Per_Draw_Buffer, new_capacity: s64) -> bool {
    new_capacity = min(new_capacity, per_draw.max_capacity);
    if new_capacity <= per_draw.capacity {
        log_error("OGPU: per-draw buffer cannot grow past % slots", per_draw.max_capacity);
        return false;
    }

    new_size := cast(u64) new_capacity * per_draw.stride;
    new_buffer := per_draw_create_buffer(per_draw, new_size);

    if !new_buffer return false;
    flush(per_draw);

    new_mirror: [..] u8;
    array_resize(*new_mirror, cast(s64) new_size, initialize = true);
    memcpy(new_mirror.data, per_draw.mirror.data, cast(s64) min(per_draw.size, new_size));
    array_reset(*per_draw.mirror);
    per_draw.mirror = new_mirror;

    array_reset(*per_draw.dirty);
    array_resize(*per_draw.dirty, new_capacity, initialize = true);

    array_add(*per_draw.retired, per_draw.buffer);
    per_draw.buffer = new_buffer;
    per_draw.capacity = new_capacity;
    per_draw.size = new_size;
    per_draw.buffer_version += 1;

    for slot: 0..per_draw.next - 1 per_draw_mark(per_draw, slot);

    return true;
}
