// Engine bind groups over the per-draw buffer: group(1) camera/object with dynamic offsets and
// group(3) time at its fixed slot. Both are rebuilt when the buffer grows.

Engine_Bind_Groups :: struct {
    device: WGPUDevice;
    engine: WGPUBindGroup;
    time: WGPUBindGroup;
    buffer_version: u64;
    rebuilds: u64;
}

// Creates or refreshes the groups for `per_draw.buffer`. A matching buffer version is a no-op.
update_engine_bind_groups :: (groups: *Engine_Bind_Groups, layouts: *Engine_Layouts,
                              per_draw: *Per_Draw_Buffer) -> bool {
    if !groups || !layouts || !per_draw.alive || per_draw.gpu.device != layouts.device return false;

    if groups.engine && groups.device == per_draw.gpu.device &&
       groups.buffer_version == per_draw.buffer_version return true;

    destroy_engine_bind_groups(groups);

    engine_entries: [2] WGPUBindGroupEntry;
    engine_entries[0].binding = 0;
    engine_entries[0].buffer = per_draw.buffer;
    engine_entries[0].offset = 0;
    engine_entries[0].size = CAMERA_SIZE;
    engine_entries[1].binding = 1;
    engine_entries[1].buffer = per_draw.buffer;
    engine_entries[1].offset = 0;
    engine_entries[1].size = OBJECT_SIZE;

    engine_desc: WGPUBindGroupDescriptor;
    engine_desc.label = to_string_view("ogpu engine bind group");
    engine_desc.layout = layouts.engine;
    engine_desc.entryCount = 2;
    engine_desc.entries = engine_entries.data;

    engine := wgpuDeviceCreateBindGroup(per_draw.gpu.device, *engine_desc);

    if !engine {
        log_error("OGPU: could not create the engine bind group");
        return false;
    }

    time_entries: [1] WGPUBindGroupEntry;
    time_entries[0].binding = 0;
    time_entries[0].buffer = per_draw.buffer;
    time_entries[0].offset = per_draw.time_offset;
    time_entries[0].size = TIME_BINDING_SIZE;

    time_desc: WGPUBindGroupDescriptor;
    time_desc.label = to_string_view("ogpu time bind group");
    time_desc.layout = layouts.time;
    time_desc.entryCount = 1;
    time_desc.entries = time_entries.data;

    time_group := wgpuDeviceCreateBindGroup(per_draw.gpu.device, *time_desc);

    if !time_group {
        wgpuBindGroupRelease(engine);
        log_error("OGPU: could not create the time bind group");
        return false;
    }

    groups.device = per_draw.gpu.device;
    groups.engine = engine;
    groups.time = time_group;
    groups.buffer_version = per_draw.buffer_version;
    groups.rebuilds += 1;

    return true;
}

destroy_engine_bind_groups :: (groups: *Engine_Bind_Groups) {
    if groups.engine wgpuBindGroupRelease(groups.engine);
    if groups.time wgpuBindGroupRelease(groups.time);

    groups.engine = null;
    groups.time = null;
    groups.buffer_version = 0;
    groups.device = null;
}
