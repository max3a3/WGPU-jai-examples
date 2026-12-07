// Engine layouts and a per-device cache of structurally interned user bind group layouts.
//
// Groups 1 and 3 are the engine's and never reflected into a user layout. User groups 0 and 2 are
// interned by their binding shape, so two shaders with the same uniforms share one native layout.
// Buffer roles, sampled textures and samplers are distinct entries in that shape.

ENGINE_GROUP :: 1;
TIME_GROUP :: 3;
ENGINE_BLOCK_SIZE :: 176;
TIME_BLOCK_SIZE :: 8;

// The native resource binding kind. Uniform, the two storage roles, sampled textures and samplers
// are distinct layouts even when their binding numbers match.
Bind_Buffer_Kind :: enum {
    UNIFORM;
    STORAGE_READ;
    STORAGE_READ_WRITE;
}

Bind_Resource_Kind :: enum {
    BUFFER;
    TEXTURE_2D;
    SAMPLER;
}

Bind_Group_Entry :: struct {
    binding: u32;
    visibility: WGPUShaderStage;
    min_size: u64;
    buffer_kind: Bind_Buffer_Kind = .UNIFORM;
    resource_kind: Bind_Resource_Kind = .BUFFER;
}

Bind_Group_Layout :: struct {
    device: WGPUDevice;
    group: u32;
    native_layout: WGPUBindGroupLayout;
    entries: [..] Bind_Group_Entry;
    key: string;
}

// A borrowed native bind group. The layout stays owned by the cache.
Bind_Group :: struct {
    device: WGPUDevice;
    native_group: WGPUBindGroup;
    layout: *Bind_Group_Layout;
}

Layout_Cache :: struct {
    device: WGPUDevice;
    layouts: [..] *Bind_Group_Layout;
}

// The engine's fixed pipeline slots plus the empty layout user groups without active bindings use.
Engine_Layouts :: struct {
    device: WGPUDevice;
    engine: WGPUBindGroupLayout;
    time: WGPUBindGroupLayout;
    empty: WGPUBindGroupLayout;
    empty_group: WGPUBindGroup;
}

init_engine_layouts :: (layouts: *Engine_Layouts, gpu: *GPU_Context) -> bool {
    if !layouts || !gpu_context_live(gpu) return false;
    if layouts.device {
        log_error("OGPU: engine layouts are already initialized");
        return false;
    }

    labels: [3] string = .[ "ogpu engine layout", "ogpu time layout", "ogpu empty layout" ];

    engine_entries: [2] WGPUBindGroupLayoutEntry;
    engine_entries[0].binding = 0;
    engine_entries[0].visibility = .Vertex | .Fragment;
    engine_entries[0].buffer.type = .Uniform;
    engine_entries[0].buffer.hasDynamicOffset = 1;
    engine_entries[0].buffer.minBindingSize = ENGINE_BLOCK_SIZE;
    engine_entries[1].binding = 1;
    engine_entries[1].visibility = .Vertex | .Fragment;
    engine_entries[1].buffer.type = .Uniform;
    engine_entries[1].buffer.hasDynamicOffset = 1;
    engine_entries[1].buffer.minBindingSize = ENGINE_BLOCK_SIZE;

    time_entries: [1] WGPUBindGroupLayoutEntry;
    time_entries[0].binding = 0;
    time_entries[0].visibility = .Vertex | .Fragment;
    time_entries[0].buffer.type = .Uniform;
    time_entries[0].buffer.hasDynamicOffset = 0;
    time_entries[0].buffer.minBindingSize = TIME_BLOCK_SIZE;

    empty_entries: [0] WGPUBindGroupLayoutEntry;

    layouts.device = gpu.device;
    layouts.engine = create_native_layout(gpu.device, engine_entries, labels[0]);

    if !layouts.engine {
        destroy_engine_layouts(layouts);
        return false;
    }

    layouts.time = create_native_layout(gpu.device, time_entries, labels[1]);

    if !layouts.time {
        destroy_engine_layouts(layouts);
        return false;
    }

    layouts.empty = create_native_layout(gpu.device, empty_entries, labels[2]);

    if !layouts.empty {
        destroy_engine_layouts(layouts);
        return false;
    }

    empty_desc: WGPUBindGroupDescriptor;
    empty_desc.label = to_string_view("ogpu empty bind group");
    empty_desc.layout = layouts.empty;
    layouts.empty_group = wgpuDeviceCreateBindGroup(gpu.device, *empty_desc);

    if !layouts.empty_group {
        destroy_engine_layouts(layouts);
        return false;
    }

    return true;
}

destroy_engine_layouts :: (layouts: *Engine_Layouts) {
    if layouts.empty_group wgpuBindGroupRelease(layouts.empty_group);
    if layouts.engine wgpuBindGroupLayoutRelease(layouts.engine);
    if layouts.time wgpuBindGroupLayoutRelease(layouts.time);
    if layouts.empty wgpuBindGroupLayoutRelease(layouts.empty);

    layouts.* = .{};
}

init_layout_cache :: (cache: *Layout_Cache, gpu: *GPU_Context) -> bool {
    if !cache || !gpu_context_live(gpu) return false;
    if cache.layouts.count > 0 && cache.device != gpu.device {
        log_error("OGPU: cannot move a populated layout cache to another device");
        return false;
    }

    cache.device = gpu.device;

    return true;
}

// Returns the cached layout for `group`'s binding shape, creating it on first use.
intern_bind_group_layout :: (cache: *Layout_Cache, group: u32,
                             entries: [] Bind_Group_Entry) -> layout: *Bind_Group_Layout, success: bool {
    if !cache.device return null, false;

    if entries.count == 0 {
        log_error("OGPU: a user bind group layout needs at least one active binding");
        return null, false;
    }

    sorted: [..] Bind_Group_Entry;
    defer array_free(sorted);
    for entry: entries array_add(*sorted, entry);

    for index: 1..sorted.count - 1 {
        current := sorted[index];
        previous := index - 1;

        while previous >= 0 && sorted[previous].binding > current.binding {
            sorted[previous + 1] = sorted[previous];
            previous -= 1;
        }

        sorted[previous + 1] = current;
    }

    key := bind_group_layout_key(group, sorted);

    for existing: cache.layouts {
        if existing.key == key {
            free(key);
            return existing, true;
        }
    }

    native := create_user_layout(cache.device, sorted);

    if !native {
        log_error("OGPU: could not create the group % layout", group);
        free(key);
        return null, false;
    }

    layout = New(Bind_Group_Layout);

    if !layout {
        wgpuBindGroupLayoutRelease(native);
        free(key);
        return null, false;
    }

    layout.device = cache.device;
    layout.group = group;
    layout.native_layout = native;
    layout.key = key;

    for entry: sorted array_add(*layout.entries, entry);

    array_add(*cache.layouts, layout);

    return layout, true;
}

// Releases every interned layout and its key. Shaders and bind groups must already be destroyed.
destroy_layout_cache :: (cache: *Layout_Cache) {
    for layout: cache.layouts {
        if layout.native_layout wgpuBindGroupLayoutRelease(layout.native_layout);
        array_free(layout.entries);
        if layout.key.count free(layout.key);
        free(layout);
    }

    array_free(cache.layouts);
    cache.* = .{};
}

destroy_bind_group :: (group: *Bind_Group) {
    if group.native_group wgpuBindGroupRelease(group.native_group);

    group.native_group = null;
    group.device = null;
    group.layout = null;
}

#scope_file

create_native_layout :: (device: WGPUDevice, entries: [] WGPUBindGroupLayoutEntry,
                         label: string) -> WGPUBindGroupLayout {
    desc: WGPUBindGroupLayoutDescriptor;
    desc.label = to_string_view(label);
    desc.entryCount = cast(u64) entries.count;
    desc.entries = entries.data;

    return wgpuDeviceCreateBindGroupLayout(device, *desc);
}

create_user_layout :: (device: WGPUDevice, entries: [] Bind_Group_Entry) -> WGPUBindGroupLayout {
    native_entries: [..] WGPUBindGroupLayoutEntry;
    defer array_free(native_entries);

    for entry: entries {
        native: WGPUBindGroupLayoutEntry;
        native.binding = entry.binding;
        native.visibility = entry.visibility;

        if entry.resource_kind == .SAMPLER {
            native.sampler.type = .Filtering;
        } else if entry.resource_kind == .TEXTURE_2D {
            native.texture.sampleType = .Float;
            native.texture.viewDimension = ._2D;
        } else {
            if entry.buffer_kind == .STORAGE_READ native.buffer.type = .ReadOnlyStorage;
            else if entry.buffer_kind == .STORAGE_READ_WRITE native.buffer.type = .Storage;
            else native.buffer.type = .Uniform;
            native.buffer.hasDynamicOffset = 0;
            native.buffer.minBindingSize = entry.min_size;
        }

        array_add(*native_entries, native);
    }

    return create_native_layout(device, native_entries, "ogpu user layout");
}

bind_group_layout_key :: (group: u32, entries: [] Bind_Group_Entry) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder, "g%:", group);

    for entry: entries {
        print_to_builder(*builder, "b%:%:%:%:%:;", entry.binding, cast(u32) entry.visibility,
                         entry.min_size, cast(u32) entry.buffer_kind, cast(u32) entry.resource_kind);
    }

    return builder_to_string(*builder);
}
