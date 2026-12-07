// What one entry of a low-level bind group layout binds: a buffer range, a sampled view or a
// sampler. Generated capture groups use the texture and sampler kinds.
Bind_Group_Kind :: enum {
    BUFFER;
    TEXTURE;
    SAMPLER;
}

// One entry in the bind group layout of a single group (always group 0 in this milestone).
Bind_Group_Layout :: struct {
    binding: u32;
    visibility: WGPUShaderStage;
    min_size: u64;
    buffer_type: WGPUBufferBindingType = .Uniform;
    kind: Bind_Group_Kind = .BUFFER;
    sample_type: WGPUTextureSampleType = .Float;
    sampler_type: WGPUSamplerBindingType = .Filtering;
}

// A borrowed resource used only while `createBindGroup` runs.
Entry :: struct {
    binding: u32;
    buffer: Buffer;
    offset: u64;
    size: u64 = WGPU_WHOLE_SIZE;
    texture_view: Texture_View;
    sampler: Sampler;
}

Storage_Buffer_Access :: enum {
    READ_ONLY;
    READ_WRITE;
}

// shortcut: at most 16 borrowed records per group; raise this fixed cap when larger layouts are needed.
MAX_BIND_GROUP_DEPENDENCIES :: 16;

// A root record a group borrows: a uniform/storage buffer, texture view/source or sampler.
// Write roles keep writable uses distinct from sampled/read-only uses so dispatch can reject aliases.
Bind_Group_Dependency :: struct {
    root: *Root;
    record: s64;
    kind: Resource_Kind;
    texture_write: bool;
    storage_write: bool;
}

// A native bind group and the native layout shared with the pipeline layout. The root owns both
// references; `native_group`/`native_layout` are borrowed handles valid while their records live.
// A group created through a shared layout borrows that layout's record (`owns_layout = false`), so
// releasing the group does not consume the layout.
BindGroup :: struct {
    root: *Root;
    group_record: s64 = -1;
    layout_record: s64 = -1;
    native_group: WGPUBindGroup;
    native_layout: WGPUBindGroupLayout;
    device: WGPUDevice;
    owns_layout := true;
    dependencies: [MAX_BIND_GROUP_DEPENDENCIES] Bind_Group_Dependency;
    dependency_count: s64;
}

// Describes one buffer binding in group 0.
bindGroupLayout :: (binding: u32, visibility: WGPUShaderStage, min_size: u64, buffer_type := WGPUBufferBindingType.Uniform) -> Bind_Group_Layout {
    return .{ binding = binding, visibility = visibility, min_size = min_size, buffer_type = buffer_type };
}

bindGroupLayout :: (binding: u32, visibility: WGPUShaderStage, $T: Type, buffer_type := WGPUBufferBindingType.Uniform) -> Bind_Group_Layout {
    return bindGroupLayout(binding, visibility, cast(u64) size_of(T), buffer_type);
}

// A borrowed buffer range for `createBindGroup`. The buffer must outlive that call.
uniformEntry :: (binding: u32, buffer: Buffer, offset: u64 = 0, size: u64 = WGPU_WHOLE_SIZE) -> Entry {
    return .{ binding = binding, buffer = buffer, offset = offset, size = size };
}

uniformEntry :: (binding: u32, buffer: Buffer, offset: u64, $T: Type) -> Entry {
    return uniformEntry(binding, buffer, offset, cast(u64) size_of(T));
}

// Validates the layouts against the entries and creates the native layout and group. The native
// layout is kept in the result for the caller's pipeline layout. On failure, nothing is leaked.
createBindGroup :: (root: *Root, layouts: [] Bind_Group_Layout, entries: [] Entry) -> group: BindGroup, success: bool {
    if !root_open(root) return .{}, false;

    if layouts.count == 0 {
        log_error("TypeGPU: createBindGroup needs at least one layout entry");
        return .{}, false;
    }

    if entries.count != layouts.count {
        log_error("TypeGPU: % layouts but % entries; this milestone requires one entry per layout", layouts.count, entries.count);
        return .{}, false;
    }

    native_layout_entries: [..] WGPUBindGroupLayoutEntry;
    array_resize(*native_layout_entries, layouts.count);
    defer array_free(native_layout_entries);

    native_entries: [..] WGPUBindGroupEntry;
    array_resize(*native_entries, entries.count);
    defer array_free(native_entries);

    matched: [..] bool;
    array_resize(*matched, entries.count);
    defer array_free(matched);

    for layout: layouts {
        layout_index := it_index;
        found := false;

        for entry: entries {
            if entry.binding != layout.binding continue;

            if found {
                log_error("TypeGPU: more than one entry for binding %", layout.binding);
                return .{}, false;
            }

            found = true;
            entry_index := it_index;
            matched[entry_index] = true;

            native_layout_entries[layout_index].binding = layout.binding;
            native_layout_entries[layout_index].visibility = layout.visibility;

            if layout.kind == .TEXTURE {
                if !bind_group_texture_entry(root, *group, layout, entry, *native_entries[entry_index],
                                             *native_layout_entries[layout_index]) return .{}, false;
                continue;
            }

            if layout.kind == .SAMPLER {
                if !bind_group_sampler_entry(root, *group, layout, entry, *native_entries[entry_index],
                                             *native_layout_entries[layout_index]) return .{}, false;
                continue;
            }

            buffer := entry.buffer;

            if buffer.root != root {
                log_error("TypeGPU: binding % does not name a buffer of this root", layout.binding);
                return .{}, false;
            }

            buffer_record := root_record(root, buffer.record, .BUFFER);

            if !buffer_record || !buffer_record.payload {
                log_error("TypeGPU: binding % names a released buffer", layout.binding);
                return .{}, false;
            }

            native_buffer := cast(WGPUBuffer) buffer_record.payload;

            if layout.buffer_type == .Uniform && !(buffer.usage & .Uniform) {
                log_error("TypeGPU: binding % needs a buffer with uniform usage", layout.binding);
                return .{}, false;
            }

            if (layout.buffer_type == .Storage || layout.buffer_type == .ReadOnlyStorage) && !(buffer.usage & .Storage) {
                log_error("TypeGPU: binding % needs a buffer with storage usage", layout.binding);
                return .{}, false;
            }

            if entry.offset % 256 != 0 {
                log_error("TypeGPU: binding % offset % is not a multiple of 256", layout.binding, entry.offset);
                return .{}, false;
            }

            if entry.offset > buffer.byte_size {
                log_error("TypeGPU: binding % offset % starts past the end of its % byte buffer", layout.binding, entry.offset, buffer.byte_size);
                return .{}, false;
            }

            size := entry.size;

            if size == WGPU_WHOLE_SIZE size = buffer.byte_size - entry.offset;

            if size > buffer.byte_size - entry.offset {
                log_error("TypeGPU: binding % range % + % exceeds its % byte buffer", layout.binding, entry.offset, size, buffer.byte_size);
                return .{}, false;
            }

            if size % 4 != 0 {
                log_error("TypeGPU: binding % size % is not a multiple of 4", layout.binding, size);
                return .{}, false;
            }

            if size < layout.min_size {
                log_error("TypeGPU: binding % size % is below the layout minimum %", layout.binding, size, layout.min_size);
                return .{}, false;
            }

            if !bind_group_add_dependency(*group, root, buffer.record, .BUFFER,
                                          storage_write = layout.buffer_type == .Storage) return .{}, false;

            native_entries[entry_index].binding = layout.binding;
            native_entries[entry_index].buffer = native_buffer;
            native_entries[entry_index].offset = entry.offset;
            native_entries[entry_index].size = size;

            native_layout_entries[layout_index].buffer.type = layout.buffer_type;
            native_layout_entries[layout_index].buffer.hasDynamicOffset = 0;
            native_layout_entries[layout_index].buffer.minBindingSize = layout.min_size;
        }

        if !found {
            log_error("TypeGPU: no entry for binding %", layout.binding);
            return .{}, false;
        }
    }

    for matched {
        if !it {
            log_error("TypeGPU: entry % has no layout", it_index);
            return .{}, false;
        }
    }

    layout_desc: WGPUBindGroupLayoutDescriptor;
    layout_desc.label = to_string_view("TypeGPU bind group layout");
    layout_desc.entryCount = cast(u64) native_layout_entries.count;
    layout_desc.entries = native_layout_entries.data;

    start := root_checkpoint(root);
    layout_record, reserved := root_reserve(root, .BIND_GROUP_LAYOUT, bind_group_layout_cleanup);

    if !reserved return .{}, false;

    native_layout := wgpuDeviceCreateBindGroupLayout(root.device, *layout_desc);

    if !native_layout {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create the bind group layout");
        return .{}, false;
    }

    root_publish(root, layout_record, cast(*void) native_layout);

    group_desc: WGPUBindGroupDescriptor;
    group_desc.label = to_string_view("TypeGPU bind group");
    group_desc.layout = native_layout;
    group_desc.entryCount = cast(u64) native_entries.count;
    group_desc.entries = native_entries.data;

    group_record, reserved_group := root_reserve(root, .BIND_GROUP, bind_group_cleanup);

    if !reserved_group {
        root_rollback(root, start);
        return .{}, false;
    }

    native_group := wgpuDeviceCreateBindGroup(root.device, *group_desc);

    if !native_group {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create the bind group");
        return .{}, false;
    }

    root_publish(root, group_record, cast(*void) native_group);

    group.root = root;
    group.group_record = group_record;
    group.layout_record = layout_record;
    group.native_group = native_group;
    group.native_layout = native_layout;
    group.device = root.device;

    return group, true;
}

// Releases the native group and then its layout by consuming their root records. Copies observe
// the disposal; repeated release is safe.
release :: (group: *BindGroup) {
    if !group.root return;

    root := group.root;

    if !root.closed {
        root_consume(root, group.group_record, .BIND_GROUP);
        if group.owns_layout root_consume(root, group.layout_record, .BIND_GROUP_LAYOUT);
    }

    group.root = null;
    group.group_record = -1;
    group.layout_record = -1;
    group.native_group = null;
    group.native_layout = null;
    group.device = null;
    group.owns_layout = true;
    group.dependency_count = 0;
}

#scope_module

// Records one borrowed resource use per binding. Repeated readers remain legal; repeated writers
// must stay distinct so dispatch can reject two write-only slots for one resource.
bind_group_add_dependency :: (group: *BindGroup, root: *Root, record: s64, kind: Resource_Kind,
                              texture_write := false, storage_write := false) -> bool {
    if record < 0 return true;

    if group.dependency_count >= MAX_BIND_GROUP_DEPENDENCIES {
        log_error("TypeGPU: a bind group borrows more than % resources", MAX_BIND_GROUP_DEPENDENCIES);
        return false;
    }

    group.dependencies[group.dependency_count] = .{
        root = root,
        record = record,
        kind = kind,
        texture_write = texture_write,
        storage_write = storage_write,
    };
    group.dependency_count += 1;

    return true;
}

// Validates one borrowed view; shortcut: liveness only, not format/usage (captures validate first).
bind_group_texture_entry :: (root: *Root, group: *BindGroup, layout: Bind_Group_Layout, entry: Entry,
                             native: *WGPUBindGroupEntry, native_layout: *WGPUBindGroupLayoutEntry) -> bool {
    view := entry.texture_view;

    if view.root != root {
        log_error("TypeGPU: binding % does not name a view of this root", layout.binding);
        return false;
    }

    view_record := root_record(root, view.record, .TEXTURE_VIEW);

    if !view_record || !view_record.payload {
        log_error("TypeGPU: binding % names a released texture view", layout.binding);
        return false;
    }

    if !root_record(root, view.texture_record, .TEXTURE) {
        log_error("TypeGPU: binding % names a view of a released texture", layout.binding);
        return false;
    }

    native.binding = layout.binding;
    native.textureView = cast(WGPUTextureView) view_record.payload;

    native_layout.texture.sampleType = layout.sample_type;
    native_layout.texture.viewDimension = ._2D;
    native_layout.texture.multisampled = 0;

    if !bind_group_add_dependency(group, root, view.record, .TEXTURE_VIEW) return false;

    return bind_group_add_dependency(group, root, view.texture_record, .TEXTURE);
}

// Validates one borrowed sampler; shortcut: liveness only, not kind (captures validate it first).
bind_group_sampler_entry :: (root: *Root, group: *BindGroup, layout: Bind_Group_Layout, entry: Entry,
                             native: *WGPUBindGroupEntry, native_layout: *WGPUBindGroupLayoutEntry) -> bool {
    sampler := entry.sampler;

    if sampler.root != root {
        log_error("TypeGPU: binding % does not name a sampler of this root", layout.binding);
        return false;
    }

    sampler_record := root_record(root, sampler.record, .SAMPLER);

    if !sampler_record || !sampler_record.payload {
        log_error("TypeGPU: binding % names a released sampler", layout.binding);
        return false;
    }

    native.binding = layout.binding;
    native.sampler = cast(WGPUSampler) sampler_record.payload;
    native_layout.sampler.type = layout.sampler_type;

    return bind_group_add_dependency(group, root, sampler.record, .SAMPLER);
}

// True while the group, its borrowed layout and every concrete dependency are live on `root`.
bind_group_live :: (root: *Root, group: BindGroup) -> bool {
    if group.root != root || !root_record(root, group.group_record, .BIND_GROUP) return false;
    if group.layout_record >= 0 && !root_record(root, group.layout_record, .BIND_GROUP_LAYOUT) return false;

    for index: 0..group.dependency_count - 1 {
        dependency := group.dependencies[index];
        if dependency.root != root || !root_record(root, dependency.record, dependency.kind) return false;
    }

    return true;
}

#scope_file

bind_group_layout_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupLayoutRelease(cast(WGPUBindGroupLayout) record.payload);
}

bind_group_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupRelease(cast(WGPUBindGroup) record.payload);
}
