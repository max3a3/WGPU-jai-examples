// User bind groups: named resource records resolved against one shader or compute kernel's active
// bindings.
//
// A declared-but-inactive name is dropped; an undeclared one is rejected; an active name without a
// member is reported missing. Uniform members bind a Uniform_Buffer, storage members a
// Storage_Buffer, and sampled members a Texture_View or Sampler. Resources must belong to the
// owner's device.

// Creates one user bind group from a record whose member names are WGSL binding names.
create_bind_group :: (shader: *Shader, group: u32, resources: $R) -> bind_group: Bind_Group, success: bool {
    if !shader.alive return .{}, false;

    if group >= 4 {
        log_error("OGPU: group(%) does not exist", group);
        return .{}, false;
    }

    if group == ENGINE_GROUP || group == TIME_GROUP {
        log_error("OGPU: group(%) is the engine's", group);
        return .{}, false;
    }

    layout := shader.user_groups[group];

    if !layout {
        log_error("OGPU: the shader has no active group(%) bindings", group);
        return .{}, false;
    }

    return named_create_bind_group(shader.device, group, shader.declared, shader.bindings, layout,
                                   resources);
}

// The shared matcher used by mesh shaders and compute kernels. `bindings` are the owner's active
// bindings in reflection order.
named_create_bind_group :: (device: WGPUDevice, group: u32,
                            declared: [] tgpu.WGSL_Declared_Binding,
                            bindings: [] Shader_User_Binding,
                            layout: *Bind_Group_Layout, resources: $R) -> bind_group: Bind_Group, success: bool {
    if !layout || !layout.native_layout {
        log_error("OGPU: the group(%) layout is not live", group);
        return .{}, false;
    }

    info := type_info(R);

    if !info || info.type != .STRUCT {
        log_error("OGPU: a bind group needs a resource record");
        return .{}, false;
    }

    limits: WGPULimits;

    if wgpuDeviceGetLimits(device, *limits) != .Success {
        log_error("OGPU: could not query device limits for the bind group");
        return .{}, false;
    }

    struct_info := cast(*Type_Info_Struct) info;
    base := cast(*u8) *resources;
    native_entries: [..] WGPUBindGroupEntry;
    defer array_free(native_entries);
    read_buffers: [..] WGPUBuffer;
    write_buffers: [..] WGPUBuffer;
    // Storage bindings count against each stage that reads them, not against the group as a whole.
    storage_by_stage: [3]s64;
    defer array_free(read_buffers);
    defer array_free(write_buffers);

    for struct_info.members {
        member := it;

        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        if !declared_in_group(declared, group, member.name) {
            log_error("OGPU: '%' is not declared in group(%)", member.name, group);
            return .{}, false;
        }

        active, active_found := active_binding(bindings, group, member.name);

        if !active_found continue; // declared but unused: drop it

        if active.resource_kind == .SAMPLER {
            if member.type != type_info(Sampler) {
                log_error("OGPU: the resource '%' must be a Sampler", member.name);
                return .{}, false;
            }

            pointer := cast(*Sampler) (base + member.offset_in_bytes);
            sampler := pointer.*;

            if sampler.device != device || !sampler.native_sampler {
                log_error("OGPU: the resource '%' does not belong to this device", member.name);
                return .{}, false;
            }

            array_add(*native_entries, WGPUBindGroupEntry.{
                binding = active.binding,
                sampler = sampler.native_sampler,
            });
            continue;
        }

        if active.resource_kind == .TEXTURE_2D {
            if member.type != type_info(Texture_View) {
                log_error("OGPU: the resource '%' must be a Texture_View", member.name);
                return .{}, false;
            }

            pointer := cast(*Texture_View) (base + member.offset_in_bytes);
            view := pointer.*;

            if view.device != device || !view.view {
                log_error("OGPU: the resource '%' does not belong to this device", member.name);
                return .{}, false;
            }

            array_add(*native_entries, WGPUBindGroupEntry.{
                binding = active.binding,
                textureView = view.view,
            });
            continue;
        }

        if active.buffer_kind == .UNIFORM {
            if member.type != type_info(Uniform_Buffer) {
                log_error("OGPU: the resource '%' must be a Uniform_Buffer", member.name);
                return .{}, false;
            }

            pointer := cast(*Uniform_Buffer) (base + member.offset_in_bytes);
            uniform := pointer.*;

            if uniform.device != device || !uniform.buffer {
                log_error("OGPU: the resource '%' does not belong to this device", member.name);
                return .{}, false;
            }

            if uniform.byte_size < active.min_size {
                log_error("OGPU: the resource '%' needs % bytes, got %", member.name, active.min_size,
                          uniform.byte_size);
                return .{}, false;
            }

            array_add(*native_entries, WGPUBindGroupEntry.{
                binding = active.binding,
                buffer = uniform.buffer,
                offset = 0,
                size = active.min_size,
            });
            continue;
        }

        if member.type != type_info(Storage_Buffer) {
            log_error("OGPU: the resource '%' must be a Storage_Buffer", member.name);
            return .{}, false;
        }

        pointer := cast(*Storage_Buffer) (base + member.offset_in_bytes);
        storage := pointer.*;

        if storage.device != device || !storage.buffer {
            log_error("OGPU: the resource '%' does not belong to this device", member.name);
            return .{}, false;
        }

        if !(storage.usage & .Storage) {
            log_error("OGPU: the resource '%' was not created for storage use", member.name);
            return .{}, false;
        }

        if active.min_size > 0 && storage.byte_size < active.min_size {
            log_error("OGPU: the resource '%' needs % bytes, got %", member.name, active.min_size,
                      storage.byte_size);
            return .{}, false;
        }

        if storage.byte_size == 0 ||
           (active.storage_stride > 0 && storage.byte_size % active.storage_stride != 0) {
            log_error("OGPU: the resource '%' has % bytes, not a multiple of the % byte stride",
                      member.name, storage.byte_size, active.storage_stride);
            return .{}, false;
        }

        if storage.byte_size > limits.maxStorageBufferBindingSize {
            log_error("OGPU: the resource '%' has % bytes, above the % binding limit", member.name,
                      storage.byte_size, limits.maxStorageBufferBindingSize);
            return .{}, false;
        }

        if active.buffer_kind == .STORAGE_READ {
            array_add(*read_buffers, storage.buffer);
        } else {
            array_add(*write_buffers, storage.buffer);
        }

        if (active.visibility & .Vertex) != 0 storage_by_stage[0] += 1;
        if (active.visibility & .Fragment) != 0 storage_by_stage[1] += 1;
        if (active.visibility & .Compute) != 0 storage_by_stage[2] += 1;

        array_add(*native_entries, WGPUBindGroupEntry.{
            binding = active.binding,
            buffer = storage.buffer,
            offset = 0,
            size = storage.byte_size,
        });
    }

    for count: storage_by_stage {
        if count > cast(s64) limits.maxStorageBuffersPerShaderStage {
            log_error("OGPU: a stage needs % storage bindings, more than the % supported", count,
                      limits.maxStorageBuffersPerShaderStage);
            return .{}, false;
        }
    }

    for write: write_buffers {
        for read: read_buffers {
            if write == read {
                log_error("OGPU: a storage buffer cannot be both read-only and writable in one group");
                return .{}, false;
            }
        }
    }

    // Two writable names over one buffer would alias two shader writes into the same bytes.
    for first: 0..write_buffers.count - 1 {
        for second: first + 1..write_buffers.count - 1 {
            if write_buffers[first] == write_buffers[second] {
                log_error("OGPU: two writable storage bindings share one buffer");
                return .{}, false;
            }
        }
    }

    for active: bindings {
        if active.group != group continue;

        matched := false;
        for struct_info.members {
            member := it;
            if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;
            if member.name == active.name matched = true;
        }

        if !matched {
            log_error("OGPU: the active binding '%' has no resource member", active.name);
            return .{}, false;
        }
    }

    desc: WGPUBindGroupDescriptor;
    desc.label = to_string_view("ogpu user bind group");
    desc.layout = layout.native_layout;
    desc.entryCount = cast(u64) native_entries.count;
    desc.entries = native_entries.data;

    native := wgpuDeviceCreateBindGroup(device, *desc);

    if !native {
        log_error("OGPU: the device could not create the group(%) bind group", group);
        return .{}, false;
    }

    bind_group.device = device;
    bind_group.native_group = native;
    bind_group.layout = layout;

    return bind_group, true;
}

#scope_file

declared_in_group :: (declared: [] tgpu.WGSL_Declared_Binding, group: u32, name: string) -> bool {
    for binding: declared {
        if binding.group == group && binding.name == name return true;
    }

    return false;
}

active_binding :: (bindings: [] Shader_User_Binding, group: u32, name: string) -> binding: Shader_User_Binding, found: bool {
    for candidate: bindings {
        if candidate.group == group && candidate.name == name return candidate, true;
    }

    return .{}, false;
}
