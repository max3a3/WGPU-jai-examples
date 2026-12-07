// Creating a group from a shared layout's named entries.
//
// Every binding needs exactly one entry, by name. A uniform is checked against the host type used
// to declare it; colour and depth textures against their view metadata and usage; and samplers
// against their binding kind. The group borrows the layout's ledger record and records every
// concrete dependency so a later draw or dispatch sees an early release.

// Creates one group against a shared layout. Entries may be in any order. The group borrows the
// layout's ledger record and does not consume it on release.
createBindGroup :: (root: *Root, layout: Shared_Bind_Group_Layout, entries: [] Named_Entry) -> group: BindGroup, success: bool {
    if !root_open(root) return .{}, false;

    if layout.root != root {
        log_error("TypeGPU: the shared layout belongs to a different root");
        return .{}, false;
    }

    if !root_record(root, layout.record, .BIND_GROUP_LAYOUT) {
        log_error("TypeGPU: createBindGroup on a released shared layout");
        return .{}, false;
    }

    if entries.count != layout.binding_count {
        log_error("TypeGPU: the shared layout has % bindings but got % entries",
                  layout.binding_count, entries.count);
        return .{}, false;
    }

    native_entries: [MAX_UNIFORM_BINDINGS] WGPUBindGroupEntry;
    matched: [MAX_UNIFORM_BINDINGS] bool;

    for binding_index: 0..layout.binding_count - 1 {
        binding := layout.bindings[binding_index];
        found := false;

        for entry: entries {
            if entry.name != binding.name continue;

            if found {
                log_error("TypeGPU: more than one entry for the binding '%'", binding.name);
                return .{}, false;
            }

            found = true;
            matched[it_index] = true;

            if entry.kind != binding.kind {
                log_error("TypeGPU: the binding '%' expects a % entry, got a % entry",
                          binding.name, binding.kind, entry.kind);
                return .{}, false;
            }

            native_entries[binding_index].binding = cast(u32) binding_index;

            if binding.kind == .UNIFORM {
                if entry.host_type != binding.host_type {
                    log_error("TypeGPU: the binding '%' expects the uniform type used to declare it",
                              binding.name);
                    return .{}, false;
                }

                buffer := entry.buffer;

                if buffer.root != root {
                    log_error("TypeGPU: the binding '%' does not name a buffer of this root", binding.name);
                    return .{}, false;
                }

                buffer_record := root_record(root, buffer.record, .BUFFER);

                if !buffer_record || !buffer_record.payload {
                    log_error("TypeGPU: the binding '%' names a released buffer", binding.name);
                    return .{}, false;
                }

                if !(buffer.usage & .Uniform) {
                    log_error("TypeGPU: the binding '%' needs a buffer with uniform usage", binding.name);
                    return .{}, false;
                }

                size := uniform_binding_size(binding);

                if buffer.byte_size < cast(u64) size {
                    log_error("TypeGPU: the binding '%' needs % bytes but the buffer has %",
                              binding.name, size, buffer.byte_size);
                    return .{}, false;
                }

                native_entries[binding_index].buffer = cast(WGPUBuffer) buffer_record.payload;
                native_entries[binding_index].offset = 0;
                native_entries[binding_index].size = cast(u64) size;

                if !bind_group_add_dependency(*group, root, buffer.record, .BUFFER) return .{}, false;
            } else if binding.kind == .STORAGE_BUFFER {
                struct_storage := binding_is_struct_storage(binding);

                if struct_storage {
                    if entry.host_type != binding.host_type || entry.element_count < binding.element_count {
                        log_error("TypeGPU: the binding '%' needs at least % records of the declared struct",
                                  binding.name, binding.element_count);
                        return .{}, false;
                    }
                } else if entry.host_type != binding.host_type || entry.element_count != binding.element_count {
                    log_error("TypeGPU: the binding '%' expects the scalar type and count used to declare it", binding.name);
                    return .{}, false;
                }

                buffer := entry.buffer;

                if buffer.root != root {
                    log_error("TypeGPU: the binding '%' does not name a buffer of this root", binding.name);
                    return .{}, false;
                }

                buffer_record := root_record(root, buffer.record, .BUFFER);

                if !buffer_record || !buffer_record.payload {
                    log_error("TypeGPU: the binding '%' names a released buffer", binding.name);
                    return .{}, false;
                }

                if !(buffer.usage & .Storage) {
                    log_error("TypeGPU: the binding '%' needs storage usage", binding.name);
                    return .{}, false;
                }

                if struct_storage {
                    if buffer.storage_type != binding.host_type ||
                       buffer.storage_count < binding.element_count ||
                       buffer.byte_size < binding.binding_size {
                        log_error("TypeGPU: the binding '%' needs an allocation of the declared struct with enough elements", binding.name);
                        return .{}, false;
                    }

                    native_entries[binding_index].size = buffer.byte_size;
                } else {
                    if buffer.scalar_type != binding.host_type || buffer.scalar_count != binding.element_count ||
                       buffer.byte_size != binding.binding_size {
                        log_error("TypeGPU: the binding '%' needs an exact matching scalar storage capacity", binding.name);
                        return .{}, false;
                    }

                    native_entries[binding_index].size = binding.binding_size;
                }

                native_entries[binding_index].buffer = cast(WGPUBuffer) buffer_record.payload;
                native_entries[binding_index].offset = 0;

                if !bind_group_add_dependency(*group, root, buffer.record, .BUFFER,
                                              storage_write = binding.access == .READ_WRITE) return .{}, false;
            } else if binding.kind == .DEPTH_CUBE {
                view := entry.texture_view;

                if view.root != root {
                    log_error("TypeGPU: the binding '%' does not name a view of this root", binding.name);
                    return .{}, false;
                }

                view_record := root_record(root, view.record, .TEXTURE_VIEW);

                if !view_record || !view_record.payload {
                    log_error("TypeGPU: the binding '%' names a released texture view", binding.name);
                    return .{}, false;
                }

                if !root_record(root, view.texture_record, .TEXTURE) {
                    log_error("TypeGPU: the binding '%' names a view of a released texture", binding.name);
                    return .{}, false;
                }

                if view.dimension != .Cube {
                    log_error("TypeGPU: the binding '%' needs a cube view", binding.name);
                    return .{}, false;
                }

                if view.aspect != .DepthOnly && view.aspect != .All {
                    log_error("TypeGPU: the binding '%' needs a depth view", binding.name);
                    return .{}, false;
                }

                if view.format == .Undefined || !texture_format_is_depth(view.format) {
                    log_error("TypeGPU: the binding '%' needs a depth texture format", binding.name);
                    return .{}, false;
                }

                if view.sample_count != 1 {
                    log_error("TypeGPU: the binding '%' needs a single-sample view", binding.name);
                    return .{}, false;
                }

                if !(view.usage & .TextureBinding) {
                    log_error("TypeGPU: the binding '%' needs sampled texture usage", binding.name);
                    return .{}, false;
                }

                native_entries[binding_index].textureView = cast(WGPUTextureView) view_record.payload;

                if !bind_group_add_dependency(*group, root, view.record, .TEXTURE_VIEW) return .{}, false;
                if !bind_group_add_dependency(*group, root, view.texture_record, .TEXTURE) return .{}, false;
            } else if binding.kind == .TEXTURE_2D || binding.kind == .TEXTURE_CUBE ||
                      binding.kind == .STORAGE_TEXTURE_2D {
                view := entry.texture_view;

                if view.root != root {
                    log_error("TypeGPU: the binding '%' does not name a view of this root", binding.name);
                    return .{}, false;
                }

                view_record := root_record(root, view.record, .TEXTURE_VIEW);

                if !view_record || !view_record.payload {
                    log_error("TypeGPU: the binding '%' names a released texture view", binding.name);
                    return .{}, false;
                }

                if !root_record(root, view.texture_record, .TEXTURE) {
                    log_error("TypeGPU: the binding '%' names a view of a released texture", binding.name);
                    return .{}, false;
                }

                expected_dimension := WGPUTextureViewDimension._2D;
                if binding.kind == .TEXTURE_CUBE expected_dimension = .Cube;

                if view.dimension != expected_dimension || view.aspect != .All {
                    log_error("TypeGPU: the binding '%' needs a single-sample % colour view",
                              binding.name, expected_dimension);
                    return .{}, false;
                }

                if view.format != binding.texture_format {
                    log_error("TypeGPU: the binding '%' needs a % view", binding.name, binding.texture_format);
                    return .{}, false;
                }

                if view.sample_count != 1 {
                    log_error("TypeGPU: the binding '%' needs a single-sample view", binding.name);
                    return .{}, false;
                }

                texture_write := binding.kind == .STORAGE_TEXTURE_2D &&
                                binding.texture_access != .ReadOnly;
                required_usage := WGPUTextureUsage.TextureBinding;
                if binding.kind == .STORAGE_TEXTURE_2D required_usage = .StorageBinding;

                if !(view.usage & required_usage) {
                    log_error("TypeGPU: the binding '%' needs a texture view with % usage", binding.name, required_usage);
                    return .{}, false;
                }

                native_entries[binding_index].textureView = cast(WGPUTextureView) view_record.payload;

                if !bind_group_add_dependency(*group, root, view.record, .TEXTURE_VIEW) return .{}, false;
                if !bind_group_add_dependency(*group, root, view.texture_record, .TEXTURE, texture_write) return .{}, false;
            } else if binding.kind == .COMPARISON_SAMPLER {
                native_sampler, sampler_ok := shared_bind_group_sampler(root, *group, binding.name,
                                                                          entry.sampler, .Comparison);
                if !sampler_ok return .{}, false;
                native_entries[binding_index].sampler = native_sampler;
            } else if binding.kind == .FILTERING_SAMPLER {
                native_sampler, sampler_ok := shared_bind_group_sampler(root, *group, binding.name,
                                                                          entry.sampler, .Filtering);
                if !sampler_ok return .{}, false;
                native_entries[binding_index].sampler = native_sampler;
            } else if binding.kind == .NON_FILTERING_SAMPLER {
                native_sampler, sampler_ok := shared_bind_group_sampler(root, *group, binding.name,
                                                                           entry.sampler, .NonFiltering);
                if !sampler_ok return .{}, false;
                native_entries[binding_index].sampler = native_sampler;
            }
        }

        if !found {
            log_error("TypeGPU: the shared layout binding '%' has no entry", binding.name);
            return .{}, false;
        }
    }

    for index: 0..entries.count - 1 {
        if !matched[index] {
            log_error("TypeGPU: entry % has no binding in the shared layout", index);
            return .{}, false;
        }
    }

    group_desc: WGPUBindGroupDescriptor;
    group_desc.label = to_string_view("TypeGPU shared bind group");
    group_desc.layout = layout.native_layout;
    group_desc.entryCount = cast(u64) layout.binding_count;
    group_desc.entries = native_entries.data;

    start := root_checkpoint(root);
    group_record, reserved := root_reserve(root, .BIND_GROUP, shared_bind_group_cleanup);

    if !reserved return .{}, false;

    native_group := wgpuDeviceCreateBindGroup(root.device, *group_desc);

    if !native_group {
        root_rollback(root, start);
        log_error("TypeGPU: the device could not create the shared bind group");
        return .{}, false;
    }

    root_publish(root, group_record, cast(*void) native_group);

    group.root = root;
    group.group_record = group_record;
    group.layout_record = layout.record;
    group.native_group = native_group;
    group.native_layout = layout.native_layout;
    group.device = root.device;
    group.owns_layout = false;

    return group, true;
}

#scope_file

shared_bind_group_sampler :: (root: *Root, group: *BindGroup, binding_name: string,
                              sampler: Sampler, expected_kind: WGPUSamplerBindingType) -> native: WGPUSampler, success: bool {
    if sampler.root != root {
        log_error("TypeGPU: the binding '%' does not name a sampler of this root", binding_name);
        return null, false;
    }

    sampler_record := root_record(root, sampler.record, .SAMPLER);

    if !sampler_record || !sampler_record.payload {
        log_error("TypeGPU: the binding '%' names a released sampler", binding_name);
        return null, false;
    }

    if sampler.kind != expected_kind {
        log_error("TypeGPU: the binding '%' has the wrong sampler kind", binding_name);
        return null, false;
    }

    if expected_kind == .Comparison && sampler.compare == .Undefined {
        log_error("TypeGPU: the binding '%' needs a comparison sampler", binding_name);
        return null, false;
    }

    if expected_kind == .Filtering && sampler.compare != .Undefined {
        log_error("TypeGPU: the binding '%' needs a filtering sampler", binding_name);
        return null, false;
    }

    if expected_kind == .NonFiltering {
        if sampler.compare != .Undefined || sampler.options.mag_filter != .Nearest ||
           sampler.options.min_filter != .Nearest || sampler.options.mipmap_filter != .Nearest ||
           sampler.options.max_anisotropy != 1 {
            log_error("TypeGPU: the binding '%' needs a nearest non-filtering sampler", binding_name);
            return null, false;
        }
    }

    if !bind_group_add_dependency(group, root, sampler.record, .SAMPLER) return null, false;

    return cast(WGPUSampler) sampler_record.payload, true;
}

shared_bind_group_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupRelease(cast(WGPUBindGroup) record.payload);
}
