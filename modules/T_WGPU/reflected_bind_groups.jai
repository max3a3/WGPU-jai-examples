// Bind groups for the independently reflected group numbers retained by a render pipeline.
//
// Entries are matched by WGSL variable name, checked against the copied record schema, sorted by
// each group's actual binding number and created against that group's exact root-owned layout. No
// raw buffer handles or second client-side binding descriptor are needed.

Reflected_Bind_Groups :: struct {
    groups: [MAX_PIPELINE_BIND_GROUPS] BindGroup;
    indices: [MAX_PIPELINE_BIND_GROUPS] u32;
    count: s64;
}

reflectedBindGroup :: (groups: Reflected_Bind_Groups, index: u32) -> group: BindGroup, found: bool {
    for slot: 0..groups.count - 1 {
        if groups.indices[slot] == index return groups.groups[slot], true;
    }

    return;
}

// Releases every group borrowed from the pipeline's layouts. The pipeline and uniforms stay live.
release :: (groups: *Reflected_Bind_Groups) {
    for index: 0..groups.count - 1 release(*groups.groups[index]);
    groups.count = 0;
}

// Creates the reflected collection from one resource record whose stored member names are the WGSL
// variable names. The explicit entry overload remains available for dynamically assembled resources.
createBindGroups :: (root: *Root, pipeline: Bound_Render_Pipeline, resources: $R) -> groups: Reflected_Bind_Groups, success: bool {
    if !root_open(root) return .{}, false;

    info := type_info(R);
    host, ready := reflected_struct_preflight(info, "reflected resource record");
    if !ready return .{}, false;

    entries: [..] Named_Entry;
    defer array_free(entries);
    base := cast(*u8) *resources;

    for member: host.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        entry, entry_ok := resource_uniform_entry(member.name, member, base);
        if !entry_ok return .{}, false;

        array_add(*entries, entry);
    }

    return createBindGroups(root, pipeline, entries);
}

// Creates every non-empty group required by the selected WGSL interface. Empty intermediate group
// numbers already have native pipeline layouts and need no explicit bind group. On any mismatch or
// native failure, groups created by this call are rolled back and the pipeline's layouts stay live.
createBindGroups :: (root: *Root, pipeline: Bound_Render_Pipeline, entries: [] Named_Entry) -> groups: Reflected_Bind_Groups, success: bool {
    if !root_open(root) return .{}, false;

    if pipeline.root != root || !root_record(root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: createBindGroups needs a live reflected pipeline of this root");
        return .{}, false;
    }

    if pipeline.reflected_group_count <= 0 {
        log_error("TypeGPU: createBindGroups needs a reflected pipeline");
        return .{}, false;
    }

    total: s64;

    for group_index: 0..pipeline.reflected_group_count - 1 {
        total += pipeline.reflected_metadata.groups[group_index].binding_count;
    }

    if entries.count != total {
        log_error("TypeGPU: the reflected interface has % uniforms but got % entries", total, entries.count);
        return .{}, false;
    }

    start := root_checkpoint(root);

    for group_index: 0..pipeline.reflected_group_count - 1 {
        reflected := pipeline.reflected_metadata.groups[group_index];
        if reflected.binding_count <= 0 continue;

        layout_record := root_record(root, reflected.layout_record, .BIND_GROUP_LAYOUT);

        if !layout_record || !layout_record.payload || !reflected.native_layout {
            log_error("TypeGPU: reflected group % has a missing or released layout", reflected.index);
            root_rollback(root, start);
            return .{}, false;
        }

        native_entries: [MAX_PIPELINE_GROUP_BINDINGS] WGPUBindGroupEntry;
        group: BindGroup;

        for binding_index: 0..reflected.binding_count - 1 {
            binding := reflected.bindings[binding_index];
            entry_index: s64 = -1;

            for entries {
                if it.name != binding.name continue;

                if entry_index >= 0 {
                    log_error("TypeGPU: more than one entry for reflected uniform '%'", binding.name);
                    root_rollback(root, start);
                    return .{}, false;
                }

                entry_index = it_index;
            }

            if entry_index < 0 {
                log_error("TypeGPU: no entry for reflected uniform '%'", binding.name);
                root_rollback(root, start);
                return .{}, false;
            }

            entry := entries[entry_index];
            buffer := entry.buffer;

            if buffer.root != root {
                log_error("TypeGPU: reflected uniform '%' belongs to a different root", binding.name);
                root_rollback(root, start);
                return .{}, false;
            }

            buffer_record := root_record(root, buffer.record, .BUFFER);

            if !buffer_record || !buffer_record.payload {
                log_error("TypeGPU: reflected uniform '%' names a released buffer", binding.name);
                root_rollback(root, start);
                return .{}, false;
            }

            if !(buffer.usage & .Uniform) || buffer.byte_size < binding.min_size {
                log_error("TypeGPU: reflected uniform '%' has an incompatible buffer usage or size", binding.name);
                root_rollback(root, start);
                return .{}, false;
            }

            if entry.kind != .UNIFORM || !uniform_records_equal(entry.record, binding.record) {
                log_error("TypeGPU: entry '%' does not match the reflected uniform schema", binding.name);
                root_rollback(root, start);
                return .{}, false;
            }

            if !bind_group_add_dependency(*group, root, buffer.record, .BUFFER) {
                root_rollback(root, start);
                return .{}, false;
            }

            native_entries[binding_index].binding = binding.binding;
            native_entries[binding_index].buffer = cast(WGPUBuffer) buffer_record.payload;
            native_entries[binding_index].offset = 0;
            native_entries[binding_index].size = binding.min_size;
        }

        desc: WGPUBindGroupDescriptor;
        desc.label = to_string_view("TypeGPU reflected bind group");
        desc.layout = reflected.native_layout;
        desc.entryCount = cast(u64) reflected.binding_count;
        desc.entries = native_entries.data;

        group_record, reserved := root_reserve(root, .BIND_GROUP, reflected_bind_group_cleanup);

        if !reserved {
            root_rollback(root, start);
            return .{}, false;
        }

        native_group := wgpuDeviceCreateBindGroup(root.device, *desc);

        if !native_group {
            root_rollback(root, start);
            log_error("TypeGPU: the device could not create reflected group %", reflected.index);
            return .{}, false;
        }

        root_publish(root, group_record, cast(*void) native_group);

        group.root = root;
        group.group_record = group_record;
        group.layout_record = reflected.layout_record;
        group.native_group = native_group;
        group.native_layout = reflected.native_layout;
        group.device = root.device;
        group.owns_layout = false;

        groups.groups[groups.count] = group;
        groups.indices[groups.count] = reflected.index;
        groups.count += 1;
    }

    return groups, true;
}

#scope_file

reflected_bind_group_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupRelease(cast(WGPUBindGroup) record.payload);
}
