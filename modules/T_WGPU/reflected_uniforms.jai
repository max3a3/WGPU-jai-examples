// Uniforms allocated from a reflected pipeline's shader-variable binding.
//
// The WGSL record is authoritative. Host fields are matched by name and representation, then either
// uploaded directly or scattered through a cached plan into reusable zeroed packing storage. The
// client record needs no padding member and never keeps a pointer into caller-owned stack memory.

WGPU_Matrix :: #import "WGPU_Matrix";

// Creates the uniform named by a selected module-scope WGSL variable. The pipeline must still be
// live and own the reflected binding metadata; the returned handle keeps the record and packing plan
// after the parse result is released.
createUniform :: (root: *Root, pipeline: Bound_Render_Pipeline, name: string, $T: Type, initial: T) -> uniform: Typed_Uniform(T), success: bool {
    if !root_open(root) return .{}, false;

    if pipeline.root != root || !root_record(root, pipeline.pipeline_record, .RENDER_PIPELINE) {
        log_error("TypeGPU: createUniform needs a live reflected pipeline of this root");
        return .{}, false;
    }

    binding, found := reflected_pipeline_binding(pipeline, name);

    if !found {
        log_error("TypeGPU: the reflected pipeline has no uniform variable named '%'", name);
        return .{}, false;
    }

    plan, plan_ok := reflected_uniform_plan(binding.record, T);

    if !plan_ok return .{}, false;

    start := root_checkpoint(root);
    state := cast(*Reflected_Uniform_State) alloc(size_of(Reflected_Uniform_State));
    assert(state != null);
    state.bytes = null;
    state.record = reflected_copy_record(binding.record);

    if !plan.direct {
        state.bytes = cast(*u8) alloc(binding.record.stride);
        assert(state.bytes != null);

        for index: 0..binding.record.stride - 1 state.bytes[index] = 0;
    }

    state_record, reserved := root_reserve(root, .UNIFORM_STATE, uniform_state_cleanup);

    if !reserved {
        free_reflected_uniform_state(state);
        return .{}, false;
    }

    root_publish(root, state_record, state);
    uniform.record = state.record;
    uniform.pack = plan;
    uniform.state_record = state_record;
    schema := Schema.{ stride = binding.record.stride, align = binding.record.align };

    if plan.direct {
        uniform.buffer, success = buffer_create_bytes(root, schema, *initial, cast(u64) size_of(T), .Uniform | .CopyDst);

        if !success {
            root_rollback(root, start);
            return .{}, false;
        }

        return uniform, true;
    }

    uniform.buffer, success = buffer_allocate(root, cast(u64) binding.record.stride, .Uniform | .CopyDst);

    if !success {
        root_rollback(root, start);
        return .{}, false;
    }

    if !write(root, uniform, initial) {
        root_rollback(root, start);
        return .{}, false;
    }

    return uniform, true;
}

#scope_module

reflected_pipeline_binding :: (pipeline: Bound_Render_Pipeline, name: string) -> binding: Reflected_Pipeline_Binding, found: bool {
    for group_index: 0..pipeline.reflected_group_count - 1 {
        group := pipeline.reflected_metadata.groups[group_index];

        for binding_index: 0..group.binding_count - 1 {
            if group.bindings[binding_index].name == name return group.bindings[binding_index], true;
        }
    }

    return;
}

reflected_uniform_plan :: (record: Uniform_Record, $T: Type) -> plan: Reflected_Uniform_Pack, success: bool {
    if !uniformRecordValid(record) return .{}, false;

    info := type_info(T);
    host, ready := reflected_struct_preflight(info, "reflected uniform");

    if !ready return .{}, false;

    stored: s64;

    for member: host.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;
        stored += 1;
    }

    if stored != record.field_count {
        log_error("TypeGPU: the reflected uniform '%' has % fields but host type '%' has %",
                  record.name, record.field_count, host.name, stored);
        return .{}, false;
    }

    if record.field_count > MAX_REFLECTED_UNIFORM_FIELDS {
        log_error("TypeGPU: the reflected uniform '%' has % fields, above the %-field packing limit",
                  record.name, record.field_count, MAX_REFLECTED_UNIFORM_FIELDS);
        return .{}, false;
    }

    plan.field_count = record.field_count;

    for field_index: 0..record.field_count - 1 {
        field := record.fields[field_index];
        member_index: s64 = -1;

        for index: 0..host.members.count - 1 {
            member := host.members[index];
            if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;
            if member.name != field.name continue;

            if member_index >= 0 {
                log_error("TypeGPU: host type '%' declares field '%' more than once", host.name, field.name);
                return .{}, false;
            }

            member_index = index;
        }

        if member_index < 0 {
            log_error("TypeGPU: host type '%' has no field '%' for reflected uniform '%'",
                      host.name, field.name, record.name);
            return .{}, false;
        }

        member := host.members[member_index];

        host_ok := false;
        if field.kind == .VEC4F_ARRAY {
            host_ok = uniform_host_vec4f_array(field.array_count, member.type);
        } else {
            host_ok = reflected_uniform_host_field(field.kind, member.type);
        }

        if !host_ok {
            log_error("TypeGPU: reflected uniform '%' field '%' has incompatible host type '%'",
                      record.name, field.name, type_info_name(member.type));
            return .{}, false;
        }

        size := uniformFieldSize(field.kind, field.array_count);

        if member.type.runtime_size != size {
            log_error("TypeGPU: reflected uniform '%' field '%' has host size %, expected %",
                      record.name, field.name, member.type.runtime_size, size);
            return .{}, false;
        }

        plan.fields[field_index] = .{
            source_offset = member.offset_in_bytes,
            target_offset = field.offset,
            size = size,
        };

        if member.offset_in_bytes != field.offset plan.direct = false;
    }

    if host.info.runtime_size != record.stride plan.direct = false;

    return plan, true;
}

reflected_uniform_host_field :: (kind: Uniform_Field_Kind, info: *Type_Info) -> bool {
    scalar, is_scalar := uniform_scalar_kind(info);

    if is_scalar {
        if kind == .F32 return scalar == .F32;
        if kind == .U32 return scalar == .U32;
        if kind == .I32 return scalar == .I32;
        return false;
    }

    input, is_vertex := vertex_input_type(info);

    if is_vertex {
        if kind == .VEC2F return input.wgsl_type == "vec2f";
        if kind == .VEC3F return input.wgsl_type == "vec3f";
        if kind == .VEC4F return input.wgsl_type == "vec4f";
    }

    if kind == .MAT4X4F return reflected_uniform_mat4(info);
    if kind == .VEC4F_ARRAY return false; // needs the field's count; checked by the caller

    return false;
}

reflected_uniform_mat4 :: (info: *Type_Info) -> bool {
    if !info return false;
    if info == type_info(WGPU_Matrix.Mat4) return true;

    if info.type != .ARRAY return false;

    array := cast(*Type_Info_Array) info;
    return array.array_type == .FIXED && array.array_count == 16 &&
           array.element_type && array.element_type.type == .FLOAT &&
           array.element_type.runtime_size == 4;
}

