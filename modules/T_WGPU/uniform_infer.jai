// Uniform records inferred from a host struct.
//
// `createUniform(root, T, initial)` uses this for a struct: the stored members must map
// unambiguously to WGSL uniform members, and the WGSL declaration offsets must equal the host
// offsets. The supported members are `u32`, `float32` and a pair of `float32`s (`vec2f`), which
// covers compact records such as `ZoomParams` and `BrushStroke`. Shapes with a choice of
// representation (vec3, matrices, arrays, padding) keep an explicit `Uniform_Record`.

// Derives the record for `T`. `name` overrides the struct name used in WGSL; an empty name uses the
// host type's name. Fails with a field diagnostic when a member has no mapping or the host bytes do
// not match the WGSL layout.
uniformRecordFromType :: ($T: Type, name := "") -> record: Uniform_Record, success: bool {
    info := type_info(T);

    if !info || info.type != .STRUCT {
        log_error("TypeGPU: an inferred uniform record needs a struct type");
        return .{}, false;
    }

    struct_info := cast(*Type_Info_Struct) info;

    if struct_info.status_flags & .INCOMPLETE {
        log_error("TypeGPU: the inferred uniform host type '%' is incomplete", struct_info.name);
        return .{}, false;
    }

    record.name = name;
    if !record.name.count record.name = struct_info.name;

    if !valid_wgsl_name(record.name) {
        log_error("TypeGPU: '%' is not a usable WGSL struct name for an inferred uniform record", record.name);
        return .{}, false;
    }

    offset: s64;
    alignment: s64 = 1;

    for member: struct_info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        kind, field_align, size, supported := inferred_uniform_field(member.type);

        if !supported {
            log_error("TypeGPU: the uniform field '%' has type '%', which has no unambiguous WGSL mapping",
                      member.name, type_info_name(member.type));
            return .{}, false;
        }

        if record.field_count >= MAX_UNIFORM_FIELDS {
            log_error("TypeGPU: the inferred uniform record '%' has more than % fields", record.name, MAX_UNIFORM_FIELDS);
            return .{}, false;
        }

        offset = align_up(offset, field_align);

        if offset != member.offset_in_bytes {
            log_error("TypeGPU: the uniform field '%' is at host byte %, but its WGSL layout puts it at %",
                      member.name, member.offset_in_bytes, offset);
            return .{}, false;
        }

        record.fields[record.field_count] = uniformField(member.name, kind, offset);
        record.field_count += 1;
        offset += size;
        alignment = max(alignment, field_align);
    }

    if record.field_count == 0 {
        log_error("TypeGPU: the inferred uniform record '%' has no stored fields", record.name);
        return .{}, false;
    }

    record.align = alignment;
    record.stride = align_up(offset, alignment);

    if record.stride != struct_info.runtime_size {
        log_error("TypeGPU: the inferred uniform record '%' is % bytes, but the host type is %",
                  record.name, record.stride, struct_info.runtime_size);
        return .{}, false;
    }

    if !uniformRecordValid(record) return .{}, false;

    return record, true;
}

#scope_module

// The WGSL kind and sizes of one supported field type.
inferred_uniform_field :: (info: *Type_Info) -> kind: Uniform_Field_Kind, alignment: s64, size: s64, supported: bool {
    kind, scalar := uniform_scalar_kind(info);

    if scalar return kind, 4, 4, true;

    input, vertex_ok := vertex_input_type(info);
    if vertex_ok && input.wgsl_type == "vec2f" return .VEC2F, 8, 8, true;

    return;
}

// The WGSL kind of a `float32` or unsigned `u32`. Shared with the runtime handle mapping, which
// cannot compare primitive type-info pointers across call sites.
uniform_scalar_kind :: (info: *Type_Info) -> kind: Uniform_Field_Kind, supported: bool {
    if !info return;

    if info.type == .FLOAT && info.runtime_size == 4 return .F32, true;

    if info.type == .INTEGER && info.runtime_size == 4 {
        if (cast(*Type_Info_Integer) info).signed return .I32, true;
        return .U32, true;
    }

    return;
}
