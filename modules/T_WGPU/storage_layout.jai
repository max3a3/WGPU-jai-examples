// WGSL storage layouts derived from the compiler's reflection data.
//
// A storage array's element layout is not the host record layout. WGSL rounds each member up to its
// alignment (a `vec2f` to 8 bytes, a `vec3f` and `vec4f` to 16) and pads the struct to its largest
// member alignment, so a Jai record often needs packing before upload. This file derives the
// offsets, element size and array stride independently of the vertex fetch layout, and emits the
// matching WGSL struct declaration.
//
// Supported members are the same reflected scalar and vector types as vertex inputs plus 32-bit
// integers (`float32`, `u32`, `s32`, fixed arrays of two, three or four `float32`, and the Math
// module's `Vector2`, `Vector3` and `Vector4`) and a trusted column-major `WGPU_Matrix.Mat4`
// (`mat4x4f`, 16-byte aligned, 64 bytes). A `vec3f` keeps its 12-byte size but requires 16-byte
// alignment.
//
// ```jai
// ParticleData :: struct {
//     position: [2] float32; // vec2f at 0
//     velocity: [2] float32; // vec2f at 8
//     seed: float32;         // f32 at 16
// }
//
// // element size 24, alignment 8, array stride 24
// layout, ok := tgpu.storageLayout(ParticleData);
// defer tgpu.release(*layout);
// ```

// One member of a WGSL storage struct. `host_offset` is where the field sits in the Jai record and
// `offset` is where it sits in the encoded WGSL record.
Storage_Field :: struct {
    name: string;
    host_offset: s64;
    offset: s64;
    size: s64;
    alignment: s64;
    wgsl_type: string;
}

// The WGSL storage layout of one element type. `size` is the encoded element size, `alignment` its
// alignment and `array_stride` the distance between elements.
Storage_Layout :: struct {
    name: string;
    size: s64;
    alignment: s64;
    array_stride: s64;
    fields: [..] Storage_Field;
}

// Derives the storage layout of `T`. Fails, naming the type and field, for non-struct types, unions,
// incomplete types, unusable type or member names, unsupported member types and members that would
// produce an invalid layout. The caller releases the result.
storageLayout :: ($T: Type) -> layout: Storage_Layout, success: bool {
    return storage_layout_derive(type_info(T));
}

// The WGSL struct declaration for `layout`, ready to place before a storage binding. The caller
// frees the returned string.
storageStructDeclaration :: (layout: *Storage_Layout) -> string {
    return storage_struct_declaration(layout.*);
}

// True when a host record of `host_size` bytes already has the storage layout: every member offset
// matches and the host record size equals both the encoded element size and the array stride. Such
// values can be uploaded directly instead of being packed.
storageLayoutIsDirect :: (layout: *Storage_Layout, host_size: s64) -> bool {
    return storage_layout_is_direct(layout.*, host_size);
}

// Releases the field array and clears the layout. Repeated release is safe.
release :: (layout: *Storage_Layout) {
    storage_layout_free(layout);
    layout.size = 0;
    layout.alignment = 0;
    layout.array_stride = 0;
}

#scope_module

// A field's encoded size, alignment and WGSL spelling.
Storage_Field_Type :: struct {
    size: s64;
    alignment: s64;
    wgsl_type: string;
}

// Derives a storage layout from compiler type information. Every failure frees the fields collected
// so far and names the storage type and, where one applies, the field.
storage_layout_derive :: (info: *Type_Info) -> layout: Storage_Layout, success: bool {
    struct_info, ready := reflected_struct_preflight(info, "storage");

    if !ready return .{}, false;

    if !valid_wgsl_name(struct_info.name) {
        log_error("TypeGPU: the storage type '%' needs a usable WGSL type name", struct_info.name);
        return .{}, false;
    }

    layout.name = struct_info.name;

    cursor: s64 = 0;
    max_alignment: s64 = 1;

    for member: struct_info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        field_type, supported := storage_field_type(member.type);

        if !supported {
            log_error("TypeGPU: the storage type '%' field '%' has no WGSL storage mapping", struct_info.name, member.name);
            return storage_layout_reject(*layout);
        }

        if field_type.size != member.type.runtime_size {
            log_error("TypeGPU: the storage type '%' field '%' has no stable encoded size", struct_info.name, member.name);
            return storage_layout_reject(*layout);
        }

        if !valid_wgsl_name(member.name) {
            log_error("TypeGPU: the storage type '%' field '%' is not a usable WGSL identifier", struct_info.name, member.name);
            return storage_layout_reject(*layout);
        }

        if member.offset_in_bytes < 0 {
            log_error("TypeGPU: the storage type '%' field '%' has no host offset", struct_info.name, member.name);
            return storage_layout_reject(*layout);
        }

        for existing: layout.fields {
            if existing.name == member.name {
                log_error("TypeGPU: the storage type '%' has more than one field named '%'", struct_info.name, member.name);
                return storage_layout_reject(*layout);
            }
        }

        offset := storage_align_up(cursor, field_type.alignment);

        array_add(*layout.fields, Storage_Field.{
            name = member.name,
            host_offset = member.offset_in_bytes,
            offset = offset,
            size = field_type.size,
            alignment = field_type.alignment,
            wgsl_type = field_type.wgsl_type,
        });

        cursor = offset + field_type.size;
        if field_type.alignment > max_alignment max_alignment = field_type.alignment;
    }

    if layout.fields.count == 0 {
        log_error("TypeGPU: the storage type '%' has no stored fields", struct_info.name);
        return storage_layout_reject(*layout);
    }

    layout.alignment = max_alignment;
    layout.size = storage_align_up(cursor, max_alignment);
    layout.array_stride = storage_align_up(layout.size, max_alignment);

    if layout.size % 4 != 0 || layout.size <= 0 {
        log_error("TypeGPU: the storage type '%' has an unusable element size %", struct_info.name, layout.size);
        return storage_layout_reject(*layout);
    }

    return layout, true;
}

// Maps a member type to its encoded size, alignment and WGSL spelling. Reuses the reflected
// scalar/vector mapping and applies WGSL's storage alignment rules. `u32` members (flags and
// indices) use four bytes like a scalar.
storage_field_type :: (info: *Type_Info) -> result: Storage_Field_Type, found: bool {
    if info && info.type == .INTEGER {
        if info.runtime_size != 4 return .{}, false;

        integer := cast(*Type_Info_Integer) info;

        if integer.signed return .{ size = 4, alignment = 4, wgsl_type = "i32" }, true;
        return .{ size = 4, alignment = 4, wgsl_type = "u32" }, true;
    }

    // A trusted column-major matrix: 16 floats already in WGSL's 64-byte mat4x4f order.
    if info && reflected_uniform_mat4(info) {
        return .{ size = 64, alignment = 16, wgsl_type = "mat4x4f" }, true;
    }

    input_type, supported := vertex_input_type(info);

    if !supported return .{}, false;

    if input_type.wgsl_type == "f32" return .{ size = 4, alignment = 4, wgsl_type = "f32" }, true;
    if input_type.wgsl_type == "vec2f" return .{ size = 8, alignment = 8, wgsl_type = "vec2f" }, true;
    if input_type.wgsl_type == "vec3f" return .{ size = 12, alignment = 16, wgsl_type = "vec3f" }, true;
    if input_type.wgsl_type == "vec4f" return .{ size = 16, alignment = 16, wgsl_type = "vec4f" }, true;

    return .{}, false;
}

// The WGSL struct declaration, members in declaration order. WGSL derives the same offsets from
// those declarations that the layout did.
storage_struct_declaration :: (layout: Storage_Layout) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder, "struct % {\n", layout.name);

    for field: layout.fields {
        print_to_builder(*builder, "    %: %,\n", field.name, field.wgsl_type);
    }

    append(*builder, "};");

    return builder_to_string(*builder);
}

storage_layout_is_direct :: (layout: Storage_Layout, host_size: s64) -> bool {
    if layout.size != host_size return false;
    if layout.array_stride != host_size return false;

    for field: layout.fields {
        if field.offset != field.host_offset return false;
    }

    return true;
}

// Frees the collected fields and returns the empty failure value.
storage_layout_reject :: (layout: *Storage_Layout) -> result: Storage_Layout, success: bool {
    storage_layout_free(layout);
    return result, false;
}

storage_layout_free :: (layout: *Storage_Layout) {
    array_reset(*layout.fields);
}

storage_align_up :: (value, alignment: s64) -> s64 {
    return (value + alignment - 1) / alignment * alignment;
}
