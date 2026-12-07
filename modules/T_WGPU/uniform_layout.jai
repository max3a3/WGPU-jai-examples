// Uniform record schemas.
//
// A `Uniform_Record` describes one WGSL uniform struct and the host record uploaded into it: the
// member names, their WGSL representation, and their byte offsets. The Jai host type keeps its own
// fields (a packed 16-float array for a matrix, for example); the schema is what says that array is
// a `mat4x4f` with 16-byte alignment. `uniformRecordMatches` checks the host type against the
// schema before any upload, and `uniformStructDeclaration` emits the WGSL struct from the same
// data.

MAX_UNIFORM_FIELDS :: 10;

Uniform_Field_Kind :: enum {
    F32;
    U32;
    I32;
    VEC2F;
    VEC3F;
    VEC4F;
    MAT3X3F;
    MAT4X4F;
    VEC4F_ARRAY;
}

// One WGSL struct member: its identifier, representation, byte offset and, for a fixed array, its
// element count.
Uniform_Field :: struct {
    name: string;
    kind: Uniform_Field_Kind;
    offset: s64;
    array_count: s64;
}

// A WGSL uniform struct. `stride` is the struct size and must be a multiple of `align` (4, 8 or
// 16). Fields are stored in declaration order.
Uniform_Record :: struct {
    name: string;
    stride: s64;
    align: s64 = 16;
    field_count: s64;
    fields: [MAX_UNIFORM_FIELDS] Uniform_Field;
}

uniformField :: (name: string, kind: Uniform_Field_Kind, offset: s64, array_count: s64 = 0) -> Uniform_Field {
    return .{ name = name, kind = kind, offset = offset, array_count = array_count };
}

uniformF32 :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .F32, offset);
}

uniformU32 :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .U32, offset);
}

uniformI32 :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .I32, offset);
}

uniformVec2f :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .VEC2F, offset);
}

uniformVec3f :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .VEC3F, offset);
}

uniformVec4f :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .VEC4F, offset);
}

uniformMat4x4f :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .MAT4X4F, offset);
}

// A column-padded mat3x3f: three 16-byte columns in a 48-byte, 16-aligned block.
uniformMat3x3f :: (name: string, offset: s64) -> Uniform_Field {
    return uniformField(name, .MAT3X3F, offset);
}

// A fixed array of `count` vec4f values. Uniform array elements have a 16-byte stride.
uniformVec4fArray :: (name: string, offset: s64, count: s64) -> Uniform_Field {
    return uniformField(name, .VEC4F_ARRAY, offset, count);
}

// Copies `fields` into a record. More than MAX_UNIFORM_FIELDS fields invalidate the record.
uniformRecord :: (name: string, stride: s64, fields: [] Uniform_Field, align: s64 = 16) -> Uniform_Record {
    record: Uniform_Record;
    record.name = name;
    record.stride = stride;
    record.align = align;

    if fields.count > MAX_UNIFORM_FIELDS {
        log_error("TypeGPU: the uniform record '%' has % fields; at most % are supported",
                  name, fields.count, MAX_UNIFORM_FIELDS);
        record.field_count = -1;
        return record;
    }

    for field: fields {
        record.fields[record.field_count] = field;
        record.field_count += 1;
    }

    return record;
}

// The WGSL spelling, size and alignment of one field kind. An array field spells its element type
// here and its count in the struct declaration.
uniformFieldType :: (kind: Uniform_Field_Kind) -> string {
    if kind == .F32 return "f32";
    if kind == .U32 return "u32";
    if kind == .I32 return "i32";
    if kind == .VEC2F return "vec2f";
    if kind == .VEC3F return "vec3f";
    if kind == .VEC4F return "vec4f";
    if kind == .MAT3X3F return "mat3x3f";
    if kind == .MAT4X4F return "mat4x4f";
    if kind == .VEC4F_ARRAY return "array<vec4f>";

    return "";
}

uniformFieldSize :: (kind: Uniform_Field_Kind, array_count: s64 = 0) -> s64 {
    if kind == .F32 return 4;
    if kind == .U32 return 4;
    if kind == .I32 return 4;
    if kind == .VEC2F return 8;
    if kind == .VEC3F return 12;
    if kind == .VEC4F return 16;
    if kind == .MAT3X3F return 48;
    if kind == .MAT4X4F return 64;
    if kind == .VEC4F_ARRAY {
        if array_count <= 0 return 0;
        return array_count * 16;
    }

    return 0;
}

uniformFieldAlign :: (kind: Uniform_Field_Kind, array_count: s64 = 0) -> s64 {
    if kind == .F32 return 4;
    if kind == .U32 return 4;
    if kind == .I32 return 4;
    if kind == .VEC2F return 8;
    if kind == .VEC3F return 16;
    if kind == .VEC4F return 16;
    if kind == .MAT3X3F return 16;
    if kind == .MAT4X4F return 16;
    if kind == .VEC4F_ARRAY {
        if array_count <= 0 return 0;
        return 16;
    }

    return 0;
}

// The WGSL struct declaration for `record`. The caller frees the result.
uniformStructDeclaration :: (record: Uniform_Record) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder, "struct % {\n", record.name);

    for index: 0..record.field_count - 1 {
        field := record.fields[index];

        if field.kind == .VEC4F_ARRAY {
            print_to_builder(*builder, "    %: array<vec4f, %>,\n", field.name, field.array_count);
        } else {
            print_to_builder(*builder, "    %: %,\n", field.name, uniformFieldType(field.kind));
        }
    }

    append(*builder, "};");

    return builder_to_string(*builder);
}

// True when the record's fields are a valid WGSL uniform struct layout: unique usable names,
// natural declaration-order offsets, WGSL member alignment, and a struct size rounded to its 4-, 8-
// or 16-byte alignment.
uniformRecordValid :: (record: Uniform_Record) -> bool {
    if !valid_wgsl_name(record.name) {
        log_error("TypeGPU: '%' is not a usable WGSL struct name for a uniform record", record.name);
        return false;
    }

    if record.align != 4 && record.align != 8 && record.align != 16 {
        log_error("TypeGPU: the uniform record '%' has alignment %, expected 4, 8 or 16", record.name, record.align);
        return false;
    }

    if record.stride <= 0 || record.stride % record.align != 0 {
        log_error("TypeGPU: the uniform record '%' has a % byte size, which must be a positive multiple of %",
                  record.name, record.stride, record.align);
        return false;
    }

    if record.field_count <= 0 || record.field_count > MAX_UNIFORM_FIELDS {
        log_error("TypeGPU: the uniform record '%' has % fields", record.name, record.field_count);
        return false;
    }

    expected_offset: s64 = 0;

    for index: 0..record.field_count - 1 {
        field := record.fields[index];

        if !valid_wgsl_name(field.name) {
            log_error("TypeGPU: the uniform record '%' field '%' is not a usable WGSL identifier",
                      record.name, field.name);
            return false;
        }

        type_name := uniformFieldType(field.kind);
        size := uniformFieldSize(field.kind, field.array_count);

        if !type_name.count || size <= 0 {
            log_error("TypeGPU: the uniform record '%' field '%' has an unsupported kind",
                      record.name, field.name);
            return false;
        }

        if field.kind == .VEC4F_ARRAY && field.array_count <= 0 {
            log_error("TypeGPU: the uniform record '%' field '%' needs a positive array count",
                      record.name, field.name);
            return false;
        }

        field_alignment := uniformFieldAlign(field.kind, field.array_count);

        if field_alignment > record.align {
            log_error("TypeGPU: the uniform record '%' field '%' needs alignment %, but the struct alignment is %",
                      record.name, field.name, field_alignment, record.align);
            return false;
        }

        expected_offset = align_up(expected_offset, field_alignment);

        if field.offset != expected_offset {
            log_error("TypeGPU: the uniform record '%' field '%' is at byte %, but WGSL layout puts it at %",
                      record.name, field.name, field.offset, expected_offset);
            return false;
        }

        if field.offset + size > record.stride {
            log_error("TypeGPU: the uniform record '%' field '%' runs past the % byte struct",
                      record.name, field.name, record.stride);
            return false;
        }

        for prior: 0..index - 1 {
            if record.fields[prior].name == field.name {
                log_error("TypeGPU: the uniform record '%' has more than one field named '%'",
                          record.name, field.name);
                return false;
            }
        }

        expected_offset += size;
    }

    if align_up(expected_offset, record.align) != record.stride {
        log_error("TypeGPU: the uniform record '%' declares % bytes, but its fields round to %",
                  record.name, record.stride, align_up(expected_offset, record.align));
        return false;
    }

    return true;
}

// Checks a host type against the record: the same stored fields, in order, at the same offsets,
// with host sizes that match the WGSL representations, and the same total size. This is the
// pre-upload check that keeps a packed float array from being uploaded as something other than
// what the record says it is.
uniformRecordMatches :: (record: Uniform_Record, $T: Type) -> bool {
    return uniformRecordMatchesInfo(record, type_info(T));
}

// The runtime form used by bind group layouts, where only the reflected host type is available.
uniformRecordMatchesInfo :: (record: Uniform_Record, info: *Type_Info) -> bool {
    if !uniformRecordValid(record) return false;

    if !info || info.type != .STRUCT {
        log_error("TypeGPU: the uniform record '%' needs a struct host type", record.name);
        return false;
    }

    struct_info := cast(*Type_Info_Struct) info;

    if struct_info.status_flags & .INCOMPLETE {
        log_error("TypeGPU: the uniform record '%' host type is incomplete", record.name);
        return false;
    }

    stored: s64;

    for member: struct_info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;
        stored += 1;
    }

    if stored != record.field_count {
        log_error("TypeGPU: the uniform record '%' has % fields but the host type has %",
                  record.name, record.field_count, stored);
        return false;
    }

    index: s64;

    for member: struct_info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        field := record.fields[index];

        if member.name != field.name {
            log_error("TypeGPU: the uniform record '%' field % is '%' but the host type has '%'",
                      record.name, index, field.name, member.name);
            return false;
        }

        if member.offset_in_bytes != field.offset {
            log_error("TypeGPU: the uniform record '%' field '%' is at byte % in the host type and % in the schema",
                      record.name, member.name, member.offset_in_bytes, field.offset);
            return false;
        }

        if (field.kind == .F32 || field.kind == .U32 || field.kind == .I32) &&
           !uniform_host_scalar(field.kind, member.type) {
            log_error("TypeGPU: the uniform record '%' field '%' needs a % scalar host field",
                      record.name, member.name, uniformFieldType(field.kind));
            return false;
        }

        if field.kind == .VEC2F && !uniform_host_vec2f(member.type) {
            log_error("TypeGPU: the uniform record '%' field '%' needs a [2] float32 or Math.Vector2 host field",
                      record.name, member.name);
            return false;
        }

        if field.kind == .VEC4F_ARRAY && !uniform_host_vec4f_array(field.array_count, member.type) {
            log_error("TypeGPU: the uniform record '%' field '%' needs a [%][4] float32 host field",
                      record.name, member.name, field.array_count);
            return false;
        }

        if member.type.runtime_size != uniformFieldSize(field.kind, field.array_count) {
            log_error("TypeGPU: the uniform record '%' field '%' has host size %, but % needs %",
                      record.name, member.name, member.type.runtime_size,
                      uniformFieldType(field.kind),
                      uniformFieldSize(field.kind, field.array_count));
            return false;
        }

        index += 1;
    }

    if struct_info.runtime_size != record.stride {
        log_error("TypeGPU: the uniform record '%' is % bytes but the host type '%' is %",
                  record.name, record.stride, struct_info.name, struct_info.runtime_size);
        return false;
    }

    return true;
}

#scope_module

// The struct name of a reflected type, for diagnostics.
type_info_name :: (info: *Type_Info) -> string {
    if !info return "<unknown>";
    if info.type != .STRUCT return tprint("%", info.type);

    return (cast(*Type_Info_Struct) info).name;
}

align_up :: (value, alignment: s64) -> s64 {
    remainder := value % alignment;
    if remainder == 0 return value;
    return value + alignment - remainder;
}

uniform_records_equal :: (a, b: Uniform_Record) -> bool {
    if a.name != b.name || a.stride != b.stride || a.align != b.align return false;
    if a.field_count != b.field_count return false;

    for index: 0..a.field_count - 1 {
        left := a.fields[index];
        right := b.fields[index];

        if left.name != right.name || left.kind != right.kind || left.offset != right.offset ||
           left.array_count != right.array_count {
            return false;
        }
    }

    return true;
}
