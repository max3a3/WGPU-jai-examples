// CPU-only WGSL interface reflection: public results and the declaration index.
MAX_REFLECTED_BINDINGS :: 8;
MAX_REFLECTED_VERTEX_INPUTS :: 16;

WGSL_Source_File :: struct {
    path: string;
    source: string;
}

// The two buffer interfaces the opt-in selector reflects, plus the sampled texture and sampler
// pair. Uniform records carry a host layout; storage bindings carry only their element stride and
// bind the caller's actual range.
WGSL_Buffer_Kind :: enum {
    UNIFORM;
    STORAGE_READ;
    STORAGE_READ_WRITE;
}

WGSL_Resource_Kind :: enum {
    BUFFER;
    TEXTURE_2D;
    SAMPLER;
}

// A flat compute storage record: packed four-byte `u32` and `atomic<u32>` members. The minimum
// binding size is the record's byte size; runtime arrays keep their element stride instead.
MAX_STORAGE_RECORD_FIELDS :: 8;

WGSL_Storage_Field :: struct {
    name: string;
    atomic: bool;
    offset: u32;
}

WGSL_Storage_Record :: struct {
    name: string;
    field_count: s64;
    min_size: u64;
    fields: [MAX_STORAGE_RECORD_FIELDS] WGSL_Storage_Field;
}

WGSL_Reflected_Binding :: struct {
    name: string;
    group: u32;
    binding: u32;
    visibility: WGPUShaderStage;
    address_space: string;
    record: Uniform_Record;
    storage_record: WGSL_Storage_Record;
    buffer_kind: WGSL_Buffer_Kind;
    storage_stride: u64;
    resource_kind: WGSL_Resource_Kind = .BUFFER;
    file: s64;
    line: s32;
    column: s32;
}

WGSL_Vertex_Input :: struct {
    name: string;
    location: u32;
    wgsl_type: string;
    format: WGPUVertexFormat;
    file: s64;
    line: s32;
    column: s32;
}

// One module-scope resource declaration, whether or not an entry point reads it.
WGSL_Declared_Binding :: struct {
    name: string;
    group: u32;
    binding: u32;
    address_space: string;
}

// `source` and all names borrow owned source bytes. `files[*].source` are views into `source`.
// Copying this struct borrows the same allocation; only one owner should call `release`.
// Selection outputs are fixed-capacity values; the underscore fields retain the parse index until
// release so callers can select another pair of entry points without reading the files again.
WGSL_Reflection :: struct {
    source: string;
    file_count: s64;
    files: [..] WGSL_Source_File;
    binding_count: s64;
    bindings: [MAX_REFLECTED_BINDINGS] WGSL_Reflected_Binding;
    vertex_input_count: s64;
    vertex_inputs: [MAX_REFLECTED_VERTEX_INPUTS] WGSL_Vertex_Input;
    vertex_entry: string;
    fragment_entry: string;

    _file_starts: [..] s64;
    _structs: [..] WGSL_Struct_Decl;
    _aliases: [..] WGSL_Alias_Decl;
    _globals: [..] WGSL_Resource_Decl;
    _functions: [..] WGSL_Function_Decl;
}

WGSL_Location :: struct {
    file: s64;
    line: s32;
    column: s32;
}

WGSL_Attribute_Argument :: enum {
    NONE;
    LITERAL;
    EXPRESSION;
}

WGSL_Attribute :: struct {
    name: string;
    value: s64;
    argument: WGSL_Attribute_Argument;
    location: WGSL_Location;
}

// Generic supported types are canonicalized to their shorthand spelling. Arrays are recognized so
// active uniform arrays can be rejected explicitly rather than guessed. `generic_arg` holds the
// first generic argument (`f32` for `texture_2d<f32>`).
WGSL_Type_Ref :: struct {
    name: string;
    location: WGSL_Location;
    is_array: bool;
    // Runtime-sized `array<T>` (no count) vs a fixed `array<T, N>`.
    is_runtime_array: bool;
    array_element_name: string;
    // A supported positive literal count for a fixed array; zero when absent or non-literal.
    array_count: s64;
    generic_arg: string;
    generic: bool;
}

WGSL_Struct_Field :: struct {
    name: string;
    type: WGSL_Type_Ref;
    attributes: [..] WGSL_Attribute;
    location: WGSL_Location;
}

WGSL_Struct_Decl :: struct {
    name: string;
    fields: [..] WGSL_Struct_Field;
    attributes: [..] WGSL_Attribute;
    location: WGSL_Location;
}

WGSL_Alias_Decl :: struct {
    name: string;
    type: WGSL_Type_Ref;
    attributes: [..] WGSL_Attribute;
    location: WGSL_Location;
}

WGSL_Resource_Decl :: struct {
    name: string;
    address_space: string;
    // `read` or `read_write` for a storage resource; empty for a uniform.
    access: string;
    type: WGSL_Type_Ref;
    group: s64;
    binding: s64;
    attributes: [..] WGSL_Attribute;
    location: WGSL_Location;
}

WGSL_Param_Decl :: struct {
    name: string;
    type: WGSL_Type_Ref;
    attributes: [..] WGSL_Attribute;
    location: WGSL_Location;
}

WGSL_Name_Use :: struct {
    name: string;
    location: WGSL_Location;
}

WGSL_Function_Decl :: struct {
    name: string;
    params: [..] WGSL_Param_Decl;
    result: WGSL_Type_Ref;
    attributes: [..] WGSL_Attribute;
    result_attributes: [..] WGSL_Attribute;
    stage: WGPUShaderStage;
    body_start: s64;
    body_end: s64;
    location: WGSL_Location;
    calls: [..] string;
    references: [..] WGSL_Name_Use;
}

#scope_module

wgsl_attr_value :: (attributes: [] WGSL_Attribute, name: string) -> value: s64, found: bool {
    for attribute: attributes {
        if attribute.name == name return attribute.value, true;
    }
    return -1, false;
}

wgsl_has_attr :: (attributes: [] WGSL_Attribute, name: string) -> bool {
    for attribute: attributes if attribute.name == name return true;
    return false;
}

wgsl_token_location :: (shader: *WGSL_Reflection, token: WGSL_Token) -> WGSL_Location {
    result: WGSL_Location;
    for start, index: shader._file_starts {
        if token.line < start break;
        result.file = index;
    }
    result.line = token.line - cast(s32) shader._file_starts[result.file] + 1;
    result.column = token.column;
    return result;
}

wgsl_reflect_error :: (shader: *WGSL_Reflection, location: WGSL_Location, message: string) -> string {
    return sprint("TypeGPU: % at %:%:%", message, shader.files[location.file].path, location.line, location.column);
}

// Finds a named struct, following aliases. The returned index is -1 when no struct is reachable.
wgsl_find_struct :: (shader: *WGSL_Reflection, type: WGSL_Type_Ref) -> s64 {
    current := type;
    for 0..(shader._aliases.count + 1) {
        if current.is_array || current.generic return -1;
        for decl, index: shader._structs if decl.name == current.name return index;
        alias_index := wgsl_find_alias(shader, current.name);
        if alias_index < 0 return -1;
        current = shader._aliases[alias_index].type;
    }
    return -1;
}

wgsl_find_alias :: (shader: *WGSL_Reflection, name: string) -> s64 {
    for decl, index: shader._aliases if decl.name == name return index;
    return -1;
}

WGSL_Uniform_Resolver :: struct {
    shader: *WGSL_Reflection;
    resource: WGSL_Resource_Decl;
    struct_visits: [..] bool;
    alias_visits: [..] bool;
    error: string;
}

WGSL_Resolved_Type :: struct {
    kind: Uniform_Field_Kind;
    struct_index: s64;
    is_struct: bool;
    array_count: s64;
}

wgsl_uniform_record :: (shader: *WGSL_Reflection, resource: WGSL_Resource_Decl) -> record: Uniform_Record, success: bool, error: string {
    resolver := WGSL_Uniform_Resolver.{ shader = shader, resource = resource };
    array_resize(*resolver.struct_visits, shader._structs.count);
    array_resize(*resolver.alias_visits, shader._aliases.count);
    defer array_free(resolver.struct_visits);
    defer array_free(resolver.alias_visits);

    if wgsl_has_attr(resource.attributes, "size") || wgsl_has_attr(resource.attributes, "align") {
        return record, false, wgsl_reflect_error(shader, resource.location,
            "unsupported uniform interface: explicit @size/@align layout on a resource");
    }
    resolved, ok := wgsl_uniform_resolve_type(*resolver, resource.type);
    if !ok return record, false, resolver.error;
    if !resolved.is_struct {
        return record, false, wgsl_reflect_error(shader, resource.location,
            tprint("uniform resource '%' must use a named struct type", resource.name));
    }

    decl := shader._structs[resolved.struct_index];
    if decl.fields.count == 0 || decl.fields.count > MAX_UNIFORM_FIELDS {
        return record, false, wgsl_reflect_error(shader, decl.location,
            tprint("uniform struct '%' has % fields; at most % are supported", decl.name, decl.fields.count, MAX_UNIFORM_FIELDS));
    }
    record.name = decl.name;
    cursor: s64;
    for field: decl.fields {
        leaf, resolved_ok := wgsl_uniform_resolve_type(*resolver, field.type);
        if !resolved_ok return record, false, resolver.error;
        if leaf.is_struct {
            return record, false, wgsl_reflect_error(shader, field.location,
                tprint("unsupported uniform interface: nested struct field '%' in '%'", field.name, decl.name));
        }
        alignment := uniformFieldAlign(leaf.kind, leaf.array_count);
        offset := align_up(cursor, alignment);
        record.fields[record.field_count] = uniformField(field.name, leaf.kind, offset,
                                                         leaf.array_count);
        record.field_count += 1;
        cursor = offset + uniformFieldSize(leaf.kind, leaf.array_count);
    }
    natural_align: s64 = 4;
    for index: 0..record.field_count - 1 {
        natural_align = max(natural_align, uniformFieldAlign(record.fields[index].kind,
                                                              record.fields[index].array_count));
    }
    record.align = natural_align;
    record.stride = align_up(cursor, record.align);
    return record, true, "";
}

wgsl_uniform_resolve_type :: (resolver: *WGSL_Uniform_Resolver, type: WGSL_Type_Ref) -> result: WGSL_Resolved_Type, success: bool {
    if type.is_array {
        if type.is_runtime_array || type.array_element_name != "vec4f" || type.array_count <= 0 ||
           type.array_count > MAX_S64 / 16 {
            resolver.error = wgsl_reflect_error(resolver.shader, type.location,
                tprint("unsupported uniform interface: array field in resource '%'; use a fixed array<vec4f, N>",
                       resolver.resource.name));
            return result, false;
        }
        return .{ kind = .VEC4F_ARRAY, array_count = type.array_count }, true;
    }
    if type.generic {
        resolver.error = wgsl_reflect_error(resolver.shader, type.location,
            tprint("unsupported uniform interface: generic type '%' in resource '%'", type.name, resolver.resource.name));
        return result, false;
    }

    kind, primitive := wgsl_uniform_primitive(type.name);
    if primitive return .{ kind = kind }, true;
    if type.name == "f16" {
        resolver.error = wgsl_reflect_error(resolver.shader, type.location,
            tprint("unsupported uniform interface: f16 field in resource '%'", resolver.resource.name));
        return result, false;
    }

    alias_index := wgsl_find_alias(resolver.shader, type.name);
    if alias_index >= 0 {
        if resolver.alias_visits[alias_index] {
            resolver.error = wgsl_reflect_error(resolver.shader, type.location,
                tprint("cyclic active type involving alias '%' for resource '%'", type.name, resolver.resource.name));
            return result, false;
        }
        resolver.alias_visits[alias_index] = true;
        result, success = wgsl_uniform_resolve_type(resolver, resolver.shader._aliases[alias_index].type);
        resolver.alias_visits[alias_index] = false;
        return result, success;
    }

    for decl, index: resolver.shader._structs {
        if decl.name != type.name continue;
        if resolver.struct_visits[index] {
            resolver.error = wgsl_reflect_error(resolver.shader, type.location,
                tprint("cyclic active type involving struct '%' for resource '%'", type.name, resolver.resource.name));
            return result, false;
        }
        resolver.struct_visits[index] = true;
        if wgsl_has_attr(decl.attributes, "size") || wgsl_has_attr(decl.attributes, "align") {
            resolver.error = wgsl_reflect_error(resolver.shader, decl.location,
                tprint("unsupported uniform interface: explicit @size/@align layout on '%'", decl.name));
            return result, false;
        }
        for field: decl.fields {
            if wgsl_has_attr(field.attributes, "size") || wgsl_has_attr(field.attributes, "align") {
                resolver.error = wgsl_reflect_error(resolver.shader, field.location,
                    tprint("unsupported uniform interface: explicit @size/@align layout on field '%'", field.name));
                return result, false;
            }
            _, ok := wgsl_uniform_resolve_type(resolver, field.type);
            if !ok return result, false;
        }
        resolver.struct_visits[index] = false;
        return .{ struct_index = index, is_struct = true }, true;
    }

    resolver.error = wgsl_reflect_error(resolver.shader, type.location,
        tprint("unknown active type '%' for resource '%'", type.name, resolver.resource.name));
    return result, false;
}

wgsl_uniform_primitive :: (name: string) -> kind: Uniform_Field_Kind, found: bool {
    if name == "f32" return .F32, true;
    if name == "u32" return .U32, true;
    if name == "i32" return .I32, true;
    if name == "vec2f" return .VEC2F, true;
    if name == "vec3f" return .VEC3F, true;
    if name == "vec4f" return .VEC4F, true;
    if name == "mat3x3f" return .MAT3X3F, true;
    if name == "mat4x4f" return .MAT4X4F, true;
    return .F32, false;
}
