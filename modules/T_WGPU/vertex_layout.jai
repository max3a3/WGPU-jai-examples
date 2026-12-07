// Vertex input layouts derived from the compiler's reflection data.
//
// The application declares one struct per vertex record and passes a slice of it to
// `createVertexBuffer`. The field order, offsets and padding all come from `type_info(T)`, so the
// upload schema, the native vertex fetch descriptors and the generated WGSL `VertexInput` struct
// stay in step with a single Jai declaration.
//
// A struct maps to one attribute per stored field, in declaration order, with consecutive shader
// locations. Supported field types are `float32`, fixed arrays of two, three or four `float32`,
// and the installed Math module's `Vector2`, `Vector3` and `Vector4`, which are recognised by type
// identity.
//
// ```jai
// Vertex :: struct {
//     position: [2] float32;
//     color: [3] float32;
// }
//
// // stride 20, position at byte 0 -> Float32x2 / vec2f, color at byte 8 -> Float32x3 / vec3f
// layout, ok := tgpu.reflectVertexLayout(Vertex);
// defer tgpu.release(*layout);
// ```
Math :: #import "Math";
Reflection :: #import "Reflection";

// The struct name used for generated vertex inputs. A shader that wants the reflected attributes
// declares its vertex parameter as `input: VertexInput`; the pipeline prepends this definition.
VERTEX_INPUT_NAME :: "VertexInput";

// One reflected vertex attribute. `offset` and `size` describe the field's bytes inside the record;
// `format` is the native fetch format and `wgsl_type` is the matching WGSL input type.
Vertex_Field :: struct {
    name: string;
    offset: s64;
    size: s64;
    format: WGPUVertexFormat;
    wgsl_type: string;
    shader_location: u32;
}

// The layout of one vertex record type. `stride` is the record size including interior and trailing
// padding; `alignment` is the record alignment. `fields` is in declaration order.
Vertex_Layout :: struct {
    stride: s64;
    alignment: s64;
    fields: [..] Vertex_Field;
}

// Derives the vertex layout of `T`. Fails, naming the type and field, for non-struct types, unions,
// incomplete types, overlapping stored members, unusable WGSL names, fields that are not 4-byte
// aligned or run past the stride, and field types without a vertex format mapping. The caller
// releases the result.
reflectVertexLayout :: ($T: Type) -> layout: Vertex_Layout, success: bool {
    return vertex_layout_derive(type_info(T));
}

// The native descriptors for `layout`, one per field in declaration order. The caller frees the
// returned array.
vertexAttributes :: (layout: *Vertex_Layout) -> [..] WGPUVertexAttribute {
    return vertex_layout_attributes(layout.*);
}

// The WGSL `VertexInput` struct declaration for `layout`, ready to prepend to a vertex stage. The
// caller frees the returned string.
vertexInputDeclaration :: (layout: *Vertex_Layout) -> string {
    return vertex_layout_input(layout.*);
}

// Releases the field array and clears the layout. Repeated release is safe.
release :: (layout: *Vertex_Layout) {
    vertex_layout_free(layout);
    layout.stride = 0;
    layout.alignment = 0;
}

#scope_module

// A field's native format, WGSL spelling and storage size.
Vertex_Input_Type :: struct {
    format: WGPUVertexFormat;
    wgsl_type: string;
    size: s64;
}

// The concrete type argument of a reflected generic instance such as `Typed_Uniform(T)`,
// `Mutable(T)` or `Scalar_Storage(T)`, or null for another type.
reflected_generic_element_type :: (info: *Type_Info, struct_name: string) -> *Type_Info {
    if !info || info.type != .STRUCT return null;

    struct_info := cast(*Type_Info_Struct) info;

    if struct_info.name != struct_name || struct_info.specified_parameters.count != 1 return null;

    parameter := struct_info.specified_parameters[0];

    if !struct_info.constant_storage.data || parameter.offset_into_constant_storage < 0 return null;

    element := (cast(*Type) (struct_info.constant_storage.data + parameter.offset_into_constant_storage)).*;

    return cast(*Type_Info) element;
}

reflected_struct_preflight :: (info: *Type_Info, kind: string) -> struct_info: *Type_Info_Struct, success: bool {    if !info {
        log_error("TypeGPU: a % type needs reflection data", kind);
        return null, false;
    }

    if info.type != .STRUCT {
        log_error("TypeGPU: a % type must be a struct, not a %", kind, info.type);
        return null, false;
    }

    result := cast(*Type_Info_Struct) info;

    if result.textual_flags & .UNION {
        log_error("TypeGPU: the % type '%' is a union; % types must be structs", kind, result.name, kind);
        return null, false;
    }

    if result.textual_flags & .TYPE_INFO_NONE {
        log_error("TypeGPU: the % type '%' has no reflection data", kind, result.name);
        return null, false;
    }

    if result.status_flags & .INCOMPLETE {
        log_error("TypeGPU: the % type '%' is incomplete", kind, result.name);
        return null, false;
    }

    return result, true;
}

// Derives a layout from compiler type information. Every failure frees the fields collected so
// far and names the vertex type and, where one applies, the field.
vertex_layout_derive :: (info: *Type_Info) -> layout: Vertex_Layout, success: bool {
    struct_info, ready := reflected_struct_preflight(info, "vertex");

    if !ready return .{}, false;

    layout.stride = struct_info.info.runtime_size;
    layout.alignment = cast(s64) struct_info.alignment;

    if layout.stride <= 0 || layout.stride % 4 != 0 {
        log_error("TypeGPU: the vertex type '%' has a % byte stride, which must be a positive multiple of 4", struct_info.name, layout.stride);
        return .{}, false;
    }

    if layout.alignment <= 0 || layout.stride % layout.alignment != 0 {
        log_error("TypeGPU: the vertex type '%' has an unusable alignment % for its % byte stride", struct_info.name, layout.alignment, layout.stride);
        return .{}, false;
    }

    for member: struct_info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        input_type, supported := vertex_input_type(member.type);

        if !supported {
            log_error("TypeGPU: the vertex type '%' field '%' has no vertex format mapping", struct_info.name, member.name);
            return vertex_layout_reject(*layout);
        }

        if !valid_wgsl_name(member.name) {
            log_error("TypeGPU: the vertex type '%' field '%' is not a usable WGSL identifier", struct_info.name, member.name);
            return vertex_layout_reject(*layout);
        }

        if member.offset_in_bytes < 0 || member.offset_in_bytes % 4 != 0 {
            log_error("TypeGPU: the vertex type '%' field '%' is at byte %, which is not 4-byte aligned", struct_info.name, member.name, member.offset_in_bytes);
            return vertex_layout_reject(*layout);
        }

        if member.offset_in_bytes + input_type.size > layout.stride {
            log_error("TypeGPU: the vertex type '%' field '%' runs past the % byte stride", struct_info.name, member.name, layout.stride);
            return vertex_layout_reject(*layout);
        }

        for existing: layout.fields {
            if existing.name == member.name {
                log_error("TypeGPU: the vertex type '%' has more than one field named '%'", struct_info.name, member.name);
                return vertex_layout_reject(*layout);
            }

            if member.offset_in_bytes < existing.offset + existing.size && existing.offset < member.offset_in_bytes + input_type.size {
                log_error("TypeGPU: the vertex type '%' fields '%' and '%' overlap", struct_info.name, existing.name, member.name);
                return vertex_layout_reject(*layout);
            }
        }

        array_add(*layout.fields, Vertex_Field.{
            name = member.name,
            offset = member.offset_in_bytes,
            size = input_type.size,
            format = input_type.format,
            wgsl_type = input_type.wgsl_type,
            shader_location = cast(u32) layout.fields.count,
        });
    }

    if layout.fields.count == 0 {
        log_error("TypeGPU: the vertex type '%' has no stored fields", struct_info.name);
        return vertex_layout_reject(*layout);
    }

    return layout, true;
}

// Maps one field type to its native format and WGSL input type. Math vectors are matched by type
// identity and then validated against their packed component representation.
vertex_input_type :: (info: *Type_Info) -> result: Vertex_Input_Type, found: bool {
    if !info return .{}, false;

    if info.type == .FLOAT {
        if info.runtime_size != 4 return .{}, false;
        return .{ format = .Float32, wgsl_type = "f32", size = 4 }, true;
    }

    if info.type == .ARRAY {
        array := cast(*Type_Info_Array) info;

        if array.array_type != .FIXED return .{}, false;
        if !array.element_type || array.element_type.type != .FLOAT || array.element_type.runtime_size != 4 return .{}, false;

        size := array.array_count * 4;

        if array.array_count == 2 return .{ format = .Float32x2, wgsl_type = "vec2f", size = size }, true;
        if array.array_count == 3 return .{ format = .Float32x3, wgsl_type = "vec3f", size = size }, true;
        if array.array_count == 4 return .{ format = .Float32x4, wgsl_type = "vec4f", size = size }, true;

        return .{}, false;
    }

    if info.type == .STRUCT {
        if info == type_info(Math.Vector2) {
            if !math_vector_matches(cast(*Type_Info_Struct) info, .[ "x", "y" ]) return .{}, false;
            return .{ format = .Float32x2, wgsl_type = "vec2f", size = 8 }, true;
        }

        if info == type_info(Math.Vector3) {
            if !math_vector_matches(cast(*Type_Info_Struct) info, .[ "x", "y", "z" ]) return .{}, false;
            return .{ format = .Float32x3, wgsl_type = "vec3f", size = 12 }, true;
        }

        if info == type_info(Math.Vector4) {
            if !math_vector_matches(cast(*Type_Info_Struct) info, .[ "x", "y", "z", "w" ]) return .{}, false;
            return .{ format = .Float32x4, wgsl_type = "vec4f", size = 16 }, true;
        }

        return .{}, false;
    }

    return .{}, false;
}

// Checks that a Math vector still stores exactly `components`, as consecutive `float32` members at
// four-byte offsets, matching `stdlib/internal/numerics/math_types.jai`.
math_vector_matches :: (info: *Type_Info_Struct, components: [] string) -> bool {
    if info.info.runtime_size != cast(s64) components.count * 4 return false;
    if info.alignment != 4 return false;

    for name: components {
        index := it_index;
        component := Reflection.get_struct_field_info(info, name);

        if !component return false;
        if component.type.type != .FLOAT || component.type.runtime_size != 4 return false;
        if component.offset_in_bytes != cast(s64) index * 4 return false;
    }

    for member: info.members {
        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        matched := false;

        for name: components {
            if member.name == name matched = true;
        }

        if !matched return false;
    }

    return true;
}

// Frees the collected fields and returns the empty failure value.
vertex_layout_reject :: (layout: *Vertex_Layout) -> result: Vertex_Layout, success: bool {
    vertex_layout_free(layout);
    return result, false;
}

// Frees the field array without clearing the rest of the layout.
vertex_layout_free :: (layout: *Vertex_Layout) {
    array_reset(*layout.fields);
}

// One native descriptor per field, in declaration order.
vertex_layout_attributes :: (layout: Vertex_Layout) -> [..] WGPUVertexAttribute {
    attributes: [..] WGPUVertexAttribute;
    array_resize(*attributes, layout.fields.count);

    for field, index: layout.fields {
        attributes[index].format = field.format;
        attributes[index].offset = cast(u64) field.offset;
        attributes[index].shaderLocation = field.shader_location;
    }

    return attributes;
}

// The generated `VertexInput` struct. `VertexInput` is reserved for reflected vertex inputs.
vertex_layout_input :: (layout: Vertex_Layout) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder, "struct % {\n", VERTEX_INPUT_NAME);

    for field: layout.fields {
        print_to_builder(*builder, "    @location(%) %: %,\n", field.shader_location, field.name, field.wgsl_type);
    }

    append(*builder, "};");

    return builder_to_string(*builder);
}

// True for a WGSL identifier that is usable as a struct member name. Generated declarations and
// reflected fields share these rules.
valid_wgsl_name :: (name: string) -> bool {
    if name.count == 0 return false;

    first := name.data[0];

    if !alpha_byte(first) return false;

    if name.count > 1 {
        for index: 1..name.count - 1 {
            byte := name.data[index];

            if !alpha_byte(byte) && !digit_byte(byte) && byte != #char "_" return false;
        }
    }

    // Identifiers with two leading underscores are reserved by WGSL.
    if name.count > 1 && name.data[0] == #char "_" && name.data[1] == #char "_" return false;

    for RESERVED_WGSL_NAMES {
        if name == it return false;
    }

    return true;
}

alpha_byte :: (byte: u8) -> bool {
    return (byte >= #char "a" && byte <= #char "z") || (byte >= #char "A" && byte <= #char "Z");
}

digit_byte :: (byte: u8) -> bool {
    return byte >= #char "0" && byte <= #char "9";
}

RESERVED_WGSL_NAMES :: string.[
    "alias", "break", "case", "const", "const_assert", "continue", "continuing",
    "default", "diagnostic", "discard", "else", "enable", "false", "fn", "for",
    "if", "let", "loop", "override", "requires", "return", "struct", "switch",
    "true", "var", "while",
    "bool", "f16", "f32", "i32", "u32",
    "vec2f", "vec3f", "vec4f", "vec2i", "vec3i", "vec4i", "vec2u", "vec3u", "vec4u",
    "mat2x2f", "mat2x3f", "mat2x4f", "mat3x2f", "mat3x3f", "mat3x4f",
    "mat4x2f", "mat4x3f", "mat4x4f",
];
