// Host-type checks for uniform record members and scalar bindings.

// True when the host member is the 4-byte scalar of the field's kind and signedness.
uniform_host_scalar :: (kind: Uniform_Field_Kind, info: *Type_Info) -> bool {
    if !info || info.runtime_size != 4 return false;
    if kind == .F32 return info.type == .FLOAT;
    if info.type != .INTEGER return false;

    signed := (cast(*Type_Info_Integer) info).signed;

    if kind == .I32 return signed;
    if kind == .U32 return !signed;

    return false;
}

// True for a fixed `[2] float32` or an identity-checked Math.Vector2 host field.
uniform_host_vec2f :: (info: *Type_Info) -> bool {
    input, supported := vertex_input_type(info);
    return supported && input.wgsl_type == "vec2f";
}

// True for a fixed `[count][4] float32` host array, the shape a vec4f array uploads from.
uniform_host_vec4f_array :: (count: s64, info: *Type_Info) -> bool {
    if !info || info.type != .ARRAY || count <= 0 return false;

    outer := cast(*Type_Info_Array) info;

    if outer.array_type != .FIXED || cast(s64) outer.array_count != count return false;
    if !outer.element_type || outer.element_type.type != .ARRAY return false;

    inner := cast(*Type_Info_Array) outer.element_type;

    return inner.array_type == .FIXED && inner.array_count == 4 &&
           inner.element_type && inner.element_type.type == .FLOAT &&
           inner.element_type.runtime_size == 4;
}
