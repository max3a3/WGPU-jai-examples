// Runtime views and type mappings for typed uniform handles.
//
// A resource record member carries its concrete element type in the reflected type rather than at
// the call site. These helpers read a `Typed_Uniform(T)` through a pointer and recover `T`'s WGSL
// mapping and type information, so capture and group creation can stay generic.

// The fields of a `Typed_Uniform(T)` read through a pointer whose `T` is known only at runtime,
// such as a member of a resource record. The layout matches `Typed_Uniform(T)`.
Typed_Uniform_View :: struct {
    buffer: Buffer;
    record: Uniform_Record;
    pack: Reflected_Uniform_Pack;
    state_record: s64;
}

#scope_module

reflected_copy_record :: (source: Uniform_Record) -> record: Uniform_Record {
    record = source;
    record.name = copy_string(source.name);

    for index: 0..source.field_count - 1 record.fields[index].name = copy_string(source.fields[index].name);

    return record;
}

free_reflected_uniform_state :: (state: *Reflected_Uniform_State) {
    if state.bytes free(state.bytes);
    if state.record.name.count free(state.record.name);

    for index: 0..state.record.field_count - 1 {
        if state.record.fields[index].name.count free(state.record.fields[index].name);
    }

    free(state);
}

// The runtime form of `wgsl_uniform_type`, for a handle's element type read from a resource
// record's member. Runtime type information for a polymorphic member is a specialized copy, so the
// mapping is structural.
wgsl_uniform_type_info :: (info: *Type_Info) -> string {
    if !info return "";

    kind, scalar := uniform_scalar_kind(info);

    if scalar {
        if kind == .F32 return "f32";
        if kind == .U32 return "u32";
        if kind == .I32 return "i32";
    }

    if info.type == .ARRAY {
        array := cast(*Type_Info_Array) info;

        if array.array_type == .FIXED && array.array_count == 4 && array.element_type &&
           array.element_type.type == .FLOAT && array.element_type.runtime_size == 4 return "vec4f";
    }

    return "";
}

// The element type of a reflected `Typed_Uniform(T)` struct type, or null for another type. A
// reflected instance stores its concrete generic argument as a `Type` in constant storage.
typed_uniform_host_type :: (info: *Type_Info) -> *Type_Info {
    return reflected_generic_element_type(info, "Typed_Uniform");
}
