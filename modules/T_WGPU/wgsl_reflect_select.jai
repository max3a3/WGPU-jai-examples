// Entry selection and reachability for CPU-only WGSL reflection.
//
// Selected entries seed a call/reference walk. Active uniforms become host-layout records; with
// `allow_storage`, runtime `array<f32>`/`array<vec4f>` resources become read or read-write storage
// bindings. Everything else keeps the unsupported-interface diagnostic.
#scope_module

WGSL_Reach_Item :: struct {
    function: s64;
    stages: WGPUShaderStage;
}

wgsl_clear_selection :: (shader: *WGSL_Reflection) {
    shader.binding_count = 0;
    shader.vertex_input_count = 0;
    shader.vertex_entry = "";
    shader.fragment_entry = "";
    for index: 0..MAX_REFLECTED_BINDINGS - 1 shader.bindings[index] = .{};
    for index: 0..MAX_REFLECTED_VERTEX_INPUTS - 1 shader.vertex_inputs[index] = .{};
}

wgsl_find_function :: (shader: *WGSL_Reflection, name: string) -> s64 {
    for decl, index: shader._functions if decl.name == name return index;
    return -1;
}

wgsl_find_resource :: (shader: *WGSL_Reflection, name: string) -> s64 {
    for decl, index: shader._globals if decl.name == name return index;
    return -1;
}

wgsl_select_interfaces :: (shader: *WGSL_Reflection, vertex_entry: string, fragment_entry: string,
                           allow_storage: bool) -> success: bool, error: string {
    vertex := wgsl_find_function(shader, vertex_entry);
    if vertex < 0 {
        return false, sprint("TypeGPU: no vertex entry named '%'", vertex_entry);
    }
    if shader._functions[vertex].stage != .Vertex {
        return false, wgsl_reflect_error(shader, shader._functions[vertex].location,
            tprint("entry '%' is not annotated @vertex", vertex_entry));
    }
    fragment := -1;

    if fragment_entry.count > 0 {
        fragment = wgsl_find_function(shader, fragment_entry);
        if fragment < 0 {
            return false, sprint("TypeGPU: no fragment entry named '%'", fragment_entry);
        }
        if shader._functions[fragment].stage != .Fragment {
            return false, wgsl_reflect_error(shader, shader._functions[fragment].location,
                tprint("entry '%' is not annotated @fragment", fragment_entry));
        }
    }

    roots: [..] WGSL_Reach_Item;
    defer array_free(roots);
    array_add(*roots, .{ function = vertex, stages = .Vertex });
    if fragment >= 0 array_add(*roots, .{ function = fragment, stages = .Fragment });

    ok, reach_error := wgsl_select_reachable(shader, roots, allow_storage);
    if !ok return false, reach_error;

    vertex_ok, vertex_error := wgsl_select_vertex_inputs(shader, shader._functions[vertex]);
    if !vertex_ok return false, vertex_error;
    shader.vertex_entry = shader._functions[vertex].name;
    shader.fragment_entry = "";
    if fragment >= 0 shader.fragment_entry = shader._functions[fragment].name;
    return true, "";
}

wgsl_select_compute_interfaces :: (shader: *WGSL_Reflection, entry: string,
                                   allow_storage: bool) -> success: bool, error: string {
    compute := wgsl_find_function(shader, entry);
    if compute < 0 {
        return false, sprint("TypeGPU: no compute entry named '%'", entry);
    }
    if shader._functions[compute].stage != .Compute {
        return false, wgsl_reflect_error(shader, shader._functions[compute].location,
            tprint("entry '%' is not annotated @compute", entry));
    }

    roots: [..] WGSL_Reach_Item;
    defer array_free(roots);
    array_add(*roots, .{ function = compute, stages = .Compute });

    ok, reach_error := wgsl_select_reachable(shader, roots, allow_storage);
    if !ok return false, reach_error;

    shader.vertex_entry = shader._functions[compute].name;
    shader.fragment_entry = "";
    return true, "";
}

// Walks helper calls and resource references from the selected entries, then records each active
// resource as a uniform or (when enabled) a storage binding.
wgsl_select_reachable :: (shader: *WGSL_Reflection, roots: [] WGSL_Reach_Item,
                          allow_storage: bool) -> success: bool, error: string {
    queue: [..] WGSL_Reach_Item;
    visited: [..] WGPUShaderStage;
    visibility: [..] WGPUShaderStage;
    defer array_free(queue);
    defer array_free(visited);
    defer array_free(visibility);
    array_resize(*visited, shader._functions.count);
    array_resize(*visibility, shader._globals.count);

    for root: roots {
        array_add(*queue, root);
        visited[root.function] |= root.stages;
    }

    index: s64;
    while index < queue.count {
        item := queue[index];
        function := shader._functions[item.function];
        for call: function.calls {
            callee := wgsl_find_function(shader, call);
            if callee < 0 continue;
            added := item.stages & ~visited[callee];
            if added == .None continue;
            visited[callee] |= added;
            array_add(*queue, .{ function = callee, stages = added });
        }
        for reference: function.references {
            resource := wgsl_find_resource(shader, reference.name);
            if resource >= 0 visibility[resource] |= item.stages;
        }
        index += 1;
    }

    for resource, resource_index: shader._globals {
        if visibility[resource_index] == .None continue;
        is_uniform := resource.address_space == "uniform";
        is_storage := resource.address_space == "storage";
        is_texture := resource.address_space.count == 0 && resource.type.name == "texture_2d";
        is_sampler := resource.address_space.count == 0 && resource.type.name == "sampler";

        if (is_texture || is_sampler) && !allow_storage {
            return false, wgsl_reflect_error(shader, resource.location,
                tprint("unsupported active resource kind '%' for '%'; only uniform blocks are supported", resource.type.name, resource.name));
        }
        if !is_uniform && !is_storage && !is_texture && !is_sampler {
            if allow_storage {
                return false, wgsl_reflect_error(shader, resource.location,
                    tprint("unsupported active resource kind '%' for '%'; only buffers, texture_2d<f32> and sampler are supported", resource.address_space, resource.name));
            }
            return false, wgsl_reflect_error(shader, resource.location,
                tprint("unsupported active resource kind '%' for '%'; only uniform blocks are supported", resource.address_space, resource.name));
        }
        if resource.group < 0 || resource.binding < 0 {
            return false, wgsl_reflect_error(shader, resource.location,
                tprint("active resource '%' needs @group and @binding", resource.name));
        }
        if shader.binding_count == MAX_REFLECTED_BINDINGS {
            return false, sprint("TypeGPU: at most % active bindings are supported", MAX_REFLECTED_BINDINGS);
        }
        for prior: 0..shader.binding_count - 1 {
            existing := shader.bindings[prior];
            if existing.group == cast(u32) resource.group && existing.binding == cast(u32) resource.binding {
                return false, wgsl_reflect_error(shader, resource.location,
                    tprint("active resources '%' and '%' share group % binding %", existing.name, resource.name, resource.group, resource.binding));
            }
        }

        binding := WGSL_Reflected_Binding.{
            name = resource.name, group = cast(u32) resource.group, binding = cast(u32) resource.binding,
            visibility = visibility[resource_index], address_space = resource.address_space,
            file = resource.location.file, line = resource.location.line, column = resource.location.column,
        };

        if is_uniform {
            record, ok, record_error := wgsl_uniform_record(shader, resource);
            if !ok return false, record_error;
            binding.record = record;
            binding.buffer_kind = .UNIFORM;
        } else if is_storage {
            kind, stride, record, ok, storage_error := wgsl_storage_binding(shader, resource);
            if !ok return false, storage_error;
            binding.buffer_kind = kind;
            binding.storage_stride = stride;
            binding.storage_record = record;
            if record.min_size > 0 {
                for field_index: 0..record.field_count - 1 {
                    field := record.fields[field_index];
                    if !field.atomic continue;
                    if kind != .STORAGE_READ_WRITE || (binding.visibility & .Compute) == 0 {
                        return false, wgsl_reflect_error(shader, resource.location,
                            tprint("atomic storage field '%' in '%' needs read_write compute visibility",
                                   field.name, resource.name));
                    }
                }
            }
        } else {
            ok, sampled_error := wgsl_sampled_binding(shader, resource);
            if !ok return false, sampled_error;
            binding.resource_kind = .TEXTURE_2D;
            if is_sampler binding.resource_kind = .SAMPLER;
        }

        shader.bindings[shader.binding_count] = binding;
        shader.binding_count += 1;
    }

    return true, "";
}

// The opt-in storage interface: runtime arrays of 4-byte scalars, `vec4f` or `mat4x4f`, read or
// read-write. Everything else stays unsupported.
wgsl_storage_binding :: (shader: *WGSL_Reflection, resource: WGSL_Resource_Decl) -> kind: WGSL_Buffer_Kind, stride: u64, record: WGSL_Storage_Record, success: bool, error: string {
    if !resource.type.is_array {
        return wgsl_storage_struct_binding(shader, resource);
    }

    if !resource.type.is_runtime_array {
        return kind, stride, record, false, wgsl_reflect_error(shader, resource.location,
            tprint("unsupported storage interface: '%' must be a runtime-sized array", resource.name));
    }

    element := resource.type.array_element_name;

    if element == "f32" || element == "u32" {
        stride = 4;
    } else if element == "vec4f" {
        stride = 16;
    } else if element == "mat4x4f" {
        stride = 64;
    } else {
        return kind, stride, record, false, wgsl_reflect_error(shader, resource.type.location,
            tprint("unsupported storage element type '%' for '%'; use f32, u32, vec4f or mat4x4f", element, resource.name));
    }

    if resource.access == "read" {
        kind = .STORAGE_READ;
    } else if resource.access == "read_write" {
        kind = .STORAGE_READ_WRITE;
    } else {
        return kind, stride, record, false, wgsl_reflect_error(shader, resource.location,
            tprint("unsupported storage access '%' for '%'; use read or read_write", resource.access, resource.name));
    }

    return kind, stride, record, true, "";
}

// A fixed storage struct of packed four-byte `u32` and `atomic<u32>` members. The minimum binding
// size is the struct's byte size; there is no runtime element stride.
wgsl_storage_struct_binding :: (shader: *WGSL_Reflection, resource: WGSL_Resource_Decl) -> kind: WGSL_Buffer_Kind, stride: u64, record: WGSL_Storage_Record, success: bool, error: string {
    struct_index := wgsl_find_struct(shader, resource.type);
    if struct_index < 0 {
        return kind, stride, record, false, wgsl_reflect_error(shader, resource.location,
            tprint("unsupported storage interface: '%' must be a runtime array or a supported struct", resource.name));
    }

    if resource.access == "read" {
        kind = .STORAGE_READ;
    } else if resource.access == "read_write" {
        kind = .STORAGE_READ_WRITE;
    } else {
        return kind, stride, record, false, wgsl_reflect_error(shader, resource.location,
            tprint("unsupported storage access '%' for '%'; use read or read_write", resource.access, resource.name));
    }

    decl := shader._structs[struct_index];

    if wgsl_has_attr(decl.attributes, "size") || wgsl_has_attr(decl.attributes, "align") {
        return kind, stride, record, false, wgsl_reflect_error(shader, decl.location,
            tprint("unsupported storage interface: explicit layout on '%'", decl.name));
    }

    if decl.fields.count == 0 || decl.fields.count > MAX_STORAGE_RECORD_FIELDS {
        return kind, stride, record, false, wgsl_reflect_error(shader, decl.location,
            tprint("storage struct '%' has % fields; 1..% are supported", decl.name,
                   decl.fields.count, MAX_STORAGE_RECORD_FIELDS));
    }

    record.name = decl.name;
    offset: u32;
    field_index: s64;

    for field: decl.fields {
        if wgsl_has_attr(field.attributes, "size") || wgsl_has_attr(field.attributes, "align") {
            return kind, stride, record, false, wgsl_reflect_error(shader, field.location,
                tprint("unsupported storage struct field layout on '%'", field.name));
        }

        atomic := false;
        if field.type.is_array {
            return kind, stride, record, false, wgsl_reflect_error(shader, field.location,
                tprint("unsupported storage struct field '%' in '%'", field.name, decl.name));
        }

        if field.type.name == "u32" {
            // Packed four-byte member.
        } else if field.type.name == "atomic" && field.type.generic &&
                  field.type.generic_arg == "u32" {
            atomic = true;
        } else {
            return kind, stride, record, false, wgsl_reflect_error(shader, field.location,
                tprint("unsupported storage struct field '%' type '%' in '%'", field.name,
                       field.type.name, decl.name));
        }

        record.fields[field_index] = .{ name = field.name, atomic = atomic, offset = offset };
        field_index += 1;
        offset += 4;
    }

    record.field_count = field_index;
    record.min_size = offset;
    return kind, stride, record, true, "";
}

// The opt-in sampled interface: `texture_2d<f32>` and an ordinary filtering `sampler`.
wgsl_sampled_binding :: (shader: *WGSL_Reflection, resource: WGSL_Resource_Decl) -> success: bool, error: string {
    if resource.type.is_array {
        return false, wgsl_reflect_error(shader, resource.location,
            tprint("unsupported sampled interface: '%' must not be an array", resource.name));
    }
    if resource.type.name == "sampler" && !resource.type.generic return true, "";
    if resource.type.name == "texture_2d" && resource.type.generic_arg == "f32" return true, "";

    return false, wgsl_reflect_error(shader, resource.type.location,
        tprint("unsupported sampled type '%' for '%'; use texture_2d<f32> or sampler", resource.type.name, resource.name));
}

wgsl_vertex_format :: (type: WGSL_Type_Ref) -> format: WGPUVertexFormat, wgsl_type: string, success: bool {
    if type.is_array || type.generic return .Uint8, "", false;
    if type.name == "f32" return .Float32, "f32", true;
    if type.name == "u32" return .Uint32, "u32", true;
    if type.name == "vec2f" return .Float32x2, "vec2f", true;
    if type.name == "vec3f" return .Float32x3, "vec3f", true;
    if type.name == "vec4f" return .Float32x4, "vec4f", true;
    if type.name == "vec2u" return .Uint32x2, "vec2u", true;
    if type.name == "vec3u" return .Uint32x3, "vec3u", true;
    if type.name == "vec4u" return .Uint32x4, "vec4u", true;
    return .Uint8, "", false;
}

wgsl_select_vertex_inputs :: (shader: *WGSL_Reflection, function: WGSL_Function_Decl) -> success: bool, error: string {
    for param: function.params {
        location, direct := wgsl_attr_value(param.attributes, "location");
        if direct {
            added, input_error := wgsl_add_vertex_input(shader, param.name, cast(u32) location, param.type, param.location);
            if !added return false, input_error;
            continue;
        }
        if wgsl_has_attr(param.attributes, "builtin") continue;
        struct_index := wgsl_find_struct(shader, param.type);
        if struct_index < 0 continue;
        for field: shader._structs[struct_index].fields {
            if wgsl_has_attr(field.attributes, "builtin") continue;
            field_location, found := wgsl_attr_value(field.attributes, "location");
            if !found continue;
            added, input_error := wgsl_add_vertex_input(shader, field.name, cast(u32) field_location, field.type, field.location);
            if !added return false, input_error;
        }
    }
    return true, "";
}

wgsl_add_vertex_input :: (shader: *WGSL_Reflection, name: string, location: u32, type: WGSL_Type_Ref, source_location: WGSL_Location) -> success: bool, error: string {
    if shader.vertex_input_count == MAX_REFLECTED_VERTEX_INPUTS {
        return false, sprint("TypeGPU: at most % vertex inputs are supported", MAX_REFLECTED_VERTEX_INPUTS);
    }
    for prior: 0..shader.vertex_input_count - 1 {
        if shader.vertex_inputs[prior].location == location {
            return false, wgsl_reflect_error(shader, source_location,
                tprint("duplicate vertex input location % ('%' and '%')", location, shader.vertex_inputs[prior].name, name));
        }
    }
    format, wgsl_type, ok := wgsl_vertex_format(type);
    if !ok {
        return false, wgsl_reflect_error(shader, source_location,
            tprint("unsupported vertex input type '%' for '%'", type.name, name));
    }
    shader.vertex_inputs[shader.vertex_input_count] = .{
        name = name, location = location, wgsl_type = wgsl_type, format = format,
        file = source_location.file, line = source_location.line, column = source_location.column,
    };
    shader.vertex_input_count += 1;
    return true, "";
}
