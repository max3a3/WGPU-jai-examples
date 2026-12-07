// Capture resolution from a resource record.
//
// A stage descriptor can borrow one Jai record whose stored members are typed uniforms named like
// the WGSL values the stage reads (`game_size`, `zoom`, ...). Scanning the composed stage source
// finds which members it references, in the record's declaration order, and turns exactly those
// into captures. Group-0 shared-layout names are not captures; a name that is both a shared
// binding and a resource member is rejected as ambiguous.

// A borrowed resource record handed to a stage description. The pointer and type are read during
// pipeline creation only; the record is never retained.
Stage_Resources :: struct {
    value: *void;
    type: *Type_Info;
}

// Names a resource record for a stage descriptor:
// `fragmentFn(SOURCE, "main", stageResources(*uniforms))`.
stageResources :: (resources: *$R) -> Stage_Resources {
    return .{ value = resources, type = type_info(R) };
}

// One resource member the stage source references.
Resource_Capture_Match :: struct {
    name: string;
    member_index: s64;
}

// The captures `source` needs from `resources`. `shared_layout` names the group-0 bindings visible
// to `stage`, which stay out of the generated group. The caller frees the result.
captureResources :: (source: string, entry: string, resources: Stage_Resources,
                     shared_layout: *Shared_Bind_Group_Layout, stage: WGPUShaderStage) -> captures: [..] Capture, success: bool {
    if !resources.type || resources.type.type != .STRUCT {
        log_error("TypeGPU: a stage resource needs a struct type");
        return captures, false;
    }

    struct_info := cast(*Type_Info_Struct) resources.type;
    error: string;

    matches, identifiers, matched := scan_resource_captures(source, entry, struct_info, shared_layout, stage, *error);

    defer {
        array_free(matches);
        array_free(identifiers);
        if error.count free(error);
    }

    if !matched {
        log_error("%", error);
        return captures, false;
    }

    for match: matches {
        member := struct_info.members[match.member_index];
        field := cast(*void) (cast(*u8) resources.value + member.offset_in_bytes);
        host_type := typed_uniform_host_type(member.type);

        if host_type {
            view := cast(*Typed_Uniform_View) field;
            array_add(*captures, capture_from_view(match.name, view.*, host_type));
        } else if member.type == type_info(Sampler) {
            array_add(*captures, capture(match.name, (cast(*Sampler) field).*));
        } else if member.type == type_info(Texture) {
            array_add(*captures, capture(match.name, (cast(*Texture) field).*));
        } else if member.type == type_info(Texture_View) {
            array_add(*captures, capture(match.name, (cast(*Texture_View) field).*));
        } else {
            log_error("TypeGPU: the resource '%' has type '%'; a stage resource record holds typed uniforms, textures or samplers",
                      match.name, type_info_name(member.type));
            array_reset(*captures);
            return captures, false;
        }
    }

    return captures, true;
}

// The resource member names `source` references, in declaration order. CPU-only; used for
// diagnostics and tests. The caller frees the result.
captureResourceNames :: (source: string, entry: string, $R: Type,
                         shared_layout: *Shared_Bind_Group_Layout = null,
                         stage := WGPUShaderStage.Compute) -> names: [..] string, success: bool {
    info := type_info(R);

    if !info || info.type != .STRUCT {
        log_error("TypeGPU: a stage resource needs a struct type");
        return names, false;
    }

    struct_info := cast(*Type_Info_Struct) info;
    error: string;

    matches, identifiers, matched := scan_resource_captures(source, entry, struct_info, shared_layout, stage, *error);

    defer {
        array_free(matches);
        array_free(identifiers);
        if error.count free(error);
    }

    if !matched {
        log_error("%", error);
        return names, false;
    }

    for match: matches array_add(*names, match.name);

    return names, true;
}

// The capture list for one stage: its explicit captures, or the ones inferred from its resource
// record. `inferred` is the caller-owned array used when the stage names resources.
stageCaptures :: (source, entry_point: string, uniforms: [] Capture, resources: Stage_Resources,
                  shared_layout: *Shared_Bind_Group_Layout, stage: WGPUShaderStage,
                  inferred: *[..] Capture, stage_name: string) -> captures: [] Capture, success: bool {
    if resources.type == null return uniforms, true;

    if uniforms.count > 0 {
        log_error("TypeGPU: the % stage names captures and a resource record, not both", stage_name);
        return .{}, false;
    }

    inferred.*, success = captureResources(source, entry_point, resources, shared_layout, stage);

    if !success return .{}, false;

    return inferred.*, true;
}

#scope_module

// Scans `source` and matches its free names against the stored members of `struct_info`. Shared
// layout names visible to the stage are not captures; a member whose type is not a mutable storage
// view or typed uniform is rejected instead of being skipped. `identifiers` holds every identifier
// the scan found, for collision-free generated names. Failure returns empty arrays and an owned
// diagnostic in `error`.
scan_resource_captures :: (source: string, entry: string, struct_info: *Type_Info_Struct,
                           shared_layout: *Shared_Bind_Group_Layout, stage: WGPUShaderStage,
                           error: *string) -> matches: [..] Resource_Capture_Match, identifiers: [..] string, success: bool {
    if !struct_info {
        error.* = sprint("TypeGPU: a stage resource needs a struct type");
        return matches, identifiers, false;
    }

    scan, scanned := scan_wgsl_source(source, entry);

    defer {
        array_free(scan.free_names);
        array_free(scan.functions);
    }
    identifiers = scan.identifiers;

    if !scanned {
        error.* = scan.error;
        array_reset(*identifiers);
        return matches, identifiers, false;
    }

    for struct_info.members {
        member := it;

        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;
        if !wgsl_name_in(scan.free_names, member.name) continue;

        if shared_binding_name_visible(shared_layout, stage, member.name) {
            error.* = sprint("TypeGPU: the name '%' is both a shared binding and a stage resource", member.name);
            array_reset(*matches);
            array_reset(*identifiers);
            return matches, identifiers, false;
        }

        if !resource_capture_supported(member.type) {
            error.* = sprint("TypeGPU: the resource '%' has type '%', which is not a mutable storage view or typed uniform",
                             member.name, type_info_name(member.type));
            array_reset(*matches);
            array_reset(*identifiers);
            return matches, identifiers, false;
        }

        array_add(*matches, Resource_Capture_Match.{ name = member.name, member_index = it_index });
    }

    return matches, identifiers, true;
}

// True for the typed bindings a stage resource may capture.
resource_capture_supported :: (info: *Type_Info) -> bool {
    if !info return false;
    if info == type_info(Sampler) || info == type_info(Texture) || info == type_info(Texture_View) return true;
    if info.type != .STRUCT return false;

    struct_info := cast(*Type_Info_Struct) info;

    if struct_info.specified_parameters.count != 1 return false;

    return struct_info.name == "Mutable" || struct_info.name == "Typed_Uniform";
}

// True when `layout` exposes a binding with this external name to `stage`.
shared_binding_name_visible :: (layout: *Shared_Bind_Group_Layout, stage: WGPUShaderStage, name: string) -> bool {
    if !layout return false;

    for index: 0..layout.binding_count - 1 {
        binding := layout.bindings[index];
        if (binding.visibility & stage) != 0 && binding.name == name return true;
    }

    return false;
}

// One uniform capture from a handle read at runtime.
capture_from_view :: (name: string, view: Typed_Uniform_View, host_type: *Type_Info) -> Capture {
    wgsl_type := wgsl_uniform_type_info(host_type);
    if view.record.field_count > 0 wgsl_type = view.record.name;

    return .{
        name = name,
        buffer = view.buffer,
        kind = .UNIFORM,
        wgsl_type = wgsl_type,
        record = view.record,
        binding_size = view.buffer.byte_size,
    };
}
