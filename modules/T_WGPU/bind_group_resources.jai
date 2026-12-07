// Creating a group from one typed resource record.
//
// The record's stored member names match the shared layout's binding names, and each member's type
// supplies the role the layout declares. This is the shorthand for the common case of one group
// per layout; the named-entry form in `bind_group_entries.jai` remains available for arbitrary
// assembly. Member values are read through their reflected offset and checked against the layout
// binding kind before any native object exists.

// Creates one group from `resources`, whose member names are the layout's binding names.
createBindGroup :: (root: *Root, layout: Shared_Bind_Group_Layout, resources: $R) -> group: BindGroup, success: bool {
    if !root_open(root) return .{}, false;

    info := type_info(R);

    if !info || info.type != .STRUCT {
        log_error("TypeGPU: a resource-record bind group needs a struct");
        return .{}, false;
    }

    struct_info := cast(*Type_Info_Struct) info;

    if layout.root != root {
        log_error("TypeGPU: the shared layout belongs to a different root");
        return .{}, false;
    }

    if !root_record(root, layout.record, .BIND_GROUP_LAYOUT) {
        log_error("TypeGPU: createBindGroup on a released shared layout");
        return .{}, false;
    }

    entries: [..] Named_Entry;
    defer array_free(entries);

    found: [MAX_UNIFORM_BINDINGS] bool;
    base := cast(*u8) *resources;

    for member_index: 0..struct_info.members.count - 1 {
        member := struct_info.members[member_index];

        if member.flags & (.CONSTANT | .IMPORTED | .OVERLAY) continue;

        binding_index: s64 = -1;

        for index: 0..layout.binding_count - 1 {
            if layout.bindings[index].name == member.name {
                binding_index = index;
                break;
            }
        }

        if binding_index < 0 {
            log_error("TypeGPU: the resource '%' has no binding in the shared layout", member.name);
            return .{}, false;
        }

        binding := layout.bindings[binding_index];
        entry, entry_ok := resource_group_entry(binding, member, base);

        if !entry_ok return .{}, false;

        found[binding_index] = true;
        array_add(*entries, entry);
    }

    for index: 0..layout.binding_count - 1 {
        if !found[index] {
            log_error("TypeGPU: the shared layout binding '%' has no resource member", layout.bindings[index].name);
            return .{}, false;
        }
    }

    return createBindGroup(root, layout, entries);
}

#scope_module

// Extracts one typed uniform from a reflected resource-record member. Layout-specific host checks
// stay with the caller: shared layouts require an exact host layout, while reflected layouts compare
// the uniform's copied WGSL schema so packed host records remain valid.
resource_uniform_entry :: (name: string, member: Type_Info_Struct_Member, base: *u8) -> entry: Named_Entry, success: bool {
    host_type := typed_uniform_host_type(member.type);

    if !host_type {
        log_error("TypeGPU: the resource '%' needs a typed uniform, got '%'", name, type_info_name(member.type));
        return .{}, false;
    }

    view := cast(*Typed_Uniform_View) (base + member.offset_in_bytes);

    return .{ name = name, buffer = view.buffer, host_type = host_type, record = view.record }, true;
}

#scope_file

// The concrete entry for one layout binding, read from the corresponding record member at `base`.
resource_group_entry :: (binding: Uniform_Binding, member: Type_Info_Struct_Member, base: *u8) -> entry: Named_Entry, success: bool {
    field := cast(*void) (base + member.offset_in_bytes);

    if binding.kind == .UNIFORM {
        entry, entry_ok := resource_uniform_entry(binding.name, member, base);
        if !entry_ok return .{}, false;

        if binding.record.field_count > 0 {
            if !uniformRecordMatchesInfo(binding.record, entry.host_type) {
                log_error("TypeGPU: the binding '%' needs a uniform of the record layout used to declare it",
                          binding.name);
                return .{}, false;
            }
        } else if entry.host_type != binding.host_type {
            log_error("TypeGPU: the binding '%' needs a uniform of the scalar type used to declare it",
                      binding.name);
            return .{}, false;
        }

        entry.host_type = binding.host_type;
        return entry, true;
    }

    if binding.kind == .TEXTURE_CUBE {
        if member.type != type_info(Texture_View) {
            log_error("TypeGPU: the binding '%' needs a Texture_View resource, got '%'",
                      binding.name, type_info_name(member.type));
            return .{}, false;
        }

        return namedTextureCubeEntry(binding.name, (cast(*Texture_View) field).*), true;
    }

    if binding.kind == .TEXTURE_2D || binding.kind == .STORAGE_TEXTURE_2D {
        if member.type == type_info(Texture) {
            texture := (cast(*Texture) field).*;

            if binding.kind == .TEXTURE_2D return namedTexture2DEntry(binding.name, texture), true;

            return namedStorageTexture2DEntry(binding.name, texture), true;
        }

        if member.type == type_info(Texture_View) {
            view := (cast(*Texture_View) field).*;

            if binding.kind == .TEXTURE_2D return namedTexture2DEntry(binding.name, view), true;

            return namedStorageTexture2DEntry(binding.name, view), true;
        }

        log_error("TypeGPU: the binding '%' needs a Texture or Texture_View resource, got '%'",
                  binding.name, type_info_name(member.type));
        return .{}, false;
    }

    if binding.kind == .DEPTH_CUBE {
        if member.type != type_info(Texture_View) {
            log_error("TypeGPU: the binding '%' needs a Texture_View resource, got '%'",
                      binding.name, type_info_name(member.type));
            return .{}, false;
        }

        return namedDepthCubeEntry(binding.name, (cast(*Texture_View) field).*), true;
    }

    if binding.kind == .COMPARISON_SAMPLER || binding.kind == .FILTERING_SAMPLER ||
       binding.kind == .NON_FILTERING_SAMPLER {
        if member.type != type_info(Sampler) {
            log_error("TypeGPU: the binding '%' needs a Sampler resource, got '%'",
                      binding.name, type_info_name(member.type));
            return .{}, false;
        }

        sampler := (cast(*Sampler) field).*;

        if binding.kind == .COMPARISON_SAMPLER return namedSamplerEntry(binding.name, sampler), true;
        if binding.kind == .FILTERING_SAMPLER return namedFilteringSamplerEntry(binding.name, sampler), true;

        return namedNonFilteringSamplerEntry(binding.name, sampler), true;
    }

    if binding.kind == .STORAGE_BUFFER {
        element := mutable_host_type(member.type);

        if element {
            view := (cast(*Mutable_View) field).*;

            return .{
                name = binding.name,
                buffer = view.buffer,
                host_type = element,
                element_count = view.count,
                kind = .STORAGE_BUFFER,
            }, true;
        }

        host_type := scalar_storage_host_type(member.type);

        if !host_type || !scalar_storage_wgsl_info(host_type).count {
            log_error("TypeGPU: the binding '%' needs a Scalar_Storage resource, got '%'",
                      binding.name, type_info_name(member.type));
            return .{}, false;
        }

        view := (cast(*Scalar_Storage_View) field).*;

        return .{
            name = binding.name,
            buffer = view.buffer,
            host_type = binding.host_type,
            element_count = view.count,
            kind = .STORAGE_BUFFER,
        }, true;
    }

    log_error("TypeGPU: the binding '%' has no resource-record mapping", binding.name);
    return .{}, false;
}
