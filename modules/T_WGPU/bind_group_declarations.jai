// WGSL declarations generated from the named shared-layout binding list.

// The WGSL struct and binding declarations for a shared layout, using `group` as the group index.
// Each record struct is emitted once. `stage = .None` leaves the declarations unfiltered; otherwise
// only bindings visible to that stage are emitted, without renumbering them. The caller frees the result.
sharedLayoutWGSL :: (layout: *Shared_Bind_Group_Layout, group: u32 = 0,
                     stage: WGPUShaderStage = .None) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    visible_count: s64;

    for index: 0..layout.binding_count - 1 {
        binding := layout.bindings[index];
        if stage != .None && (binding.visibility & stage) == 0 continue;

        visible_count += 1;

        if binding.kind == .STORAGE_BUFFER && binding_is_struct_storage(binding) {
            if shared_storage_type_seen(layout, index, stage, binding) continue;

            layout_derived, derived := storage_layout_derive(binding.host_type);

            defer storage_layout_free(*layout_derived);

            if derived {
                declaration := storage_struct_declaration(*layout_derived);
                append(*builder, declaration);
                append(*builder, "\n");
                free(declaration);
            }

            continue;
        }

        if binding.kind != .UNIFORM || binding.record.field_count == 0 continue;

        record := binding.record;
        emitted := false;

        for prior: 0..index - 1 {
            earlier := layout.bindings[prior];
            if stage != .None && (earlier.visibility & stage) == 0 continue;
            if earlier.kind != .UNIFORM continue;
            if earlier.record.name == record.name {
                emitted = true;
                break;
            }
        }

        if emitted continue;

        declaration := uniformStructDeclaration(record);
        append(*builder, declaration);
        append(*builder, "\n");
        free(declaration);
    }

    if visible_count == 0 return builder_to_string(*builder);

    append(*builder, "\n");

    for index: 0..layout.binding_count - 1 {
        binding := layout.bindings[index];
        if stage != .None && (binding.visibility & stage) == 0 continue;

        // The external key `sampler` is itself a WGSL type name; lower every sampler role.
        binding_name := shared_binding_wgsl_name(binding);

        if binding.kind == .DEPTH_CUBE {
            print_to_builder(*builder, "@group(%) @binding(%) var %: texture_depth_cube;\n",
                             group, index, binding_name);
        } else if binding.kind == .TEXTURE_2D {
            sample_type := "f32";
            if binding.texture_sample_type == .Uint sample_type = "u32";
            print_to_builder(*builder, "@group(%) @binding(%) var %: texture_2d<%>;\n",
                             group, index, binding_name, sample_type);
        } else if binding.kind == .TEXTURE_CUBE {
            print_to_builder(*builder, "@group(%) @binding(%) var %: texture_cube<f32>;
",
                             group, index, binding_name);
        } else if binding.kind == .STORAGE_TEXTURE_2D {
            format := "rgba8unorm";
            if binding.texture_format == .R32Uint format = "r32uint";
            access := "write";
            if binding.texture_access == .ReadOnly access = "read";
            print_to_builder(*builder, "@group(%) @binding(%) var %: texture_storage_2d<%, %>;\n",
                             group, index, binding_name, format, access);
        } else if binding.kind == .STORAGE_BUFFER {
            access := "read";
            if binding.access == .READ_WRITE access = "read_write";

            if binding.atomic {
                print_to_builder(*builder, "@group(%) @binding(%) var<storage, read_write> %: array<atomic<u32>, %>;
",
                                 group, index, binding_name, binding.element_count);
            } else if binding_is_struct_storage(binding) {
                // A runtime-sized array: the layout's element count is only the minimum binding.
                print_to_builder(*builder, "@group(%) @binding(%) var<storage, %> %: array<%>;\n",
                                 group, index, access, binding_name, type_info_name(binding.host_type));
            } else {
                print_to_builder(*builder, "@group(%) @binding(%) var<storage, %> %: array<%, %>;\n",
                                 group, index, access, binding_name, scalar_storage_wgsl_info(binding.host_type),
                                 binding.element_count);
            }
        } else if binding.kind == .COMPARISON_SAMPLER {
            print_to_builder(*builder, "@group(%) @binding(%) var %: sampler_comparison;\n",
                             group, index, binding_name);
        } else if binding.kind == .FILTERING_SAMPLER || binding.kind == .NON_FILTERING_SAMPLER {
            print_to_builder(*builder, "@group(%) @binding(%) var %: sampler;\n",
                             group, index, binding_name);
        } else {
            print_to_builder(*builder, "@group(%) @binding(%) var<uniform> %: %;\n",
                             group, index, binding_name, uniform_binding_wgsl_type(binding));
        }
    }

    return builder_to_string(*builder);
}

// True when an earlier stage-visible struct storage binding already emitted this element type.
shared_storage_type_seen :: (layout: *Shared_Bind_Group_Layout, index: s64, stage: WGPUShaderStage,
                             binding: Uniform_Binding) -> bool {
    for prior: 0..index - 1 {
        earlier := layout.bindings[prior];
        if stage != .None && (earlier.visibility & stage) == 0 continue;
        if earlier.kind != .STORAGE_BUFFER || !binding_is_struct_storage(earlier) continue;
        if earlier.host_type == binding.host_type return true;
    }

    return false;
}
