// WGSL declaration emission shared by render and explicit compute pipelines. Shared-layout group 0
// declarations precede generated capture group declarations; identical record structs are emitted once.

// The WGSL declarations for the captures visible to one stage, using `group` as the generated group
// index. The caller frees the returned string.
declarationsForStage :: (bindings: [] Resolved_Capture, group: u32, stage: WGPUShaderStage) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    append_capture_declarations(*builder, bindings, group, stage);
    return builder_to_string(*builder);
}

#scope_module

// The stage source with generated declarations prepended. `preamble` follows the shared-layout and
// capture declarations and may be empty. The caller frees the result.
decorate_source :: (source: string, preamble: string, bindings: [] Resolved_Capture, group: u32,
                    stage: WGPUShaderStage,
                    shared_layout: *Shared_Bind_Group_Layout = null) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    if shared_layout {
        declarations := sharedLayoutWGSL(shared_layout, 0, stage);
        append(*builder, declarations);
        free(declarations);
    }

    capture_start := builder_string_length(*builder);
    append_capture_declarations(*builder, bindings, group, stage, shared_layout);

    if capture_start > 0 && builder_string_length(*builder) > capture_start append(*builder, "\n");
    if preamble.count {
        append(*builder, preamble);
        append(*builder, "\n");
    }

    append(*builder, source);
    return builder_to_string(*builder);
}

append_capture_declarations :: (builder: *String_Builder, bindings: [] Resolved_Capture, group: u32,
                                stage: WGPUShaderStage,
                                shared_layout: *Shared_Bind_Group_Layout = null) {
    for binding: bindings {
        if (binding.visibility & stage) == 0 continue;

        if binding.kind == .UNIFORM {
            if binding.record.field_count > 0 && !capture_record_seen(bindings, it_index, stage) &&
               !shared_record_seen(shared_layout, binding.record, stage) {
                declaration := uniformStructDeclaration(binding.record);
                append(builder, declaration);
                append(builder, "\n");
                free(declaration);
            }

            print_to_builder(builder, "@group(%) @binding(%) var<uniform> %: %;\n",
                             group, binding.binding, binding.name, binding.wgsl_type);
            continue;
        }

        if binding.kind == .FILTERING_SAMPLER {
            print_to_builder(builder, "@group(%) @binding(%) var %: sampler;\n",
                             group, binding.binding, binding.name);
            continue;
        }

        if binding.kind == .TEXTURE_2D {
            print_to_builder(builder, "@group(%) @binding(%) var %: texture_2d<f32>;\n",
                             group, binding.binding, binding.name);
            continue;
        }

        if !storage_declaration_seen(bindings, it_index, stage) {
            layout, derived := storage_layout_derive(binding.element_type);
            defer storage_layout_free(*layout);

            if derived {
                declaration := storage_struct_declaration(*layout);
                append(builder, declaration);
                append(builder, "\n");
                free(declaration);
            }
        }

        print_to_builder(builder, "@group(%) @binding(%) var<storage, read_write> %: array<%, %>;\n",
                         group, binding.binding, binding.name, binding.element_type.name, binding.element_count);
    }
}

// True when an earlier capture visible to `stage` already emitted this record struct.
capture_record_seen :: (bindings: [] Resolved_Capture, index: s64, stage: WGPUShaderStage) -> bool {
    if index <= 0 return false;
    current := bindings[index];

    for prior: 0..index - 1 {
        earlier := bindings[prior];
        if earlier.kind != .UNIFORM || earlier.record.field_count == 0 continue;
        if (earlier.visibility & stage) == 0 continue;
        if earlier.record.name == current.record.name return true;
    }

    return false;
}

// Shared declarations are emitted before captures. The optional layout is supplied by the
// stage-aware wrapper below when a record definition must be suppressed.
shared_record_seen :: (layout: *Shared_Bind_Group_Layout, record: Uniform_Record,
                       stage: WGPUShaderStage) -> bool {
    if !layout return false;

    for index: 0..layout.binding_count - 1 {
        binding := layout.bindings[index];
        if binding.kind != .UNIFORM || (binding.visibility & stage) == 0 continue;
        if binding.record.name == record.name return true;
    }

    return false;
}

// True when an earlier storage capture visible to `stage` already emitted this element struct.
storage_declaration_seen :: (bindings: [] Resolved_Capture, index: s64, stage: WGPUShaderStage) -> bool {
    if index <= 0 return false;
    current := bindings[index];

    for prior: 0..index - 1 {
        earlier := bindings[prior];
        if earlier.kind != .STORAGE_READ_WRITE continue;
        if (earlier.visibility & stage) == 0 continue;
        if earlier.element_type == current.element_type return true;
    }

    return false;
}
