// Render pipelines compiled from an ordered, device-independent WGSL reflection result.
//
// This path treats the combined files as the complete shader module: it does not decorate source,
// infer captures, generate VertexInput or append groups. Reflection supplies the actual slots and
// stage visibility; host vertex selections supply physical strides and offsets.

Reflected_Render_Pipeline_Options :: struct {
    inputs: [] Vertex_Input;
    target_format: WGPUTextureFormat;
    topology: WGPUPrimitiveTopology = .TriangleList;
    front_face: WGPUFrontFace = .CCW;
    cull_mode: WGPUCullMode = .None;
    depth_stencil: Depth_Stencil_Options;
    multisample_count: u32 = 1;
}

// Selects the two entry points, validates their mesh interface, creates root-owned layouts for
// every group number through the highest reflected slot (including empty gaps), and compiles the
// exact combined source once. The returned pipeline owns copied binding names/schemas and layouts;
// the reflection result may be released immediately after this call.
createReflectedRenderPipeline :: (root: *Root, shader: WGSL_Reflection, options: Reflected_Render_Pipeline_Options,
                                  vertex_entry: string, fragment_entry: string) -> pipeline: Bound_Render_Pipeline, success: bool {
    if !root_open(root) return .{}, false;

    selected := shader;

    if !selectWGSLInterfaces(*selected, vertex_entry, fragment_entry) return .{}, false;

    if options.target_format == .Undefined {
        log_error("TypeGPU: a reflected render pipeline needs a colour target format");
        return .{}, false;
    }

    // This path compiles both stages from one module, so it has no stencil-only form.
    if texture_format_is_stencil(options.depth_stencil.format) || !stencil_options_are_neutral(options.depth_stencil) {
        log_error("TypeGPU: reflected render pipelines do not support stencil state");
        return .{}, false;
    }

    lowered, lowered_ok := lower_vertex_input_geometry(options.inputs);

    defer {
        array_free(lowered.attributes);
        array_free(lowered.fields);
    }

    if !lowered_ok return .{}, false;
    if !reflected_vertex_interface_valid(selected, lowered.fields) return .{}, false;

    array_free(lowered.fields);
    lowered.fields = [..] Selection_Field.{};

    prepared: Prepared_Render_Pipeline;
    defer release_prepared_pipeline(*prepared);

    prepared.options.vertex = vertexFn(selected.source, vertex_entry);
    prepared.options.fragment = fragmentFn(selected.source, fragment_entry);
    prepared.options.targets.format = options.target_format;
    prepared.options.topology = options.topology;
    prepared.options.front_face = options.front_face;
    prepared.options.cull_mode = options.cull_mode;
    prepared.options.depth_stencil = options.depth_stencil;
    prepared.options.multisample_count = options.multisample_count;
    prepared.combined_source = selected.source;
    prepared.input_streams = lowered.streams;
    prepared.input_stream_count = lowered.stream_count;
    prepared.input_attributes = lowered.attributes;
    lowered.attributes = [..] WGPUVertexAttribute.{};

    group_count := reflected_group_count(selected);

    if group_count < 0 || group_count > MAX_PIPELINE_BIND_GROUPS {
        log_error("TypeGPU: reflected group indices must fit in 0..%", MAX_PIPELINE_BIND_GROUPS - 1);
        return .{}, false;
    }

    layouts: [..] WGPUBindGroupLayout;
    defer array_free(layouts);

    start := root_checkpoint(root);
    metadata := cast(*Reflected_Pipeline_Metadata) alloc(size_of(Reflected_Pipeline_Metadata));
    assert(metadata != null);
    metadata.group_count = 0;
    pipeline.reflected_metadata = metadata;

    for group_index: 0..group_count - 1 {
        native_layout, layout_ok := reflected_create_group_layout(root, selected, cast(u32) group_index, *pipeline);

        if !layout_ok {
            reflected_pipeline_failure(root, start, *pipeline);
            return .{}, false;
        }

        array_add(*layouts, native_layout);
    }

    prepared.options.bind_group_layouts = layouts;
    native := build_render_pipeline(root, prepared);

    if !native {
        reflected_pipeline_failure(root, start, *pipeline);
        log_error("TypeGPU: could not create reflected pipeline for entries '%' and '%'", vertex_entry, fragment_entry);
        return .{}, false;
    }

    pipeline_record, registered := register_render_pipeline(root, native);

    if !registered {
        reflected_pipeline_failure(root, start, *pipeline);
        return .{}, false;
    }

    pipeline.root = root;
    pipeline.pipeline_record = pipeline_record;
    pipeline.pipeline = native;
    pipeline.device = root.device;
    pipeline.queue = root.queue;
    pipeline.color_format = options.target_format;
    pipeline.depth_format = options.depth_stencil.format;
    pipeline.has_depth = texture_format_is_depth(options.depth_stencil.format);
    pipeline.has_stencil = false;
    pipeline.sample_count = options.multisample_count;
    pipeline.input_streams = prepared.input_streams;
    pipeline.input_stream_count = prepared.input_stream_count;

    if !reflected_register_metadata(root, *pipeline) {
        reflected_pipeline_failure(root, start, *pipeline);
        return .{}, false;
    }

    return pipeline, true;
}

#scope_module

reflected_pipeline_failure :: (root: *Root, start: s64, pipeline: *Bound_Render_Pipeline) {
    root_rollback(root, start);

    if pipeline.metadata_record < 0 && pipeline.reflected_metadata {
        free_reflected_pipeline_metadata(pipeline.reflected_metadata);
        pipeline.reflected_metadata = null;
    }

    pipeline.reflected_group_count = 0;
}

reflected_group_count :: (shader: WGSL_Reflection) -> s64 {
    highest: s64 = -1;

    for index: 0..shader.binding_count - 1 {
        if cast(s64) shader.bindings[index].group > highest highest = cast(s64) shader.bindings[index].group;
    }

    return highest + 1;
}

reflected_vertex_interface_valid :: (shader: WGSL_Reflection, fields: [] Selection_Field) -> bool {
    for index: 0..shader.vertex_input_count - 1 {
        input := shader.vertex_inputs[index];
        found := false;

        for field: fields {
            if field.location != input.location continue;

            if field.format != input.format {
                log_error("TypeGPU: vertex location % uses %, but the selected WGSL entry needs %",
                          input.location, field.format, input.format);
                return false;
            }

            found = true;
        }

        if !found {
            log_error("TypeGPU: the mesh has no attribute for selected vertex location %", input.location);
            return false;
        }
    }

    return true;
}

reflected_create_group_layout :: (root: *Root, shader: WGSL_Reflection, group_index: u32,
                                  pipeline: *Bound_Render_Pipeline) -> native_layout: WGPUBindGroupLayout, success: bool {
    slot := pipeline.reflected_group_count;
    group: Reflected_Pipeline_Group;
    group.index = group_index;

    for binding_index: 0..shader.binding_count - 1 {
        source := shader.bindings[binding_index];
        if source.group != group_index continue;

        if group.binding_count >= MAX_PIPELINE_GROUP_BINDINGS {
            log_error("TypeGPU: reflected group % has more than % bindings", group_index, MAX_PIPELINE_GROUP_BINDINGS);
            free_reflected_pipeline_group(*group);
            return null, false;
        }

        copied := reflected_copy_binding(source);
        position := group.binding_count;

        while position > 0 && group.bindings[position - 1].binding > copied.binding {
            group.bindings[position] = group.bindings[position - 1];
            position -= 1;
        }

        group.bindings[position] = copied;
        group.binding_count += 1;
    }

    native_entries: [MAX_PIPELINE_GROUP_BINDINGS] WGPUBindGroupLayoutEntry;

    for index: 0..group.binding_count - 1 {
        binding := group.bindings[index];
        native_entries[index].binding = binding.binding;
        native_entries[index].visibility = binding.visibility;
        native_entries[index].buffer.type = .Uniform;
        native_entries[index].buffer.hasDynamicOffset = 0;
        native_entries[index].buffer.minBindingSize = binding.min_size;
    }

    desc: WGPUBindGroupLayoutDescriptor;
    desc.label = to_string_view("TypeGPU reflected bind group layout");
    desc.entryCount = cast(u64) group.binding_count;
    if group.binding_count > 0 desc.entries = native_entries.data;

    layout_start := root_checkpoint(root);
    layout_record, reserved := root_reserve(root, .BIND_GROUP_LAYOUT, reflected_layout_cleanup);

    if !reserved {
        free_reflected_pipeline_group(*group);
        return null, false;
    }

    created_layout := wgpuDeviceCreateBindGroupLayout(root.device, *desc);

    if !created_layout {
        root_rollback(root, layout_start);
        free_reflected_pipeline_group(*group);
        log_error("TypeGPU: the device could not create reflected group layout %", group_index);
        return null, false;
    }

    root_publish(root, layout_record, cast(*void) created_layout);
    group.layout_record = layout_record;
    group.native_layout = created_layout;

    pipeline.reflected_metadata.groups[slot] = group;
    pipeline.reflected_metadata.group_count += 1;
    pipeline.reflected_group_count += 1;
    pipeline.owned_layout_records[pipeline.owned_layout_count] = layout_record;
    pipeline.owned_layout_count += 1;

    return created_layout, true;
}

reflected_register_metadata :: (root: *Root, pipeline: *Bound_Render_Pipeline) -> bool {
    record, reserved := root_reserve(root, .REFLECTED_METADATA, reflected_pipeline_metadata_cleanup);

    if !reserved return false;

    root_publish(root, record, pipeline.reflected_metadata);
    pipeline.metadata_record = record;
    return true;
}

reflected_copy_binding :: (source: WGSL_Reflected_Binding) -> binding: Reflected_Pipeline_Binding {
    binding.name = copy_string(source.name);
    binding.binding = source.binding;
    binding.visibility = source.visibility;
    binding.min_size = cast(u64) source.record.stride;
    binding.record = reflected_copy_record(source.record);

    return binding;
}

#scope_file

reflected_layout_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuBindGroupLayoutRelease(cast(WGPUBindGroupLayout) record.payload);
}
