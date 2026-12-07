// Native render-pipeline construction shared by decorated and reflected factories.

#scope_module

// Registers a successfully built native pipeline. On failure the native reference is released
// locally, so the caller can roll back earlier composite records without leaking the pipeline.
register_render_pipeline :: (root: *Root, native: WGPURenderPipeline) -> record: s64, success: bool {
    if !native return -1, false;

    index, reserved := root_reserve(root, .RENDER_PIPELINE, render_pipeline_cleanup);

    if !reserved {
        wgpuRenderPipelineRelease(native);
        return -1, false;
    }

    root_publish(root, index, cast(*void) native);

    return index, true;
}

render_pipeline_cleanup :: (record: *Resource_Record) {
    if record.payload wgpuRenderPipelineRelease(cast(WGPURenderPipeline) record.payload);
}

build_render_pipeline :: (root: *Root, prepared: Prepared_Render_Pipeline) -> WGPURenderPipeline {
    options := prepared.options;

    if root.closed || !root.device return null;

    if prepared.input_stream_count == 0 && options.vertex_streams.count == 0 && options.attribs.attributes.count > 0 && options.attribs.schema.stride <= 0 {
        log_error("TypeGPU: vertex attributes need a positive stride");
        return null;
    }

    if !pipeline_sample_count_valid(options.multisample_count) {
        log_error("TypeGPU: % samples is not a valid pipeline sample count", options.multisample_count);
        return null;
    }

    if !options.depth_only && !options.stencil_only && options.targets.format == .Undefined {
        log_error("TypeGPU: a colour pipeline needs a target format");
        return null;
    }

    if options.depth_stencil.format != .Undefined && options.depth_stencil.compare == .Undefined &&
       texture_format_is_depth(options.depth_stencil.format) {
        log_error("TypeGPU: a depth-tested pipeline needs a compare function");
        return null;
    }

    if !texture_format_is_stencil(options.depth_stencil.format) && !stencil_options_are_neutral(options.depth_stencil) {
        log_error("TypeGPU: stencil state needs the .Stencil8 format");
        return null;
    }

    if options.depth_only && options.stencil_only {
        log_error("TypeGPU: a pipeline is depth-only or stencil-only, not both");
        return null;
    }

    if options.depth_only && !texture_format_is_depth(options.depth_stencil.format) {
        log_error("TypeGPU: a depth-only pipeline needs depth state");
        return null;
    }

    if options.stencil_only && !texture_format_is_stencil(options.depth_stencil.format) {
        log_error("TypeGPU: a stencil-only pipeline needs the .Stencil8 format");
        return null;
    }

    if (options.depth_only || options.stencil_only) && options.targets.id_format != .Undefined {
        log_error("TypeGPU: a no-colour pipeline cannot name a second colour target");
        return null;
    }

    vertex_module: WGPUShaderModule;
    fragment_module: WGPUShaderModule;
    defer {
        if vertex_module wgpuShaderModuleRelease(vertex_module);
        if fragment_module && fragment_module != vertex_module wgpuShaderModuleRelease(fragment_module);
    }

    // Reflected files already form one complete module. Compile that exact combined source once
    // and select both entries from it; decorated pipelines retain their separate stage modules.
    if prepared.combined_source.count {
        if options.vertex.source != prepared.combined_source || options.fragment.source != prepared.combined_source {
            log_error("TypeGPU: a combined reflected pipeline must use the same source for both stages");
            return null;
        }

        label := sprint("TypeGPU reflected WGSL: % / %", options.vertex.entry_point, options.fragment.entry_point);
        vertex_module = compile_shader(root.device, prepared.combined_source, label);
        free(label);
        if !vertex_module return null;
        fragment_module = vertex_module;
    } else {
        vertex_module = compile_shader(root.device, options.vertex.source, options.vertex.entry_point);
        if !vertex_module return null;

        if !options.stencil_only {
            fragment_module = compile_shader(root.device, options.fragment.source, options.fragment.entry_point);
            if !fragment_module return null;
        }
    }

    layout_desc: WGPUPipelineLayoutDescriptor;
    layout_desc.bindGroupLayoutCount = cast(u64) options.bind_group_layouts.count;
    layout_desc.bindGroupLayouts = options.bind_group_layouts.data;
    layout := wgpuDeviceCreatePipelineLayout(root.device, *layout_desc);
    if !layout return null;
    defer wgpuPipelineLayoutRelease(layout);

    streams: [..] WGPUVertexBufferLayout;
    defer array_free(streams);

    if prepared.input_stream_count > 0 {
        array_resize(*streams, prepared.input_stream_count);

        for index: 0..prepared.input_stream_count - 1 {
            stream := prepared.input_streams[index];

            streams[index].stepMode = stream.layout.step_mode;
            streams[index].arrayStride = stream.stride;
            streams[index].attributeCount = cast(u64) stream.attribute_count;
            streams[index].attributes = prepared.input_attributes.data + stream.attribute_start;
        }
    } else if options.vertex_streams.count > 0 {
        array_resize(*streams, options.vertex_streams.count);

        for stream, index: options.vertex_streams {
            streams[index].stepMode = stream.step_mode;
            streams[index].arrayStride = stream.stride;
            streams[index].attributeCount = cast(u64) stream.attributes.count;
            streams[index].attributes = stream.attributes.data;
        }
    } else if options.attribs.attributes.count > 0 {
        array_resize(*streams, 1);
        streams[0].stepMode = .Vertex;
        streams[0].arrayStride = cast(u64) options.attribs.schema.stride;
        streams[0].attributeCount = cast(u64) options.attribs.attributes.count;
        streams[0].attributes = options.attribs.attributes.data;
    }

    // Location 0 always exists; a defined location-1 format lowers the second target after it, in
    // order, with the same independent write mask and no blending.
    targets: [2] WGPUColorTargetState;
    targets[0].format = options.targets.format;
    targets[0].writeMask = .All;
    target_count: u64 = 1;

    if options.targets.id_format != .Undefined {
        targets[1].format = options.targets.id_format;
        targets[1].writeMask = .All;
        target_count = 2;
    }

    // The entries borrow their names from the stage descriptions, which live until this call
    // returns; the arrays are freed on every exit path.
    vertex_constants: [..] WGPUConstantEntry;
    defer array_free(vertex_constants);
    fragment_constants: [..] WGPUConstantEntry;
    defer array_free(fragment_constants);

    for options.vertex.constants array_add(*vertex_constants, native_constant(it));
    for options.fragment.constants array_add(*fragment_constants, native_constant(it));

    fragment: WGPUFragmentState;
    fragment.module = fragment_module;
    fragment.entryPoint = to_string_view(options.fragment.entry_point);

    if fragment_constants.count > 0 {
        fragment.constantCount = cast(u64) fragment_constants.count;
        fragment.constants = fragment_constants.data;
    }

    // A depth-only pipeline keeps the frag_depth-writing fragment stage but no colour target. A
    // stencil-only pipeline has no fragment stage at all.
    if !options.depth_only && !options.stencil_only {
        fragment.targetCount = target_count;
        fragment.targets = targets.data;
    }

    desc: WGPURenderPipelineDescriptor;
    desc.layout = layout;
    desc.vertex.module = vertex_module;
    desc.vertex.entryPoint = to_string_view(options.vertex.entry_point);

    if vertex_constants.count > 0 {
        desc.vertex.constantCount = cast(u64) vertex_constants.count;
        desc.vertex.constants = vertex_constants.data;
    }

    // A vertex stage without attributes takes no vertex stream at all.
    if streams.count > 0 {
        desc.vertex.bufferCount = cast(u64) streams.count;
        desc.vertex.buffers = streams.data;
    }

    desc.primitive.topology = options.topology;
    desc.primitive.frontFace = options.front_face;
    desc.primitive.cullMode = options.cull_mode;
    desc.multisample.count = options.multisample_count;
    desc.multisample.mask = 0xFFFF_FFFF;
    if !options.stencil_only desc.fragment = *fragment;

    depth: WGPUDepthStencilState;

    // A format of Undefined leaves the depth-stencil pointer unset, which keeps pipelines without
    // depth or stencil state identical to before. A depth format writes the depth aspect; `.Stencil8`
    // leaves the depth compare and write enabled Undefined and writes the stencil state instead.
    if options.depth_stencil.format != .Undefined {
        depth.format = options.depth_stencil.format;

        if texture_format_is_depth(options.depth_stencil.format) {
            depth.depthWriteEnabled = .False;
            if options.depth_stencil.depth_write_enabled depth.depthWriteEnabled = .True;
            depth.depthCompare = options.depth_stencil.compare;
        }

        if texture_format_is_stencil(options.depth_stencil.format) {
            depth.stencilFront = stencil_face_state(options.depth_stencil.stencil_front);
            depth.stencilBack = stencil_face_state(options.depth_stencil.stencil_back);
            depth.stencilReadMask = options.depth_stencil.stencil_read_mask;
            depth.stencilWriteMask = options.depth_stencil.stencil_write_mask;
        }

        desc.depthStencil = *depth;
    }

    return wgpuDeviceCreateRenderPipeline(root.device, *desc);
}

pipeline_sample_count_valid :: (count: u32) -> bool {
    return count == 1 || count == 2 || count == 4 || count == 8;
}

compile_shader :: (device: WGPUDevice, source: string, label: string) -> WGPUShaderModule {
    wgsl: WGPUShaderSourceWGSL;
    wgsl.code = to_string_view(source);
    desc: WGPUShaderModuleDescriptor;
    desc.label = to_string_view(label);
    desc.nextInChain = *wgsl.chain;
    return wgpuDeviceCreateShaderModule(device, *desc);
}
