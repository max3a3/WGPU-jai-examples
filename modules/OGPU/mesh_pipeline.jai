// Native render pipeline for one shader + geometry layout + resolved state + pass formats. The
// section-E `Pipeline_Registry` caches and keys these; this is the construction path it calls.

Render_Pass_Info :: struct {
    color_format: WGPUTextureFormat;
    depth_format: WGPUTextureFormat = .Undefined;
    sample_count: u32 = 1;
}

create_mesh_pipeline :: (shader: *Shader, geometry: *Geometry, state: Mesh_State,
                         pass_info: Render_Pass_Info) -> WGPURenderPipeline {
    if !shader.alive || !geometry || !geometry.alive return null;

    if shader_validate_geometry(shader, geometry) != .OK return null;

    attributes: [..][..] WGPUVertexAttribute;
    streams: [..] WGPUVertexBufferLayout;
    defer {
        for attribute_array: attributes array_free(attribute_array);
        array_free(attributes);
        array_free(streams);
    }

    for layout: geometry.layouts {
        native_attributes: [..] WGPUVertexAttribute;

        for attribute: layout.attributes {
            array_add(*native_attributes, WGPUVertexAttribute.{
                format = attribute.format,
                offset = attribute.offset,
                shaderLocation = attribute.location,
            });
        }

        array_add(*attributes, native_attributes);
    }

    array_resize(*streams, attributes.count);

    for index: 0..attributes.count - 1 {
        layout := geometry.layouts[index];
        streams[index].arrayStride = layout.stride;
        streams[index].stepMode = layout.step_mode;
        streams[index].attributeCount = cast(u64) attributes[index].count;
        streams[index].attributes = attributes[index].data;
    }

    target: WGPUColorTargetState;
    target.format = pass_info.color_format;
    target.writeMask = state.write_mask;

    // Upstream's ALPHA_BLEND: straight source-alpha for both colour and alpha.
    blend: WGPUBlendState;
    if state.transparent {
        blend.color = .{ operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha };
        blend.alpha = .{ operation = .Add, srcFactor = .SrcAlpha, dstFactor = .OneMinusSrcAlpha };
        target.blend = *blend;
    }

    fragment: WGPUFragmentState;
    fragment.module = shader.module;
    fragment.entryPoint = to_string_view("fs");

    if shader.has_fragment {
        fragment.targetCount = 1;
        fragment.targets = *target;
    }

    desc: WGPURenderPipelineDescriptor;
    desc.label = to_string_view("ogpu mesh pipeline");
    desc.layout = shader.pipeline_layout;
    desc.vertex.module = shader.module;
    desc.vertex.entryPoint = to_string_view("vs");
    desc.vertex.bufferCount = cast(u64) streams.count;
    desc.vertex.buffers = streams.data;
    desc.fragment = *fragment;
    desc.primitive.topology = state.topology;
    desc.primitive.frontFace = state.front_face;
    desc.primitive.cullMode = state.cull_mode;

    if (state.topology == .TriangleStrip || state.topology == .LineStrip) &&
       geometry.index_buffer {
        desc.primitive.stripIndexFormat = geometry.index_format;
    }

    desc.multisample.count = pass_info.sample_count;
    desc.multisample.mask = 0xFFFF_FFFF;

    depth: WGPUDepthStencilState;

    if pass_info.depth_format != .Undefined {
        depth.format = pass_info.depth_format;
        depth.depthWriteEnabled = ifx state.depth_write then .True else .False;
        depth.depthCompare = state.depth_compare;
        if depth.depthCompare == .Undefined {
            depth.depthCompare = ifx state.depth_test then .Less else .Always;
        }
        desc.depthStencil = *depth;
    }

    pipeline := wgpuDeviceCreateRenderPipeline(shader.device, *desc);

    if !pipeline log_error("OGPU: the device could not create the mesh pipeline");

    return pipeline;
}
