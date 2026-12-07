// Render pipeline construction. Stage descriptions and the shared vertex-source lowering are in
// `pipeline_source.jai`.

NO_GENERATED_GROUP :: 0xFFFF_FFFF;

// A render pipeline that also owns the bind group generated from its stage captures. When there
// are no captures, `group_index` is NO_GENERATED_GROUP and `group` is empty. The root owns the
// native pipeline and the generated group's records; the native fields here are borrowed.
// `vertex_type` is the reflected vertex element type the pipeline was built from, borrowed from
// the compiler's type table; it is null for the explicit attribute path. `input_streams` keeps the
// layout key and stride of each slot declared through `inputs`, so `bindVertexBuffers` can match
// concrete buffers to slots.
Bound_Render_Pipeline :: struct {
    root: *Root;
    pipeline_record: s64 = -1;
    pipeline: WGPURenderPipeline;
    group: BindGroup;
    group_index: u32 = NO_GENERATED_GROUP;
    device: WGPUDevice;
    queue: WGPUQueue;
    color_format: WGPUTextureFormat;
    id_format: WGPUTextureFormat = .Undefined;
    // Depth and stencil state the pipeline was built with, for attachment validation.
    depth_format: WGPUTextureFormat = .Undefined;
    has_depth: bool;
    has_stencil: bool;
    depth_only: bool;
    stencil_only: bool;
    sample_count: u32 = 1;
    vertex_type: *Type_Info_Struct;
    input_streams: [MAX_VERTEX_INPUT_STREAMS] Vertex_Input_Stream;
    input_stream_count: s64;
    reflected_group_count: s64;
    reflected_metadata: *Reflected_Pipeline_Metadata;
    owned_layout_count: s64;
    owned_layout_records: [MAX_PIPELINE_BIND_GROUPS] s64;
    metadata_record: s64 = -1;
}

// Creates a triangle-list pipeline with one color target and the vertex inputs named by `inputs`,
// `vertex_buffer`, `attribs` or `vertex_streams`.
//
// Stage captures are resolved into one generated bind group, appended after either the shared
// layout or the explicit raw bind group layouts. The returned wrapper holds the native pipeline and
// that generated group; the root owns both, and the fields here are borrowed handles valid until
// root destruction.
//
// The captured uniforms remain application-owned. Release this pipeline before releasing them.
createRenderPipeline :: (root: *Root, options: RenderPipelineOptions) -> pipeline: Bound_Render_Pipeline, success: bool {
    if !root_open(root) return .{}, false;

    if options.shared_layout {
        if options.bind_group_layouts.count > 0 {
            log_error("TypeGPU: a pipeline uses either bind_group_layouts or shared_layout, not both");
            return .{}, false;
        }

        if options.shared_layout.root != root {
            log_error("TypeGPU: the shared layout belongs to a different root");
            return .{}, false;
        }

        layout_record := root_record(root, options.shared_layout.record, .BIND_GROUP_LAYOUT);

        if !layout_record || !layout_record.payload || !options.shared_layout.native_layout {
            log_error("TypeGPU: createRenderPipeline on a released shared layout");
            return .{}, false;
        }
    }

    start := root_checkpoint(root);

    inferred_vertex: [..] Capture;
    defer array_free(inferred_vertex);
    inferred_fragment: [..] Capture;
    defer array_free(inferred_fragment);

    bindings, resolved := resolve_pipeline_captures(options, *inferred_vertex, *inferred_fragment);

    defer array_free(bindings);

    if !resolved return .{}, false;
    if !captureSharedLayoutsValid(bindings, options.shared_layout) return .{}, false;

    group_index := cast(u32) options.bind_group_layouts.count;
    if options.shared_layout group_index = 1;

    prepared, prepared_ok := prepare_render_pipeline(root, options, bindings, group_index);

    defer release_prepared_pipeline(*prepared);

    if !prepared_ok return .{}, false;

    layouts: [..] Bind_Group_Layout;
    entries: [..] Entry;
    defer array_free(layouts);
    defer array_free(entries);

    if bindings.count > 0 {
        for binding: bindings {
            array_add(*layouts, captureLayout(binding));
            array_add(*entries, captureEntry(binding));
        }

        pipeline.group, success = createBindGroup(root, layouts, entries);

        if !success return .{}, false;

        pipeline.group_index = group_index;
    }

    combined: [..] WGPUBindGroupLayout;
    defer array_free(combined);

    if options.shared_layout {
        array_add(*combined, options.shared_layout.native_layout);
    } else {
        for options.bind_group_layouts array_add(*combined, it);
    }

    if bindings.count > 0 array_add(*combined, pipeline.group.native_layout);

    decorated := prepared;
    decorated.options.bind_group_layouts = combined;

    native := build_render_pipeline(root, decorated);

    if !native {
        root_rollback(root, start);
        log_error("TypeGPU: could not create the render pipeline");
        return .{}, false;
    }

    pipeline_record, registered := register_render_pipeline(root, native);

    if !registered {
        root_rollback(root, start);
        return .{}, false;
    }

    pipeline.root = root;
    pipeline.pipeline_record = pipeline_record;
    pipeline.pipeline = native;
    pipeline.device = root.device;
    pipeline.queue = root.queue;
    pipeline.color_format = options.targets.format;
    pipeline.id_format = options.targets.id_format;
    pipeline.depth_format = options.depth_stencil.format;
    pipeline.has_depth = texture_format_is_depth(options.depth_stencil.format);
    pipeline.has_stencil = texture_format_is_stencil(options.depth_stencil.format);
    pipeline.depth_only = options.depth_only;
    pipeline.stencil_only = options.stencil_only;
    pipeline.sample_count = options.multisample_count;
    pipeline.vertex_type = prepared.vertex_type;
    pipeline.input_streams = prepared.input_streams;
    pipeline.input_stream_count = prepared.input_stream_count;

    return pipeline, true;
}

// Sets a bound pipeline and, when it has one, its generated group on the pass. The root records
// are validated first, so a prepared state whose resources were released is rejected.
setPipeline :: (pass: WGPURenderPassEncoder, pipeline: Bound_Render_Pipeline) {
    if !pass {
        log_error("TypeGPU: setPipeline needs a live pass");
        return;
    }

    root := pipeline.root;

    if !root || root.closed {
        log_error("TypeGPU: setPipeline on a destroyed root");
        return;
    }

    pipeline_record := root_record(root, pipeline.pipeline_record, .RENDER_PIPELINE);

    if !pipeline_record || !pipeline_record.payload {
        log_error("TypeGPU: setPipeline on a released pipeline");
        return;
    }

    if pipeline.group_index != NO_GENERATED_GROUP {
        if !bind_group_live(root, pipeline.group) {
            log_error("TypeGPU: setPipeline on a released generated group or capture");
            return;
        }

        group_record := root_record(root, pipeline.group.group_record, .BIND_GROUP);
        if !group_record || !group_record.payload {
            log_error("TypeGPU: setPipeline on a released generated group");
            return;
        }
    }

    wgpuRenderPassEncoderSetPipeline(pass, cast(WGPURenderPipeline) pipeline_record.payload);

    if pipeline.group_index != NO_GENERATED_GROUP {
        group_record := root_record(root, pipeline.group.group_record, .BIND_GROUP);
        wgpuRenderPassEncoderSetBindGroup(pass, pipeline.group_index, cast(WGPUBindGroup) group_record.payload, 0, null);
    }
}

// Releases the native pipeline and then its generated bind group by consuming their root records.
// Copies observe the disposal; repeated release is safe.
release :: (pipeline: *Bound_Render_Pipeline) {
    if !pipeline.root return;

    root := pipeline.root;

    if !root.closed {
        root_consume(root, pipeline.pipeline_record, .RENDER_PIPELINE);
        release(*pipeline.group);

        for index: 0..pipeline.owned_layout_count - 1 {
            root_consume(root, pipeline.owned_layout_records[index], .BIND_GROUP_LAYOUT);
        }

        if pipeline.metadata_record >= 0 root_consume(root, pipeline.metadata_record, .REFLECTED_METADATA);
    }

    pipeline.root = null;
    pipeline.pipeline_record = -1;
    pipeline.pipeline = null;
    pipeline.group_index = NO_GENERATED_GROUP;
    pipeline.device = null;
    pipeline.queue = null;
    pipeline.color_format = .Undefined;
    pipeline.id_format = .Undefined;
    pipeline.depth_format = .Undefined;
    pipeline.has_depth = false;
    pipeline.has_stencil = false;
    pipeline.depth_only = false;
    pipeline.stencil_only = false;
    pipeline.sample_count = 1;
    pipeline.vertex_type = null;
    pipeline.input_stream_count = 0;
    pipeline.reflected_group_count = 0;
    pipeline.reflected_metadata = null;
    pipeline.owned_layout_count = 0;
    pipeline.metadata_record = -1;
}
