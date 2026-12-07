// Stage descriptions and the shared vertex-source lowering both pipeline factories use.
//
// A stage borrows its WGSL text, capture names and constant names until pipeline creation returns.
// The lowering validates the one vertex attribute source, derives native attributes and the WGSL
// `VertexInput` struct for a reflected vertex buffer, and prepends the generated declarations to
// the stage text.

// A value for one WGSL `override` in a stage. WebGPU carries every constant as a float64, so a
// `u32` is widened directly and stays exact; the stage's `override` declaration supplies the type.
// `pipelineConstantF32`/`pipelineConstantU32` are the typed entry points.
Pipeline_Constant :: struct {
    name: string;
    value: float64;
}

pipelineConstantF32 :: (name: string, value: float) -> Pipeline_Constant {
    return .{ name = name, value = cast(float64) value };
}

pipelineConstantU32 :: (name: string, value: u32) -> Pipeline_Constant {
    return .{ name = name, value = cast(float64) value };
}

// Stage source, entry point and the bindings the stage uses. Captures come from an explicit list
// or from one borrowed resource record (`resources`), whose members the composed source names.
VertexFn :: struct {
    source: string;
    entry_point: string;
    uniforms: [] Capture;
    constants: [] Pipeline_Constant;
    resources: Stage_Resources;
}

FragmentFn :: struct {
    source: string;
    entry_point: string;
    uniforms: [] Capture;
    constants: [] Pipeline_Constant;
    resources: Stage_Resources;
}

// One explicit vertex stream: a buffer, its step mode, its stride and its native attributes. Use it
// when several streams feed one pipeline, or when the stream is not the host record layout, such
// as a storage array fetched by stride.
Vertex_Stream :: struct {
    buffer: Buffer;
    step_mode: WGPUVertexStepMode = .Vertex;
    stride: u64;
    attributes: [] WGPUVertexAttribute;
}

// One stencil face. WebGPU's neutral defaults compare always and keep on every operation.
Stencil_Face_Options :: struct {
    compare: WGPUCompareFunction = .Always;
    fail_op: WGPUStencilOperation = .Keep;
    depth_fail_op: WGPUStencilOperation = .Keep;
    pass_op: WGPUStencilOperation = .Keep;
}

// Optional depth and stencil testing. `format = .Undefined` (the default) means the pipeline has
// neither. `.Stencil8` is stencil-only: the depth settings are ignored and the stencil state is
// written. Other stencil-capable formats are outside this API slice, so a depth-only format
// rejects any non-neutral stencil option.
Depth_Stencil_Options :: struct {
    format: WGPUTextureFormat = .Undefined;
    depth_write_enabled := true;
    compare: WGPUCompareFunction = .Less;
    stencil_front: Stencil_Face_Options;
    stencil_back: Stencil_Face_Options;
    stencil_read_mask: u32 = 0xFFFF_FFFF;
    stencil_write_mask: u32 = 0xFFFF_FFFF;
}

// True for a face left at WebGPU's neutral defaults.
stencil_face_is_neutral :: (face: Stencil_Face_Options) -> bool {
    neutral: Stencil_Face_Options;
    return face.compare == neutral.compare && face.fail_op == neutral.fail_op &&
           face.depth_fail_op == neutral.depth_fail_op && face.pass_op == neutral.pass_op;
}

// True when no stencil option changes the neutral state.
stencil_options_are_neutral :: (options: Depth_Stencil_Options) -> bool {
    return stencil_face_is_neutral(options.stencil_front) && stencil_face_is_neutral(options.stencil_back) &&
           options.stencil_read_mask == 0xFFFF_FFFF && options.stencil_write_mask == 0xFFFF_FFFF;
}

stencil_face_state :: (face: Stencil_Face_Options) -> WGPUStencilFaceState {
    return .{ compare = face.compare, failOp = face.fail_op, depthFailOp = face.depth_fail_op, passOp = face.pass_op };
}

// Vertex input comes from exactly one source: selections through `inputs` (the high-level path),
// explicit `attribs` for one manual stream, the reflected `vertex_buffer` for a typed vertex
// buffer, or explicit `vertex_streams` for several manual streams. `inputs` derives slots, shader
// locations and the WGSL `VertexInput` struct from layout and field selections; the buffers are
// bound later with `bindVertexBuffers`. `topology` defaults to a triangle list, so omitting it
// keeps the previous behavior. `shared_layout` is the typed alternative to `bind_group_layouts`;
// pipeline preparation validates the borrowed handle and emits its stage-visible declarations.
RenderPipelineOptions :: struct {
    attribs: struct {
        schema: Schema;
        attributes: [] WGPUVertexAttribute;
    }
    vertex_buffer: Buffer;
    vertex_streams: [] Vertex_Stream;
    inputs: [] Vertex_Input;
    vertex: VertexFn;
    fragment: FragmentFn;
    // `format` is colour target 0; `id_format`, when defined, adds location 1 (an `R32Uint` ID
    // target, for example). Both are lowered without blending. Callers of `drawMany` cannot use the
    // second target because `Draw_Target` describes one colour attachment.
    targets: struct {
        format: WGPUTextureFormat;
        id_format: WGPUTextureFormat = .Undefined;
    }
    topology: WGPUPrimitiveTopology = .TriangleList;
    front_face: WGPUFrontFace = .CCW;
    cull_mode: WGPUCullMode = .None;
    depth_stencil: Depth_Stencil_Options;
    multisample_count: u32 = 1;
    // A depth-only pipeline keeps its fragment entry point (which writes `@builtin(frag_depth)`)
    // but declares no colour targets. `targets.format` is ignored for it. A stencil-only pipeline
    // has no fragment stage at all and also declares no colour targets.
    depth_only := false;
    stencil_only := false;
    bind_group_layouts: [] WGPUBindGroupLayout;
    shared_layout: *Shared_Bind_Group_Layout;
}

// `constants` name WGSL `override`s the stage requires; an omitted slice supplies none.
vertexFn :: (source: string, entry_point := "main", uniforms: [] Capture = .[], constants: [] Pipeline_Constant = .[]) -> VertexFn {
    return .{ source = source, entry_point = entry_point, uniforms = uniforms, constants = constants };
}

// A vertex stage whose captures are inferred from the typed-uniform members `resources` names in
// the composed source.
vertexFn :: (source: string, entry_point: string, resources: *$R) -> VertexFn {
    return .{ source = source, entry_point = entry_point, resources = stageResources(resources) };
}

fragmentFn :: (source: string, entry_point := "main", uniforms: [] Capture = .[], constants: [] Pipeline_Constant = .[]) -> FragmentFn {
    return .{ source = source, entry_point = entry_point, uniforms = uniforms, constants = constants };
}

// A fragment stage whose captures are inferred from the typed-uniform members `resources` names in
// the composed source.
fragmentFn :: (source: string, entry_point: string, resources: *$R) -> FragmentFn {
    return .{ source = source, entry_point = entry_point, resources = stageResources(resources) };
}

#scope_module

// Everything heap-backed for one pipeline creation. Both source strings are always owned;
// `attributes` is owned only when the layout came from a reflected vertex buffer, and
// `input_attributes` only when selections were lowered.
Prepared_Render_Pipeline :: struct {
    options: RenderPipelineOptions;
    vertex_source: string;
    fragment_source: string;
    vertex_type: *Type_Info_Struct;
    owns_attributes := false;
    combined_source: string;
    input_streams: [MAX_VERTEX_INPUT_STREAMS] Vertex_Input_Stream;
    input_stream_count: s64;
    input_attributes: [..] WGPUVertexAttribute;
}

// Shared lowering for both pipeline factories: validates the one attribute source, derives native
// attributes and the WGSL `VertexInput` struct for a reflected vertex buffer, and prepends the
// capture declarations and the generated struct to the vertex source. The caller always frees the
// result with `release_prepared_pipeline`.
prepare_render_pipeline :: (root: *Root, options: RenderPipelineOptions, bindings: [] Resolved_Capture, group: u32) -> prepared: Prepared_Render_Pipeline, success: bool {
    inputs := options.inputs.count > 0;
    reflected := options.vertex_buffer.root != null;
    explicit := options.attribs.attributes.count > 0 || options.attribs.schema.stride > 0;
    streams := options.vertex_streams.count > 0;
    sources: s32 = 0;
    if inputs sources += 1;
    if reflected sources += 1;
    if explicit sources += 1;
    if streams sources += 1;

    if sources > 1 {
        log_error("TypeGPU: a pipeline names one vertex input source: inputs, attribs, vertex_buffer or vertex_streams");
        return .{}, false;
    }

    if !validate_pipeline_constants(options.vertex.constants, "vertex") ||
       !validate_pipeline_constants(options.fragment.constants, "fragment") {
        return .{}, false;
    }

    prepared.options = options;

    if streams {
        for stream: options.vertex_streams {
            stream_index := it_index;

            if stream.attributes.count == 0 {
                log_error("TypeGPU: vertex stream % has no attributes", stream_index);
                return .{}, false;
            }

            if stream.stride == 0 || stream.stride % 4 != 0 {
                log_error("TypeGPU: vertex stream % has a % byte stride, which must be a positive multiple of 4", stream_index, stream.stride);
                return .{}, false;
            }

            if !prepare_vertex_stream(root, stream, stream_index) return .{}, false;
        }
    }

    if reflected {
        buffer := options.vertex_buffer;

        if buffer.root != root {
            log_error("TypeGPU: the reflected vertex buffer belongs to a different root");
            return .{}, false;
        }

        record := root_record(root, buffer.record, .BUFFER);

        if !record || !record.payload {
            log_error("TypeGPU: the reflected vertex buffer has been released");
            return .{}, false;
        }

        if !(buffer.usage & .Vertex) {
            log_error("TypeGPU: the reflected vertex buffer was not created with vertex usage");
            return .{}, false;
        }

        if !buffer.vertex_type {
            log_error("TypeGPU: the reflected vertex buffer has no vertex type; create it with createVertexBuffer");
            return .{}, false;
        }

        layout, derived := vertex_layout_derive(buffer.vertex_type);

        defer vertex_layout_free(*layout);

        if !derived return .{}, false;

        declaration := vertex_layout_input(*layout);

        defer {
            if declaration.count free(declaration);
        }

        prepared.options.attribs.schema = .{ stride = layout.stride, align = layout.alignment };
        prepared.options.attribs.attributes = vertex_layout_attributes(*layout);
        prepared.owns_attributes = true;
        prepared.vertex_type = buffer.vertex_type;
        prepared.vertex_source = decorate_source(options.vertex.source, declaration, bindings, group, .Vertex, options.shared_layout);
    } else if inputs {
        lowered, lowered_ok := lower_vertex_input_geometry(options.inputs);

        if !lowered_ok return .{}, false;

        declaration := vertex_input_declaration(lowered.fields);

        defer {
            if declaration.count free(declaration);
        }

        array_free(lowered.fields);
        lowered.fields = [..] Selection_Field.{};

        prepared.input_streams = lowered.streams;
        prepared.input_stream_count = lowered.stream_count;
        prepared.input_attributes = lowered.attributes;
        lowered.attributes = [..] WGPUVertexAttribute.{};

        prepared.vertex_source = decorate_source(options.vertex.source, declaration, bindings, group, .Vertex, options.shared_layout);
    } else {
        prepared.vertex_source = decorate_source(options.vertex.source, "", bindings, group, .Vertex, options.shared_layout);
    }

    prepared.fragment_source = "";

    if !options.stencil_only {
        prepared.fragment_source = decorate_source(options.fragment.source, "", bindings, group, .Fragment, options.shared_layout);
    }

    prepared.options.vertex.source = prepared.vertex_source;
    prepared.options.fragment.source = prepared.fragment_source;

    return prepared, true;
}

// One validated pipeline constant as the native entry the stage descriptors expect.
native_constant :: (constant: Pipeline_Constant) -> WGPUConstantEntry {
    entry: WGPUConstantEntry;
    entry.key = to_string_view(constant.name);
    entry.value = constant.value;

    return entry;
}

// Resolves the vertex and fragment stages' captures: the explicit lists, or the typed-uniform
// members each composed source names in its resource record. The inferred arrays are caller-owned
// and must outlive the returned manifest and the pipeline creation that follows.
resolve_pipeline_captures :: (options: RenderPipelineOptions, inferred_vertex: *[..] Capture,
                              inferred_fragment: *[..] Capture) -> bindings: [..] Resolved_Capture, success: bool {
    vertex_captures, vertex_ok := stageCaptures(options.vertex.source, options.vertex.entry_point,
                                                options.vertex.uniforms, options.vertex.resources,
                                                options.shared_layout, .Vertex,
                                                inferred_vertex, "vertex");
    if !vertex_ok return bindings, false;

    // A stencil-only pipeline omits the fragment stage, so it has no fragment captures.
    fragment_captures: [] Capture;

    if !options.stencil_only {
        fragment_ok: bool;
        fragment_captures, fragment_ok = stageCaptures(options.fragment.source, options.fragment.entry_point,
                                                       options.fragment.uniforms, options.fragment.resources,
                                                       options.shared_layout, .Fragment,
                                                       inferred_fragment, "fragment");
        if !fragment_ok return bindings, false;
    }

    return resolveCaptures(vertex_captures, fragment_captures);
}

// Validates the borrowed buffer behind one explicit vertex stream.
prepare_vertex_stream :: (root: *Root, stream: Vertex_Stream, index: s64) -> bool {
    buffer := stream.buffer;

    if buffer.root != root {
        log_error("TypeGPU: vertex stream % belongs to a different root", index);
        return false;
    }

    record := root_record(root, buffer.record, .BUFFER);

    if !record || !record.payload {
        log_error("TypeGPU: vertex stream % has been released", index);
        return false;
    }

    if !(buffer.usage & .Vertex) {
        log_error("TypeGPU: vertex stream % was not created with vertex usage", index);
        return false;
    }

    return true;
}

release_prepared_pipeline :: (prepared: *Prepared_Render_Pipeline) {
    if prepared.vertex_source.count free(prepared.vertex_source);
    if prepared.fragment_source.count free(prepared.fragment_source);
    if prepared.owns_attributes array_free(prepared.options.attribs.attributes);
    if prepared.input_attributes.count array_free(prepared.input_attributes);

    prepared.vertex_source = "";
    prepared.fragment_source = "";
    prepared.options.attribs.attributes = .[];
    prepared.owns_attributes = false;
    prepared.input_attributes = [..] WGPUVertexAttribute.{};
    prepared.input_stream_count = 0;
}

// Names and values are checked here, before any native object exists; WebGPU still validates that
// each name matches a required `override` and that the value fits its declared type.
validate_pipeline_constants :: (constants: [] Pipeline_Constant, stage: string) -> bool {
    for constant, index: constants {
        if !valid_wgsl_name(constant.name) {
            log_error("TypeGPU: the % stage constant '%' is not a usable WGSL identifier", stage, constant.name);
            return false;
        }

        if !Math.is_finite(constant.value) {
            log_error("TypeGPU: the % stage constant '%' is not finite", stage, constant.name);
            return false;
        }

        for earlier: 0..index - 1 {
            if constants[earlier].name == constant.name {
                log_error("TypeGPU: the % stage names the constant '%' twice", stage, constant.name);
                return false;
            }
        }
    }

    return true;
}
