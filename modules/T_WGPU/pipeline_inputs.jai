// Vertex input layouts and field selections.
//
// A layout is a small copyable descriptor naming an element type, its physical representation and
// its step mode. A selection names all fields of a layout (`attribs`) or one field, optionally under
// a different shader name (`attrib`). Pipeline creation groups selections by layout, assigns vertex
// stream slots in first-use order and shader locations in selection order, then derives both the
// native attributes and the generated WGSL `VertexInput` struct from that one mapping.
//
// ```jai
// geometry := tgpu.vertexLayout(ParticleGeometry, .Instance);
// data := tgpu.storageVertexLayout(ParticleData, .Instance);
//
// // color, tilt and angle at locations 0-2; position as `center` at location 3.
// inputs = .[tgpu.attribs(geometry), tgpu.attrib(data, "position", as_name = "center")]
// ```
Vertex_Representation :: enum {
    HOST;
    STORAGE;
}

// How a vertex stream's bytes are laid out. `HOST` uses the element's own record offsets and
// stride; `STORAGE` uses its WGSL storage offsets and array stride, which may include padding.
Vertex_Input_Layout :: struct {
    element: *Type_Info;
    representation: Vertex_Representation;
    step_mode: WGPUVertexStepMode;
}

// One requested selection. An empty `field` selects every stored field in declaration order. A
// single field keeps its own shader name unless `as_name` gives another one.
Vertex_Input :: struct {
    layout: Vertex_Input_Layout;
    field: string;
    as_name: string;
}

// A host-layout stream for `T`. Reflection and validation are deferred to pipeline creation.
vertexLayout :: ($T: Type, step_mode := WGPUVertexStepMode.Vertex) -> Vertex_Input_Layout {
    return .{ element = type_info(T), representation = .HOST, step_mode = step_mode };
}

// A storage-layout stream for `T`: fetched with the WGSL storage offsets and array stride.
storageVertexLayout :: ($T: Type, step_mode := WGPUVertexStepMode.Vertex) -> Vertex_Input_Layout {
    return .{ element = type_info(T), representation = .STORAGE, step_mode = step_mode };
}

// Selects every fetchable field of `layout`, in declaration order.
attribs :: (layout: Vertex_Input_Layout) -> Vertex_Input {
    return .{ layout = layout };
}

// Selects one field of `layout`. `as_name` defaults to the field's own name.
attrib :: (layout: Vertex_Input_Layout, field: string, as_name := "") -> Vertex_Input {
    return .{ layout = layout, field = field, as_name = as_name };
}

// The generated `VertexInput` declaration for `inputs`, without creating a pipeline. Useful for
// diagnostics and tests. Returns an empty string, after logging why, when lowering fails. The
// caller frees the result.
vertexInputsDeclaration :: (inputs: [] Vertex_Input) -> string {
    lowered, success := lower_vertex_input_geometry(inputs);

    if !success {
        array_free(lowered.attributes);
        array_free(lowered.fields);
        return "";
    }

    declaration := vertex_input_declaration(lowered.fields);
    array_free(lowered.attributes);
    array_free(lowered.fields);
    return declaration;
}

#scope_module

MAX_VERTEX_INPUT_STREAMS :: 8;

// One pipeline vertex stream after lowering: its layout key, stride and the range of the lowered
// attribute array that belongs to it.
Vertex_Input_Stream :: struct {
    layout: Vertex_Input_Layout;
    stride: u64;
    attribute_start: s64;
    attribute_count: s64;
}

// One selected field, before it is grouped per stream.
Selection_Field :: struct {
    slot: s64;
    location: u32;
    name: string;
    wgsl_type: string;
    offset: s64;
    format: WGPUVertexFormat;
}

// The physical selections lowered for one pipeline creation. `attributes` and `fields` are owned by
// the caller; strings borrow the layout/type table and stream keys are kept for buffer matching.
Lowered_Vertex_Inputs :: struct {
    streams: [MAX_VERTEX_INPUT_STREAMS] Vertex_Input_Stream;
    stream_count: s64;
    attributes: [..] WGPUVertexAttribute;
    fields: [..] Selection_Field;
}

// A layout key survives copies of the descriptor: type identity plus representation and step mode.
same_vertex_input_layout :: (a, b: Vertex_Input_Layout) -> bool {
    return a.element == b.element && a.representation == b.representation && a.step_mode == b.step_mode;
}

// The element type name for diagnostics.
input_element_name :: (layout: Vertex_Input_Layout) -> string {
    if !layout.element || layout.element.type != .STRUCT return "<unknown>";

    return (cast(*Type_Info_Struct) layout.element).name;
}

// Lowers a selection list. Every check happens here, before a native pipeline exists: unknown
// fields, unusable or duplicate shader names, unsupported field types and the stream limit.
lower_vertex_input_geometry :: (inputs: [] Vertex_Input) -> lowered: Lowered_Vertex_Inputs, success: bool {
    if inputs.count == 0 {
        log_error("TypeGPU: a pipeline needs at least one vertex input selection");
        return .{}, false;
    }

    selections: [..] Selection_Field;
    defer array_free(selections);

    for input: inputs {
        view, stride, view_ok := lower_input_fields(input);

        defer array_free(view);

        if !view_ok return .{}, false;

        slot: s64 = -1;

        for index: 0..lowered.stream_count - 1 {
            if same_vertex_input_layout(lowered.streams[index].layout, input.layout) {
                slot = index;
                break;
            }
        }

        if slot < 0 {
            if lowered.stream_count >= MAX_VERTEX_INPUT_STREAMS {
                log_error("TypeGPU: at most % vertex input layouts are supported", MAX_VERTEX_INPUT_STREAMS);
                return .{}, false;
            }

            slot = lowered.stream_count;
            lowered.streams[slot].layout = input.layout;
            lowered.streams[slot].stride = cast(u64) stride;
            lowered.stream_count += 1;
        }

        if input.field.count == 0 {
            for field: view {
                if !append_input_selection(*selections, slot, field, field.name) return .{}, false;
            }
        } else {
            found := false;

            for field: view {
                if field.name != input.field continue;

                name := field.name;
                if input.as_name.count name = input.as_name;

                if !append_input_selection(*selections, slot, field, name) return .{}, false;

                found = true;
                break;
            }

            if !found {
                log_error("TypeGPU: '%' has no vertex field '%'", input_element_name(input.layout), input.field);
                return .{}, false;
            }
        }
    }

    array_resize(*lowered.attributes, selections.count);

    written: s64 = 0;

    for stream_index: 0..lowered.stream_count - 1 {
        start := written;

        for selection: selections {
            if selection.slot != stream_index continue;

            lowered.attributes[written].format = selection.format;
            lowered.attributes[written].offset = cast(u64) selection.offset;
            lowered.attributes[written].shaderLocation = selection.location;
            written += 1;
        }

        lowered.streams[stream_index].attribute_start = start;
        lowered.streams[stream_index].attribute_count = written - start;
    }

    lowered.fields = selections;
    selections = [..] Selection_Field.{};

    return lowered, true;
}

// Adds generated WGSL only for decorated pipelines and explicit declaration callers. Reflected
// modules already declare their own vertex interface and use the geometry-only lowering above.
vertex_input_declaration :: (fields: [] Selection_Field) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    print_to_builder(*builder, "struct % {\n", VERTEX_INPUT_NAME);

    for field: fields {
        print_to_builder(*builder, "    @location(%) %: %,\n", field.location, field.name, field.wgsl_type);
    }

    append(*builder, "};");

    return builder_to_string(*builder);
}

// A field of one derived layout in the form the selection logic needs.
Input_Field :: struct {
    name: string;
    offset: s64;
    wgsl_type: string;
    format: WGPUVertexFormat;
}

// Derives the layout for one selection and flattens its fields. The caller frees `view`.
lower_input_fields :: (input: Vertex_Input) -> view: [..] Input_Field, stride: s64, success: bool {
    if input.layout.representation == .HOST {
        layout, derived := vertex_layout_derive(input.layout.element);

        defer vertex_layout_free(*layout);

        if !derived return view, stride, false;

        stride = layout.stride;

        for field: layout.fields {
            array_add(*view, Input_Field.{
                name = field.name,
                offset = field.offset,
                wgsl_type = field.wgsl_type,
                format = field.format,
            });
        }

        return view, stride, true;
    }

    layout, derived := storage_layout_derive(input.layout.element);

    defer storage_layout_free(*layout);

    if !derived return view, stride, false;

    stride = layout.array_stride;

    for field: layout.fields {
        format, format_ok := vertex_format_for_wgsl(field.wgsl_type);

        if !format_ok {
            log_error("TypeGPU: the storage field '%' has no vertex fetch format", field.name);
            array_reset(*view);
            return view, 0, false;
        }

        array_add(*view, Input_Field.{
            name = field.name,
            offset = field.offset,
            wgsl_type = field.wgsl_type,
            format = format,
        });
    }

    return view, stride, true;
}

// Adds one selected field under `name`, rejecting unusable and duplicate WGSL names.
append_input_selection :: (selections: *[..] Selection_Field, slot: s64, field: Input_Field, name: string) -> bool {
    if !valid_wgsl_name(name) {
        log_error("TypeGPU: '%' is not a usable WGSL name for the vertex field '%'", name, field.name);
        return false;
    }

    for existing: selections.* {
        if existing.name == name {
            log_error("TypeGPU: the vertex input name '%' is used twice", name);
            return false;
        }
    }

    array_add(selections, Selection_Field.{
        slot = slot,
        location = cast(u32) selections.count,
        name = name,
        wgsl_type = field.wgsl_type,
        offset = field.offset,
        format = field.format,
    });

    return true;
}

vertex_format_for_wgsl :: (wgsl: string) -> format: WGPUVertexFormat, found: bool {
    if wgsl == "f32" return .Float32, true;
    if wgsl == "vec2f" return .Float32x2, true;
    if wgsl == "vec3f" return .Float32x3, true;
    if wgsl == "vec4f" return .Float32x4, true;

    return .Float32, false;
}
