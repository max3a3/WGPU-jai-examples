// A named connection from a shader stage to a live resource. A uniform capture is a read-only
// scalar or record binding. A storage capture is a writable array of records and is compute-only.
// The sampler and sampled texture kinds are read-only stage inputs.
Capture_Kind :: enum {
    UNIFORM;
    STORAGE_READ_WRITE;
    FILTERING_SAMPLER;
    TEXTURE_2D;
}

// A capture borrows the buffer; it must outlive pipeline creation and every dispatch or draw that
// uses it. Uniform records retain their schema so generated declarations and native sizes agree.
Capture :: struct {
    name: string;
    buffer: Buffer;
    kind: Capture_Kind = .UNIFORM;
    wgsl_type: string;
    record: Uniform_Record;
    binding_size: u64;
    element_type: *Type_Info_Struct;
    element_count: s64;
    sampler: Sampler;
    texture_view: Texture_View;
}

// One distinct resource after resolving the stage capture lists.
Resolved_Capture :: struct {
    name: string;
    buffer: Buffer;
    kind: Capture_Kind;
    wgsl_type: string;
    record: Uniform_Record;
    element_type: *Type_Info_Struct;
    element_count: s64;
    sampler: Sampler;
    texture_view: Texture_View;
    binding: u32;
    size: u64;
    visibility: WGPUShaderStage;
}

// Connects a typed uniform to a shader name. A record uniform uses its schema name as the WGSL type;
// scalar and vector uniforms retain their direct type mapping.
capture :: (name: string, uniform: $U/Typed_Uniform) -> Capture {
    wgsl_type := wgsl_uniform_type(U.T);
    if uniform.record.field_count > 0 wgsl_type = uniform.record.name;

    return .{
        name = name,
        buffer = uniform.buffer,
        kind = .UNIFORM,
        wgsl_type = wgsl_type,
        record = uniform.record,
        binding_size = uniform.buffer.byte_size,
    };
}

// Connects a typed mutable storage view to a shader name. The generated declaration is a fixed
// length array of the storage element type with `storage, read_write` access.
capture :: (name: string, mutable: $M/Mutable) -> Capture {
    return .{
        name = name,
        buffer = mutable.buffer,
        kind = .STORAGE_READ_WRITE,
        binding_size = mutable.buffer.byte_size,
        element_type = cast(*Type_Info_Struct) type_info(M.T),
        element_count = mutable.count,
    };
}

// Connects a filtering sampler to a shader name. Use `createSampler` with linear min/mag filters.
capture :: (name: string, sampler: Sampler) -> Capture {
    return .{ name = name, kind = .FILTERING_SAMPLER, sampler = sampler };
}

// Connects a texture's borrowed default view to a shader name as a sampled `texture_2d<f32>`.
capture :: (name: string, texture: Texture) -> Capture {
    return .{ name = name, kind = .TEXTURE_2D, texture_view = default_texture_view(texture) };
}

// Connects an explicit sampled colour view to a shader name as a `texture_2d<f32>`.
capture :: (name: string, view: Texture_View) -> Capture {
    return .{ name = name, kind = .TEXTURE_2D, texture_view = view };
}

// Resolves the vertex, fragment and compute capture lists into one binding manifest. Vertex captures
// are visited first, then fragment, then compute. A buffer shared by stages widens visibility; names,
// kinds, types and record layouts must agree. The caller frees the returned array.
resolveCaptures :: (vertex: [] Capture, fragment: [] Capture, compute: [] Capture = .[]) -> bindings: [..] Resolved_Capture, success: bool {
    if !append_stage_captures(*bindings, vertex, .Vertex, "vertex") ||
       !append_stage_captures(*bindings, fragment, .Fragment, "fragment") ||
       !append_stage_captures(*bindings, compute, .Compute, "compute") {
        array_reset(*bindings);
        return bindings, false;
    }

    return bindings, true;
}

// The native bind group layout entry for one resolved capture.
captureLayout :: (capture: Resolved_Capture) -> Bind_Group_Layout {
    if capture.kind == .UNIFORM return bindGroupLayout(capture.binding, capture.visibility, capture.size);
    if capture.kind == .STORAGE_READ_WRITE return bindGroupLayout(capture.binding, capture.visibility, capture.size, .Storage);
    if capture.kind == .TEXTURE_2D return .{ binding = capture.binding, visibility = capture.visibility, kind = .TEXTURE };

    return .{ binding = capture.binding, visibility = capture.visibility, kind = .SAMPLER, sampler_type = .Filtering };
}

// The native bind group entry for one resolved capture.
captureEntry :: (capture: Resolved_Capture) -> Entry {
    if capture.kind == .TEXTURE_2D return .{ binding = capture.binding, texture_view = capture.texture_view };
    if capture.kind == .FILTERING_SAMPLER return .{ binding = capture.binding, sampler = capture.sampler };

    return uniformEntry(capture.binding, capture.buffer, 0, capture.size);
}

#scope_module

// True when every captured record name agrees with the same name in the shared layout. Identical
// definitions are emitted once; different layouts would otherwise create an invalid WGSL module.
captureSharedLayoutsValid :: (bindings: [] Resolved_Capture, shared_layout: *Shared_Bind_Group_Layout) -> bool {
    if !shared_layout return true;

    for binding: bindings {
        if binding.kind != .UNIFORM || binding.record.field_count == 0 continue;

        for index: 0..shared_layout.binding_count - 1 {
            shared := shared_layout.bindings[index];
            if shared.kind != .UNIFORM || shared.record.name != binding.record.name continue;
            if !uniform_records_equal(shared.record, binding.record) {
                log_error("TypeGPU: capture record '%' conflicts with the shared layout record", binding.record.name);
                return false;
            }
        }
    }

    return true;
}

#scope_file

Capture_Merge :: enum {
    NEW;
    MERGED;
    FAILED;
}

// Merges one stage's captures into the manifest, assigning the next binding number to each new
// buffer and widening the visibility of a buffer another stage already captured.
append_stage_captures :: (bindings: *[..] Resolved_Capture, captures: [] Capture, stage: WGPUShaderStage, stage_name: string) -> bool {
    for capture: captures {
        if !validate_capture(capture, stage_name) return false;

        if capture.kind == .STORAGE_READ_WRITE && stage != .Compute {
            log_error("TypeGPU: the writable storage capture '%' is only available in a compute stage", capture.name);
            return false;
        }

        merge := merge_existing_capture(bindings, capture, stage, stage_name);
        if merge == .FAILED return false;
        if merge == .MERGED continue;

        if !validate_new_capture_binding(bindings.*, capture) return false;

        array_add(bindings, Resolved_Capture.{
            name = capture.name,
            buffer = capture.buffer,
            kind = capture.kind,
            wgsl_type = capture.wgsl_type,
            record = capture.record,
            element_type = capture.element_type,
            element_count = capture.element_count,
            sampler = capture.sampler,
            texture_view = capture.texture_view,
            binding = cast(u32) bindings.count,
            size = capture.binding_size,
            visibility = stage,
        });
    }

    return true;
}

// Merges a capture into the binding for its buffer, widening visibility. A name collision with any
// other binding fails in binding order. Returns `.NEW` when no binding uses this buffer.
merge_existing_capture :: (bindings: *[..] Resolved_Capture, capture: Capture, stage: WGPUShaderStage, stage_name: string) -> Capture_Merge {
    for *existing: bindings.* {
        if capture_source_matches(existing.*, capture) {
            if existing.visibility & stage {
                log_error("TypeGPU: '%' is captured twice in the % stage", capture.name, stage_name);
                return .FAILED;
            }

            if existing.name != capture.name {
                log_error("TypeGPU: a capture shared by several stages has names '%' and '%'", existing.name, capture.name);
                return .FAILED;
            }

            if existing.kind != capture.kind {
                log_error("TypeGPU: the capture '%' has different kinds across stages", capture.name);
                return .FAILED;
            }

            if existing.kind == .UNIFORM {
                if existing.wgsl_type != capture.wgsl_type || existing.size != capture.binding_size ||
                   !uniform_records_equal(existing.record, capture.record) {
                    log_error("TypeGPU: uniform capture '%' has different types or layouts across stages", capture.name);
                    return .FAILED;
                }
            } else if existing.kind == .STORAGE_READ_WRITE {
                if existing.element_type != capture.element_type || existing.element_count != capture.element_count {
                    log_error("TypeGPU: the storage capture '%' shared by several stages has different element types", capture.name);
                    return .FAILED;
                }
            }

            existing.visibility |= stage;
            return .MERGED;
        }

        if existing.name == capture.name {
            log_error("TypeGPU: the capture name '%' is already used by another binding", capture.name);
            return .FAILED;
        }

        if capture.kind == .UNIFORM && existing.kind == .UNIFORM &&
           capture.record.field_count > 0 && existing.record.field_count > 0 &&
           capture.record.name == existing.record.name &&
           !uniform_records_equal(capture.record, existing.record) {
            log_error("TypeGPU: two captures are both named '%' with different record layouts", capture.record.name);
            return .FAILED;
        }
    }

    return .NEW;
}

// Checks a new storage binding's element name against capture names and other storage element types.
validate_new_capture_binding :: (bindings: [] Resolved_Capture, capture: Capture) -> bool {
    if capture.kind != .STORAGE_READ_WRITE return true;

    element_name := capture.element_type.name;

    for binding: bindings {
        if binding.name == element_name {
            log_error("TypeGPU: the storage element type '%' collides with a capture name", element_name);
            return false;
        }

        if binding.kind == .STORAGE_READ_WRITE && binding.element_type != capture.element_type &&
           binding.element_type.name == element_name {
            log_error("TypeGPU: two storage element types are both named '%'", element_name);
            return false;
        }
    }

    return true;
}

validate_capture :: (capture: Capture, stage_name: string) -> bool {
    if !valid_wgsl_name(capture.name) {
        log_error("TypeGPU: '%' is not a usable WGSL capture name in the % stage", capture.name, stage_name);
        return false;
    }

    if capture.kind == .FILTERING_SAMPLER {
        if capture.name == "sampler" {
            log_error("TypeGPU: the sampler capture needs a name other than 'sampler'");
            return false;
        }

        if !capture.sampler.root || capture.sampler.kind != .Filtering ||
           capture.sampler.compare != .Undefined {
            log_error("TypeGPU: the sampler capture '%' needs a filtering sampler", capture.name);
            return false;
        }

        return true;
    }

    if capture.kind == .TEXTURE_2D {
        view := capture.texture_view;

        if view.root && view.dimension == .Cube {
            log_error("TypeGPU: the texture capture '%' needs a 2D view; use an explicit textureCubeBinding for a cube view",
                      capture.name);
            return false;
        }

        if !view.root || view.dimension != ._2D || view.aspect != .All ||
           view.sample_count != 1 || view.format != .RGBA8Unorm ||
           !(view.usage & .TextureBinding) {
            log_error("TypeGPU: the texture capture '%' needs a single-sample RGBA8Unorm colour view", capture.name);
            return false;
        }

        return true;
    }

    if capture.binding_size == 0 || capture.binding_size % 4 != 0 {
        log_error("TypeGPU: the capture '%' has an invalid size %", capture.name, capture.binding_size);
        return false;
    }

    if capture.kind == .UNIFORM {
        if !capture.wgsl_type.count {
            log_error("TypeGPU: the uniform '%' has no WGSL type mapping", capture.name);
            return false;
        }

        if capture.record.field_count > 0 &&
           (!uniformRecordValid(capture.record) || capture.record.stride != cast(s64) capture.binding_size) {
            log_error("TypeGPU: the uniform capture '%' has an invalid record layout or size", capture.name);
            return false;
        }

        return true;
    }

    if !capture.element_type || capture.element_count <= 0 {
        log_error("TypeGPU: the storage capture '%' has no element type or count", capture.name);
        return false;
    }

    if capture.element_type.type != .STRUCT {
        log_error("TypeGPU: the storage capture '%' needs a struct element type", capture.name);
        return false;
    }

    layout, derived := storage_layout_derive(capture.element_type);
    defer storage_layout_free(*layout);

    if !derived {
        log_error("TypeGPU: the storage capture '%' cannot be laid out", capture.name);
        return false;
    }

    if capture.binding_size != cast(u64) (capture.element_count * layout.array_stride) {
        log_error("TypeGPU: storage capture '%' needs % bytes for its % element count",
                  capture.name, capture.element_count * layout.array_stride, capture.element_count);
        return false;
    }

    return true;
}

same_buffer :: (a, b: Buffer) -> bool {
    return a.root == b.root && a.record == b.record;
}

// True when both captures name the same native resource, regardless of the stage that named it.
capture_source_matches :: (existing: Resolved_Capture, capture: Capture) -> bool {
    if capture.kind == .UNIFORM || capture.kind == .STORAGE_READ_WRITE {
        if existing.kind != .UNIFORM && existing.kind != .STORAGE_READ_WRITE return false;

        return same_buffer(existing.buffer, capture.buffer);
    }

    if capture.kind == .FILTERING_SAMPLER {
        if existing.kind != .FILTERING_SAMPLER return false;

        return existing.sampler.root == capture.sampler.root && existing.sampler.record == capture.sampler.record;
    }

    if existing.kind != .TEXTURE_2D return false;

    return existing.texture_view.root == capture.texture_view.root &&
           existing.texture_view.record == capture.texture_view.record;
}
