// A mesh shader: user WGSL followed by the engine block, reflected once, with engine groups
// reserved and user groups interned by shape.
//
// Upstream hardcodes entries `vs` (required) and `fs` (optional). Groups 1 and 3 are the engine's;
// active user uniforms may live only in groups 0 and 2.

#import "Extensions/Assets";
tgpu :: #import "T_WGPU";

OGPU_ENGINE_ASSET :: "assets/ogpu/engine.wgsl";

SHADER_NEEDS_NORMAL :: 1;
SHADER_NEEDS_OBJECT :: 2;

Shader_Options :: struct {
    label := "ogpu shader";
    code: string;
    // Optional engine source override for fixtures and hot reload. Empty loads OGPU_ENGINE_ASSET.
    engine_source: string;
    layouts: *Engine_Layouts;
    cache: *Layout_Cache;
}

// One active user resource binding, in reflection order. `name` borrows the shader's reflection.
Shader_User_Binding :: struct {
    name: string;
    group: u32;
    binding: u32;
    visibility: WGPUShaderStage;
    buffer_kind: Bind_Buffer_Kind;
    resource_kind: Bind_Resource_Kind;
    min_size: u64;
    storage_stride: u64;
}

Shader :: struct {
    device: WGPUDevice;
    id: u64;
    version: u64;
    label: string;
    module: WGPUShaderModule;
    pipeline_layout: WGPUPipelineLayout;
    reflection: tgpu.WGSL_Reflection;
    declared: [..] tgpu.WGSL_Declared_Binding;
    bindings: [..] Shader_User_Binding;
    user_groups: [4] *Bind_Group_Layout;
    engine_layouts: *Engine_Layouts;
    has_fragment: bool;
    // True when the selected entries actively read engine group 1 binding 1 (camera/object block).
    uses_engine_object: bool;
    needs: u32;
    alive: bool;
}

// Builds and reflects the composed shader. A failed partial initialization releases the module,
// layout and reflection it acquired; engine layouts and the layout cache stay caller-owned.
init_shader :: (shader: *Shader, gpu: *GPU_Context, options: Shader_Options) -> bool {
    if !shader || !gpu_context_live(gpu) return false;
    if shader.alive {
        log_error("OGPU: shader '%' is already initialized", shader.label);
        return false;
    }

    if !options.code.count {
        log_error("OGPU: a shader needs source code");
        return false;
    }

    if !options.layouts || options.layouts.device != gpu.device {
        log_error("OGPU: a shader needs engine layouts for this device");
        return false;
    }

    if !options.cache || options.cache.device != gpu.device {
        log_error("OGPU: a shader needs a layout cache for this device");
        return false;
    }

    shader.* = .{};
    success: bool;
    defer { if !success destroy_shader(shader); }

    shader.label = copy_string(options.label);
    shader.device = gpu.device;
    shader.engine_layouts = options.layouts;

    engine_bytes: [] u8;
    engine_source := options.engine_source;

    if !engine_source.count {
        found: bool;
        engine_bytes, found = load_asset(OGPU_ENGINE_ASSET);

        if !found {
            log_error("OGPU: could not load the engine WGSL asset '%'", OGPU_ENGINE_ASSET);
            return false;
        }

        engine_source = cast(string) engine_bytes;
    }

    defer { if engine_bytes.data array_free(engine_bytes); }

    combined := compose_shader_source(options.code, engine_source);
    defer free(combined);

    // Parse user source alone so a module-scope `time` collision is reported against the user's
    // file, not as a duplicate in the composed engine block.
    user_reflection, user_ok := tgpu.reflectWGSL(options.code);

    if user_ok {
        declares_time := tgpu.wgslDeclaresName(*user_reflection, "time");
        tgpu.release(*user_reflection);

        if declares_time {
            log_error("OGPU: the shader source must not declare the engine's module-scope 'time'");
            return false;
        }
    }

    reflection, parsed := tgpu.reflectWGSL(combined);

    if !parsed return false;

    shader.reflection = reflection;

    if !tgpu.wgslHasStageEntry(*shader.reflection, "vs", .Vertex) {
        log_error("OGPU: the shader has no 'vs' vertex entry point");
        return false;
    }

    shader.has_fragment = tgpu.wgslHasStageEntry(*shader.reflection, "fs", .Fragment);
    fragment_entry := "";
    if shader.has_fragment fragment_entry = "fs";

    if !tgpu.selectWGSLInterfaces(*shader.reflection, "vs", fragment_entry, allow_storage = true) return false;

    for reflected: shader.reflection.bindings {
        if reflected.group == ENGINE_GROUP && reflected.binding == 1 {
            shader.uses_engine_object = true;
        }
    }

    shader.declared = tgpu.wgslDeclaredBindings(*shader.reflection);

    for binding: shader.declared {
        if binding.group > TIME_GROUP {
            log_error("OGPU: the binding '%' uses group %, but binds 0..% are available",
                      binding.name, binding.group, TIME_GROUP);
            return false;
        }

        if binding.group == ENGINE_GROUP && binding.name != "camera" && binding.name != "object" {
            log_error("OGPU: '%' is bound at group(%), which is the engine's", binding.name,
                      ENGINE_GROUP);
            return false;
        }

        if binding.group == TIME_GROUP && binding.name != "time" {
            log_error("OGPU: '%' is bound at group(%), which is the engine's", binding.name,
                      TIME_GROUP);
            return false;
        }
    }

    for index: 0..shader.reflection.binding_count - 1 {
        reflected := shader.reflection.bindings[index];
        if reflected.group == ENGINE_GROUP || reflected.group == TIME_GROUP continue;

        array_add(*shader.bindings, shader_user_binding(reflected));
    }

    for group: 0..TIME_GROUP {
        if group == ENGINE_GROUP || group == TIME_GROUP continue;

        entries: [..] Bind_Group_Entry;
        defer array_free(entries);

        for binding: shader.bindings {
            if binding.group != cast(u32) group continue;
            array_add(*entries, Bind_Group_Entry.{
                binding = binding.binding,
                visibility = binding.visibility,
                min_size = binding.min_size,
                buffer_kind = binding.buffer_kind,
                resource_kind = binding.resource_kind,
            });
        }

        if entries.count == 0 continue;

        interned: bool;
        shader.user_groups[group], interned = intern_bind_group_layout(options.cache, cast(u32) group,
                                                                       entries);

        if !interned return false;
    }

    wgsl: WGPUShaderSourceWGSL;
    wgsl.code = to_string_view(combined);

    module_desc: WGPUShaderModuleDescriptor;
    module_desc.label = to_string_view(shader.label);
    module_desc.nextInChain = *wgsl.chain;

    shader.module = wgpuDeviceCreateShaderModule(shader.device, *module_desc);

    if !shader.module {
        log_error("OGPU: the device could not create the shader module");
        return false;
    }

    layouts: [4] WGPUBindGroupLayout;
    layouts[0] = user_group_native_layout(shader, 0);
    layouts[1] = shader.engine_layouts.engine;
    layouts[2] = user_group_native_layout(shader, 2);
    layouts[3] = shader.engine_layouts.time;

    layout_desc: WGPUPipelineLayoutDescriptor;
    layout_desc.label = to_string_view(shader.label);
    layout_desc.bindGroupLayoutCount = 4;
    layout_desc.bindGroupLayouts = layouts.data;

    shader.pipeline_layout = wgpuDeviceCreatePipelineLayout(shader.device, *layout_desc);

    if !shader.pipeline_layout {
        log_error("OGPU: the device could not create the shader pipeline layout");
        return false;
    }

    shader.needs = 0;
    if text_contains(options.code, "normalMatrix") shader.needs |= SHADER_NEEDS_NORMAL;
    if text_contains(options.code, "objectMatrix") shader.needs |= SHADER_NEEDS_OBJECT;
    shader_next_id += 1;
    shader.id = shader_next_id;
    shader.version = 1;
    shader.alive = true;
    success = true;

    return true;
}

// Releases the native module and pipeline layout plus the owned reflection. Interned layouts stay
// with the cache. Repeated destruction is safe.
destroy_shader :: (shader: *Shader) {
    if !shader return;

    if shader.pipeline_layout wgpuPipelineLayoutRelease(shader.pipeline_layout);
    if shader.module wgpuShaderModuleRelease(shader.module);
    if shader.label.count free(shader.label);

    tgpu.release(*shader.reflection);
    array_free(shader.declared);
    array_free(shader.bindings);

    shader.* = .{};
}

Shader_Geometry_Error :: enum {
    OK;
    MISSING_LOCATION;
    WRONG_FORMAT;
}

// Every vertex input the vertex entry reads must exist at the same location and format.
shader_validate_geometry :: (shader: *Shader, geometry: *Geometry) -> Shader_Geometry_Error {
    if !shader.alive || !geometry || !geometry.alive return .MISSING_LOCATION;

    for index: 0..shader.reflection.vertex_input_count - 1 {
        input := shader.reflection.vertex_inputs[index];
        format, found := geometry_attribute_format(geometry, input.location);

        if !found {
            log_error("OGPU: the shader needs vertex location % ('%'), which the geometry lacks",
                      input.location, input.name);
            return .MISSING_LOCATION;
        }

        if format != input.format {
            log_error("OGPU: the shader needs vertex location % as %, but the geometry provides %",
                      input.location, input.format, format);
            return .WRONG_FORMAT;
        }
    }

    return .OK;
}

shader_bind_group_layout :: (shader: *Shader, group: u32) -> *Bind_Group_Layout {
    if !shader.alive || group >= 4 return null;

    return shader.user_groups[group];
}

shader_needs_normal :: (shader: *Shader) -> bool {
    return (shader.needs & SHADER_NEEDS_NORMAL) != 0;
}

shader_needs_object :: (shader: *Shader) -> bool {
    return (shader.needs & SHADER_NEEDS_OBJECT) != 0;
}

// Maps one reflected buffer binding to the OGPU role and binding size. Shared with compute
// kernels so the uniform/storage distinction lives in one place.
shader_user_binding :: (reflected: tgpu.WGSL_Reflected_Binding) -> Shader_User_Binding {
    kind := Bind_Buffer_Kind.STORAGE_READ;
    min_size: u64;

    if reflected.buffer_kind == .STORAGE_READ_WRITE {
        kind = .STORAGE_READ_WRITE;
    } else if reflected.buffer_kind == .UNIFORM {
        kind = .UNIFORM;
    }

    if reflected.buffer_kind == .UNIFORM {
        min_size = cast(u64) reflected.record.stride;
    } else if reflected.storage_record.min_size > 0 {
        min_size = reflected.storage_record.min_size;
    }

    resource_kind := Bind_Resource_Kind.BUFFER;
    if reflected.resource_kind == .TEXTURE_2D resource_kind = .TEXTURE_2D;
    if reflected.resource_kind == .SAMPLER resource_kind = .SAMPLER;

    return .{
        name = reflected.name,
        group = reflected.group,
        binding = reflected.binding,
        visibility = reflected.visibility,
        buffer_kind = kind,
        resource_kind = resource_kind,
        min_size = min_size,
        storage_stride = reflected.storage_stride,
    };
}

#scope_file

shader_next_id: u64;

compose_shader_source :: (code, engine: string) -> string {
    builder: String_Builder;
    defer free_buffers(*builder);

    append(*builder, code);
    append(*builder, "\n");
    append(*builder, engine);

    return builder_to_string(*builder);
}

user_group_native_layout :: (shader: *Shader, group: s64) -> WGPUBindGroupLayout {
    layout := shader.user_groups[group];
    if layout return layout.native_layout;

    return shader.engine_layouts.empty;
}

text_contains :: (text, needle: string) -> bool {
    if needle.count == 0 || needle.count > text.count return false;

    for start: 0..text.count - needle.count {
        matched := true;

        for offset: 0..needle.count - 1 {
            if text[start + offset] != needle[offset] {
                matched = false;
                break;
            }
        }

        if matched return true;
    }

    return false;
}
