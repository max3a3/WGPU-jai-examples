// Value-keyed render pipeline cache: one native pipeline per (device, shader id/version, state,
// geometry layout, pass formats, sample count). Failed keys are cached as null and reported once;
// a key change retries.

Pipeline_Key :: struct {
    device: WGPUDevice;
    generation: u64;
    shader_id: u64;
    shader_version: u64;
    state: Mesh_State;
    layout_key: string;
    color_format: WGPUTextureFormat;
    depth_format: WGPUTextureFormat;
    sample_count: u32;
}

Pipeline_Registry_Entry :: struct {
    key: Pipeline_Key;
    pipeline: WGPURenderPipeline;
    failed: bool;
}

Pipeline_Registry :: struct {
    device: WGPUDevice;
    generation: u64;
    entries: [..] Pipeline_Registry_Entry;
    version: u64;
    hits: u64;
    misses: u64;
    failures: u64;
    reports: u64;
}

init_pipeline_registry :: (registry: *Pipeline_Registry, device: WGPUDevice) -> bool {
    if !registry || !device return false;
    if registry.device {
        log_error("OGPU: pipeline registry is already initialized");
        return false;
    }

    registry.* = .{};
    registry.device = device;
    registry.generation = 1;

    return true;
}

// Releases cached pipelines and the owned key strings.
destroy_pipeline_registry :: (registry: *Pipeline_Registry) {
    for entry: registry.entries release_pipeline_entry(entry);

    array_free(registry.entries);
    registry.* = .{};
}

clear_pipeline_registry :: (registry: *Pipeline_Registry) {
    for entry: registry.entries release_pipeline_entry(entry);

    array_resize(*registry.entries, 0);
    registry.version += 1;
}

// Between frames, retire every variant after detaching its meshes and before destroying the shader.
retire_shader_pipelines :: (registry: *Pipeline_Registry, shader_id: u64) {
    remaining: s64;
    for entry: registry.entries {
        if entry.key.shader_id == shader_id {
            release_pipeline_entry(entry);
            continue;
        }
        registry.entries[remaining] = entry;
        remaining += 1;
    }

    if remaining == registry.entries.count return;
    array_resize(*registry.entries, remaining);
    registry.version += 1;
}

// The pipeline for `mesh` in this pass kind, or null when the key cannot build (already reported).
get_pipeline :: (registry: *Pipeline_Registry, mesh: *Mesh, pass_info: Render_Pass_Info) -> WGPURenderPipeline {
    if !registry.device || !mesh || !mesh.alive || !mesh.shader || !mesh.shader.alive ||
       !mesh.geometry || !mesh.geometry.alive {
        log_error("OGPU: cannot select a pipeline for a released mesh, shader or geometry");
        return null;
    }

    if mesh.shader.device != registry.device {
        log_error("OGPU: mesh '%' uses a shader from another device", mesh.label);
        return null;
    }

    key := pipeline_key(mesh, pass_info, registry.generation);

    for *entry: registry.entries {
        if pipeline_key_equal(entry.key, key) {
            registry.hits += 1;
            return entry.pipeline;
        }
    }

    entry := array_add(*registry.entries);
    entry.key = key;
    entry.key.layout_key = copy_string(key.layout_key);
    entry.pipeline = null;
    entry.failed = false;
    registry.misses += 1;

    entry.pipeline = create_mesh_pipeline(mesh.shader, mesh.geometry, mesh.state, pass_info);

    if !entry.pipeline {
        entry.failed = true;
        registry.failures += 1;
        registry.reports += 1;
        log_error("OGPU: no pipeline for mesh '%' with shader '%'", mesh.label, mesh.shader.label);
    }

    return entry.pipeline;
}

#scope_file

release_pipeline_entry :: (entry: Pipeline_Registry_Entry) {
    if entry.pipeline wgpuRenderPipelineRelease(entry.pipeline);
    if entry.key.layout_key.count free(entry.key.layout_key);
}

pipeline_key :: (mesh: *Mesh, pass_info: Render_Pass_Info, generation: u64) -> Pipeline_Key {
    return .{
        device = mesh.shader.device,
        generation = generation,
        shader_id = mesh.shader.id,
        shader_version = mesh.shader.version,
        state = mesh.state,
        layout_key = mesh.geometry.layout_key,
        color_format = pass_info.color_format,
        depth_format = pass_info.depth_format,
        sample_count = pass_info.sample_count,
    };
}

mesh_state_equal :: (a, b: Mesh_State) -> bool {
    return a.transparent == b.transparent &&
           a.depth_write == b.depth_write &&
           a.depth_test == b.depth_test &&
           a.depth_compare == b.depth_compare &&
           a.cull_mode == b.cull_mode &&
           a.front_face == b.front_face &&
           a.topology == b.topology &&
           a.write_mask == b.write_mask;
}

pipeline_key_equal :: (a, b: Pipeline_Key) -> bool {
    if a.device != b.device || a.generation != b.generation || a.shader_id != b.shader_id ||
       a.shader_version != b.shader_version || a.color_format != b.color_format ||
       a.depth_format != b.depth_format || a.sample_count != b.sample_count return false;

    if !mesh_state_equal(a.state, b.state) return false;

    return a.layout_key == b.layout_key;
}
