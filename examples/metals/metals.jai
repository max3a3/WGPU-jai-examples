// Shared Metals scene for the native window and headless smoke. One owned WGSL snapshot feeds the
// initial pipeline and every format variant; the client supplies only mesh, entries and typed values.
#import "Basic";
#import "Extensions/WebGPU";
mui :: #import "Microui_WGPU";
#load "geometry.jai";
#load "camera.jai";
#load "materials.jai";
#load "persistence.jai";

Metals_Vertex :: mg_Vertex;

METALS_SHADER_PATHS :: string.["assets/metals/vertex.wgsl", "assets/metals/steel.wgsl"];
METALS_DEPTH_FORMAT :: WGPUTextureFormat.Depth24Plus;
METALS_CLEAR :: WGPUColor.{ 0.06, 0.06, 0.08, 1.0 };
METALS_EXPECTED_VERTICES :: 1225;
METALS_EXPECTED_INDICES :: 6912;

Metals_Stats :: struct {
    shader_files_loaded: s64;
    shader_parses: s64;
    scene_writes: s64;
    scene_write_bytes: s64;
    steel_writes: s64;
    steel_write_bytes: s64;
    validation_scopes: s64;
    draw_calls: s64;
    submissions: s64;
    presents: s64;
}

Metals_Resources :: struct {
    uni: tgpu.Typed_Uniform(Scene_Values);
    steel: tgpu.Typed_Uniform(Steel_Values);
}

Metals_Pipeline_Bundle :: struct {
    pipeline: tgpu.Bound_Render_Pipeline;
    groups: tgpu.Reflected_Bind_Groups;
    state: tgpu.Draw_State;
    format: WGPUTextureFormat;
}

Metals_Scene :: struct {
    controls: Metals_Controls;
    shader: tgpu.WGSL_Reflection;
    camera: Metals_Camera;
    vertex_layout: tgpu.Vertex_Input_Layout;
    vertex_buffer: tgpu.Buffer;
    index_buffer: tgpu.Buffer;
    vertex_count: u32;
    index_count: u32;
    scene_uniform: tgpu.Typed_Uniform(Scene_Values);
    steel_uniform: tgpu.Typed_Uniform(Steel_Values);
    last_steel: Steel_Values;
    steel_valid: bool;
    groups: tgpu.Reflected_Bind_Groups;
    pipeline: tgpu.Bound_Render_Pipeline;
    state: tgpu.Draw_State;
    format: WGPUTextureFormat;
    stats: Metals_Stats;
}

create_metals_scene :: (root: *tgpu.Root, format: WGPUTextureFormat, controls: Metals_Controls) -> scene: Metals_Scene, success: bool {
    if !root || root.closed {
        log_error("metals: create_metals_scene needs a live root");
        return .{}, false;
    }

    scene.shader, success = tgpu.reflectWGSLFiles(METALS_SHADER_PATHS);
    if !success return .{}, false;
    scene.stats.shader_files_loaded = METALS_SHADER_PATHS.count;
    scene.stats.shader_parses = 1;

    sphere := mg_create_sphere();
    defer mg_release_sphere(*sphere);

    if sphere.vertex_count != METALS_EXPECTED_VERTICES || sphere.index_count != METALS_EXPECTED_INDICES {
        log_error("metals: sphere has % vertices and % indices, expected % and %",
                  sphere.vertex_count, sphere.index_count, METALS_EXPECTED_VERTICES, METALS_EXPECTED_INDICES);
        release_metals_scene(*scene);
        return .{}, false;
    }

    scene.controls = controls;
    scene.format = format;
    scene.camera = metals_camera_start(1, 1);
    scene.vertex_layout = tgpu.vertexLayout(Metals_Vertex);
    scene.vertex_count = cast(u32) sphere.vertex_count;
    scene.index_count = cast(u32) sphere.index_count;
    scene.vertex_buffer, success = tgpu.createVertexBuffer(root, sphere.vertices);
    if !success {
        release_metals_scene(*scene);
        return .{}, false;
    }
    scene.index_buffer, success = tgpu.createIndexBuffer(root, sphere.indices);
    if !success {
        release_metals_scene(*scene);
        return .{}, false;
    }

    scene.pipeline, success = create_metals_pipeline(root, scene.shader, scene.vertex_layout, format);
    if !success {
        release_metals_scene(*scene);
        return .{}, false;
    }

    scene.scene_uniform, success = tgpu.createUniform(root, scene.pipeline, "uni", Scene_Values,
                                                       metals_scene_values(*scene.camera, 0));
    if !success {
        release_metals_scene(*scene);
        return .{}, false;
    }
    scene.last_steel = metals_material(*scene.controls);
    scene.steel_uniform, success = tgpu.createUniform(root, scene.pipeline, "steel", Steel_Values,
                                                       scene.last_steel);
    if !success {
        release_metals_scene(*scene);
        return .{}, false;
    }
    scene.steel_valid = true;

    bundle, bound := bind_metals_pipeline(root, *scene, scene.pipeline, format);
    if !bound {
        release_metals_scene(*scene);
        return .{}, false;
    }
    publish_metals_pipeline(*scene, bundle);
    return scene, true;
}

create_metals_pipeline :: (root: *tgpu.Root, shader: tgpu.WGSL_Reflection,
                           layout: tgpu.Vertex_Input_Layout, format: WGPUTextureFormat) -> pipeline: tgpu.Bound_Render_Pipeline, success: bool {
    options := tgpu.Reflected_Render_Pipeline_Options.{
        inputs = .[tgpu.attribs(layout)],
        target_format = format,
        cull_mode = .Back,
        depth_stencil = .{ format = METALS_DEPTH_FORMAT },
    };

    return tgpu.createReflectedRenderPipeline(root, shader, options, "vs", "steelFs");
}

// Builds a complete replacement in locals. Nothing is published and the old pipeline stays live
// until the caller has validated the bundle.
bind_metals_pipeline :: (root: *tgpu.Root, scene: *Metals_Scene,
                         pipeline: tgpu.Bound_Render_Pipeline, format: WGPUTextureFormat) -> bundle: Metals_Pipeline_Bundle, success: bool {
    resources := Metals_Resources.{ uni = scene.scene_uniform, steel = scene.steel_uniform };
    bundle.groups, success = tgpu.createBindGroups(root, pipeline, resources);
    if !success {
        tgpu.release(*pipeline);
        return .{}, false;
    }
    bundle.pipeline = pipeline;
    bundle.format = format;

    state, bound := tgpu.bindVertexBuffers(pipeline, tgpu.Vertex_Binding.[
        .{ layout = scene.vertex_layout, buffer = scene.vertex_buffer },
    ]);
    if !bound {
        tgpu.release(*bundle.groups);
        tgpu.release(*bundle.pipeline);
        return .{}, false;
    }

    state = tgpu.withBindGroups(state, bundle.groups);
    state = tgpu.withIndexBuffer(state, scene.index_buffer);
    if !state.pipeline.pipeline || !state.has_index_buffer {
        log_error("metals: could not prepare the indexed draw state");
        tgpu.release(*bundle.groups);
        tgpu.release(*bundle.pipeline);
        return .{}, false;
    }

    bundle.state = state;
    return bundle, true;
}

publish_metals_pipeline :: (scene: *Metals_Scene, bundle: Metals_Pipeline_Bundle) {
    scene.pipeline = bundle.pipeline;
    scene.groups = bundle.groups;
    scene.state = bundle.state;
    scene.format = bundle.format;
}

stage_metals_pipeline :: (root: *tgpu.Root, scene: *Metals_Scene,
                          format: WGPUTextureFormat) -> Metals_Pipeline_Bundle, bool {
    pipeline, created := create_metals_pipeline(root, scene.shader, scene.vertex_layout, format);
    if !created return .{}, false;
    return bind_metals_pipeline(root, scene, pipeline, format);
}

release_metals_pipeline_state :: (scene: *Metals_Scene) {
    tgpu.release(*scene.groups);
    tgpu.release(*scene.pipeline);
    scene.groups = .{};
    scene.pipeline = .{};
    scene.state = .{};
}

release_metals_scene :: (scene: *Metals_Scene) {
    release_metals_pipeline_state(scene);
    tgpu.release(*scene.steel_uniform);
    tgpu.release(*scene.scene_uniform);
    tgpu.release(*scene.index_buffer);
    tgpu.release(*scene.vertex_buffer);
    tgpu.release(*scene.shader);
    scene.steel_valid = false;
}

create_metals_scene_checked :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                                format: WGPUTextureFormat, controls: Metals_Controls) -> scene: Metals_Scene, success: bool {
    wgpuDevicePushErrorScope(device, .Validation);
    scene, success = create_metals_scene(root, format, controls);
    error_type, message := webgpu_pop_error_scope(instance, device);
    if error_type != .NoError {
        release_metals_scene(*scene);
        log_error("metals: WebGPU % while creating the scene: %", error_type, message);
        return .{}, false;
    }
    if !success return .{}, false;
    scene.stats.validation_scopes += 1;
    return scene, true;
}

rebuild_metals_pipeline_checked :: (instance: WGPUInstance, device: WGPUDevice, root: *tgpu.Root,
                                    scene: *Metals_Scene, format: WGPUTextureFormat) -> bool {
    scene.stats.validation_scopes += 1;
    wgpuDevicePushErrorScope(device, .Validation);
    bundle, prepared := stage_metals_pipeline(root, scene, format);
    error_type, message := webgpu_pop_error_scope(instance, device);

    if error_type != .NoError || !prepared {
        if prepared {
            tgpu.release(*bundle.groups);
            tgpu.release(*bundle.pipeline);
        }
        release_metals_pipeline_state(scene);
        if error_type != .NoError {
            log_error("metals: WebGPU % while rebuilding the pipeline: %", error_type, message);
        }
        return false;
    }

    release_metals_pipeline_state(scene);
    publish_metals_pipeline(scene, bundle);
    return true;
}

write_metals_frame :: (scene: *Metals_Scene, width, height: s32, time_seconds: float) -> bool {
    if !metals_camera_refresh(*scene.camera, width, height) return false;

    if !tgpu.write(scene.scene_uniform, metals_scene_values(*scene.camera, time_seconds)) return false;
    scene.stats.scene_writes += 1;
    scene.stats.scene_write_bytes += scene.scene_uniform.record.stride;

    steel := metals_material(*scene.controls);
    if scene.steel_valid && metals_steel_equal(scene.last_steel, steel) return true;

    if !tgpu.write(scene.steel_uniform, steel) return false;
    scene.last_steel = steel;
    scene.steel_valid = true;
    scene.stats.steel_writes += 1;
    scene.stats.steel_write_bytes += scene.steel_uniform.record.stride;
    return true;
}

metals_steel_equal :: (a, b: Steel_Values) -> bool {
    for index: 0..3 {
        if a.baseColor[index] != b.baseColor[index] return false;
        if a.scratchColor[index] != b.scratchColor[index] return false;
        if a.cameraPosition[index] != b.cameraPosition[index] return false;
    }
    return a.scratchScale == b.scratchScale && a.scratchWidth == b.scratchWidth &&
           a.specularStrength == b.specularStrength && a.shininess == b.shininess &&
           a.normalStrength == b.normalStrength;
}

Metals_Depth :: struct {
    texture: tgpu.Texture;
    width: s32;
    height: s32;
}

create_metals_depth :: (root: *tgpu.Root, width, height: s32) -> depth: Metals_Depth, success: bool {
    depth.width = width;
    depth.height = height;
    depth.texture, success = tgpu.createTexture(root, .{
        width = width,
        height = height,
        format = METALS_DEPTH_FORMAT,
        label = "metals depth",
    });
    if !success return .{}, false;
    return depth, true;
}

release_metals_depth :: (depth: *Metals_Depth) {
    tgpu.release(*depth.texture);
    depth.width = 0;
    depth.height = 0;
}

recreate_metals_depth :: (root: *tgpu.Root, depth: *Metals_Depth, width, height: s32) -> bool {
    if depth.texture.root && depth.width == width && depth.height == height return true;
    release_metals_depth(depth);
    created, success := create_metals_depth(root, width, height);
    if !success return false;
    depth.* = created;
    return true;
}

metals_draw_target :: (scene: *Metals_Scene, depth: *Metals_Depth, color_view: WGPUTextureView,
                       canvas: *tgpu.Canvas_Context) -> tgpu.Draw_Target {
    if !depth.texture.native_view {
        log_error("metals: a draw needs a depth texture");
        return .{};
    }
    if (color_view == null) == (canvas == null) {
        log_error("metals: a draw needs exactly one of a colour view or canvas context");
        return .{};
    }

    attachment: tgpu.Color_Attachment;
    attachment.format = scene.format;
    attachment.clear_value = METALS_CLEAR;
    attachment.context = canvas;
    attachment.view = color_view;

    depth_attachment: tgpu.Depth_Attachment;
    depth_attachment.view = depth.texture.native_view;
    target := tgpu.withColorAttachment(scene.state, attachment);
    target = tgpu.withDepthAttachment(target, depth_attachment);
    if !target.state.pipeline.pipeline {
        log_error("metals: could not prepare the render target");
    }
    return target;
}

// One indexed pass, one submit and (for a canvas) one acquire/present.
draw_metals :: (scene: *Metals_Scene, depth: *Metals_Depth, color_view: WGPUTextureView = null,
                canvas: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    target := metals_draw_target(scene, depth, color_view, canvas);
    if !target.state.pipeline.pipeline return .Failed;
    return tgpu.drawIndexed(target, scene.index_count);
}

record_metals_draw :: (scene: *Metals_Scene, presented: bool) {
    scene.stats.draw_calls += 1;
    scene.stats.submissions += 1;
    if presented scene.stats.presents += 1;
}

draw_metals_checked :: (instance: WGPUInstance, device: WGPUDevice, scene: *Metals_Scene,
                        depth: *Metals_Depth, color_view: WGPUTextureView = null,
                        canvas: *tgpu.Canvas_Context = null) -> tgpu.Draw_Outcome {
    scene.stats.validation_scopes += 1;
    wgpuDevicePushErrorScope(device, .Validation);
    outcome := draw_metals(scene, depth, color_view, canvas);
    error_type, message := webgpu_pop_error_scope(instance, device);
    if error_type != .NoError {
        log_error("metals: WebGPU % while drawing: %", error_type, message);
        return .Failed;
    }
    if outcome == .Drawn record_metals_draw(scene, canvas != null);
    return outcome;
}

#scope_file

tgpu :: #import "T_WGPU";
